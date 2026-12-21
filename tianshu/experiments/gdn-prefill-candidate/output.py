# SPDX-License-Identifier: Apache-2.0
"""CoreX-compatible FLA output projection for chunked GDN prefill."""

import torch
from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices
from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.triton_utils import tl, triton


@triton.jit
def _chunk_bounds(chunk_id, batch, offsets, chunks, sequence_length,
                  CHUNK: tl.constexpr, VARLEN: tl.constexpr):
    if VARLEN:
        sequence = tl.load(chunks + 2 * chunk_id).to(tl.int32)
        chunk = tl.load(chunks + 2 * chunk_id + 1).to(tl.int32)
        first = tl.load(offsets + sequence).to(tl.int32) + chunk * CHUNK
        limit = tl.load(offsets + sequence + 1).to(tl.int32)
        state_chunk = chunk_id
    else:
        first = batch * sequence_length + chunk_id * CHUNK
        limit = (batch + 1) * sequence_length
        state_chunk = batch * tl.cdiv(sequence_length, CHUNK) + chunk_id
    return first, limit, state_chunk


@triton.jit
def _attention_scores(
    query, key, decay, scores, offsets, chunks, sequence_length,
    HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, WIDTH: tl.constexpr,
    CHUNK: tl.constexpr, TILE: tl.constexpr, BLOCK_K: tl.constexpr,
    VARLEN: tl.constexpr, HAS_DECAY: tl.constexpr,
):
    chunk_id = tl.program_id(0)
    batch_head = tl.program_id(1)
    head = batch_head % HEADS
    first, limit, _ = _chunk_bounds(chunk_id, batch_head // HEADS, offsets, chunks,
                                    sequence_length, CHUNK, VARLEN)
    block = tl.program_id(2)
    tiles = CHUNK // TILE
    i = block // tiles
    j = block % tiles
    m = first + i * TILE + tl.arange(0, TILE)
    n = first + j * TILE + tl.arange(0, TILE)
    column = j * TILE + tl.arange(0, TILE)
    acc = tl.zeros((TILE, TILE), dtype=tl.float32)
    if i >= j:
        key_head = head // (HEADS // KEY_HEADS)
        query = query + key_head * WIDTH
        key = key + key_head * WIDTH
        for dimension in range(tl.cdiv(WIDTH, BLOCK_K)):
            k = dimension * BLOCK_K + tl.arange(0, BLOCK_K)
            lhs = tl.load(query + m[:, None] * KEY_HEADS * WIDTH + k[None, :],
                          (m[:, None] < limit) & (k[None, :] < WIDTH), 0)
            rhs = tl.load(key + k[:, None] + n[None, :] * KEY_HEADS * WIDTH,
                          (k[:, None] < WIDTH) & (n[None, :] < limit), 0)
            acc += tl.dot(lhs, rhs)
        lower = (m[:, None] >= n[None, :]) & (n[None, :] < limit)
        if HAS_DECAY:
            g_row = tl.load(decay + m * HEADS + head, m < limit, 0)
            g_col = tl.load(decay + n * HEADS + head, n < limit, 0)
            acc *= exp(tl.where(lower, g_row[:, None] - g_col[None, :], 0))
        acc = tl.where(lower, acc, 0)

    out = scores + (m[:, None] * HEADS + head) * CHUNK + column[None, :]
    tl.store(out, acc, m[:, None] < limit)


@triton.jit
def _attention_output(
    query, value, carry, decay, scores, output, offsets, chunks,
    sequence_length, scale,
    HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, WIDTH: tl.constexpr,
    VALUE_WIDTH: tl.constexpr, CHUNK: tl.constexpr, TILE: tl.constexpr,
    BLOCK_K: tl.constexpr, VARLEN: tl.constexpr, HAS_DECAY: tl.constexpr,
):
    chunk_id = tl.program_id(0)
    batch_head = tl.program_id(1)
    head = batch_head % HEADS
    first, limit, state_chunk = _chunk_bounds(chunk_id, batch_head // HEADS, offsets, chunks,
                                              sequence_length, CHUNK, VARLEN)
    block = tl.program_id(2)
    value_tiles = tl.cdiv(VALUE_WIDTH, TILE)
    m = first + (block // value_tiles) * TILE + tl.arange(0, TILE)
    v = (block % value_tiles) * TILE + tl.arange(0, TILE)
    key_head = head // (HEADS // KEY_HEADS)
    query = query + key_head * WIDTH
    carry = carry + (state_chunk.to(tl.int64) * HEADS + head) * VALUE_WIDTH * WIDTH

    initial_contribution = tl.zeros((TILE, TILE), dtype=tl.float32)
    for block_k in range(tl.cdiv(WIDTH, BLOCK_K)):
        k = block_k * BLOCK_K + tl.arange(0, BLOCK_K)
        lhs = tl.load(query + m[:, None] * KEY_HEADS * WIDTH + k[None, :],
                      (m[:, None] < limit) & (k[None, :] < WIDTH), 0)
        rhs = tl.load(carry + k[:, None] + v[None, :] * WIDTH,
                      (k[:, None] < WIDTH) & (v[None, :] < VALUE_WIDTH), 0)
        initial_contribution += tl.dot(lhs, rhs)
    if HAS_DECAY:
        g_row = tl.load(decay + m * HEADS + head, m < limit, 0)
        initial_contribution *= exp(g_row)[:, None]

    innovations = tl.zeros((TILE, TILE), dtype=tl.float32)
    # Scores are materialized in the value dtype before their second matmul.
    # This preserves the BF16 rounding point in FLA and avoids an MMA-to-MMA
    # layout conversion in the older CoreX compiler.
    for block_token in range(tl.cdiv(CHUNK, BLOCK_K)):
        token = block_token * BLOCK_K + tl.arange(0, BLOCK_K)
        n = first + token
        lhs = tl.load(scores + (m[:, None] * HEADS + head) * CHUNK + token[None, :],
                      (m[:, None] < limit) & (token[None, :] < CHUNK), 0)
        rhs = tl.load(value + (n[:, None] * HEADS + head) * VALUE_WIDTH + v[None, :],
                      (n[:, None] < limit) & (token[:, None] < CHUNK)
                      & (v[None, :] < VALUE_WIDTH), 0)
        innovations += tl.dot(lhs, rhs)

    out = output + (m[:, None] * HEADS + head) * VALUE_WIDTH + v[None, :]
    tl.store(out, initial_contribution * scale + innovations * scale,
             (m[:, None] < limit) & (v[None, :] < VALUE_WIDTH))


def chunk_fwd_o(
    q, k, v, h, g=None, scale=None, cu_seqlens=None, chunk_indices=None,
    chunk_size=FLA_CHUNK_SIZE, core_attn_out=None,
):
    batch, length, key_heads, width = q.shape
    heads, value_width = v.shape[-2:]
    tile = 32
    if chunk_size % tile or heads % key_heads:
        raise ValueError("CoreX chunk output requires aligned time tiles and grouped heads")
    if not all(t.is_contiguous() for t in (q, k, v, h) if t is not None):
        raise ValueError("CoreX chunk output requires contiguous inputs")
    if g is not None and not g.is_contiguous():
        raise ValueError("CoreX chunk output requires contiguous decay")
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    n_chunks = triton.cdiv(length, chunk_size) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = width ** -0.5
    if core_attn_out is None:
        out = torch.empty_like(v)
    else:
        out = core_attn_out[:v.numel()].view_as(v)
    if n_chunks:
        scores = torch.empty((batch, length, heads, chunk_size), device=v.device, dtype=v.dtype)
        has_decay, varlen = g is not None, cu_seqlens is not None
        _attention_scores[(n_chunks, batch * heads, (chunk_size // tile)**2)](
            q, k, g, scores, cu_seqlens, chunk_indices, length,
            heads, key_heads, width, chunk_size, tile, tile, varlen, has_decay,
            num_warps=4, num_stages=1,
        )
        _attention_output[(n_chunks, batch * heads, chunk_size // tile * triton.cdiv(value_width, tile))](
            q, v, h, g, scores, out, cu_seqlens, chunk_indices, length, scale,
            heads, key_heads, width, value_width, chunk_size, tile, tile, varlen, has_decay,
            num_warps=4, num_stages=1,
        )
    return out
