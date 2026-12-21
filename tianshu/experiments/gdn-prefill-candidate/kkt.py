# SPDX-License-Identifier: Apache-2.0
"""CoreX-compatible implementation of the vLLM FLA chunk Gram matrix."""

import torch
from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices
from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.triton_utils import tl, triton


@triton.jit
def _chunk_gram(
    keys, beta, decay, output, offsets, chunks, sequence_length,
    VALUE_HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, WIDTH: tl.constexpr,
    CHUNK: tl.constexpr, TILE: tl.constexpr, DOT_WIDTH: tl.constexpr,
    VARLEN: tl.constexpr, HAS_DECAY: tl.constexpr,
):
    chunk_id = tl.program_id(0)
    batch_head = tl.program_id(1)
    batch = batch_head // VALUE_HEADS
    head = batch_head % VALUE_HEADS
    if VARLEN:
        sequence = tl.load(chunks + 2 * chunk_id).to(tl.int32)
        chunk = tl.load(chunks + 2 * chunk_id + 1).to(tl.int32)
        first = tl.load(offsets + sequence).to(tl.int32)
        limit = tl.load(offsets + sequence + 1).to(tl.int32)
    else:
        chunk = chunk_id
        first = batch * sequence_length
        limit = first + sequence_length

    block = tl.program_id(2)
    blocks = CHUNK // TILE
    i = block // blocks
    j = block % blocks
    m = first + chunk * CHUNK + i * TILE + tl.arange(0, TILE)
    n = first + chunk * CHUNK + j * TILE + tl.arange(0, TILE)
    column = j * TILE + tl.arange(0, TILE)
    acc = tl.zeros((TILE, TILE), dtype=tl.float32)
    if i >= j:
        key_head = head // (VALUE_HEADS // KEY_HEADS)
        keys = keys + key_head * WIDTH
        d = tl.arange(0, DOT_WIDTH)
        # Independent row/column addresses keep both load layouts explicit
        # through CoreX's dot lowering. Beta is constant across the K axis.
        for dimension in range(tl.cdiv(WIDTH, DOT_WIDTH)):
            k = dimension * DOT_WIDTH + d
            lhs = tl.load(keys + m[:, None] * KEY_HEADS * WIDTH + k[None, :],
                          (m[:, None] < limit) & (k[None, :] < WIDTH), 0)
            rhs = tl.load(keys + k[:, None] + n[None, :] * KEY_HEADS * WIDTH,
                          (k[:, None] < WIDTH) & (n[None, :] < limit), 0)
            acc += tl.dot(lhs, rhs)
        scale = tl.load(beta + m * VALUE_HEADS + head, m < limit, 0).to(tl.float32)
        acc *= scale[:, None]
        if HAS_DECAY:
            g_row = tl.load(decay + m * VALUE_HEADS + head, m < limit, 0)
            g_col = tl.load(decay + n * VALUE_HEADS + head, n < limit, 0)
            difference = tl.where(m[:, None] > n[None, :], g_row[:, None] - g_col[None, :], 0)
            acc *= exp(difference)
        acc = tl.where((m[:, None] > n[None, :]) & (n[None, :] < limit), acc, 0)

    out = output + (m[:, None] * VALUE_HEADS + head) * CHUNK + column[None, :]
    tl.store(out, acc, m[:, None] < limit)


def chunk_scaled_dot_kkt_fwd(
    k, g=None, beta=None, cu_seqlens=None, chunk_indices=None,
    chunk_size=FLA_CHUNK_SIZE, output_dtype=torch.float32,
):
    if beta is None or not k.is_contiguous() or not beta.is_contiguous():
        raise ValueError("CoreX chunk Gram requires contiguous keys and beta")
    if g is not None and not g.is_contiguous():
        raise ValueError("CoreX chunk Gram requires contiguous decay")
    batch, sequence_length, key_heads, width = k.shape
    value_heads = beta.shape[-1]
    tile = 32
    if chunk_size % tile or value_heads % key_heads:
        raise ValueError("CoreX chunk Gram requires aligned time tiles and grouped heads")
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    n_chunks = triton.cdiv(sequence_length, chunk_size) if cu_seqlens is None else len(chunk_indices)
    output = torch.empty((batch, sequence_length, value_heads, chunk_size),
                         device=k.device, dtype=output_dtype)
    if n_chunks:
        _chunk_gram[(n_chunks, batch * value_heads, (chunk_size // tile)**2)](
            k, beta, g, output, cu_seqlens, chunk_indices, sequence_length,
            value_heads, key_heads, width, chunk_size, tile, 32,
            cu_seqlens is not None, g is not None, num_warps=4, num_stages=1,
        )
    return output
