# SPDX-License-Identifier: Apache-2.0
"""CoreX WY recomputation for chunked gated delta rule."""

import torch
from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices
from vllm.triton_utils import tl, triton


@triton.jit
def _weight_operands(
    keys, values, beta, gate, weighted_keys, weighted_values, size,
    HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, KEY_WIDTH: tl.constexpr,
    VALUE_WIDTH: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = index // WIDTH
    lane = index % WIDTH
    head = row % HEADS
    token = row // HEADS
    key_head = head // (HEADS // KEY_HEADS)
    valid = row < size
    coefficient = tl.load(beta + row, valid, 0).to(tl.float32)
    decay = tl.exp(tl.load(gate + row, valid, 0).to(tl.float32))
    key_mask = valid & (lane < KEY_WIDTH)
    value_mask = valid & (lane < VALUE_WIDTH)
    key = tl.load(keys + (token * KEY_HEADS + key_head) * KEY_WIDTH + lane, key_mask, 0)
    value = tl.load(values + row * VALUE_WIDTH + lane, value_mask, 0)
    tl.store(weighted_keys + row * KEY_WIDTH + lane,
             (key.to(tl.float32) * coefficient) * decay, key_mask)
    tl.store(weighted_values + row * VALUE_WIDTH + lane,
             value.to(tl.float32) * coefficient, value_mask)


@triton.jit
def _apply_inverse(
    inverse, weighted, output, offsets, chunks, length,
    HEADS: tl.constexpr, WIDTH: tl.constexpr, CHUNK: tl.constexpr,
    TILE: tl.constexpr, VARLEN: tl.constexpr,
):
    chunk_id = tl.program_id(0)
    batch_head = tl.program_id(1)
    head = batch_head % HEADS
    if VARLEN:
        sequence = tl.load(chunks + 2 * chunk_id).to(tl.int32)
        chunk = tl.load(chunks + 2 * chunk_id + 1).to(tl.int32)
        start = tl.load(offsets + sequence).to(tl.int32) + chunk * CHUNK
        end = tl.load(offsets + sequence + 1).to(tl.int32)
    else:
        batch = batch_head // HEADS
        start = batch * length + chunk_id * CHUNK
        end = (batch + 1) * length

    width_tiles = tl.cdiv(WIDTH, TILE)
    block = tl.program_id(2)
    i = start + (block // width_tiles) * TILE + tl.arange(0, TILE)
    j = (block % width_tiles) * TILE + tl.arange(0, TILE)
    i_head = i.to(tl.int64) * HEADS + head
    acc = tl.zeros((TILE, TILE), dtype=tl.float32)
    for block_k in range(tl.cdiv(CHUNK, TILE)):
        k = block_k * TILE + tl.arange(0, TILE)
        k_head = (start.to(tl.int64) + k) * HEADS + head
        lhs = tl.load(inverse + i_head[:, None] * CHUNK + k[None, :],
                      (i[:, None] < end) & (k[None, :] < CHUNK), 0)
        rhs = tl.load(weighted + k_head[:, None] * WIDTH + j[None, :],
                      (start + k[:, None] < end) & (k[:, None] < CHUNK)
                      & (j[None, :] < WIDTH), 0)
        acc += tl.dot(lhs, rhs)
    tl.store(output + i_head[:, None] * WIDTH + j[None, :], acc,
             (i[:, None] < end) & (j[None, :] < WIDTH))


def recompute_w_u_fwd(k, v, beta, g_cumsum, A, cu_seqlens, chunk_indices=None):
    batch, length, key_heads, key_width = k.shape
    heads, value_width = v.shape[-2:]
    chunk_size = A.shape[-1]
    tile = 32
    if heads % key_heads or chunk_size % tile:
        raise ValueError("CoreX WY requires grouped heads and aligned time tiles")
    if k.dtype != v.dtype or A.dtype != k.dtype:
        raise ValueError("CoreX WY requires the inverse and operands to share a dtype")
    if not all(t.is_contiguous() for t in (k, v, beta, g_cumsum, A)):
        raise ValueError("CoreX WY requires contiguous inputs")
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    n_chunks = triton.cdiv(length, chunk_size) if cu_seqlens is None else len(chunk_indices)

    w = k.new_empty(batch, length, heads, key_width)
    u = torch.empty_like(v)
    if not n_chunks:
        return w, u
    weighted_keys = torch.empty_like(w)
    weighted_values = torch.empty_like(u)
    rows = batch * length * heads
    width = max(key_width, value_width)
    block = 256
    _weight_operands[(triton.cdiv(rows * width, block),)](
        k, v, beta, g_cumsum, weighted_keys, weighted_values, rows,
        heads, key_heads, key_width, value_width, width, block,
        num_warps=4, num_stages=1,
    )
    for weighted, out, dimension in (
        (weighted_keys, w, key_width), (weighted_values, u, value_width)
    ):
        grid = (n_chunks, batch * heads, (chunk_size // tile) * triton.cdiv(dimension, tile))
        _apply_inverse[grid](
            A, weighted, out, cu_seqlens, chunk_indices, length,
            heads, dimension, chunk_size, tile, cu_seqlens is not None,
            num_warps=4, num_stages=1,
        )
    return w, u
