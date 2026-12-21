# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select BF16 QSA scores with the CoreX Torch TopK ordering."""
import torch
import triton
import triton.language as tl


@triton.jit
def _ordered_bits(x):
    bits = x.to(tl.uint16, bitcast=True).to(tl.uint32)
    is_nan = (bits & 0x7FFF) > 0x7F80
    return tl.where(is_nan, 0xFFFF, bits ^ tl.where(bits & 0x8000, 0xFFFF, 0x8000))


@triton.jit(do_not_specialize=["N", "TILES"])
def _tile_histogram(
    X, H, UPPER, N, B: tl.constexpr, TILES,
    LOW: tl.constexpr, BINS: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * B + tl.arange(0, B)
    keys = _ordered_bits(tl.load(X + row * N + col, col < N, 0))
    if LOW:
        bucket = tl.load(UPPER + row)
        mask = (col < N) & ((keys >> 8) == bucket)
        digit = keys & 255
    else:
        mask = col < N
        digit = keys >> 8
    # Values outside the histogram range contribute to no bucket.
    hist = tl.histogram(tl.where(mask, digit, BINS).to(tl.int32), BINS)
    bins = tl.arange(0, BINS)
    tl.store(H + (row * TILES + tile) * BINS + bins, hist)


@triton.jit(do_not_specialize=["TILES"])
def _reduce_histogram(
    HIST, UPPER, RANK, THRESHOLD, TILES, BT: tl.constexpr,
    K: tl.constexpr, LOW: tl.constexpr, BINS: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.arange(0, BT)
    descending_bin = BINS - 1 - tl.arange(0, BINS)
    h = tl.load(
        HIST + (row * TILES + tile[:, None]) * BINS + descending_bin[None, :],
        tile[:, None] < TILES,
        0,
    )
    hist = tl.sum(h, 0)
    prefix = tl.cumsum(hist, 0)
    rank = K if not LOW else tl.load(RANK + row)
    is_rank = (prefix >= rank) & (prefix - hist < rank)
    chosen_bin = tl.max(tl.where(is_rank, descending_bin, 0), 0)
    if LOW:
        threshold = tl.load(UPPER + row) * 256 + chosen_bin
        tl.store(THRESHOLD + row, threshold)
    else:
        remaining = rank - tl.sum(tl.where(is_rank, prefix - hist, 0), 0)
        tl.store(UPPER + row, chosen_bin)
        tl.store(RANK + row, remaining)


@triton.jit(do_not_specialize=["N", "TILES"])
def _gather_counts(X, THRESH, COUNTS, N, B: tl.constexpr, TILES):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * B + tl.arange(0, B)
    in_range = col < N
    value = _ordered_bits(tl.load(X + row * N + col, in_range, 0))
    threshold = tl.load(THRESH + row)
    offset = (row * TILES + tile) * 2
    tl.store(COUNTS + offset, tl.sum((in_range & (value > threshold)).to(tl.int32), 0))
    tl.store(COUNTS + offset + 1, tl.sum((in_range & (value == threshold)).to(tl.int32), 0))


@triton.jit(do_not_specialize=["N", "TILES"])
def _gather(
    X, THRESH, COUNTS, VALUES, INDICES, N, K: tl.constexpr,
    B: tl.constexpr, BT: tl.constexpr, TILES,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * B + tl.arange(0, B)
    in_range = col < N
    x = tl.load(X + row * N + col, in_range, 0)
    value = _ordered_bits(x)
    threshold = tl.load(THRESH + row)
    offsets = tl.arange(0, BT)
    offset = (row * TILES + offsets) * 2
    gt_count = tl.load(COUNTS + offset, offsets < TILES, 0)
    eq_count = tl.load(COUNTS + offset + 1, offsets < tile, 0)
    gt = in_range & (value > threshold)
    eq = in_range & (value == threshold)
    prior_gt = tl.sum(tl.where(offsets < tile, gt_count, 0), 0)
    prior_eq = tl.sum(gt_count, 0) + tl.sum(eq_count, 0)
    index = tl.where(gt, prior_gt + tl.cumsum(gt.to(tl.int32), 0) - 1,
                     prior_eq + tl.cumsum(eq.to(tl.int32), 0) - 1)
    write = (gt | eq) & (index < K)
    tl.store(VALUES + row * K + index, x, write)
    tl.store(INDICES + row * K + index, col, write)


def select_bf16_qsa_blocks(x: torch.Tensor, k: int) -> torch.Tensor:
    """Return the same ordered indices as CoreX BF16 TopK on long rows."""
    tile = 2048
    rows, width = x.shape
    tiles = triton.cdiv(width, tile)
    tile_pow2 = 32
    hist = torch.empty((rows, tiles, 256), dtype=torch.int32, device=x.device)
    upper, rank, threshold = [
        torch.empty((rows,), dtype=torch.int32, device=x.device) for _ in range(3)
    ]
    for low in (False, True):
        _tile_histogram[(rows, tiles)](x, hist, upper, width, tile, tiles, low, 256, num_warps=8)
        _reduce_histogram[(rows,)](hist, upper, rank, threshold, tiles, tile_pow2, k, low, 256, num_warps=8)
    counts = hist.view(-1)[: rows * tiles * 2]
    values = torch.empty((rows, k), dtype=x.dtype, device=x.device)
    indices = torch.empty((rows, k), dtype=torch.int32, device=x.device)
    _gather_counts[(rows, tiles)](x, threshold, counts, width, tile, tiles, num_warps=8)
    _gather[(rows, tiles)](x, threshold, counts, values, indices, width, k, tile, tile_pow2, tiles, num_warps=8)
    # Torch gathers scores above the cutoff in logical-column order, then
    # gathers just enough cutoff-equal scores in the same order. Preserve
    # that input to its exact BF16 TopK sort. The short row already has all
    # K values, so this step avoids the expensive wide radix passes.
    order = values.topk(k, dim=-1).indices
    return indices.gather(1, order)
