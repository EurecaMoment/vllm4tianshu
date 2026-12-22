# SPDX-License-Identifier: Apache-2.0
"""Stable integer expert dispatch for CoreX without a global argsort."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=['SIZE', 'SORTED_SIZE', 'EXPERT_IDS_SIZE'])
def _count_and_clear(
    IDS, MAP, COUNTS, SORTED, EXPERT_IDS, SCATTER,
    SIZE, EXPERTS: tl.constexpr, BINS: tl.constexpr,
    SORTED_SIZE, EXPERT_IDS_SIZE,
    HAS_MAP: tl.constexpr, HAS_SCATTER: tl.constexpr, TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    local = tl.arange(0, TILE)
    rows = tile * TILE + local
    if tile * TILE < SIZE:
        ids = tl.load(IDS + rows, rows < SIZE, 0)
        valid = (rows < SIZE) & (ids >= 0) & (ids < EXPERTS)
        if HAS_MAP:
            safe = tl.minimum(tl.maximum(ids, 0), EXPERTS - 1)
            valid = valid & (tl.load(MAP + safe) >= 0)
        keys = tl.where(valid, ids, EXPERTS).to(tl.int32)
        counts = tl.histogram(keys, BINS)
        bins = tl.arange(0, BINS)
        tl.store(COUNTS + tile * BINS + bins, counts)
        if HAS_SCATTER:
            tl.store(SCATTER + rows, tl.where(valid, rows, -1), rows < SIZE)
    tl.store(SORTED + rows, SIZE, rows < SORTED_SIZE)
    tl.store(EXPERT_IDS + rows, -1, rows < EXPERT_IDS_SIZE)


@triton.jit(do_not_specialize=['TILES'])
def _tile_prefixes(
    COUNTS, PREFIXES, TOTALS,
    TILES, BINS: tl.constexpr, PREFIX_TILE: tl.constexpr,
):
    expert = tl.program_id(0)
    tiles = tl.arange(0, PREFIX_TILE)
    counts = tl.load(COUNTS + tiles * BINS + expert, tiles < TILES, 0)
    inclusive = tl.cumsum(counts, 0)
    tl.store(PREFIXES + tiles * BINS + expert, inclusive - counts, tiles < TILES)
    tl.store(TOTALS + expert, tl.sum(counts, 0))


@triton.jit(do_not_specialize=['EXPERT_IDS_SIZE'])
def _expert_layout(
    TOTALS, STARTS, MAP, EXPERT_IDS, TOTAL,
    EXPERTS: tl.constexpr, BINS: tl.constexpr,
    BLOCK: tl.constexpr, EXPERT_IDS_SIZE,
    HAS_MAP: tl.constexpr,
):
    expert = tl.program_id(0)
    experts = tl.arange(0, BINS)
    counts = tl.load(TOTALS + experts, experts < EXPERTS, 0)
    blocks = (counts + BLOCK - 1) // BLOCK
    first = tl.sum(tl.where(experts < expert, blocks, 0), 0)
    count = tl.sum(tl.where(experts == expert, blocks, 0), 0)
    tl.store(STARTS + expert, first * BLOCK)
    if expert == EXPERTS - 1:
        tl.store(TOTAL, (first + count) * BLOCK)
    mapped = expert
    if HAS_MAP:
        mapped = tl.load(MAP + expert)
    local = tl.arange(0, 128)
    for chunk in range(0, tl.cdiv(count, 128)):
        rows = first + chunk * 128 + local
        tl.store(EXPERT_IDS + rows, mapped,
                 (rows < first + count) & (rows < EXPERT_IDS_SIZE))


@triton.jit
def _expert_run_lengths(left_key, left_count, right_key, right_count):
    return right_key, tl.where(
        left_key == right_key, left_count + right_count, right_count
    )


@triton.jit(do_not_specialize=['SIZE'])
def _stable_scatter(
    IDS, MAP, COUNTS, PREFIXES, STARTS, SORTED,
    SIZE, EXPERTS: tl.constexpr, BINS: tl.constexpr,
    HAS_MAP: tl.constexpr, TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    local = tl.arange(0, TILE)
    rows = tile * TILE + local
    ids = tl.load(IDS + rows, rows < SIZE, 0)
    valid = (rows < SIZE) & (ids >= 0) & (ids < EXPERTS)
    if HAS_MAP:
        safe = tl.minimum(tl.maximum(ids, 0), EXPERTS - 1)
        valid = valid & (tl.load(MAP + safe) >= 0)

    # The low bits retain each original row, so every packed key is unique.
    # Sorting within one tile therefore preserves the global stable order.
    keys = tl.where(valid, ids, EXPERTS).to(tl.int32) * TILE + local
    ordered = tl.sort(keys, descending=False)
    experts = ordered // TILE
    original_rows = tile * TILE + ordered % TILE
    _, run_lengths = tl.associative_scan(
        (experts, tl.full((TILE,), 1, tl.int32)),
        axis=0, combine_fn=_expert_run_lengths,
    )
    keep = (experts < EXPERTS) & (original_rows < SIZE)
    prior = tl.load(PREFIXES + tile * BINS + experts, keep, 0)
    starts = tl.load(STARTS + experts, keep, 0)
    positions = starts + prior + run_lengths - 1
    tl.store(SORTED + positions, original_rows, keep)


def align_counting(topk_ids, num_experts, block_size, sorted_ids, expert_ids,
                   total, expert_map, scatter):
    size = topk_ids.numel()
    bins = triton.next_power_of_2(num_experts + 1)
    tile = 256
    tiles = max(1, triton.cdiv(size, tile))
    counts = torch.empty(tiles * bins, dtype=torch.int32, device=topk_ids.device)
    prefixes = torch.empty_like(counts)
    totals = torch.empty(num_experts, dtype=torch.int32, device=topk_ids.device)
    starts = torch.empty_like(totals)
    mapping = topk_ids if expert_map is None else expert_map
    scatter_out = sorted_ids if scatter is None else scatter
    clear_tiles = max(tiles, triton.cdiv(sorted_ids.numel(), tile),
                      triton.cdiv(expert_ids.numel(), tile))
    _count_and_clear[(clear_tiles,)](
        topk_ids, mapping, counts, sorted_ids, expert_ids, scatter_out,
        size, num_experts, bins, sorted_ids.numel(), expert_ids.numel(),
        expert_map is not None, scatter is not None, tile,
        num_warps=4,
    )
    _tile_prefixes[(num_experts,)](
        counts, prefixes, totals, tiles, bins, triton.next_power_of_2(tiles),
        num_warps=4,
    )
    _expert_layout[(num_experts,)](
        totals, starts, mapping, expert_ids, total, num_experts, bins,
        block_size, expert_ids.numel(), expert_map is not None,
        num_warps=4,
    )
    _stable_scatter[(tiles,)](
        topk_ids, mapping, counts, prefixes, starts, sorted_ids,
        size, num_experts, bins, expert_map is not None, tile,
        num_warps=4,
    )

"""GPU tensor implementations of the BF16 expert dispatch operations."""
import torch
from vllm.triton_utils import tl, triton


def _align_tensor(topk_ids, num_experts, block_size, sorted_ids, expert_ids, total, expert_map, scatter):
    size = topk_ids.numel()
    indices = topk_ids.reshape(-1).long()
    valid = (indices >= 0) & (indices < num_experts)
    safe_indices = indices.clamp(0, num_experts - 1)
    if expert_map is not None:
        valid &= expert_map[safe_indices] >= 0
    invalid_expert = num_experts
    keys = torch.where(valid, indices, invalid_expert)
    counts = keys.new_zeros(num_experts + 1)
    counts.scatter_add_(0, keys, torch.ones_like(keys))
    counts = counts[:-1]
    ends = counts.cumsum(0)
    block_ends = ((counts + block_size - 1) // block_size).cumsum(0)
    total.copy_(block_ends[-1:] * block_size)

    rows = torch.arange(size, device=indices.device)
    ordered = keys.argsort(stable=True)
    ordered_valid = valid[ordered]
    experts = safe_indices[ordered]
    orig_starts = ends - counts
    block_starts = block_ends - ((counts + block_size - 1) // block_size)
    positions = block_starts[experts] * block_size + rows - orig_starts[experts]
    invalid_positions = sorted_ids.numel() + rows
    positions = torch.where(ordered_valid, positions, invalid_positions)
    result = sorted_ids.new_full((sorted_ids.numel() + size,), size)
    result.scatter_(0, positions, ordered.to(sorted_ids.dtype))
    sorted_ids.copy_(result[:sorted_ids.numel()])

    blocks = torch.arange(expert_ids.numel(), device=indices.device)
    owners = torch.searchsorted(block_ends, blocks, right=True)
    mapped = owners if expert_map is None else expert_map[owners.clamp_max(num_experts - 1)]
    expert_ids.copy_(torch.where(owners < num_experts, mapped, -1))

    if scatter is not None:
        scatter.reshape(-1).copy_(torch.where(valid, rows, -1))


def reduce(inputs, output, topk_ids, expert_map):
    if topk_ids is not None:
        indices = topk_ids.long()
        valid = indices >= 0
        if expert_map is not None:
            valid &= expert_map[indices.clamp_min(0)] >= 0
        inputs = inputs.masked_fill(~valid.unsqueeze(-1), 0)
    torch.sum(inputs, dim=1, out=output)


@triton.jit
def _shared_gate(X, W, V, Y, K: tl.constexpr, N: tl.constexpr,
                 BX: tl.constexpr, BV: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BX)
    x = tl.load(X + row * K + i, i < K, 0).to(tl.float32)
    w = tl.load(W + i, i < K, 0).to(tl.float32)
    # Preserve the BF16 rounding of both the linear output and the sigmoid.
    logit = tl.sum(x * w, 0).to(tl.bfloat16).to(tl.float32)
    scale = (1.0 / (1.0 + tl.exp(-logit))).to(tl.bfloat16).to(tl.float32)
    j = tl.arange(0, BV)
    value = tl.load(V + row * N + j, j < N, 0).to(tl.float32)
    tl.store(Y + row * N + j, scale * value, j < N)

def apply_shared_gate(x, weight, value):
    if (
        hasattr(tl, "make_tensor_descriptor") or not x.is_cuda
        or x.dtype != torch.bfloat16 or x.dtype != weight.dtype or x.dtype != value.dtype
        or x.ndim != 2 or value.ndim != 2 or not 1 <= x.shape[0] <= 4
        or x.shape[0] != value.shape[0] or weight.shape != (1, x.shape[1])
        or not (x.is_contiguous() and weight.is_contiguous() and value.is_contiguous())
    ):
        return None
    output = torch.empty_like(value)
    k, n = x.shape[1], value.shape[1]
    _shared_gate[(x.shape[0],)](
        x, weight, value, output, k, n, triton.next_power_of_2(k),
        triton.next_power_of_2(n), num_warps=4, enable_fp_fusion=False,
    )
    return output

def align(topk_ids, num_experts, block_size, sorted_ids, expert_ids, total, expert_map, scatter):
    tensors = (topk_ids, sorted_ids, expert_ids, total)
    supported = (
        topk_ids.ndim == 2
        and topk_ids.shape[1] == 8
        and 0 < topk_ids.shape[0] <= 4096
        and num_experts == 256
        and block_size in (16, 32)
        and topk_ids.dtype == torch.int32
        and all(t.dtype == torch.int32 for t in (sorted_ids, expert_ids, total))
        and expert_map is None
        and scatter is None
        and all(t.is_cuda and t.is_contiguous() for t in tensors)
        and (expert_map is None or (expert_map.is_cuda and expert_map.is_contiguous()))
        and (scatter is None or (scatter.is_cuda and scatter.is_contiguous()))
    )
    if supported:
        return align_counting(topk_ids, num_experts, block_size, sorted_ids,
                              expert_ids, total, expert_map, scatter)
    return _align_tensor(topk_ids, num_experts, block_size, sorted_ids,
                         expert_ids, total, expert_map, scatter)
