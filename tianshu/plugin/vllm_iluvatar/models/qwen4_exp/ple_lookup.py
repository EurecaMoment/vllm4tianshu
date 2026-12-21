# SPDX-License-Identifier: Apache-2.0
"""Fused native-precision PLE lookup for tensor-parallel row shards."""

import torch
import triton
import triton.language as tl


@triton.jit
def _lookup_bf16(
    IDS, WEIGHT, OUTPUT, START, END,
    WIDTH: tl.constexpr, COUNT, HEADS_PER_BLOCK: tl.constexpr,
    COLS: tl.constexpr,
):
    index = tl.program_id(0) * HEADS_PER_BLOCK + tl.arange(0, HEADS_PER_BLOCK)
    col = tl.arange(0, COLS)
    row = tl.load(IDS + index, index < COUNT, other=-1).to(tl.int64)
    owned = (index < COUNT) & (row >= START) & (row < END)
    values = tl.load(
        WEIGHT + (row[:, None] - START) * WIDTH + col[None, :],
        owned[:, None] & (col[None, :] < WIDTH),
        other=0,
    )
    tl.store(
        OUTPUT + index[:, None] * WIDTH + col[None, :],
        values,
        (index[:, None] < COUNT) & (col[None, :] < WIDTH),
    )


def lookup_bf16_shard(
    ids: torch.Tensor, weight: torch.Tensor, start: int, end: int
) -> torch.Tensor:
    """Gather exact BF16 rows and zero IDs outside this rank's interval."""
    if not ids.is_contiguous() or not weight.is_contiguous():
        raise ValueError("PLE lookup inputs must be contiguous")
    if weight.dtype != torch.bfloat16 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("PLE lookup requires BF16 weights and integer row IDs")
    mapped_host = weight.device.type == "cpu" and weight.is_pinned()
    if weight.ndim != 2 or not ids.is_cuda or (
        ids.device != weight.device and not mapped_host
    ):
        raise ValueError("PLE lookup requires device-local or pinned-host weights")
    if not 0 <= end - start <= weight.shape[0]:
        raise ValueError("PLE vocabulary interval exceeds the local weight table")
    width = weight.shape[1]
    output = torch.empty((*ids.shape, width), dtype=weight.dtype, device=ids.device)
    count = ids.numel()
    if count:
        heads_per_block = 4
        _lookup_bf16[(triton.cdiv(count, heads_per_block),)](
            ids, weight, output, start, end, width, count, heads_per_block,
            triton.next_power_of_2(width), num_warps=4,
        )
    return output
