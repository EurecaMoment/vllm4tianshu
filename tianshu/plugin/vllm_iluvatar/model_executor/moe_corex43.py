"""GPU tensor implementations of the BF16 expert dispatch operations."""
import torch
from vllm.triton_utils import tl, triton


def align(topk_ids, num_experts, block_size, sorted_ids, expert_ids, total, expert_map, scatter):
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
