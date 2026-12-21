"""Check cache offsets and BF16 output with the deployed QSA page geometry."""
import json

import torch
import triton

from qsa_corex43 import _resolve_cache_bases, paged_qsa


def main():
    torch.manual_seed(42)
    device = "cuda:0"
    dtype = torch.bfloat16
    page_size, page_count, width, heads = 1200, 6, 256, 8
    cache = torch.randn(page_count, page_size, 1, 2 * width, device=device, dtype=dtype)
    keys, values = cache.split(width, dim=-1)
    pages = torch.tensor([[3, 1, 5], [2, -1, 4]], device=device, dtype=torch.int32)
    rows, selected = 32, 35
    request = torch.arange(rows, device=device, dtype=torch.int32) % len(pages)
    indices = torch.randint(0, 3 * page_size, (rows, selected), device=device, dtype=torch.int32)
    indices[:, :10] = torch.tensor(
        [0, 1, 1199, 1200, 1201, 2399, 2400, 3599, 3600, -1], device=device
    )
    indices[-1] = -1
    offsets = torch.empty_like(indices)
    _resolve_cache_bases[(triton.cdiv(selected, 128), rows)](
        indices, pages, request, offsets, selected, pages.shape[1] * page_size,
        indices.stride(0), page_size, page_count, pages.shape[1], *pages.stride(),
        *keys.stride()[:2], 128, num_warps=4,
    )
    idx = indices.cpu().long()
    physical = pages.cpu().long()[request.cpu().long()[:, None], (idx // page_size).clamp(0, 2)]
    expected_offsets = physical * keys.stride(0) + (idx % page_size) * keys.stride(1)
    expected_offsets[physical < 0] = -2
    expected_offsets[(idx < 0) | (idx >= pages.shape[1] * page_size)] = -1
    offset_diff = int((offsets.cpu() != expected_offsets).sum())
    query = torch.randn(rows, heads, width, device=device, dtype=dtype)
    gate = torch.randn_like(query)
    ordinary, resolved = torch.empty_like(query), torch.empty_like(query)
    args = (query, keys, values, indices, pages, request, width ** -0.5)
    paged_qsa(*args, ordinary, gate)
    paged_qsa(*args, resolved, gate, precompute_cache_bases=True)
    count = int((ordinary.view(torch.int16) != resolved.view(torch.int16)).sum())
    print(json.dumps(dict(page_size=page_size, cache_strides=keys.stride(),
                          compared_offsets=indices.numel(), changed_offsets=offset_diff,
                          changed_bf16_values=count,
                          max_abs_error=float((ordinary.float() - resolved.float()).abs().max()))))
    return int(bool(count or offset_diff))


if __name__ == "__main__":
    raise SystemExit(main())
