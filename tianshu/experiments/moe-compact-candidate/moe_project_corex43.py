"""BF16 expert projection for the legacy CoreX Triton compiler."""
import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _project(
    X, W, Y, SCORES, ORDER, EXPERTS, PADDED, INVERSE,
    N: tl.constexpr, K: tl.constexpr, ROUTES: tl.constexpr,
    TOP_K: tl.constexpr, ALIGNED: tl.constexpr, WEIGHTED: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    block = tl.program_id(0)
    block_n = tl.program_id(1)
    row = tl.arange(0, BM)
    col = block_n * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    if ALIGNED:
        valid_block = block * BM < tl.load(PADDED)
        route = tl.load(ORDER + block * BM + row, valid_block, ROUTES)
    else:
        valid_block = block < ROUTES
        route = tl.where(row == 0, block, ROUTES)
    expert = tl.load(EXPERTS + block, valid_block, -1)
    active = (route < ROUTES) & (route >= 0)
    if valid_block and expert >= 0:
        x_base = X + (route // TOP_K)[:, None] * K
        w_base = W + expert * N * K + col[None, :] * K
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for block_k in range(triton.cdiv(K, BK)):
            offset_k = block_k * BK + k
            x = tl.load(x_base + offset_k[None, :],
                        active[:, None] & (offset_k[None, :] < K), 0)
            w = tl.load(w_base + offset_k[:, None],
                        (offset_k[:, None] < K) & (col[None, :] < N), 0)
            acc += tl.dot(x, w)
        if WEIGHTED:
            score = tl.load(SCORES + route, active, 0).to(tl.float32)
            acc *= score[:, None]
        if ALIGNED:
            offset = block * BM + row + 1
            tl.store(Y + offset[:, None] * N + col[None, :], acc, col[None, :] < N)
        else:
            # Direct dispatch defines only row 0. Its address is affine in
            # the launch block and does not depend on gathered routing IDs.
            offset = block + row
            tl.store(Y + offset[:, None] * N + col[None, :],
                     acc, (row[:, None] == 0) & (col[None, :] < N))
        if ALIGNED:
            if block_n == 0:
                tl.store(INVERSE + route, offset, active)
    elif valid_block:
        if ALIGNED:
            offset = block * BM + row + 1
            tl.store(Y + offset[:, None] * N + col[None, :], 0, col[None, :] < N)
        else:
            tl.store(Y + block * N + col, 0, col < N)
        if ALIGNED:
            if block_n == 0:
                tl.store(INVERSE + route, offset, active)


def project(x, weight, output, scores, order, experts, padded, weighted, top_k, block_m):
    n, k = weight.shape[-2:]
    routes = x.shape[0] * top_k
    block_n = 64
    block_k = 64 if k % 64 == 0 else 32
    if order is None:
        _project[(routes, triton.cdiv(n, block_n))](
            x, weight, output, scores, None, experts, padded, None,
            n, k, routes, top_k, False, weighted, block_m, block_n, block_k,
            num_warps=4,
        )
        return
    # Preserve the aligned scatter workaround for routed blocks whose rows
    # belong to different tokens.
    tmp = torch.empty((experts.numel() * block_m + 1, n), device=x.device, dtype=output.dtype)
    tmp[0].zero_()
    inverse = torch.zeros(routes, device=x.device, dtype=torch.int32)
    _project[(experts.numel(), triton.cdiv(n, block_n))](
        x, weight, tmp, scores, order, experts, padded, inverse, n, k, routes, top_k,
        order is not None, weighted, block_m, block_n, block_k, num_warps=4,
    )


    torch.index_select(tmp, 0, inverse, out=output.view(routes, n))
