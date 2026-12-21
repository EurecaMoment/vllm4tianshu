"""Fused small-batch HyperConnection operations for legacy CoreX Triton."""
import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def _normalize(X, W, Y, H: tl.constexpr, GROUPS: tl.constexpr,
               EPS: tl.constexpr, BLOCK: tl.constexpr):
    group = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offset = group * H + col
    x = tl.load(X + offset, col < H, 0).to(tl.float32)
    w = tl.load(W + (group % GROUPS) * H + col, col < H, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, axis=0) / H + EPS)
    tl.store(Y + offset, (x * scale) * (1.0 + w), col < H)


@triton.jit
def _silu(X, Y, N: tl.constexpr, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + idx, idx < N, 0).to(tl.float32) / GROUPS
    tl.store(Y + idx, x * _sigmoid(x), idx < N)


@triton.jit
def _mix(X, G, Y, H: tl.constexpr, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    result = tl.full((BLOCK,), 0, tl.float32)
    for group in tl.static_range(GROUPS):
        offset = (row * GROUPS + group) * H + col
        value = tl.load(X + offset, col < H, 0).to(tl.float32)
        gate = tl.load(G + offset, col < H, 0).to(tl.float32)
        result += value * _sigmoid(gate)
    tl.store(Y + row * H + col, result / GROUPS, col < H)


@triton.jit
def _combine(X, B, I, W, Y, Z, H: tl.constexpr, GROUPS: tl.constexpr,
             INJECTION_STRIDE: tl.constexpr, EPS: tl.constexpr,
             NORMALIZE: tl.constexpr, BLOCK: tl.constexpr):
    group = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    row = group // GROUPS
    branch = group % GROUPS
    injection = tl.load(I + row * INJECTION_STRIDE + branch).to(tl.float32)
    x = tl.load(X + group * H + col, col < H, 0).to(tl.float32)
    b = tl.load(B + row * H + col, col < H, 0).to(tl.float32)
    merged = (x + b * (2.0 * _sigmoid(injection / GROUPS))).to(tl.bfloat16)
    tl.store(Y + group * H + col, merged, col < H)
    if NORMALIZE:
        x = merged.to(tl.float32)
        w = tl.load(W + branch * H + col, col < H, 0).to(tl.float32)
        scale = tl.rsqrt(tl.sum(x * x, axis=0) / H + EPS)
        tl.store(Z + group * H + col, (x * scale) * (1.0 + w), col < H)


def eligible(x):
    return (
        x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2
        and 0 < x.shape[0] <= 64 and x.is_contiguous()
        and not hasattr(tl, "make_tensor_descriptor")
    )


def normalize(x, weight, eps, groups):
    width = x.shape[-1] // groups
    output = torch.empty_like(x)
    _normalize[(x.shape[0] * groups,)](
        x, weight, output, width, groups, eps, triton.next_power_of_2(width),
        num_warps=4, enable_fp_fusion=False,
    )
    return output


def silu(x, groups):
    output = torch.empty_like(x)
    _silu[(triton.cdiv(x.numel(), 128),)](
        x, output, x.numel(), groups, 128, num_warps=4,
    )
    return output


def mix(x, gate, groups):
    width = x.shape[-1] // groups
    output = x.new_empty((x.shape[0], width))
    _mix[(x.shape[0], triton.cdiv(width, 128))](
        x, gate, output, width, groups, 128, num_warps=4, enable_fp_fusion=False,
    )
    return output


def combine(x, block, injection, groups, weight=None, eps=0.0):
    width = x.shape[-1] // groups
    residual = torch.empty_like(x)
    normalized = torch.empty_like(x) if weight is not None else residual
    _combine[(x.shape[0] * groups,)](
        x, block, injection, residual if weight is None else weight, residual,
        normalized, width, groups, injection.stride(0), eps, weight is not None,
        triton.next_power_of_2(width), num_warps=4, enable_fp_fusion=False,
    )
    return residual, normalized
