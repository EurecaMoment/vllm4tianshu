"""CoreX BF16 HC tail: SiLU -> up projection -> gated stream mean.

This is an isolated candidate, not an enabled production backend. One program
keeps a low-rank activation and consumes four BF16 matrix projections in turn;
the 8192-wide gate and the intermediate SiLU tensor are never materialized.
The original BF16 rounding after SiLU and after the linear projection remains.
The four HC branches are added in the same order as hc_corex43._mix.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _silu_up_mix(
    X, LOW, UP, OUT, GATE,
    M: tl.constexpr, LOW_STRIDE: tl.constexpr,
    H: tl.constexpr, K: tl.constexpr, GROUPS: tl.constexpr,
    BM: tl.constexpr, BH: tl.constexpr, DEBUG_GATE: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BH + tl.arange(0, BH)
    rank = tl.arange(0, K)

    # The input is the BF16 down-projection result, possibly a view into the
    # padded [lowrank, injection, pad] merged projection. Keep its row stride.
    raw = tl.load(
        LOW + row[:, None] * LOW_STRIDE + rank[None, :],
        row[:, None] < M, 0,
    ).to(tl.float32) / GROUPS
    activated = (raw * (1.0 / (1.0 + tl.exp(-raw)))).to(tl.bfloat16)
    result = tl.zeros((BM, BH), tl.float32)

    # Each branch's matrix output rounds to BF16 before sigmoid, as the
    # original Linear -> hc_gate_mix chain does. Do not use an FP32 epilogue
    # directly in the sigmoid, and do not fold the sum with an HC tree reduce.
    for branch in tl.static_range(GROUPS):
        output_row = branch * H + col
        weight = tl.load(
            UP + output_row[None, :] * K + rank[:, None],
            col[None, :] < H, 0,
        )
        projected = tl.dot(activated, weight).to(tl.bfloat16)
        gate = projected.to(tl.float32)
        values = tl.load(
            X + row[:, None] * (GROUPS * H) + output_row[None, :],
            (row[:, None] < M) & (col[None, :] < H), 0,
        ).to(tl.float32)
        result += values * (1.0 / (1.0 + tl.exp(-gate)))
        if DEBUG_GATE:
            tl.store(
                GATE + row[:, None] * (GROUPS * H) + output_row[None, :],
                projected,
                (row[:, None] < M) & (col[None, :] < H),
            )
    tl.store(
        OUT + row[:, None] * H + col[None, :], result / GROUPS,
        (row[:, None] < M) & (col[None, :] < H),
    )


def supported(x, low, up, groups):
    return (
        not hasattr(tl, "make_tensor_descriptor")
        and groups == 4
        and x.ndim == low.ndim == up.ndim == 2
        and x.is_cuda and low.is_cuda and up.is_cuda
        and x.device == low.device == up.device
        and x.dtype == low.dtype == up.dtype == torch.bfloat16
        and x.shape[0] in (1, 2, 16, 32)
        and low.shape == (x.shape[0], 256)
        and x.shape[1] == 8192
        and up.shape == (8192, 256)
        and x.is_contiguous() and up.is_contiguous()
        and low.stride(1) == 1
        and low.stride(0) >= 256
    )


def silu_up_mix(x, low, up, groups=4, *, block_h=16, debug_gate=False):
    """Return None outside the narrowly validated Qwen4-35B HC geometry.

    A caller must retain the original path when None is returned. block_h is
    exposed for the isolated operator sweep, not for production auto-tuning.
    """
    if not supported(x, low, up, groups):
        return None
    if block_h not in (16, 32, 64):
        raise ValueError("block_h must be 16, 32, or 64")
    rows, hyper_width = x.shape
    width = hyper_width // groups
    output = torch.empty((rows, width), dtype=x.dtype, device=x.device)
    gates = torch.empty_like(x) if debug_gate else output
    _silu_up_mix[(triton.cdiv(rows, 16), triton.cdiv(width, block_h))](
        x, low, up, output, gates, rows, low.stride(0),
        width, low.shape[1], groups, 16, block_h, debug_gate,
        num_warps=4, enable_fp_fusion=False,
    )
    return (output, gates) if debug_gate else output
