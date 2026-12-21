"""Optional FP32 Q/K precomputation for CoreX GDN recurrence."""
import os

import torch

from vllm.triton_utils import tl, triton


_ENABLED = os.environ.get("BF_GDN_PREFILL_PRECOMPUTE_QK") == "1"


@triton.jit
def _precompute_qk(
    Q, K, Q_FP32, K_FP32,
    H: tl.constexpr, KD: tl.constexpr, BK: tl.constexpr, NORMALIZE: tl.constexpr,
):
    token = tl.program_id(0)
    key_head = tl.program_id(1)
    ki = tl.arange(0, BK)
    offset = (token * H + key_head) * KD + ki
    q = tl.load(Q + offset, ki < KD, 0).to(tl.float32)
    if NORMALIZE:
        k = tl.load(K + offset, ki < KD, 0).to(tl.float32)
        q *= tl.rsqrt(tl.sum(q * q, 0) + 1e-6)
        k *= tl.rsqrt(tl.sum(k * k, 0) + 1e-6)
        tl.store(K_FP32 + offset, k, ki < KD)
    q *= KD ** -0.5
    tl.store(Q_FP32 + offset, q, ki < KD)


@triton.jit
def _prefill(
    Q, K, V, G, BETA, INITIAL, OUTPUT, FINAL, OFFSETS,
    T: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, KD: tl.constexpr,
    VD: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr, NORMALIZE: tl.constexpr,
    PRECOMPUTED: tl.constexpr,
):
    sequence = tl.program_id(0)
    head = tl.program_id(1)
    key_head = head // (HV // H)
    ki = tl.arange(0, BK)
    vi = tl.program_id(2) * BV + tl.arange(0, BV)
    if OFFSETS is None:
        begin = sequence * T
        end = begin + T
    else:
        begin = tl.load(OFFSETS + sequence).to(tl.int32)
        end = tl.load(OFFSETS + sequence + 1).to(tl.int32)
    state_offset = ((sequence * HV + head) * VD + vi[:, None]) * KD + ki[None, :]
    state_mask = (vi[:, None] < VD) & (ki[None, :] < KD)
    state = tl.load(INITIAL + state_offset, state_mask, 0).to(tl.float32)
    for token in range(begin, end):
        qk_offset = (token * H + key_head) * KD + ki
        q = tl.load(Q + qk_offset, ki < KD, 0).to(tl.float32)
        k = tl.load(K + qk_offset, ki < KD, 0).to(tl.float32)
        if not PRECOMPUTED:
            if NORMALIZE:
                q *= tl.rsqrt(tl.sum(q * q, 0) + 1e-6)
                k *= tl.rsqrt(tl.sum(k * k, 0) + 1e-6)
            q *= KD ** -0.5
        scalar_offset = token * HV + head
        value_offset = scalar_offset * VD + vi
        v = tl.load(V + value_offset, vi < VD, 0).to(tl.float32)
        state *= tl.exp(tl.load(G + scalar_offset).to(tl.float32))
        delta = (v - tl.sum(state * k[None, :], 1)) * tl.load(BETA + scalar_offset).to(tl.float32)
        state += delta[:, None] * k[None, :]
        tl.store(OUTPUT + value_offset, tl.sum(state * q[None, :], 1), vi < VD)
    tl.store(FINAL + state_offset, state, state_mask)


def prefill(
    q, k, v, g, beta, initial_state, output_final_state, offsets, normalize, output_buffer,
    *, precompute_qk=None,
):
    batch, tokens, heads, key_dim = k.shape
    value_heads, value_dim = v.shape[-2:]
    sequences = batch if offsets is None else offsets.numel() - 1
    expected = (sequences, value_heads, value_dim, key_dim)
    if tuple(initial_state.shape) != expected or value_heads % heads:
        raise ValueError(f"Invalid gated-delta initial state: {initial_state.shape} for {expected}")
    output = torch.empty_like(v, memory_format=torch.contiguous_format)
    final = torch.empty_like(initial_state, memory_format=torch.contiguous_format)
    # A single long recurrence otherwise exposes only 48 workgroups on TP8.
    # Smaller value tiles increase parallelism while preserving the state math.
    value_tile = 4 if sequences == 1 and tokens >= 1024 else 16
    k_block = triton.next_power_of_2(key_dim)
    q, k = q.contiguous(), k.contiguous()
    precomputed = (precompute_qk if precompute_qk is not None else _ENABLED) and tokens >= 1024
    if precomputed:
        q_fp32 = torch.empty_like(q, dtype=torch.float32)
        k_prepared = torch.empty_like(k, dtype=torch.float32) if normalize else k
        _precompute_qk[(batch * tokens, heads)](
            q, k, q_fp32, k_prepared, heads, key_dim, k_block, normalize, num_warps=2,
        )
        q, k = q_fp32, k_prepared
    _prefill[(sequences, value_heads, triton.cdiv(value_dim, value_tile))](
        q, k, v.contiguous(), g.contiguous(), beta.contiguous(),
        initial_state.contiguous(), output, final, offsets, tokens, heads, value_heads,
        key_dim, value_dim, k_block, value_tile, normalize, precomputed,
        num_warps=2,
    )
    if output_buffer is not None:
        output_buffer.reshape(-1)[:output.numel()].copy_(output.reshape(-1))
    return output, final if output_final_state else None
