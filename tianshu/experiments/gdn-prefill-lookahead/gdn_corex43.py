"""Optional lookahead loads for the CoreX FP32 gated-delta recurrence."""
import os
import torch

from vllm.triton_utils import tl, triton


_LOOKAHEAD = os.environ.get("BF_GDN_PREFILL_LOOKAHEAD") == "1"


@triton.jit
def _load_next(Q, K, V, G, BETA, token, end, head, key_head, ki, vi,
               H: tl.constexpr, HV: tl.constexpr, KD: tl.constexpr, VD: tl.constexpr):
    active = token < end
    qk_offset = (token * H + key_head) * KD + ki
    scalar_offset = token * HV + head
    value_offset = scalar_offset * VD + vi
    q = tl.load(Q + qk_offset, active & (ki < KD), 0)
    k = tl.load(K + qk_offset, active & (ki < KD), 0)
    v = tl.load(V + value_offset, active & (vi < VD), 0)
    g = tl.load(G + scalar_offset, active, 0)
    beta = tl.load(BETA + scalar_offset, active, 0)
    return q, k, v, g, beta


@triton.jit
def _prefill_lookahead(
    Q, K, V, G, BETA, INITIAL, OUTPUT, FINAL, OFFSETS,
    T: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, KD: tl.constexpr,
    VD: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,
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
    next_q, next_k, next_v, next_g, next_beta = _load_next(
        Q, K, V, G, BETA, begin, end, head, key_head, ki, vi, H, HV, KD, VD,
    )
    for token in range(begin, end):
        q = next_q.to(tl.float32)
        k = next_k.to(tl.float32)
        v = next_v.to(tl.float32)
        g = next_g.to(tl.float32)
        beta = next_beta.to(tl.float32)
        # Issue input loads for the next token before computing this update.
        next_q, next_k, next_v, next_g, next_beta = _load_next(
            Q, K, V, G, BETA, token + 1, end, head, key_head, ki, vi, H, HV, KD, VD,
        )
        value_offset = (token * HV + head) * VD + vi
        q *= KD ** -0.5
        state *= tl.exp(g)
        delta = (v - tl.sum(state * k[None, :], 1)) * beta
        state += delta[:, None] * k[None, :]
        tl.store(OUTPUT + value_offset, tl.sum(state * q[None, :], 1), vi < VD)
    tl.store(FINAL + state_offset, state, state_mask)


@triton.jit
def _prefill(
    Q, K, V, G, BETA, INITIAL, OUTPUT, FINAL, OFFSETS,
    T: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, KD: tl.constexpr,
    VD: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr, NORMALIZE: tl.constexpr,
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


def prefill(q, k, v, g, beta, initial_state, output_final_state, offsets, normalize, output_buffer, *, lookahead=None):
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
    use_lookahead = (_LOOKAHEAD if lookahead is None else lookahead) and not normalize and tokens >= 1024
    grid = (sequences, value_heads, triton.cdiv(value_dim, value_tile))
    kernel = _prefill_lookahead if use_lookahead else _prefill
    normalize_arg = () if use_lookahead else (normalize,)
    kernel[grid](
        q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous(),
        initial_state.contiguous(), output, final, offsets, tokens, heads, value_heads,
        key_dim, value_dim, triton.next_power_of_2(key_dim), value_tile, *normalize_arg,
        num_warps=2,
    )
    if output_buffer is not None:
        output_buffer.reshape(-1)[:output.numel()].copy_(output.reshape(-1))
    return output, final if output_final_state else None
