"""FP32 gated-delta recurrence for CoreX compilers without FLA's dot layout."""
import torch

from vllm.triton_utils import tl, triton
from vllm.third_party.flash_linear_attention.ops.op import exp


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


def prefill(q, k, v, g, beta, initial_state, output_final_state, offsets, normalize, output_buffer):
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
    _prefill[(sequences, value_heads, triton.cdiv(value_dim, value_tile))](
        q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous(),
        initial_state.contiguous(), output, final, offsets, tokens, heads, value_heads,
        key_dim, value_dim, triton.next_power_of_2(key_dim), value_tile, normalize,
        num_warps=2,
    )
    if output_buffer is not None:
        output_buffer.reshape(-1)[:output.numel()].copy_(output.reshape(-1))
    return output, final if output_final_state else None


@triton.jit
def _verify(
    Q, K, V, A, B, A_LOG, DT_BIAS, STATE, OUTPUT, OFFSETS, SLOTS, ACCEPTED,
    H: tl.constexpr, HV: tl.constexpr, KD: tl.constexpr, VD: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr, STATE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr, SLOT_TOKEN_STRIDE: tl.constexpr,
    SLOT_WIDTH: tl.constexpr,
    Q_ROW: tl.constexpr, K_ROW: tl.constexpr, V_ROW: tl.constexpr,
    A_ROW: tl.constexpr, B_ROW: tl.constexpr,
):
    combined = tl.program_id(1)
    request = combined // HV
    head = combined % HV
    key_head = head // (HV // H)
    ki = tl.arange(0, BK)
    vi = tl.program_id(0) * BV + tl.arange(0, BV)
    if OFFSETS is None:
        begin = request
        end = request + 1
    else:
        begin = tl.load(OFFSETS + request).to(tl.int32)
        end = tl.load(OFFSETS + request + 1).to(tl.int32)
    slot_row = SLOTS + request * SLOT_STRIDE
    if begin < end:
        if ACCEPTED is None:
            resume = 0
        else:
            resume = tl.load(ACCEPTED + request).to(tl.int32) - 1
        read_slot = tl.load(
            slot_row + resume * SLOT_TOKEN_STRIDE,
            (resume >= 0) & (resume < SLOT_WIDTH),
            0,
        ).to(tl.int64)
        state_offset = (head * VD + vi[:, None]) * KD + ki[None, :]
        state_mask = (vi[:, None] < VD) & (ki[None, :] < KD)
        state = tl.load(
            STATE + read_slot * STATE_STRIDE + state_offset,
            state_mask & (read_slot > 0), 0,
        ).to(tl.float32)
        log_rate = tl.load(A_LOG + head).to(tl.float32)
        bias = tl.load(DT_BIAS + head).to(tl.float32)
        for token in range(begin, end):
            qk_column = key_head * KD + ki
            q = tl.load(Q + token * Q_ROW + qk_column, ki < KD, 0).to(tl.float32)
            k = tl.load(K + token * K_ROW + qk_column, ki < KD, 0).to(tl.float32)
            q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6)
            q *= KD ** -0.5
            k = k / tl.sqrt(tl.sum(k * k, 0) + 1e-6)
            x = tl.load(A + token * A_ROW + head).to(tl.float32) + bias
            decay = -tl.exp(log_rate) * tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
            beta = tl.sigmoid(tl.load(B + token * B_ROW + head).to(tl.float32))
            value_column = head * VD + vi
            value_offset = token * HV * VD + value_column
            v = tl.load(V + token * V_ROW + value_column, vi < VD, 0).to(tl.float32)
            state *= exp(decay)
            v -= tl.sum(state * k[None, :], 1)
            v *= beta
            state += v[:, None] * k[None, :]
            write_slot = tl.load(
                slot_row + (token - begin) * SLOT_TOKEN_STRIDE,
                token - begin < SLOT_WIDTH,
                0,
            ).to(tl.int64)
            tl.store(
                STATE + write_slot * STATE_STRIDE + state_offset,
                state, state_mask & (write_slot > 0) & (read_slot > 0),
            )
            tl.store(
                OUTPUT + value_offset,
                tl.where(read_slot > 0, tl.sum(state * q[None, :], 1), 0),
                vi < VD,
            )


def verify(a_log, a, b, dt_bias, q, k, v, state, offsets, slots, accepted, *, out=None):
    """Run speculative GDN from the previous accepted slot and save each prefix."""
    assert slots.ndim == 2 and slots.shape[1] > 0
    _, _, key_heads, key_dim = k.shape
    value_heads, value_dim = v.shape[-2:]
    # Q, K and V may be views into the same packed convolution output.
    if (
        q.stride()[-2:] != (key_dim, 1)
        or k.stride()[-2:] != (key_dim, 1)
        or v.stride()[-2:] != (value_dim, 1)
        or a.stride(-1) != 1
        or b.stride(-1) != 1
    ):
        q, k, v, a, b = (tensor.contiguous() for tensor in (q, k, v, a, b))
    output = torch.empty_like(v, memory_format=torch.contiguous_format) if out is None else out
    value_tile = min(triton.next_power_of_2(value_dim), 32)
    requests = slots.shape[0] if offsets is None else offsets.numel() - 1
    _verify[(triton.cdiv(value_dim, value_tile), requests * value_heads)](
        q, k, v, a, b,
        a_log, dt_bias, state, output, offsets, slots, accepted,
        key_heads, value_heads, key_dim, value_dim, triton.next_power_of_2(key_dim),
        value_tile, state.stride(0), *slots.stride(), slots.shape[1],
        q.stride(1), k.stride(1), v.stride(1), a.stride(0), b.stride(0),
        num_warps=1,
        num_stages=3,
    )
    return output, state


# Exact-layout staging dispatch. The complete production source above is kept
# verbatim, including all decode/verify functions and their original arithmetic.
from contextlib import contextmanager
from contextvars import ContextVar
from vllm.logger import init_logger

_exact_gdn_logger = init_logger(__name__)
_PURE_PREFILL = ContextVar("corex_exact_gdn_pure_prefill", default=False)
_exact_prefill_reference = prefill


def metadata_is_pure_prefill(metadata):
    return (getattr(metadata, "num_prefills", None) == 1
            and getattr(metadata, "num_decodes", None) == 0
            and getattr(metadata, "num_spec_decodes", 0) == 0)

@contextmanager
def exact_prefill_scope(metadata):
    """Optional call-site hook around the real prefill call, never around decode."""
    token = _PURE_PREFILL.set(metadata_is_pure_prefill(metadata))
    try:
        yield
    finally:
        _PURE_PREFILL.reset(token)

@triton.jit
def _prefill_head_major(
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
    for token in range(begin, end):
        qk_offset = (key_head * T + token) * KD + ki
        q = tl.load(Q + qk_offset, ki < KD, 0).to(tl.float32)
        k = tl.load(K + qk_offset, ki < KD, 0).to(tl.float32)
        q *= KD ** -0.5
        scalar_offset = head * T + token
        value_offset = scalar_offset * VD + vi
        v = tl.load(V + value_offset, vi < VD, 0).to(tl.float32)
        state *= tl.exp(tl.load(G + scalar_offset).to(tl.float32))
        delta = (v - tl.sum(state * k[None, :], 1)) * tl.load(BETA + scalar_offset).to(tl.float32)
        state += delta[:, None] * k[None, :]
        output_offset = (token * HV + head) * VD + vi
        tl.store(OUTPUT + output_offset, tl.sum(state * q[None, :], 1), vi < VD)
    tl.store(FINAL + state_offset, state, state_mask)

def _exact_eligible(q, k, v, g, beta, state, offsets, normalize, pure_prefill):
    return (pure_prefill is True and normalize is False and q.is_cuda
            and q.ndim == k.ndim == v.ndim == 4 and q.shape == k.shape
            and q.shape[0] == 1 and q.shape[1] >= 2048
            and q.shape[2] > 0 and v.shape[2] % q.shape[2] == 0
            and q.shape[-1] == v.shape[-1] == 128
            and v.shape[:2] == q.shape[:2]
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and state.dtype == g.dtype == beta.dtype == torch.float32
            and state.shape == (1, v.shape[2], 128, 128)
            and g.shape == beta.shape == (1, q.shape[1], v.shape[2])
            and (offsets is None or offsets.numel() == 2))

def _exact_launch(q, k, v, g, beta, state, offsets, output_buffer):
    if triton is None:
        raise RuntimeError("CoreX Triton is required for the opt-in head-major path")
    _, tokens, heads, key_dim = k.shape
    value_heads, value_dim = v.shape[-2:]
    tensors = [x.flatten(0, 1).transpose(0, 1).contiguous() for x in (q, k, v, g, beta)]
    output = torch.empty_like(v, memory_format=torch.contiguous_format)
    final = torch.empty_like(state, memory_format=torch.contiguous_format)
    # Match production's exact footprint, including 512..1023 using BV16.
    value_tile = 4 if tokens >= 1024 else 16
    _prefill_head_major[(1, value_heads, triton.cdiv(value_dim, value_tile))](
        *tensors, state.contiguous(), output, final, offsets,
        tokens, heads, value_heads, key_dim, value_dim,
        triton.next_power_of_2(key_dim), value_tile, num_warps=2,
    )
    if output_buffer is not None:
        output_buffer.reshape(-1)[:output.numel()].copy_(output.reshape(-1))
    return output, final

def prefill(q, k, v, g, beta, initial_state, output_final_state, offsets, normalize, output_buffer):
    if not _exact_eligible(q, k, v, g, beta, initial_state, offsets, normalize,
                           _PURE_PREFILL.get()):
        return _exact_prefill_reference(q, k, v, g, beta, initial_state,
                                        output_final_state, offsets, normalize, output_buffer)
    output, state = _exact_launch(q, k, v, g, beta, initial_state, offsets, output_buffer)
    _exact_gdn_logger.info_once(
        "CoreX exact GDN head-major HIT: pure single prefill, rows>=2048, "
        "normalize=False, original FP32 recurrence/warp/reduction"
    )
    return output, state if output_final_state else None
