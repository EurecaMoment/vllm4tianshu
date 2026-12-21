"""BF16 PLE operations for the CoreX runtime without ixformer Qwen kernels."""

import torch
import torch.nn.functional as F

from vllm.triton_utils import tl, triton


def ngram_ids(ids, offsets, context, multipliers, vocab_sizes, head_offsets, eos):
    ids = ids.reshape(-1).long()
    rows = torch.arange(ids.numel(), device=ids.device)
    req = torch.bucketize(rows, offsets[1:].long(), right=True).clamp_max(context.shape[0] - 1)
    relative = rows - offsets[req]

    previous = torch.where(relative >= 1, ids[(rows - 1).clamp_min(0)], context[req, 1])
    previous2 = torch.where(
        relative >= 2,
        ids[(rows - 2).clamp_min(0)],
        context[req, (relative == 1).long()],
    )
    previous2 = torch.where(previous == eos, eos, previous2)
    bigram = (ids * multipliers[0]) ^ (previous * multipliers[1])
    trigram = bigram ^ (previous2 * multipliers[2])
    pair = torch.stack((bigram, trigram), dim=1)
    result = pair[:, :, None].remainder(vocab_sizes.reshape(2, -1))
    return result.flatten(1) + head_offsets


def dilated_conv(x, residual, weight, state, offsets, slots, dilation):
    if not x.shape[0]:
        return x
    if (
        x.is_cuda and x.dtype == residual.dtype == weight.dtype == state.dtype == torch.bfloat16
        and x.shape[0] <= 64 and x.is_contiguous() and residual.is_contiguous()
        and offsets.is_contiguous() and weight.stride(-1) == 1
        and state.stride(-1) == 1 and state.stride(-2) == state.size(-1)
        and state.size(-1) >= (weight.size(-1) - 1) * dilation
    ):
        return _small_conv(x, residual, weight, state, offsets, slots, dilation)
    rows = torch.arange(x.shape[0], device=x.device)
    start, end = offsets[:-1].long(), offsets[1:].long()
    req = torch.bucketize(rows, end, right=True).clamp_max(slots.numel() - 1)
    slots = slots.long()
    active = (slots[req] > 0) & (rows < end[req])
    state_len = state.shape[-1]
    history = state[slots.clamp_min(0)].transpose(1, 2)
    taps = (torch.arange(weight.shape[-1], device=x.device) - (weight.shape[-1] - 1)) * dilation
    source = rows[:, None] + taps
    local = source - start[req, None]
    prior = history[req[:, None], (local + state_len).clamp(0, state_len - 1)]
    samples = torch.where(
        (local >= 0)[..., None], x[source.clamp(0, x.shape[0] - 1)], prior,
    )
    convolved = (samples.float() * weight.T.float()).sum(1).to(x.dtype)
    out = torch.where(active[:, None], residual + F.silu(convolved), 0)

    live = (end > start) & (slots > 0)
    source = end[live, None] - state_len + torch.arange(state_len, device=x.device)
    local = source - start[live, None]
    previous = history[live].gather(
        1, (local + state_len).clamp(0, state_len - 1)[..., None].expand(-1, -1, x.shape[-1])
    )
    tail = torch.where(
        (local >= 0)[..., None], x[source.clamp(0, x.shape[0] - 1)], previous,
    )
    state[slots[live]] = tail.transpose(1, 2)
    return out

@triton.jit
def _ple_small_conv(
    X, R, W, STATE, STARTS, SLOTS, Y,
    H: tl.constexpr, STATE_LEN: tl.constexpr, STATE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr, WEIGHT_STRIDE: tl.constexpr,
    TAPS: tl.constexpr, DILATION: tl.constexpr, BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(STARTS + req)
    end = tl.load(STARTS + req + 1)
    slot = tl.load(SLOTS + req * SLOT_STRIDE)
    channel = c < H
    live = channel & (slot > 0)
    state_col = STATE + slot.to(tl.int64) * STATE_STRIDE + c * STATE_LEN
    for token in range(start, end):
        acc = tl.full((BLOCK,), 0, tl.float32)
        for tap in tl.static_range(TAPS):
            source = token - (TAPS - 1 - tap) * DILATION
            old = tl.load(state_col + (source - start + STATE_LEN),
                          live & (source < start), 0)
            fresh = tl.load(X + source * H + c, live & (source >= start), 0)
            weight = tl.load(W + c * WEIGHT_STRIDE + tap, live, 0)
            acc += tl.where(source < start, old, fresh).to(tl.float32) * weight.to(tl.float32)
        residual = tl.load(R + token * H + c, live, 0).to(tl.float32)
        conv = acc.to(tl.bfloat16).to(tl.float32)
        activated = (conv / (1.0 + tl.exp(-conv))).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + token * H + c, tl.where(slot > 0, residual + activated, 0), channel)

    if slot > 0 and end > start:
        # Positive source indices read newer history entries, so writing from
        # oldest to newest preserves the input until every dependent load.
        for t in tl.static_range(STATE_LEN):
            source = end - STATE_LEN + t
            old = tl.load(state_col + (source - start + STATE_LEN), channel & (source < start), 0)
            fresh = tl.load(X + source * H + c, channel & (source >= start), 0)
            tl.store(state_col + t, tl.where(source < start, old, fresh), channel)


def _small_conv(x, residual, weight, state, offsets, slots, dilation):
    output = torch.empty_like(x)
    width = x.shape[-1]
    _ple_small_conv[(slots.numel(), triton.cdiv(width, 128))](
        x, residual, weight, state, offsets, slots, output,
        width, state.size(-1), state.stride(0), slots.stride(0), weight.stride(0),
        weight.size(-1), dilation, 128, num_warps=4, enable_fp_fusion=False,
    )
    return output
