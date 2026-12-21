"""Speculative state for CoreX QSA and PLE."""
from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass
class QSAVerificationHistory:
    keys: torch.Tensor
    positions: torch.Tensor

    @classmethod
    def allocate(cls, requests, group_size, draft_tokens, width, device):
        # A new verification may rewind a complete previous draft plus
        # the incomplete compression group preceding that draft.
        capacity = triton.next_power_of_2(group_size + 2 * (draft_tokens + 1))
        return cls(
            torch.zeros(requests, capacity, width, dtype=torch.bfloat16, device=device),
            torch.zeros(requests, capacity, 3, dtype=torch.long, device=device),
        )

    def pool(self, raw, positions, offsets, request_rows, logical, slots, group):
        pooled = torch.empty_like(raw, memory_format=torch.contiguous_format)
        thw = torch.empty_like(positions, memory_format=torch.contiguous_format)
        if raw.shape[0] == 0 or not slots.numel():
            return pooled, thw
        _pool_verified_keys[(raw.shape[0],)](
            raw, positions, offsets, request_rows, logical, slots,
            self.keys, self.positions, pooled, thw,
            raw.shape[0], slots.numel(), raw.shape[1], self.keys.shape[1],
            group, *raw.stride(), *positions.stride(), triton.next_power_of_2(raw.shape[1]),
        )
        # Commit to a position-addressed journal after reading it. Any rejected
        # suffix is unreachable from the next accepted position, and subsequent
        # forward passes overwrite it before it can become visible.
        self.record(raw, positions, offsets, logical, slots)
        return pooled, thw

    def record(self, raw, positions, offsets, logical, slots):
        if raw.shape[0] == 0 or not slots.numel():
            return
        assert raw.dtype == self.keys.dtype
        assert raw.shape[1] == self.keys.shape[2]
        assert slots.numel() == offsets.numel() - 1
        _store_recent_keys[(slots.numel(), self.keys.shape[1])](
            raw, positions, offsets, logical, slots, self.keys, self.positions,
            raw.shape[0], raw.shape[1], self.keys.shape[1],
            *raw.stride(), *positions.stride(), triton.next_power_of_2(raw.shape[1]),
        )


@triton.jit
def _pool_verified_keys(
    X, THW, OFFSETS, ROWS, LOGICAL, SLOTS, KEYS, POS, OUT, OUT_POS,
    N: tl.constexpr, B: tl.constexpr, H: tl.constexpr, CAP: tl.constexpr,
    GROUP: tl.constexpr, XS0: tl.constexpr, XS1: tl.constexpr, PS0: tl.constexpr, PS1: tl.constexpr, TILE: tl.constexpr,
):
    token = tl.program_id(0)
    row = tl.load(ROWS + token)
    start = tl.load(OFFSETS + row, (row >= 0) & (row < B), 0)
    end = tl.load(OFFSETS + row + 1, (row >= 0) & (row < B), 0)
    slot = tl.load(SLOTS + row, (row >= 0) & (row < B), -1)
    valid = (row >= 0) & (row < B) & (token >= start) & (token < end)
    logical = tl.load(LOGICAL + token)
    count = logical % GROUP + 1
    group_start = token + 1 - count
    first = logical + 1 - count
    channel = tl.arange(0, TILE)
    acc = tl.full((TILE,), 0, tl.float32)
    for k in tl.static_range(GROUP):
        source = group_start + k
        past = source < start
        x = tl.load(X + source * XS0 + channel * XS1,
                    valid & (channel < H) & (k < count) & ~past, 0)
        previous = tl.load(
            KEYS + (slot * CAP + (first + k) % CAP) * H + channel,
            valid & (slot >= 0) & (channel < H) & (k < count) & past, 0,
        )
        acc += tl.where(past, previous, x).to(tl.float32)
    tl.store(OUT + token * H + channel, acc / GROUP, channel < H)
    axis = tl.arange(0, 4)
    current_pos = tl.load(THW + axis * PS0 + group_start * PS1,
                          valid & (axis < 3) & (group_start >= start), 0)
    previous_pos = tl.load(POS + (slot * CAP + first % CAP) * 3 + axis,
                           valid & (slot >= 0) & (axis < 3) & (group_start < start), 0)
    tl.store(OUT_POS + axis * N + token,
             tl.where(group_start < start, previous_pos, current_pos), axis < 3)


@triton.jit
def _store_recent_keys(
    X, THW, OFFSETS, LOGICAL, SLOTS, KEYS, POS, N: tl.constexpr,
    H: tl.constexpr, CAP: tl.constexpr, XS0: tl.constexpr, XS1: tl.constexpr, PS0: tl.constexpr, PS1: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.load(OFFSETS + row)
    end = tl.load(OFFSETS + row + 1)
    slot = tl.load(SLOTS + row)
    token = end - 1 - tl.program_id(1)
    live = (slot >= 0) & (token >= start) & (token < N)
    logical = tl.load(LOGICAL + token, live, 0)
    index = slot * CAP + logical % CAP
    channel = tl.arange(0, TILE)
    value = tl.load(X + token * XS0 + channel * XS1, live & (channel < H), 0)
    tl.store(KEYS + index * H + channel, value, live & (channel < H))
    axis = tl.arange(0, 4)
    thw = tl.load(THW + axis * PS0 + token * PS1, live & (axis < 3), 0)
    tl.store(POS + index * 3 + axis, thw, live & (axis < 3))


@dataclass
class PLEVerification:
    state: torch.Tensor
    slots: torch.Tensor
    history: torch.Tensor
    conv_input: torch.Tensor
    offsets: torch.Tensor

    def commit(self, accepted):
        width, tail = self.state.shape[-2:]
        _commit_ple[(self.slots.numel(), triton.cdiv(width, 128))](
            self.state, self.slots, self.history, self.conv_input,
            self.offsets, accepted, width, tail, self.state.stride(0), 128,
        )


@triton.jit
def _commit_ple(
    STATE, SLOTS, HISTORY, X, OFFSETS, ACCEPTED, H: tl.constexpr,
    TAIL: tl.constexpr, STRIDE: tl.constexpr, TILE: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(SLOTS + row)
    start = tl.load(OFFSETS + row)
    end = tl.load(OFFSETS + row + 1)
    count = tl.maximum(0, tl.minimum(end - start, tl.load(ACCEPTED + row)))
    channel = tl.program_id(1) * TILE + tl.arange(0, TILE)
    live = (slot > 0) & (channel < H) & (count > 0)
    for t in tl.static_range(TAIL):
        source = count - TAIL + t
        old = tl.load(HISTORY + (row * H + channel) * TAIL + source + TAIL,
                      live & (source < 0), 0)
        fresh = tl.load(X + (start + source) * H + channel,
                        live & (source >= 0), 0)
        tl.store(STATE + slot * STRIDE + channel * TAIL + t,
                 tl.where(source < 0, old, fresh), live)
