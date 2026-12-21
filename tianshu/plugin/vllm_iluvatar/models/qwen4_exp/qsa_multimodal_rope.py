"""Apply checkpoint interleaved rotary encoding to QSA heads."""
import torch
import triton
import triton.language as tl


def rotate_qsa(values, positions, cos_sin_table, rotary_dim, sections):
    half = rotary_dim // 2
    if positions.ndim == 2:
        if positions.shape[0] != 3 or sum(sections) != half:
            raise ValueError("Expected three position axes and matching M-RoPE sections")
        frequency = torch.arange(half, device=positions.device)
        axis = torch.zeros_like(frequency)
        for component in (1, 2):
            use_component = ((frequency % 3) == component) & (frequency < sections[component] * 3)
            axis.masked_fill_(use_component, component)
        table_pos = positions.index_select(0, axis).transpose(0, 1)
        cosine = cos_sin_table[table_pos, frequency]
        sine = cos_sin_table[table_pos, frequency + half]
    else:
        cosine, sine = cos_sin_table[positions].split(half, dim=-1)
    forward, backward = values[..., :rotary_dim].split(half, dim=-1)
    cosine, sine = cosine[:, None], sine[:, None]
    return torch.cat((forward * cosine - backward * sine,
                      backward * cosine + forward * sine,
                      values[..., rotary_dim:]), dim=-1)


def pool_qsa_request(raw_keys, positions, past_count, tail_keys, tail_positions, group_size):
    """Pool contiguous request rows, preserving the first row's actual THW positions.

    The carry consists of fewer than group_size raw rows and their original
    positions. The caller owns the carry per request and clears it on reuse.
    """
    num_tail = past_count % group_size
    if num_tail != tail_keys.shape[0] or num_tail != tail_positions.shape[-1]:
        raise ValueError("QSA partial group does not match request progress")
    if raw_keys.shape[0] != positions.shape[-1]:
        raise ValueError("QSA keys and positions must have identical token counts")
    keys = torch.cat((tail_keys, raw_keys), dim=0)
    combined_positions = torch.cat((tail_positions, positions), dim=-1)
    complete = keys.shape[0] // group_size * group_size
    groups = keys[:complete].unflatten(0, (complete // group_size, group_size))
    pooled = groups.float().mean(1).to(raw_keys.dtype)
    return pooled, combined_positions[..., :complete:group_size], keys[complete:], combined_positions[..., complete:]


def pool_paged_keys(raw, positions, request_offsets, request_rows, logical_positions,
                    carry, carry_positions, state_slots, group_size):
    """Compute each visible group's key and advance the request's partial group."""
    if (raw.shape[0] == 1 and request_offsets.numel() == 2
            and raw.is_contiguous() and state_slots is not None):
        pooled = torch.empty_like(raw)
        group_positions = torch.empty_like(positions, memory_format=torch.contiguous_format)
        _pool_single_key[(1,)](
            raw, positions, logical_positions, state_slots, carry, carry_positions,
            pooled, group_positions, group_size, raw.shape[1],
            triton.next_power_of_2(raw.shape[1]), positions.stride(0),
            *carry_positions.stride(), num_warps=4,
        )
        return pooled, group_positions
    rows = torch.arange(raw.shape[0], device=raw.device)
    request_rows = request_rows.long().clamp(0, request_offsets.numel() - 2)
    starts = request_offsets[request_rows].long()
    logical = logical_positions.long()
    consumed = logical.remainder(group_size) + 1
    group_starts = rows + 1 - consumed
    columns = torch.arange(group_size, device=raw.device)
    group_rows = group_starts[:, None] + columns
    from_batch = (group_rows >= starts[:, None]) & (group_rows <= rows[:, None])
    values = raw[group_rows.clamp(0, raw.shape[0] - 1)].float()
    sums = (values * from_batch[..., None]).sum(1)
    split = group_starts < starts
    position_rows = group_starts.clamp(0, raw.shape[0] - 1)
    group_positions = positions.index_select(-1, position_rows)
    if state_slots is not None:
        slots = state_slots[:request_offsets.shape[0] - 1].long()
        token_slots = slots[request_rows]
        from_carry = split & (token_slots >= 0)
        sums = sums + carry[token_slots.clamp_min(0)] * from_carry[:, None]
        group_positions = torch.where(
            from_carry[None, :], carry_positions[token_slots.clamp_min(0)].T, group_positions
        )
        _update_pool_carry[(slots.numel(),)](
            request_offsets, slots, sums, consumed, group_positions, carry,
            carry_positions, raw.shape[0], group_size, raw.shape[1],
            triton.next_power_of_2(raw.shape[1]), *group_positions.stride(),
            *carry_positions.stride(), num_warps=4,
        )
    return (sums / group_size).to(raw.dtype), group_positions


@triton.jit
def _update_pool_carry(OFFSETS, SLOTS, SUMS, CONSUMED, POS, CARRY, CARRY_POS,
                       ROWS: tl.constexpr, GROUP: tl.constexpr, WIDTH: tl.constexpr,
                       TILE: tl.constexpr, PS0: tl.constexpr, PS1: tl.constexpr,
                       CS0: tl.constexpr, CS1: tl.constexpr):
    request = tl.program_id(0)
    slot = tl.load(SLOTS + request)
    first = tl.load(OFFSETS + request)
    last = tl.load(OFFSETS + request + 1) - 1
    if (slot >= 0) & (last >= first) & (last < ROWS):
        channel = tl.arange(0, TILE)
        partial = tl.load(CONSUMED + last) != GROUP
        values = tl.load(SUMS + last * WIDTH + channel, channel < WIDTH, other=0)
        tl.store(CARRY + slot * WIDTH + channel, tl.where(partial, values, 0.0),
                 channel < WIDTH)
        axis = tl.arange(0, 4)
        positions = tl.load(POS + axis * PS0 + last * PS1, axis < 3, other=0)
        tl.store(CARRY_POS + slot * CS0 + axis * CS1, positions, axis < 3)


@triton.jit
def _pool_single_key(RAW, POS, LOGICAL, SLOTS, CARRY, CARRY_POS, OUT, OUT_POS,
                     GROUP: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr,
                     PS0: tl.constexpr, CS0: tl.constexpr, CS1: tl.constexpr):
    slot = tl.load(SLOTS)
    logical = tl.load(LOGICAL)
    offset = logical % GROUP
    live = slot >= 0
    cols = tl.arange(0, TILE)
    axes = tl.arange(0, 4)
    key = tl.load(RAW + cols, cols < WIDTH, other=0).to(tl.float32)
    past = tl.load(CARRY + slot * WIDTH + cols,
                   live & (offset != 0) & (cols < WIDTH), other=0)
    total = key + past
    current_pos = tl.load(POS + axes * PS0, axes < 3, other=0)
    past_pos = tl.load(CARRY_POS + slot * CS0 + axes * CS1,
                       live & (offset != 0) & (axes < 3), other=0)
    group_pos = tl.where(live & (offset != 0), past_pos, current_pos)
    tl.store(OUT + cols, total / GROUP, cols < WIDTH)
    tl.store(OUT_POS + axes, group_pos, axes < 3)
    tl.store(CARRY + slot * WIDTH + cols, tl.where(offset + 1 == GROUP, 0.0, total),
             live & (cols < WIDTH))
    tl.store(CARRY_POS + slot * CS0 + axes * CS1, group_pos, live & (axes < 3))


@triton.jit
def _write_compressed_keys(KEYS, CACHE, SLOTS, PAGES,
                           PAGE_SIZE: tl.constexpr, WIDTH: tl.constexpr,
                           TILE: tl.constexpr, KEY_STRIDE: tl.constexpr, PAGE_STRIDE: tl.constexpr,
                           SLOT_STRIDE: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(SLOTS + row).to(tl.int64)
    page = slot // PAGE_SIZE
    col = tl.arange(0, TILE)
    key = tl.load(KEYS + row * KEY_STRIDE + col, col < WIDTH, other=0)
    dest = CACHE + page * PAGE_STRIDE + (slot % PAGE_SIZE) * SLOT_STRIDE
    tl.store(dest + col, key, (slot >= 0) & (page < PAGES) & (col < WIDTH))


def store_compressed_keys(keys, cache, slots):
    pages, page_size, heads, width = cache.shape
    if heads != 1 or keys.shape != (slots.numel(), width):
        raise ValueError("Unexpected QSA compressed key layout")
    if slots.numel():
        _write_compressed_keys[(slots.numel(),)](
            keys.contiguous(), cache, slots.contiguous(), pages,
            page_size, width, triton.next_power_of_2(width), width, *cache.stride()[:2], num_warps=4,
        )
