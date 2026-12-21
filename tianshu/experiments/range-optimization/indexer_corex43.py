# SPDX-License-Identifier: Apache-2.0
"""Expand the visible compressed QSA blocks to request-relative KV rows."""
import torch
import triton
import triton.language as tl


@triton.jit
def _write_selected_indices(
    BEST, VALID, POS, SEQ, REQUEST, OUTPUT,
    WIDTH: tl.constexpr, STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr,
    COLUMNS: tl.constexpr,
    BLOCK_BUDGET: tl.constexpr, COMPRESSION: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    complete = tl.load(VALID + row).to(tl.int32)
    req = tl.load(REQUEST + row).to(tl.int32)
    position = tl.load(POS + row).to(tl.int32)
    visible = tl.maximum(0, tl.minimum(position + 1, tl.load(SEQ + req)))
    picked = col // COMPRESSION
    tail = tl.minimum(complete, BLOCK_BUDGET) * COMPRESSION
    output = tl.full((BLOCK,), -1, tl.int32)
    if COLUMNS > 0:
        selected = tl.load(BEST + row * COLUMNS + picked, picked < COLUMNS, -1)
        output = tl.where((selected >= 0) & (selected < complete),
                          selected * COMPRESSION + col % COMPRESSION, -1)
    logical = visible // COMPRESSION * COMPRESSION + col - tail
    output = tl.where((col >= tail) & (col < tail + COMPRESSION - 1),
                      tl.where(logical < visible, logical, -1), output)
    tl.store(OUTPUT + row * STRIDE + col * COL_STRIDE, output, col < WIDTH)


def qwen_qsa_indexer_topk_expand(
    logits, valid_lens, positions, seq_lens, token_to_req,
    token_budget, compression, output, *, backend=None, stable_decode=False,
):
    if logits.shape[0] != output.shape[0] or output.shape[1] != token_budget + compression - 1:
        raise ValueError("Invalid QSA index output shape")
    block_budget = token_budget // compression
    columns = min(logits.shape[1], block_budget)
    complete = valid_lens.clamp(min=0, max=logits.shape[1])
    best = output
    if columns:
        blocks = torch.arange(logits.shape[1], device=logits.device)
        invalid = blocks[None, :] >= complete[:, None]
        if stable_decode and logits.dtype == torch.bfloat16:
            # Scores are nonnegative. Their BF16 bit patterns sort in numeric
            # order; the lower bits break ties by logical block, independently
            # of the padded width used during graph capture.
            index_bits = max(1, (logits.shape[1] - 1).bit_length())
            key_dtype = torch.int32 if index_bits <= 16 else torch.int64
            score_bits = logits.view(torch.int16).to(key_dtype)
            preference = ((1 << index_bits) - 1) - blocks.to(key_dtype)
            keys = score_bits.bitwise_left_shift(index_bits).bitwise_or(preference)
            best = keys.masked_fill(invalid, -1).topk(columns, dim=-1).indices
        else:
            scores = logits.masked_fill(invalid, -float("inf"))
            best = scores.topk(columns, dim=-1).indices
    if output.shape[0]:
        _write_selected_indices[(output.shape[0], triton.cdiv(output.shape[1], 256))](
            best, complete.contiguous(), positions.contiguous(), seq_lens.contiguous(),
            token_to_req.contiguous(), output, output.shape[1], output.stride(0), output.stride(1),
            columns, block_budget, compression, 256, num_warps=4,
        )
    return output


@triton.jit
def _index_logits(Q, CACHE, CU_Q, CU_KV, TABLE, VISIBLE, OUT, OUT_REQ, OUT_VIS,
                  REQS, CONTEXT, PAGES, TABLE_WIDTH,
                  QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
                  TS0: tl.constexpr, TS1: tl.constexpr,
                  CS0: tl.constexpr, CS1: tl.constexpr,
                  OS0: tl.constexpr, OS1: tl.constexpr,
                  PAGE_SIZE: tl.constexpr, HEADS: tl.constexpr,
                  WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    start = 0
    end = REQS
    while start + 1 < end:
        middle = (start + end) // 2
        query_start = tl.load(CU_Q + middle)
        start = tl.where(query_start <= row, middle, start)
        end = tl.where(query_start <= row, end, middle)
    visible = tl.minimum(tl.load(VISIBLE + row), tl.load(CU_KV + start + 1) - tl.load(CU_KV + start))
    if block == 0:
        tl.store(OUT_REQ + row, start)
        tl.store(OUT_VIS + row, visible)
    indices = block * TILE + tl.arange(0, TILE)
    if block * TILE >= visible:
        tl.store(OUT + row * OS0 + indices * OS1, -float("inf"), indices < CONTEXT)
        return
    logical_page = indices // PAGE_SIZE
    valid = (indices < visible) & (indices < CONTEXT) & (logical_page < TABLE_WIDTH)
    page = tl.load(TABLE + start * TS0 + logical_page * TS1, valid, other=-1)
    valid &= (page >= 0) & (page < PAGES)
    dims = tl.arange(0, WIDTH)
    ptr = CACHE + page[:, None].to(tl.int64) * CS0 + (indices % PAGE_SIZE)[:, None] * CS1
    k = tl.load(ptr + dims[None, :], valid[:, None], other=0).to(tl.float32)
    score = tl.full((TILE,), 0.0, tl.float32)
    for head in tl.static_range(HEADS):
        q = tl.load(Q + row * QS0 + head * QS1 + dims * QS2).to(tl.float32)
        score += tl.maximum(tl.sum(k * q[None, :], 1), 0.0)
    score *= WIDTH ** -0.5
    tl.store(OUT + row * OS0 + indices * OS1, tl.where(valid, score, -float("inf")), indices < CONTEXT)


@triton.jit
def _decode_index_logits(Q, CACHE, CU_Q, CU_KV, TABLE, VISIBLE, OUT, OUT_REQ, OUT_VIS,
                  REQS, CONTEXT, PAGES, TABLE_WIDTH,
                  QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
                  TS0: tl.constexpr, TS1: tl.constexpr,
                  CS0: tl.constexpr, CS1: tl.constexpr,
                  OS0: tl.constexpr, OS1: tl.constexpr,
                  PAGE_SIZE: tl.constexpr, HEADS: tl.constexpr,
                  WIDTH: tl.constexpr, TILE: tl.constexpr,
                  ROW_START: tl.constexpr = 0):
    row = tl.program_id(0) + ROW_START
    block = tl.program_id(1)
    start = 0
    end = REQS
    while start + 1 < end:
        middle = (start + end) // 2
        query_start = tl.load(CU_Q + middle)
        start = tl.where(query_start <= row, middle, start)
        end = tl.where(query_start <= row, end, middle)
    visible = tl.minimum(tl.load(VISIBLE + row), tl.load(CU_KV + start + 1) - tl.load(CU_KV + start))
    if block == 0:
        tl.store(OUT_REQ + row, start)
        tl.store(OUT_VIS + row, visible)
    stride = tl.num_programs(1)
    for tile in range(block, tl.cdiv(tl.minimum(visible, CONTEXT), TILE), stride):
        indices = tile * TILE + tl.arange(0, TILE)
        logical_page = indices // PAGE_SIZE
        valid = (indices < visible) & (indices < CONTEXT) & (logical_page < TABLE_WIDTH)
        page = tl.load(TABLE + start * TS0 + logical_page * TS1, valid, other=-1)
        valid &= (page >= 0) & (page < PAGES)
        dims = tl.arange(0, WIDTH)
        ptr = CACHE + page[:, None].to(tl.int64) * CS0 + (indices % PAGE_SIZE)[:, None] * CS1
        k = tl.load(ptr + dims[None, :], valid[:, None], other=0).to(tl.float32)
        score = tl.full((TILE,), 0.0, tl.float32)
        for head in tl.static_range(HEADS):
            q = tl.load(Q + row * QS0 + head * QS1 + dims * QS2).to(tl.float32)
            score += tl.maximum(tl.sum(k * q[None, :], 1), 0.0)
        score *= WIDTH ** -0.5
        tl.store(OUT + row * OS0 + indices * OS1, tl.where(valid, score, -float("inf")), indices < CONTEXT)


@triton.jit
def _index_logits_single_prefill(
    Q, CACHE, TABLE, VISIBLE, OUT, OUT_REQ, OUT_VIS,
    ROWS: tl.constexpr, CONTEXT: tl.constexpr, PAGES: tl.constexpr,
    TABLE_WIDTH: tl.constexpr, PAGE_SIZE: tl.constexpr,
    QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
    TS1: tl.constexpr, CS0: tl.constexpr, CS1: tl.constexpr,
    OS0: tl.constexpr, OS1: tl.constexpr, HEADS: tl.constexpr,
    WIDTH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    column_tile = tl.program_id(1)
    columns = column_tile * BN + tl.arange(0, BN)
    visible = tl.minimum(tl.load(VISIBLE + rows, rows < ROWS, 0), CONTEXT)
    if column_tile == 0:
        tl.store(OUT_REQ + rows, 0, rows < ROWS)
        tl.store(OUT_VIS + rows, visible, rows < ROWS)

    maximum_visible = tl.max(visible, 0)
    scores = tl.zeros((BM, BN), tl.float32)
    live = columns < maximum_visible
    if column_tile * BN < maximum_visible:
        logical_page = columns // PAGE_SIZE
        page = tl.load(TABLE + logical_page * TS1, live & (logical_page < TABLE_WIDTH), -1)
        live &= (page >= 0) & (page < PAGES)
        base = page.to(tl.int64) * CS0 + (columns % PAGE_SIZE) * CS1
        dims = tl.arange(0, BK)
        for head in range(HEADS):
            dot = tl.zeros((BM, BN), tl.float32)
            for part in range(triton.cdiv(WIDTH, BK)):
                k = part * BK + dims
                q = tl.load(Q + rows[:, None] * QS0 + head * QS1 + k[None, :] * QS2,
                            (rows[:, None] < ROWS) & (k[None, :] < WIDTH), 0)
                key = tl.load(CACHE + base[None, :] + k[:, None],
                              live[None, :] & (k[:, None] < WIDTH), 0)
                dot += tl.dot(q, key)
            scores += tl.maximum(dot, 0.0)
    scores *= WIDTH ** -0.5
    valid = live[None, :] & (columns[None, :] < visible[:, None])
    tl.store(OUT + rows[:, None] * OS0 + columns[None, :] * OS1,
             tl.where(valid, scores, -float("inf")),
             (rows[:, None] < ROWS) & (columns[None, :] < CONTEXT))


def qwen_qsa_indexer_mqa_logits(
    query, cu_seqlens_q, cu_seqlens_kv, cache, block_table, valid_lens, *,
    logits, max_q_len, max_kv_len, max_context_len, req_ids, vis_cap, backend=None,
    serial_decode_rows=(),
):
    rows, heads, width = query.shape
    pages, page_size, kv_heads, cache_width = cache.shape
    if (kv_heads != 1 or width != cache_width or width & (width - 1)
            or cache.stride(-1) != 1 or logits.shape[1] < max_context_len):
        raise ValueError("Invalid QSA indexer layout")
    if serial_decode_rows:
        previous_end = 0
        for start, end in serial_decode_rows:
            if not previous_end <= start < end <= rows:
                raise ValueError("Invalid QSA serial index verification span")
            previous_end = end
    full_serial_decode = serial_decode_rows == ((0, rows),)
    # Reuse compressed K across query rows once the index window is large.
    if (not full_serial_decode and rows >= 256 and max_context_len >= 1024 and cu_seqlens_q.numel() == 2
            and query.dtype == cache.dtype == torch.bfloat16
            and valid_lens.is_contiguous() and req_ids.is_contiguous() and vis_cap.is_contiguous()):
        block_rows, block_columns = 16, 32
        _index_logits_single_prefill[(triton.cdiv(rows, block_rows),
                                      triton.cdiv(max_context_len, block_columns))](
            query, cache, block_table, valid_lens, logits, req_ids, vis_cap,
            rows, max_context_len, pages, block_table.shape[1], page_size,
            *query.stride(), block_table.stride(1), *cache.stride()[:2],
            *logits.stride(), heads, width, block_rows, block_columns, 32, num_warps=4,
        )
    elif rows and max_context_len and not full_serial_decode:
        tile = 16
        grid_cols = triton.cdiv(max_context_len, tile)
        if max_q_len == 1 and rows == cu_seqlens_q.numel() - 1:
            kernel = _decode_index_logits
            grid_cols = min(grid_cols, 64)
        else:
            kernel = _index_logits
        kernel[(rows, grid_cols)](
            query, cache, cu_seqlens_q, cu_seqlens_kv, block_table,
            valid_lens, logits, req_ids, vis_cap, cu_seqlens_q.numel() - 1,
            max_context_len, pages, block_table.shape[1],
            *query.stride(), *block_table.stride(), *cache.stride()[:2],
            *logits.stride(), page_size, heads, width, tile, num_warps=4,
        )
    if serial_decode_rows and max_context_len:
        tile = 16
        grid_cols = min(triton.cdiv(max_context_len, tile), 64)
        # Keep the original chunk-local query offsets, visible lengths, and
        # block table. Offset only the launch rows. The decode index kernel
        # uses cumulative offsets and accepts more than one query per request.
        # Masked columns may retain prior workspace values, which the top-k
        # selector always masks with the same per-row visible lengths.
        for start, end in serial_decode_rows:
            _decode_index_logits[(end - start, grid_cols)](
                query, cache, cu_seqlens_q, cu_seqlens_kv, block_table,
                valid_lens, logits, req_ids, vis_cap, cu_seqlens_q.numel() - 1,
                max_context_len, pages, block_table.shape[1],
                *query.stride(), *block_table.stride(), *cache.stride()[:2],
                *logits.stride(), page_size, heads, width, tile,
                ROW_START=start, num_warps=4,
            )
    return logits[:, :max_context_len]


def qwen_qsa_build_metadata(
    query_start, seq_lengths, token_to_req, block_table, main_slots,
    positions_buffer, slots_buffer, num_tokens, num_mapped_tokens,
    storage_block_size, compression, work_metadata, pad_slot, *, backend=None,
):
    positions = positions_buffer[:num_tokens]
    slots = slots_buffer[:num_tokens]
    positions.fill_(-1)
    slots.fill_(pad_slot)
    if work_metadata is not None:
        work_metadata.zero_()
    end = min(num_mapped_tokens, num_tokens)
    if not end:
        return positions, slots
    requests = token_to_req[:end].long()
    offsets = torch.arange(end, device=main_slots.device)
    logical_position = seq_lengths[requests] - query_start[requests + 1] + offsets
    live = (logical_position >= 0) & (main_slots[:end] >= 0)
    positions[:end].copy_(logical_position.masked_fill(~live, -1))
    if compression == 1:
        slots[:end].copy_(main_slots[:end].masked_fill(~live, pad_slot))
    else:
        logical_block = logical_position.clamp_min(0) // compression
        page_column = logical_block // storage_block_size
        has_page = page_column < block_table.shape[1]
        page = block_table[requests, page_column.clamp_max(block_table.shape[1] - 1)]
        offset = logical_block % storage_block_size
        complete = live & has_page & (page >= 0) & ((logical_position + 1) % compression == 0)
        slots[:end].copy_((page.to(torch.int64) * storage_block_size + offset).masked_fill(~complete, pad_slot))
    return positions, slots
