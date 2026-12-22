# SPDX-License-Identifier: Apache-2.0
"""Expand the visible compressed QSA blocks to request-relative KV rows."""
import os

import torch
import triton
import triton.language as tl
from vllm.logger import init_logger

from .qsa_topk_corex43 import select_bf16_qsa_blocks

logger = init_logger(__name__)
_DYNAMIC_STABLE_TOPK = os.environ.get("BENCHFORGE_COREX_QSA_DYNAMIC_STABLE_TOPK") == "1"


@triton.jit
def _write_stable_decode_groups(
    LOGITS, OUT, row, complete, tail_start, selected, tail_dest,
    LS0: tl.constexpr, LS1: tl.constexpr, OS0: tl.constexpr,
    BLOCK: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    bits = tl.load(LOGITS + row * LS0 + col * LS1, col < complete, 0)
    bits = bits.to(tl.int16, bitcast=True).to(tl.int32)
    keys = (bits << 11) | (2047 - col)
    keys = tl.where(col < complete, keys, -1)
    ordered = tl.sort(keys, descending=True)
    logical_group = 2047 - (ordered & 2047)

    offset = tl.arange(0, 4)
    destination = col[:, None] * 4 + offset[None, :]
    result = tl.where(ordered[:, None] != -1, logical_group[:, None] * 4 + offset[None, :], -1)
    tail_offset = destination - tail_dest
    tail_token = tail_start + tail_offset
    use_tail = (tail_offset >= 0) & (tail_offset < 3)
    result = tl.where(use_tail, tl.where(tail_token < selected, tail_token, -1), result)
    tl.store(OUT + row * OS0 + destination, result, col[:, None] < 512)


@triton.jit
def _dynamic_stable_decode_topk(
    LOGITS, VALID, POSITIONS, SEQ_LENS, TOKEN_TO_REQ, OUT,
    LS0: tl.constexpr, LS1: tl.constexpr, VS0: tl.constexpr, PS0: tl.constexpr,
    SS0: tl.constexpr, RS0: tl.constexpr, OS0: tl.constexpr,
):
    row = tl.program_id(0)
    complete = tl.minimum(tl.maximum(tl.load(VALID + row * VS0), 0), 2048)
    request = tl.load(TOKEN_TO_REQ + row * RS0).to(tl.int64)
    selected = tl.minimum(tl.load(POSITIONS + row * PS0) + 1, tl.load(SEQ_LENS + request * SS0))
    tail_start = tl.maximum(selected, 0) // 4 * 4
    tail_dest = tl.minimum(complete, 512) * 4
    if complete <= 512:
        _write_stable_decode_groups(
            LOGITS, OUT, row, complete, tail_start, selected, tail_dest,
            LS0, LS1, OS0, BLOCK=512,
        )
    else:
        _write_stable_decode_groups(
            LOGITS, OUT, row, complete, tail_start, selected, tail_dest,
            LS0, LS1, OS0, BLOCK=2048,
        )
    offset = tl.arange(0, 4)
    tail = tl.where((tail_dest == 2048) & (tail_start + offset < selected), tail_start + offset, -1)
    tl.store(OUT + row * OS0 + 2048 + offset, tail, offset < 3)


def qwen_qsa_indexer_topk_expand(
    logits, valid_lens, positions, seq_lens, token_to_req,
    token_budget, compression, output, *, backend=None, stable_decode=False,
):
    if logits.shape[0] != output.shape[0] or output.shape[1] != token_budget + compression - 1:
        raise ValueError("Invalid QSA index output shape")
    if (
        _DYNAMIC_STABLE_TOPK
        and stable_decode
        and logits.dtype == torch.bfloat16
        and logits.shape == (output.shape[0], 2048)
        and logits.shape[0] > 0
        and token_budget == 2048
        and compression == 4
        and output.stride(1) == 1
    ):
        logger.info_once("CoreX dynamic stable BF16 QSA decode TopK active")
        _dynamic_stable_decode_topk[(logits.shape[0],)](
            logits, valid_lens, positions, seq_lens, token_to_req, output,
            *logits.stride(), valid_lens.stride(0), positions.stride(0),
            seq_lens.stride(0), token_to_req.stride(0), output.stride(0),
            num_warps=4,
        )
        return output
    block_budget = token_budget // compression
    columns = min(logits.shape[1], block_budget)
    selected_tokens = torch.minimum(positions + 1, seq_lens[token_to_req.long()])
    complete = valid_lens.clamp(min=0, max=logits.shape[1])
    output.fill_(-1)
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
        offsets = torch.arange(compression, device=logits.device)
        logical = best[:, :, None] * compression + offsets
        logical = logical.masked_fill(best[:, :, None] >= complete[:, None, None], -1)
        output[:, :columns * compression].copy_(logical.flatten(1))
    if compression > 1:
        offsets = torch.arange(compression - 1, device=logits.device)
        filled = (complete.clamp_max(block_budget) * compression)[:, None]
        tail_start = (selected_tokens.clamp_min(0) // compression * compression)[:, None]
        tail = tail_start + offsets
        destination = filled + offsets
        tail = tail.masked_fill(tail >= selected_tokens[:, None], -1)
        output.scatter_(1, destination.long(), tail.to(output.dtype))
    return output


@triton.jit(do_not_specialize=["CONTEXT"])
def _expand_prefill_topk(
    BEST, VALID, POS, SEQ, REQUEST, OUT,
    CONTEXT, COLUMNS: tl.constexpr,
    OUT_ROWS: tl.constexpr, OUT_COLS: tl.constexpr,
    WIDTH: tl.constexpr, GROUP: tl.constexpr, TILE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    complete = tl.maximum(0, tl.minimum(tl.load(VALID + row), CONTEXT))
    position = tl.load(POS + row)
    length = tl.load(SEQ + tl.load(REQUEST + row))
    visible = tl.minimum(position + 1, length)
    pick = col // GROUP
    best = tl.load(BEST + row * COLUMNS + pick, pick < COLUMNS, other=-1)
    logical = tl.where(
        (best >= 0) & (best < complete), best * GROUP + col % GROUP, -1
    )
    tail = tl.minimum(complete, COLUMNS) * GROUP
    tail_token = tl.maximum(visible, 0) // GROUP * GROUP + col - tail
    logical = tl.where(
        (col >= tail) & (col < tail + GROUP - 1),
        tl.where(tail_token < visible, tail_token, -1),
        logical,
    )
    tl.store(OUT + row * OUT_ROWS + col * OUT_COLS, logical, col < WIDTH)


def qwen_qsa_indexer_prefill_topk_expand(
    scores, valid_lens, positions, seq_lens, token_to_req,
    token_budget, compression, output,
):
    """Select native scores with prewritten -inf padding, then expand KV rows."""
    columns = min(scores.shape[1], token_budget // compression)
    if columns == 512 and 8192 <= scores.shape[1] <= 65536:
        logger.info_once("CoreX BF16 radix QSA TopK active for long prefill")
        best = select_bf16_qsa_blocks(scores, columns)
    else:
        best = scores.topk(columns, dim=-1).indices
    _expand_prefill_topk[(scores.shape[0], triton.cdiv(output.shape[1], 256))](
        best, valid_lens.contiguous(), positions.contiguous(),
        seq_lens.contiguous(), token_to_req.contiguous(), output,
        scores.shape[1], columns, *output.stride(), output.shape[1], compression,
        256, num_warps=4,
    )
    return output


def can_use_native_single_prefill(
    query, cache, query_starts, valid_lens, req_ids, vis_cap, max_context_len,
):
    return (
        query.shape[0] >= 256
        and max_context_len >= 1024
        and query_starts.numel() == 2
        and query.dtype == cache.dtype == torch.bfloat16
        and valid_lens.is_contiguous()
        and req_ids.is_contiguous()
        and vis_cap.is_contiguous()
    )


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


@triton.jit(do_not_specialize=["ROWS", "CONTEXT", "OS0"])
def _index_logits_single_prefill_q4_grouped(
    Q, CACHE, TABLE, VISIBLE, OUT, OUT_REQ, OUT_VIS,
    ROWS, CONTEXT, PAGES: tl.constexpr,
    TABLE_WIDTH: tl.constexpr, PAGE_SIZE: tl.constexpr,
    QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
    TS1: tl.constexpr, CS0: tl.constexpr, CS1: tl.constexpr,
    OS0, OS1: tl.constexpr, HEADS: tl.constexpr,
    WIDTH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    tl.static_assert(HEADS == 4)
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
        dot0 = tl.zeros((BM, BN), tl.float32)
        dot1 = tl.zeros((BM, BN), tl.float32)
        dot2 = tl.zeros((BM, BN), tl.float32)
        dot3 = tl.zeros((BM, BN), tl.float32)
        for part in range(triton.cdiv(WIDTH, BK)):
            k = part * BK + dims
            qptr = Q + rows[:, None] * QS0 + k[None, :] * QS2
            qmask = (rows[:, None] < ROWS) & (k[None, :] < WIDTH)
            key = tl.load(CACHE + base[None, :] + k[:, None],
                          live[None, :] & (k[:, None] < WIDTH), 0)
            dot0 += tl.dot(tl.load(qptr, qmask, 0), key)
            dot1 += tl.dot(tl.load(qptr + QS1, qmask, 0), key)
            dot2 += tl.dot(tl.load(qptr + 2 * QS1, qmask, 0), key)
            dot3 += tl.dot(tl.load(qptr + 3 * QS1, qmask, 0), key)
        scores += tl.maximum(dot0, 0.0)
        scores += tl.maximum(dot1, 0.0)
        scores += tl.maximum(dot2, 0.0)
        scores += tl.maximum(dot3, 0.0)
    scores *= WIDTH ** -0.5
    valid = live[None, :] & (columns[None, :] < visible[:, None])
    tl.store(OUT + rows[:, None] * OS0 + columns[None, :] * OS1,
             tl.where(valid, scores, -float("inf")),
             (rows[:, None] < ROWS) & (columns[None, :] < CONTEXT))


def qwen_qsa_indexer_mqa_logits(
    query, cu_seqlens_q, cu_seqlens_kv, cache, block_table, valid_lens, *,
    logits, max_q_len, max_kv_len, max_context_len, req_ids, vis_cap, backend=None,
    serial_decode_rows=(), grouped_prefill_keys=False,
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
    if not full_serial_decode and can_use_native_single_prefill(
        query, cache, cu_seqlens_q, valid_lens, req_ids, vis_cap, max_context_len,
    ):
        block_rows, block_columns = 16, 32
        kernel = _index_logits_single_prefill
        score_storage = logits
        if grouped_prefill_keys and heads == 4 and width == 128 and logits.is_contiguous():
            logger.info_once("CoreX grouped QSA key loads active for single prefill")
            kernel = _index_logits_single_prefill_q4_grouped
            # Keep the logical row stride explicit. Passing the backing tensor
            # as a vector avoids CoreX specializing on its 2-D stride hint.
            score_storage = logits.view(-1)
        kernel[(triton.cdiv(rows, block_rows),
                                      triton.cdiv(max_context_len, block_columns))](
            query, cache, block_table, valid_lens, score_storage, req_ids, vis_cap,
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
