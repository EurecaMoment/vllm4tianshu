"""Split selected-token attention across blocks during low-batch decoding."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(Q, K, V, I, TMP, PAGES, REQUESTS, CONTEXT, NSELECT, SCALE,
             HEADS: tl.constexpr, KV_HEADS: tl.constexpr, WIDTH: tl.constexpr,
             INDEX_ROW_STRIDE: tl.constexpr,
             SPLITS: tl.constexpr, TILE: tl.constexpr, DIM: tl.constexpr,
             PAGE_SIZE: tl.constexpr, PAGE_COUNT: tl.constexpr, PAGE_COLS: tl.constexpr,
             PAGE_ROW_STRIDE: tl.constexpr, PAGE_COL_STRIDE: tl.constexpr,
             CACHE_PAGE_STRIDE: tl.constexpr, CACHE_TOKEN_STRIDE: tl.constexpr,
             CACHE_HEAD_STRIDE: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.program_id(2)
    dims = tl.arange(0, DIM)
    cols = split * TILE + tl.arange(0, TILE)
    row = tl.load(I + token * INDEX_ROW_STRIDE + cols, cols < NSELECT, -1)
    valid = (row >= 0) & (row < CONTEXT)
    tmp = TMP + ((token * HEADS + head) * SPLITS + split) * (WIDTH + 2)
    if tl.sum(valid.to(tl.int32), 0) == 0:
        tl.store(tmp + dims, 0.0, dims < WIDTH)
        tl.store(tmp + WIDTH, -float("inf"))
        tl.store(tmp + WIDTH + 1, 0.0)
        return
    q = tl.load(Q + (token * HEADS + head) * WIDTH + dims, dims < WIDTH, 0).to(tl.float32)
    kv_head = head // (HEADS // KV_HEADS)
    if PAGE_SIZE > 0:
        request = tl.load(REQUESTS + token)
        logical_page = row // PAGE_SIZE
        page = tl.load(PAGES + request * PAGE_ROW_STRIDE + logical_page * PAGE_COL_STRIDE,
                       valid & (logical_page < PAGE_COLS), -1)
        valid &= (page >= 0) & (page < PAGE_COUNT)
        base = page.to(tl.int64) * CACHE_PAGE_STRIDE + (row % PAGE_SIZE) * CACHE_TOKEN_STRIDE
        offsets = base[:, None] + kv_head * CACHE_HEAD_STRIDE + dims[None, :]
    else:
        offsets = (row[:, None].to(tl.int64) * KV_HEADS + kv_head) * WIDTH + dims[None, :]
    mask = valid[:, None] & (dims[None, :] < WIDTH)
    k = tl.load(K + offsets, mask, 0).to(tl.float32)
    value = tl.load(V + offsets, mask, 0).to(tl.float32)
    score = tl.where(valid, tl.sum(k * q[None, :], 1) * SCALE, -float("inf"))
    maximum = tl.max(score, 0)
    probability = tl.exp(score - tl.where(maximum == -float("inf"), 0.0, maximum))
    numerator = tl.sum(value * probability[:, None], 0)
    tl.store(tmp + dims, numerator, dims < WIDTH)
    tl.store(tmp + WIDTH, maximum)
    tl.store(tmp + WIDTH + 1, tl.sum(probability, 0))


@triton.jit
def _partial_grouped(Q, K, V, I, TMP, PAGES, REQUESTS, CONTEXT, NSELECT, SCALE,
             HEADS: tl.constexpr, KV_HEADS: tl.constexpr, WIDTH: tl.constexpr,
             INDEX_ROW_STRIDE: tl.constexpr,
             SPLITS: tl.constexpr, TILE: tl.constexpr, DIM: tl.constexpr,
             PAGE_SIZE: tl.constexpr, PAGE_COUNT: tl.constexpr, PAGE_COLS: tl.constexpr,
             PAGE_ROW_STRIDE: tl.constexpr, PAGE_COL_STRIDE: tl.constexpr,
             CACHE_PAGE_STRIDE: tl.constexpr, CACHE_TOKEN_STRIDE: tl.constexpr,
             CACHE_HEAD_STRIDE: tl.constexpr, HEAD_GROUP: tl.constexpr):
    token = tl.program_id(0)
    first_head = tl.program_id(1) * HEAD_GROUP
    split = tl.program_id(2)
    dims = tl.arange(0, DIM)
    cols = split * TILE + tl.arange(0, TILE)
    row = tl.load(I + token * INDEX_ROW_STRIDE + cols, cols < NSELECT, -1)
    valid = (row >= 0) & (row < CONTEXT)
    if tl.sum(valid.to(tl.int32), 0) == 0:
        for lane in tl.static_range(HEAD_GROUP):
            head = first_head + lane
            tmp = TMP + ((token * HEADS + head) * SPLITS + split) * (WIDTH + 2)
            tl.store(tmp + dims, 0.0, dims < WIDTH)
            tl.store(tmp + WIDTH, -float("inf"))
            tl.store(tmp + WIDTH + 1, 0.0)
        return
    kv_head = first_head // (HEADS // KV_HEADS)
    if PAGE_SIZE > 0:
        request = tl.load(REQUESTS + token)
        logical_page = row // PAGE_SIZE
        page = tl.load(PAGES + request * PAGE_ROW_STRIDE + logical_page * PAGE_COL_STRIDE,
                       valid & (logical_page < PAGE_COLS), -1)
        valid &= (page >= 0) & (page < PAGE_COUNT)
        base = page.to(tl.int64) * CACHE_PAGE_STRIDE + (row % PAGE_SIZE) * CACHE_TOKEN_STRIDE
        offsets = base[:, None] + kv_head * CACHE_HEAD_STRIDE + dims[None, :]
    else:
        offsets = (row[:, None].to(tl.int64) * KV_HEADS + kv_head) * WIDTH + dims[None, :]
    mask = valid[:, None] & (dims[None, :] < WIDTH)
    k = tl.load(K + offsets, mask, 0).to(tl.float32)
    value = tl.load(V + offsets, mask, 0).to(tl.float32)
    # Keep each head's FP32 reduction and split output independent.
    for lane in tl.static_range(HEAD_GROUP):
        head = first_head + lane
        tmp = TMP + ((token * HEADS + head) * SPLITS + split) * (WIDTH + 2)
        q = tl.load(Q + (token * HEADS + head) * WIDTH + dims, dims < WIDTH, 0).to(tl.float32)
        score = tl.where(valid, tl.sum(k * q[None, :], 1) * SCALE, -float("inf"))
        maximum = tl.max(score, 0)
        probability = tl.exp(score - tl.where(maximum == -float("inf"), 0.0, maximum))
        numerator = tl.sum(value * probability[:, None], 0)
        tl.store(tmp + dims, numerator, dims < WIDTH)
        tl.store(tmp + WIDTH, maximum)
        tl.store(tmp + WIDTH + 1, tl.sum(probability, 0))


@triton.jit
def _merge(TMP, O, WIDTH: tl.constexpr, SPLITS: tl.constexpr,
           BLOCK_SPLITS: tl.constexpr, BLOCK_WIDTH: tl.constexpr):
    token_head = tl.program_id(0)
    dims = tl.program_id(1) * BLOCK_WIDTH + tl.arange(0, BLOCK_WIDTH)
    splits = tl.arange(0, BLOCK_SPLITS)
    ptr = TMP + (token_head * SPLITS + splits) * (WIDTH + 2)
    maximum = tl.load(ptr + WIDTH, splits < SPLITS, -float("inf"))
    count = tl.load(ptr + WIDTH + 1, splits < SPLITS, 0)
    global_maximum = tl.max(maximum, 0)
    weights = tl.exp(maximum - tl.where(global_maximum == -float("inf"), 0.0, global_maximum))
    sums = tl.load(ptr[:, None] + dims[None, :], (splits[:, None] < SPLITS) & (dims[None, :] < WIDTH), 0)
    total = tl.sum(weights * count, 0)
    output = tl.sum(sums * weights[:, None], 0) / tl.where(total > 0, total, 1.0)
    tl.store(O + token_head * WIDTH + dims, output, dims < WIDTH)


def split_qsa(query, keys, values, indices, scaling, tile=32):
    tokens, heads, width = query.shape
    selected = indices.shape[1]
    splits = triton.cdiv(selected, tile)
    output = torch.empty_like(query)
    tmp = torch.empty((tokens * heads, splits, width + 2), dtype=torch.float32, device=query.device)
    _partial[(tokens, heads, splits)](
        query, keys, values, indices, tmp, indices, indices, keys.shape[0], selected, scaling,
        heads, keys.shape[1], width, selected, splits, tile, triton.next_power_of_2(width),
        0, 0, 0, 0, 0, 0, 0, 0, num_warps=4,
    )
    _merge[(tokens * heads, triton.cdiv(width, 32))](
        tmp, output, width, splits, triton.next_power_of_2(splits), 32, num_warps=4,
    )
    return output

def paged_qsa(query, keys, values, indices, block_table, token_to_req, scaling, output, gate=None, *, head_group=2):
    """Read logical QSA indices from the vLLM token-major paged K/V views."""
    tokens, heads, width = query.shape
    pages, page_size, kv_heads, _ = keys.shape
    if not tokens:
        return output
    if (keys.shape != values.shape or keys.stride() != values.stride()
            or keys.stride(-1) != 1 or query.dtype != torch.bfloat16
            or keys.dtype != query.dtype or values.dtype != query.dtype
            or heads % kv_heads or keys.shape[-1] != width):
        raise ValueError("Invalid BF16 paged QSA layout")
    if head_group not in (1, 2, 4):
        raise ValueError("QSA head_group must be 1, 2, or 4")
    # Leave small decode batches on the existing launch geometry.
    use_group = tokens >= 64 and head_group > 1 and (heads // kv_heads) % head_group == 0
    partial = _partial_grouped if use_group else _partial
    launch_heads = heads // head_group if use_group else heads
    group_args = (head_group,) if use_group else ()
    if indices.stride(-1) != 1:
        indices = indices.contiguous()
    tile = 32
    capacity = block_table.shape[1] * page_size
    splits = triton.cdiv(indices.shape[1], tile)
    chunks = max(1, 64 * 1024 * 1024 // (heads * splits * (width + 2) * 4))
    for start in range(0, tokens, chunks):
        end = min(start + chunks, tokens)
        count = end - start
        tmp = torch.empty((count * heads, splits, width + 2), dtype=torch.float32, device=query.device)
        result = torch.empty((count, heads, width), dtype=output.dtype, device=query.device)
        partial[(count, launch_heads, splits)](
            query[start:end].contiguous(), keys, values, indices[start:end],
            tmp, block_table, token_to_req[start:end].contiguous(), capacity,
            indices.shape[1], scaling, heads, kv_heads, width, indices.stride(0), splits, tile,
            triton.next_power_of_2(width), page_size, pages, block_table.shape[1],
            *block_table.stride(), *keys.stride()[:3], *group_args, num_warps=4,
        )
        _merge[(count * heads, triton.cdiv(width, 32))](
            tmp, result, width, splits, triton.next_power_of_2(splits), 32, num_warps=4,
        )
        if gate is not None:
            result.mul_(gate[start:end].reshape_as(result).sigmoid())
        output[start:end].copy_(result)
    return output


@triton.jit
def _store_kv(K, V, KC, VC, SLOTS, PAGES, SIZE: tl.constexpr,
              HEADS: tl.constexpr, WIDTH: tl.constexpr,
              KP: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
              VP: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
              DIM: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(SLOTS + token)
    valid = (slot >= 0) & (slot < PAGES * SIZE)
    dims = tl.arange(0, DIM)
    source = (token * HEADS + head) * WIDTH + dims
    key = tl.load(K + source, dims < WIDTH, 0)
    value = tl.load(V + source, dims < WIDTH, 0)
    page = (slot // SIZE).to(tl.int64)
    offset = slot % SIZE
    tl.store(KC + page * KP + offset * KT + head * KH + dims, key, valid & (dims < WIDTH))
    tl.store(VC + page * VP + offset * VT + head * VH + dims, value, valid & (dims < WIDTH))


def store_paged_qsa(key, value, key_cache, value_cache, slot_mapping, *, backend=None):
    tokens, heads, width = key.shape
    pages, size, cache_heads, cache_width = key_cache.shape
    if (value.shape != key.shape or value_cache.shape != key_cache.shape
            or (cache_heads, cache_width) != (heads, width)
            or key_cache.stride(-1) != 1 or value_cache.stride(-1) != 1
            or slot_mapping.numel() != tokens):
        raise ValueError("Invalid QSA cache update tensors")
    if tokens:
        _store_kv[(tokens, heads)](
            key.contiguous(), value.contiguous(), key_cache, value_cache,
            slot_mapping.contiguous(), pages, size, heads, width,
            *key_cache.stride()[:3], *value_cache.stride()[:3],
            triton.next_power_of_2(width),
        )


def project_qkv_gate(qkv, positions, heads, kv_heads, width, q_norm, k_norm, rotary):
    q_width, kv_width = heads * width, kv_heads * width
    q_gate, key, value = qkv.split((2 * q_width, kv_width, kv_width), dim=-1)
    query, gate = q_gate.unflatten(-1, (heads, 2 * width)).chunk(2, dim=-1)
    query = q_norm(query.contiguous()).flatten(-2)
    key = k_norm(key.unflatten(-1, (kv_heads, width)).contiguous()).flatten(-2)
    query, key = rotary.forward_native(positions, query, key)
    return query, key, value.contiguous(), gate.reshape(*qkv.shape[:-1], q_width)
