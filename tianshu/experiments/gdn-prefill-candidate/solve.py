# SPDX-License-Identifier: Apache-2.0
"""FP32 solve fallback to isolate CoreX's triangular Triton lowering."""
import torch
from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices


def solve_tril(A, cu_seqlens=None, chunk_indices=None, output_dtype=torch.float):
    batch, time, heads, chunk_size = A.shape
    if A.dtype != torch.float32:
        raise ValueError("CoreX chunk solve expects an FP32 triangular matrix")
    lane = torch.arange(chunk_size, device=A.device)
    flattened = A.reshape(-1, heads, chunk_size)
    if cu_seqlens is None:
        base = time * torch.arange(batch, device=A.device)[:, None]
        start = torch.arange(0, time, chunk_size, device=A.device)
        rows = (base[:, :, None] + start[None, :, None] + lane[None, None, :]).flatten(0, 1)
        valid = (start[:, None] + lane[None, :] < time).repeat(batch, 1)
    else:
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        sequence, chunk = chunk_indices.long().unbind(1)
        rows = cu_seqlens[sequence, None] + chunk[:, None] * chunk_size + lane
        valid = rows < cu_seqlens[sequence + 1, None]

    flat_rows = rows.masked_fill(~valid, 0).flatten()
    matrices = flattened.index_select(0, flat_rows).reshape(-1, chunk_size, heads, chunk_size)
    matrices = matrices.masked_fill(~valid[:, :, None, None], 0).transpose(1, 2)
    identity = torch.eye(chunk_size, device=A.device, dtype=A.dtype).expand_as(matrices)
    inverse = torch.linalg.solve_triangular(matrices, identity, upper=False, unitriangular=True)
    values = inverse.transpose(1, 2).reshape(-1, heads, chunk_size)
    sentinel = flattened.shape[0]
    out = torch.empty((sentinel + 1, heads, chunk_size), device=A.device,
                      dtype=A.dtype if output_dtype is None else output_dtype)
    out.index_copy_(0, rows.masked_fill(~valid, sentinel).flatten(), values.to(out.dtype))
    return out[:-1].view_as(A)
