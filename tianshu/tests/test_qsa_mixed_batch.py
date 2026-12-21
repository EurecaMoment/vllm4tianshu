import torch
from triton.testing import do_bench

from qsa_decode_split import paged_qsa
from qsa_sparse import sparse_qsa

torch.manual_seed(42)
device = "cuda"
count, heads, kv_heads, page_size, width = 64, 3, 1, 16, 256
lengths = [262144] + [1024] * (count - 1)
page_counts = [n // page_size for n in lengths]
page_offsets = [0]
for n in page_counts:
    page_offsets.append(page_offsets[-1] + n)
pages_total = page_offsets[-1]
pages = torch.randperm(pages_total, device=device).to(torch.int32)
table = torch.full((count, max(page_counts)), -1, device=device, dtype=torch.int32)
indices = torch.full((count, 2051), -1, device=device, dtype=torch.int32)
for row, length in enumerate(lengths):
    table[row, :page_counts[row]] = pages[page_offsets[row]:page_offsets[row + 1]]
    candidates = torch.randperm(length, device=device)[:2048].to(torch.int32)
    indices[row, :candidates.numel()] = candidates

combined = torch.randn(pages_total, kv_heads, page_size, 2 * width, device=device, dtype=torch.bfloat16)
keys, values = combined.transpose(1, 2).split(width, dim=-1)
query = torch.randn((count, heads, width), device=device, dtype=torch.bfloat16)
out = torch.empty_like(query)
requests = torch.arange(count, device=device, dtype=torch.int32)
scale = width ** -0.5
def run():
    return paged_qsa(query, keys, values, indices, table, requests, scale, out)

run()
assert out.isfinite().all().item()
for row in (0, 1, 5, 33, 63):
    selected_pages = table[row, :page_counts[row]].long()
    key = keys[selected_pages].reshape(lengths[row], kv_heads, width).contiguous()
    value = values[selected_pages].reshape_as(key).contiguous()
    expected = sparse_qsa(query[row:row + 1], key, value, indices[row:row + 1], scale)
    torch.testing.assert_close(out[row:row + 1], expected, atol=0.002, rtol=0.008)
print("64 request slots, one 256K, 63 x 1K, 5 per-request comparisons pass; ms:",
      do_bench(run, warmup=20, rep=60), flush=True)
