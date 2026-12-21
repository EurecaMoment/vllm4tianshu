import torch
from qsa_decode_split import paged_qsa, split_qsa
from qsa_sparse import sparse_qsa

torch.manual_seed(42)
device = "cuda"
heads, kv_heads, width, size = 6, 2, 256, 16
q = torch.randn(4, heads, width, device=device, dtype=torch.bfloat16)
storage = torch.randn(17, kv_heads, size, width * 2, device=device, dtype=torch.bfloat16)
keys, values = storage.transpose(1, 2).split(width, dim=-1)
table = torch.tensor([[8, 9, 1], [3, 4, 0], [15, 2, 7]], device=device, dtype=torch.int32)
requests = torch.tensor([0, 2, 1, 2], device=device, dtype=torch.int32)
indices = torch.randint(0, 48, (4, 67), device=device, dtype=torch.int32)
indices[0, -4:] = -1
indices[3].fill_(-1)
scale = width ** -0.5
out = torch.empty_like(q)
paged_qsa(q, keys, values, indices, table, requests, scale, out)
for token, request in enumerate(requests):
    rows = table[request].long()
    k = keys[rows].reshape(-1, kv_heads, width).contiguous()
    v = values[rows].reshape_as(k).contiguous()
    query, selected = q[token:token + 1], indices[token:token + 1]
    expected = sparse_qsa(query, k, v, selected, scale)
    torch.testing.assert_close(out[token:token + 1], expected, atol=0.003, rtol=0.008)
    torch.testing.assert_close(split_qsa(query, k, v, selected, scale), expected, atol=0.003, rtol=0.008)
gate = torch.randn_like(q)
no_gate = out.clone()
paged_qsa(q, keys, values, indices, table, requests, scale, out, gate)
torch.testing.assert_close(out, no_gate * gate.sigmoid(), atol=0, rtol=0)
print("paged QSA parity: disjoint pages, 3 requests, shared request, padding and output gate", flush=True)
from qsa_decode_split import store_paged_qsa
slots = torch.tensor([4, 44, -1, 129], device=device)
data = torch.randn(4, kv_heads, width, device=device, dtype=q.dtype)
expected_keys, expected_values = keys.clone(), values.clone()
for row, slot in enumerate(slots.tolist()):
    if slot >= 0:
        expected_keys[slot // size, slot % size] = data[row]
        expected_values[slot // size, slot % size] = -data[row]
store_paged_qsa(data, -data, keys, values, slots)
torch.testing.assert_close(keys, expected_keys, atol=0, rtol=0)
torch.testing.assert_close(values, expected_values, atol=0, rtol=0)
print("paged KV store: BF16 exact with padded slots", flush=True)
