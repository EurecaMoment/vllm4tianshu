import torch
from transformers import AutoConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextRotaryEmbedding, apply_rotary_pos_emb,
)
from qsa_multimodal_rope import rotate_qsa

config = AutoConfig.from_pretrained("/model", local_files_only=True).text_config
torch.manual_seed(42)
device = "cuda"
width, rotary_dim = config.indexer_head_dim, int(config.head_dim * config.rope_parameters["partial_rotary_factor"])
sections = config.rope_parameters["mrope_section"]
rotary = Qwen4ExpTextRotaryEmbedding(config).to(device)
positions = torch.tensor([[5, 5, 5, 5, 7], [5, 5, 6, 6, 7], [5, 6, 5, 6, 7]], device=device)
x = torch.randn(5, 4, width, dtype=torch.bfloat16, device=device)
c, s = rotary(x, torch.arange(32, device=device).expand(3, 1, -1))
table = torch.cat((c[0, :, :rotary_dim // 2], s[0, :, :rotary_dim // 2]), dim=-1)
for ids in (positions, positions[0]):
    cos, sin = rotary(x, ids.expand(3, -1).unsqueeze(1))
    expected = apply_rotary_pos_emb(x.transpose(0, 1).unsqueeze(0), cos=cos, sin=sin)
    actual = rotate_qsa(x, ids, table, rotary_dim, sections)
    torch.testing.assert_close(actual, expected.squeeze(0).transpose(0, 1), atol=0, rtol=0)
    print("checkpoint M-RoPE layout", tuple(ids.shape), "BF16 exact", flush=True)

from qsa_multimodal_rope import pool_qsa_request
raw = torch.randn(5, 1, width, dtype=torch.bfloat16, device=device)
p1, g1, keys, pos = pool_qsa_request(raw[:2], positions[:, :2], 0, raw[:0], positions[:, :0], 4)
assert not len(p1) and not g1.numel()
p2, g2, keys, pos = pool_qsa_request(raw[2:], positions[:, 2:], 2, keys, pos, 4)
torch.testing.assert_close(p2, raw[:4].float().mean(0, keepdim=True).bfloat16(), atol=0, rtol=0)
assert torch.equal(g2, positions[:, :1])
assert torch.equal(keys, raw[4:])
assert torch.equal(pos, positions[:, 4:])
print("chunk boundary preserves exact pooled keys and first-token THW", flush=True)

from qsa_multimodal_rope import pool_paged_keys
keys = torch.randn(7, width, device=device, dtype=torch.bfloat16)
coords = torch.tensor([[5, 5, 5, 5, 7, 8, 8], [5, 5, 6, 6, 7, 8, 8],
                       [5, 6, 5, 6, 7, 8, 9]], device=device)
state = torch.zeros(3, width, device=device, dtype=torch.float32)
state_pos = torch.zeros(3, 3, device=device, dtype=torch.long)

def pool(keys, coords, offsets, requests, logical, slots):
    def tensor(data):
        return torch.tensor(data, device=device)
    return pool_paged_keys(keys, coords, tensor(offsets), tensor(requests),
                           tensor(logical), state, state_pos, tensor(slots), 4)

pool(keys[[0, 1, 4]], coords[:, [0, 1, 4]], [0, 2, 3], [0, 0, 1], [0, 1, 0], [1, 2])
pooled, starts = pool(keys[[5, 2, 3]], coords[:, [5, 2, 3]], [0, 1, 3], [0, 1, 1], [1, 2, 3], [2, 1])
torch.testing.assert_close(pooled[-1], keys[:4].float().mean(0).bfloat16(), atol=0, rtol=0)
assert torch.equal(starts[:, -1], coords[:, 0])
torch.testing.assert_close(state[2], keys[[4, 5]].float().sum(0), atol=0, rtol=0)
assert torch.equal(state_pos[2], coords[:, 4])
assert state[1].count_nonzero() == 0
print("interleaved requests preserve independent QSA keys and THW across chunk boundaries", flush=True)

from qsa_multimodal_rope import store_compressed_keys
storage = torch.zeros((3, 1, 64, width), device=device, dtype=torch.bfloat16)
cache = storage.transpose(1, 2)
store_compressed_keys(pooled, cache, torch.tensor([-1, 65, 131], device=device))
torch.testing.assert_close(storage[1, 0, 1], pooled[1], atol=0, rtol=0)
torch.testing.assert_close(storage[2, 0, 3], pooled[2], atol=0, rtol=0)
assert storage[0].count_nonzero() == 0
print("CoreX Triton compressed key cache stores only live slots", flush=True)
