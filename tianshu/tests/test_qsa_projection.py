import torch
from transformers import AutoConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextRMSNorm,
    Qwen4ExpTextRotaryEmbedding,
    apply_rotary_pos_emb,
)
from qsa_corex43 import project_qkv_gate

config = AutoConfig.from_pretrained("/model", local_files_only=True).text_config
device = torch.device("cuda")
torch.manual_seed(42)
head_dim = config.head_dim
q_norm = Qwen4ExpTextRMSNorm(head_dim, eps=config.rms_norm_eps).to(device)
k_norm = Qwen4ExpTextRMSNorm(head_dim, eps=config.rms_norm_eps).to(device)
rotary = Qwen4ExpTextRotaryEmbedding(config, device=device)
position = torch.arange(10, 18, device=device)
with torch.no_grad():
    q_norm.weight.normal_()
    k_norm.weight.normal_()
    for heads, kv_heads in [(24, 2), (3, 1)]:
        q_width, kv_width = heads * head_dim, kv_heads * head_dim
        qkv = torch.randn(8, 2 * (q_width + kv_width), device=device, dtype=torch.bfloat16)
        cos, sin = rotary(qkv, position.expand(3, 1, -1))
        def apply(position_ids, query, key):
            assert torch.equal(position_ids, position)
            query = query.reshape(1, 8, heads, head_dim).transpose(1, 2)
            key = key.reshape(1, 8, kv_heads, head_dim).transpose(1, 2)
            query, key = apply_rotary_pos_emb(query, key, cos, sin)
            return query.transpose(1, 2).reshape(8, -1), key.transpose(1, 2).reshape(8, -1)
        actual = project_qkv_gate(qkv, position, heads, kv_heads, head_dim, q_norm, k_norm, apply)
        raw_q, raw_k, raw_v = qkv.split((q_width * 2, kv_width, kv_width), -1)
        q, gate = raw_q.reshape(8, heads, head_dim * 2).split(head_dim, dim=-1)
        q = q_norm(q).reshape(8, -1)
        k = k_norm(raw_k.reshape(8, kv_heads, head_dim)).reshape(8, -1)
        expected_q, expected_k = apply(position, q, k)
        for observed, expected in zip(actual, (expected_q, expected_k, raw_v, gate.reshape(8, -1)), strict=True):
            torch.testing.assert_close(observed, expected, atol=0, rtol=0)
        print(heads, kv_heads, "Q/K/V/gate exact", flush=True)
