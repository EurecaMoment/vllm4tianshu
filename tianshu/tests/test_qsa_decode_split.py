import math
import torch
from triton.testing import do_bench
from qsa_sparse import sparse_qsa
from qsa_decode_split import split_qsa

torch.manual_seed(42)
for length, count, tokens in ((129, 33, 4), (262144, 2051, 1), (262144, 2051, 8)):
    q = torch.randn(tokens, 24, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(length, 2, 256, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    idx = torch.randint(length, (tokens, count), device="cuda", dtype=torch.int32)
    idx[:, -3:] = -1
    if tokens > 1:
        idx[-1].fill_(-1)
    scale = 1 / math.sqrt(256)
    gathered_k = k[idx.clamp_min(0).long()].float().repeat_interleave(12, dim=2)
    gathered_v = v[idx.clamp_min(0).long()].float().repeat_interleave(12, dim=2)
    scores = torch.einsum("thd,tshd->ths", q.float(), gathered_k) * scale
    scores = scores.masked_fill(idx[:, None, :] < 0, -torch.inf)
    probs = scores.softmax(-1).nan_to_num()
    expected = torch.einsum("ths,tshd->thd", probs, gathered_v).bfloat16()
    result = sparse_qsa(q, k, v, idx, scale)
    torch.testing.assert_close(result.float(), expected.float(), atol=0.004, rtol=0.008)
    print("context", length, "selected", count, "max_abs_error",
          (result.float() - expected.float()).abs().max().item(),
          "ms", do_bench(lambda: sparse_qsa(q, k, v, idx, scale), warmup=20, rep=75), flush=True)

    for tile in (16, 32, 64):
        def run():
            return split_qsa(q, k, v, idx, scale, tile)
        observed = run()
        torch.testing.assert_close(observed.float(), expected.float(), atol=0.004, rtol=0.008)
        print("split", length, tokens, tile, "ms", do_bench(run, warmup=15, rep=40), flush=True)
