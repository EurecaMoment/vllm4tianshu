import torch
from indexer_corex43 import qwen_qsa_indexer_topk_expand

def verify(contexts, cols):
    device = "cuda"
    ratio, budget = 4, 12
    seq = torch.tensor(contexts, device=device, dtype=torch.int32)
    positions = seq - 1
    t2r = torch.arange(len(contexts), device=device, dtype=torch.int32)
    valid = seq // ratio
    scores = torch.randn(len(contexts), cols, device=device).bfloat16()
    out = torch.empty(len(contexts), budget + ratio - 1, dtype=torch.int32, device=device)
    qwen_qsa_indexer_topk_expand(scores, valid, positions, seq, t2r, budget, ratio, out)
    for i, n in enumerate(contexts):
        num_blocks = n // ratio
        blocks = scores[i, :num_blocks].topk(min(num_blocks, budget // ratio)).indices.tolist()
        expected = [b * ratio + offset for b in blocks for offset in range(ratio)]
        expected += list(range(num_blocks * ratio, n))
        expected += [-1] * (out.shape[1] - len(expected))
        assert out[i].tolist() == expected, (n, expected, out[i].tolist())
    print(contexts, "grouped top-k, causal tail and padding match", flush=True)

torch.manual_seed(42)
verify([0, 1, 3], 0)
verify([0, 1, 3, 4, 6, 11, 12, 19, 32, 39], 10)

from indexer_corex43 import qwen_qsa_indexer_mqa_logits

def verify_logits():
    device = "cuda"
    q = torch.randn(5, 4, 128, device=device, dtype=torch.bfloat16)
    cache = torch.randn(29, 4, 1, 128, device=device, dtype=torch.bfloat16)
    table = torch.tensor([[5, 2, 4], [0, 1, 2], [8, 9, 21]], device=device, dtype=torch.int32)
    q_offsets = torch.tensor([0, 3, 3, 5], device=device, dtype=torch.int32)
    kv_offsets = torch.tensor([0, 11, 11, 21], device=device, dtype=torch.int32)
    visible = torch.tensor([0, 8, 11, 7, 9], device=device, dtype=torch.int32)
    ids = torch.empty_like(visible)
    caps = torch.empty_like(visible)
    output = torch.empty(5, 32, device=device, dtype=q.dtype)
    scores = qwen_qsa_indexer_mqa_logits(q, q_offsets, kv_offsets, cache, table, visible,
        logits=output, req_ids=ids, vis_cap=caps, max_context_len=11, max_q_len=3, max_kv_len=11)
    assert ids.tolist() == [0, 0, 0, 2, 2]
    assert torch.equal(visible, caps)
    for row, req in enumerate(ids.tolist()):
        keys = cache[table[req].long()].view(-1, 128)[:visible[row]]
        ref = ((q[row].float() @ keys.float().T).relu().sum(0) * 128 ** -0.5).bfloat16()
        torch.testing.assert_close(scores[row, :visible[row]], ref, atol=0.012, rtol=0.008)
        assert torch.isneginf(scores[row, visible[row]:]).all().item()
    print("causal paged QSA indexer parity with segmented inputs and an empty request", flush=True)

verify_logits()

from indexer_corex43 import qwen_qsa_build_metadata

def verify_metadata():
    device = "cuda"
    qs = torch.tensor([0, 3, 5], device=device, dtype=torch.int32)
    lengths = torch.tensor([8, 19], device=device, dtype=torch.int32)
    reqs = torch.tensor([0, 0, 0, 1, 1, 0], device=device, dtype=torch.int32)
    table = torch.tensor([[7, 9], [4, 3]], device=device, dtype=torch.int32)
    main = torch.tensor([117, 118, 119, 49, 50, -1], device=device, dtype=torch.int64)
    pos, slots = qwen_qsa_build_metadata(
        qs, lengths, reqs, table, main, torch.empty_like(reqs), torch.empty_like(main),
        6, 5, 4, 4, None, -1,
    )
    assert pos.tolist() == [5, 6, 7, 17, 18, -1]
    assert slots.tolist() == [-1, -1, 29, -1, -1, -1]
    print("chunked-prefill QSA metadata, compressed slots and padded rows match", flush=True)

verify_metadata()
