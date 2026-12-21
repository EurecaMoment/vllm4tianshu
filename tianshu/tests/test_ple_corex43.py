import torch
import torch.nn.functional as F
from vllm_iluvatar.models.qwen4_exp.ple_corex43 import ngram_ids, dilated_conv

torch.manual_seed(42)
d = "cuda"
tokens = torch.tensor([4, 2, 7, 11, 13, 17], device=d)
ctx = torch.tensor([[2, 5], [9, 2]], device=d)
offsets = torch.tensor([0, 3, 6], device=d, dtype=torch.int32)
multipliers = torch.tensor([1217, -3631, 59123], device=d)
vocab = torch.arange(31, 47, device=d)
heads = torch.cat((vocab.new_zeros(1), vocab[:-1].cumsum(0)))
actual = ngram_ids(tokens, offsets, ctx, multipliers, vocab, heads, 2)
expected = []
for history, sequence in zip(ctx.tolist(), (tokens[:3].tolist(), tokens[3:].tolist())):
    for token in sequence:
        older, previous = history[-2:]
        pair = (token * 1217) ^ (previous * -3631)
        triple = pair ^ ((2 if previous == 2 else older) * 59123)
        expected.append((torch.tensor([pair] * 8 + [triple] * 8, device=d) % vocab) + heads)
        history.append(token)
torch.testing.assert_close(actual, torch.stack(expected), atol=0, rtol=0)
print("PLE n-gram hashes BF16 checkpoint layout exact", flush=True)

x = torch.randn(12, 8, device=d, dtype=torch.bfloat16)
residual = torch.randn_like(x)
weight = torch.randn(8, 4, device=d, dtype=torch.bfloat16)
state = torch.zeros(3, 8, 9, dtype=x.dtype, device=d)
# As in upstream #55375, slicing the first column of the block table must
# resolve request two to slot 2 instead of the adjacent speculative slot 1.
block_table = torch.tensor([[1, 1, 1, 1], [2, 2, 2, 2]], device=d, dtype=torch.int32)
slots = block_table[:, 0]
assert slots.stride() == (4,)
def run(start, end):
    left, right = x[start:end], x[6+start:6+end]
    data = torch.cat((left, right))
    base = torch.cat((residual[start:end], residual[6+start:6+end]))
    cu = torch.tensor([0, len(left), len(data)], device=d, dtype=torch.int32)
    return dilated_conv(data, base, weight, state, cu, slots, 3).chunk(2)
a = run(0, 2)
b = run(2, 6)
for rank in range(2):
    seq = x[rank*6:(rank+1)*6]
    padded = F.pad(seq.T.unsqueeze(0).float(), (9, 0))
    actual = torch.cat((a[rank], b[rank]))
    expected = F.conv1d(padded, weight[:, None].float(), dilation=3, groups=8).squeeze(0).T
    expected = residual[rank*6:(rank+1)*6] + F.silu(expected.bfloat16())
    torch.testing.assert_close(actual, expected, atol=0.015625, rtol=0.01)
    torch.testing.assert_close(state[rank+1], padded[0, :, -9:].bfloat16(), atol=0, rtol=0)
assert state[0].count_nonzero() == 0
print("PLE 2 requests with chunked dilated convolution and independent state match", flush=True)
