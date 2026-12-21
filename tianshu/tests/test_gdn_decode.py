import torch
from gdn_decode import gdn_decode
from triton.testing import do_bench
torch.manual_seed(42)
for count in (1, 8):
    q, k, v = [torch.randn(count, 1, 48, 128, dtype=torch.bfloat16, device="cuda") for _ in range(3)]
    g = -torch.rand(count, 1, 48, device="cuda")
    beta = torch.rand_like(g)
    state = torch.randn(count, 48, 128, 128, device="cuda")
    def run():
        return gdn_decode(q, k, v, g, beta, state, True)
    out, new = run()
    qf, kf = [x[:, 0].float() for x in (q,k)]
    qf = qf * torch.rsqrt(qf.square().sum(-1,keepdim=True)+1e-6) / 128**0.5
    kf = kf * torch.rsqrt(kf.square().sum(-1,keepdim=True)+1e-6)
    ref = state * g[:,0,:,None,None].exp()
    delta = (v[:,0].float() - (ref*kf[...,None]).sum(-2)) * beta[:,0,:,None]
    ref = ref + kf[...,None] * delta[...,None,:]
    expected = (ref * qf[...,None]).sum(-2).bfloat16()
    torch.testing.assert_close(new, ref, atol=8e-6, rtol=8e-6)
    torch.testing.assert_close(out[:,0].float(), expected.float(), atol=0.002, rtol=0.008)
    print(count, "output_max_abs", (out[:,0]-expected).abs().max().item(), "ms",do_bench(run,warmup=20,rep=60))
