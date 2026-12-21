"""Compare the standalone CoreX fused GDN op with a CPU recurrence."""

import torch
from torch.nn import functional as F

DIM = 128
H = 2
HV = 4
TOKENS = 4


def run_case(state_dtype, dt_dtype, weight_dtype, activation):
    rng = torch.Generator().manual_seed(42)

    def make(shape, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=rng) * 0.2).to(dtype)

    mixed = make((TOKENS, (2 * H + HV) * DIM))
    a = make((TOKENS, HV))
    b = make((TOKENS, HV))
    a_log = make((HV,), torch.float32)
    dt_bias = make((HV,), dt_dtype)
    gate = make((TOKENS, HV, DIM))
    weight = 1 + make((DIM,), weight_dtype)
    backing = make((6, HV + 1, DIM, DIM), state_dtype)
    expected_backing = backing.clone()
    expected_output = torch.zeros((TOKENS, HV, DIM), dtype=torch.bfloat16)
    indices = torch.tensor([[2, 3, 4], [0, 0, 0]], dtype=torch.int32)
    cu = torch.tensor([0, 3, 4], dtype=torch.int32)
    accepted = torch.tensor([2, 0], dtype=torch.int32)
    eps = 1e-5
    scale = DIM**-0.5

    # Request 0 reads its second proposed slot, which is also a destination.
    # Request 1 has no valid source and must write zeros while leaving state intact.
    state = backing[3, :HV].float().clone()
    for t in range(3):
        q, k, v = mixed[t].float().split((H * DIM, H * DIM, HV * DIM))
        q = q.reshape(H, DIM).repeat_interleave(HV // H, dim=0)
        k = k.reshape(H, DIM).repeat_interleave(HV // H, dim=0)
        v = v.reshape(HV, DIM)
        q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6) * scale
        k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)
        decay = torch.exp(-torch.exp(a_log) * F.softplus(a[t].float() + dt_bias.float()))
        beta = b[t].float().sigmoid()
        state *= decay[:, None, None]
        delta = (v - (state * k[:, None, :]).sum(-1)) * beta[:, None]
        state += delta[:, :, None] * k[:, None, :]
        expected_backing[indices[0, t], :HV] = state.to(state_dtype)
        value = (state * q[:, None, :]).sum(-1).to(torch.bfloat16).float()
        rms = torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps)
        gate_input = gate[t].float()
        activated = gate_input.sigmoid() if activation == "sigmoid" else F.silu(gate_input)
        expected_output[t] = (value * rms * weight.float() * activated).to(torch.bfloat16)

    actual_backing = backing.cuda()
    out = torch.empty_like(expected_output, device="cuda")
    torch.ops._C.fused_gdn_decode_post_conv_mtp(
        mixed.cuda(), a.cuda(), b.cuda(), a_log.cuda(), dt_bias.cuda(),
        indices.cuda(), cu.cuda(), accepted.cuda(), actual_backing[:, :HV],
        gate.cuda(), weight.cuda(), out, scale, eps, activation,
    )
    actual_backing = actual_backing.cpu()
    state_atol = 0.002 if state_dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual_backing, expected_backing, rtol=0.003, atol=state_atol)
    torch.testing.assert_close(actual_backing[:, HV], backing[:, HV], rtol=0, atol=0)
    torch.testing.assert_close(out.cpu(), expected_output, rtol=0.015, atol=0.004)
    torch.testing.assert_close(out[-1].cpu(), expected_output[-1], rtol=0, atol=0)
    print(f"PASS {state_dtype=} {dt_dtype=} {weight_dtype=} {activation=}", flush=True)


if __name__ == "__main__":
    import libgdn_decode_corex
    run_case(torch.float32, torch.float32, torch.float32, "sigmoid")
    run_case(torch.bfloat16, torch.bfloat16, torch.bfloat16, "silu")
    run_case(torch.bfloat16, torch.float16, torch.float32, "sigmoid")

