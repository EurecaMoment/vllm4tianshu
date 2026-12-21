"""Verify CoreX Gram coefficients or the complete upstream GDN chunk pipeline."""
import functools
import importlib
import sys

import torch
from vllm.plugins import load_general_plugins

load_general_plugins()
from kkt import chunk_scaled_dot_kkt_fwd
from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices


def benchmark(run):
    run()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(5):
        run()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 5


def verify_kkt():
    tile, key_heads, value_heads, width = 64, 8, 16, 128
    for lengths, use_decay in [((1024,), True), ((7, 65, 101, 1024), True), ((64, 1), False)]:
        n = sum(lengths)
        k = torch.randn((1, n, key_heads, width), device="cuda", dtype=torch.bfloat16) / 8
        beta = torch.rand((1, n, value_heads), device="cuda")
        g = -torch.rand_like(beta) if use_decay else None
        offsets = torch.tensor([sum(lengths[:i]) for i in range(len(lengths) + 1)],
                               device="cuda", dtype=torch.int32)
        chunks = prepare_chunk_indices(offsets, tile)
        first = 0
        reference = torch.zeros((1, n, value_heads, tile), device="cuda")
        for length in lengths:
            for start in range(first, first + length, tile):
                stop = min(start + tile, first + length)
                key = k[0, start:stop].float().transpose(0, 1)
                gram = (key @ key.transpose(-1, -2)).repeat_interleave(value_heads // key_heads, dim=0)
                gram *= beta[0, start:stop].T[:, :, None]
                if g is not None:
                    decay = g[0, start:stop].T
                    gram *= torch.exp(decay[:, :, None] - decay[:, None, :])
                reference[0, start:stop, :, :stop-start] = gram.tril(-1).transpose(0, 1)
            first += length

        run = functools.partial(chunk_scaled_dot_kkt_fwd, k, g, beta, offsets, chunks)
        actual = run()
        torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-5)
        print("GRAM_PARITY", lengths, use_decay, (actual-reference).abs().max().item(),
              "ms", benchmark(run), flush=True)


def verify_output():
    from output import chunk_fwd_o

    tile, key_heads, value_heads, width = 64, 8, 16, 128
    for lengths in ((64,), (7, 65, 101, 1024)):
        n = sum(lengths)
        q, k = (torch.randn((1, n, key_heads, width), device="cuda", dtype=torch.bfloat16) / 8
                for _ in range(2))
        v = torch.randn((1, n, value_heads, width), device="cuda", dtype=torch.bfloat16) / 8
        g = -torch.rand((1, n, value_heads), device="cuda")
        offsets = torch.tensor([sum(lengths[:i]) for i in range(len(lengths) + 1)],
                               device="cuda", dtype=torch.int32)
        chunks = prepare_chunk_indices(offsets, tile)
        h = torch.randn((1, len(chunks), value_heads, width, width),
                        device="cuda", dtype=torch.bfloat16) / 8
        reference = torch.empty_like(v)
        first, state_chunk = 0, 0
        scale = width ** -0.5
        for length in lengths:
            for start in range(first, first + length, tile):
                stop = min(start + tile, first + length)
                first_term, gram = (t[0, start:stop].float().transpose(0, 1)
                                    .repeat_interleave(value_heads // key_heads, dim=0)
                                    for t in (q, k))
                g_chunk = g[0, start:stop].T
                prior = (first_term @ h[0, state_chunk].float().transpose(-1, -2))
                prior *= g_chunk.exp()[..., None]
                weights = first_term @ gram.transpose(-1, -2)
                weights *= (g_chunk[..., None] - g_chunk[:, None, :]).exp()
                weights = weights.tril().to(v.dtype).float()
                innovation = weights @ v[0, start:stop].transpose(0, 1).float()
                reference[0, start:stop] = (prior * scale + innovation * scale).transpose(0, 1)
                state_chunk += 1
            first += length
        buffer = torch.empty((v.numel() + 64,), device=v.device, dtype=v.dtype)
        buffer[-64:].fill_(17)
        run = functools.partial(chunk_fwd_o, q, k, v, h, g, scale, offsets, chunks,
                                core_attn_out=buffer)
        actual = run()
        torch.testing.assert_close(actual.float(), reference.float(), rtol=0.008, atol=5e-5)
        torch.testing.assert_close(buffer[-64:], torch.full_like(buffer[-64:], 17))
        print("OUTPUT_PARITY", lengths, (actual-reference).abs().max().item(),
              "ms", benchmark(run), flush=True)


def verify_chunk():
    chunk = importlib.import_module("vllm.third_party.flash_linear_attention.ops.chunk")
    from vllm_iluvatar.model_executor.gdn_corex43 import prefill

    chunk.chunk_scaled_dot_kkt_fwd = chunk_scaled_dot_kkt_fwd
    if "--corex-output" in sys.argv[2:]:
        from output import chunk_fwd_o

        chunk.chunk_fwd_o = chunk_fwd_o
    if "--corex-wy" in sys.argv[2:]:
        from wy import recompute_w_u_fwd

        chunk.recompute_w_u_fwd = recompute_w_u_fwd
    if "--torch-solve" in sys.argv[2:]:
        from solve import solve_tril

        chunk.solve_tril = solve_tril
    for name in ("chunk_local_cumsum", "chunk_scaled_dot_kkt_fwd", "solve_tril",
                 "recompute_w_u_fwd", "chunk_gated_delta_rule_fwd_h", "chunk_fwd_o"):
        stage = getattr(chunk, name)

        def traced(*args, op=stage, label=name, **kwargs):
            print("START", label, flush=True)
            result = op(*args, **kwargs)
            torch.cuda.synchronize()
            print("PASS", label, flush=True)
            return result

        setattr(chunk, name, traced)

    clean_stages = {}
    for lengths in ((1024,), (1024,) * 4, (1001, 983, 1023, 1089), (1024,) * 16):
        n = sum(lengths)
        q, k = (torch.randn(1, n, 8, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2))
        normalize = "--prenormalized" not in sys.argv[2:]
        if not normalize:
            from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
            q, k = l2norm_fwd(q), l2norm_fwd(k)
        v = torch.randn(1, n, 16, 128, device="cuda", dtype=torch.bfloat16)
        g = -torch.rand(1, n, 16, device="cuda") * 0.15
        beta = torch.rand_like(g)
        initial = torch.randn(len(lengths), 16, 128, 128, device="cuda") / 32
        offsets = torch.tensor([sum(lengths[:i]) for i in range(len(lengths) + 1)],
                               device="cuda", dtype=torch.int32)

        def baseline():
            return prefill(q, k, v, g, beta, initial, True, offsets, normalize, None)

        def candidate():
            return chunk.chunk_gated_delta_rule(
                q, k, v, g, beta, initial_state=initial, output_final_state=True,
                cu_seqlens=offsets, use_qk_l2norm_in_kernel=normalize,
            )

        print("RECURRENT", lengths, benchmark(baseline), flush=True)
        reference = baseline()
        actual = candidate()
        for name, a, b in zip(("output", "FP32 state"), actual, reference, strict=True):
            delta = (a.float() - b.float()).abs()
            print("DELTA", name, delta.max().item(), delta.square().mean().sqrt().item(), flush=True)
            outside = (~torch.isclose(a.float(), b.float(), rtol=0.025, atol=2e-4)).float().mean()
            print("OUTSIDE", name, outside.item(), flush=True)
        if not clean_stages:
            for name in ("chunk_local_cumsum", "chunk_scaled_dot_kkt_fwd", "solve_tril",
                         "recompute_w_u_fwd", "chunk_gated_delta_rule_fwd_h", "chunk_fwd_o"):
                wrapper = getattr(chunk, name)
                clean_stages[name] = wrapper.__kwdefaults__["op"]
                setattr(chunk, name, clean_stages[name])
        print("CHUNKED", lengths, benchmark(candidate), flush=True)


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        {"kkt": verify_kkt, "output": verify_output, "chunk": verify_chunk}[sys.argv[1]]()
