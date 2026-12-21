"""Compare the exact FP32 recurrence option with the original kernel."""
import argparse
import importlib.util
from itertools import accumulate
from pathlib import Path
from statistics import median

import torch
from vllm.plugins import load_general_plugins

load_general_plugins()
from gdn_corex43 import prefill as candidate


def reference_prefill():
    path = Path(__file__).resolve().parents[2] / "optimize" / "gdn_corex43.py"
    spec = importlib.util.spec_from_file_location("gdn_corex43_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.prefill


baseline = reference_prefill()


def exact(name, before, after):
    dtype = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[before.dtype]
    a, b = before.view(dtype), after.view(dtype)
    if not torch.equal(a, b):
        delta = before.float() - after.float()
        max_error = delta.abs().max().item()
        mismatch = torch.count_nonzero(a != b).item()
        raise RuntimeError(f"{name}: {mismatch}/{a.numel()} differ, max absolute error {max_error}")


def timed_pair(reference, optimized, repeats):
    # Warm-up and compilation are excluded. Include all precompute launches.
    reference()
    optimized()
    torch.cuda.synchronize()
    samples = [[], []]
    for i in range(repeats):
        order = (0, 1) if i % 2 == 0 else (1, 0)
        for j in order:
            op = (reference, optimized)[j]
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            op()
            end.record()
            end.synchronize()
            samples[j].append(start.elapsed_time(end))
    return tuple(median(sample) for sample in samples)


def verify(lengths, packed, normalize, repeats):
    device = "cuda"
    batch, tokens = (1, sum(lengths)) if packed else (len(lengths), lengths[0])
    key_heads, value_heads, width = 8, 16, 128
    q, k = (
        torch.randn(batch, tokens, key_heads, width, device=device, dtype=torch.bfloat16)
        for _ in range(2)
    )
    if not normalize:
        # The live prefill worker gets BF16 Q/K from the fused post-conv
        # operator, which has already applied normalization.
        def norm(x):
            xf = x.float()
            return (xf * torch.rsqrt(xf.square().sum(-1, keepdim=True) + 1e-6)).to(x.dtype)
        q, k = norm(q), norm(k)
    v = torch.randn(batch, tokens, value_heads, width, device=device, dtype=torch.bfloat16)
    g = -torch.rand(batch, tokens, value_heads, device=device) * .15
    beta = torch.rand_like(g)
    state = torch.randn(len(lengths), value_heads, width, width, device=device) / 32
    offsets = (torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device=device)
               if packed else None)
    shared = (q, k, v, g, beta, state, True, offsets, normalize)

    def reference():
        return baseline(*shared, None)

    def optimized():
        return candidate(*shared, None, precompute_qk=True)

    out, final = reference()
    out_opt, final_opt = optimized()
    exact("BF16 output", out, out_opt)
    exact("FP32 final state", final, final_opt)

    if len(lengths) == 1:
        check_output_and_carry(q, k, v, g, beta, state, normalize, out)

    old, new = timed_pair(reference, optimized, repeats)
    print(f"BITWISE_PASS lengths={lengths} packed={packed} normalize={normalize} "
          f"baseline_ms={old:.4f} candidate_ms={new:.4f} speedup={old/new:.3f}", flush=True)


def check_output_and_carry(q, k, v, g, beta, state, normalize, out):
    # Carry FP32 state across independent scheduler chunks, comparing both
    # backends on the same boundaries and preserving an in-place buffer tail.
    if q.shape[1] < 2048:
        return
    base_state = state
    opt_state = state
    pieces = []
    for first in range(0, q.shape[1], 1024):
        current = tuple(t[:, first:first+1024].contiguous() for t in (q, k, v, g, beta))
        base, base_state = baseline(*current, base_state, True, None, normalize, None)
        buffer = torch.full((base.numel() + 8,), 17, dtype=v.dtype, device=v.device)
        actual, opt_state = candidate(
            *current, opt_state, True, None, normalize, buffer, precompute_qk=True,
        )
        exact("chunk BF16 output", base, actual)
        exact("chunk FP32 final state", base_state, opt_state)
        exact("output buffer", base.flatten(), buffer[:-8])
        exact("output buffer tail", torch.full_like(buffer[-8:], 17), buffer[-8:])
        pieces.append(base)
    exact("split vs uninterrupted baseline output", out, torch.cat(pieces, dim=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=8)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    torch.manual_seed(42)
    with torch.inference_mode():
        for normalize in (False, True):
            for lengths, packed in (
                ((1024,), True), ((4096,), True), ((1024,) * 4, False),
                ((1001, 983, 1023, 1089), True),
            ):
                verify(lengths, packed, normalize, args.repeats)


if __name__ == "__main__":
    main()
