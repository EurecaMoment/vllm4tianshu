"""Test CoreX skinny HC projection dispatch with BF16 inputs and FP32 accumulation."""
import argparse
import json
import statistics
import torch
from vllm.triton_utils import triton, tl


@triton.jit
def skinny(X, W, P, Y, K: tl.constexpr, N: tl.constexpr,
           BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr, SPLITS: tl.constexpr):
    m = tl.program_id(0)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    start = tl.program_id(2) * triton.cdiv(K, SPLITS)
    k = start + tl.arange(0, BLOCK_K)
    x = tl.load(X + m * K + k, k < K, 0).to(tl.float32)
    w = tl.load(W + n[:, None] * K + k[None, :],
                (n[:, None] < N) & (k[None, :] < K), 0).to(tl.float32)
    part = tl.sum(w * x[None, :], 1)
    if SPLITS == 1:
        tl.store(Y + m * N + n, part, n < N)
    else:
        tl.store(P + (m * SPLITS + tl.program_id(2)) * N + n, part, n < N)


@triton.jit
def merge(P, Y, N: tl.constexpr, SPLITS: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    s = tl.arange(0, SPLITS)
    p = tl.load(P + (m * SPLITS + s[:, None]) * N + n[None, :], n[None, :] < N, 0)
    tl.store(Y + m * N + n, tl.sum(p, 0), n < N)


def test(m, n, k):
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * (k ** -0.5)
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    reference = torch.nn.functional.linear(x, w)

    def timing(fn):
        fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(12):
                fn()
        graph.replay()
        torch.cuda.synchronize()
        times = []
        for _ in range(3):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(8):
                graph.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) * 1000 / 96)
        return statistics.median(times)

    baseline = timing(lambda: torch.nn.functional.linear(x, w))
    for splits in ((2, 4, 8, 16) if k == 8192 else (1,)):
        blockk = triton.next_power_of_2(triton.cdiv(k, splits))
        part = torch.empty((m, splits, n), device=x.device, dtype=torch.float32)
        for blockn in (1, 2, 4):
            def candidate():
                skinny[(m, triton.cdiv(n, blockn), splits)](
                    x, w, part, output, k, n, blockk, blockn, splits, num_warps=4)
                if splits > 1:
                    merge[(m, triton.cdiv(n, 64))](part, output, n, splits, 64)
            try:
                candidate()
                mismatch = int((output != reference).sum().item())
                delta = (output.float() - reference.float()).abs().max().item()
                elapsed = timing(candidate)
                print(json.dumps(dict(m=m, n=n, k=k, splits=splits, blockn=blockn,
                      baseline_us=baseline, candidate_us=elapsed, mismatch=mismatch,
                      max_abs=delta)), flush=True)
            except (RuntimeError, AssertionError) as err:
                print(json.dumps(dict(m=m, n=n, k=k, splits=splits, blockn=blockn,
                      error=str(err).splitlines()[-1])), flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--m", type=int, nargs="+", default=[1, 2, 8, 16, 32])
    torch.manual_seed(42)
    for m in args.parse_args().m:
        for n, k in ((272, 8192), (8192, 256)):
            test(m, n, k)
