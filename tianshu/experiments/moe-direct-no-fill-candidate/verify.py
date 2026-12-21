"""Compare the baseline and compact direct BF16 MoE projections on CoreX."""
import statistics

import torch
from vllm.plugins import load_general_plugins

load_general_plugins()
from vllm import _custom_ops as ops
from vllm_iluvatar.model_executor.moe_project_corex43 import project as baseline
from moe_project_corex43 import project as candidate


def benchmark(run, sentinel, outputs, reference):
    run()
    torch.cuda.synchronize()
    for actual, expected in zip(outputs, reference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(12):
            run()
    for tensor in outputs:
        tensor.fill_(sentinel)
    graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip(outputs, reference, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return graph


def measure(graph):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(8):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 96


def main():
    torch.manual_seed(42)
    torch.set_default_device("cuda")

    def bf(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16) / 8

    w1, w2 = bf(256, 512, 2048), bf(256, 2048, 256)
    for rows in (1, 4, 8, 9, 16):
        x = bf(rows, 2048)
        ids = torch.rand(rows, 256).topk(8).indices.int().flatten()
        if rows > 1:
            ids[8:16] = ids[:8]
        ids[-1] = -1
        scores = torch.rand(rows, 8)
        scores /= scores.sum(1, keepdim=True)
        first = torch.empty((rows, 8, 512), dtype=torch.bfloat16)
        hidden = torch.empty((rows * 8, 256), dtype=torch.bfloat16)
        second = torch.empty((rows, 8, 2048), dtype=torch.bfloat16)
        out = torch.empty_like(x)
        outputs = (first, hidden, second, out)

        def run(project, padded):
            project(x, w1, first, scores, None, ids, padded, False, 8, 16)
            torch.ops._C.silu_and_mul(hidden, first.view(-1, 512))
            project(hidden, w2, second, scores, None, ids, padded, True, 1, 16)
            ops.moe_sum(second, out)

        def run_baseline():
            padded = torch.full((1,), rows * 8 * 16, dtype=torch.int32)
            run(baseline, padded)

        def run_candidate():
            run(candidate, None)

        run_baseline()
        reference = [t.clone() for t in outputs]
        base_graph = benchmark(run_baseline, float("nan"), outputs, reference)
        candidate_graph = benchmark(run_candidate, float("nan"), outputs, reference)
        baseline_ms, candidate_ms = zip(
            *( (measure(base_graph), measure(candidate_graph)) for _ in range(3) )
        )
        old, new = statistics.median(baseline_ms), statistics.median(candidate_ms)
        print(f"EXACT EAGER+GRAPH rows={rows} baseline_ms={old:.4f} candidate_ms={new:.4f} speedup={old/new:.3f}", flush=True)


if __name__ == "__main__":
    main()
