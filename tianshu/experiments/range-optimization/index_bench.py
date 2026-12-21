"""Compare the fused QSA index expand with the current CoreX implementation."""
import importlib.util
from pathlib import Path
import statistics
import torch
from indexer_corex43 import qwen_qsa_indexer_topk_expand as candidate

source = Path(__file__).resolve().parents[1] / "mtp-wiring/qsa-index-verify-parity/indexer_corex43.py"
spec = importlib.util.spec_from_file_location("reference", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
baseline = module.qwen_qsa_indexer_topk_expand


def measure(fn):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(20):
            fn()
    times = []
    for _ in range(3):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        for _ in range(10):
            graph.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 5)
    return statistics.median(times)


def verify(rows, width, stable):
    logits = torch.rand((rows, width), device="cuda", dtype=torch.bfloat16)
    lengths = torch.tensor([i % 5 * (width + 1) // 4 for i in range(rows)],
                           dtype=torch.int32, device="cuda")
    positions = lengths * 4 + torch.arange(rows, device="cuda") % 4 - 1
    seq = positions + 1
    req = torch.arange(rows, dtype=torch.int32, device="cuda")
    a, b = (torch.empty((rows, 2051), device="cuda", dtype=torch.int32) for _ in range(2))
    args = (logits, lengths, positions, seq, req, 2048, 4)
    baseline(*args, a, stable_decode=stable)
    candidate(*args, b, stable_decode=stable)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    before = measure(lambda: baseline(*args, a, stable_decode=stable))
    after = measure(lambda: candidate(*args, b, stable_decode=stable))
    print(f"rows={rows} width={width} stable={stable} exact=True baseline_us={before:.2f} candidate_us={after:.2f}", flush=True)


if __name__ == "__main__":
    torch.manual_seed(42)
    for rows, width in ((1, 256), (2, 512), (16, 2048), (32, 2048), (256, 1024), (4, 65536), (4,0)):
        for stable in (True, False):
            verify(rows, width, stable)
