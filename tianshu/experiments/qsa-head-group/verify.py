"""Compare the isolated grouped QSA kernel with the runtime BF16 kernel."""

import argparse
import inspect
import json
import statistics

import torch
from vllm_iluvatar.models.qwen4_exp.qsa_corex43 import paged_qsa as baseline

from qsa_corex43 import paged_qsa as candidate


def build_case(rows, selected, requests, kv_heads=1, adversarial=False):
    page_size, width = 16, 256
    context = ((selected + page_size - 1) // page_size) * page_size
    pages_per_request = context // page_size
    pages = requests * pages_per_request
    cache = torch.randn(
        (pages, kv_heads, page_size, 2 * width), device="cuda", dtype=torch.bfloat16
    )
    keys, values = cache.transpose(1, 2).split(width, dim=-1)
    table = torch.randperm(pages, device="cuda", dtype=torch.int32)
    table = table.reshape(requests, pages_per_request)
    query = torch.randn((rows, 8, width), device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(query)
    row = torch.arange(rows, device="cuda", dtype=torch.int32)
    request = row % requests
    # Vary row visibility as in a causal prefill. Keep the actual split width
    # while shuffling selected logical positions inside each valid row.
    logical = torch.arange(selected, device="cuda", dtype=torch.int32)[None, :]
    order = torch.randperm(selected, device="cuda", dtype=torch.int32)[None, :]
    visible = (row * 31 % selected + 1)[:, None]
    indices = torch.where(logical < visible, order * 17 % context, -1)
    if adversarial:
        indices[0].fill_(-1)
        indices[1, :7] = context + 123
        table[0, -1] = -1
        padded = torch.empty((rows, selected * 2), device="cuda", dtype=torch.int32)
        padded[:, ::2].copy_(indices)
        indices = padded[:, ::2]
    return query, keys, values, indices, table, request, width ** -0.5, gate


def timed(call, iterations):
    start = torch.cuda.Event(enable_timing=True)
    finish = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        call()
    finish.record()
    finish.synchronize()
    return start.elapsed_time(finish) / iterations


def verify_case(rows, selected, requests, group, iterations, kv_heads=1,
                adversarial=False, use_gate=True):
    query, keys, values, indices, table, request, scaling, gate = build_case(
        rows, selected, requests, kv_heads, adversarial
    )
    if not use_gate:
        gate = None
    actual = torch.empty_like(query)
    expected = torch.empty_like(query)

    def run_baseline():
        baseline(query, keys, values, indices, table, request, scaling, expected, gate)

    def run_candidate():
        candidate(
            query, keys, values, indices, table, request, scaling, actual,
            gate, head_group=group,
        )

    run_baseline()
    run_candidate()
    torch.cuda.synchronize()
    changed = int((expected.view(torch.int16) != actual.view(torch.int16)).sum().item())
    finite = bool(torch.isfinite(actual).all().item())
    report = dict(
        rows=rows, selected=selected, requests=requests, kv_heads=kv_heads,
        group=group, gate=use_gate, adversarial=adversarial, changed_elements=changed,
        finite=finite,
    )
    if changed or not finite:
        report["max_abs"] = (expected.float() - actual.float()).abs().max().item()
        print(json.dumps(report), flush=True)
        return False
    if not adversarial:
        old, new = [], []
        for attempt in range(5):
            if attempt % 2:
                new.append(timed(run_candidate, iterations))
                old.append(timed(run_baseline, iterations))
            else:
                old.append(timed(run_baseline, iterations))
                new.append(timed(run_candidate, iterations))
        report.update(
            baseline_ms=statistics.median(old), candidate_ms=statistics.median(new)
        )
        report["speedup"] = report["baseline_ms"] / report["candidate_ms"]
    print(json.dumps(report), flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=int, choices=(2, 4), default=2)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if "head_group" in inspect.signature(baseline).parameters:
        parser.error("the runtime import must resolve to the unmodified baseline")
    torch.manual_seed(42)
    cases = [
        (16, 1024, 16, 1, False, True),
        (64, 129, 3, 2, True, False),
        (1024, 1024, 1, 1, False, True),
        (2048, 1024, 2, 1, False, True),
        (4096, 1024, 4, 1, False, True),
        (4096, 2048, 1, 1, False, True),
    ]
    passed = True
    for rows, selected, requests, kv_heads, adversarial, gate in cases:
        passed = verify_case(
            rows, selected, requests, args.group, args.iterations, kv_heads,
            adversarial, gate,
        ) and passed
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
