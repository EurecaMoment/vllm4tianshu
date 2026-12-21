"""Compare QSA direct output with the installed temporary-output baseline."""

import argparse
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch
import vllm_iluvatar.models.qwen4_exp.qsa_corex43 as baseline_module

from qsa_corex43 import _disjoint_from_output, paged_qsa

sys.path.append(str(Path(__file__).resolve().parents[1] / "qsa-head-group"))
from verify import build_case, timed


def assert_exact(expected, actual):
    changed = int((expected.view(torch.int16) != actual.view(torch.int16)).sum().item())
    if changed or not torch.isfinite(actual).all().item():
        raise AssertionError(f"QSA differs in {changed} BF16 elements")


def verify_case(rows, selected, requests, iterations, use_gate):
    query, keys, values, indices, table, owners, scale, gate = build_case(
        rows, selected, requests
    )
    if not use_gate:
        gate = None
    buffers = (query, keys, values, gate, indices, table, owners)
    output_storage = torch.full(
        (rows + 2, *query.shape[1:]), 7, device=query.device, dtype=query.dtype
    )
    output = output_storage[1:-1]
    expected = torch.empty_like(query)
    assert _disjoint_from_output(output, *buffers)

    def baseline():
        baseline_module.paged_qsa(query, keys, values, indices, table, owners,
                                  scale, expected, gate)

    def direct():
        paged_qsa(query, keys, values, indices, table, owners, scale, output, gate)

    baseline()
    direct()
    assert_exact(expected, output)
    assert bool((output_storage[0] == 7).all().item())
    assert bool((output_storage[-1] == 7).all().item())

    old, new = [], []
    for attempt in range(5):
        if attempt % 2:
            new.append(timed(direct, iterations))
            old.append(timed(baseline, iterations))
        else:
            old.append(timed(baseline, iterations))
            new.append(timed(direct, iterations))
    print(json.dumps(dict(
        rows=rows, selected=selected, requests=requests, gate=use_gate,
        exact=True, baseline_ms=statistics.median(old), direct_ms=statistics.median(new),
    )), flush=True)


def verify_fallback(mode):
    query, keys, values, indices, table, owners, scale, gate = build_case(64, 1024, 2)
    if mode == "strided":
        output = torch.empty((*query.shape[:-1], query.shape[-1] * 2),
                             dtype=query.dtype, device=query.device)[..., ::2]
    elif mode == "query":
        output = query
    elif mode == "gate":
        output = gate
    else:
        keys, values = keys.contiguous(), values.contiguous()
        backing = keys if mode == "keys" else values
        output = backing.flatten()[:query.numel()].view_as(query)

    assert not _disjoint_from_output(
        output, query, keys, values, gate, indices, table, owners
    )
    expected = torch.empty_like(query)
    baseline_module.paged_qsa(query, keys, values, indices, table, owners,
                              scale, expected, gate)
    paged_qsa(query, keys, values, indices, table, owners, scale, output, gate)
    assert_exact(expected, output)
    print(json.dumps(dict(fallback=mode, exact=True)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if hasattr(baseline_module, "_disjoint_from_output") or (
        "head_group" in inspect.signature(baseline_module.paged_qsa).parameters
    ):
        parser.error("the runtime import must resolve to the unmodified baseline")
    torch.manual_seed(42)
    for mode in ("strided", "query", "gate", "keys", "values"):
        verify_fallback(mode)
    for rows, selected, requests, use_gate in (
        (16, 1024, 16, True),
        (4096, 1024, 4, True),
        (4096, 2048, 1, False),
    ):
        verify_case(rows, selected, requests, args.iterations, use_gate)


if __name__ == "__main__":
    main()
