"""Check BF16 parity and time the fallback prefill metadata candidate on CoreX."""

import argparse
import json
from pathlib import Path
import statistics
import sys

import torch
import vllm_iluvatar.models.qwen4_exp.qsa_corex43 as baseline

from qsa_corex43 import paged_qsa

sys.path.append(str(Path(__file__).resolve().parents[1] / "qsa-head-group"))
from verify import build_case, timed


def run_case(rows, selected, requests, adversarial, iterations):
    query, keys, values, indices, table, owners, scaling, gate = build_case(
        rows, selected, requests, kv_heads=2 if adversarial else 1
    )
    if adversarial:
        # Map a 256K logical context onto the compact synthetic physical cache.
        wide_table = torch.empty((requests, 16384 * 2), dtype=table.dtype, device=table.device)
        wide_table = wide_table[:, ::2]
        wide_table.fill_(-1)
        wide_table[:, : table.shape[1]].copy_(table)
        wide_table[:, -1] = table[:, 0]
        wide_table[1, -2] = keys.shape[0]
        wide_table[1, -3] = table[1, 1]
        table = wide_table

        indices[0].fill_(-1)
        indices[1].fill_(262144 - 32)
        indices[2, :6] = torch.tensor(
            [262143, 262144, 262144 - 33, 262144 - 100, -5, 262144 - 32],
            device=indices.device, dtype=indices.dtype,
        )
        padded = torch.empty((rows, selected * 2), dtype=indices.dtype, device=indices.device)
        padded[:, ::2].copy_(indices)
        indices = padded[:, ::2]
        owners = owners.repeat_interleave(2)[::2]

    expected, actual = torch.empty_like(query), torch.empty_like(query)

    def reference():
        baseline.paged_qsa(query, keys, values, indices, table, owners, scaling, expected, gate)

    def candidate():
        paged_qsa(query, keys, values, indices, table, owners, scaling, actual, gate,
                  precompute_cache_bases=True)

    reference()
    candidate()
    changed = int((expected.view(torch.int16) != actual.view(torch.int16)).sum().item())
    if changed or not torch.isfinite(actual).all().item():
        raise AssertionError(f"QSA differs in {changed} BF16 elements ({rows=}, {selected=})")
    report = dict(rows=rows, selected=selected, requests=requests, exact=True,
                  context_capacity=table.shape[1] * keys.shape[1])
    if not adversarial:
        old, new = [], []
        for attempt in range(6):
            if attempt % 2:
                new.append(timed(candidate, iterations))
                old.append(timed(reference, iterations))
            else:
                old.append(timed(reference, iterations))
                new.append(timed(candidate, iterations))
        report.update(baseline_ms=statistics.median(old), candidate_ms=statistics.median(new))
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if hasattr(baseline, "_resolve_cache_bases") or hasattr(baseline, "_disjoint_from_output"):
        parser.error("the runtime import must resolve to the unmodified baseline")
    torch.manual_seed(42)
    for rows, selected, requests, adversarial in (
        (256, 129, 3, True),
        (1024, 1024, 1, False),
        (4096, 1024, 4, False),
        (4096, 2048, 1, False),
    ):
        run_case(rows, selected, requests, adversarial, args.iterations)


if __name__ == "__main__":
    main()
