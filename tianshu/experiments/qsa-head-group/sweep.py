"""Sweep the unmodified QSA split and merge kernels on CoreX."""

import argparse
from dataclasses import dataclass
import json
import statistics

import torch
import triton
from vllm_iluvatar.models.qwen4_exp.qsa_corex43 import _merge, _partial, paged_qsa

from verify import build_case, timed


@dataclass(frozen=True)
class Launch:
    tile: int = 32
    partial_warps: int = 4
    merge_warps: int = 4


BASELINE = Launch()
SWEEP = (
    Launch(32, 2, 4),
    Launch(32, 8, 4),
    Launch(32, 4, 2),
    Launch(32, 2, 2),
    Launch(16, 2, 4),
    Launch(64, 4, 4),
    Launch(64, 8, 4),
)


def run(query, keys, values, indices, table, requests, scaling, output, gate, config):
    rows, heads, width = query.shape
    pages, page_size, kv_heads, _ = keys.shape
    if indices.stride(-1) != 1:
        indices = indices.contiguous()
    splits = triton.cdiv(indices.shape[1], config.tile)
    chunk_rows = max(1, 64 * 1024 * 1024 // (heads * splits * (width + 2) * 4))
    capacity = table.shape[1] * page_size

    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        count = end - start
        tmp = torch.empty(
            (count * heads, splits, width + 2), dtype=torch.float32, device=query.device
        )
        result = torch.empty((count, heads, width), dtype=output.dtype, device=query.device)
        _partial[(count, heads, splits)](
            query[start:end].contiguous(), keys, values, indices[start:end], tmp,
            table, requests[start:end].contiguous(), capacity, indices.shape[1],
            scaling, heads, kv_heads, width, indices.stride(0), splits, config.tile,
            triton.next_power_of_2(width), page_size, pages, table.shape[1],
            *table.stride(), *keys.stride()[:3], num_warps=config.partial_warps,
        )
        _merge[(count * heads, triton.cdiv(width, 32))](
            tmp, result, width, splits, triton.next_power_of_2(splits), 32,
            num_warps=config.merge_warps,
        )
        if gate is not None:
            result.mul_(gate[start:end].reshape_as(result).sigmoid())
        output[start:end].copy_(result)


def check(config, expected, actual):
    finite = bool(torch.isfinite(actual).all().item())
    changed = int((expected.view(torch.int16) != actual.view(torch.int16)).sum().item())
    peak_error = 0.0 if not changed else float(
        (expected.float() - actual.float()).abs().amax().item()
    )
    if config == BASELINE and (changed or not finite):
        raise RuntimeError("Sweep baseline differs from installed paged_qsa")
    return changed, peak_error, finite


def sweep_case(rows, selected, requests, iterations, configs):
    inputs = build_case(rows, selected, requests)
    query, keys, values, indices, table, request, scaling, gate = inputs
    expected = torch.empty_like(query)
    actual = torch.empty_like(query)
    paged_qsa(query, keys, values, indices, table, request, scaling, expected, gate)

    def baseline():
        paged_qsa(query, keys, values, indices, table, request, scaling, expected, gate)

    summary = dict(rows=rows, selected=selected, requests=requests)
    for config in configs:
        def candidate():
            run(query, keys, values, indices, table, request, scaling, actual, gate, config)

        report = summary | vars(config)
        # Compile before timing. Abort on device/runtime failures so an invalid
        # context cannot contaminate timings for the remaining configurations.
        try:
            candidate()
        except (triton.CompilationError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and "PassManager::run failed" not in str(exc):
                raise
            report["compile_error"] = str(exc)[-600:]
            print(json.dumps(report), flush=True)
            continue
        torch.cuda.synchronize()
        changed, max_abs, finite = check(config, expected, actual)
        report.update(changed_elements=changed, max_abs=max_abs, finite=finite)

        # Report fixed-tile parity as well as the accuracy/performance of
        # other split widths, which change the FP32 reduction tree.
        old, new = [], []
        for attempt in range(3):
            if attempt % 2:
                new.append(timed(candidate, iterations))
                old.append(timed(baseline, iterations))
            else:
                old.append(timed(baseline, iterations))
                new.append(timed(candidate, iterations))
        report["baseline_ms"] = statistics.median(old)
        report["candidate_ms"] = statistics.median(new)
        report["speedup"] = report["baseline_ms"] / report["candidate_ms"]
        print(json.dumps(report), flush=True)


def parse_launch(value):
    try:
        tile, partial_warps, merge_warps = map(int, value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected TILE,PARTIAL_WARPS,MERGE_WARPS") from error
    if tile not in (16, 32, 64) or partial_warps not in (2, 4, 8) or merge_warps not in (2, 4, 8):
        raise argparse.ArgumentTypeError("supported tiles: 16/32/64 and warp counts: 2/4/8")
    return Launch(tile, partial_warps, merge_warps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="append", type=parse_launch)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--selected", type=int, choices=(1024, 2048), action="append")
    args = parser.parse_args()
    if args.rows < 1 or args.iterations < 1:
        parser.error("--rows and --iterations must be positive")
    torch.manual_seed(42)
    requests = 4
    configs = (BASELINE, *(args.launch or SWEEP))
    for selected in args.selected or (1024, 2048):
        sweep_case(args.rows, selected, requests, args.iterations, configs)


if __name__ == "__main__":
    main()
