"""Measure the cost of the original long prompt with and without draft prefill."""
import fcntl
import json
from pathlib import Path
import runpy
import sys
import time

here = Path(__file__).resolve().parent
mtp = here.parent
decode = mtp.parent
repo = decode.parent
sys.path.insert(0, str(repo))
slot = runpy.run_path(str(decode / "prefill-canary.py"))
bench = runpy.run_path(str(decode / "gdn-prefill-stage/compare.py"))
queue = mtp / "saturated-queue"
port = 18040


def main():
    # The production queue comparison must finish before taking its canary slot.
    deadline = time.monotonic() + 1200
    receipt = queue / "production-48-summary.json"
    while not receipt.is_file():
        if time.monotonic() >= deadline:
            raise RuntimeError("Queue rollout has no production acceptance")
        time.sleep(15)
    with (decode / "exact-kernels-receipts/.canary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        slot["wait_idle"]()
        baseline = mtp / "production-18040-256k.json"
        if not json.loads(baseline.read_text())["passed"]:
            raise RuntimeError("Long-context control failed")
        print("Reusing the original production 256K control on 18040", flush=True)
        marker = here / "enable-2"
        try:
            slot["switch"](marker, True)
            candidate = here / "bounded-draft-256k.json"
            if not bench["long_multimodal"](port, candidate):
                raise RuntimeError("Bounded draft candidate failed 256K image and text")
            a, b = (json.loads(path.read_text()) for path in (baseline, candidate))
            result = {key: {"production": a[key], "bounded_draft": b[key]}
                      for key in ("first_token_s", "wall_s", "answer", "tokenized_prompt_tokens")}
            print(json.dumps(result), flush=True)
            (here / "prefill-ab.json").write_text(json.dumps(result, indent=2) + "\n")
        finally:
            if marker.exists():
                slot["switch"](marker, False)
            slot["wait_idle"]()
            print("18040 restored to production queue profile", flush=True)


if __name__ == "__main__":
    main()
