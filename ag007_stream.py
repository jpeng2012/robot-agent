#!/usr/bin/env python3
"""AG007: repeated acquisition streams with the frozen AG006 settings. Wiring only: ag006_stream.main is run unchanged;
this module books the synthesis cost to AG007 in the campaign ledger (ag006_coder labels it "AG006") and serializes
ledger writes, because several streams run at once.

  uv run --extra claude python ag007_stream.py <out_dir> ranges=8000-8003 tasks=... start_registry=<dir> condition=fresh|memory max_cost_usd=5 max_turns=40"""
import fcntl
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
import ag006_coder as C6  # noqa: E402
import ag006_stream as S6  # noqa: E402

_record = C6.C5.record_cost


def record_cost(ledger, what, cost, run_dir, out):
    with open(str(ledger) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _record(ledger, what.replace("AG006", "AG007", 1), cost, run_dir, out)


if __name__ == "__main__":
    C6.C5.record_cost = record_cost                 # installed only when run as the AG007 runner
    kw = dict(x.split("=", 1) for x in sys.argv[2:] if "=" in x)
    if len(sys.argv) < 2 or not {"ranges", "tasks", "start_registry", "condition"} <= set(kw):
        sys.exit(__doc__)
    S6.main(sys.argv[1], **{**kw, "experiment": "AG007"})
