#!/usr/bin/env python3
"""AG008: the Qwen agent and the cumulative stream over THREE task families (stickbutton, clutter, hook). Wiring only:
ag008_coder sets the hook family on the AG006 harness and the three-family server; ag006_agent.run and
ag006_stream.main run unchanged; synthesis cost is booked to AG008 in the campaign ledger.

  uv run python ag008_stream.py run <out_dir> <ranges> tasks=hook:1:9300,... [registry=<dir>] [coding=none|dry] [max_turns=40]
  uv run --extra claude python ag008_stream.py stream <out_dir> ranges=... tasks=... start_registry=<dir> condition=fresh|memory max_cost_usd=6 max_turns=40"""
import fcntl
import sys

import ag008_coder as C8  # noqa: F401  (sets the hook family, task text and validation suite on ag006_coder)
import ag006_agent as G6
import ag006_coder as C6
import ag006_stream as S6

G6.Server = C8.Server
_record = C6.C5.record_cost


def record_cost(ledger, what, cost, run_dir, out):
    with open(str(ledger) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _record(ledger, what.replace("AG006", "AG008", 1), cost, run_dir, out)


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "run" and len(a) == 2 and "tasks" in kw:
        G6.run(a[0], a[1], **kw)
    elif cmd == "stream" and len(a) == 1 and {"ranges", "tasks", "start_registry", "condition"} <= set(kw):
        C6.C5.record_cost = record_cost
        S6.main(a[0], **{**kw, "experiment": "AG008"})
    else:
        sys.exit(__doc__)
