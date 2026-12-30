#!/usr/bin/env python3
"""V2-F067 simulator side. Held-out, development and end-to-end episodes are run by v2_f066_worker's commands,
unchanged, with another checkpoint and output directory. This file only repeats F066's retention entry point with the
outputs under traces/v2/f067/retention (F066's function writes under traces/v2/f066).

  python v2_f067_worker.py retention <run> <checkpoint> <b B1|b B2|f028 A_seen|f028 C_heldout_goal|stack|drawer first n>"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f066_worker as W66  # noqa: E402

X35 = W66.X35


def retention(run, ckpt, kind, *a):
    out, name = ROOT / "traces/v2/f067/retention", "run" + run
    X35.P.CKPT[name] = ckpt                                             # this process only
    X35.P.TRACES = out
    if kind == "b":
        X35.rollout(name, ROOT / "traces/v2/f035/eval" / f"{a[0]}.json", out / "b" / f"{a[0]}_{name}.jsonl")
    elif kind == "f028":
        X35.f028(name, a[0])
    elif kind == "stack":
        X35.stack("e1", name)
    elif kind == "drawer":
        X35.drawer("e1", name, int(a[0]), int(a[1]))
    else:
        raise SystemExit(kind)


if __name__ == "__main__":
    if len(sys.argv) > 4 and sys.argv[1] == "retention":
        retention(*sys.argv[2:])
    else:
        sys.exit(__doc__)
