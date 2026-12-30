"""ATT3-P1b plan_check command (the agent's tool; CPU; run by p1b_session in the planner interpreter, GPU hidden).
stdin: {"snapshot": <path of a snapshot exported at the capture>, "output": <intervention output>}; stdout: the
plan_check record (p1b_apply.plan_check). Reads no simulator state and no truth: the snapshot holds the estimate."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
for p in (ROOT, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def main():
    import p1b_apply as AP
    import v2_f046_worker as M46
    import v2_f048_worker as G
    import v2_f052_worker as F52
    req = json.loads(sys.stdin.read())
    snap = json.loads(Path(req["snapshot"]).read_text())
    print(json.dumps(AP.plan_check(snap, req["output"], M46.B, G, F52), default=float))


if __name__ == "__main__":
    main()
