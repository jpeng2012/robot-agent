"""ATT4-P2B amendment 1, rule B: which start does each registered scene use? CPU only, on the kitchens captured by the start diagnostic; nothing is built or stepped.

  python start_rule.py        writes p2b_starts.json for all 16 scenes

  A registered start that the deployed set-up accepts (no contact, 0.080 rad from every joint limit) is kept, whatever its distance to the kitchen.
  One that it refuses is replaced: the hand's start moves back from the cabinets (minus x in the skill frame) in steps of 5 mm; its height, side and direction stay. The first place
  counts at which the set-up's own posture touches nothing, keeps 0.080 rad, and stands 20 mm or more from kitchen and objects, in every world in which the scene is used.
  The search ends at the edge of the range from which starts are drawn (v2_f028_skill.START_X). If nothing qualifies there is no start: NoStart, and no file is written.

The new start is a place where the arm is put. No motion leads there, least of all from the colliding posture."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "start_check")]
STEP_M = 0.005


class NoStart(Exception):
    """No start satisfies the rule: the scene cannot be used, and nothing is put in its place."""


def places(pos, low):
    """The hand positions in the order tried, the registered one first."""
    return [[pos[0] - k * STEP_M, *pos[1:]] for k in range(int(math.floor((pos[0] - low) / STEP_M + 1e-9)) + 1)]


def choose(pos, low, accepted, free):
    """accepted(pos): does the deployed set-up take it? free(pos): (does it qualify as a replacement?, record). -> the record of one scene."""
    out = {"registered": list(pos), "accepted": bool(accepted(pos)), "limit_mm": round(1000 * (pos[0] - low), 1), "tried": []}
    if out["accepted"]:
        return {**out, "start": list(pos), "shift_mm": 0.0}
    for k, p in enumerate(places(pos, low)):
        ok, rec = free(p)
        out["tried"].append({"shift_mm": round(1000 * k * STEP_M, 1), "qualifies": bool(ok), **rec})
        if ok and k:
            return {**out, "start": p, "shift_mm": round(1000 * k * STEP_M, 1)}
    raise NoStart(f"no start within {out['limit_mm']} mm of {pos}")


def main():
    import start_alternatives as A
    from v2_f028_skill import START_X
    rows = {r["configuration"]: r for r in map(json.loads, (A.OUT / "starts.jsonl").read_text().splitlines()) if "configuration" in r}
    out = {}
    for x in json.loads((HERE / "p2b_selected.json").read_text())["scenes"]:
        s = x["scene"]
        arms = [A.Arm(rows[f"{s['seed']}|{w}"]) for w in (("alone",) if x["kind"] == "alone" else ("alone", "scene"))]
        R = A.S.start_pose(s)[1]

        def state(p):
            """The worst of the worlds in which the scene is used, or None if no posture reaches the place."""
            got = []
            for a in arms:
                q = a.solve(np.asarray(p), R)
                if q is None:
                    return None
                got.append(a.state(q))
            return {"kitchen_m": min(v["kitchen_m"] for v in got), "object_m": min(v["object_m"] for v in got), "margin_rad": min(v["margin_rad"] for v in got), "touches": sorted({t for v in got for t in (*v["touches"], *v["self"])})}

        def accepted(p):
            v = state(p)
            return v is not None and not v["touches"] and v["margin_rad"] >= A.MARGIN

        def free(p):
            v = state(p)
            return (v is not None and not v["touches"] and v["margin_rad"] >= A.MARGIN and v["kitchen_m"] >= A.START_CLEAR_M and v["object_m"] >= A.START_CLEAR_M), v or {"touches": ["no posture"]}
        out[str(s["seed"])] = choose([float(v) for v in s["start"]["pos"]], START_X[0], accepted, free)
        print(s["seed"], x["kind"], {k: v for k, v in out[str(s["seed"])].items() if k != "tried"}, flush=True)
    (HERE / "p2b_starts.json").write_text(json.dumps({"schema": "att4.p2b.starts.v2", "rule": "amendment 1, rule B (start_rule.py)", "step_mm": 1000 * STEP_M, "clear_m": A.START_CLEAR_M, "margin_rad": A.MARGIN, "search_until_x_m": START_X[0], "starts": out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
