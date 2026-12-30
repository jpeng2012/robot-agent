"""Before a run: does every start it will use stand free in the real kitchen? For every bench that uses the placed set-up (p2_safe.start_state).

  look_at_all(configurations, write)   a worker: builds each kitchen, places the arm, looks, never steps (start_diag.one)
  verdict(rows, wanted)                [] only if every wanted start was looked at, at its registered place, without any step, and none is refused by the DEPLOYED rules
  seen(sim)                            what a worker writes into EVERY trial's row right after the set-up, also if no step was made: the first contact partners

Nothing here moves a start. A start that is refused is reported and the run does not begin; correcting it is a protocol change (rule B is computed by start_alternatives.py)."""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import start_check as C  # noqa: E402

KEEP = ("q_rad", "joint_margin_rad", "least_joint_margin_rad", "eef_pos_skill", "eef_R_skill", "contacts", "nearest_kitchen", "nearest_object", "kitchen_digest", "time_s")
PLACE_TOL_M = 0.004                                                     # p2_safe.POSE_TOL[0] (pinned by test)


def seen(sim):
    """Never raises: a look that fails is itself on record, and changes nothing else."""
    try:
        r = C.of_sim(sim)
        return {**{k: r[k] for k in KEEP}, "refused": C.refused(r)}
    except Exception as x:
        return {"error": f"{type(x).__name__}: {x}"[:300]}


def look_at_all(configurations, write):
    import start_diag as D
    for name, scenes, alone in configurations:
        try:
            r = D.one(name, scenes, alone, lambda m, d, n: None)
            write({k: v for k, v in r.items() if k != "frames"} | {"wanted_pos": r["frames"]["start"]["pos"]})
        except Exception as x:
            write({"configuration": name, "error": f"{type(x).__name__}: {x}"[:300]})


def verdict(rows, wanted):
    """Reasons not to start. wanted: the names of all configurations the run will use."""
    out, by = [], {}
    for r in rows:
        if r.get("configuration") in by:
            out.append(f"{r['configuration']}: looked at twice")
        by[r.get("configuration")] = r
    for name in wanted:
        r = by.get(name)
        if r is None or "error" in r:
            out.append(f"{name}: not looked at ({(r or {}).get('error', 'no record')})")
            continue
        try:
            off = math.dist(r["eef_pos_skill"], r["wanted_pos"])
            if not off <= PLACE_TOL_M:
                out.append(f"{name}: the hand stands {1000 * off:.1f} mm from its registered start")
            if r["steps_asked_for_and_refused"]["env_step_refused"] or r["qvel_arm_max"] != 0.0:
                out.append(f"{name}: not a static look")
            out += [f"{name}: {x}" for x in C.refused(r)]
            if r["monitor"] or not r["frozen_setup_accepts"]:
                out.append(f"{name}: the set-up refuses it: {r['monitor'] or r['frozen_setup']['why']}")
        except (KeyError, TypeError, ValueError) as x:
            out.append(f"{name}: its record cannot be read: {type(x).__name__}")
    return out


if __name__ == "__main__":                                              # what the diagnostic of 2026-12-23 would have said before attempt 1
    f = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "evidence/starts.jsonl"
    rows = [r | {"wanted_pos": r["frames"]["start"]["pos"]} if "frames" in r else r for r in map(json.loads, f.read_text().splitlines()) if "configuration" in r]
    print(*(verdict(rows, [r["configuration"] for r in rows]) or ["every start is free"]), sep="\n")
