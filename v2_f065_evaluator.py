#!/usr/bin/env python3
"""V2-F065: the placement evaluator, version 2 (`sym`): yaw is judged up to the quarter turns of a cube.

The benchmark of F035-F064 (evaluator version 1) judges a placed object's yaw against one goal yaw, +-15 degrees,
for every object. For the cubes of the V2 object set a quarter turn changes the footprint's outline by 0.06 to
2.3 mm (docs/v2_f064/geometry.json): the placed object occupies the same space, is as stable and is grasped the
same way. Version 2 judges the yaw of those cubes modulo 90 degrees:

    e = min over k in 0..3 of | wrap(yaw_actual - yaw_goal - k pi/2) |

and changes NOTHING else: position, height, upright, release, stability after release, the stages and failure
classes of Skill B (v2_f035_skill.place_outcome, called unchanged on the re-measured yaw error), the monitors, the
step budget, and the episode's end rules. Objects outside FOURFOLD keep version 1's strict yaw check.

Version 1 is not edited. Version 2 exists only where `installed()` is entered; nothing else in the repository uses
it, and the results of F035-F064 stay results of version 1. Rows written under version 2 carry both verdicts
(`evaluator`, `evaluator_v1`).

The controller is not changed: observer, planner (its own goal test included), policy, primitives and monitors are
the baseline's. Skill B's verdict reaches the controller as the `released` flag of a move, as before; under version 2
that flag is the version 2 verdict.

  python v2_f065_evaluator.py compose <out.jsonl> <tasks.json> <first> <n> conds=contained@nominal,contained_sym@nominal,... [scripted=1]
  python v2_f065_evaluator.py effect      docs/v2_f065/evaluator_effect.json from the runs under traces/v2/f065/sym

Conditions: `contained` = F063 under evaluator version 1; `contained_sym` = F063 under evaluator version 2."""
import contextlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f035_skill as K35  # noqa: E402
import v2_f041_bench as R41  # noqa: E402

VERSION, ORIGINAL = "v2-sym", "v1"
QUARTER_OUTLINE_TOL_M = R41.SYM_SIDE_TOL_M                              # 5 mm: the benchmark's own bound on footprint sides that cannot be told apart
FOURFOLD = frozenset({"ice_cube_s", "ice_cube_m", "ice_cube_m_b", "ice_cube_l", "sugar_cube"})   # boxes whose collision outline moves less than that under a quarter turn (geometry.json; tests)
OUT, TRACES = ROOT / "docs" / "v2_f065", ROOT / "traces" / "v2" / "f065" / "sym"


def wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def order(obj):
    """Yaw symmetry order the evaluator grants `obj`: 4 for the cubes of FOURFOLD, 1 (none) for everything else."""
    return 4 if obj in FOURFOLD else 1


def yaw_error(obj, actual, goal):
    n = order(obj)
    return float(min(abs(wrap(actual - goal - 2 * np.pi * k / n)) for k in range(n)))


def rescore_place(obj, verdict, yaw_actual, yaw_goal):
    """Skill B's verdict under version 2: the same measurements with the yaw error of `yaw_error`, through the
    unchanged place_outcome. Returns the fields that differ from the verdict given (empty: none)."""
    d = dict(verdict)
    d["final_yaw_err_rad"] = yaw_error(obj, yaw_actual, yaw_goal)
    d.update(K35.place_outcome(d))
    return {k: d[k] for k in ("final_yaw_err_rad", "success", "reason", "failure_class", "stages") if k in d and d[k] != verdict.get(k)}


def goals_met(hm, objs):
    """The episode's goal test on the true final scene (the harness model `hm` and its tolerances, v2_f047_worker)
    with the yaw error of `yaw_error`."""
    import v2_f047_worker as F47
    st = hm.truth()
    return [bool(np.hypot(st[i][0] - g[0], st[i][1] - g[1]) <= F47.SATISFIED_M and yaw_error(o, st[i][2], g[2]) <= F47.SATISFIED_YAW) for i, (o, g) in enumerate(zip(objs, hm.goal))]


@contextlib.contextmanager
def installed(sim):
    """Version 2 for the episodes run inside: Skill B's verdict is re-scored as it is returned."""
    place0, log = sim.run_place, []

    def run_place(ctl, *a, **kw):
        b, x = place0(ctl, *a, **kw)
        _, R = sim.true_pose(sim.obj)
        v1 = {k: b.get(k) for k in ("success", "reason", "failure_class", "stages", "final_yaw_err_rad")}
        diff = rescore_place(sim.obj, b, float(np.arctan2(R[1, 0], R[0, 0])), float(sim.yaw_goal))
        b.update(diff)
        b["evaluator"], b["evaluator_v1"] = VERSION, v1
        log.append({"object": sim.obj, "changed": sorted(diff), "v1": v1, "v2": {k: b.get(k) for k in v1}})
        return b, x
    sim.run_place = run_place
    try:
        yield log
    finally:
        sim.__dict__.pop("run_place", None)                              # back to the class's method


def run(sim, t, cond, ctl_a, ctl_b, switch=None):
    """One episode of the baseline under the evaluator of the condition: v2_f064_worker.run's `contained` condition
    (F063's observer, unchanged, with F064's read-only telemetry)."""
    import v2_f048_worker as G
    import v2_f057_worker as W57
    import v2_f064_worker as W64
    est, level = cond.split("@")
    if est == "contained":
        rec = W64.run(sim, t, cond, ctl_a, ctl_b, switch)
        rec["evaluator"] = ORIGINAL
        return rec
    assert est == "contained_sym", est
    with installed(sim) as log:
        rec = W64.run(sim, t, f"contained@{level}", ctl_a, ctl_b, switch)
    rec["condition"] = cond
    for k in ("looks", "frames"):
        rec[k] = {cond: v for v in rec[k].values()}
    rec.update({"evaluator": VERSION, "placements_rescored": log})
    if rec.get("valid"):                                                # the final scene is still in the simulator: the goal test of version 2 on it
        W57._restore(sim)
        sim.set_geometry(None)
        hm = G.UModel(sim, t, G.Observer(sim, t, "L0"))
        v1 = {"goals_met": rec.get("goals_met"), "end": rec.get("end"), "complete": rec.get("complete"), "within_official_horizon": rec.get("within_official_horizon")}
        rec["goals_met"] = goals_met(hm, t["objects"])
        if rec["end"] in ("complete", "plan executed, goals not met"):  # the two ends that the goal test decides; every other end stands
            rec["end"] = "complete" if all(rec["goals_met"]) else "plan executed, goals not met"
        rec["complete"] = bool(rec["end"] == "complete")
        rec["within_official_horizon"] = bool(rec["complete"] and rec["steps"] <= W57.OFFICIAL_HORIZON)
        rec["evaluator_v1"] = v1
    return rec


def compose(out, tasks, first, n, conds, scripted=False):
    import v2_f058_worker as W58
    W58.run_any = lambda sim, t, cond, a, b, switch=None: run(sim, t, cond, a, b, switch)     # v2_f058_worker.compose, unchanged: its loop, seeds and row format
    W58.compose(out, tasks, first, n, conds, scripted=scripted)


# ----------------------------------------------------------------------------------------------------------------- effect
def _rows(pattern):
    out = {}
    for f in sorted(ROOT.glob(pattern)):
        for x in f.read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                out[r["id"]] = r
    return out


def _done(e):
    return bool(e.get("complete") and e["steps"] <= 750)


def _key(e):
    return (e.get("steps"), [(m["object"], m["candidate"], m.get("stop"), m["steps"]) for m in e["moves"]], [[o.get("status") for o in (lk.get("objects") or [])] for lk in list(e["looks"].values())[0]], [p.get("action") for p in e["plans"]])


def _offline():
    """Every placement recorded by F064's run (evaluator version 1, with the full verdict and the true pose after the
    move), re-scored by version 2 without running anything."""
    c, ex = Counter(), []
    for r in _rows("traces/v2/f064/run/*_[0-9]*.jsonl").values():
        for cd, e in r["conditions"].items():
            if not e.get("valid"):
                continue
            for m in e["moves"]:
                x = m.get("f064")
                if not x:
                    continue
                R, o = np.array(x["after"]["true_R"]), m["name"]
                diff = rescore_place(o, x["verdict"], float(np.arctan2(R[1, 0], R[0, 0])), x["yaw_goal"])
                kind = "cube" if o in FOURFOLD else "other (strict)"
                c[f"{kind}: placements"] += 1
                c[f"{kind}: accepted by v1"] += bool(x["verdict"]["success"])
                c[f"{kind}: accepted by v2"] += bool(diff.get("success", x["verdict"]["success"]))
                c[f"{kind}: v1 accepted, v2 rejected"] += bool(x["verdict"]["success"] and not diff.get("success", True))
                if diff.get("success"):
                    e1 = np.degrees(x["verdict"]["final_yaw_err_rad"])
                    c[f"{kind}: v1 rejected, v2 accepted"] += 1
                    c[f"{kind}:   of those, v1 yaw error within 15 degrees of a quarter or half turn"] += bool(min(abs(e1 - 90), abs(e1 - 180)) <= 15)
                    c[f"{kind}:   of those, v1 failure class was the yaw-only class"] += bool(str(x["verdict"]["reason"]).startswith("4"))
                elif not x["verdict"]["success"]:
                    c[f"{kind}: rejected by both"] += 1
                    c[f"{kind}:   rejected by both, reason {x['verdict']['reason']}"] += 1
    return dict(sorted(c.items()))


def effect():
    out = {"feature": "V2-F065", "evaluator": {"version": VERSION, "original": ORIGINAL, "fourfold_objects": sorted(FOURFOLD), "criterion_m": QUARTER_OUTLINE_TOL_M,
                                              "geometry": {o: {"outline_change_under_quarter_turn_mm": round(1000 * g["collision"]["outline_change_under_quarter_turn_m"], 2), "evaluator_order": order(o)}
                                                           for o, g in json.loads((ROOT / "docs/v2_f064/geometry.json").read_text()).items()}},
           "note": "existing tasks only (F064's lists: seeds 580000-582249, 590000-592269, 600000-602xxx); controller F063 unchanged; not a result of the original benchmark",
           "offline_rescoring_of_f064_placements": _offline(), "runs": {}}
    for run_, groups in (("scripted", ("known", "controls", "new")), ("policy", ("known", "controls"))):
        for g in groups:
            rows = _rows(f"traces/v2/f065/sym/{run_}/{g}_[0-9]*.jsonl")
            if not rows:
                continue
            res = {"tasks": len(rows)}
            for lv in ("clean", "nominal"):
                a, b = f"contained@{lv}", f"contained_sym@{lv}"
                ok = [r for r in rows.values() if a in r["conditions"] and b in r["conditions"] and r["conditions"][a].get("valid") and r["conditions"][b].get("valid")]
                c = Counter()
                gained, lost = [], []
                for r in ok:
                    e1, e2 = r["conditions"][a], r["conditions"][b]
                    c["valid_tasks"] += 1
                    c["complete_v1"] += _done(e1)
                    c["complete_v2"] += _done(e2)
                    (gained if _done(e2) and not _done(e1) else lost if _done(e1) and not _done(e2) else []).append(r["id"])
                    c["same_actions_and_looks"] += _key(e1) == _key(e2)
                    c["v2_run_complete_under_its_own_v1_record"] += bool((e2.get("evaluator_v1") or {}).get("complete"))
                    for p in e2.get("placements_rescored", []):
                        c["placements"] += 1
                        c["placements_changed_by_v2"] += bool(p["changed"])
                        c["placements_v1_rejected_v2_accepted"] += bool(p["v2"]["success"] and not p["v1"]["success"])
                        c["placements_v1_accepted_v2_rejected"] += bool(p["v1"]["success"] and not p["v2"]["success"])
                        c["placements_changed_on_a_strict_object"] += bool(p["changed"] and p["object"] not in FOURFOLD)
                        c["placements_rejected_by_v2"] += not p["v2"]["success"]
                    for m in e2["moves"]:
                        c["monitor_stops_v2"] += bool(m.get("stop"))
                        c["wrong_object_moves_v2"] += bool(m.get("wrong_object"))
                    for m in e1["moves"]:
                        c["monitor_stops_v1"] += bool(m.get("stop"))
                    c["v2_end:" + str(e2.get("end"))] += 1
                    c["v1_end:" + str(e1.get("end"))] += 1
                res[lv] = {**dict(sorted(c.items())), "gained": gained, "lost": lost}
            out["runs"][f"{run_}/{g}"] = res
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "evaluator_effect.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"offline": out["offline_rescoring_of_f064_placements"], "runs": {k: {lv: {a: (len(b) if isinstance(b, list) else b) for a, b in v[lv].items() if not a.startswith(("v1_end", "v2_end"))} for lv in ("clean", "nominal") if lv in v} for k, v in out["runs"].items()}}, indent=1))


if __name__ == "__main__":
    import v2_f052_study  # noqa: F401  (registers the perturbation settings)
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "compose":
        compose(a[0], a[1], int(a[2]), int(a[3]), kw["conds"].split(","), scripted=kw.get("scripted") == "1")
    elif cmd == "effect":
        effect()
    else:
        sys.exit(__doc__)
