#!/usr/bin/env python3
"""V2-F064 study: quarter-turn yaw and placement semantics DIAGNOSIS (no behaviour change; F063 is the baseline).

  survey    offline, no episode: quarter-turn first estimates in the recorded baseline rows (F061's `fixed` rows on the
            development seeds; F063's `contained` rows on its held-out seeds, which are development data from here on)
  tasks     the task lists of the diagnostic run: known (recorded quarter-turn tasks), controls, new (fresh seeds)
  freeze    protocol, run script and hashes, before the diagnostic run
  summary   the analysis of the diagnostic run -> docs/v2_f064/summary.json

Orientation is compared with rotation matrices: for two rotations R1 and R2 the error is the geodesic angle of
R1^T R2; for a symmetry group G of rotations about the body's vertical axis it is min over S in G of the angle of
R1^T R2 S. Wrapped yaw differences are reported next to it and are never the only measure."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT, TRACES = ROOT / "docs" / "v2_f064", ROOT / "traces" / "v2" / "f064"
LEVELS = ["clean", "nominal"]
BASE, QUARTER_COND = "contained", "quarter"
ORACLES = ["oracle_yaw", "oracle_xy", "oracle_xy_yaw"]
SIDE_TOL_M = 0.005                                                       # v2_f041_bench.SYM_SIDE_TOL_M: the observer's rule for symmetry order 4 (read, not changed)
QUARTER_MIN_RAD = np.pi / 4                                              # an estimate further than this from the true body yaw modulo a half turn is "a quarter turn off"
YAW_TOL_RAD, RADIUS_M, HEIGHT_TOL_M, UPRIGHT_MIN, STABLE_MOVE_M = np.radians(15.0), 0.02, 0.005, 0.98, 0.002      # v2_f035_skill's completion criteria (read, not changed)
NEW_BLOCK = {"distinct": {"first": 600000, "per_kind": 7}, "similar": {"first": 601000, "per_kind": 7}, "twin": {"first": 602000, "per_kind": 7}}
CONTROLS_PER_SET, SEED, BOOT = 8, 64, 10000
GROUPS = {"known": {"nominal": [BASE] + ORACLES + [QUARTER_COND], "clean": [BASE, QUARTER_COND]},
          "controls": {"nominal": [BASE, "oracle_yaw", "oracle_xy_yaw", QUARTER_COND], "clean": [BASE, QUARTER_COND]},
          "new": {"nominal": [BASE, QUARTER_COND], "clean": [BASE, QUARTER_COND]}}
CLASSES = ["1 coordinate-frame or rotation-convention defect", "2 true orientation-estimation error", "3 symmetry ambiguity incorrectly resolved", "4 grasp or placement target construction error",
           "5 manipulation execution error", "6 incorrect evaluator semantics", "7 unrelated failure", "8 insufficient evidence"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _jsonl(pattern):
    out = []
    for f in sorted(ROOT.glob(pattern)):
        out += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return out


def _looks(e):
    return next(iter(e["looks"].values())) if isinstance(e["looks"], dict) else e["looks"]


def _done(e):
    return bool(e.get("complete") and e.get("steps", 0) <= 750)


def _first_state(e):
    return next((k for k in _looks(e) if k.get("returned") and k.get("objects") and all(o.get("cluster") for o in k["objects"])), None)


# ------------------------------------------------------------------------------------------------------------ rotations
def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def geodesic(R1, R2):
    """Angle of the relative rotation R1^T R2 (rad)."""
    R = np.asarray(R1, float).T @ np.asarray(R2, float)
    return float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))


def geodesic_mod(R1, R2, order):
    """min over the `order` rotations S about the body's vertical axis of the angle of R1^T R2 S. order 1: no symmetry."""
    return float(min(geodesic(R1, np.asarray(R2, float) @ rz(2 * np.pi * k / order)) for k in range(order)))


def tilt(R):
    """Angle between the body's vertical axis and the world's (rad)."""
    return float(np.arccos(np.clip(np.asarray(R, float)[2, 2], -1.0, 1.0)))


def wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


# --------------------------------------------------------------------------------------------------------------- survey
def _quarter_objects(e):
    """Box objects of the first returned look whose observer symmetry order is 2 (fitted sides differ by the tolerance or
    more) and whose estimate is more than 45 degrees from the true yaw modulo a half turn. Uses the rows' own harness
    error (`yaw_rad_modulo_symmetry`, which is modulo the OBSERVER's period)."""
    f = _first_state(e)
    out = {"first": f is not None, "boxes": 0, "order2": [], "quarter": []}
    if f is None:
        return out
    for i, (o, er) in enumerate(zip(f["objects"], f["error"])):
        if er.get("yaw_rad_modulo_symmetry") is None:
            continue
        out["boxes"] += 1
        h = o["cluster"]["rect_half"]
        if abs(h[0] - h[1]) >= SIDE_TOL_M:
            out["order2"].append(i)
            if er["yaw_rad_modulo_symmetry"] > QUARTER_MIN_RAD:
                out["quarter"].append(i)
    return out


def _survey(rows, cond, lv):
    c, ids, per_obj = Counter(), [], Counter()
    for r in rows:
        e = r["conditions"].get(f"{cond}@{lv}")
        if not e or not all(x.get("valid") for x in r["conditions"].values()):     # the source study's rule: a task counts when all its episodes are valid
            continue
        q = _quarter_objects(e)
        c["tasks"] += 1
        c["complete"] += _done(e)
        c["box first estimates"] += q["boxes"]
        c["box first estimates with order 2"] += len(q["order2"])
        c["of those a quarter turn off"] += len(q["quarter"])
        f = _first_state(e)
        for i in q["quarter"]:
            per_obj[f["error"][i]["object"]] += 1
        if q["quarter"]:
            ids.append(r["id"])
            c["tasks with a quarter-turn first estimate"] += 1
            c["of those complete"] += _done(e)
            c[f"end: {e.get('end')}"] += 1
            for m in e["moves"]:
                if m["object"] in q["quarter"]:
                    c["moves of the quarter-turned object"] += 1
                    c["of those complete (harness)"] += bool(m.get("complete"))
                    c[f"skill B reason: {(m.get('skill_b') or {}).get('reason')}"] += 1
    return {"counts": dict(c), "quarter_by_object": dict(per_obj), "tasks": ids}


def survey():
    src = {"f061_fixed_policy (development seeds 580000-582249, learned policy)": ("traces/v2/f061/compose/[dst]*_[0-9]*.jsonl", "fixed"),
           "f063_contained_scripted (seeds 590000-592269, scripted experts)": ("traces/v2/f063/scripted/[dst]*_[0-9]*.jsonl", "contained"),
           "f063_contained_policy (seeds 590000-592269, learned policy)": ("traces/v2/f063/policy/[dst]*_[0-9]*.jsonl", "contained")}
    out = {"rule": f"first returned look; box object; fitted half-sides differ by >= {SIDE_TOL_M} m (observer order 2); harness yaw error modulo a half turn > 45 degrees", "sources": {}}
    for name, (pat, cond) in src.items():
        rows = [r for r in _jsonl(pat) if not r["id"].startswith(("ambiguous", "plain", "vanish", "ablation"))] if "f061" in name else _jsonl(pat)
        out["sources"][name] = {lv: _survey(rows, cond, lv) for lv in LEVELS}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "survey.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["sources"].items():
        for lv in LEVELS:
            print(k, lv, json.dumps(v[lv]["counts"]), v[lv]["quarter_by_object"])


# ---------------------------------------------------------------------------------------------------------------- tasks
def tasks():
    import v2_f055_study as S55
    sv = json.loads((OUT / "survey.json").read_text())["sources"]
    k61, k63 = next(k for k in sv if "f061" in k), next(k for k in sv if "f063_contained_scripted" in k)
    pool = {}
    for name in ("distinct", "similar", "twin"):
        for src in ("f061", "f063"):
            for t in json.loads((ROOT / f"traces/v2/{src}/tasks/{name}.json").read_text()):
                pool[t["id"]] = t
    known61, known63 = sv[k61]["nominal"]["tasks"], sv[k63]["nominal"]["tasks"]
    known = [pool[i] for i in known61 + known63]
    affected = set(known61) | set(known63) | set(sv[next(k for k in sv if "f063_contained_policy" in k)]["nominal"]["tasks"])
    controls = []
    for name in ("distinct", "similar", "twin"):                        # the first unaffected tasks of each kind of F063's lists
        ts = [t for t in json.loads((ROOT / f"traces/v2/f063/tasks/{name}.json").read_text()) if t["id"] not in affected]
        per = Counter()
        for t in ts:
            if per[t["kind"]] < (CONTROLS_PER_SET + 2) // 3 and sum(per.values()) < CONTROLS_PER_SET:
                per[t["kind"]] += 1
                controls.append(t)
    new = [t for name, h in NEW_BLOCK.items() for t in S55.make(name, h["first"], h["per_kind"])]
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    out = {}
    for name, ts, what in (("known", known, f"every task with a quarter-turn first estimate at nominal in the recorded baseline rows: {len(known61)} of F061's development tasks (F062's finding) and {len(known63)} of F063's held-out tasks (scripted run)"),
                           ("controls", controls, "unaffected tasks of F063's lists, the first of each kind"), ("new", new, "fresh seeds, no episode run before this study")):
        f = TRACES / "tasks" / f"{name}.json"
        f.write_text(json.dumps(ts, indent=1) + "\n")
        out[name] = {"tasks": len(ts), "sha256": sha(f), "what": what, "sets": dict(Counter(t.get("set") or t["id"].split("_")[0] for t in ts)), "kinds": dict(Counter(t["kind"] for t in ts)), "ids": [t["id"] for t in ts] if name != "new" else None,
                     "seeds": [min(t["seed"] for t in ts), max(t["seed"] for t in ts)]}
        print(name, out[name]["tasks"], out[name]["sets"], out[name]["kinds"])
    out["known"]["from_f061"], out["known"]["from_f063"] = known61, known63
    (OUT / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")


# --------------------------------------------------------------------------------------------------------------- freeze
FROZEN = ["v2_f064_worker.py", "v2_f064_study.py", "tests/test_v2_f064.py", "v2_f063_observer.py", "v2_f057_worker.py", "v2_f057_observer.py", "v2_f056_observer.py", "v2_f055_observer.py", "v2_f052_observer.py", "v2_f051_vision.py",
          "v2_f051_worker.py", "v2_f041_bench.py", "v2_f035_skill.py", "v2_f035_worker.py", "v2_f047_worker.py", "v2_f058_worker.py", "v2_f061_worker.py"]
SHARDS = {"known": 13, "controls": 12, "new": 21}

RUN_SH = r"""#!/bin/bash
# F064 frozen diagnostic run (docs/v2_f064/protocol.json). Scripted experts only: no policy server. Five workers at a
# time (F063: six scripted workers peaked at 15.8 GB of the 16 GB GPU). A watchdog aborts a worker that writes no row
# for 40 minutes (a row here is up to seven episodes); a stopped shard is started again, up to three times.
cd /home/user/workspace/robot_policy/robot-agent
export MUJOCO_GL=egl OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONFAULTHANDLER=1
PY=/home/user/miniconda3/envs/robocasa/bin/python; R=traces/v2/f064
mkdir -p $R/run
( while true; do sleep 120; for p in $(pgrep -f "[v]2_f064_worker.py compose"); do f=$(tr '\0' '\n' < /proc/$p/cmdline | sed -n 4p); [ -f "$f" ] || continue
    age=$(( $(date +%s) - $(stat -c %Y "$f") )); up=$(ps -o etimes= -p $p | tr -d ' ')
    if [ "$age" -gt 2400 ] && [ "${up:-0}" -gt 2400 ]; then echo "$(date) ABORT $p $f age=$age" >> $R/watchdog.log; kill -ABRT $p; fi; done; done ) &
WD=$!
job() {  # group first n conds
  local out=$R/run/$1_$2 T=$R/tasks/$1.json
  local want=$($PY -c "import json;print(len(json.load(open('$T'))[$2:$2+$3]))")
  for try in 1 2 3; do
    have=$(cat $out.jsonl 2>/dev/null | wc -l); [ "$have" -ge "$want" ] && return 0
    [ $try -gt 1 ] && sleep 60
    echo "=== start $try $(date)" >> $out.log
    $PY v2_f064_worker.py compose $out.jsonl $T $2 $3 conds=$4 scripted=1 >> $out.log 2>&1
  done
}
__JOBS__
while [ $(jobs -rp | wc -l) -gt 1 ]; do sleep 20; done
kill $WD
date > $R/done
"""


def _conds(group):
    return [f"{c}@{lv}" for lv in ("nominal", "clean") for c in GROUPS[group][lv]]


def protocol():
    t = json.loads((OUT / "tasks.json").read_text())
    return {"feature": "V2-F064", "kind": "diagnostic only. The official baseline is F063 (v2_f063_observer.Contained in v2_f057_worker.run). No observer, policy, planner, controller, placement evaluator, feasibility rule or monitor is changed; nothing is a candidate for adoption",
            "question": "Are the quarter-turn yaw discrepancies of the medium and large ice cubes pose errors, symmetry-equivalent orientations, evaluator semantics, target construction, or a convention defect, and how much completion is recoverable?",
            "not_adopted": "F058/F059's bounded replan and F061's size correction are not part of any condition",
            "conditions": {BASE: "A: the baseline under read-only telemetry", "oracle_yaw": "B: a box's returned yaw is the simulator's; estimated position and size kept", "oracle_xy": "C: every object's returned position is the simulator's; estimated yaw and size kept",
                           "oracle_xy_yaw": "D: both", QUARTER_COND: "E: a box's fitted yaw taken up to a quarter turn and resolved to the branch nearest the reference (goal yaw at the first look, previous estimate later); no simulator state",
                           "F": "the placement evaluator's predicates, analysed on the recorded verdicts and true poses of condition A without changing them"},
            "oracle_statement": "B, C and D put simulator truth into the state the observer returns. They exist only in v2_f064_worker.py, are diagnostic, and say nothing about a deployable system. E uses no truth; it stands in for the other quarter-turn hypothesis and is not adopted here",
            "execution": "scripted experts only (deterministic: F062 120 of 120 identical; F063 pairs). A scripted success is not evidence of a learned-policy completion gain; no learned-policy episode is run in F064",
            "groups": {g: {"tasks": t[g]["tasks"], "what": t[g]["what"], "conditions": _conds(g), "sha256": t[g]["sha256"]} for g in GROUPS},
            "development_vs_new": "`known` and `controls` are tasks whose baseline outcomes were seen before this freeze (development). `new` (seeds 600000-602206) had no episode before this freeze and is the only unseen group",
            "definitions": {"quarter_turn_first_estimate": json.loads((OUT / "survey.json").read_text())["rule"],
                            "orientation_error": "geodesic angle of R_true^T R_est, with R_est = Rz(estimated yaw) (the estimator assumes an upright object); symmetry-aware error: min over the group's rotations S about the body's vertical axis of the angle of R_true^T R_est S",
                            "symmetry_groups_used": "C4 (quarter turns) only for box objects whose collision and visible outlines change by less than the estimator's side tolerance (5 mm) under a quarter turn (docs/v2_f064/geometry.json); C1 otherwise. The round cookie's yaw is reported separately and no group is assumed for it",
                            "physical_success_of_a_placement": f"released, hand clear, final position within {RADIUS_M} m, height within {HEIGHT_TOL_M} m, upright (R[2,2] >= {UPRIGHT_MIN}), moved at most {STABLE_MOVE_M} m after release; yaw is NOT part of it",
                            "evaluator_acceptance": "v2_f035_skill.place_outcome's `success`, unchanged; episode completion: v2_f047_worker.UModel.satisfied on the true final scene, unchanged, within 750 steps"},
            "classification": {"unit": "a `known` task whose baseline (A) nominal episode is not complete", "classes": CLASSES,
                               "rules (applied in this order; one class per task)": [
                                   "1 if the convention audit finds a frame or rotation-convention error that produces the discrepancy (decided once, for all tasks)",
                                   "2 if the quarter-turned object's first estimate is more than 15 degrees from the truth under the object's justified symmetry group",
                                   "3 if that estimate is within 15 degrees under C4 and more than 45 degrees without it, and the episode completes under B (oracle yaw) or E (quarter-turn fold)",
                                   "4 if the estimate passes the test of 3, B and E do not complete, and the planned target's yaw differs from goal yaw by more than 15 degrees for a reason other than the estimate",
                                   "5 if the planned turn and target are right and a move decided on them fails physically",
                                   "7 if the episode completes under none of B, D, E",
                                   "8 otherwise"],
                               "secondary": ["the baseline's placement of the quarter-turned object is a physical success and is rejected by the evaluator on yaw alone", "the baseline never moved the quarter-turned object (ended earlier)", "task semantics need clarification"]},
            "bounds": {"theoretical": "every affected task that is not complete under A", "evidence_supported": "affected tasks not complete under A and complete under E with the scripted experts (E uses no truth); B and D are reported next to it as oracle references",
                       "measured_closed_loop_gain": "none: not evaluated in F064", "unseen_estimate": "`new` group: tasks complete under E and not under A, minus the reverse, scripted experts; reported as a diagnostic count with a bootstrap interval, not as a gain of a deployed system"},
            "controls_question": "on tasks without a quarter-turn first estimate, do B, D and E leave the episode as A's? (E must be identical where no fitted side difference reaches the tolerance)",
            "statistics": {"unit": "task", "interval": f"95% percentile bootstrap over tasks, {BOOT} resamples, seed {SEED}"},
            "run": {"workers": 5, "script": "traces/v2/f064/run_eval.sh", "shards": SHARDS, "pilot": "two known tasks, all conditions, before the freeze (traces/v2/f064/pilot): the baseline condition reproduced F063's recorded scripted episodes"},
            "implementation_sha256": {f: sha(ROOT / f) for f in FROZEN if f != "v2_f064_study.py"},
            "development": {f: sha(OUT / f) for f in ("survey.json", "geometry.json", "tasks.json")},
            "exploratory": "the summary code is written after this freeze; any reading not defined above is marked exploratory in the findings"}


def freeze():
    jobs, n = [], 0
    ts = json.loads((OUT / "tasks.json").read_text())
    for g in ("known", "new", "controls"):
        for first in range(0, ts[g]["tasks"], SHARDS[g]):
            jobs.append(f"job {g} {first} {SHARDS[g]} {','.join(_conds(g))} &")
            n += 1
            jobs.append("while [ $(jobs -rp | wc -l) -gt 5 ]; do sleep 20; done       # the watchdog is one of the running jobs")
    (TRACES / "run_eval.sh").write_text(RUN_SH.replace("__JOBS__", "\n".join(jobs)))
    (TRACES / "run_eval.sh").chmod(0o755)
    (OUT / "protocol.json").write_text(json.dumps(protocol(), indent=1) + "\n")
    files = FROZEN + ["docs/v2_f064/protocol.json", "docs/v2_f064/tasks.json", "docs/v2_f064/survey.json", "docs/v2_f064/geometry.json", "traces/v2/f064/run_eval.sh"] + [f"traces/v2/f064/tasks/{k}.json" for k in GROUPS]
    (TRACES / "freeze_hashes.txt").write_text("".join(f"{sha(ROOT / f)}  {f}\n" for f in files))
    print("protocol sha256", sha(OUT / "protocol.json"), "shards", n)


# -------------------------------------------------------------------------------------------------------------- summary
# Written after the freeze (protocol: "exploratory" marks what the protocol does not define). Reads rows only.
C4_OBJECTS = ("ice_cube_s", "ice_cube_m", "ice_cube_m_b", "ice_cube_l", "sugar_cube")     # docs/v2_f064/geometry.json: outline change under a quarter turn below the 5 mm side tolerance


def _yaw(R):
    R = np.asarray(R, float)
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _deg(x):
    return None if x is None else round(float(np.degrees(x)), 2)


def _est_errors(x):
    """One look's f064 row of a box: raw and symmetry-aware geodesic error of the returned estimate (rad)."""
    if x["class"] == "round" or x["estimate"] is None:
        return None
    Rt, Re = np.asarray(x["true_R"]), rz(x["estimate"][2])
    return {"raw": geodesic(Rt, Re), "mod2": geodesic_mod(Rt, Re, 2), "mod4": geodesic_mod(Rt, Re, 4), "yaw_only": abs(wrap(x["estimate"][2] - _yaw(Rt))), "tilt": tilt(Rt),
            "xy": float(np.hypot(x["estimate"][0] - x["true_xy"][0], x["estimate"][1] - x["true_xy"][1]))}


def _quarter_f064(e):
    """Objects a quarter turn off at the first returned look, from the diagnostic telemetry (geodesic errors)."""
    f = _first_state(e)
    out = []
    if f is None:
        return out
    for i, x in enumerate(f["f064"]):
        er = _est_errors(x)
        if er and x["fit_half"] and abs(x["fit_half"][0] - x["fit_half"][1]) >= SIDE_TOL_M and er["mod2"] > QUARTER_MIN_RAD:
            out.append(i)
    return out


def _physical(v):
    """The protocol's physical success of a placement: everything Skill B's harness requires except yaw."""
    return bool(v.get("released") and v.get("hand_clear") and v["final_xy_err_m"] <= RADIUS_M and v["final_height_err_m"] <= HEIGHT_TOL_M and v["upright"] and v["post_release_move_m"] <= STABLE_MOVE_M and not v.get("stop"))


def _failed_predicates(v):
    if v.get("stop"):
        return ["monitor stop"]
    out = []
    if not (v.get("lifted") and v.get("reached_region_grasped")):
        out.append("transport")
    if not v.get("released"):
        return out + ["not released"]
    if v["final_xy_err_m"] > RADIUS_M:
        out.append("position")
    if v["final_yaw_err_rad"] > YAW_TOL_RAD:
        out.append("yaw")
    if v["final_height_err_m"] > HEIGHT_TOL_M:
        out.append("height")
    if not v["upright"]:
        out.append("upright")
    if v["post_release_move_m"] > STABLE_MOVE_M:
        out.append("moved after release")
    if not v.get("hand_clear"):
        out.append("hand not clear")
    return out


def _moves(e, i=None):
    return [m for m in e["moves"] if m.get("f064") and (i is None or m["object"] == i)]


def _move_row(e, m):
    x, v = m["f064"], m["f064"]["verdict"]
    Ra, Rb, Rg = np.asarray(x["after"]["true_R"]), np.asarray(x["before"]["true_R"]), rz(x["yaw_goal"])
    lk = next((k for k in _looks(e) if k["index"] == (m.get("decided_on") or {}).get("look")), None)
    est = None if lk is None else lk["f064"][m["object"]]["estimate"]
    box = m["name"] in C4_OBJECTS
    return {"object": m["name"], "candidate": m["candidate"], "grasp_angle_in_object_frame_deg": int(re.match(r"a(\d+)", m["candidate"]).group(1)), "decided_on": m.get("decided_on"),
            "estimate_yaw_at_decision": None if est is None else est[2], "yaw_goal": x["yaw_goal"], "commanded_turn_deg": None if est is None else _deg(wrap(x["yaw_goal"] - est[2])),
            "achieved_turn_deg": _deg(_yaw(Ra @ Rb.T)), "true_turn_needed_deg": _deg(wrap(x["yaw_goal"] - _yaw(Rb))),
            "final_xy_err_mm": round(1000 * v["final_xy_err_m"], 2) if v.get("released") else None, "final_orientation_error_deg": {"raw": _deg(geodesic(Rg, Ra)), "under_C4": _deg(geodesic_mod(Rg, Ra, 4)) if box else None, "tilt": _deg(tilt(Ra))},
            "evaluator": {"success": bool(v["success"]), "reason": v["reason"], "stages": v["stages"], "failed_predicates": [] if v["success"] else _failed_predicates(v)},
            "physical_success": _physical(v), "post_release_move_mm": round(1000 * v["post_release_move_m"], 3) if v.get("released") else None, "height_err_mm": round(1000 * v["final_height_err_m"], 2) if v.get("released") else None,
            "in_hand_yaw_error_deg": _deg((m.get("held") or {}).get("error_yaw_rad"))}


def _episode(e):
    p0 = (e["plans"] or [{}])[0]
    return {"end": e.get("end"), "complete": _done(e), "steps": e.get("steps"), "goals_met": e.get("goals_met"), "first_plan": p0.get("action"), "moves": len(e["moves"]), "moves_complete": int(sum(bool(m.get("complete")) for m in e["moves"])),
            "refusals": len(e.get("refusals") or []), "monitor_stops": int(sum(bool(m.get("stop")) for m in e["moves"])), "overviews": len(e.get("views") or [])}


def _key(e):
    return (e.get("end"), e.get("steps"), [(m["object"], m["candidate"], m["steps"], m.get("complete")) for m in e["moves"]], [[o.get("status") for o in (k.get("objects") or [])] for k in _looks(e)])


def _rows(group):
    rows = {r["id"]: r for r in _jsonl(f"traces/v2/f064/run/{group}_[0-9]*.jsonl")}
    want = _conds(group)
    return {i: r for i, r in rows.items() if all(c in r["conditions"] and r["conditions"][c].get("valid") for c in want)}, len(rows)


def _classify(rec):
    """The protocol's rules, in order. rec: the known-task record built in summary()."""
    q = rec["quarter_objects"]
    if not q:
        return CLASSES[7], "no quarter-turn first estimate in this run's baseline episode"
    worst = max(x["first_estimate_error_deg"]["under_C4"] for x in q)
    if worst > 15.0:
        return CLASSES[1], f"first estimate {worst} degrees from the truth under C4"
    c = rec["conditions"]
    if c["oracle_yaw@nominal"]["complete"] or c["quarter@nominal"]["complete"]:
        return CLASSES[2], "estimate within 15 degrees under C4 and a quarter turn off without it; completes under " + " and ".join(k.split("@")[0] for k in ("oracle_yaw@nominal", "quarter@nominal") if c[k]["complete"])
    if not any(c[k]["complete"] for k in ("oracle_yaw@nominal", "oracle_xy_yaw@nominal", "quarter@nominal")):
        return CLASSES[6], "does not complete under B, D or E: " + "; ".join(f"{k.split('@')[0]}: {c[k]['end']}" for k in ("oracle_yaw@nominal", "oracle_xy_yaw@nominal", "quarter@nominal"))
    return CLASSES[7], "completes only under D"


def _boot(a):
    a = np.asarray(a, float)
    d = a[np.random.default_rng(SEED).integers(0, len(a), (BOOT, len(a)))].mean(1)
    return {"estimate_points": round(float(100 * a.mean()), 2), "ci95": [round(float(100 * np.percentile(d, 2.5)), 2), round(float(100 * np.percentile(d, 97.5)), 2)], "tasks": int(len(a))}


def conventions(rows_by_group):
    """Numeric convention checks: the helper functions, and agreement of estimates and executed turns with the truth."""
    import v2_f028_goal as G28
    import v2_f028_skill as K28
    import v2_f028_worker as W28
    import v2_f035_worker as W35
    r = np.random.default_rng(SEED)
    quat = []
    for _ in range(200):
        A = np.linalg.qr(r.normal(size=(3, 3)))[0]
        A = A * np.sign(np.linalg.det(A))
        q = np.asarray(W28._quat(A), float)
        quat.append((abs(np.linalg.norm(q) - 1), np.abs(G28.quat_to_mat(q) - A).max(), np.abs(G28.quat_to_mat(-q) - A).max()))
    quat = np.array(quat)
    out = {"static": {"yaw_of_rz": float(max(abs(wrap(W35._yaw(K28.rz(a)) - a)) for a in np.linspace(-3.1, 3.1, 63))), "rz_is_active_counter_clockwise_about_world_z": bool(np.allclose(K28.rz(np.pi / 2) @ [1, 0, 0], [0, 1, 0])),
                      "rz_composes_by_adding_angles": bool(np.allclose(K28.rz(0.3) @ K28.rz(0.4), K28.rz(0.7))), "study_rz_equals_skill_rz": bool(np.allclose(rz(0.37), K28.rz(0.37))),
                      "quaternion_round_trip (hand orientation in the policy state; the object-yaw path uses no quaternion)": {"norm_error_max": float(quat[:, 0].max()), "matrix_error_max": float(quat[:, 1].max()), "sign_flipped_quaternion_matrix_error_max": float(quat[:, 2].max())},
                      "units": "every yaw in the path is in radians (DEST_YAW = radians(30), PLACE_YAW_TOL_RAD = radians(15)); degrees appear only in this study's reports"}}
    est, turn = {lv: {4: [], 2: []} for lv in LEVELS}, []
    for rows in rows_by_group.values():
        for rr in rows.values():
            for lv in LEVELS:
                e = rr["conditions"][f"{BASE}@{lv}"]
                f = _first_state(e)
                for x in (f["f064"] if f else []):
                    er = _est_errors(x)
                    if er and x["period"]:
                        est[lv][4 if x["period"] < 2 else 2].append((er["raw"], er["mod4"], er["xy"], er["tilt"]))
                for m in _moves(e):
                    mr = _move_row(e, m)
                    if mr["commanded_turn_deg"] is not None and mr["physical_success"] and m["name"] in C4_OBJECTS:
                        turn.append(abs(wrap(np.radians(mr["achieved_turn_deg"] - mr["commanded_turn_deg"]))))
    out["first_estimates_of_boxes_against_truth (baseline condition, all groups)"] = {lv: {f"observer order {o}": None if not v else {"n": len(v), "raw_geodesic_deg_median": _deg(np.median([a[0] for a in v])), "raw_geodesic_deg_max": _deg(max(a[0] for a in v)),
                                                                                             "under_C4_deg_median": _deg(np.median([a[1] for a in v])), "under_C4_deg_p95": _deg(np.percentile([a[1] for a in v], 95)), "under_C4_deg_max": _deg(max(a[1] for a in v)),
                                                                                             "xy_error_mm_median": round(1000 * float(np.median([a[2] for a in v])), 2), "true_tilt_deg_max": _deg(max(a[3] for a in v))} for o, v in d.items()} for lv, d in est.items()}
    out["executed_turn_against_commanded_turn (boxes, physically successful placements)"] = {"n": len(turn), "abs_difference_deg_median": _deg(np.median(turn)) if turn else None, "abs_difference_deg_p95": _deg(np.percentile(turn, 95)) if turn else None,
                                                                                           "abs_difference_deg_max": _deg(max(turn)) if turn else None}
    return out


def summary():
    data, present = {}, {}
    for g in GROUPS:
        data[g], present[g] = _rows(g)
    tj = json.loads((OUT / "tasks.json").read_text())
    out = {"feature": "V2-F064", "protocol_sha256": sha(OUT / "protocol.json"), "rows": {g: {"tasks": tj[g]["tasks"], "rows_written": present[g], "valid_in_every_condition": len(data[g])} for g in GROUPS},
           "baseline_condition_reproduces_the_recorded_f063_scripted_episodes": None, "conventions": conventions(data)}
    # the baseline condition against F063's recorded scripted rows (same observer, same experts): must be the same episodes
    rec63 = {r["id"]: r for r in _jsonl("traces/v2/f063/scripted/[dst]*_[0-9]*.jsonl")}
    same = [(i, lv, _key(r["conditions"][f"{BASE}@{lv}"]) == _key(rec63[i]["conditions"][f"{BASE}@{lv}"])) for g in ("known", "controls") for i, r in data[g].items() if i in rec63 for lv in LEVELS]
    out["baseline_condition_reproduces_the_recorded_f063_scripted_episodes"] = {"episodes": len(same), "same": int(sum(s for _, _, s in same)), "different": [f"{i}@{lv}" for i, lv, s in same if not s]}
    # ---- known tasks: per-episode record, ablation, classification
    known, src = [], {i: "f061 development seeds" for i in tj["known"]["from_f061"]}
    src.update({i: "f063 seeds" for i in tj["known"]["from_f063"]})
    for i, r in data["known"].items():
        a = r["conditions"][f"{BASE}@nominal"]
        f = _first_state(a)
        q = _quarter_f064(a)
        rec = {"id": i, "source": src[i], "set": r.get("set") or i.split("_")[0], "kind": r["kind"], "quarter_objects": [], "conditions": {c: _episode(r["conditions"][c]) for c in _conds("known")}}
        for j in q:
            x, er = f["f064"][j], _est_errors(f["f064"][j])
            mv = [_move_row(a, m) for m in _moves(a, j)]
            rec["quarter_objects"].append({"object": x["object"], "true_yaw": _yaw(x["true_R"]), "estimated_yaw": x["estimate"][2], "fit_half_mm": [round(1000 * v, 2) for v in x["fit_half"]], "true_half_mm": [round(1000 * v, 2) for v in x["true_half"][:2]],
                                           "observer_period_deg": _deg(x["period"]), "raw_yaw_difference_deg": _deg(er["yaw_only"]), "first_estimate_error_deg": {"raw_geodesic": _deg(er["raw"]), "under_C2": _deg(er["mod2"]), "under_C4": _deg(er["mod4"]), "true_tilt": _deg(er["tilt"])},
                                           "goal_yaw": x["goal_yaw"], "turn_the_task_asks_deg": _deg(wrap(x["goal_yaw"] - _yaw(x["true_R"]))), "turn_the_estimate_implies_deg": _deg(wrap(x["goal_yaw"] - x["estimate"][2])),
                                           "baseline_moves": mv, "moves_by_condition": {c: [{k: v for k, v in _move_row(r["conditions"][c], m).items() if k in ("commanded_turn_deg", "achieved_turn_deg", "final_xy_err_mm", "final_orientation_error_deg", "evaluator", "physical_success")}
                                                                                              for m in _moves(r["conditions"][c], j)] for c in _conds("known") if c != f"{BASE}@nominal"}})
        rec["class"], rec["why"] = (None, "complete under the baseline") if rec["conditions"][f"{BASE}@nominal"]["complete"] else _classify(rec)
        mvs = [m for x in rec["quarter_objects"] for m in x["baseline_moves"]]
        rec["secondary"] = [s for s, on in (("the baseline's placement of the quarter-turned object is a physical success and is rejected by the evaluator on yaw alone", any(m["physical_success"] and m["evaluator"]["failed_predicates"] == ["yaw"] for m in mvs)),
                                            ("the baseline never moved the quarter-turned object (ended earlier)", bool(rec["quarter_objects"]) and not mvs)) if on]
        known.append(rec)
    out["known_tasks"] = known
    failed = [k for k in known if not k["conditions"][f"{BASE}@nominal"]["complete"]]
    by_src = lambda ks: {s: int(sum(k["source"] == s for k in ks)) for s in ("f061 development seeds", "f063 seeds")}     # noqa: E731
    ab = {}
    for c in _conds("known"):
        es = [k["conditions"][c] for k in known]
        ab[c] = {"tasks": len(es), "complete": int(sum(e["complete"] for e in es)), "first_plan_found": int(sum(e["first_plan"] == "SELECT" for e in es)), "episodes_with_a_refused_move": int(sum(e["refusals"] > 0 for e in es)),
                 "moves": int(sum(e["moves"] for e in es)), "moves_accepted_by_the_evaluator": int(sum(e["moves_complete"] for e in es)), "monitor_stops": int(sum(e["monitor_stops"] for e in es)), "ends": dict(Counter(e["end"] for e in es)),
                 "quarter_object_moves": int(sum(len(x["baseline_moves"] if c == f"{BASE}@nominal" else x["moves_by_condition"][c]) for k in known for x in k["quarter_objects"])),
                 "quarter_object_moves_physical_success": int(sum(m["physical_success"] for k in known for x in k["quarter_objects"] for m in (x["baseline_moves"] if c == f"{BASE}@nominal" else x["moves_by_condition"][c]))),
                 "quarter_object_moves_evaluator_success": int(sum(m["evaluator"]["success"] for k in known for x in k["quarter_objects"] for m in (x["baseline_moves"] if c == f"{BASE}@nominal" else x["moves_by_condition"][c])))}
    out["ablation_on_known_tasks"] = ab
    cl = Counter(k["class"] for k in failed)
    comp = lambda c: [k for k in failed if k["conditions"][c]["complete"]]     # noqa: E731
    out["attribution"] = {"known_tasks_valid": len(known), "with_a_quarter_turn_first_estimate_in_this_run": int(sum(bool(k["quarter_objects"]) for k in known)), "not_complete_under_the_baseline": len(failed), "by_source": by_src(failed),
                          "classes": {c: cl.get(c, 0) for c in CLASSES}, "secondary": dict(Counter(s for k in failed for s in k["secondary"])),
                          "task_semantics_need_clarification": "every task in which a physically successful, C4-equivalent placement is rejected on yaw alone: the task does not say whether a near-square box has a distinguished side",
                          "recovered": {"planning_level: first plan found under oracle yaw where the baseline had none": int(sum(k["conditions"]["oracle_yaw@nominal"]["first_plan"] == "SELECT" and k["conditions"][f"{BASE}@nominal"]["first_plan"] != "SELECT" for k in failed)),
                                        "scripted execution, oracle yaw (B)": len(comp("oracle_yaw@nominal")), "scripted execution, oracle position (C)": len(comp("oracle_xy@nominal")), "scripted execution, oracle position and yaw (D)": len(comp("oracle_xy_yaw@nominal")),
                                        "scripted execution, quarter-turn fold, no truth (E)": len(comp("quarter@nominal")), "E by source": by_src(comp("quarter@nominal"))},
                          "bounds": {"theoretical_tasks": len(failed), "evidence_supported_tasks (complete under E, scripted)": len(comp("quarter@nominal")), "measured_closed_loop_gain": "not evaluated in F064"}}
    # ---- controls and the unseen group
    ctl = {}
    for c in _conds("controls"):
        lv = c.split("@")[1]
        if c.startswith(BASE):
            continue
        prs = [(r["conditions"][f"{BASE}@{lv}"], r["conditions"][c]) for r in data["controls"].values()]
        ctl[c] = {"tasks": len(prs), "same_episode_as_baseline": int(sum(_key(a) == _key(b) for a, b in prs)), "complete": [int(sum(_done(a) for a, _ in prs)), int(sum(_done(b) for _, b in prs))], "what": "complete: baseline, this condition"}
    out["controls"] = ctl
    new = {}
    for lv in LEVELS:
        prs = [(i, r["conditions"][f"{BASE}@{lv}"], r["conditions"][f"{QUARTER_COND}@{lv}"]) for i, r in data["new"].items()]
        qs = {i: _quarter_f064(a) for i, a, _ in prs}
        da, de = np.array([_done(a) for _, a, _ in prs], float), np.array([_done(b) for _, _, b in prs], float)
        new[lv] = {"tasks": len(prs), "tasks_with_a_quarter_turn_first_estimate": [i for i, q in qs.items() if q], "complete_baseline": int(da.sum()), "complete_quarter_fold": int(de.sum()), "gained": [i for (i, a, b) in prs if _done(b) and not _done(a)],
                   "lost": [i for (i, a, b) in prs if _done(a) and not _done(b)], "fold_minus_baseline": _boot(de - da) if len(prs) else None, "same_episode": int(sum(_key(a) == _key(b) for _, a, b in prs)),
                   "different_without_a_quarter_turn_first_estimate": [i for (i, a, b) in prs if _key(a) != _key(b) and not qs[i]],
                   "safety (baseline, fold)": {"monitor_stops": [int(sum(bool(m.get("stop")) for _, a, _ in prs for m in a["moves"])), int(sum(bool(m.get("stop")) for _, _, b in prs for m in b["moves"]))],
                                               "wrong_object_moves": [int(sum(bool(m.get("wrong_object")) for _, a, _ in prs for m in a["moves"])), int(sum(bool(m.get("wrong_object")) for _, _, b in prs for m in b["moves"]))]}}
    out["new_seeds (unseen before the freeze; scripted experts; diagnostic, not a gain of a deployed system)"] = new
    # ---- evaluator audit over every placement of the baseline condition (all groups, both levels)
    ev = {}
    for lv in LEVELS:
        per = {}
        for g in GROUPS:
            for i, r in data[g].items():
                e = r["conditions"][f"{BASE}@{lv}"]
                for m in _moves(e):
                    mr, v = _move_row(e, m), m["f064"]["verdict"]
                    d = per.setdefault("round cookie" if m["name"] == "cookie_dough" else m["name"], {"placements": 0, "accepted": 0, "rejected": Counter(), "rejected_physical_success": 0, "rejected_physical_success_and_C4_equivalent": 0, "accepted_with_tilt_over_5_deg": 0,
                                                                                                         "rejected_reason": Counter(), "tilt_deg": [], "rejected_in_a_completed_episode": 0, "rejected_upright_only": 0})
                    d["placements"] += 1
                    d["tilt_deg"].append(mr["final_orientation_error_deg"]["tilt"])
                    if v["success"]:
                        d["accepted"] += 1
                        d["accepted_with_tilt_over_5_deg"] += mr["final_orientation_error_deg"]["tilt"] > 5
                    else:
                        fp = mr["evaluator"]["failed_predicates"]
                        d["rejected"]["+".join(fp) or "none of the measured predicates"] += 1
                        d["rejected_reason"][str(v["reason"])] += 1
                        d["rejected_physical_success"] += mr["physical_success"]
                        d["rejected_physical_success_and_C4_equivalent"] += bool(mr["physical_success"] and mr["final_orientation_error_deg"]["under_C4"] is not None and mr["final_orientation_error_deg"]["under_C4"] <= np.degrees(YAW_TOL_RAD))
                        d["rejected_in_a_completed_episode"] += _done(e)
                        d["rejected_upright_only"] += fp == ["upright"]
        for d in per.values():
            t = d.pop("tilt_deg")
            d.update({"rejected": dict(d["rejected"]), "rejected_reason": dict(d["rejected_reason"]), "final_tilt_deg": {"median": round(float(np.median(t)), 2), "p95": round(float(np.percentile(t, 95)), 2), "max": round(float(max(t)), 2)},
                      "upright_limit_deg": round(float(np.degrees(np.arccos(UPRIGHT_MIN))), 2)})
        ev[lv] = per
    out["evaluator_audit (baseline condition, every placement, all groups)"] = ev
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: out[k] for k in ("rows", "baseline_condition_reproduces_the_recorded_f063_scripted_episodes", "ablation_on_known_tasks", "attribution", "controls")}, indent=1, default=float))
    print(json.dumps(new, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("survey", "tasks", "freeze", "summary"):
        globals()[cmd]()
    else:
        print(__doc__)
