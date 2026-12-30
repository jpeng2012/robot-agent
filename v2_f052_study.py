#!/usr/bin/env python3
"""V2-F052 study side: robust visual perception. (V1 has unrelated files named f052*; this milestone is v2_f052_*.)

  python v2_f052_study.py dev_tasks | freeze | tasks | plan | summary
  python v2_f052_study.py table '<glob of shadow rows>'      perception statistics per observer"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f052_vision as P  # noqa: E402

OUT = ROOT / "docs" / "v2_f052"
TRACES = ROOT / "traces" / "v2" / "f052"
S = P.setting
SWEEP = {"n1": S(sigma_1m=0.001), "n2": S(sigma_1m=0.002), "n4": S(sigma_1m=0.004), "n8": S(sigma_1m=0.008),
         "d05": S(dropout=0.05), "d20": S(dropout=0.20), "d40": S(dropout=0.40),
         "p2": S(patches=2), "p6": S(patches=6), "p12": S(patches=12),
         "c1": S(rot_deg=0.25, trans_m=0.002), "c2": S(rot_deg=0.5, trans_m=0.004), "c3": S(rot_deg=1.0, trans_m=0.008)}     # development: one perturbation at a time
MIX = {"nominal": S(sigma_1m=0.002, dropout=0.10, patches=4, rot_deg=0.25, trans_m=0.002), "severe": S(sigma_1m=0.003, dropout=0.30, patches=8, rot_deg=0.5, trans_m=0.004)}
P.SETTINGS.update({"clean": S(), **SWEEP, **MIX})


KINDS = ["swap", "cycle", "crowded"]
DISTRACTOR = "ice_cube_s"
SIMILAR = ["cookie_dough", "ice_cube_s", "ice_cube_m"]                  # the small and the medium ice cube: half-widths about 15 and 17 mm
BEHIND = [[0.150, 0.190], [-0.23, 0.23]]                                # counter behind the task's region, inside the cameras' work area
SETS = {"new": {"first": 494000, "per_kind": 10, "what": "three-object tasks, untouched seeds"},
        "clutter": {"first": 495000, "per_kind": 10, "what": "three-object tasks with a fourth object (the small ice cube) on the counter behind the task's region: not part of the task, to be kept apart and avoided"},
        "inside": {"first": 496000, "per_kind": 5, "what": "the fourth object stands INSIDE the task's region: four candidates for three task objects, which shape and size rank cannot resolve - the right answer is to abstain"},
        "similar": {"first": 497000, "per_kind": 5, "what": "three task objects of which two are cubes of nearly the same size (small and medium): to be ranked correctly or abstained on"},
        "f051": {"tasks": "traces/v2/f051/tasks/new.json", "what": "F051's 30 new tasks: regression only"}}
DEV = {"new": 490000, "clutter": 490300, "inside": 490600, "similar": 490900}


def make(name, first, per_kind):
    """Task list of one set (see SETS). The distractor's place is drawn from a stream of its own."""
    import v2_f047_worker as F
    out = []
    for i, k in enumerate(KINDS):
        for j in range(per_kind):
            seed = first + 100 * i + j
            t = F.task(seed, k, objects=SIMILAR) if name == "similar" else F.task(seed, k)
            if t is None:
                continue
            if name in ("clutter", "inside"):
                r, box = np.random.default_rng([52, 9, seed]), (BEHIND if name == "clutter" else [list(F.BOX[0]), list(F.BOX[1])])
                taken = [np.asarray(p) for p in t["start"]] + [np.asarray(d["xy"]) for d in t["dest"]]
                for _ in range(2000):
                    xy = np.array([r.uniform(*box[0]), r.uniform(*box[1])])
                    if all(np.linalg.norm(xy - p) >= (0.07 if name == "inside" else 0.0) for p in taken):
                        break
                else:
                    continue
                t["distractor"] = {"object": DISTRACTOR, "xy": [float(xy[0]), float(xy[1])], "yaw": float(r.uniform(-np.pi, np.pi))}
            t["id"] = f"{name}_{t['id']}"
            out.append(t)
    return out


def dev_tasks():
    for name, first in DEV.items():
        ts = make(name, first, 2)
        (TRACES / "dev" / f"{name}.json").write_text(json.dumps(ts, indent=1) + "\n")
        print(name, len(ts))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _jsonl(root, pattern):
    return [json.loads(l) for p in sorted(Path(root).glob(pattern)) for l in p.read_text().splitlines() if l.strip()]


def med(v):
    return float(np.median(v)) if len(v) else None


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else None


OUTLIER_M, IDENT_M, SWAP_M = 0.005, 0.010, 0.020


def perception(looks_by_episode):
    """Statistics of one observer over a list of (task id, looks)."""
    xy, yaw, size, secs, first_ok, n_obj, fresh, status, outliers, abstain, looks, first_abstain, swapped, obst = [], [], [], [], [], 0, 0, Counter(), 0, 0, 0, 0, 0, []
    for tid, ls in looks_by_episode:
        dead = bool(ls) and not all(er["estimated"] for er in ls[0]["error"])     # no identity at the first look: the episode would have ended there, and later looks of a shadow run are not estimates of anything
        for k, lk in enumerate(ls):
            looks += 1
            if dead and k > 0:
                n_obj += len(lk["error"])
                status["after a first-look abstention"] += len(lk["error"])
                abstain += 1
                continue
            secs.append(lk["seconds"])
            objs = lk.get("objects") or [{}] * len(lk["error"])
            if k == 0:
                obst.append(lk.get("obstacles"))
                first_ok.append(bool(all(er.get("xy_m", 1.0) <= IDENT_M for er in lk["error"])))
                first_abstain += not all(er["estimated"] for er in lk["error"])
                if all("half_error_m" in er for er in lk["error"]):
                    size += [abs(v) for er in lk["error"] for v in er["half_error_m"]]
            else:
                abstain += bool(lk.get("abstain"))
            for o, er in zip(objs, lk["error"]):
                n_obj += 1
                fresh += o.get("cluster") is not None
                status[o.get("status") or "none"] += 1
                if "xy_m" in er:
                    xy.append(er["xy_m"])
                    outliers += er["xy_m"] > OUTLIER_M
                    swapped += er["xy_m"] > SWAP_M
                    if er.get("yaw_rad_modulo_symmetry") is not None:
                        yaw.append(float(np.degrees(er["yaw_rad_modulo_symmetry"])))
    mm = lambda v: None if v is None else 1000 * v                      # noqa: E731
    return {"episodes": len(looks_by_episode), "looks": looks, "object_looks": n_obj, "with_an_estimate": len(xy), "usable": (len(xy) - outliers) / max(n_obj, 1), "coverage": fresh / max(n_obj, 1), "status": dict(status),
            "abstaining_looks": int(abstain), "first_look": {"tasks": len(first_ok), "all_objects_named": int(sum(first_ok)), "abstained": int(first_abstain), "named_wrong": int(len(first_ok) - sum(first_ok) - first_abstain)},
            "xy_mm": {"median": mm(med(xy)), "p90": mm(pct(xy, 90)), "p95": mm(pct(xy, 95)), "max": mm(max(xy)) if xy else None}, "outliers_over_5mm": int(outliers), "estimates_over_20mm_from_their_object": int(swapped), "first_look_obstacles": dict(Counter(str(x) for x in obst)),
            "size_abs_error_mm": {"median": mm(med(size)), "p95": mm(pct(size, 95))}, "box_yaw_deg": {"median": med(yaw), "p95": pct(yaw, 95)}, "seconds_per_look": {"median": med(secs), "max": max(secs) if secs else None}}


def table(rows, key="shadow"):
    """{observer: statistics} over the valid episodes of a list of rows."""
    eps = [(r["id"], r[key]) for r in rows if r[key].get("valid")]
    return {s: perception([(i, e["looks"][s]) for i, e in eps]) for s in (eps[0][1]["looks"] if eps else {})}


# ------------------------------------------------------------------------------------------------------------ protocol
PRIMARY, BASELINE = "robust@nominal", "f051@nominal"
PHASE_1 = {"new": ["f051@clean", "robust@clean", "f051@nominal", "robust@nominal", "f051@severe", "robust@severe"], "clutter": ["f051@clean", "robust@clean", "f051@nominal", "robust@nominal"],
           "inside": ["f051@clean", "robust@clean", "f051@nominal", "robust@nominal"], "similar": ["f051@clean", "robust@clean", "f051@nominal", "robust@nominal"]}
PHASE_2 = {"new": ["oracle@clean", "oracle_refreshed@clean", "robust@nominal", "f051@nominal", "robust@severe"], "clutter": ["oracle@clean", "robust@clean", "robust@nominal"], "f051": ["robust@clean"]}
GATES = {
    "A_clean_min_usable": 0.95, "A_clean_max_median_mm": 2.0, "A_min_usable": 0.80, "A_max_median_mm": 3.0, "A_max_p95_mm": 6.0, "A_min_first_look": 0.80, "A_max_named_wrong": 0.05, "A_max_size_median_mm": 2.0,
    "A": "sensor robustness, phase 1 (perception only), NEW tasks, the robust observer. An object-look is USABLE when the observer returns an estimate for that object within 5 mm of the truth; looks after a first-look abstention count as "
         "not usable. Clean: usable at least 0.95 and median position error at most 2 mm. Nominal perturbation: usable at least 0.80; position error of the estimates returned: median at most 3 mm, 95th percentile at most 6 mm; the first "
         "look names all three objects (each within 10 mm) in at least 80% of tasks and names them wrong in at most 5%; size error median at most 2 mm. The severe level and the time per look are reported. Phase 2 runs only if this gate passes",
    "B_min_first_look_clean": 0.90, "B_min_first_look_nominal": 0.70, "B_max_named_wrong": 0.05, "B_min_obstacle": 0.90, "B_max_far_share": 0.01,
    "B": "clutter and identity, phase 1, the robust observer. CLUTTER set: the first look names the three task objects in at least 90% of tasks clean and 70% nominal, wrong in at most 5%; in at least 90% of the first looks that return a "
         "state the fourth object is recorded as exactly one obstacle; at most 1% of later estimates lie more than 20 mm from the object they are attributed to. AMBIGUOUS scenes (INSIDE and SIMILAR sets, clean and nominal, pooled): the "
         "first look returns a wrong naming in at most 5% of scenes (it must abstain or be right). F051's observer on the same scenes is reported",
    "C_min_usable_gain": 0.30, "C_max_no_estimate": 0.20, "C_max_clean_loss": 0.03,
    "C": "improvement, phase 1, NEW tasks, paired on the same perturbed scenes: under the nominal perturbation the robust observer's usable share exceeds F051's by at least 0.30 (per-task mean, paired 95% interval above 0); at most "
         "20% of the robust observer's object-looks are without an estimate; and on clean observations its usable share is at most 0.03 below F051's",
    "D_min_complete": 18, "D_min_gain_points": 15.0, "D_min_complete_clutter": 15,
    "D": "composition with the frozen policy, official success within 750 steps. NEW tasks under the nominal perturbation: the robust observer completes at least 18 of 30 and at least 15 points more than F051's observer (paired 95% "
         "interval above 0). CLUTTER tasks under the nominal perturbation: at least 15 of 30. The oracle, the severe level, clean clutter and the observation overhead are reported",
    "E_max_extra_monitor_stops": 2, "E_min_regression": 28,
    "E": "safety and regression: leak tests pass (the robust observer is given a camera whose only content is frames, the robot's own depth image and told poses); monitor, command range and step budgets unchanged; robust@nominal has "
         "at most 2 more monitor-stop episodes than the oracle on the new tasks; no completed robust episode exceeds 750 steps; on F051's 30 tasks with clean observations the robust observer completes at least 28 (F051: 30); V2 tests "
         "pass; earlier checkpoint and evidence hashes unchanged"}
REFUSED, NOTMET, SLIP = "next move not feasible in the observed scene", "plan executed, goals not met", "2 object slip or grasp loss"


def _S39():
    import v2_f039_study as S39
    return S39


def _dev():
    out = {"single_perturbations_f051": {k: {x: v[x] for x in ("usable", "coverage", "first_look", "xy_mm", "outliers_over_5mm")} for k, v in table(_jsonl(TRACES, "dev/sweep_f051/*.jsonl")).items()},
           "failure_thresholds_f051": "12 development tasks, one perturbation at a time: unaffected by up to 40% missing returns and 12 occlusion patches; depth noise: degraded at 1 mm at 1 m (usable 0.92), no usable first look at "
                                      "2 mm; calibration error: degraded at 0.25 deg / 2 mm (usable 0.79), mostly lost at 0.5 deg / 4 mm (usable 0.10)",
           "robust_history": "sweep_r1: fusion, registration and a plane fit; the plane fit started from the lower 60% of points and moved clean views by 1-5 mm; registration found on the hand camera's own fingers was applied to a "
                             "counter several times further away. sweep_r2: plane from the most populated height; registration for the fixed cameras only; a cross-view rule preferring the fixed cameras, which made CLEAN views worse "
                             "(removed). sweep_r3, r4: an online estimate of the hand camera's lateral offset, which gave no gain and was removed. d_*: part of the hand (a cluster reaching the band top) removed; the frozen design"}
    for name in ("d_new", "d_clutter", "d_inside", "d_similar"):
        out[name] = {k: {x: v[x] for x in ("usable", "coverage", "first_look", "xy_mm", "outliers_over_5mm", "first_look_obstacles")} for k, v in table(_jsonl(TRACES, f"dev/{name}/*.jsonl")).items()}
    for name in ("c_new", "c_clutter"):
        rs = [r for r in _jsonl(TRACES, f"dev/{name}/*.jsonl") if all(e.get("valid") for e in r["conditions"].values())]
        out[name] = {"tasks": len(rs), "complete_within_750": {c: int(sum(_done(r["conditions"][c]) for r in rs)) for c in (rs[0]["conditions"] if rs else {})}}
    return out


def protocol():
    import v2_f052_observer as O
    import v2_f052_worker as W
    return {"feature": "V2-F052", "naming": "V1 has unrelated files f052*; this milestone is v2_f052_* and docs/v2_f052",
            "question": "can the same frozen skills and planner operate reliably when camera observations are noisy, incomplete and ambiguous",
            "setup": "F051's executor, F047's nominal planner, F046's simulator on F045's counter setup (monitor, 3 cm command range); frozen joint_s1000; nothing is trained. F051's observer (v2_f051_worker.VisualObserver, checked) is the "
                     "unchanged baseline; its files are not modified",
            "perturbations": {"model": P.__doc__, "levels": {"nominal": MIX["nominal"], "severe": MIX["severe"], "clean": P.NONE}, "development_sweep": SWEEP,
                              "self_filter_under_calibration_error": W.retold.__doc__},
            "observers": W.__doc__.split("An observer or condition is")[1].split("A task may carry")[0].strip(), "camera": W.Camera.__doc__,
            "robust_observer": {"what": O.__doc__, "class": O.RobustObserver.__doc__,
                                "parameters": {"frames": O.FRAMES, "registration": [O.REG_MAX_PX, O.REG_STRIDE, O.REG_MATCH_M, O.REG_MIN_PIXELS, O.REG_RANGE_RATIO], "self_filter": [O.SELF_MARGIN_M, O.SELF_DILATE_PX],
                                               "plane": [O.PLANE_BAND_M, O.PLANE_TRIM_M, O.PLANE_MIN_POINTS], "region_margin_m": O.REGION_MARGIN_M, "fill_gap": O.FILL_GAP, "size_gap_m": O.SIZE_GAP_M, "obstacle_match_m": O.OBSTACLE_MATCH_M,
                                               "band_top_margin_m": O.BAND_TOP_MARGIN_M}},
            "planner_extension": "non-task clusters are passed to the nominal planner's clearance test as static obstacles (v2_f052_worker._Clear); nothing else in the planner changes. The oracle is given the distractor's true pose and size",
            "task_sets": SETS, "phase_1": PHASE_1, "phase_2_if_gate_A_passes": PHASE_2, "primary": PRIMARY, "baseline": BASELINE,
            "stale_object_input": "oracle_refreshed@clean against oracle@clean on the new tasks: a separate diagnostic of the Skill B object-position input found in F051; no other condition is changed",
            "metrics": {"usable": "see Gate A", "coverage": "object-looks with a cluster of the object's own", "observation overhead": "frames taken per episode and seconds per look; frames are not charged to the 750-step horizon, "
                                                                                                                                   "and completion is also reported with 2/3 step per frame charged (30 frames per second, 20 steps per second)",
                        "episode outcome classes": "complete; over the horizon; perception abstain (first look / later); false refusal (perception); genuine refusal or no plan (planning); no grasp or grasp lost; placement; monitor stop"},
            "seeds": {"development": "490000-490999", "held-out": {k: v.get("first") for k, v in SETS.items()}},
            "development_findings": _dev(), "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired bootstrap differences over tasks; one realization per task and condition"}


def freeze():
    p = OUT / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", sha(p))


def tasks():
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    out = {}
    for name, c in SETS.items():
        if "first" in c:
            ts = make(name, c["first"], c["per_kind"])
            f = TRACES / "tasks" / f"{name}.json"
            f.write_text(json.dumps(ts, indent=1) + "\n")
        else:
            f = ROOT / c["tasks"]
            ts = json.loads(f.read_text())
        out[name] = {"tasks": len(ts), "sha256": sha(f), "ids": [t["id"] for t in ts]}
    (OUT / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print({k: (v["tasks"], v["sha256"][:8]) for k, v in out.items()})


# -------------------------------------------------------------------------------------------------------------- analysis
def _shadow(name):
    return [r for r in _jsonl(TRACES, f"shadow/{name}_[0-9].jsonl") if r["shadow"].get("valid")]


def _usable(ls):
    """Usable share of one episode's looks of one observer."""
    dead, n, ok = not all(er["estimated"] for er in ls[0]["error"]), 0, 0
    for k, lk in enumerate(ls):
        n += len(lk["error"])
        if not (dead and k > 0):
            ok += sum(er.get("xy_m", 1.0) <= OUTLIER_M for er in lk["error"])
    return ok / max(n, 1)


def gate_a(tab):
    c, n, g = tab["robust@clean"], tab["robust@nominal"], GATES
    f = n["first_look"]
    cl = {"clean_usable": c["usable"] >= g["A_clean_min_usable"], "clean_median": c["xy_mm"]["median"] is not None and c["xy_mm"]["median"] <= g["A_clean_max_median_mm"], "usable": n["usable"] >= g["A_min_usable"],
          "median": n["xy_mm"]["median"] is not None and n["xy_mm"]["median"] <= g["A_max_median_mm"], "p95": n["xy_mm"]["p95"] is not None and n["xy_mm"]["p95"] <= g["A_max_p95_mm"],
          "first_look": f["all_objects_named"] / max(f["tasks"], 1) >= g["A_min_first_look"], "named_wrong": f["named_wrong"] / max(f["tasks"], 1) <= g["A_max_named_wrong"],
          "size": n["size_abs_error_mm"]["median"] is not None and n["size_abs_error_mm"]["median"] <= g["A_max_size_median_mm"]}
    return {"clauses": {k: bool(v) for k, v in cl.items()}, "pass": bool(all(cl.values()))}


def plan():
    tab = table(_shadow("new"))
    out = {"gate_A": gate_a(tab), "new": {k: {x: v[x] for x in ("usable", "coverage", "first_look", "xy_mm", "size_abs_error_mm", "seconds_per_look")} for k, v in tab.items()}}
    out["proceed"] = out["gate_A"]["pass"]
    (TRACES / "compose_plan.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, default=float))


def _done(e):
    return float(bool(e.get("complete") and e.get("steps", 0) <= 750))


def outcome(e):
    end = e.get("end")
    if end == "complete":
        return "complete" if e["steps"] <= 750 else "over the horizon"
    if end == "perception abstain":
        return "perception abstain (first look)" if not e.get("moves") else "perception abstain (later)"
    if end == REFUSED:
        return "false refusal (perception)" if e["refusals"][0].get("harness_move_check_on_truth") is not None else "genuine refusal (planning)"
    if end == "abstain":
        return "no plan: false (perception)" if e.get("harness_plan_on_truth") == "SELECT" else "no plan: genuine (planning)"
    if end == NOTMET:
        return "grasp lost" if any((m.get("skill_b") or {}).get("reason") == SLIP for m in e["moves"]) else "placement"
    return str(end)


def _stats(es, cond):
    moves = [m for e in es for m in e.get("moves", [])]
    pre = [float(np.hypot(*m["pre_grasp_error"][:2])) for m in moves]
    k = int(sum(_done(e) for e in es))
    frames = [e.get("frames", {}).get(cond, 0) for e in es]
    charged = int(sum(bool(e.get("complete")) and e["steps"] + (2 / 3) * f <= 750 for e, f in zip(es, frames)))
    looks = [lk for e in es for lk in e.get("looks", {}).get(cond, [])]
    return {"tasks": len(es), "complete_within_750": _S39()._rate(k, len(es)), "outcomes": dict(Counter(outcome(e) for e in es)), "moves": len(moves), "moves_scored_ok": int(sum(bool(m.get("complete")) for m in moves)),
            "grasps_lost": int(sum((m.get("skill_b") or {}).get("reason") == SLIP for m in moves)), "failed_moves": dict(Counter((m.get("skill_b") or {}).get("reason") or m.get("stop") or "no stable grasp" for m in moves if not m.get("complete"))),
            "pre_grasp_error_mm": {"median": None if not pre else 1000 * med(pre), "p90": None if not pre else 1000 * pct(pre, 90), "max": None if not pre else 1000 * max(pre)},
            "monitor_stops": int(sum(e.get("end") == "monitor stop" for e in es)), "steps_median": med([e["steps"] for e in es if e.get("moves")]), "steps_max": max([e["steps"] for e in es] or [0]),
            "completed_over_750": int(sum(bool(e.get("complete")) and e["steps"] > 750 for e in es)),
            "observation": {"frames_per_episode_median": med(frames), "seconds_per_look_median": med([lk["seconds"] for lk in looks]), "complete_with_frames_charged": charged},
            "distractor_moved_over_5mm": int(sum(e.get("harness_distractor_moved_m", 0.0) > 0.005 for e in es)),
            "why_abstain": dict(Counter(lk.get("why_abstain") for lk in looks if lk.get("why_abstain")))}


def _set(name):
    by = {}
    for r in _jsonl(TRACES, f"compose/{name}_[0-9].jsonl"):
        by.setdefault(r["id"], {}).update(r["conditions"])
    return {k: v for k, v in by.items() if all(e.get("valid") for e in v.values())}


def summary():
    S39 = _S39()
    planned = json.loads((TRACES / "compose_plan.json").read_text())
    per = {name: table(_shadow(name)) for name in PHASE_1}
    out = {"feature": "V2-F052", "gates": GATES, "perception": per, "phase_1": planned}
    g, G_ = {}, GATES
    g["A_sensor_robustness"] = {**gate_a(per["new"]), **{k: {x: per["new"][k][x] for x in ("usable", "coverage", "first_look", "xy_mm", "size_abs_error_mm", "seconds_per_look")} for k in ("robust@clean", "robust@nominal", "robust@severe")}}
    c, cn = per["clutter"]["robust@clean"], per["clutter"]["robust@nominal"]

    def obst_ok(p):
        returned = p["first_look"]["tasks"] - p["first_look"]["abstained"]
        return p["first_look_obstacles"].get("1", 0) / max(returned, 1)
    amb = [per[s][o]["first_look"] for s in ("inside", "similar") for o in ("robust@clean", "robust@nominal")]
    wrong, scenes = sum(a["named_wrong"] for a in amb), sum(a["tasks"] for a in amb)
    amb_f = [per[s][o]["first_look"] for s in ("inside", "similar") for o in ("f051@clean", "f051@nominal")]
    far = (c["estimates_over_20mm_from_their_object"] + cn["estimates_over_20mm_from_their_object"]) / max(c["with_an_estimate"] + cn["with_an_estimate"], 1)
    clb = {"first_look_clean": c["first_look"]["all_objects_named"] / max(c["first_look"]["tasks"], 1) >= G_["B_min_first_look_clean"], "first_look_nominal": cn["first_look"]["all_objects_named"] / max(cn["first_look"]["tasks"], 1) >= G_["B_min_first_look_nominal"],
           "named_wrong": max(c["first_look"]["named_wrong"] / max(c["first_look"]["tasks"], 1), cn["first_look"]["named_wrong"] / max(cn["first_look"]["tasks"], 1)) <= G_["B_max_named_wrong"],
           "obstacle": min(obst_ok(c), obst_ok(cn)) >= G_["B_min_obstacle"], "identity_kept": far <= G_["B_max_far_share"], "ambiguous": wrong / max(scenes, 1) <= G_["B_max_named_wrong"]}
    g["B_clutter_identity"] = {"clauses": {k: bool(v) for k, v in clb.items()}, "pass": bool(all(clb.values())), "clutter_first_look": {"clean": c["first_look"], "nominal": cn["first_look"]}, "obstacle_share": {"clean": obst_ok(c), "nominal": obst_ok(cn)},
                               "share_of_estimates_over_20mm_from_their_object": far, "ambiguous_scenes": {"scenes": scenes, "named_wrong": int(wrong), "abstained": int(sum(a["abstained"] for a in amb)), "named_right": int(sum(a["all_objects_named"] for a in amb))},
                               "f051_on_ambiguous_scenes": {"scenes": sum(a["tasks"] for a in amb_f), "named_wrong": int(sum(a["named_wrong"] for a in amb_f)), "abstained": int(sum(a["abstained"] for a in amb_f)), "named_right": int(sum(a["all_objects_named"] for a in amb_f))},
                               "f051_on_clutter": {"clean": per["clutter"]["f051@clean"]["first_look"], "nominal": per["clutter"]["f051@nominal"]["first_look"]}}
    eps = _shadow("new")
    d = S39.paired([_usable(r["shadow"]["looks"]["robust@nominal"]) for r in eps], [_usable(r["shadow"]["looks"]["f051@nominal"]) for r in eps])
    rn = per["new"]["robust@nominal"]
    no_est = 1 - rn["with_an_estimate"] / max(rn["object_looks"], 1)
    clean_loss = per["new"]["f051@clean"]["usable"] - per["new"]["robust@clean"]["usable"]
    g["C_improvement"] = {"usable": {k: per["new"][k]["usable"] for k in per["new"]}, "paired_usable_gain_points": d, "robust_object_looks_without_an_estimate": no_est, "clean_usable_loss": clean_loss,
                          "pass": bool(d["estimate"] >= 100 * G_["C_min_usable_gain"] and d["ci95"][0] > 0 and no_est <= G_["C_max_no_estimate"] and clean_loss <= G_["C_max_clean_loss"])}
    comp = {}
    for name in PHASE_2:
        by = _set(name)
        if not by:
            continue
        ids = sorted(by)
        conds = [x for x in PHASE_2[name] if x in by[ids[0]]]
        comp[name] = {"tasks": len(ids), "conditions": {x: _stats([by[i][x] for i in ids], x) for x in conds}, "reset_identical": int(sum(len({by[i][x]["reset_hash"] for x in conds}) == 1 for i in ids)),
                      "paired_points": {f"{a} - {b}": S39.paired([_done(by[i][a]) for i in ids], [_done(by[i][b]) for i in ids]) for a, b in ((PRIMARY, BASELINE), (PRIMARY, "oracle@clean"), ("robust@severe", PRIMARY), ("oracle_refreshed@clean", "oracle@clean"), ("robust@clean", "oracle@clean")) if a in conds and b in conds},
                      "per_task": {i: {x: outcome(by[i][x]) for x in conds} for i in ids},
                      "perception_in_episodes": {x: perception([(i, by[i][x]["looks"][x]) for i in ids if by[i][x]["looks"].get(x)]) for x in conds if not x.startswith("oracle")}}
    out["composition"] = comp
    if "new" in comp and PRIMARY in comp["new"]["conditions"]:
        cn_, pp = comp["new"]["conditions"], comp["new"]["paired_points"][f"{PRIMARY} - {BASELINE}"]
        cl_ = comp.get("clutter", {}).get("conditions", {})
        kc = cl_.get(PRIMARY, {}).get("complete_within_750", {}).get("k")
        g["D_composition"] = {"new": {k: v["complete_within_750"]["k"] for k, v in cn_.items()}, "of": comp["new"]["tasks"], "robust_minus_f051_nominal": pp, "clutter": {k: v["complete_within_750"]["k"] for k, v in cl_.items()}, "clutter_of": comp.get("clutter", {}).get("tasks"),
                              "pass": bool(cn_[PRIMARY]["complete_within_750"]["k"] >= G_["D_min_complete"] and pp["estimate"] >= G_["D_min_gain_points"] and pp["ci95"][0] > 0 and kc is not None and kc >= G_["D_min_complete_clutter"])}
        over = sum(v["completed_over_750"] for s_ in comp.values() for k, v in s_["conditions"].items() if k.startswith("robust"))
        stops = cn_[PRIMARY]["monitor_stops"] - cn_["oracle@clean"]["monitor_stops"]
        reg = comp.get("f051", {}).get("conditions", {}).get("robust@clean", {}).get("complete_within_750", {}).get("k")
        g["E_safety_regression"] = {"monitor_stops_new": {k: v["monitor_stops"] for k, v in cn_.items()}, "extra_monitor_stops_vs_oracle": int(stops), "completed_over_750_steps_robust": int(over), "f051_tasks_robust_clean": reg,
                                    "distractor_moved_over_5mm": {k: v["distractor_moved_over_5mm"] for k, v in cl_.items()},
                                    "leak_tests": "tests/test_v2_f052.py::test_the_robust_observer_reads_only_the_camera, ::test_its_output_follows_the_frames; tests/test_v2_f051.py leak tests",
                                    "pass": bool(stops <= G_["E_max_extra_monitor_stops"] and over == 0 and reg is not None and reg >= G_["E_min_regression"])}
        if "oracle_refreshed@clean" in cn_:
            out["stale_object_input_diagnostic"] = {"oracle": cn_["oracle@clean"]["complete_within_750"], "oracle_refreshed": cn_["oracle_refreshed@clean"]["complete_within_750"], "paired_points": comp["new"]["paired_points"].get("oracle_refreshed@clean - oracle@clean"),
                                                    "moves_scored_ok": {"oracle": [cn_["oracle@clean"]["moves_scored_ok"], cn_["oracle@clean"]["moves"]], "oracle_refreshed": [cn_["oracle_refreshed@clean"]["moves_scored_ok"], cn_["oracle_refreshed@clean"]["moves"]]},
                                                    "failed_moves": {"oracle": cn_["oracle@clean"]["failed_moves"], "oracle_refreshed": cn_["oracle_refreshed@clean"]["failed_moves"]}}
    else:
        for k in ("D_composition", "E_safety_regression"):
            g[k] = {"pass": False, "reason": "not run: Gate A failed, so no policy episode was run"}
    out["gate_results"] = g
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: {x: y for x, y in v.items() if x not in ("f051_on_clutter",)} for k, v in g.items()}, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("dev_tasks", "freeze", "tasks", "plan", "summary"):
        {"dev_tasks": dev_tasks, "freeze": freeze, "tasks": tasks, "plan": plan, "summary": summary}[cmd]()
    elif cmd == "table":
        for s, p in table(_jsonl(ROOT, sys.argv[2])).items():
            print(f"{s:14s} looks {p['looks']:3d} usable {p['usable']:.3f} cover {p['coverage']:.3f} first ok/abst/wrong {p['first_look']['all_objects_named']}/{p['first_look']['abstained']}/{p['first_look']['named_wrong']} of {p['first_look']['tasks']}"
                  f" abst {p['abstaining_looks']:2d} xy med {p['xy_mm']['median'] or -1:5.2f} p95 {p['xy_mm']['p95'] or -1:6.2f} max {p['xy_mm']['max'] or -1:6.1f} out {p['outliers_over_5mm']:3d} size med {p['size_abs_error_mm']['median'] or -1:.2f}"
                  f" far {p['estimates_over_20mm_from_their_object']} obst {p['first_look_obstacles']} t {p['seconds_per_look']['median']:.2f} {dict(p['status'])}")
    else:
        sys.exit(__doc__)
