#!/usr/bin/env python3
"""V2-F051 study side: nonprivileged visual estimation. (V1 has unrelated files named f051*; this milestone is
v2_f051_*.)

  python v2_f051_study.py cylinder           offline diagnosis of F050's failed cylinder moves from its recorded rows
  python v2_f051_study.py freeze | tasks | plan | summary

`cylinder` runs no simulator and no policy. It reads F050's held-out rows (traces/v2/f050/compose, compose2) and
sorts every failed move of the rotationally symmetric object (cookie_dough) by what the recorded harness measurements
say went wrong. A cylinder's yaw has no physical meaning, but the task's success definition scores it (Skill B's 15
degree tolerance, as for every object); 'yaw only' below is a move whose object came to rest upright inside the
position tolerance and failed on that scored yaw alone."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "v2_f051"
F050 = ROOT / "traces" / "v2" / "f050"
TRACES = ROOT / "traces" / "v2" / "f051"
CYLINDER = "cookie_dough"
XY_TOL_M, YAW_TOL_RAD = 0.02, float(np.radians(15.0))                   # Skill B's completion tolerances (v2_f035_skill.REGION_RADIUS_M, PLACE_YAW_TOL_RAD)
F050_CONDS = {"L3": ["propagate", "oracle", "reobs_scene", "reobs_targeted", "replan_control"], "L2": ["propagate", "oracle", "reobs_scene", "reobs_targeted", "replan_control"],
              "L1": ["propagate", "reobs_scene", "reobs_targeted"], "L0": ["propagate", "reobs_scene", "reobs_targeted"]}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _jsonl(root, pattern):
    return [json.loads(l) for p in sorted(Path(root).glob(pattern)) for l in p.read_text().splitlines() if l.strip()]


def f050_rows(level):
    by = {}
    for r in _jsonl(F050, f"compose/{level}_[0-9].jsonl") + _jsonl(F050, f"compose2/{level}_[0-9].jsonl"):
        by.setdefault(r["id"], {}).update(r["conditions"])
    return by


def mechanism(m):
    """What the record of one failed cylinder move shows (harness measurements only)."""
    b = m.get("skill_b")
    if b is None:
        return "no stable grasp"
    if b.get("stop"):
        return "monitor stop"
    if "slip" in (b.get("reason") or ""):
        return "grasp lost in transport"
    xy_ok, yaw_ok = b["final_xy_err_m"] <= XY_TOL_M, b["final_yaw_err_rad"] <= YAW_TOL_RAD
    if xy_ok and not yaw_ok and b["upright"]:
        return "yaw only: at the destination and upright, scored yaw off"
    if not b["upright"]:
        return "not upright after release"
    if not xy_ok:
        return "position off by more than 2 cm"
    return "moved after release (inside both tolerances)"


def cylinder():
    tasks = {t["id"]: t for t in json.loads((F050 / "tasks" / "compose.json").read_text())}
    moves, table, episodes = [], {}, {}
    for level, conds in F050_CONDS.items():
        rows = f050_rows(level)
        for cond in conds:
            cell = table.setdefault(f"{level}:{cond}", {"cylinder_placements": 0, "cylinder_failed": 0, "mechanisms": Counter(), "box_placements": 0, "box_failed": 0, "box_yaw_only": 0})
            ep = episodes.setdefault(f"{level}:{cond}", {"tasks": 0, "complete_official": 0, "lost_to_the_cylinder_yaw_alone": [], "cylinder_yaw_error_deg_at_goal": []})
            for tid, r in sorted(rows.items()):
                e, cyl = r[cond], tasks[tid]["objects"].index(CYLINDER)
                ep["tasks"] += 1
                ep["complete_official"] += bool(e["complete"] and e["steps"] <= 750)
                for k, m in enumerate(e["moves"]):
                    is_cyl = m["name"] == CYLINDER
                    if "skill_b" in m or is_cyl:
                        cell["cylinder_placements" if is_cyl else "box_placements"] += 1
                    if m["complete"]:
                        continue
                    if not is_cyl:
                        if "skill_b" in m:
                            cell["box_failed"] += 1
                            cell["box_yaw_only"] += mechanism(m).startswith("yaw only")
                        continue
                    mech = mechanism(m)
                    cell["cylinder_failed"] += 1
                    cell["mechanisms"][mech] += 1
                    b, h = m.get("skill_b") or {}, m.get("held") or {}
                    moves.append({"level": level, "condition": cond, "id": tid, "move": k, "buffer": bool(m["buffer"]), "mechanism": mech, "reason": b.get("reason"), "candidate": m["candidate"],
                                  "final_xy_err_mm": None if not b else 1000 * b["final_xy_err_m"], "final_yaw_err_deg": None if not b else float(np.degrees(b["final_yaw_err_rad"])), "upright": b.get("upright"),
                                  "pre_grasp_xy_err_mm": 1000 * float(np.hypot(*m["pre_grasp_error"][:2])), "pre_grasp_yaw_err_deg": float(np.degrees(abs(m["pre_grasp_error"][2]))),
                                  "held_yaw_err_deg": None if not h else float(np.degrees(abs(h["error_yaw_rad"]))), "moved_in_grasp_mm": None if not h else 1000 * h["object_moved_in_grasp_m"]})
                last = [m for m in e["moves"] if m["object"] == cyl and not m["buffer"] and "achieved_minus_intended" in m]
                if last:
                    ep["cylinder_yaw_error_deg_at_goal"].append(float(np.degrees(abs(last[-1]["achieved_minus_intended"][2]))))
                if e["end"] == "plan executed, goals not met" and [i for i, g in enumerate(e["goals_met"]) if not g] == [cyl] and last and last[-1]["xy_err_m"] <= XY_TOL_M:
                    ep["lost_to_the_cylinder_yaw_alone"].append(tid)
            cell["mechanisms"] = dict(cell["mechanisms"])
            ep["complete_modulo_cylinder_yaw"] = ep["complete_official"] + len(ep["lost_to_the_cylinder_yaw_alone"])
            y = ep.pop("cylinder_yaw_error_deg_at_goal")
            ep["cylinder_goal_placements"], ep["cylinder_goal_yaw_error_over_15_deg"] = len(y), int(sum(v > 15.0 for v in y))
    always = Counter((m["id"], m["move"]) for m in moves if m["mechanism"] == "not upright after release")
    out = {"feature": "V2-F051", "step": "offline diagnosis of F050's failed cylinder moves; no simulator, no policy", "source": "traces/v2/f050/compose, compose2 (archived in docs/v2_f050/results.tar.gz)",
           "by_level_and_condition": table, "episodes": episodes, "failed_cylinder_moves": moves,
           "not_upright_repeats": {f"{k[0]} move {k[1]}": v for k, v in always.items() if v >= 3},
           "not_in_the_rows": ["the object's pose and contacts during the release (only the final pose)", "whether a yaw-only failure would have changed any later physical outcome",
                               "the hand's opening trajectory: release behaviour is inferred from the final pose and the upright flag"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cylinder.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for k in ("L3:oracle", "L3:propagate", "L3:reobs_scene", "L3:reobs_targeted", "L2:reobs_scene", "L0:reobs_scene"):
        print(k, table[k], {x: episodes[k][x] for x in ("complete_official", "complete_modulo_cylinder_yaw", "cylinder_goal_placements", "cylinder_goal_yaw_error_over_15_deg")})
    print("not upright, repeated:", out["not_upright_repeats"])


# ------------------------------------------------------------------------------------------------ controlled experiment
KINDS = ["swap", "cycle", "crowded"]
LEVEL = "L3"                                                            # the noise level of the two reference conditions (F050's headline level); the visual conditions have no noise level
COMPOSE = {"new": {"first": 484000, "stride": 100, "per_kind": 10, "role": "primary: untouched scenes"},
           "reference": {"tasks": "traces/v2/f050/tasks/compose.json", "role": "F050's 30 tasks: regression and reference only, no new generalisation claim"},
           "phase_1": "perception only, no policy: `shadow` on both task sets (scripted experts on true poses; the unchecked and the checked estimator look on at every observation)",
           "phase_2_if_gate_B_passes": {"new": ["oracle", "propagate", "reobs_scene", "visual", "visual_checked"], "reference": ["visual", "visual_checked"]},
           "reference_rows_reused": "on the reference set, propagate, reobs_scene and oracle at L3 are F050's recorded rows (traces/v2/f050), not rerun"}
PRIMARY = "visual_checked"
OUTLIER_M, IDENT_M = 0.005, 0.010
GATES = {
    "A": "cylinder attribution, from F050's recorded rows (docs/v2_f051/cylinder.json; computed BEFORE this protocol was frozen, on evidence that already existed - not a held-out gate): every failed cylinder move under accurate "
         "positions (L3, reobs_scene and reobs_targeted) is sorted by the recorded harness measurements; the dominant mechanism is named, and what the rows cannot decide is listed",
    "B_max_median_m": 0.002, "B_max_p95_m": 0.005, "B_min_coverage": 0.95, "B_min_identified": 0.95, "B_max_size_median_m": 0.002, "B_max_size_p95_m": 0.004, "B_max_yaw_median_deg": 3.0, "B_max_yaw_p95_deg": 8.0,
    "B": "nonprivileged perception, phase 1 on the NEW tasks, the unchecked estimator, every object at every look: position error (the estimate the executor would use) median at most 2 mm and 95th percentile at most 5 mm; at least 95% "
         "of object-looks have a cluster of their own; the first look names all three objects (each within 10 mm of the truth) in at least 95% of valid tasks; footprint half-lengths and height from the first look: absolute error "
         "median at most 2 mm, 95th percentile at most 4 mm; box yaw modulo the footprint's symmetry: median at most 3 degrees, 95th percentile at most 8. Estimation time is reported. If any clause fails, phase 2 is not run",
    "C_min_unchecked_outliers": 5, "C_max_outlier_ratio": 0.5, "C_max_abstain_looks": 0.05, "C_min_accepted": 0.90, "C_max_completion_loss_tasks": 2,
    "C": "outlier handling, NEW tasks. A harmful outlier is an object whose used estimate is more than 5 mm from the truth at a look. Paired, on the same scenes (phase 1 and the oracle condition of phase 2; both estimators look at "
         "every observation): the checked estimator has at most half the unchecked estimator's outliers; it abstains in at most 5% of looks; at least 90% of its object-looks are accepted fresh estimates; and visual_checked completes "
         "at most 2 tasks fewer than visual. If the unchecked estimator has fewer than 5 outliers the reduction cannot be tested: the gate is then reported as NOT DEMONSTRATED, not as passed",
    "D_min_gain_points": 15.0, "D_max_loss_points_vs_reference": 10.0, "D_min_complete": 20,
    "D": "practical composition, NEW tasks, official success within 750 steps, visual_checked (primary): at least 15 points more tasks than propagate at L3 with the paired 95% interval above 0; not more than 10 points fewer than "
         "reobs_scene at L3 (F050's privileged-mask camera, the diagnostic reference); and at least 20 of 30 tasks. visual, the oracle and the reference set are reported; completion is also reported with the cylinder's yaw left "
         "unscored (diagnostic only; the official definition is unchanged)",
    "E_max_extra_monitor_stops": 2, "E_max_reference_loss_tasks": 3,
    "E": "safety and integrity: the leak tests pass (the visual observer never calls the simulator's pose, size or segmentation accessors; its output does not change when the true scene changes under fixed images); no visual row "
         "carries a synthetic observation; monitor, command range and step budgets unchanged; visual_checked has at most 2 more monitor-stop episodes than the oracle on the new tasks; no completed visual or visual_checked episode "
         "exceeds 750 steps (success is counted within 750 only, as before); on the reference set visual_checked completes at most 3 tasks fewer than F050's reobs_scene; V2 tests pass; earlier checkpoint and evidence hashes unchanged"}
REFUSED, NOTMET, SLIP = "next move not feasible in the observed scene", "plan executed, goals not met", "2 object slip or grasp loss"
STOPS = ("contact with another object", "another object displaced", "robot contact with the kitchen")


def _S39():
    import v2_f039_study as S39
    return S39


def med(v):
    return float(np.median(v)) if len(v) else None


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else None


def protocol():
    import v2_f051_vision as V
    import v2_f051_worker as W
    cyl = json.loads((OUT / "cylinder.json").read_text())
    return {
        "feature": "V2-F051", "naming": "V1 has unrelated files f051*; this milestone is v2_f051_* and docs/v2_f051",
        "question": "can nonprivileged RGB-D observations supply object states accurate enough for multi-object manipulation with the frozen skills",
        "setup": "F050's executor (F049's observation-only executor and propagation through the grasp), F047's nominal planner, F046's simulator on F045's counter setup (monitor, 3 cm command range); frozen joint_s1000; nothing is trained",
        "cylinder_diagnosis": {"what": __doc__, "file": "docs/v2_f051/cylinder.json", "sha256": sha(OUT / "cylinder.json"), "L3_reobs_scene": cyl["by_level_and_condition"]["L3:reobs_scene"], "L3_reobs_targeted": cyl["by_level_and_condition"]["L3:reobs_targeted"],
                               "L3_oracle": cyl["by_level_and_condition"]["L3:oracle"], "episodes_L3_reobs_scene": cyl["episodes"]["L3:reobs_scene"], "not_in_the_rows": cyl["not_in_the_rows"],
                               "consequence": "the visual conditions do not take a round object's yaw from any observation: it is dead-reckoned from the task's commanded rotation"},
        "conditions": W.__doc__.split("Conditions:")[1].split("Ground truth is read")[0].strip(),
        "estimator": {"method": V.__doc__, "observer": W.VisualObserver.__doc__, "self_filter": W.VisSim.views.__doc__, "cameras": list(W.H.CAMERAS), "image": list(W.H.CAMERA_HW), "depth_only": "the depth channel is used; colour is not",
                      "task_metadata": {"objects": W.META, "work_area": W.AREA, "counter_height_m": W.TABLE_Z},
                      "parameters": {"band_m": V.BAND_M, "cell_m": V.CELL_M, "min_points": V.MIN_POINTS, "extent_m": [V.MIN_EXTENT_M, V.MAX_EXTENT_M], "top_percentile": V.TOP_PCT, "flying_jump_m": V.FLYING_JUMP_M, "above_top_m": V.ABOVE_TOP_M,
                                     "ring_band": V.RING_BAND, "ring_min_points": V.RING_MIN_POINTS, "self_depth_m": W.SELF_DEPTH_M, "self_dilate_px": W.SELF_DILATE_PX, "match_max_m": W.MATCH_MAX_M},
                      "checks": {"min_quality_points": W.MIN_QUALITY_POINTS, "size_tol_m": W.SIZE_TOL_M, "height_tol_m": W.HEIGHT_TOL_M, "still_tol_m": W.STILL_TOL_M},
                      "geometry": W.VisSim.__doc__,
                      "limits": "rendered depth without sensor noise; three known object classes; the counter is otherwise empty inside the work area; a re-observation moves no camera; identity rests on shape and size"},
        "reference_conditions": "propagate and reobs_scene are F050's (synthetic proxy at L3; reobs_scene with a privileged mask and known sizes), run by F050's code; the oracle is a diagnostic ceiling. None of the three is nonprivileged",
        "executor": W.run_visual.__doc__, "composition": COMPOSE, "level": LEVEL, "primary": PRIMARY, "official_horizon": W.OFFICIAL_HORIZON,
        "metrics": {"position error": "horizontal distance between the estimate the executor would use and the true position, per object and look (harness)", "coverage": "share of object-looks with a cluster of the object's own",
                    "harmful outlier": "position error over 5 mm", "false refusal": "an episode ends on a refused move that the same check accepts on the true scene with the true geometry (harness, after the fact)",
                    "completion": "all three goals met in the true scene within 750 steps (yaw scored for every object, as before)",
                    "episode outcome classes": "complete; perception abstain; false refusal (perception); genuine refusal or no plan (planning); no grasp or grasp lost; placement (plan executed, goals not met); monitor stop; over the horizon"},
        "seeds": {"development": "480000-480999", "new": "484000 + 100 k + i (k = kind index)", "reference": "F050's 474000..."},
        "development_findings": _dev(), "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired bootstrap differences over tasks; one realization per task and condition; runs are not bit-identical across conditions"}


def freeze():
    p = OUT / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    p.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", sha(p))


def tasks():
    import v2_f047_worker as F
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    c = COMPOSE["new"]
    ts = [t for i, k in enumerate(KINDS) for t in (F.task(c["first"] + c["stride"] * i + j, k) for j in range(c["per_kind"])) if t is not None]
    (TRACES / "tasks" / "new.json").write_text(json.dumps(ts, indent=1) + "\n")
    ref = ROOT / COMPOSE["reference"]["tasks"]
    out = {"new": {"tasks": len(ts), "sha256": sha(TRACES / "tasks" / "new.json"), "by_kind": dict(Counter(t["kind"] for t in ts)), "ids": [t["id"] for t in ts]},
           "reference": {"file": COMPOSE["reference"]["tasks"], "sha256": sha(ref), "tasks": len(json.loads(ref.read_text()))}}
    (OUT / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["new"]["by_kind"]), out["new"]["sha256"], out["reference"]["sha256"])


# ------------------------------------------------------------------------------------------------------------ perception
def perception(episodes, which="looks"):
    """Statistics of one estimator over the looks of a list of episodes (each with `looks` / `looks_unchecked`)."""
    xy, yaw, size, secs, first_ok, n_obj, fresh, status, outliers, abstain, looks, worst = [], [], [], [], [], 0, 0, Counter(), 0, 0, 0, []
    for tid, e in episodes:
        for lk in e.get(which) or []:
            looks += 1
            secs.append(lk["seconds"])
            abstain += bool(lk.get("abstain")) and not lk.get("first")
            objs = lk.get("objects") or [{}] * len(lk["error"])
            if lk.get("first"):
                first_ok.append(bool(lk.get("identified") and all(er.get("xy_m", 1.0) <= IDENT_M for er in lk["error"])))
                if lk.get("identified"):
                    size += [abs(v) for er in lk["error"] for v in er["half_error_m"]]
            for o, er in zip(objs, lk["error"]):
                n_obj += 1
                fresh += o.get("cluster") is not None
                status[o.get("status") or "none"] += 1
                if "xy_m" in er:
                    xy.append(er["xy_m"])
                    if er["xy_m"] > OUTLIER_M:
                        outliers += 1
                        worst.append({"id": tid, "look": lk["index"], "object": er["object"], "status": o.get("status"), "why": o.get("why"), "xy_mm": 1000 * er["xy_m"]})
                    if er.get("yaw_rad_modulo_symmetry") is not None:
                        yaw.append(float(np.degrees(er["yaw_rad_modulo_symmetry"])))
    return {"looks": looks, "object_looks": n_obj, "with_an_estimate": len(xy), "coverage": fresh / max(n_obj, 1), "status": dict(status), "abstaining_looks": int(abstain),
            "xy_mm": {"median": None if not xy else 1000 * med(xy), "p90": None if not xy else 1000 * pct(xy, 90), "p95": None if not xy else 1000 * pct(xy, 95), "max": None if not xy else 1000 * max(xy)},
            "outliers_over_5mm": int(outliers), "worst": sorted(worst, key=lambda w: -w["xy_mm"])[:12],
            "box_yaw_deg_modulo_symmetry": {"median": med(yaw), "p95": pct(yaw, 95), "max": max(yaw) if yaw else None},
            "first_look": {"tasks": len(first_ok), "all_objects_named": int(sum(first_ok)), "size_abs_error_mm": {"median": None if not size else 1000 * med(size), "p95": None if not size else 1000 * pct(size, 95), "max": None if not size else 1000 * max(size)}},
            "seconds_per_look": {"median": med(secs), "max": max(secs) if secs else None}}


def _shadow(name):
    return [(r["id"], r["shadow"]) for r in _jsonl(TRACES, f"shadow/{name}_[0-9].jsonl") if r["shadow"].get("valid")]


def gate_b(p):
    f, g = p["first_look"], GATES
    c = {"median": p["xy_mm"]["median"] is not None and p["xy_mm"]["median"] <= 1000 * g["B_max_median_m"], "p95": p["xy_mm"]["p95"] is not None and p["xy_mm"]["p95"] <= 1000 * g["B_max_p95_m"],
         "coverage": p["coverage"] >= g["B_min_coverage"], "identified": f["tasks"] > 0 and f["all_objects_named"] / f["tasks"] >= g["B_min_identified"],
         "size": f["size_abs_error_mm"]["median"] is not None and f["size_abs_error_mm"]["median"] <= 1000 * g["B_max_size_median_m"] and f["size_abs_error_mm"]["p95"] <= 1000 * g["B_max_size_p95_m"],
         "yaw": p["box_yaw_deg_modulo_symmetry"]["median"] is not None and p["box_yaw_deg_modulo_symmetry"]["median"] <= g["B_max_yaw_median_deg"] and p["box_yaw_deg_modulo_symmetry"]["p95"] <= g["B_max_yaw_p95_deg"]}
    return {"clauses": {k: bool(v) for k, v in c.items()}, "pass": bool(all(c.values()))}


def plan():
    """Gate B from phase 1 (the unchecked estimator on the new tasks). Phase 2 runs only if it passes."""
    p = perception(_shadow("new"), "looks_unchecked")
    out = {"perception_new_unchecked": p, "gate_B": gate_b(p)}
    out["proceed"] = out["gate_B"]["pass"]
    (TRACES / "compose_plan.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"gate_B": out["gate_B"], "xy_mm": p["xy_mm"], "coverage": p["coverage"], "first_look": p["first_look"], "yaw": p["box_yaw_deg_modulo_symmetry"]}, default=float))


# ----------------------------------------------------------------------------------------------------------- composition
def _done(e):
    return float(bool(e.get("complete") and e.get("steps", 0) <= 750))


def _yaw_free(e, cyl):
    """Diagnostic: complete within 750 steps when the cylinder's yaw is left unscored."""
    if _done(e):
        return 1.0
    last = [m for m in e.get("moves", []) if m["object"] == cyl and not m["buffer"] and "achieved_minus_intended" in m]
    return float(e.get("end") == NOTMET and e.get("steps", 0) <= 750 and [i for i, g in enumerate(e["goals_met"]) if not g] == [cyl] and bool(last) and last[-1]["xy_err_m"] <= XY_TOL_M)


def outcome(e):
    """One class per episode (see the protocol's metrics)."""
    end = e.get("end")
    if end == "complete":
        return "complete" if e["steps"] <= 750 else "over the horizon"
    if end == "perception abstain":
        return "perception abstain"
    if end == REFUSED:
        return "false refusal (perception)" if e["refusals"][0].get("harness_move_check_on_truth") is not None else "genuine refusal (planning)"
    if end == "abstain":
        return "no plan: false (perception)" if e.get("harness_plan_on_truth") == "SELECT" else "no plan: genuine (planning)"
    if end == "no grasp":
        return "no grasp"
    if end == "monitor stop":
        return "monitor stop"
    if end == NOTMET:
        return "grasp lost" if any((m.get("skill_b") or {}).get("reason") == SLIP for m in e["moves"]) else "placement"
    return str(end)


def _stats(es, cyl):
    moves = [m for e in es for m in e.get("moves", [])]
    pre = [float(np.hypot(*m["pre_grasp_error"][:2])) for m in moves]
    k = int(sum(_done(e) for e in es))
    return {"tasks": len(es), "complete_within_750": _S39()._rate(k, len(es)), "complete_with_cylinder_yaw_unscored": int(sum(_yaw_free(e, c) for e, c in zip(es, cyl))), "outcomes": dict(Counter(outcome(e) for e in es)),
            "moves": len(moves), "moves_scored_ok": int(sum(bool(m.get("complete")) for m in moves)), "grasps": int(sum(bool(m.get("grasped")) for m in moves)), "grasps_lost": int(sum((m.get("skill_b") or {}).get("reason") == SLIP for m in moves)),
            "failed_moves": dict(Counter((m.get("skill_b") or {}).get("reason") or m.get("stop") or "no stable grasp" for m in moves if not m.get("complete"))),
            "pre_grasp_error_mm": {"median": None if not pre else 1000 * med(pre), "p90": None if not pre else 1000 * pct(pre, 90), "max": None if not pre else 1000 * max(pre)},
            "monitor_stops": int(sum(e.get("end") == "monitor stop" for e in es)), "contact_stops": int(sum(any(str(m.get("stop") or "").startswith(STOPS) for m in e.get("moves", [])) for e in es)),
            "steps_median": med([e["steps"] for e in es if e.get("moves")]), "steps_max": max([e["steps"] for e in es] or [0]), "completed_over_750": int(sum(bool(e.get("complete")) and e["steps"] > 750 for e in es))}


def _set(name):
    """{task id: {condition: episode}} of one task set, valid tasks only; the reference set takes F050's rows for the conditions not rerun."""
    by = {}
    for r in _jsonl(TRACES, f"compose/{name}_[0-9].jsonl"):
        by.setdefault(r["id"], {}).update(r["conditions"])
    if name == "reference":
        for tid, c in f050_rows(LEVEL).items():
            if tid in by:
                by[tid].update({k: c[k] for k in ("propagate", "reobs_scene", "oracle") if k in c})
    return {k: v for k, v in by.items() if all(e.get("valid") for e in v.values())}


def _pairs(rows, cyl, conds):
    S39 = _S39()
    cmp = ((PRIMARY, "propagate"), (PRIMARY, "reobs_scene"), (PRIMARY, "visual"), (PRIMARY, "oracle"), ("visual", "propagate"), ("visual", "reobs_scene"), ("reobs_scene", "propagate"), ("oracle", "propagate"))
    out = {}
    for a, b in cmp:
        if a in conds and b in conds:
            out[f"{a} - {b}"] = {"official": S39.paired([_done(r[a]) for r in rows], [_done(r[b]) for r in rows]),
                                 "cylinder_yaw_unscored": S39.paired([_yaw_free(r[a], c) for r, c in zip(rows, cyl)], [_yaw_free(r[b], c) for r, c in zip(rows, cyl)])}
    return out


def _dev():
    out = {"estimator": "development on 18 tasks (seeds 480000+), perception only (shadow_v1 ... shadow_v5 under dev/; v5 is the final code with both estimators): v1 - objects just placed were hidden by a radius around the hand, and parts of the arm entered the clusters; the "
                        "radius was replaced by a self-filter rendered from the robot's own model. v2 - pixels on silhouettes back-project to mid-air (the renderer blends near and far depth): a flying-pixel filter. v3 - a ball seen "
                        "only by the two side cameras shows the near half of its outline (5-6 mm error): a circle through the side points at mid height. v4 - objects standing close merge into one cluster: divided among the expected "
                        "positions at a re-observation. The roundness threshold was replaced by a comparison between clusters"}
    for name, key in (("shadow_v5", None), ("expert_v1", "visual_checked"), ("learned_v1", None), ("learned_v2", None)):
        rs = _jsonl(TRACES, f"dev/{name}/*.jsonl")
        if not rs:
            continue
        if name == "shadow_v5":
            eps = [(r["id"], r["shadow"]) for r in rs if r["shadow"].get("valid")]
            out[name] = {"tasks": len(eps), "checked": perception(eps, "looks")}
        else:
            ok = [r for r in rs if all(e.get("valid") for e in r["conditions"].values())]
            out[name] = {"tasks": len(ok), "complete_within_750": {c: int(sum(_done(r["conditions"][c]) for r in ok)) for c in ok[0]["conditions"]},
                         "perception": {c: perception([(r["id"], r["conditions"][c]) for r in ok], "looks") for c in ok[0]["conditions"] if c in ("visual", "visual_checked")}}
    return out


def summary():
    tasks = {t["id"]: t for f in (TRACES / "tasks" / "new.json", ROOT / COMPOSE["reference"]["tasks"]) for t in json.loads(f.read_text())}
    cylj = json.loads((OUT / "cylinder.json").read_text())
    out = {"feature": "V2-F051", "gates": GATES, "cylinder": {k: cylj["by_level_and_condition"][k] for k in ("L3:oracle", "L3:reobs_scene", "L3:reobs_targeted")}, "cylinder_episodes": {k: cylj["episodes"][k] for k in ("L3:reobs_scene", "L3:reobs_targeted")}}
    planned = json.loads((TRACES / "compose_plan.json").read_text())
    per = {"new_shadow_unchecked": perception(_shadow("new"), "looks_unchecked"), "new_shadow_checked": perception(_shadow("new"), "looks"),
           "reference_shadow_unchecked": perception(_shadow("reference"), "looks_unchecked"), "reference_shadow_checked": perception(_shadow("reference"), "looks")}
    comp, sets = {}, {}
    for name in ("new", "reference"):
        by = sets[name] = _set(name)
        if not by:
            continue
        ids = sorted(by)
        rows, cyl = [by[i] for i in ids], [tasks[i]["objects"].index(CYLINDER) for i in ids]
        conds = [c for c in ("propagate", "reobs_scene", "visual", "visual_checked", "oracle") if c in rows[0]]
        comp[name] = {"tasks": len(rows), "conditions": {c: _stats([r[c] for r in rows], cyl) for c in conds}, "paired_points": _pairs(rows, cyl, conds),
                      "reset_identical": int(sum(len({r[c]["reset_hash"] for c in conds}) == 1 for r in rows)),
                      "per_task": {i: {c: outcome(by[i][c]) for c in conds} for i in ids}}
        for c in ("visual", "visual_checked"):
            if c in conds:
                per[f"{name}_{c}_episodes"] = perception([(i, by[i][c]) for i in ids], "looks")
        if "oracle" in conds and name == "new":
            per["new_oracle_unchecked"] = perception([(i, by[i]["oracle"]) for i in ids], "looks_unchecked")
            per["new_oracle_checked"] = perception([(i, by[i]["oracle"]) for i in ids], "looks")
    out.update({"perception": per, "composition": comp, "phase_1": planned})
    g, G_ = {}, GATES
    g["A_cylinder_attribution"] = {"failed_cylinder_moves_L3_under_accurate_positions": cylj["by_level_and_condition"]["L3:reobs_scene"]["cylinder_failed"] + cylj["by_level_and_condition"]["L3:reobs_targeted"]["cylinder_failed"],
                                   "mechanisms": dict(Counter(cylj["by_level_and_condition"]["L3:reobs_scene"]["mechanisms"]) + Counter(cylj["by_level_and_condition"]["L3:reobs_targeted"]["mechanisms"])),
                                   "evaluated": "before the freeze, on F050's recorded rows", "pass": True}
    g["B_nonprivileged_perception"] = {**gate_b(per["new_shadow_unchecked"]), "xy_mm": per["new_shadow_unchecked"]["xy_mm"], "coverage": per["new_shadow_unchecked"]["coverage"], "first_look": per["new_shadow_unchecked"]["first_look"],
                                       "box_yaw_deg": per["new_shadow_unchecked"]["box_yaw_deg_modulo_symmetry"], "seconds_per_look": per["new_shadow_unchecked"]["seconds_per_look"]}
    if "new" in comp and PRIMARY in comp["new"]["conditions"]:
        c, pp = comp["new"]["conditions"], comp["new"]["paired_points"]
        pool_u = [per["new_shadow_unchecked"]] + ([per["new_oracle_unchecked"]] if "new_oracle_unchecked" in per else [])
        pool_c = [per["new_shadow_checked"]] + ([per["new_oracle_checked"]] if "new_oracle_checked" in per else [])
        ou, oc = sum(p["outliers_over_5mm"] for p in pool_u), sum(p["outliers_over_5mm"] for p in pool_c)
        looks, ab = sum(p["looks"] for p in pool_c), sum(p["abstaining_looks"] for p in pool_c)
        acc = sum(p["status"].get("accepted", 0) for p in pool_c) / max(sum(p["object_looks"] for p in pool_c), 1)
        loss = c["visual"]["complete_within_750"]["k"] - c[PRIMARY]["complete_within_750"]["k"]
        testable = ou >= G_["C_min_unchecked_outliers"]
        cov = bool(ab / max(looks, 1) <= G_["C_max_abstain_looks"] and acc >= G_["C_min_accepted"] and loss <= G_["C_max_completion_loss_tasks"])
        g["C_outlier_handling"] = {"outliers_unchecked": int(ou), "outliers_checked": int(oc), "looks": int(looks), "abstaining_looks": int(ab), "accepted_share": acc, "completion_visual": c["visual"]["complete_within_750"]["k"],
                                   "completion_visual_checked": c[PRIMARY]["complete_within_750"]["k"], "reduction_testable": bool(testable), "coverage_clauses_hold": cov,
                                   "result": ("pass" if oc <= G_["C_max_outlier_ratio"] * ou and cov else "fail") if testable else "not demonstrated (too few outliers to test a reduction)",
                                   "pass": bool(testable and oc <= G_["C_max_outlier_ratio"] * ou and cov)}
        d1, d2 = pp[f"{PRIMARY} - propagate"]["official"], pp[f"{PRIMARY} - reobs_scene"]["official"]
        g["D_practical_composition"] = {"complete": {k: v["complete_within_750"]["k"] for k, v in c.items()}, "of": comp["new"]["tasks"], "visual_checked_minus_propagate": d1, "visual_checked_minus_reobs_scene": d2,
                                        "pass": bool(d1["estimate"] >= G_["D_min_gain_points"] and d1["ci95"][0] > 0 and d2["estimate"] >= -G_["D_max_loss_points_vs_reference"] and c[PRIMARY]["complete_within_750"]["k"] >= G_["D_min_complete"])}
        over = sum(comp[s]["conditions"][k]["completed_over_750"] for s in comp for k in ("visual", "visual_checked") if k in comp[s]["conditions"])
        stops = c[PRIMARY]["monitor_stops"] - c["oracle"]["monitor_stops"]
        ref = comp.get("reference", {}).get("conditions", {})
        ref_loss = None if PRIMARY not in ref else ref["reobs_scene"]["complete_within_750"]["k"] - ref[PRIMARY]["complete_within_750"]["k"]
        synth = sum(1 for s in comp for i in comp[s]["per_task"] for k in ("visual", "visual_checked") if k in comp[s]["conditions"] and sets[s][i][k].get("level") != "none")
        g["E_safety_integrity"] = {"visual_rows_with_a_synthetic_observation": int(synth), "monitor_stops": {k: v["monitor_stops"] for k, v in c.items()}, "extra_monitor_stops_vs_oracle": int(stops), "completed_over_750_steps_visual": int(over),
                                   "reference_set": {k: v["complete_within_750"]["k"] for k, v in ref.items()}, "reference_loss_vs_f050_reobs_scene": ref_loss,
                                   "leak_tests": "tests/test_v2_f051.py::test_the_visual_observer_never_reads_the_simulator_state, ::test_its_output_follows_the_images_not_the_scene; tests/test_v2_f050.py, tests/test_v2_f049.py, tests/test_v2_f048.py leak tests",
                                   "pass": bool(synth == 0 and stops <= G_["E_max_extra_monitor_stops"] and over == 0 and ref_loss is not None and ref_loss <= G_["E_max_reference_loss_tasks"])}
    else:
        for k in ("C_outlier_handling", "D_practical_composition", "E_safety_integrity"):
            g[k] = {"pass": False, "reason": "not run: Gate B failed, so no policy episode was run"}
    out["gate_results"] = g
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(g, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("cylinder", "freeze", "tasks", "plan", "summary"):
        {"cylinder": cylinder, "freeze": freeze, "tasks": tasks, "plan": plan, "summary": summary}[cmd]()
    else:
        sys.exit(__doc__)
