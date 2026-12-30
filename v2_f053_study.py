#!/usr/bin/env python3
"""V2-F053 study side: calibration correction and perception-aware clearance. (V1 has unrelated files named f053*;
this milestone is v2_f053_*.)

  python v2_f053_study.py freeze | tasks | plan | summary
  python v2_f053_study.py table '<glob of shadow rows>'      perception and calibration statistics per observer"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f052_study as S52  # noqa: E402

OUT = ROOT / "docs" / "v2_f053"
TRACES = ROOT / "traces" / "v2" / "f053"
_jsonl, med, pct, perception, sha = S52._jsonl, S52.med, S52.pct, S52.perception, S52.sha


def calibration(looks_by_episode):
    """Residual calibration error after correction (mm, horizontal, mean over the counter per camera and look)."""
    fixed, hand = [], []
    for _, ls in looks_by_episode:
        for lk in ls:
            r = lk.get("calibration_residual_mm") or []
            info = lk.get("corrections") or []
            for x, i in zip(r, info):
                if x is not None:
                    (fixed if i.get("fixed_camera") else hand).append(x)
    f = lambda v: {"n": len(v), "median": med(v), "p90": pct(v, 90), "max": max(v) if v else None}     # noqa: E731
    return {"fixed_cameras": f(fixed), "hand_camera": f(hand)}


def table(rows, key="shadow"):
    eps = [(r["id"], r[key]) for r in rows if r[key].get("valid")]
    out = {}
    for s in (eps[0][1]["looks"] if eps else {}):
        lb = [(i, e["looks"][s]) for i, e in eps]
        out[s] = {**perception(lb), "calibration_residual_mm": calibration(lb)}
    return out


# ------------------------------------------------------------------------------------------------------------ protocol
KINDS = ["swap", "cycle", "crowded"]
NEW = {"first": 504000, "per_kind": 10}
PHASE_1 = ["f052@clean", "calib@clean", "f052@nominal", "calib@nominal", "f052@severe", "calib@severe"]
PHASE_2 = ["oracle@clean", "combined@clean", "f052@nominal", "calib@nominal", "margin@nominal", "reobs@nominal", "combined@nominal", "f052@severe", "calib@severe", "reobs@severe", "combined@severe"]
LEVELS = ["nominal", "severe"]
PRIMARY = "combined"
GATES = {
    "A_min_residual_reduction": 0.25, "A_min_error_reduction_severe": 0.10, "A_max_error_increase_nominal": 0.10, "A_max_usable_loss": 0.03,
    "A": "calibration, phase 1 (perception only), NEW tasks, the calibrated observer against F052's on the same perturbed scenes. (1) Calibration accuracy: the median residual (how far a camera's corrected points lie from the truth, "
         "horizontally, per look) is at least 25% lower for the fixed cameras and for the hand camera, at the nominal and at the severe level. (2) Object position error of the estimates returned: at the severe level the median is at "
         "least 10% lower and the per-task mean is lower with the paired 95% interval below 0; at the nominal level the median is not more than 10% higher. (3) The usable share (estimates within 5 mm over all object-looks) is not "
         "more than 0.03 below F052's at the clean, the nominal or the severe level. Time per look is reported",
    "B": "clearance, phase 2, move decisions of the policy episodes at the nominal and severe levels pooled, `reobs` (F052's observer with the overview look) against `f052`: fewer wrong decisions in total (false refusals: refused "
         "although the nominal check passes on the true scene; unsafe accepts: accepted although the chosen hand axes have a negative clearance margin on the true scene), and not more unsafe accepts; no monitor stop on the way to an "
         "overview. `margin` (conservative clearance) is reported: it is expected to trade false refusals for unsafe accepts",
    "B_max_overview_monitor_stops": 0,
    "C_min_gain_points": 10.0, "C_max_loss_points": 5.0,
    "C": "composition, NEW tasks, official success within 750 steps, `combined` (the calibrated observer with the overview look) against `f052`: at least 10 points more tasks completed at the nominal or at the severe level with the "
         "paired 95% interval above 0 there, and not more than 5 points fewer at the other level. `calib` and `reobs` alone are reported against `f052` at both levels",
    "D_max_extra_abstentions": 2, "D_max_overview_steps_per_episode": 40.0, "D_max_time_ratio": 2.0,
    "D": "coverage and overhead, `combined` against `f052` at each level: at most 2 more episodes ending in a perception abstention; overview steps at most 40 per episode on average (they are charged to the 750 steps); no "
         "completed episode over 750 steps; median computation time per look at most twice F052's",
    "E_max_extra_monitor_stops": 2, "E_max_clean_loss_tasks": 2,
    "E": "safety and regression: leak tests pass; collision and clearance constants, command limits and step budgets unchanged; `combined` has at most 2 more monitor-stop episodes than `f052` at each level; on clean observations "
         "`combined` completes at most 2 tasks fewer than the oracle; V2 tests pass; earlier checkpoint and evidence hashes unchanged"}
REFUSED, NOTMET = S52.REFUSED, S52.NOTMET
outcome, _done = S52.outcome, S52._done


def _S39():
    import v2_f039_study as S39
    return S39


def refusals_f052():
    """F052's four episodes classed 'false refusal / no plan (perception)' at the nominal level, from its recorded rows."""
    ids = {"new_crowded_494209", "new_cycle_494101", "new_cycle_494102", "new_cycle_494103"}
    out = []
    for r in _jsonl(ROOT / "traces" / "v2" / "f052", "compose/new_[0-9].jsonl"):
        if r["id"] not in ids:
            continue
        e = r["conditions"]["robust@nominal"]
        lk = e["looks"]["robust@nominal"][-1]
        err = [1000 * x["xy_m"] for x in lk["error"]]
        chk = e["refusals"][0]["checks"] if e["refusals"] else None
        what = ("identity: two objects named as each other at the first look" if max(err) > 20 else "minimum carry distance (8 cm), not a clearance" if chk and chk["transport"] else "clearance (grasp)" if chk and chk["grasp_clearance"] else "clearance (placement)")
        out.append({"id": r["id"], "end": e["end"], "after_moves": len(e["moves"]), "position_error_mm": err, "footprint_error_mm": [[1000 * v for v in x.get("half_error_m", [])[:2]] for x in lk["error"]], "checks": chk, "what": what})
    return out


def _dev():
    out = {"calibration": "development on 12 tasks (seeds 500000+), perception only. s1: sub-pixel registration and range correction lowered the fixed cameras' residual; shifting the hand camera onto the fixed cameras by objects "
                          "both see whole made estimates WORSE (also on clean views). s2: the reverse direction did not help either; both alignments were dropped. A depth-dependent registration (rotation plus translation from "
                          "the robot's near and far halves) amplified noise and was dropped. s3: the hand camera's sideways translation from its own fingers; the frozen design",
           "f052_refusals": refusals_f052()}
    rows = _jsonl(TRACES, "dev/s3/*.jsonl")
    if rows:
        out["s3"] = {k: {x: v[x] for x in ("usable", "first_look", "xy_mm", "outliers_over_5mm", "calibration_residual_mm", "seconds_per_look")} for k, v in table(rows).items()}
    for name in ("c1", "c2"):
        rs = [r for r in _jsonl(TRACES, f"dev/{name}/*.jsonl") if all(e.get("valid") for e in r["conditions"].values())]
        if rs:
            out[name] = {"tasks": len(rs), "complete_within_750": {c: int(sum(_done(r["conditions"][c]) for r in rs)) for c in rs[0]["conditions"]},
                         "note": "c1: the overview move stopped at its first step in 3 episodes because the monitor's reference pose was that of the PREVIOUS move's object before it was carried; the reference is now set to the "
                                 "current scene before the move (as at the start of every skill), and the hand rises before it travels" if name == "c1" else None}
    return out


def protocol():
    import v2_f053_observer as C
    import v2_f053_worker as W
    return {"feature": "V2-F053", "naming": "V1 has unrelated files f053*; this milestone is v2_f053_* and docs/v2_f053",
            "question": "can better calibration and uncertainty-triggered observation improve frozen-skill composition when geometric clearance is comparable to perception error",
            "setup": "F052's executor, perturbations and robust observer (the unchanged baseline; its files are not modified), F047's nominal planner, F046's simulator on F045's counter setup; frozen joint_s1000; nothing is trained",
            "variants": W.__doc__.split("A condition is")[1].split("Ground truth is read")[0].strip(), "calibration": C.__doc__,
            "parameters": {"u_m": [W.U_MIN_M, W.U_DEFAULT_M, W.U_MAX_M], "overview": {"height_m": W.OVERVIEW_HEIGHT_M, "xy": W.OVERVIEW_XY, "max_steps": W.OVERVIEW_MAX_STEPS, "tolerance_m": W.OVERVIEW_TOL_M, "per_episode": W.MAX_OVERVIEWS},
                           "registration": [C.REG_MAX_PX, C.REG_MIN_PIXELS], "near_translation": [C.NEAR_MAX_M, C.NEAR_MATCH_M, C.NEAR_MAX_PIXELS, C.NEAR_MIN_GAIN]},
            "unchanged": "clearance constants (finger reach, hand half-width, body gap), the nominal move check, the monitor, the 3 cm command range, the 750-step criterion, cylinder yaw handling. The overview move uses the harness's "
                         "existing pose tracker under the monitor; its steps are charged to the episode",
            "perturbation_levels": {k: S52.MIX[k] for k in LEVELS}, "tasks": NEW, "phase_1": PHASE_1, "phase_2": PHASE_2, "phase_2_is_not_gated": "the clearance comparison does not depend on Gate A, so phase 2 runs whatever phase 1 shows",
            "primary": PRIMARY, "metrics": {"calibration residual": W.residual.__doc__, "slack": W.margin.__doc__, "false refusal": "a refused move for which the nominal check finds a candidate on the true scene with the true geometry",
                                            "unsafe accept": "an accepted move whose chosen hand axes have a negative clearance margin on the true scene (the clearance model, not a contact)", "usable": "an estimate within 5 mm; looks after a first-look abstention count as not usable"},
            "seeds": {"development": "500000-500999", "new": NEW["first"]}, "development_findings": _dev(), "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired bootstrap differences over tasks; one realization per task and condition"}


def freeze():
    p = OUT / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", sha(p))


def tasks():
    import v2_f047_worker as F
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    ts = [t for i, k in enumerate(KINDS) for t in (F.task(NEW["first"] + 100 * i + j, k) for j in range(NEW["per_kind"])) if t is not None]
    f = TRACES / "tasks" / "new.json"
    f.write_text(json.dumps(ts, indent=1) + "\n")
    out = {"new": {"tasks": len(ts), "sha256": sha(f), "ids": [t["id"] for t in ts]}}
    (OUT / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["new"]["tasks"], out["new"]["sha256"])


# -------------------------------------------------------------------------------------------------------------- analysis
def _mean_error(ls):
    v = [er["xy_m"] for lk in ls for er in lk["error"] if "xy_m" in er]
    return float(np.mean(v)) if v else None


def gate_a(rows, tab):
    g, cl, detail = GATES, {}, {}
    for lv in LEVELS:
        a, b = tab[f"f052@{lv}"], tab[f"calib@{lv}"]
        for grp in ("fixed_cameras", "hand_camera"):
            red = 1 - b["calibration_residual_mm"][grp]["median"] / a["calibration_residual_mm"][grp]["median"]
            detail[f"residual_reduction_{grp}_{lv}"] = red
            cl[f"residual_{grp}_{lv}"] = red >= g["A_min_residual_reduction"]
        detail[f"median_error_change_{lv}"] = b["xy_mm"]["median"] / a["xy_mm"]["median"] - 1
    pairs = [(_mean_error(r["shadow"]["looks"]["calib@severe"]), _mean_error(r["shadow"]["looks"]["f052@severe"])) for r in rows]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    d = _S39().paired([x * 10 for x, _ in pairs], [y * 10 for _, y in pairs])          # paired() multiplies by 100: metres x 10 gives millimetres
    detail["paired_mean_error_difference_severe_mm"] = d
    cl["error_severe"] = detail["median_error_change_severe"] <= -g["A_min_error_reduction_severe"] and d["ci95"][1] < 0
    cl["error_nominal"] = detail["median_error_change_nominal"] <= g["A_max_error_increase_nominal"]
    for lv in ["clean"] + LEVELS:
        detail[f"usable_{lv}"] = [tab[f"f052@{lv}"]["usable"], tab[f"calib@{lv}"]["usable"]]
        cl[f"usable_{lv}"] = tab[f"calib@{lv}"]["usable"] >= tab[f"f052@{lv}"]["usable"] - g["A_max_usable_loss"]
    return {"clauses": {k: bool(v) for k, v in cl.items()}, "pass": bool(all(cl.values())), **detail}


def _shadow():
    return [r for r in _jsonl(TRACES, "shadow/new_[0-9].jsonl") if r["shadow"].get("valid")]


def plan():
    rows = _shadow()
    tab = table(rows)
    out = {"gate_A": gate_a(rows, tab), "table": {k: {x: v[x] for x in ("usable", "first_look", "xy_mm", "calibration_residual_mm", "seconds_per_look")} for k, v in tab.items()}}
    (TRACES / "phase_1.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out["gate_A"], default=float))


def _stats(es, cond):
    moves = [m for e in es for m in e.get("moves", [])]
    dec = [d for e in es for d in e.get("decisions", []) if "accepted" in d]
    ov = [o for e in es for o in e.get("overviews", [])]
    looks = [lk for e in es for lk in e.get("looks", {}).get(cond, [])]
    pre = [float(np.hypot(*m["pre_grasp_error"][:2])) for m in moves]
    k = int(sum(_done(e) for e in es))
    near = [d for d in dec if d.get("slack_m") is not None and abs(d["slack_m"]) <= d["u_m"]]
    return {"tasks": len(es), "complete_within_750": _S39()._rate(k, len(es)), "outcomes": dict(Counter(outcome(e) for e in es)), "moves": len(moves), "moves_scored_ok": int(sum(bool(m.get("complete")) for m in moves)),
            "pre_grasp_error_mm": {"median": None if not pre else 1000 * med(pre), "p90": None if not pre else 1000 * pct(pre, 90)},
            "decisions": {"n": len(dec), "near_boundary": len(near), "false_refusals": int(sum(bool(d.get("false_refusal")) for d in dec)), "unsafe_accepts": int(sum(bool(d.get("unsafe_accept")) for d in dec)),
                          "unsafe_accept_margins_mm": sorted(round(1000 * d["harness_chosen_slack_on_truth_m"], 1) for d in dec if d.get("unsafe_accept")),
                          "near_boundary_wrong": int(sum(bool(d.get("false_refusal") or d.get("unsafe_accept")) for d in near))},
            "overviews": {"n": len(ov), "episodes": int(sum(bool(e.get("overviews")) for e in es)), "steps_total": int(sum(o["steps"] for o in ov)), "steps_per_episode": float(sum(o["steps"] for o in ov) / max(len(es), 1)),
                          "monitor_stops": int(sum(bool(o.get("stop")) for o in ov)), "decision_changed": int(sum(o.get("accepted_after") is not None and (o["slack_before_m"] >= 0) != bool(o["accepted_after"]) for o in ov)),
                          "refusal_turned_into_accept": int(sum(o.get("accepted_after") is True and o["slack_before_m"] < 0 for o in ov)), "accept_turned_into_refusal": int(sum(o.get("accepted_after") is False and o["slack_before_m"] >= 0 for o in ov))},
            "perception_abstain": int(sum(e.get("end") == "perception abstain" for e in es)), "monitor_stops": int(sum(e.get("end") == "monitor stop" for e in es)),
            "steps_median": med([e["steps"] for e in es if e.get("moves")]), "steps_max": max([e["steps"] for e in es] or [0]), "completed_over_750": int(sum(bool(e.get("complete")) and e["steps"] > 750 for e in es)),
            "seconds_per_look_median": med([lk["seconds"] for lk in looks]), "frames_per_episode_median": med([e.get("frames", {}).get(cond, 0) for e in es]),
            "perception": None if not looks else {x: perception([(i, e["looks"][cond]) for i, e in enumerate(es) if e["looks"].get(cond)])[x] for x in ("usable", "xy_mm", "outliers_over_5mm", "first_look")}}


def summary():
    S39 = _S39()
    rows = _shadow()
    tab = table(rows)
    out = {"feature": "V2-F053", "gates": GATES, "f052_refusals_reexamined": refusals_f052(), "perception": tab}
    g, G_ = {"A_calibration": gate_a(rows, tab)}, GATES
    by = {}
    for r in _jsonl(TRACES, "compose/new_[0-9].jsonl"):
        by.setdefault(r["id"], {}).update(r["conditions"])
    by = {k: v for k, v in by.items() if all(e.get("valid") for e in v.values())}
    ids = sorted(by)
    conds = [c for c in PHASE_2 if ids and c in by[ids[0]]]
    st = {c: _stats([by[i][c] for i in ids], c) for c in conds}
    cmp = [(f"{a}@{lv}", f"f052@{lv}") for lv in LEVELS for a in ("calib", "margin", "reobs", "combined")] + [("combined@clean", "oracle@clean")] + [(f"combined@{lv}", f"{a}@{lv}") for lv in LEVELS for a in ("calib", "reobs")]
    out["composition"] = {"tasks": len(ids), "conditions": st, "reset_identical": int(sum(len({by[i][c]["reset_hash"] for c in conds}) == 1 for i in ids)),
                          "paired_points": {f"{a} - {b}": S39.paired([_done(by[i][a]) for i in ids], [_done(by[i][b]) for i in ids]) for a, b in cmp if a in conds and b in conds},
                          "per_task": {i: {c: outcome(by[i][c]) for c in conds} for i in ids}}
    if conds:
        pp = out["composition"]["paired_points"]
        pool = lambda v, key: sum(st[f"{v}@{lv}"]["decisions"][key] for lv in LEVELS)     # noqa: E731
        wrong = {v: pool(v, "false_refusals") + pool(v, "unsafe_accepts") for v in ("f052", "reobs", "calib", "combined")}
        ovstops = sum(st[f"{v}@{lv}"]["overviews"]["monitor_stops"] for v in ("reobs", "combined") for lv in LEVELS)
        g["B_clearance"] = {"decisions": {v: pool(v, "n") for v in wrong}, "false_refusals": {v: pool(v, "false_refusals") for v in wrong}, "unsafe_accepts": {v: pool(v, "unsafe_accepts") for v in wrong}, "wrong_total": wrong,
                            "margin_nominal": st["margin@nominal"]["decisions"], "f052_nominal": st["f052@nominal"]["decisions"], "overview_monitor_stops": int(ovstops),
                            "overviews": {f"{v}@{lv}": st[f"{v}@{lv}"]["overviews"] for v in ("reobs", "combined") for lv in LEVELS},
                            "pass": bool(wrong["reobs"] < wrong["f052"] and pool("reobs", "unsafe_accepts") <= pool("f052", "unsafe_accepts") and ovstops <= G_["B_max_overview_monitor_stops"])}
        d = {lv: pp[f"combined@{lv} - f052@{lv}"] for lv in LEVELS}
        win = [lv for lv in LEVELS if d[lv]["estimate"] >= G_["C_min_gain_points"] and d[lv]["ci95"][0] > 0]
        g["C_composition"] = {"complete": {c: st[c]["complete_within_750"]["k"] for c in conds}, "of": len(ids), "combined_minus_f052": d,
                              "pass": bool(win and all(d[lv]["estimate"] >= -G_["C_max_loss_points"] for lv in LEVELS))}
        cl = {}
        for lv in LEVELS:
            a, b = st[f"f052@{lv}"], st[f"combined@{lv}"]
            cl[f"abstentions_{lv}"] = b["perception_abstain"] <= a["perception_abstain"] + G_["D_max_extra_abstentions"]
            cl[f"overview_steps_{lv}"] = b["overviews"]["steps_per_episode"] <= G_["D_max_overview_steps_per_episode"]
            cl[f"time_{lv}"] = b["seconds_per_look_median"] <= G_["D_max_time_ratio"] * a["seconds_per_look_median"]
        cl["horizon"] = sum(st[c]["completed_over_750"] for c in conds if not c.startswith(("f052", "oracle"))) == 0
        g["D_coverage_overhead"] = {"clauses": {k: bool(v) for k, v in cl.items()}, "pass": bool(all(cl.values())), "perception_abstain": {c: st[c]["perception_abstain"] for c in conds if not c.startswith("oracle")},
                                    "overview_steps_per_episode": {c: st[c]["overviews"]["steps_per_episode"] for c in conds if c.startswith(("reobs", "combined"))}, "seconds_per_look_median": {c: st[c]["seconds_per_look_median"] for c in conds if not c.startswith("oracle")},
                                    "completed_over_750": {c: st[c]["completed_over_750"] for c in conds}}
        stops = {lv: st[f"combined@{lv}"]["monitor_stops"] - st[f"f052@{lv}"]["monitor_stops"] for lv in LEVELS}
        loss = st["oracle@clean"]["complete_within_750"]["k"] - st["combined@clean"]["complete_within_750"]["k"]
        g["E_safety_regression"] = {"monitor_stops": {c: st[c]["monitor_stops"] for c in conds}, "extra_monitor_stops_combined": stops, "clean": {"oracle": st["oracle@clean"]["complete_within_750"]["k"], "combined": st["combined@clean"]["complete_within_750"]["k"]},
                                    "leak_tests": "tests/test_v2_f053.py::test_the_calibrated_observer_reads_only_the_camera; tests/test_v2_f052.py, tests/test_v2_f051.py leak tests",
                                    "pass": bool(all(v <= G_["E_max_extra_monitor_stops"] for v in stops.values()) and loss <= G_["E_max_clean_loss_tasks"])}
    out["gate_results"] = g
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(g, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("freeze", "tasks", "plan", "summary"):
        {"freeze": freeze, "tasks": tasks, "plan": plan, "summary": summary}[cmd]()
    elif cmd == "table":
        for s, p in table(_jsonl(ROOT, sys.argv[2])).items():
            c = p["calibration_residual_mm"]
            print(f"{s:16s} looks {p['looks']:3d} usable {p['usable']:.3f} first ok/abst/wrong {p['first_look']['all_objects_named']}/{p['first_look']['abstained']}/{p['first_look']['named_wrong']} of {p['first_look']['tasks']}"
                  f" xy med {p['xy_mm']['median'] or -1:5.2f} p95 {p['xy_mm']['p95'] or -1:6.2f} out {p['outliers_over_5mm']:3d} | residual fixed med {c['fixed_cameras']['median'] or -1:.2f} p90 {c['fixed_cameras']['p90'] or -1:.2f}"
                  f" hand med {c['hand_camera']['median'] or -1:.2f} p90 {c['hand_camera']['p90'] or -1:.2f} | t {p['seconds_per_look']['median']:.2f} {dict(p['status'])}")
    else:
        sys.exit(__doc__)
