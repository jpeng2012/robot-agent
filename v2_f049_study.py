#!/usr/bin/env python3
"""V2-F049 study side: protocol, task lists, the composition plan and summary. (V1 has unrelated files f049*.)

  python v2_f049_study.py freeze | tasks | plan | summary"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f039_study as S39  # noqa: E402

DOCS, TRACES = ROOT / "docs" / "v2_f049", ROOT / "traces" / "v2" / "f049"
OBJECTS, KINDS, LEVELS = ["cookie_dough", "ice_cube_m", "ice_cube_l"], ["swap", "cycle", "crowded"], ["L1", "L2", "L3"]
SITES, MODES = ["pre", "hand_xy", "hand_z", "target"], ["f048", "propagate", "grasp", "reobs"]
ATOMIC = {"first": 462000, "stride": 100, "per_object": 14, "conditions": ["exact", "reobs:L0"] + [f"{c}:{lv}" for lv in LEVELS for c in SITES + MODES]}
COMPOSE = {"first": 464000, "stride": 100, "per_kind": 10,
           "conditions": {"L0": ["f048", "reobs", "reobs_verify"], "L1": ["f048", "propagate", "reobs"], "L2": ["f048", "propagate", "oracle", "reobs", "reobs_verify"], "L3": ["f048", "propagate", "oracle", "reobs", "reobs_verify"]},
           "if_oracle_gives_little": {"L0": ["f048", "propagate"], "L1": ["f048", "propagate"], "L2": ["f048", "propagate", "oracle"], "L3": ["f048", "propagate", "oracle"]}}
GATES = {
    "A_min_error_ratio": 1.5,
    "A": "error attribution, single moves at L3, object-state sites (pre-grasp pose, held-object position and yaw, held-object height): the site with the largest median placement error is established as dominant if its median is at least "
         "1.5 times the next site's, or its success rate is lower than the next site's with the paired 95% interval above 0. The target site is reported as a reference (a target error passes straight through)",
    "B_min_error_reduction": 0.30,
    "B": "post-grasp correction, single moves at L3, reobs against propagate on the same scenes: the mean placement error is lower with the paired 95% interval below 0 and the median is at least 30% lower, or success is higher with the "
         "paired 95% interval above 0. L1 and L2, the grasp mode and F048's mode are reported",
    "stop_oracle_points": 10.0, "stop_oracle_error_reduction": 0.25,
    "stop": "if on single moves at L3 the oracle (the `pre` site) neither succeeds at least 10 points more often than propagate nor has a median placement error at least 25% lower, the composition runs only F048's mode, propagate and "
            "the oracle, and Gates B and C are reported as not met",
    "C_min_gain_points_L3": 20.0, "C_max_loss_points_L2": 5.0,
    "C": "composition, three-object tasks within 750 steps, reobs against F048 as run (the unchanged nominal baseline): at L3 at least 20 points higher with the paired 95% interval above 0, and at L2 not more than 5 points lower. "
         "The differences from propagate, from the oracle and from reobs_verify are reported",
    "D": "observation integrity: the leak tests pass (held-object pose unchanged when the true object moves under fixed estimate, hand pose and camera points; the oracle's changes); no row of a deployable condition records the oracle "
         "mode; online verification uses the camera estimate only",
    "E_max_exact_loss_tasks": 2,
    "E": "safety and regression: monitor, command range and step budgets unchanged; at exact poses reobs completes at most 2 tasks fewer than F048's executor on the same 30 tasks; no completed episode exceeds 750 steps; V2 tests pass; "
         "earlier checkpoint and evidence hashes unchanged",
    "rule": "A, B and the stop rule are evaluated on the single-move runs before the composition is started"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


_rate, paired = S39._rate, S39.paired
med = lambda v: (float(np.median(v)) if len(v) else None)               # noqa: E731


def _jsonl(pattern):
    return [json.loads(l) for f in sorted(TRACES.glob(pattern)) for l in f.read_text().splitlines()]


def _boot(d, n=2000):
    d = np.asarray(d, float)
    r = np.random.default_rng(49)
    m = [d[r.integers(len(d), size=len(d))].mean() for _ in range(n)]
    return {"estimate": float(d.mean()), "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], "n": int(len(d))}


def _dev():
    out = {}
    pr = [r for r in _jsonl("dev/probe_*.jsonl") if r["valid"]]
    h = lambda c, k: [abs(r["conds"][c]["held"][k]) * 1000 for r in pr if "held" in r["conds"].get(c, {})]     # noqa: E731
    out["scripted probe (6 scenes per object, scripted experts)"] = {
        "valid": len(pr), "held-object error along the pads at L3, mm, median / largest": {c: [med(h(f"{c}:L3", "error_along_pads_m")), max(h(f"{c}:L3", "error_along_pads_m"))] for c in ("propagate", "grasp", "reobs", "f048")},
        "held-object error along the closing axis at L3, mm, median / largest": {c: [med(h(f"{c}:L3", "error_along_closing_m")), max(h(f"{c}:L3", "error_along_closing_m"))] for c in ("propagate", "grasp", "reobs")},
        "camera measurement at exact poses, mm, largest": max(h("reobs:L0", "error_along_pads_m")), "note": "this probe used MuJoCo's segmentation rendering and an end-choice rule; both were replaced (see below)"}
    p3 = [r for r in _jsonl("dev/probe3_*.jsonl") if r["valid"]]
    h3 = lambda c: [abs(r["conds"][c]["held"]["error_along_pads_m"]) * 1000 for r in p3 if "held" in r["conds"].get(c, {})]     # noqa: E731
    out["scripted probe of the final camera measurement (8 scenes per object)"] = {"valid": len(p3), "error along the pads, mm, median / largest": {c: [med(h3(c)), max(h3(c))] for c in ("reobs:L0", "reobs:L2", "reobs:L3")},
                                                                                   "whole length visible": {c: int(sum(bool(r["conds"][c]["held"]["camera"].get("full_extent")) for r in p3 if "held" in r["conds"].get(c, {}))) for c in ("reobs:L0", "reobs:L3")}}
    out["changes during development"] = ["MuJoCo's segmentation rendering raised an index error in the three-object scene: the object mask is now the pixels whose depth changes when the object is left out of the rendering",
                                         "silhouette pixels with mixed depths stretched the visible extent (one 9 mm error at exact poses): points are gated to the object's height and neighbourhood and the ends are the 1st and 99th percentile",
                                         "with one end hidden the first rule jumped to the nearer end (errors up to 13 mm at L3): the prior is now only moved into the interval the visible points allow",
                                         "at L3 a pre-grasp error near 2 cm made a grasp slip even with the true held-object pose (three-object check): the pre-grasp site may matter as much as the held-object one"]
    at = [r for r in _jsonl("dev/atomic_*.jsonl") if r["valid"]]
    out["learned single moves (4 scenes per object)"] = {c: {"complete": int(sum(bool(r["conds"][c].get("complete")) for r in at if c in r["conds"])), "n": int(sum(c in r["conds"] for r in at)),
                                                             "xy_err_mm_median": med([r["conds"][c]["xy_err_m"] * 1000 for r in at if r["conds"].get(c, {}).get("xy_err_m") is not None])} for c in sorted({c for r in at for c in r["conds"]})}
    for lv in ("L3", "L0"):
        out[f"learned three-object tasks, 6 development tasks, {lv}"] = {r["id"]: {c: [e.get("end"), e.get("steps"), len(e.get("corrections") or [])] for c, e in r["conditions"].items()} for r in _jsonl(f"dev/compose_{lv}.jsonl")}
    return out


def protocol():
    import v2_f049_worker as H
    return {
        "feature": "V2-F049", "naming": "V1 has unrelated files f049*; this milestone is v2_f049_* and docs/v2_f049",
        "question": "can correcting the held object's pose after the grasp recover placement accuracy and task completion under imperfect object-pose estimates, with the frozen skills",
        "setup": "F048's observer and estimated-state requests, F047's nominal planner and tasks, F046's simulator on F045's counter setup (monitor, 3 cm command range); frozen joint_s1000; nothing is trained",
        "held_object_modes": H.__doc__.split("How the held object's pose")[1].strip(),
        "correction_about_f048": "F048 did not propagate the pre-grasp estimate through the grasp: it took a fresh proxy observation of the held object at the level's noise, including height noise (F040's handoff). That mode is kept here as `f048`, "
                                 "and propagation is a separate mode",
        "observation_models": {"scene (pre-grasp, every object, before every move)": "F040's synthetic proxy at the level's noise, as in F048", "held object, f048 mode": "synthetic: a second independent proxy draw",
                               "held object, grasp mode": "no sensor: hand pose and the candidate's geometry", "held object, reobs mode": H.along_pads.__doc__,
                               "camera": {"cameras": list(H.CAMERAS), "image": list(H.CAMERA_HW), "points": H.CamSim.object_points.__doc__, "min_points": H.MIN_POINTS, "full_extent_tol_m": H.FULL_EXTENT_TOL_M},
                               "released object (reobs_verify)": H.on_table_estimate.__doc__,
                               "labels": "the camera pathway is rendered depth with a privileged object mask and known object geometry: an implementable measurement, not a demonstrated visual estimator. The scene proxy is synthetic"},
        "diagnosis": {"what": H.atomic.__doc__, "sites": {"pre": "the pre-grasp estimate carries the noise; held-object pose and target exact", "hand_xy": "the held-object position and yaw carry the noise; pre-grasp pose and target exact",
                                                          "hand_z": "the held-object height carries the noise (half the horizontal sigma, F040's convention)", "target": "the commanded placement target carries the noise; the error is measured against the intended target"},
                      "noise": "F040's truncated unit stream, one draw per scene and site, scaled by the level", "success": "the harness's placement verdict and the achieved pose within 2 cm and 15 degrees of the INTENDED target"},
        "atomic_runs": ATOMIC, "composition": {**COMPOSE, "executor": H.run.__doc__, "verification": {"xy_m": H.VERIFY_XY_M, "yaw_rad": H.VERIFY_YAW, "corrections": H.MAX_CORRECTIONS, "corrective_move": H.option_any.__doc__}},
        "note_on_f048_executor": "F048's executor ended an episode when the harness scored a placement as failed. That uses ground truth online; it can only shorten episodes, not complete them. The F049 conditions other than `f048` do not do it",
        "seeds": {"development": "460000-460999", "single moves": "462000 + 100 k + i (k = object index)", "composition": "464000 + 100 k + i (k = kind index)"},
        "development_findings": _dev(), "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired bootstrap differences over scenes or tasks; one realization per scene, condition and level"}


def freeze():
    DOCS.mkdir(parents=True, exist_ok=True)
    p = DOCS / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    p.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", sha(p))


def tasks():
    import v2_f049_worker as H
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    ts = [t for i, k in enumerate(KINDS) for t in (H.F.task(COMPOSE["first"] + COMPOSE["stride"] * i + j, k) for j in range(COMPOSE["per_kind"])) if t is not None]
    (TRACES / "tasks" / "compose.json").write_text(json.dumps(ts, indent=1) + "\n")
    out = {"compose": {"tasks": len(ts), "sha256": sha(TRACES / "tasks" / "compose.json"), "by_kind": dict(Counter(t["kind"] for t in ts))},
           "atomic": {"scenes": {o: [ATOMIC["first"] + ATOMIC["stride"] * i, ATOMIC["per_object"]] for i, o in enumerate(OBJECTS)}, "conditions": ATOMIC["conditions"]}}
    (DOCS / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


# -------------------------------------------------------------------------------------------------------- single moves
def _atomic():
    rows = [r for r in _jsonl("atomic/*.jsonl") if r["valid"] and all(c in r["conds"] for c in ATOMIC["conditions"])]
    ok = lambda r, c: float(bool(r["conds"][c].get("complete")))        # noqa: E731
    err = lambda r, c: r["conds"][c].get("xy_err_m")                    # noqa: E731
    cells = {}
    for c in ATOMIC["conditions"]:
        es = [r["conds"][c] for r in rows]
        e = [x["xy_err_m"] * 1000 for x in es if x.get("xy_err_m") is not None]
        held = [x["held"] for x in es if "held" in x]
        cells[c] = {"success": _rate(sum(ok(r, c) for r in rows), len(rows)), "abstained": int(sum(bool(x.get("abstain")) for x in es)), "no_grasp": int(sum(not x.get("abstain") and not x.get("grasped") for x in es)),
                    "monitor_stops": int(sum(bool(x.get("stop")) for x in es)), "placement_error_mm": {"median": med(e), "q90": float(np.percentile(e, 90)) if e else None, "max": max(e) if e else None, "n": len(e)},
                    "yaw_error_deg_median": med([abs(np.degrees(x["achieved_minus_intended"][2])) for x in es if "achieved_minus_intended" in x]),
                    "failures": dict(Counter(str(x.get("stop") or (x.get("skill_b") or {}).get("reason") or ("abstain" if x.get("abstain") else "no stable grasp" if not x.get("grasped") else "off the intended target")) for x in es if not x.get("complete"))),
                    "held_error_mm_median_abs": {k: med([abs(h[k]) * 1000 for h in held]) for k in ("error_along_closing_m", "error_along_pads_m", "error_z_m")}, "held_yaw_error_deg_median_abs": med([abs(np.degrees(h["error_yaw_rad"])) for h in held]),
                    "object_moved_in_grasp_mm_median": med([h["object_moved_in_grasp_m"] * 1000 for h in held]), "steps_median": med([x["steps"] for x in es if x.get("complete")]),
                    "camera_full_extent": _rate(sum(bool(h.get("camera", {}).get("full_extent")) for h in held if "camera" in h), sum("camera" in h for h in held)) if any("camera" in h for h in held) else None}

    def pair(a, b):
        both = [r for r in rows if err(r, a) is not None and err(r, b) is not None]
        return {"success_points": paired([ok(r, a) for r in rows], [ok(r, b) for r in rows]), "error_mm": _boot([(err(r, a) - err(r, b)) * 1000 for r in both]) if both else None,
                "median_error_ratio": (med([err(r, a) for r in both]) / med([err(r, b) for r in both])) if both else None}
    return rows, cells, pair


def _decisions(cells, pair):
    G = GATES
    obj_sites = ["pre", "hand_xy", "hand_z"]
    rank = sorted(obj_sites, key=lambda s: -(cells[f"{s}:L3"]["placement_error_mm"]["median"] or 0))
    top, second = rank[0], rank[1]
    ratio = cells[f"{top}:L3"]["placement_error_mm"]["median"] / max(cells[f"{second}:L3"]["placement_error_mm"]["median"], 1e-9)
    sp = pair(f"{second}:L3", f"{top}:L3")["success_points"]
    A = {"ranking_by_median_error_L3": rank, "median_error_mm_L3": {s: cells[f"{s}:L3"]["placement_error_mm"]["median"] for s in SITES}, "success_L3": {s: cells[f"{s}:L3"]["success"] for s in SITES},
         "top_over_second_error_ratio": ratio, "second_minus_top_success_points": sp, "dominant": top, "pass": bool(ratio >= G["A_min_error_ratio"] or sp["ci95"][0] > 0)}
    pb = pair("reobs:L3", "propagate:L3")
    red = 1.0 - pb["median_error_ratio"]
    B = {"reobs_minus_propagate_L3": pb, "median_error_reduction": red, "pass": bool((pb["error_mm"]["ci95"][1] < 0 and red >= G["B_min_error_reduction"]) or pb["success_points"]["ci95"][0] > 0)}
    po = pair("pre:L3", "propagate:L3")
    little = bool(po["success_points"]["estimate"] < G["stop_oracle_points"] and (1.0 - po["median_error_ratio"]) < G["stop_oracle_error_reduction"])
    return A, B, {"oracle_minus_propagate_L3": po, "oracle_median_error_reduction": 1.0 - po["median_error_ratio"], "oracle_gives_little": little}


def plan():
    """The composition's condition lists, from the frozen stop rule applied to the single-move runs."""
    _, cells, pair = _atomic()
    A, B, stop = _decisions(cells, pair)
    conds = COMPOSE["if_oracle_gives_little"] if stop["oracle_gives_little"] else COMPOSE["conditions"]
    (TRACES / "compose_plan.json").write_text(json.dumps({"conditions": conds, "stop_rule": stop}, indent=1, default=float) + "\n")
    print(json.dumps({"A": A["pass"], "dominant": A["dominant"], "B": B["pass"], "oracle_gives_little": stop["oracle_gives_little"], "conditions": conds}, default=float))


# --------------------------------------------------------------------------------------------------------- composition
CONTACT = ("contact with another object", "another object displaced", "robot contact with the kitchen")


def _done(e):
    return float(bool(e.get("complete") and e.get("within_official_horizon")))


def _stats(es):
    mv = [m for e in es for m in e.get("moves", [])]
    pl = [m for m in mv if "skill_b" in m]
    why = lambda m: str(m.get("stop") or (m.get("skill_b") or {}).get("reason") or ("no stable grasp" if not m.get("grasped", m.get("skill_a", {}).get("stable_grasp")) else "off target"))     # noqa: E731
    ver = [v for e in es for v in e.get("verifications", [])]
    cor = [c for e in es for c in e.get("corrections", [])]
    return {"tasks": len(es), "complete_within_750": _rate(sum(_done(e) for e in es), len(es)), "ends": dict(Counter(str(e.get("end")) for e in es)), "abstained": int(sum(e.get("end") == "abstain" for e in es)),
            "monitor_stops": int(sum(e.get("end") == "monitor stop" for e in es)), "contact_stops": int(sum(any(str(m.get("stop") or "").startswith(CONTACT) for m in e.get("moves", [])) for e in es)),
            "placements": len(pl), "placements_scored_ok": int(sum(bool(m.get("complete")) for m in pl)), "failed_moves": dict(Counter(why(m) for m in mv if not m.get("complete"))),
            "placement_error_mm_median": med([(m["xy_err_m"] if "xy_err_m" in m else m["skill_b"]["final_xy_err_m"]) * 1000 for m in pl if (m.get("xy_err_m") if "xy_err_m" in m else m["skill_b"].get("final_xy_err_m")) is not None]),
            "steps_median": med([e["steps"] for e in es if e.get("complete")]), "steps_max": max([e["steps"] for e in es if e.get("complete")] or [0]), "over_750": int(sum(bool(e.get("complete")) and not e.get("within_official_horizon") for e in es)),
            "verification": {"checks": len(ver), "observed": int(sum(v["observed"] for v in ver)), "judged_misplaced": int(sum(bool(v.get("judged_misplaced")) for v in ver)),
                             "truly_misplaced": int(sum(not v["truly_placed"] for v in ver)), "misplaced_and_judged_so": int(sum(bool(v.get("judged_misplaced")) and not v["truly_placed"] for v in ver)),
                             "placed_but_judged_misplaced": int(sum(bool(v.get("judged_misplaced")) and v["truly_placed"] for v in ver)), "camera_xy_error_mm_median": med([v["camera_xy_error_m"] * 1000 for v in ver if "camera_xy_error_m" in v]),
                             "blocked_by_budget": int(sum(v.get("budget_allows") is False for v in ver)), "blocked_by_move_check": int(sum(v.get("budget_allows") is True and v.get("corrective_move_feasible") is False for v in ver))} if ver else None,
            "corrections": {"made": len(cor), "placed_after": int(sum(c["placed_after"] for c in cor)), "stopped": int(sum(bool(c["stop"]) for c in cor))}}


def summary():
    G = GATES
    out = {"feature": "V2-F049", "gates": G}
    rows, cells, pair = _atomic()
    A, B, stop = _decisions(cells, pair)
    out["single_moves"] = {"scenes": len(_jsonl("atomic/*.jsonl")), "valid_complete_scenes": len(rows), "by_object": dict(Counter(r["object"] for r in rows)), "cells": cells,
                           "pairs_L3": {f"{a} - {b}": pair(f"{a}:L3", f"{b}:L3") for a, b in (("reobs", "propagate"), ("grasp", "propagate"), ("reobs", "grasp"), ("f048", "propagate"), ("reobs", "f048"), ("pre", "reobs"))},
                           "pairs_L2": {f"{a} - {b}": pair(f"{a}:L2", f"{b}:L2") for a, b in (("reobs", "propagate"), ("f048", "propagate"), ("pre", "reobs"))}, "stop_rule": stop}
    gates = {"A_error_attribution": A, "B_post_grasp_correction": B}
    comp, leak = {}, 0
    for lv in ["L0"] + LEVELS:
        rs = [r for r in _jsonl(f"compose/{lv}_[0-9].jsonl") if all(e.get("valid") for e in r["conditions"].values())]
        if not rs:
            continue
        conds = list(rs[0]["conditions"])
        d = {"tasks": len(rs), "conditions": {c: _stats([r["conditions"][c] for r in rs]) for c in conds}, "reset_identical": int(sum(all(e.get("reset_identical", True) for e in r["conditions"].values()) for r in rs))}
        d["paired_points"] = {f"{a} - {b}": paired([_done(r["conditions"][a]) for r in rs], [_done(r["conditions"][b]) for r in rs])
                              for a, b in (("reobs", "f048"), ("propagate", "f048"), ("reobs", "propagate"), ("oracle", "reobs"), ("oracle", "propagate"), ("reobs_verify", "reobs")) if a in conds and b in conds}
        leak += sum(m.get("held", {}).get("mode") == "oracle" for r in rs for c in conds if c != "oracle" for m in r["conditions"][c].get("moves", []))
        comp[lv] = d
    if comp:
        out["composition"] = comp
        if "L3" in comp and "reobs - f048" in comp["L3"]["paired_points"]:
            p3, p2 = comp["L3"]["paired_points"]["reobs - f048"], comp.get("L2", {}).get("paired_points", {}).get("reobs - f048")
            gates["C_composition"] = {"reobs_minus_f048_L3": p3, "reobs_minus_f048_L2": p2, "pass": bool(p3["estimate"] >= G["C_min_gain_points_L3"] and p3["ci95"][0] > 0 and p2 is not None and p2["estimate"] >= -G["C_max_loss_points_L2"])}
        else:
            gates["C_composition"] = {"pass": False, "note": "not met: the composition did not include reobs (stop rule)"}
        gates["D_observation_integrity"] = {"oracle_mode_in_deployable_rows": int(leak), "leak_tests": "tests/test_v2_f049.py::test_deployable_modes_do_not_read_the_true_pose, tests/test_v2_f048.py::test_planning_reads_only_the_observation",
                                            "pass": bool(leak == 0)}
        if "L0" in comp:
            c0 = comp["L0"]["conditions"]
            new = "reobs" if "reobs" in c0 else "propagate"
            over = sum(x["over_750"] for d in comp.values() for x in d["conditions"].values())
            gates["E_safety_regression"] = {"exact_f048": c0["f048"]["complete_within_750"], "exact_" + new: c0[new]["complete_within_750"], "completed_over_750_steps": int(over),
                                            "contact_stops_by_level": {lv: {c: x["contact_stops"] for c, x in d["conditions"].items()} for lv, d in comp.items()},
                                            "pass": bool(c0[new]["complete_within_750"]["k"] >= c0["f048"]["complete_within_750"]["k"] - G["E_max_exact_loss_tasks"] and over == 0)}
    out["gate_results"] = gates
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out["gate_results"], indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"freeze": freeze, "tasks": tasks, "plan": plan, "summary": summary}.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    fn()
