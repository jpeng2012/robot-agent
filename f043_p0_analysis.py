#!/usr/bin/env python3
"""F043 Phase 0 analysis (evaluation-only, uncommitted; offline: reads the sweep results, no simulator).

  python f043_p0_analysis.py <traces dir name>      (robocasa env python, -I)   -> traces/<dir>/summary.json
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = list(range(20))
PLACEMENT_REASONS = ("fingertip_floor_clearance", "under_counter", "no_surface", "too_wide", "placement_contact", "placement_clearance", "no_object_between_pads",
                     "open_gripper_hits_object", "pre_grasp_unreachable")


def classify(r):
    if "error" in r:
        return "G0", r["error"][-300:]
    lv, s, dyn = r["screen"]["levels"], r["search"], r["dynamic"]
    if not lv["L1_pre_grasp"]:
        return "G1", "no reachable pre-grasp"
    if not lv["L2_placement"]:
        return "G2", "no collision-free gripper placement"
    if not lv["L3_closure"]:
        return "G3", "no two-pad closure"
    if not s["complete_solution_exists"]:
        return "G4", "no extraction path within the registered grid"
    real = [d for d in dyn if d["stage"] != "executor_blocker"]
    if not real:
        return "X1", "only tilted candidates"
    if any(d.get("native_success_within_1050") for d in real):
        return "S", None
    d = real[0]
    if d["stage"] == "placement_rule":
        return "G5", d["stop"]["reason"]
    st = d.get("stop")
    if st is None:
        return "D7", "completed without native success"
    ph = st["phase"] or ""
    cps = d.get("checkpoints") or {}
    if "grasp" not in cps:
        return "D1", st["reason"]
    if not cps.get("grasp"):
        return "D2", st["reason"]
    if not d.get("extraction_success"):
        return "D3", st["reason"]
    if ph in ("carry", "carry_settle", "place_lower", "place_settle"):
        return "D4", st["reason"]
    if ph == "release":
        return "D5", st["reason"]
    return "D6", st["reason"]


def main(name):
    out = ROOT / "traces" / name
    rows, raw_sha = [], {}
    for s in SEEDS:
        p = out / f"seed_{s}.json"
        r = json.loads(p.read_text())
        raw_sha[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        cls, why = classify(r)
        row = {"seed": s, "class": cls, "first_violated": why}
        if "error" not in r:
            sc, se = r["screen"], r["search"]
            rc = sc["reason_counts"]
            top = sorted(rc.items(), key=lambda kv: -kv[1])[:3]
            fc, near = {}, None
            for rec in se["records"]:
                for k, v in (rec["fail_counts"] or {}).items():
                    fc[k] = fc.get(k, 0) + v
                n = rec["nearest_clearance_miss"]
                if n and (near is None or n["fail"]["detail"]["m"] > near["m"]):
                    near = {"m": n["fail"]["detail"]["m"], "required": n["fail"]["detail"]["required"], "segment": n["fail"]["segment"], "pair": n["fail"]["detail"]["pair"],
                            "lift_m": n["lift_m"], "yaw_deg": n["yaw_deg"], "dx_m": n["dx_m"], "tilt_deg": rec["tilt_deg"]}
            pruned = sum(v for k, v in fc.items() if "pruned" in k)
            ap_fail = {}
            for rec in se["records"]:
                if rec["approach_fail"]:
                    k = f"{rec['approach_fail']['segment']}:{rec['approach_fail']['reason']}"
                    ap_fail[k] = ap_fail.get(k, 0) + 1
            real = [d for d in r["dynamic"] if d["stage"] == "dynamic"]
            d = next((x for x in real if x.get("native_success_within_1050")), real[0] if real else None)
            row.update({"model": sc["model"].split("/")[0], "drawer": sc["drawer"], "L1": sc["levels"]["L1_pre_grasp"], "L2": sc["levels"]["L2_placement"], "L3": sc["levels"]["L3_closure"],
                        "n_L3_grasps": sc["n_L3_grasps"], "geometric_complete": se["complete_solution_exists"], "cup_length_m": sc["cup"]["length_m"], "cup_width_m": sc["cup"]["width_m"],
                        "cup_height_m": sc["cup"]["height_m"], "cup_y_extent_m": sc["cup_y_extent_m"], "exposed_share": sc["cup"]["exposed_vertex_share"], "cup_under_counter_m": sc["cup_behind_lip_m"],
                        "fits_opening_along_y": sc["cup"]["fits_opening_along_y"], "opening_depth_m": sc["opening"]["opening_depth_m"], "handle_width_at_grasp_m": (sc["best_L3_grasp"] or {}).get("ray_width_m"),
                        "screen_top_rejections": top, "candidates_stage_a": sc["n_candidates_stage_a"], "grasp_roll_records": se["grasp_roll_records"], "paths_tested": se["paths_tested"],
                        "path_solutions": se["solutions"], "extraction_fail_counts": dict(sorted(fc.items(), key=lambda kv: -kv[1])), "pruned_share": (pruned / se["paths_tested"]) if se["paths_tested"] else None,
                        "approach_fail_counts": ap_fail, "nearest_clearance_miss": near, "near_miss": bool(near and near["required"] - near["m"] <= 0.001),
                        "placement_available_geometric": sc["placement_availability"]["available"], "placement_dy_rule_m": sc["placement_availability"]["dy_rule_m"],
                        "placement_cup_clear_other_m": sc["placement_availability"]["cup_clear_other_m"], "placement_reason": sc["placement_availability"]["reason"],
                        "pre_grasp_min_margin": min((v["min_joint_margin_rad"] for v in sc["pre_grasp"].values() if v.get("min_joint_margin_rad") is not None), default=None),
                        "dynamic_candidates_evaluated": len(real), "ranked_candidates": r["ranked_candidates"], "env_timestep": r["env_timestep"]})
            if d:
                row["dynamic"] = {k: d.get(k) for k in ("candidate", "placement_rule", "completed", "stop", "steps", "extraction_steps", "extraction_success", "native_first_true_step",
                                                         "native_all_verification_steps", "native_success_within_750", "native_success_within_1050", "verified_completion_within_750",
                                                         "verified_completion_within_1050", "min_arm_clear_m", "min_carried_cup_clear_m", "min_joint_margin_rad", "max_te_mm", "max_rot_err_rad",
                                                         "grasp", "max_grasp_drift_m", "pads_lost_steps_while_carried", "release", "cup_moved_after_place_m", "cup_tilt_after_place_rad")}
        rows.append(row)
    ok = [r for r in rows if "model" in r]
    cnt = lambda f: sum(bool(f(r)) for r in ok)
    dynr = [r for r in ok if r.get("dynamic")]
    agg = {"scenes": len(rows), "built": len(ok), "L1": cnt(lambda r: r["L1"]), "L2": cnt(lambda r: r["L2"]), "L3": cnt(lambda r: r["L3"]), "geometrically_feasible": cnt(lambda r: r["geometric_complete"]),
           "scratch_validated_complete_task": sum(bool(r["dynamic"]["completed"] and r["dynamic"]["extraction_success"]) for r in dynr),
           "native_success_scratch": sum(bool(r["dynamic"]["native_all_verification_steps"]) for r in dynr),
           "native_success_within_750": sum(bool(r["dynamic"]["native_success_within_750"]) for r in dynr), "native_success_within_1050": sum(bool(r["dynamic"]["native_success_within_1050"]) for r in dynr),
           "verified_completion_within_750": sum(bool(r["dynamic"]["verified_completion_within_750"]) for r in dynr), "verified_completion_within_1050": sum(bool(r["dynamic"]["verified_completion_within_1050"]) for r in dynr),
           "placement_available_geometric": cnt(lambda r: r["placement_available_geometric"]), "classes": {c: [r["seed"] for r in rows if r["class"] == c] for c in sorted({r["class"] for r in rows})},
           "paths_tested_total": sum(r["paths_tested"] for r in ok), "dynamic_candidates_total": sum(r["dynamic_candidates_evaluated"] for r in ok),
           "any_env_step": any(r["env_timestep"] for r in ok)}
    # geometry vs outcome
    def grp(key, f):
        g = {}
        for r in ok:
            g.setdefault(str(key(r)), []).append(r)
        return {k: {"n": len(v), "L1": sum(x["L1"] for x in v), "L3": sum(x["L3"] for x in v), "complete": sum(x["geometric_complete"] for x in v), "seeds": [x["seed"] for x in v]} | f(v) for k, v in sorted(g.items())}
    stat = lambda v: {"cup_length_m": round(float(np.mean([x["cup_length_m"] for x in v])), 3), "exposed_share_mean": round(float(np.mean([x["exposed_share"] for x in v])), 2)}
    num = {}
    for k in ("cup_length_m", "cup_y_extent_m", "exposed_share", "cup_under_counter_m", "cup_height_m", "cup_width_m"):
        a = np.array([r[k] for r in ok], float)
        for lv in ("L1", "L3"):
            b = np.array([r[lv] for r in ok], float)
            num[f"{k}~{lv}"] = {"corr": round(float(np.corrcoef(a, b)[0, 1]), 2), "mean_if_true": round(float(a[b == 1].mean()), 3) if b.sum() else None, "mean_if_false": round(float(a[b == 0].mean()), 3) if (1 - b).sum() else None}
    corr = {"by_model": grp(lambda r: r["model"], stat), "by_drawer": grp(lambda r: r["drawer"], stat), "by_fits_opening": grp(lambda r: r["fits_opening_along_y"], stat), "numeric": num}
    # consistency with the committed F042 screening
    cons = {}
    for r in ok:
        p = ROOT / f"traces/f042_e0c_v3/e0c/measuring_cup/seed_{r['seed']}.json"
        if p.exists():
            old = json.loads(p.read_text())["levels"]
            cons[r["seed"]] = (old["L1_pre_grasp"], old["L2_placement"], old["L3_closure"]) == (r["L1"], r["L2"], r["L3"])
    e0d = {int(Path(p).stem.split("_")[1]): json.loads(Path(p).read_text())["complete_solution_exists"] for p in glob.glob(str(ROOT / "traces/f042_e0d_v1/seed_*.json"))}
    res = {"registration_sha256": hashlib.sha256((out / "registration.json").read_bytes()).hexdigest(), "raw_sha256": raw_sha, "aggregate": agg, "rows": rows, "correlations": corr,
           "consistency_with_f042": {"e0c_v3_levels_identical": all(cons.values()), "e0c_seeds_compared": len(cons), "e0d_complete_identical": all(e0d[s] == next(r for r in ok if r["seed"] == s)["geometric_complete"] for s in e0d),
                                     "e0d_seeds_compared": sorted(e0d)}}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(agg))
    print(json.dumps(res["consistency_with_f042"]))
    for r in rows:
        if "model" not in r:
            print(r)
            continue
        nm = r["nearest_clearance_miss"]
        print("%2d %-4s %-15s %-22s L%d%d%d len %.3f yext %.3f exp %.2f under %.3f fits %d | rej %s | paths %d sol %d pruned %s near %s | place %s dy %.3f clr %s" % (
            r["seed"], r["class"], r["model"], r["drawer"], r["L1"], r["L2"], r["L3"], r["cup_length_m"], r["cup_y_extent_m"], r["exposed_share"], r["cup_under_counter_m"], r["fits_opening_along_y"],
            [f"{k}:{v}" for k, v in r["screen_top_rejections"]], r["paths_tested"], r["path_solutions"], None if r["pruned_share"] is None else round(r["pruned_share"], 2),
            None if nm is None else (round(nm["m"] * 1e3, 2), nm["segment"], nm["pair"][1][-18:]), r["placement_available_geometric"], r["placement_dy_rule_m"],
            None if r["placement_cup_clear_other_m"] is None else round(r["placement_cup_clear_other_m"], 3)))
    print(json.dumps(corr["by_model"]))
    print(json.dumps(corr["by_drawer"]))
    print(json.dumps(corr["by_fits_opening"]))
    print(json.dumps(corr["numeric"]))
    for r in rows:
        if r.get("extraction_fail_counts"):
            print(r["seed"], r["extraction_fail_counts"], r["approach_fail_counts"])


if __name__ == "__main__":
    main(sys.argv[1])
