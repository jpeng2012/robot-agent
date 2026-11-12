#!/usr/bin/env python3
"""F043 Phase 2 analysis (evaluation-only, uncommitted; offline: reads the extraction results, no simulator).

  python f043_p2_analysis.py <traces dir name>      (robocasa env python, -I)   -> traces/<dir>/summary.json
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = [6, 7, 9, 12, 15, 16, 18]
RANK = lambda g: (min(g["best"]["min_arm_clear_m"], g["best"]["min_cup_clear_m"]), g["best"]["min_joint_margin_rad"])


def fam(x):
    gs = x["grasps"]
    fc = {}
    for g in gs:
        for k, v in g["fail_counts"].items():
            fc[k] = fc.get(k, 0) + v
    comp = [g for g in gs if g["complete"]]
    sol = [g for g in gs if g["solutions"]]
    best = max(comp, key=RANK) if comp else None
    paths = sum(g["paths_tested"] for g in gs)
    out = {"accepted_grasps": x["phase1_accepted_grasps"], "grasps_rebuilt_and_L3_reproduced": sum(g["rebuilt_equals_phase1"] and g["L3_reproduced"] for g in gs), "paths_searched": paths,
           "feasible_paths": sum(g["solutions"] for g in gs), "grasps_with_a_path": len(sol), "complete_grasps": len(comp), "scene_feasible": bool(comp),
           "fail_counts": dict(sorted(fc.items(), key=lambda kv: -kv[1])), "fail_share": {k: round(v / paths, 3) for k, v in sorted(fc.items(), key=lambda kv: -kv[1])[:5]} if paths else {},
           "pruned_share": round(sum(v for k, v in fc.items() if "pruned" in k) / paths, 3) if paths else None, "best": None}
    if best:
        b, e = best["best"], best["best_end_state"]
        out["best"] = {"tilt_deg": best["tilt_deg"], "azimuth_deg": best["azimuth_deg"], "roll": best["roll"], "grasp_site": best["grasp_site"], "approach_axis": best["approach_axis"], "depth_m": best["depth_m"],
                       "closing_asymmetry_m": best["closing_asymmetry_m"], "lift_m": b["lift_m"], "yaw_deg": b["yaw_deg"], "dx_m": b["dx_m"], "slide_m": b["slide_m"], "final_lift_m": b["final_lift_m"],
                       "min_arm_clear_m": b["min_arm_clear_m"], "arm_pair": b["arm_pair"], "min_cup_clear_m": b["min_cup_clear_m"], "cup_pair": b["cup_pair"], "min_joint_margin_rad": b["min_joint_margin_rad"],
                       "approach_min_arm_clear_m": best["approach_min_arm_clear_m"], "approach_min_joint_margin_rad": best["approach_min_joint_margin_rad"],
                       "end_state": {k: e[k] for k in ("reproduced", "cup_clear_of_lip", "cup_in_front_of_lip_m", "cup_above_counter_and_drawer", "cup_above_counter_m", "cup_contact", "cup_clear_m")}}
        out["solution_parameters"] = sorted({(s["lift_m"], s["yaw_deg"], s["dx_m"]) for g in comp for s in g["all_solutions"]})
        out["all_best_end_states_ok"] = all(g["best_end_state"]["cup_clear_of_lip"] and g["best_end_state"]["cup_above_counter_and_drawer"] and g["best_end_state"]["cup_contact"] is None for g in sol)
    return out


def main(name):
    out = ROOT / "traces" / name
    rows, raw = [], {}
    for s in SEEDS:
        p = out / f"seed_{s}.json"
        r = json.loads(p.read_text())
        raw[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        if "error" in r:
            rows.append({"seed": s, "error": r["error"][-400:]})
            continue
        A, B = fam(r["families"]["A"]), fam(r["families"]["B"])
        rows.append({"seed": s, "model": r["model"].split("/")[0], "cup_length_m": r["cup"]["length_m"], "cup_y_extent_m": r["cup"]["y_max"] - r["cup"]["y_min"], "opening_depth_m": r["opening"]["opening_depth_m"],
                     "A": A, "B": B, "union_feasible": bool(A["scene_feasible"] or B["scene_feasible"]), "recovered_over_phase0": bool(B["scene_feasible"] and not A["scene_feasible"]),
                     "env_timestep": r["env_timestep"], "wall_s": r["wall_s"]})
    ok = [r for r in rows if "error" not in r]
    agg = {"seeds": SEEDS, "feasible": {"A": [r["seed"] for r in ok if r["A"]["scene_feasible"]], "B": [r["seed"] for r in ok if r["B"]["scene_feasible"]], "union": [r["seed"] for r in ok if r["union_feasible"]]},
           "recovered_over_phase0": [r["seed"] for r in ok if r["recovered_over_phase0"]], "of_20_scenes": {"phase0": 1, "union": sum(r["union_feasible"] for r in ok)},
           "paths_searched": {"A": sum(r["A"]["paths_searched"] for r in ok), "B": sum(r["B"]["paths_searched"] for r in ok)}, "grasps": {"A": sum(r["A"]["accepted_grasps"] for r in ok), "B": sum(r["B"]["accepted_grasps"] for r in ok)},
           "all_grasps_reproduced": all(r[f]["grasps_rebuilt_and_L3_reproduced"] == r[f]["accepted_grasps"] for r in ok for f in "AB"), "any_env_step": any(r["env_timestep"] for r in ok)}
    res = {"registration_sha256": hashlib.sha256((out / "registration.json").read_bytes()).hexdigest(), "raw_sha256": raw, "aggregate": agg, "rows": rows}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(agg))
    for r in rows:
        for f in "AB":
            x = r[f]
            b = x["best"]
            print("%2d %s %-15s len %.3f | grasps %2d paths %5d feasible %3d complete %2d pruned %s | fail %s" % (r["seed"], f, r["model"], r["cup_length_m"], x["accepted_grasps"], x["paths_searched"], x["feasible_paths"],
                                                                                                                  x["complete_grasps"], x["pruned_share"], list(x["fail_share"].items())[:4]))
            if b:
                print("      best: tilt %d az %d %s | lift %.2f yaw %d dx %.2f slide %.3f | arm %.4f %s | cup %.4f %s | jm %.3f | approach arm %.4f jm %.3f | asym %.3f | end %s | params %s" % (
                    b["tilt_deg"], b["azimuth_deg"], b["roll"], b["lift_m"], b["yaw_deg"], b["dx_m"], b["slide_m"], b["min_arm_clear_m"], b["arm_pair"][1][-22:], b["min_cup_clear_m"], b["cup_pair"][1][-22:],
                    b["min_joint_margin_rad"], b["approach_min_arm_clear_m"], b["approach_min_joint_margin_rad"], b["closing_asymmetry_m"], b["end_state"], x["solution_parameters"]))


if __name__ == "__main__":
    main(sys.argv[1])
