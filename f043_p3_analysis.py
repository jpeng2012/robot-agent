#!/usr/bin/env python3
"""F043 Phase 3 analysis (evaluation-only, uncommitted; offline: reads the Phase 2 and Phase 3 results, no simulator).

  python f043_p3_analysis.py <traces dir name>      (robocasa env python, -I)   -> traces/<dir>/summary.json
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = [6, 7, 9, 12, 15, 16, 18]
MON = 0.018
OBSTRUCTION = {"vertical_clearance / fixtures in the way of the hand": lambda k: "arm_clearance" in k or ("contact" in k and "robot" in k),
               "cup against lip, drawer front or drawer body": lambda k: "contact" in k,
               "reach or joint configuration": lambda k: "joint_margin" in k or ":ik:" in k}


def fam(x):
    gs = x["grasps"]
    cc, fc = {}, {}
    for g in gs:
        for k, v in g["class_counts"].items():
            cc[k] = cc.get(k, 0) + v
        for k, v in g["fail_counts"].items():
            fc[k] = fc.get(k, 0) + v
    paths = sum(g["paths"] for g in gs)
    rank = lambda b: (min(b["min_arm_clear_m"], b["min_cup_clear_m"]), b["min_joint_margin_rad"])
    comp = [g for g in gs if g["best_compatible"] and g["retention_plausible"]]
    acc = [g for g in gs if g["best_accepted"]]
    def best(pool, key):
        if not pool:
            return None
        g = max(pool, key=lambda g: rank(g[key]))
        b = g[key]
        return {"tilt_deg": g["tilt_deg"], "azimuth_deg": g["azimuth_deg"], "roll": g["roll"], "grasp_site": g["grasp_site"], "class": b["class"], "yaw_deg": b["yaw_deg"], "dx_m": b["dx_m"], "phi_deg": b["phi_deg"],
                "withdraw_m": b["withdraw_m"], "rise_m": b["rise_m"], "final_lift_m": b["final_lift_m"], "min_arm_clear_m": b["min_arm_clear_m"], "arm_pair": b["arm_pair"], "min_cup_clear_m": b["min_cup_clear_m"],
                "cup_pair": b["cup_pair"], "min_joint_margin_rad": b["min_joint_margin_rad"], "max_ik_pos_err_m": b["measure"]["max_ik_pos_err_m"], "max_ik_rot_err_rad": b["measure"]["max_ik_rot_err_rad"],
                "max_joint_step_rad": b["measure"]["max_joint_step_rad"], "cup_clear_of_lip": b["end_state"]["cup_clear_of_lip"], "cup_above_counter_and_drawer": b["end_state"]["cup_above_counter_and_drawer"],
                "cup_in_front_of_lip_m": b["end_state"]["cup_in_front_of_lip_m"], "cup_above_counter_m": b["end_state"]["cup_above_counter_m"]}
    seg = {}
    for k, v in fc.items():
        seg[k.split(":")[0]] = seg.get(k.split(":")[0], 0) + v
    return {"accepted_grasps": x["phase1_accepted_grasps"], "all_rebuilt": all(g["rebuilt_equals_phase1"] and g["L3_reproduced"] for g in gs), "paths": paths, "rejected": cc.get("rejected", 0),
            "accepted_incompatible": cc.get("accepted_incompatible", 0), "compatible": cc.get("compatible", 0), "grasps_with_compatible_path": len(comp), "grasps_with_accepted_path": len(acc),
            "scene_recovered_compatible": bool(comp), "scene_accepted": bool(acc), "best_compatible": best(comp, "best_compatible"), "best_accepted": best(acc, "best_accepted"),
            "fail_share": {k: round(v / paths, 3) for k, v in sorted(fc.items(), key=lambda kv: -kv[1])[:6]} if paths else {}, "fail_by_segment": {k: round(v / paths, 3) for k, v in sorted(seg.items(), key=lambda kv: -kv[1])} if paths else {},
            "fail_counts": fc}


def base(seed):
    r = json.loads((ROOT / f"traces/f043_p2_v1/seed_{seed}.json").read_text())
    out = {}
    for n in "AB":
        gs = r["families"][n]["grasps"]
        sols = [s for g in gs if g["retention_plausible"] for s in g["all_solutions"]]
        out[n] = {"accepted_grasps": len(gs), "paths": sum(g["paths_tested"] for g in gs), "feasible_paths": sum(g["solutions"] for g in gs), "listed_paths": len(sols),
                  "monitor_compatible_paths": sum(s["min_cup_clear_m"] >= MON for s in sols), "best_cup_clear_m": max((s["min_cup_clear_m"] for s in sols), default=None),
                  "best_arm_clear_m": max((s["min_arm_clear_m"] for s in sols), default=None)}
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
        b = base(s)
        seq_comp = bool(b["A"]["monitor_compatible_paths"] or b["B"]["monitor_compatible_paths"])
        rows.append({"seed": s, "model": r["model"].split("/")[0], "cup": r["cup"], "cup_y_extent_m": r["cup"]["y_max"] - r["cup"]["y_min"], "opening": r["opening"], "sequential_baseline": b,
                     "sequential_feasible": bool(b["A"]["feasible_paths"] or b["B"]["feasible_paths"]), "sequential_compatible": seq_comp, "coupled": {"A": A, "B": B},
                     "coupled_accepted": bool(A["scene_accepted"] or B["scene_accepted"]), "coupled_compatible": bool(A["scene_recovered_compatible"] or B["scene_recovered_compatible"]),
                     "newly_compatible_vs_sequential": bool((A["scene_recovered_compatible"] or B["scene_recovered_compatible"]) and not seq_comp), "control": r["control"], "wall_s": r["wall_s"], "env_timestep": r["env_timestep"]})
    ok = [r for r in rows if "error" not in r]
    agg = {"seeds": SEEDS, "sequential_feasible": [r["seed"] for r in ok if r["sequential_feasible"]], "sequential_monitor_compatible": [r["seed"] for r in ok if r["sequential_compatible"]],
           "coupled_accepted": [r["seed"] for r in ok if r["coupled_accepted"]], "coupled_monitor_compatible": [r["seed"] for r in ok if r["coupled_compatible"]],
           "newly_compatible_vs_sequential": [r["seed"] for r in ok if r["newly_compatible_vs_sequential"]],
           "paths": {f: sum(r["coupled"][f]["paths"] for r in ok) for f in "AB"}, "classes": {c: sum(r["coupled"][f][c] for r in ok for f in "AB") for c in ("rejected", "accepted_incompatible", "compatible")},
           "all_grasps_rebuilt": all(r["coupled"][f]["all_rebuilt"] for r in ok for f in "AB"), "control_seed_18": next((r["control"] for r in ok if r["seed"] == 18), None),
           "wall_s_total": sum(r["wall_s"] for r in ok), "any_env_step": any(r["env_timestep"] for r in ok)}
    res = {"registration_sha256": hashlib.sha256((out / "registration.json").read_bytes()).hexdigest(), "raw_sha256": raw, "aggregate": agg, "rows": rows}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(agg))
    for r in rows:
        if "error" in r:
            print(r)
            continue
        b = r["sequential_baseline"]
        print("== %2d %-15s len %.3f yext %.3f height %.3f top %.3f | sequential: A %d/%d feasible (%d compat) B %d/%d feasible (%d compat)" % (
            r["seed"], r["model"], r["cup"]["length_m"], r["cup_y_extent_m"], r["cup"]["height_m"], r["cup"]["top_z"], b["A"]["feasible_paths"], b["A"]["paths"], b["A"]["monitor_compatible_paths"],
            b["B"]["feasible_paths"], b["B"]["paths"], b["B"]["monitor_compatible_paths"]))
        for f in "AB":
            x = r["coupled"][f]
            print("   coupled %s: grasps %2d paths %5d | rejected %5d incompatible %4d compatible %4d | grasps w/ compat %d | by segment %s | top %s" % (
                f, x["accepted_grasps"], x["paths"], x["rejected"], x["accepted_incompatible"], x["compatible"], x["grasps_with_compatible_path"], x["fail_by_segment"], list(x["fail_share"].items())[:5]))
            for key in ("best_compatible", "best_accepted"):
                bb = x[key]
                if bb and (key == "best_compatible" or not x["best_compatible"]):
                    print("      %s: tilt %d az %d %s | yaw %d dx %.2f phi %d withdraw %.3f rise %.3f | arm %.4f %s | cup %.4f %s | jm %.3f | ik %.5f/%.5f jstep %.3f | lip %s above %s" % (
                        key, bb["tilt_deg"], bb["azimuth_deg"], bb["roll"], bb["yaw_deg"], bb["dx_m"], bb["phi_deg"], bb["withdraw_m"], bb["rise_m"], bb["min_arm_clear_m"], bb["arm_pair"][1][-20:], bb["min_cup_clear_m"],
                        bb["cup_pair"][1][-20:], bb["min_joint_margin_rad"], bb["max_ik_pos_err_m"], bb["max_ik_rot_err_rad"], bb["max_joint_step_rad"], bb["cup_clear_of_lip"], bb["cup_above_counter_and_drawer"]))


if __name__ == "__main__":
    main(sys.argv[1])
