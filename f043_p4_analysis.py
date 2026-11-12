#!/usr/bin/env python3
"""F043 Phase 4 analysis (evaluation-only, uncommitted; offline: reads the Phase 3 and Phase 4 results, no simulator).

  python f043_p4_analysis.py <traces dir name>      (robocasa env python, -I)   -> traces/<dir>/summary.json
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = [6, 7, 9, 12, 15, 16, 18]
PRIMARY = [6, 7, 12, 15, 16]
rank = lambda b: (min(b["min_arm_clear_m"], b["min_cup_clear_m"]), b["min_joint_margin_rad"])


def fam(x):
    gs = x["grasps"]
    cc, fc, bt, seg = {}, {}, {}, {}
    for g in gs:
        for k, v in g["class_counts"].items():
            cc[k] = cc.get(k, 0) + v
        for k, v in g["fail_counts"].items():
            fc[k] = fc.get(k, 0) + v
            seg[k.split(":")[0]] = seg.get(k.split(":")[0], 0) + v
        for th, d in g["fail_by_theta"].items():
            for s, v in d.items():
                bt.setdefault(th, {})[s] = bt.setdefault(th, {}).get(s, 0) + v
    paths = sum(g["paths"] for g in gs)
    comp = [g for g in gs if g["best_compatible"] and g["retention_plausible"]]
    acc = [g for g in gs if g["best_accepted"]]

    def best(pool, key):
        if not pool:
            return None
        g = max(pool, key=lambda g: rank(g[key]))
        b = g[key]
        return {"tilt_deg": g["tilt_deg"], "azimuth_deg": g["azimuth_deg"], "roll": g["roll"], "grasp_site": g["grasp_site"], "closing_asymmetry_m": g["closing_asymmetry_m"], "class": b["class"],
                "yaw_deg": b["yaw_deg"], "dx_m": b["dx_m"], "theta_deg": b["theta_deg"], "sequencing": b["sequencing"], "phi_deg": b["phi_deg"], "withdraw_m": b["withdraw_m"], "rise_m": b["rise_m"],
                "final_lift_m": b["final_lift_m"], "min_arm_clear_m": b["min_arm_clear_m"], "arm_pair": b["arm_pair"], "min_cup_clear_m": b["min_cup_clear_m"], "cup_pair": b["cup_pair"],
                "min_joint_margin_rad": b["min_joint_margin_rad"], "max_ik_pos_err_m": b["measure"]["max_ik_pos_err_m"], "max_ik_rot_err_rad": b["measure"]["max_ik_rot_err_rad"],
                "max_joint_step_rad": b["measure"]["max_joint_step_rad"], "min_cup_clear_by_segment": b["measure"]["min_cup_clear_by_segment"], "min_arm_clear_by_segment": b["measure"]["min_arm_clear_by_segment"],
                "cup_clear_of_lip": b["end_state"]["cup_clear_of_lip"], "cup_above_counter_and_drawer": b["end_state"]["cup_above_counter_and_drawer"], "fragility": g.get("fragility")}
    params = {}
    for g in gs:
        for p in g.get("accepted_parameters", []):
            k = f"theta{p[2]}:{p[3]}:{p[5]}"
            params[k] = params.get(k, 0) + 1
    return {"accepted_grasps": x["phase1_accepted_grasps"], "all_rebuilt": all(g["rebuilt_equals_phase1"] and g["L3_reproduced"] for g in gs), "paths": paths, "rejected": cc.get("rejected", 0),
            "accepted_incompatible": cc.get("accepted_incompatible", 0), "compatible": cc.get("compatible", 0), "grasps_with_compatible_path": len(comp), "grasps_with_accepted_path": len(acc),
            "scene_compatible": bool(comp), "scene_accepted": bool(acc), "paths_past_withdrawal": sum(g["past_withdrawal"] for g in gs), "best_compatible": best(comp, "best_compatible"),
            "best_accepted": best(acc, "best_accepted"), "fail_share": {k: round(v / paths, 3) for k, v in sorted(fc.items(), key=lambda kv: -kv[1])[:7]} if paths else {},
            "fail_by_segment": {k: round(v / paths, 3) for k, v in sorted(seg.items(), key=lambda kv: -kv[1])} if paths else {}, "fail_segment_by_theta": bt, "accepted_by_theta_sequencing_class": dict(sorted(params.items()))}


def main(name):
    out = ROOT / "traces" / name
    p3 = {r["seed"]: r for r in json.loads((ROOT / "traces/f043_p3_v1/summary.json").read_text())["rows"]}
    rows, raw = [], {}
    for s in SEEDS:
        p = out / f"seed_{s}.json"
        r = json.loads(p.read_text())
        raw[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        if "error" in r:
            rows.append({"seed": s, "error": r["error"][-400:]})
            continue
        A, B = fam(r["families"]["A"]), fam(r["families"]["B"])
        rows.append({"seed": s, "role": "primary" if s in PRIMARY else "control", "model": r["model"].split("/")[0], "cup": r["cup"], "cup_y_extent_m": r["cup"]["y_max"] - r["cup"]["y_min"], "opening": r["opening"],
                     "before_pitch": {"sequential_feasible": p3[s]["sequential_feasible"], "sequential_compatible": p3[s]["sequential_compatible"], "coupled_accepted": p3[s]["coupled_accepted"], "coupled_compatible": p3[s]["coupled_compatible"]},
                     "pitch": {"A": A, "B": B}, "pitch_accepted": bool(A["scene_accepted"] or B["scene_accepted"]), "pitch_compatible": bool(A["scene_compatible"] or B["scene_compatible"]),
                     "newly_compatible": bool((A["scene_compatible"] or B["scene_compatible"]) and not (p3[s]["sequential_compatible"] or p3[s]["coupled_compatible"])),
                     "controls": r["controls"], "wall_s": r["wall_s"], "env_timestep": r["env_timestep"]})
    ok = [r for r in rows if "error" not in r]
    agg = {"pitch_accepted": [r["seed"] for r in ok if r["pitch_accepted"]], "pitch_monitor_compatible": [r["seed"] for r in ok if r["pitch_compatible"]], "newly_compatible": [r["seed"] for r in ok if r["newly_compatible"]],
           "primary_recovered": [r["seed"] for r in ok if r["role"] == "primary" and r["pitch_compatible"]], "primary_accepted_only": [r["seed"] for r in ok if r["role"] == "primary" and r["pitch_accepted"] and not r["pitch_compatible"]],
           "paths": {f: sum(r["pitch"][f]["paths"] for r in ok) for f in "AB"}, "classes": {c: sum(r["pitch"][f][c] for r in ok for f in "AB") for c in ("rejected", "accepted_incompatible", "compatible")},
           "all_grasps_rebuilt": all(r["pitch"][f]["all_rebuilt"] for r in ok for f in "AB"), "controls": {r["seed"]: r["controls"] for r in ok if r["controls"]}, "wall_s_total": sum(r["wall_s"] for r in ok),
           "any_env_step": any(r["env_timestep"] for r in ok)}
    res = {"registration_sha256": hashlib.sha256((out / "registration.json").read_bytes()).hexdigest(), "raw_sha256": raw, "aggregate": agg, "rows": rows}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(agg))
    for r in rows:
        if "error" in r:
            print(r)
            continue
        print("== %2d %-8s %-15s len %.3f yext %.3f height %.3f | before: %s" % (r["seed"], r["role"], r["model"], r["cup"]["length_m"], r["cup_y_extent_m"], r["cup"]["height_m"], r["before_pitch"]))
        for f in "AB":
            x = r["pitch"][f]
            print("   %s: grasps %2d paths %5d | rejected %5d incompatible %4d compatible %4d | grasps w/ compat %d, w/ accepted %d | past withdrawal %d | by segment %s | top %s" % (
                f, x["accepted_grasps"], x["paths"], x["rejected"], x["accepted_incompatible"], x["compatible"], x["grasps_with_compatible_path"], x["grasps_with_accepted_path"], x["paths_past_withdrawal"],
                x["fail_by_segment"], list(x["fail_share"].items())[:5]))
            print("      accepted by theta/sequencing/class:", x["accepted_by_theta_sequencing_class"])
            for key in ("best_compatible", "best_accepted"):
                b = x[key]
                if b and (key == "best_compatible" or not x["best_compatible"]):
                    fr = b["fragility"] or {}
                    print("      %s: grasp tilt %d az %d %s | yaw %d dx %.2f theta %d %s phi %d withdraw %.3f rise %.3f | arm %.4f %s | cup %.4f %s | jm %.3f | ik %.5f/%.5f jstep %.3f | cup by seg %s | hang: lever %.3f m torque %.1f mNm far %.3f" % (
                        key, b["tilt_deg"], b["azimuth_deg"], b["roll"], b["yaw_deg"], b["dx_m"], b["theta_deg"], b["sequencing"], b["phi_deg"], b["withdraw_m"], b["rise_m"], b["min_arm_clear_m"], b["arm_pair"][1][-20:],
                        b["min_cup_clear_m"], b["cup_pair"][1][-20:], b["min_joint_margin_rad"], b["max_ik_pos_err_m"], b["max_ik_rot_err_rad"], b["max_joint_step_rad"], {k: round(v, 4) for k, v in b["min_cup_clear_by_segment"].items()},
                        fr.get("com_lever_arm_m", 0), fr.get("gravity_torque_about_pinch_mNm", 0), fr.get("farthest_cup_point_from_grip_site_m", 0)))


if __name__ == "__main__":
    main(sys.argv[1])
