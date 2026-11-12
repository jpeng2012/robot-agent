#!/usr/bin/env python3
"""F043 Phase 5 candidate selection (evaluation-only, uncommitted; offline: reads Phase 3/4 results, no simulator).

  python f043_p5_select.py <out.json>      (robocasa env python, -I)

Rule (fixed before any dynamic trial; no replacement after a dynamic failure):
  primary seeds 7, 15, 16: among TOP-DOWN (family A) Phase 4 grasps with plausible retention whose best monitor-compatible
     pitch path is IK-continuous (largest joint step between IK substeps <= 0.10 rad), the one maximising
     (min(arm clearance, carried-cup clearance), joint margin); its best compatible path is the candidate.
  control 9: the Phase 3 best monitor-compatible coupled path (same ranking over all Phase 3 grasps with plausible retention).
  control 18a: the original F042 trajectory (grasp 0 roll_a, lift 0.04 m, yaw 30 deg, lateral -0.06 m).
  control 18b: seed 18's Phase 4 top-down pitch path chosen by the primary rule (separates the pitch executor from cup weight).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONT = 0.10
rank = lambda b: (min(b["min_arm_clear_m"], b["min_cup_clear_m"]), b["min_joint_margin_rad"])
GK = ("family", "cand", "tilt_deg", "azimuth_deg", "roll", "grasp_site", "approach_axis")


def pick_pitch(seed):
    r = json.loads((ROOT / f"traces/f043_p4_v1/seed_{seed}.json").read_text())
    pool = [g for g in r["families"]["A"]["grasps"] if g["best_compatible"] and g["retention_plausible"]]
    cont = [g for g in pool if g["best_compatible"]["measure"]["max_joint_step_rad"] <= CONT]
    g = max(cont, key=lambda g: rank(g["best_compatible"]))
    b = g["best_compatible"]
    return {"seed": seed, "kind": "pitch", "grasp": {k: g[k] for k in GK}, "path": {k: b[k] for k in ("yaw_deg", "dx_m", "theta_deg", "sequencing", "phi_deg")},
            "recorded": {k: b[k] for k in ("min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad", "withdraw_m", "rise_m", "final_lift_m")} | {"max_joint_step_rad": b["measure"]["max_joint_step_rad"]},
            "selection": {"top_down_grasps_with_compatible_path": len(pool), "of_which_ik_continuous": len(cont), "rejected_for_discontinuity": [[x["cand"], x["roll"], x["best_compatible"]["measure"]["max_joint_step_rad"]] for x in pool if x not in cont]},
            "source": f"traces/f043_p4_v1/seed_{seed}.json"}


def pick_coupled(seed):
    r = json.loads((ROOT / f"traces/f043_p3_v1/seed_{seed}.json").read_text())
    pool = [g for n in "AB" for g in r["families"][n]["grasps"] if g["best_compatible"] and g["retention_plausible"]]
    g = max(pool, key=lambda g: rank(g["best_compatible"]))
    b = g["best_compatible"]
    return {"seed": seed, "kind": "coupled", "grasp": {k: g[k] for k in GK}, "path": {k: b[k] for k in ("yaw_deg", "dx_m", "phi_deg")},
            "recorded": {k: b[k] for k in ("min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad", "withdraw_m", "rise_m", "final_lift_m")} | {"max_joint_step_rad": b["measure"]["max_joint_step_rad"]},
            "selection": {"grasps_with_compatible_path": len(pool), "note": "all Phase 3 compatible paths on this scene use angled grasps"}, "source": f"traces/f043_p3_v1/seed_{seed}.json"}


if __name__ == "__main__":
    c = {"7": pick_pitch(7), "15": pick_pitch(15), "16": pick_pitch(16), "9": pick_coupled(9),
         "18a": {"seed": 18, "kind": "f042", "grasp": {"family": "A", "cand": 0, "tilt_deg": 0, "azimuth_deg": 0, "roll": "roll_a"}, "path": {"lift_m": 0.04, "yaw_deg": 30, "dx_m": -0.06},
                 "recorded": {"min_arm_clear_m": 0.02732334263959491, "min_cup_clear_m": 0.03006845648437162, "min_joint_margin_rad": 0.39554425984346553}, "source": "traces/f042_e0d_v1/seed_18.json"},
         "18b": pick_pitch(18)}
    roles = {"7": "primary", "15": "primary", "16": "primary", "9": "control", "18a": "control", "18b": "control"}
    for k, v in c.items():
        v["id"], v["role"] = k, roles[k]
    Path(sys.argv[1]).write_text(json.dumps({"continuity_limit_rad": CONT, "candidates": c}, indent=1))
    for k, v in c.items():
        print(k, v["role"], v["kind"], {a: v["grasp"][a] for a in ("family", "cand", "tilt_deg", "azimuth_deg", "roll")}, v["path"], {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v["recorded"].items()}, v.get("selection"))
