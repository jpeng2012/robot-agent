#!/usr/bin/env python3
"""F043 Phase 1 analysis (evaluation-only, uncommitted; offline: reads the screen results, no simulator).

  python f043_p1_analysis.py <traces dir name>      (robocasa env python, -I)   -> traces/<dir>/summary.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = list(range(20))
KEEP = ("cand", "tilt_deg", "azimuth_deg", "roll", "xy", "axis", "depth_m", "under_counter", "grasp_site", "approach_axis", "retention_plausible", "path_min_arm_clear_m", "path_arm_pair",
        "path_min_joint_margin_rad", "finger_clear_m", "finger_pair", "wrist_clear_m", "wrist_pair", "fingertip_above_floor_m", "closing_asymmetry_m", "pad_normal_alignment", "closure_gap_m")


def fam(x):
    b = x["best"]
    return {"L1": x["L1"], "L2": x["L2"], "L3": x["L3"], "grasp_points": x["grasp_points"], "grasp_points_under_counter": x["grasp_points_under_counter"], "evaluations": x["evaluations"],
            "n_L1": x["n_L1"], "n_L2": x["n_L2"], "n_L3": x["n_L3"], "n_L3_retention_plausible": x["n_L3_retention_plausible"], "n_L3_under_counter": x["n_L3_under_counter"],
            "furthest_level": x["furthest_level"], "first_failed_constraint": x["first_failed_constraint"], "nearest_clearance_miss": x["nearest_clearance_miss"],
            "best": None if b is None else {k: b.get(k) for k in KEEP},
            "L3_by_tilt": {str(t): sum(1 for r in x["records"] if r["L3"] and r["tilt_deg"] == t) for t in sorted({r["tilt_deg"] for r in x["records"]})},
            "L1_fail_counts": _fails(x["records"], lambda r: not r["L1"]), "L2_fail_counts": _fails(x["records"], lambda r: r["L1"] and not r["L2"]),
            "L3_fail_counts": _fails(x["records"], lambda r: r["L2"] and not r["L3"])}


def _fails(recs, sel):
    out = {}
    for r in recs:
        if sel(r) and r["fail"]:
            k = f"{r['fail']['segment']}:{r['fail']['reason']}"
            if r["fail"]["reason"] in ("arm_clearance", "contact"):
                d = r["fail"].get("detail")
                tgt = d["pair"][1] if isinstance(d, dict) else str(d).split("~")[-1]
                k += ":" + ("counter" if "counter" in tgt else "drawer_front" if "door" in tgt else "drawer" if "stack" in tgt else "cup" if "obj" in tgt or "cup" in str(d) else "other")
            out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1])[:6])


def main(name):
    out = ROOT / "traces" / name
    rows, raw = [], {}
    p0 = json.loads((ROOT / "traces/f043_p0_v1/summary.json").read_text())
    p0rows = {r["seed"]: r for r in p0["rows"]}
    for s in SEEDS:
        p = out / f"seed_{s}.json"
        r = json.loads(p.read_text())
        raw[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        if "error" in r:
            rows.append({"seed": s, "error": r["error"][-400:]})
            continue
        A, Bf = fam(r["A"]), fam(r["B"])
        rows.append({"seed": s, "model": r["model"].split("/")[0], "drawer": r["drawer"], "base_xy": r["base"][:2], "cup_length_m": r["cup"]["length_m"], "cup_under_counter_m": r["cup_under_counter_m"],
                     "exposed_share": r["cup"]["exposed_vertex_share"], "cup_y": [r["cup"]["y_min"], r["cup"]["y_max"]], "lip_y": r["opening"]["counter_lip_y"],
                     "phase0_levels_registered": [p0rows[s]["L1"], p0rows[s]["L2"], p0rows[s]["L3"]], "phase0_class": p0rows[s]["class"], "A": A, "B": Bf,
                     "union": r["union"], "recovered_L3": bool(Bf["L3"] and not A["L3"]), "recovered_L1": bool(Bf["L1"] and not A["L1"]), "wall_s": r["wall_s"], "env_timestep": r["env_timestep"]})
    ok = [r for r in rows if "error" not in r]
    cov = {f: {lv: [r["seed"] for r in ok if (r[f][lv] if f != "union" else r["union"][lv])] for lv in ("L1", "L2", "L3")} for f in ("A", "B", "union")}
    agg = {"scenes": len(rows), "built": len(ok), "coverage": {f: {lv: len(v) for lv, v in d.items()} for f, d in cov.items()}, "coverage_seeds": cov,
           "phase0_registered_levels": {lv: sum(r["phase0_levels_registered"][i] for r in ok) for i, lv in enumerate(("L1", "L2", "L3"))},
           "recovered_L3_scenes": [r["seed"] for r in ok if r["recovered_L3"]], "recovered_L1_scenes": [r["seed"] for r in ok if r["recovered_L1"]],
           "lost_vs_phase0": [r["seed"] for r in ok if r["phase0_levels_registered"][2] and not r["A"]["L3"]],
           "evaluations": {"A": sum(r["A"]["evaluations"] for r in ok), "B": sum(r["B"]["evaluations"] for r in ok)},
           "B_L3_under_counter_scenes": [r["seed"] for r in ok if r["B"]["n_L3_under_counter"]], "any_env_step": any(r["env_timestep"] for r in ok)}
    # remaining failures and base-vs-approach indicator
    rem = [r for r in ok if not r["union"]["L3"]]
    tax = {}
    for r in rem:
        lvl = max(r["A"]["furthest_level"], r["B"]["furthest_level"])
        src = r["B"] if r["B"]["furthest_level"] >= r["A"]["furthest_level"] else r["A"]
        key = {0: "no reachable pre-grasp (L1)", 1: "no collision-free gripper placement (L2)", 2: "no valid two-pad closure (L3)"}[lvl]
        tax.setdefault(key, []).append({"seed": r["seed"], "first_failed": src["first_failed_constraint"], "nearest_clearance_miss": src["nearest_clearance_miss"]})
    base = [np.array(r["base_xy"]) for r in ok]
    ind = {"L1_fail_reasons_all_scenes_B": {}, "L2_fail_reasons_all_scenes_B": {}}
    for r in ok:
        for k, v in r["B"]["L1_fail_counts"].items():
            ind["L1_fail_reasons_all_scenes_B"][k] = ind["L1_fail_reasons_all_scenes_B"].get(k, 0) + v
        for k, v in r["B"]["L2_fail_counts"].items():
            ind["L2_fail_reasons_all_scenes_B"][k] = ind["L2_fail_reasons_all_scenes_B"].get(k, 0) + v
    for k in ind:
        ind[k] = dict(sorted(ind[k].items(), key=lambda kv: -kv[1])[:8])
    res = {"registration_sha256": hashlib.sha256((out / "registration.json").read_bytes()).hexdigest(), "raw_sha256": raw, "aggregate": agg, "remaining_failure_taxonomy": tax, "indicators": ind, "rows": rows}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(agg))
    for r in rows:
        if "error" in r:
            print(r)
            continue
        f = lambda x: "%d%d%d" % (x["L1"], x["L2"], x["L3"])
        b = r["B"]["best"] or r["A"]["best"]
        print("%2d %-15s under %.3f exp %.2f | P0 %s | A %s (%d ev, %d L3) | B %s (%d pts/%d uc, %d ev, L1 %d L2 %d L3 %d, uc-L3 %d) %s | best %s | Bfail %s near %s | %.0fs" % (
            r["seed"], r["model"], r["cup_under_counter_m"], r["exposed_share"], "".join(str(int(x)) for x in r["phase0_levels_registered"]), f(r["A"]), r["A"]["evaluations"], r["A"]["n_L3"],
            f(r["B"]), r["B"]["grasp_points"], r["B"]["grasp_points_under_counter"], r["B"]["evaluations"], r["B"]["n_L1"], r["B"]["n_L2"], r["B"]["n_L3"], r["B"]["n_L3_under_counter"], r["B"]["L3_by_tilt"],
            None if b is None else ("t%d az%d %s uc%d clr %.4f fing %.4f wrist %.4f jm %.3f tip %.3f ret %s" % (b["tilt_deg"], b["azimuth_deg"], b["roll"], b["under_counter"], b["path_min_arm_clear_m"], b["finger_clear_m"],
                                                                                                             b["wrist_clear_m"], b["path_min_joint_margin_rad"], b["fingertip_above_floor_m"], b["retention_plausible"])),
            list(r["B"]["first_failed_constraint"].items())[:2], None if not r["B"]["nearest_clearance_miss"] else (round(r["B"]["nearest_clearance_miss"]["m"] * 1e3, 1), r["B"]["nearest_clearance_miss"]["pair"][1][-16:]),
            r["wall_s"]["total"]))
    print(json.dumps(tax)[:3000])
    print(json.dumps(ind))
    for r in ok:
        print(r["seed"], "B L1fail", r["B"]["L1_fail_counts"], "| L2fail", r["B"]["L2_fail_counts"], "| A L1fail", r["A"]["L1_fail_counts"])


if __name__ == "__main__":
    main(sys.argv[1])
