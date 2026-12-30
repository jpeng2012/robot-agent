#!/usr/bin/env python3
"""F026: dataset and learnability audit for geometric strategy selection (offline; recordings only).

  <simulator env python> v2_f026_audit.py inventory <out.json>   what every attempted scene records (observed / reconstructable / missing)
  <simulator env python> v2_f026_audit.py candidates <out.json>  grasp-candidate diversity, planner funnel, selection statistics
  <simulator env python> v2_f026_audit.py strategy <out.json>    direct-withdraw vs reposition: what predicts it, with baselines
  <simulator env python> v2_f026_audit.py visual <out.json>      cup visibility per camera at the decision time (reset frame)

Scene sets: training seeds traces/v2/f004_extract (every attempted scene, also those without an episode) and validation
seeds traces/v2/f004_val_planner. Planner outputs (chosen grasp, plan parameters) are labels or descriptors here, never
proposed model inputs unless stated."""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SETS = {"train": ROOT / "traces/v2/f004_extract", "val": ROOT / "traces/v2/f004_val_planner"}
EXTRACTED = ("task_complete_native_success", "extraction_complete_placement_not_started", "stopped_during_placement")


def scenes():
    for split, root in SETS.items():
        for d in sorted(root.glob("seed_*"), key=lambda p: int(p.name.split("_")[1])):
            if (d / "collection.json").exists():
                yield split, d


def planning(c):
    return (((c.get("v1_result") or {}).get("integration") or {}).get("phases") or {}).get("planning") or {}


def label_of(c):
    return (c.get("outcome") or {}).get("label") or (c.get("v1_result") or {}).get("outcome")


def grasp_file(d):
    f = sorted((d / "grasps").glob("seed_*.json")) if (d / "grasps").exists() else []
    return json.loads(f[0].read_text()) if f else None


# ---------------------------------------------------------------------------------------------------------------------- inventory
def inventory(out):
    import v2_dataset as DS
    rows, n = [], collections.Counter()
    for split, d in scenes():
        c = json.loads((d / "collection.json").read_text())
        pl, g = planning(c), grasp_file(d)
        vids = sorted((d / "videos").glob("*.mp4")) if (d / "videos").exists() else []
        r = {"split": split, "seed": int(d.name.split("_")[1]), "outcome": label_of(c), "cameras_with_video": len(vids), "episode_recorded": (d / "episode.json").exists(),
             "robot_state_trajectory": (d / "steps.npz").exists(), "object_pose_trajectory": (d / "privileged.npz").exists(), "grasp_candidates_file": g is not None,
             "candidates": len(g["grasps"]) if g else None, "candidate_feasibility_fields": bool(g and g["grasps"] and "retention_plausible" in g["grasps"][0]) if g else False,
             "generator_funnel": bool(g and "funnel" in g), "cup_and_opening_geometry": bool(g and "cup" in g and "opening" in g), "planner_selected_grasp": bool(pl.get("chosen_grasp")),
             "planner_selected_plan_parameters": bool(pl.get("chosen_plan")), "plans_count": pl.get("plans"), "predictive_rollouts_count": pl.get("rollouts"),
             "per_candidate_plan_search_record": "search" in pl, "per_candidate_rollout_outcomes": isinstance(pl.get("rollouts"), list), "execution_trace": (d / "v1_trace.json").exists(),
             "stop_reason_recorded": bool((c.get("outcome") or {}).get("stop")) if (c.get("outcome") or {}).get("monitor_stop") else None}
        rows.append(r)
    # reset-frame check on a sample of scenes without an episode (one frame per camera)
    sample = [r for r in rows if not r["episode_recorded"] and r["cameras_with_video"] == 3][:10]
    frames = []
    for r in sample:
        d = SETS[r["split"]] / f"seed_{r['seed']}"
        frames.append([sum(1 for _ in DS.video_frames(f)) for f in sorted((d / "videos").glob("*.mp4"))])
    keys = [k for k in rows[0] if isinstance(rows[0][k], bool)]
    res = {"feature": "V2-F026", "scenes": {s: sum(r["split"] == s for r in rows) for s in SETS}, "outcomes": {s: dict(collections.Counter(r["outcome"] for r in rows if r["split"] == s)) for s in SETS},
           "coverage": {s: {k: sum(bool(r[k]) for r in rows if r["split"] == s) for k in keys} | {"three_camera_videos": sum(r["cameras_with_video"] == 3 for r in rows if r["split"] == s)} for s in SETS},
           "reset_frame_check_scenes_without_episode": {"sampled": len(frames), "frames_per_camera": frames}, "per_scene": rows}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("scenes", "outcomes", "coverage", "reset_frame_check_scenes_without_episode")}, indent=1))


# ---------------------------------------------------------------------------------------------------------------------- candidates
def candidates(out):
    rows = []
    for split, d in scenes():
        c = json.loads((d / "collection.json").read_text())
        pl, g = planning(c), grasp_file(d)
        if g is None:
            continue
        G = g["grasps"]
        ok = [x for x in G if x.get("retention_plausible")]
        r = {"split": split, "seed": int(d.name.split("_")[1]), "outcome": label_of(c), "candidates": len(G), "retention_plausible": len(ok), "funnel": g.get("funnel"), "plans": pl.get("plans"), "rollouts": pl.get("rollouts")}
        if ok:
            site = np.array([x["grasp_site"] for x in ok])
            appr = np.array([np.array(x["Rg"])[:, 2] for x in ok])
            cosm = np.clip(appr @ appr.T, -1, 1)
            r.update({"distinct_directions": len({(x["tilt_deg"], x["azimuth_deg"]) for x in ok}), "distinct_tilts": len({x["tilt_deg"] for x in ok}), "distinct_rolls": len({x["roll"] for x in ok}),
                      "distinct_kinds": len({x["kind"] for x in ok}), "distinct_depths": len({x["depth_m"] for x in ok}), "grasp_site_spread_mm": float(np.linalg.norm(site.std(0)) * 1000),
                      "grasp_site_extent_mm": float(np.linalg.norm(site.max(0) - site.min(0)) * 1000), "max_approach_angle_between_candidates_deg": float(np.degrees(np.arccos(cosm.min()))),
                      "route_min_arm_clear_mm_range": [float(min(x["route_min_arm_clear_m"] for x in ok) * 1000), float(max(x["route_min_arm_clear_m"] for x in ok) * 1000)]})
        ch = pl.get("chosen_grasp")
        if ch:
            cp = pl.get("chosen_plan") or {}
            fam = cp.get("family_path") or {}
            r["chosen"] = {"tilt_deg": ch["tilt_deg"], "azimuth_deg": ch["azimuth_deg"], "roll": ch["roll"], "kind": ch["kind"], "depth_m": ch["depth_m"], "plan_kind": cp.get("kind"), "final_yaw_deg": cp.get("final_yaw_deg"),
                           "family_dx_m": fam.get("dx_m"), "family_yaw_deg": fam.get("yaw_deg"), "sequencing": fam.get("sequencing"), "margin_mm": (cp.get("margin_m") or 0) * 1000, "plan_index_gi": cp.get("gi")}
        rows.append(r)
    def dist(v):
        v = np.array([x for x in v if x is not None], float)
        return {"n": int(len(v)), "min": float(v.min()), "p10": float(np.percentile(v, 10)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(v.max())} if len(v) else None
    res = {"feature": "V2-F026", "scenes_with_candidate_file": len(rows), "summary": {}, "per_scene": rows}
    for split in SETS:
        rs = [r for r in rows if r["split"] == split]
        pl = [r for r in rs if r["plans"] is not None]
        ch = [r for r in rs if "chosen" in r]
        res["summary"][split] = {
            "scenes": len(rs), "candidates": dist([r["candidates"] for r in rs]), "retention_plausible": dist([r["retention_plausible"] for r in rs]),
            "scenes_with_0_plausible": sum(r["retention_plausible"] == 0 for r in rs), "scenes_with_1_plausible": sum(r["retention_plausible"] == 1 for r in rs), "scenes_with_2_or_more_plausible": sum(r["retention_plausible"] >= 2 for r in rs),
            "distinct_directions": dist([r.get("distinct_directions") for r in rs]), "grasp_site_extent_mm": dist([r.get("grasp_site_extent_mm") for r in rs]), "max_approach_angle_deg": dist([r.get("max_approach_angle_between_candidates_deg") for r in rs]),
            "extraction_plans_found": {"0": sum(r["plans"] == 0 for r in pl), "1": sum(r["plans"] == 1 for r in pl), "2_or_more": sum((r["plans"] or 0) >= 2 for r in pl), "not_reached": len(rs) - len(pl)},
            "predictive_rollouts": dict(sorted(collections.Counter(r["rollouts"] for r in pl).items())),
            "first_plan_accepted_among_scenes_with_a_choice": sum(r["rollouts"] == 1 for r in ch), "scenes_with_a_chosen_grasp": len(ch),
            "rollouts_spent_on_rejected_candidates": int(sum(max((r["rollouts"] or 0) - (1 if "chosen" in r else 0), 0) for r in pl)),
            "chosen_tilt": dict(sorted(collections.Counter(r["chosen"]["tilt_deg"] for r in ch).items())), "chosen_roll": dict(collections.Counter(r["chosen"]["roll"] for r in ch)),
            "chosen_kind": dict(collections.Counter(r["chosen"]["kind"] for r in ch)), "chosen_plan_kind": dict(collections.Counter(r["chosen"]["plan_kind"] for r in ch)),
            "chosen_final_yaw_deg": dict(sorted(collections.Counter(r["chosen"]["final_yaw_deg"] for r in ch).items(), key=lambda kv: str(kv[0]))),
            "chosen_family_dx_m": dict(sorted(collections.Counter(r["chosen"]["family_dx_m"] for r in ch).items(), key=lambda kv: str(kv[0]))),
            "outcome_by_plausible_count": {k: dict(collections.Counter("extracted" if r["outcome"] in EXTRACTED else "not_extracted" for r in rs if lo <= r["retention_plausible"] <= hi)) for k, (lo, hi) in {"0": (0, 0), "1-5": (1, 5), "6-20": (6, 20), "21+": (21, 10 ** 6)}.items()}}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))


# ---------------------------------------------------------------------------------------------------------------------- strategy
def logistic_cv(X, y, Xh, yh, folds=5, l2=1.0):
    """L2 logistic regression (Newton), standardised on the training part; 5-fold CV accuracy on train and train->held-out."""
    def fit(Xa, ya):
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
        Z = np.c_[(Xa - mu) / sd, np.ones(len(Xa))]
        w = np.zeros(Z.shape[1])
        for _ in range(50):
            p = 1 / (1 + np.exp(-Z @ w))
            Hm = Z.T @ (Z * (p * (1 - p))[:, None]) + l2 * np.eye(Z.shape[1])
            w -= np.linalg.solve(Hm, Z.T @ (p - ya) + l2 * w)
        return lambda Xb: (np.c_[(Xb - mu) / sd, np.ones(len(Xb))] @ w > 0).astype(int)
    idx = np.random.default_rng(0).permutation(len(X))
    acc = []
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        acc.append(float((fit(X[tr], y[tr])(X[te]) == y[te]).mean()))
    return {"cv_accuracy_train": float(np.mean(acc)), "held_out_accuracy": float((fit(X, y)(Xh) == yh).mean()), "held_out_n": int(len(yh))}


def strategy(out):
    import v2_dataset as DS
    A = json.loads((ROOT / "docs/v2_f023/audit.json").read_text())
    rows = []
    for split, eps in A["episodes"].items():
        for e in eps:
            if e["onset"] is None:
                continue
            d = ROOT / e["episode"]
            c = json.loads((d / "collection.json").read_text())
            pl, g = planning(c), grasp_file(d)
            ch, cp = pl["chosen_grasp"], pl["chosen_plan"]
            fam = cp.get("family_path") or {}
            dr = json.loads((ROOT / f"traces/v2/f023/drawer/seed_{e['seed']}.json").read_text())
            u = np.array(dr["outward_world"])[:2]
            n = np.array([-u[1], u[0]])
            cup, body = np.array(dr["cup_pos_world"]), np.array(dr["drawer_body_pos_world"])
            _, S, P = DS.load_episode(d, privileged=True)
            q = P["priv.obj_quat"][0].astype(float)
            cup_yaw = float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))
            ax = np.array([np.cos(cup_yaw), np.sin(cup_yaw)])
            rows.append({"split": split, "seed": e["seed"], "reorients": bool(e["expert_activity_descriptive"]["reorients"]),
                         "reposition": {"steps": e["stabilization"]["steps"], "translation_mm": e["stabilization"]["translation_mm"], "rotation_rad": e["stabilization"]["rotation_rad"]},
                         "plan": {"kind": cp.get("kind"), "final_yaw_deg": cp.get("final_yaw_deg"), "family_dx_m": fam.get("dx_m"), "family_yaw_deg": fam.get("yaw_deg"), "sequencing": fam.get("sequencing"), "lift_dy_m": cp.get("lift_dy_m"), "margin_mm": cp["margin_m"] * 1000},
                         "grasp": {"tilt_deg": ch["tilt_deg"], "azimuth_deg": ch["azimuth_deg"], "roll_b": int(ch["roll"] == "roll_b"), "kind_joint": int(ch["kind"] == "joint"), "depth_m": ch["depth_m"],
                                   "abs_azimuth_deg": abs(((ch["azimuth_deg"] + 180) % 360) - 180), "route_min_arm_clear_mm": ch["route_min_arm_clear_m"] * 1000},
                         "scene": {"cup_lateral_mm": float((cup - body)[:2] @ n * 1000), "cup_outward_mm": float((cup - body)[:2] @ u * 1000), "cup_axis_along_drawer": float(abs(ax @ u)), "cup_axis_signed": float(ax @ n),
                                   "cup_length_mm": g["cup"]["length_m"] * 1000, "opening_depth_mm": g["opening"]["opening_depth_m"] * 1000, "candidates_plausible": sum(bool(x.get("retention_plausible")) for x in g["grasps"])},
                         "withdraw": {"distance_mm": None, "onset_outward_mm": e["onset_next10"]["outward_mm"]}, "clearance_mm": e["clearance_mm"]})
    tr, ho = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "held_out"]
    y, yh = np.array([r["reorients"] for r in tr], int), np.array([r["reorients"] for r in ho], int)
    feats = {"scene_only_before_grasp_choice": lambda r: [r["scene"][k] for k in ("cup_lateral_mm", "cup_outward_mm", "cup_axis_along_drawer", "cup_axis_signed", "cup_length_mm", "opening_depth_mm", "candidates_plausible")],
             "selected_grasp_geometry": lambda r: [r["grasp"][k] for k in ("tilt_deg", "abs_azimuth_deg", "roll_b", "kind_joint", "depth_m", "route_min_arm_clear_mm")],
             "scene_plus_selected_grasp": lambda r: [r["scene"][k] for k in ("cup_lateral_mm", "cup_outward_mm", "cup_axis_along_drawer", "cup_axis_signed", "cup_length_mm", "opening_depth_mm", "candidates_plausible")] + [r["grasp"][k] for k in ("tilt_deg", "abs_azimuth_deg", "roll_b", "kind_joint", "depth_m", "route_min_arm_clear_mm")]}
    base = {"majority_class": {"cv_accuracy_train": float(max(y.mean(), 1 - y.mean())), "held_out_accuracy": float((yh == int(y.mean() > 0.5)).mean()), "held_out_n": int(len(yh))}}
    # single-feature threshold rules chosen on training data
    stumps = {}
    for grp in ("scene", "grasp"):
        for k in tr[0][grp]:
            v, vh = np.array([r[grp][k] for r in tr], float), np.array([r[grp][k] for r in ho], float)
            best = max(((float(((v > t) == y).mean()), t, 1) for t in np.unique(v)), default=(0, 0, 1))
            best2 = max(((float(((v <= t) == y).mean()), t, -1) for t in np.unique(v)), default=(0, 0, -1))
            acc, t, sgn = max(best, best2)
            pred = (vh > t) if sgn == 1 else (vh <= t)
            stumps[f"{grp}.{k}"] = {"train_accuracy": acc, "threshold": float(t), "direction": ">" if sgn == 1 else "<=", "held_out_accuracy": float((pred == yh).mean())}
    for name, f in feats.items():
        base[f"logistic_{name}"] = logistic_cv(np.array([f(r) for r in tr], float), y, np.array([f(r) for r in ho], float), yh)
    # the planner's own plan parameters (a description of the decision itself, not an input)
    plan_rule = lambda r: bool((r["plan"]["family_dx_m"] or 0) != 0 or (r["plan"]["final_yaw_deg"] or 0) != 0)
    plan_tab = {s: dict(collections.Counter((plan_rule(r), r["reorients"]) .__str__() for r in rs)) for s, rs in (("train", tr), ("held_out", ho))}
    dx_tab = dict(collections.Counter(str((r["plan"]["family_dx_m"], r["plan"]["final_yaw_deg"], r["plan"]["kind"], r["reorients"])) for r in rows))
    reo = [r for r in rows if r["reorients"]]
    res = {"feature": "V2-F026", "episodes": {"train": len(tr), "held_out": len(ho)}, "reorient_fraction": {"train": float(y.mean()), "held_out": float(yh.mean())},
           "imitation_baselines": base, "single_feature_rules": dict(sorted(stumps.items(), key=lambda kv: -kv[1]["train_accuracy"])),
           "planner_plan_parameters_vs_observed_reposition": {"rule": "plan has a non-zero lateral shift or final yaw", "table_(rule, observed)": plan_tab, "counts_by_(dx_m, final_yaw_deg, plan_kind, reorients)": dx_tab},
           "reposition_target": {"episodes": len(reo), "observed_translation_mm_p0_p50_p100": np.percentile([r["reposition"]["translation_mm"] for r in reo], [0, 50, 100]).tolist(),
                                 "plan_dx_mm_values": dict(collections.Counter(str(None if r["plan"]["family_dx_m"] is None else round(1000 * r["plan"]["family_dx_m"])) for r in reo)),
                                 "observed_rotation_deg_vs_plan_yaw_deg": [[round(float(np.degrees(r["reposition"]["rotation_rad"])), 1), r["plan"]["final_yaw_deg"]] for r in reo]},
           "outcome_labels_for_strategy_choice": "none: every recorded episode executed exactly one strategy (the planner's); no scene has outcomes for both strategies", "per_scene": rows}
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("episodes", "reorient_fraction", "imitation_baselines", "planner_plan_parameters_vs_observed_reposition")}, indent=1, default=float))
    print(json.dumps(dict(list(res["single_feature_rules"].items())[:6]), indent=1))
    print(json.dumps({k: v for k, v in res["reposition_target"].items() if k != "observed_rotation_deg_vs_plan_yaw_deg"}))


# ---------------------------------------------------------------------------------------------------------------------- visual
def visual(out):
    """Cup pixels visible per camera (occlusion included, from the recorded per-frame counts) at the reset frame, the
    decision time of grasp and strategy selection, and at the end of lift-off. Recorded episodes only."""
    import v2_dataset as DS
    A = json.loads((ROOT / "docs/v2_f023/audit.json").read_text())
    le = {e["episode"]: e["lift_off_end"] for sp in A["episodes"].values() for e in sp}
    rows = []
    for split, d in scenes():
        if not (d / "privileged.npz").exists():
            continue
        meta, S, P = DS.load_episode(d, privileged=True)
        if "priv.obj_pixels" not in P:
            continue
        px = P["priv.obj_pixels"]
        cams = [c["id"] for c in meta["cameras"]]
        area = meta["cameras"][0]["width"] * meta["cameras"][0]["height"]
        key = str(d.relative_to(ROOT))
        r = {"split": split, "seed": meta["seed"], "cameras": cams, "image_pixels": area, "reset": px[0].tolist()}
        if key in le:
            r["lift_off_end"] = px[min(le[key], len(px) - 1)].tolist()
        rows.append(r)
    cams = rows[0]["cameras"]
    def stats(key):
        v = np.array([r[key] for r in rows if key in r], float)
        return {c: {"scenes": int(len(v)), "visible_over_50px_fraction": float((v[:, i] > 50).mean()), "visible_over_500px_fraction": float((v[:, i] > 500).mean()), "median_px": float(np.median(v[:, i])),
                    "p10_px": float(np.percentile(v[:, i], 10)), "median_share_of_image": float(np.median(v[:, i]) / rows[0]["image_pixels"])} for i, c in enumerate(cams)} | \
            {"any_camera_over_500px_fraction": float((v.max(1) > 500).mean()), "no_camera_over_50px_fraction": float((v.max(1) <= 50).mean())}
    res = {"feature": "V2-F026", "source": "priv.obj_pixels (object pixels per camera, occlusion included); recorded episodes only", "image_size": [512, 512], "at_reset": stats("reset"), "at_lift_off_end": stats("lift_off_end"),
           "not_measured": ["handle vs body pixels", "drawer opening and boundary visibility", "robot self-occlusion of the drawer", "scenes without a recorded episode (reset frames exist but no pixel counts)"], "per_scene": rows}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("at_reset", "at_lift_off_end")}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    modes = {"inventory": inventory, "candidates": candidates, "strategy": strategy, "visual": visual}
    if len(a) > 2 and a[1] in modes:
        modes[a[1]](a[2])
    else:
        sys.exit(__doc__)
