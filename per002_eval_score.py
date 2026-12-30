#!/usr/bin/env python3
"""PER002 independent evaluation, scoring side: the only place the privileged geometry (truth.json) is read.

  <VABAR python> per002_eval_score.py <render_root> <estimates.json> <scores.json> <summary.json> [stratum ...]   default: A B

Definitions (frozen with the protocol):
  observation          one object in one camera frame of one scene. Views of the same scene are NOT independent samples.
  independent unit     ring and relative measures: a (scene, wrench) pair. Shank: a distinct (hook, camera, hook image);
                       the hook does not move, so frames in which its image is identical count once.
  shank references     `declared`: the asset record's shank feature (what the task's evaluator reads).
                       `visible`: the centroid line of the straight arm of the rendered mesh (docs/per002/shank_axis_investigation.json).
                       Every shank and relative error is reported against both; `declared` is the primary reference.
  conditions           unknown dimension: ring_M0, ring_M1, hook_M1.  known dimension: the two *_declared_* variants.
  scene-level pair     for a (scene, wrench): the available ring estimate and the available estimate of its assigned hook
                       from the cameras with the smallest object_mm_per_px (a rule that uses no truth)."""
import json
import sys
from pathlib import Path

import numpy as np

import per002_score as S

PAIR = {"wrench_1": "wrench_hook_1", "ring_spanner_17": "wrench_hook_1", "ring_spanner_19": "wrench_hook_2"}    # the tasks' own assignments
RING_METHODS, HOOK_METHODS = ("ring_M0", "ring_M1", "ring_M1_declared_thickness"), ("hook_M1", "hook_M1_declared_radius")
COMBOS = {"M0_ring+M1_shank (unknown dimension)": ("ring_M0", "hook_M1"), "M1 (unknown dimension)": ("ring_M1", "hook_M1"), "M1 (known dimension)": ("ring_M1_declared_thickness", "hook_M1_declared_radius")}
DIST_BINS, ANGLE_BINS = ((0.0, 0.4), (0.4, 0.7), (0.7, 9.0)), ((0, 30), (30, 60), (60, 90.01))
OBJECTIVE_MEDIAN_MM, OBJECTIVE_P95_MM = 2.0, 4.0


def camera_class(cam):
    if cam.startswith(("ring_d", "hook_d")):
        return f"declared fixed, {int(cam.split('_d')[1][:2]) / 100:.1f} m"
    if cam.startswith("eye_in_hand"):
        return "wrist, near-hook posture" if cam.endswith(("_P1", "_P2")) else "wrist, home posture"
    return "task fixed"


def dist(x):
    x = np.abs(np.asarray([v for v in x if v is not None], dtype=np.float64))
    return None if len(x) == 0 else {"n": int(len(x)), "median": round(float(np.median(x)), 3), "p95": round(float(np.percentile(x, 95)), 3), "max": round(float(x.max()), 3)}


def within(x, denominator):
    x = np.abs(np.asarray([v for v in x if v is not None], dtype=np.float64))
    return {"of": int(denominator), "available": int(len(x)), "within_2mm": int((x <= 2.0).sum()), "within_4mm": int((x <= 4.0).sum()),
            "share_within_2mm": round(float((x <= 2.0).sum()) / denominator, 3) if denominator else None, "share_within_4mm": round(float((x <= 4.0).sum()) / denominator, 3) if denominator else None}


def bin_of(v, bins):
    return next((f"{a:g} to {b:g}" for a, b in bins if a <= v < b), "outside")


def score(render_root, est, stratum):
    d = Path(render_root) / stratum
    meta, truth = json.loads((d / "meta.json").read_text()), json.loads((d / "truth.json").read_text())
    rings, hooks, rel, units = [], [], [], []
    for scene in meta["scenes"]:
        cams, tr = est[scene], truth["scenes"][scene]["rings"]
        for cam, e in cams.items():
            pos = np.array(meta["camera_pose"][scene][cam]["position"])
            for w, x in e["rings"].items():
                c, n = np.array(tr[w]["center"]), np.array(tr[w]["normal"])
                row = {"scene": scene, "wrench": w, "camera": cam, "class": camera_class(cam), "visible": x["px"] > 0, "px": x["px"], "mm_per_px": x["object_mm_per_px"], "distance_m": round(float(np.linalg.norm(pos - c)), 4),
                       "view_angle_deg": round(S.angle(pos - c, n), 2), "methods": {}}
                for m in RING_METHODS:
                    y = x[m]
                    row["methods"][m] = {"available": True, **S.ring_score(y, tr[w]), **{k: y[k] for k in ("arc_coverage_deg", "rim_inliers", "wall_inliers", "visible_wall_depth", "hole_px") if k in y}} if y["available"] else {"available": False, "rejected": y["rejected"]}
                rings.append(row)
            for h, x in e["hooks"].items():
                sh = truth["shanks"][h]
                refs = {"declared": sh["declared"], "visible": {"axis": sh["visible"]["axis"], "radius": sh["declared"]["radius"]}}
                row = {"scene": scene, "hook": h, "camera": cam, "class": camera_class(cam), "visible": x["px"] > 0, "px": x["px"], "mm_per_px": x["object_mm_per_px"], "digest": x["observation_digest"],
                       "distance_m": round(float(np.linalg.norm(pos - np.array(sh["declared"]["axis"][0]))), 4), "methods": {}}
                for m in HOOK_METHODS:
                    y = x[m]
                    row["methods"][m] = {"available": True, **{r: S.hook_score(y, refs[r]) for r in refs}, **{k: y[k] for k in ("rod_points", "segment_length", "candidates", "selected_by", "cylinder_residual_rms_mm") if k in y}} if y["available"] else {"available": False, "rejected": y["rejected"]}
                hooks.append(row)
            for w in e["rings"]:
                h = PAIR[w]
                row = {"scene": scene, "wrench": w, "hook": h, "camera": cam, "class": camera_class(cam), "both_visible": e["rings"][w]["px"] > 0 and e["hooks"][h]["px"] > 0, "combos": {}}
                for name, (rk, hk) in COMBOS.items():
                    a, b = e["rings"][w][rk], e["hooks"][h][hk]
                    row["combos"][name] = {r: S.relative_score(a, b, {"ring": tr[w], "shank": {"axis": truth["shanks"][h][r]["axis"]}})["ring_to_tip_error_mm"] for r in ("declared", "visible")} if a["available"] and b["available"] else None
                rel.append(row)
        for w in meta["wrenches"]:
            h, unit = PAIR[w], {"scene": scene, "wrench": w, "hook": PAIR[w], "ring_cameras": {}, "hook_cameras": {}, "combos": {}}
            finest = lambda kind, name, key: min(((e[kind][name]["object_mm_per_px"], cam) for cam, e in cams.items() if e[kind][name][key]["available"]), default=(None, None))[1]   # noqa: E731
            for m in RING_METHODS:
                unit["ring_cameras"][m] = sum(1 for e in cams.values() if e["rings"][w][m]["available"])
            for m in HOOK_METHODS:
                unit["hook_cameras"][m] = sum(1 for e in cams.values() if e["hooks"][h][m]["available"])
            for name, (rk, hk) in COMBOS.items():
                rc, hc = finest("rings", w, rk), finest("hooks", h, hk)
                unit["combos"][name] = None if rc is None or hc is None else {"ring_camera": rc, "hook_camera": hc, **{r: S.relative_score(cams[rc]["rings"][w][rk], cams[hc]["hooks"][h][hk], {"ring": tr[w], "shank": {"axis": truth["shanks"][h][r]["axis"]}})["ring_to_tip_error_mm"] for r in ("declared", "visible")},
                                                                                "ring_center_error_mm": S.ring_score(cams[rc]["rings"][w][rk], tr[w])["center_error_mm"]}
            unit["same_camera_pair_cameras"] = {name: sum(1 for e in cams.values() if e["rings"][w][rk]["available"] and e["hooks"][h][hk]["available"]) for name, (rk, hk) in COMBOS.items()}
            units.append(unit)
    return {"meta": {"cameras": meta["cameras"], "scenes": meta["scenes"], "wrenches": meta["wrenches"], "hooks": meta["hooks"], "render_s": meta["render_s"], "gpu_mib": meta["gpu_mib"]}, "rings": rings, "hooks": hooks, "relative": rel, "units": units,
            "runtime_s": [e["runtime_s"] for cams in est.values() for e in cams.values()]}


def rejections(rows, m):
    out = {}
    for r in rows:
        x = r["methods"][m]
        if not x["available"]:
            key = x["rejected"].split("(")[0].strip()
            key = "inner profile seen over too small an arc" if key.startswith("inner profile") else "too few rim and wall points" if key.endswith("rim and wall points") else "too few hook points" if key.endswith("hook points") else key
            out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def ring_block(rows, m):
    ok = [r["methods"][m] for r in rows if r["methods"][m]["available"]]
    vis = sum(1 for r in rows if r["visible"])
    return {"observations": len(rows), "visible": vis, "available": len(ok), **{k: dist([x.get(k) for x in ok]) for k in ("center_error_mm", "in_plane_error_mm", "along_normal_error_mm", "normal_error_deg", "radius_error_mm")},
            "center_within_of_all_observations": within([x["center_error_mm"] for x in ok], len(rows)), "center_within_of_visible_observations": within([x["center_error_mm"] for x in ok], vis)}


def hook_block(rows, m):
    ok = [r["methods"][m] for r in rows if r["methods"][m]["available"]]
    vis = sum(1 for r in rows if r["visible"])
    out = {"observations": len(rows), "visible": vis, "available": len(ok)}
    for ref in ("declared", "visible"):
        out[f"against_{ref}"] = {**{k: dist([x[ref][k] for x in ok]) for k in ("axis_position_error_mm", "axis_angle_error_deg", "radius_error_mm", "tip_error_mm")},
                                 "axis_position_within_of_all_observations": within([x[ref]["axis_position_error_mm"] for x in ok], len(rows)), "axis_position_within_of_visible_observations": within([x[ref]["axis_position_error_mm"] for x in ok], vis)}
    return out


def summarise(sc):
    rings, hooks, rel, units = sc["rings"], sc["hooks"], sc["relative"], sc["units"]
    seen, uhooks = set(), []
    for r in hooks:                                                       # one row per distinct hook image
        key = (r["hook"], r["camera"], r["digest"])
        if key not in seen:
            seen.add(key)
            uhooks.append(r)
    out = {"counts": {"scenes": len(sc["meta"]["scenes"]), "cameras": len(sc["meta"]["cameras"]), "ring_observations": len(rings), "ring_units_scene_wrench": len(units), "hook_observations": len(hooks), "hook_distinct_observations": len(uhooks)},
           "ring": {m: ring_block(rings, m) for m in RING_METHODS}, "ring_by_wrench": {w: {m: ring_block([r for r in rings if r["wrench"] == w], m) for m in RING_METHODS} for w in sc["meta"]["wrenches"]},
           "shank_all_frames": {m: hook_block(hooks, m) for m in HOOK_METHODS}, "shank_distinct_observations": {m: hook_block(uhooks, m) for m in HOOK_METHODS},
           "rejections": {**{m: rejections(rings, m) for m in RING_METHODS}, **{m: rejections(uhooks, m) for m in HOOK_METHODS}}}
    # paired M0 / M1 on observations where both returned an estimate
    both = [(r["methods"]["ring_M0"]["center_error_mm"], r["methods"]["ring_M1"]["center_error_mm"]) for r in rings if r["methods"]["ring_M0"]["available"] and r["methods"]["ring_M1"]["available"]]
    pr = [(r["combos"]["M0_ring+M1_shank (unknown dimension)"]["declared"], r["combos"]["M1 (unknown dimension)"]["declared"]) for r in rel if r["combos"]["M0_ring+M1_shank (unknown dimension)"] and r["combos"]["M1 (unknown dimension)"]]
    paired = lambda p: None if not p else {"n": len(p), "M0_median": round(float(np.median([a for a, _ in p])), 3), "M1_median": round(float(np.median([b for _, b in p])), 3),   # noqa: E731
                                           "median_of_M0_minus_M1": round(float(np.median([a - b for a, b in p])), 3), "M1_smaller_in": sum(1 for a, b in p if b < a)}
    out["paired_M0_M1"] = {"ring_center_error_mm": paired(both), "relative_ring_to_tip_error_mm_same_camera": paired(pr),
                           "only_M0_available": sum(1 for r in rings if r["methods"]["ring_M0"]["available"] and not r["methods"]["ring_M1"]["available"]), "only_M1_available": sum(1 for r in rings if r["methods"]["ring_M1"]["available"] and not r["methods"]["ring_M0"]["available"])}
    # relative ring-to-tip
    out["relative"] = {}
    for name in COMBOS:
        same = [r["combos"][name] for r in rel if r["combos"][name]]
        u = [x["combos"][name] for x in units if x["combos"][name]]
        out["relative"][name] = {"same_camera": {"observations": len(rel), "both_objects_visible": sum(1 for r in rel if r["both_visible"]), "pairs": len(same),
                                                 **{ref: {**(dist([x[ref] for x in same]) or {}), "of_all_observations": within([x[ref] for x in same], len(rel)), "of_observations_with_both_visible": within([x[ref] for x in same], sum(1 for r in rel if r["both_visible"]))} for ref in ("declared", "visible")}},
                                 "scene_level_finest_pair": {"units": len(units), "units_with_a_pair": len(u), **{ref: {**(dist([x[ref] for x in u]) or {}), "of_all_units": within([x[ref] for x in u], len(units))} for ref in ("declared", "visible")},
                                                             "ring_center_error_mm": dist([x["ring_center_error_mm"] for x in u]), "units_with_a_same_camera_pair": sum(1 for x in units if x["same_camera_pair_cameras"][name] > 0)}}
    # availability
    cams, scenes = sc["meta"]["cameras"], sc["meta"]["scenes"]
    out["availability_by_camera"] = {c: {"class": camera_class(c), **{m: f"{sum(1 for r in rings if r['camera'] == c and r['methods'][m]['available'])}/{sum(1 for r in rings if r['camera'] == c and r['visible'])}/{sum(1 for r in rings if r['camera'] == c)}" for m in ("ring_M0", "ring_M1")},
                                         "hook_M1": f"{sum(1 for r in hooks if r['camera'] == c and r['methods']['hook_M1']['available'])}/{sum(1 for r in hooks if r['camera'] == c and r['visible'])}/{sum(1 for r in hooks if r['camera'] == c)}",
                                         "joint_M1": f"{sum(1 for r in rel if r['camera'] == c and r['combos']['M1 (unknown dimension)'])}/{sum(1 for r in rel if r['camera'] == c and r['both_visible'])}/{sum(1 for r in rel if r['camera'] == c)}",
                                         "ring_M1_center_error_mm": dist([r["methods"]["ring_M1"]["center_error_mm"] for r in rings if r["camera"] == c and r["methods"]["ring_M1"]["available"]]),
                                         "hook_M1_axis_position_declared_mm": dist([r["methods"]["hook_M1"]["declared"]["axis_position_error_mm"] for r in uhooks if r["camera"] == c and r["methods"]["hook_M1"]["available"]]),
                                         "hook_M1_axis_position_visible_mm": dist([r["methods"]["hook_M1"]["visible"]["axis_position_error_mm"] for r in uhooks if r["camera"] == c and r["methods"]["hook_M1"]["available"]])} for c in cams}
    out["availability_by_camera"]["_format"] = "available / object visible / all frames"
    out["availability_by_unit"] = [{"scene": x["scene"], "wrench": x["wrench"], "ring_M0_cameras": x["ring_cameras"]["ring_M0"], "ring_M1_cameras": x["ring_cameras"]["ring_M1"], "hook_M1_cameras": x["hook_cameras"]["hook_M1"],
                                    "same_camera_M1_pairs": x["same_camera_pair_cameras"]["M1 (unknown dimension)"], "finest_pair_M1": x["combos"]["M1 (unknown dimension)"]} for x in units]
    out["joint_availability"] = {name: {"units": len(units), "units_with_ring_and_hook_estimate_any_cameras": sum(1 for x in units if x["combos"][name]), "units_with_both_in_one_camera": sum(1 for x in units if x["same_camera_pair_cameras"][name] > 0),
                                        "units_without_ring_estimate": sum(1 for x in units if x["ring_cameras"][COMBOS[name][0]] == 0), "units_without_hook_estimate": sum(1 for x in units if x["hook_cameras"][COMBOS[name][1]] == 0)} for name in COMBOS}
    # error and availability against viewpoint and distance
    def ring_group(key):
        g = {}
        for r in rings:
            g.setdefault(key(r), []).append(r)
        return {k: {"observations": len(v), "visible": sum(1 for r in v if r["visible"]), **{m: {"available": sum(1 for r in v if r["methods"][m]["available"]), "center_error_mm": dist([r["methods"][m]["center_error_mm"] for r in v if r["methods"][m]["available"]])} for m in ("ring_M0", "ring_M1")}} for k, v in sorted(g.items())}

    def hook_group(key):
        g = {}
        for r in uhooks:
            g.setdefault(key(r), []).append(r)
        return {k: {"distinct_observations": len(v), "visible": sum(1 for r in v if r["visible"]), "available": sum(1 for r in v if r["methods"]["hook_M1"]["available"]),
                    **{f"axis_position_{ref}_mm": dist([r["methods"]["hook_M1"][ref]["axis_position_error_mm"] for r in v if r["methods"]["hook_M1"]["available"]]) for ref in ("declared", "visible")},
                    "axis_angle_deg": dist([r["methods"]["hook_M1"]["declared"]["axis_angle_error_deg"] for r in v if r["methods"]["hook_M1"]["available"]]), "radius_error_mm": dist([r["methods"]["hook_M1"]["declared"]["radius_error_mm"] for r in v if r["methods"]["hook_M1"]["available"]])} for k, v in sorted(g.items())}
    out["by_viewpoint"] = {"ring_by_camera_class": ring_group(lambda r: r["class"]), "ring_by_distance_m": ring_group(lambda r: bin_of(r["distance_m"], DIST_BINS)), "ring_by_angle_between_ring_axis_and_line_of_sight_deg": ring_group(lambda r: bin_of(r["view_angle_deg"], ANGLE_BINS)),
                           "shank_by_camera_class": hook_group(lambda r: r["class"]), "shank_by_distance_m": hook_group(lambda r: bin_of(r["distance_m"], DIST_BINS))}
    out["runtime"] = {"estimation_s_per_frame_all_five_calls": dist(sc["runtime_s"]), "render_s_per_render": dist(sc["meta"]["render_s"]), "gpu_mib_max": max([x for x in sc["meta"]["gpu_mib"] if x is not None], default=None)}
    # the engineering objectives (frozen): median below 2 mm and 95th percentile below 4 mm, on available estimates
    def objective(d):
        return None if not d or "median" not in d else {"median_mm": d["median"], "p95_mm": d["p95"], "n": d["n"], "met": bool(d["median"] < OBJECTIVE_MEDIAN_MM and d["p95"] < OBJECTIVE_P95_MM)}
    out["objectives"] = {}
    for label, ring_m, combo in (("unknown dimension", "ring_M1", "M1 (unknown dimension)"), ("known dimension", "ring_M1_declared_thickness", "M1 (known dimension)")):
        for ref in ("declared", "visible"):
            R = out["relative"][combo]
            out["objectives"][f"{label}, {ref} shank reference"] = {"E1_ring_center_all_available_observations": objective(out["ring"][ring_m]["center_error_mm"]), "E2_relative_same_camera": objective(R["same_camera"][ref]),
                                                                    "E3_relative_scene_level_finest_pair": objective(R["scene_level_finest_pair"][ref]), "share_of_all_units_within_2mm_and_4mm_E3": [R["scene_level_finest_pair"][ref]["of_all_units"]["share_within_2mm"], R["scene_level_finest_pair"][ref]["of_all_units"]["share_within_4mm"]]}
    return out


def main(render_root, est_path, score_path, summary_path, strata):
    est = json.loads(Path(est_path).read_text())["strata"]
    scores = {s: score(render_root, est[s], s) for s in strata}
    summary = {"note": "strata are never pooled. A: pose and viewpoint generalization (development wrench and hook). B: object-shape generalization (two other wrenches, hook at other stations; hook geometry does not vary).",
               "strata": {s: summarise(scores[s]) for s in strata}}
    Path(score_path).write_text(json.dumps(scores, indent=1) + "\n")
    Path(summary_path).write_text(json.dumps(summary, indent=1) + "\n")
    for s in strata:
        print(s, json.dumps({k: summary["strata"][s][k] for k in ("counts", "objectives", "joint_availability")}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    main(*sys.argv[1:5], sys.argv[5:] or ["A", "B"])
