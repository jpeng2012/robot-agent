#!/usr/bin/env python3
"""PER003 scoring side: the only place the privileged geometry (truth.json) is read. Compares, per condition
(unknown / known dimension), the frozen estimator without checks (S0), with the truth-free validity checks (S1), and
with feature-specific camera selection (S2).

  <VABAR python> per003_score.py <render_dir> <estimates.json> <summary.json>

Definitions (fixed before any threshold was chosen):
  catastrophic   shank tip error above 10 mm, or axis position error above 10 mm, or direction error above 20 degrees
  inaccurate     tip or axis position error above 4 mm, or direction error above 10 degrees (includes catastrophic)
  wrong end      the estimated tip is nearer to the true attached end than to the true tip
  scene class    u: wrench on the table (hook unoccluded by it), p: ring in front of the tip, h: ring on the shank
Errors are against the declared shank feature; axis position is also given against the visible arm axis.
A distinct shank observation is a distinct (camera, estimate) result: the hook does not move."""
import json
import sys
from pathlib import Path

import numpy as np

import per002_score as S
import per003_reliable as R

CHECK_ORDER = ["min_rod_points", "radius_over_halfwidth", "min_width_px", "min_sin_view", "require_support_plane", "require_tip_farther_from_support", "max_far_gap_ratio", "forbid_tip_blocked", "max_occluded_fraction",
               "min_occupied_fraction", "max_open_fraction", "max_outside_fraction"]
OFF = {k: (False if isinstance(v, bool) else None) for k, v in R.THRESHOLDS.items()}


def dist(x):
    x = np.abs(np.asarray([v for v in x if v is not None], dtype=np.float64))
    return None if len(x) == 0 else {"n": int(len(x)), "median": round(float(np.median(x)), 3), "p95": round(float(np.percentile(x, 95)), 3), "max": round(float(x.max()), 3)}


def shank_rows(est, truth, cond):
    rows, seen = [], set()
    for scene, cams in est.items():
        for cam, f in cams.items():
            for h, x in f["hooks"].items():
                e = x[cond]
                key = (h, cam, json.dumps(e.get("tip")), e.get("rejected"), x["cheap"]["px"])
                if key in seen:
                    continue
                seen.add(key)
                row = {"scene": scene, "class": scene[0], "camera": cam, "hook": h, "visible": x["cheap"]["px"] > 0, "available": bool(e.get("available")), "valid": bool(e.get("valid")), "why": e.get("invalid_because", []), "diag": e.get("diagnostics")}
                if row["available"]:
                    sh = truth["shanks"][h]
                    d, v = S.hook_score(e, sh["declared"]), S.hook_score(e, {"axis": sh["visible"]["axis"], "radius": sh["declared"]["radius"]})
                    a0, a1, tip = np.array(sh["declared"]["axis"][0]), np.array(sh["declared"]["axis"][1]), np.array(e["tip"])
                    row.update(tip=d["tip_error_mm"], pos=d["axis_position_error_mm"], pos_visible=v["axis_position_error_mm"], ang=d["axis_angle_error_deg"], radius=d["radius_error_mm"],
                               wrong_end=bool(np.linalg.norm(tip - a1) < np.linalg.norm(tip - a0)))
                    row["catastrophic"] = bool(row["tip"] > 10 or row["pos"] > 10 or row["ang"] > 20)
                    row["inaccurate"] = bool(row["tip"] > 4 or row["pos"] > 4 or row["ang"] > 10)
                rows.append(row)
    return rows


def block(rows, visible):
    return {"estimates": len(rows), "coverage_of_visible": round(len(rows) / visible, 3) if visible else None, "tip_error_mm": dist([r["tip"] for r in rows]), "axis_position_declared_mm": dist([r["pos"] for r in rows]),
            "axis_position_visible_mm": dist([r["pos_visible"] for r in rows]), "axis_direction_deg": dist([r["ang"] for r in rows]), "catastrophic": sum(r["catastrophic"] for r in rows), "inaccurate": sum(r["inaccurate"] for r in rows),
            "wrong_end": sum(r["wrong_end"] for r in rows), "catastrophic_rate": round(sum(r["catastrophic"] for r in rows) / len(rows), 3) if rows else None,
            "usable_share_of_visible": round(sum(not r["inaccurate"] for r in rows) / visible, 3) if visible else None}


def shank_summary(rows, known):
    vis = sum(r["visible"] for r in rows)
    av = [r for r in rows if r["available"]]
    ok = [r for r in av if r["valid"]]
    out = {"distinct_observations": len(rows), "visible": vis, "S0_estimator_alone": block(av, vis), "S1_with_validity_checks": block(ok, vis),
           "estimator_refused": len([r for r in rows if r["visible"] and not r["available"]]), "checks_rejected": len(av) - len(ok),
           "of_S0_catastrophic_rejected": f"{sum(r['catastrophic'] and not r['valid'] for r in av)} of {sum(r['catastrophic'] for r in av)}",
           "of_S0_inaccurate_rejected": f"{sum(r['inaccurate'] and not r['valid'] for r in av)} of {sum(r['inaccurate'] for r in av)}",
           "of_S0_accurate_kept": f"{sum((not r['inaccurate']) and r['valid'] for r in av)} of {sum(not r['inaccurate'] for r in av)}",
           "of_S0_wrong_end_rejected": f"{sum(r['wrong_end'] and not r['valid'] for r in av)} of {sum(r['wrong_end'] for r in av)}",
           "by_scene_class": {c: {"S0": block([r for r in av if r["class"] == c], sum(r["visible"] and r["class"] == c for r in rows)), "S1": block([r for r in ok if r["class"] == c], sum(r["visible"] and r["class"] == c for r in rows))} for c in "uph"}}
    why = {}
    for r in av:
        for w in r["why"]:
            k = w.split(" below ")[0].split(" above ")[0].split(" outside ")[0]
            why[k] = why.get(k, 0) + 1
    out["rejection_reasons_counted_per_estimate"] = dict(sorted(why.items(), key=lambda kv: -kv[1]))
    # accuracy against coverage: each check alone, then the checks added one after another in a fixed order
    alone, cumulative, th = {}, [], dict(OFF)
    for k in CHECK_ORDER:
        if k == "radius_over_halfwidth" and known:
            continue
        one = [r for r in av if R.shank_validity(r["diag"], known, {**OFF, k: R.THRESHOLDS[k]})[0]]
        alone[k] = {"kept": len(one), "catastrophic": sum(r["catastrophic"] for r in one), "inaccurate": sum(r["inaccurate"] for r in one)}
        th[k] = R.THRESHOLDS[k]
        cum = [r for r in av if R.shank_validity(r["diag"], known, th)[0]]
        cumulative.append({"added": k, "kept": len(cum), "coverage_of_visible": round(len(cum) / vis, 3), "catastrophic": sum(r["catastrophic"] for r in cum), "inaccurate": sum(r["inaccurate"] for r in cum), "tip_error_p95_mm": (dist([r["tip"] for r in cum]) or {}).get("p95")})
    out["each_check_alone"], out["checks_added_in_order"] = alone, cumulative
    out["invalid_but_accurate_examples"] = [{"scene": r["scene"], "camera": r["camera"], "why": r["why"]} for r in av if not r["valid"] and not r["inaccurate"]][:12]
    out["valid_but_inaccurate"] = [{"scene": r["scene"], "camera": r["camera"], "tip": r["tip"], "pos": r["pos"], "ang": r["ang"]} for r in ok if r["inaccurate"]]
    return out


def relative(est, truth, pair, cond):
    units, same0, same1 = [], [], []
    for scene, cams in est.items():
        for w, h in pair.items():
            tr = {"ring": truth["scenes"][scene]["rings"][w]}
            err = lambda rc, hc: {ref: S.relative_score(cams[rc]["rings"][w][cond], cams[hc]["hooks"][h][cond], {**tr, "shank": {"axis": truth["shanks"][h][ref]["axis"]}})["ring_to_tip_error_mm"] for ref in ("declared", "visible")}   # noqa: E731
            for c, f in cams.items():
                if f["rings"][w][cond]["available"] and f["hooks"][h][cond].get("available"):
                    e = err(c, c)
                    same0.append(e)
                    if f["hooks"][h][cond]["valid"]:
                        same1.append(e)
            u = {"scene": scene, "wrench": w}
            for name, checked in (("S0_finest_available_pair", False), ("S2_selected_valid_pair", True)):
                sel = R.select_unit(cams, w, h, cond, checked=checked)
                u[name] = {**sel, **(err(sel["ring_camera"], sel["hook_camera"]) if sel["ring_camera"] and sel["hook_camera"] else {})}
            units.append(u)

    def unit_block(name):
        got = [u[name] for u in units if "declared" in u[name]]
        x = np.array([g["declared"] for g in got]) if got else np.zeros(0)
        return {"units": len(units), "units_with_a_pair": len(got), "declared": dist([g["declared"] for g in got]), "visible": dist([g["visible"] for g in got]), "units_within_2mm": int((x <= 2).sum()), "units_within_4mm": int((x <= 4).sum()),
                "units_above_10mm": int((x > 10).sum()), "units_without_ring": sum(u[name]["ring_camera"] is None for u in units), "units_without_shank": sum(u[name]["hook_camera"] is None for u in units),
                "expensive_calls_ring": sum(u[name]["ring_calls"] for u in units), "expensive_calls_shank": sum(u[name]["hook_calls"] for u in units), "cameras_used_ring": sorted({g["ring_camera"] for g in got}), "cameras_used_shank": sorted({g["hook_camera"] for g in got})}

    def same_block(x):
        v = np.array([e["declared"] for e in x]) if x else np.zeros(0)
        return {"pairs": len(x), "declared": dist([e["declared"] for e in x]), "visible": dist([e["visible"] for e in x]), "above_4mm": int((v > 4).sum()), "above_10mm": int((v > 10).sum())}
    return {"same_camera": {"S0": same_block(same0), "S1": same_block(same1)}, "per_unit": {n: unit_block(n) for n in ("S0_finest_available_pair", "S2_selected_valid_pair")}, "units": units}


def main(render_dir, est_path, out_path):
    d = Path(render_dir)
    meta, truth = json.loads((d / "meta.json").read_text()), json.loads((d / "truth.json").read_text())
    E = json.loads(Path(est_path).read_text())
    est = E["scenes"]
    frames = [f for cams in est.values() for f in cams.values()]
    out = {"set": meta["set"], "thresholds": E["thresholds"], "scenes": len(est), "cameras": len(meta["cameras"]), "conditions": {}}
    for cond in ("unknown", "known"):
        out["conditions"][cond] = {"shank": shank_summary(shank_rows(est, truth, cond), cond == "known"), "relative": relative(est, truth, meta["pair"], cond)}
    out["ring"] = {"frames": len(frames), "wrench_in_view": sum(f["rings"][w]["cheap"]["px"] > 0 for f in frames for w in f["rings"]), "hole_enclosed": sum(f["rings"][w]["cheap"]["hole_px"] > 0 for f in frames for w in f["rings"]),
                   "M1_available": sum(f["rings"][w]["unknown"]["available"] for f in frames for w in f["rings"])}
    n_calls = sum(1 for f in frames for h in f["hooks"].values() if h["cheap"]["px"] > 0)
    out["cost"] = {"frames": len(frames), "pixels_per_scene": int(sum(w * h for w, h in meta["camera_resolution"].values())), "render_s_per_scene_all_cameras": dist(meta["render_s"]), "gpu_mib_max": max([x for x in meta["gpu_mib"] if x is not None], default=None),
                   "cheap_view_s_per_frame": dist([h["cheap_s"] for f in frames for h in f["hooks"].values()] + [r["cheap_s"] for f in frames for r in f["rings"].values()]),
                   "ring_estimate_s_per_call": dist([r["estimate_s"] for f in frames for r in f["rings"].values() if r["cheap"]["px"] > 0]),
                   "shank_estimate_and_check_s_per_call": dist([h["estimate_and_check_s"] for f in frames for h in f["hooks"].values() if h["cheap"]["px"] > 0]), "shank_check_alone_s": dist([h["check_s"] for f in frames for h in f["hooks"].values() if "check_s" in h]),
                   "shank_calls_if_every_camera_is_estimated": n_calls}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    for cond in ("unknown", "known"):
        c = out["conditions"][cond]
        print("=====", meta["set"], cond)
        print(json.dumps({k: v for k, v in c["shank"].items() if k not in ("each_check_alone", "checks_added_in_order", "by_scene_class", "invalid_but_accurate_examples")}, indent=0))
        print("BY CLASS", json.dumps({k: {s: {a: v[s][a] for a in ("estimates", "catastrophic", "inaccurate", "wrong_end", "usable_share_of_visible")} for s in v} for k, v in c["shank"]["by_scene_class"].items()}))
        print("CUM", json.dumps(c["shank"]["checks_added_in_order"]))
        print("REL", json.dumps({k: v for k, v in c["relative"].items() if k != "units"}))
    print("RING", out["ring"], "COST", json.dumps(out["cost"]))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
