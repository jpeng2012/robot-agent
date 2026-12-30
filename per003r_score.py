#!/usr/bin/env python3
"""PER003-R scoring side (development): the only place the privileged ring geometry is read. Compares, per condition,
the frozen estimator alone (S0) with the truth-free validity checks (S1), pooled over the given sets and per set.

  <VABAR python> per003r_score.py <summary.json> <render_dir>=<estimates.json> [...]

Definitions (fixed before any threshold was chosen):
  inaccurate     ring centre error above 2 mm, or normal error above 5 degrees
  catastrophic   ring centre error above 5 mm, or normal error above 15 degrees
  face-only      (unknown dimension) every check passed except thickness observability: no centre is offered; the
                 centre ON THE FACE, the normal and the inner radius are, and are scored as such"""
import json
import sys
from pathlib import Path

import numpy as np

import per002_score as S
import per003r_ring as G

ORDER = ["require_stable_rerun", "max_stability_deg", "max_stability_mm", "min_largest_hole_share", "hole_area_ratio", "max_centroid_offset_ratio", "min_wall_width_px"]
OFF = {k: (False if isinstance(v, bool) else None) for k, v in G.THRESHOLDS.items()}


def dist(x):
    x = np.abs(np.asarray([v for v in x if v is not None], dtype=np.float64))
    return None if len(x) == 0 else {"n": int(len(x)), "median": round(float(np.median(x)), 3), "p95": round(float(np.percentile(x, 95)), 3), "max": round(float(x.max()), 3)}


def rows_of(pairs, cond):
    rows = []
    for rd, ep in pairs:
        meta, truth = json.loads((Path(rd) / "meta.json").read_text()), json.loads((Path(rd) / "truth.json").read_text())["scenes"]
        est = json.loads(Path(ep).read_text())["scenes"]
        for scene, cams in est.items():
            for cam, f in cams.items():
                for w, r in f.items():
                    e, tr = r[cond], truth[scene]["rings"][w]
                    row = {"set": meta["set"], "scene": scene, "wrench": w, "camera": cam, "visible": r["cheap"]["px"] > 0, "hole": r["cheap"]["hole_px"] > 0, "available": bool(e.get("available")), "valid": bool(e.get("valid")),
                           "face_only": bool(e.get("face_only")), "why": e.get("invalid_because", []), "diag": e.get("diagnostics"), "seconds": r["seconds"][cond], "resolution": "x".join(map(str, meta["camera_resolution"][cam]))}
                    if row["available"]:
                        s = S.ring_score(e, tr)
                        c = np.array(tr["center"]) + np.array(tr["normal"]) * 0                 # the true centre; the face centre is scored in the ring's plane only
                        face = np.array(e["center_on_face"]) - c
                        n = np.array(tr["normal"])
                        row.update(ctr=s["center_error_mm"], inpl=s["in_plane_error_mm"], along=abs(s["along_normal_error_mm"]), nrm=s["normal_error_deg"], rad=abs(s["radius_error_mm"]),
                                   face_inpl=round(float(np.linalg.norm(face - (face @ n) * n)) * 1e3, 3))
                        row["inaccurate"] = bool(row["ctr"] > 2 or row["nrm"] > 5)
                        row["catastrophic"] = bool(row["ctr"] > 5 or row["nrm"] > 15)
                    rows.append(row)
    return rows


def block(rows, visible):
    return {"estimates": len(rows), "share_of_views_with_the_wrench": round(len(rows) / visible, 3) if visible else None, "center_error_mm": dist([r["ctr"] for r in rows]), "in_plane_mm": dist([r["inpl"] for r in rows]),
            "along_normal_mm": dist([r["along"] for r in rows]), "normal_deg": dist([r["nrm"] for r in rows]), "radius_mm": dist([r["rad"] for r in rows]), "catastrophic": sum(r["catastrophic"] for r in rows),
            "inaccurate": sum(r["inaccurate"] for r in rows), "above_1mm": sum(r["ctr"] > 1 for r in rows)}


def summary(rows, known):
    vis = sum(r["visible"] for r in rows)
    av = [r for r in rows if r["available"]]
    ok = [r for r in av if r["valid"]]
    fo = [r for r in av if r["face_only"]]
    acc = [r for r in av if not r["inaccurate"]]
    out = {"frames_with_the_wrench_in_view": vis, "frames_with_an_enclosed_hole": sum(r["hole"] for r in rows), "S0_estimator_alone": block(av, vis), "S1_with_validity_checks": block(ok, vis),
           "checks_rejected": len(av) - len(ok), "of_S0_catastrophic_rejected": f"{sum(r['catastrophic'] and not r['valid'] for r in av)} of {sum(r['catastrophic'] for r in av)}",
           "of_S0_inaccurate_rejected": f"{sum(r['inaccurate'] and not r['valid'] for r in av)} of {sum(r['inaccurate'] for r in av)}", "of_S0_accurate_kept": f"{sum(r['valid'] for r in acc)} of {len(acc)}",
           "accurate_kept_share": round(sum(r["valid"] for r in acc) / len(acc), 3) if acc else None, "valid_but_inaccurate": [{k: r[k] for k in ("set", "scene", "wrench", "camera", "ctr", "nrm")} for r in ok if r["inaccurate"]]}
    if not known:
        out["face_only"] = {"estimates": len(fo), "in_plane_error_of_the_face_centre_mm": dist([r["face_inpl"] for r in fo]), "normal_deg": dist([r["nrm"] for r in fo]), "radius_mm": dist([r["rad"] for r in fo]),
                            "what_the_estimator_alone_reported_as_centre_error_mm": dist([r["ctr"] for r in fo])}
    why = {}
    for r in av:
        for w in r["why"]:
            k = w.split(":")[0].split(" below ")[0].split(" above ")[0].split(" outside ")[0]
            why[k] = why.get(k, 0) + 1
    out["rejection_reasons_counted_per_estimate"] = dict(sorted(why.items(), key=lambda kv: -kv[1]))
    th, cum, alone = dict(OFF), [], {}
    for k in ORDER:
        if k == "min_wall_width_px" and known:
            continue
        one = [r for r in av if G.ring_validity(r["diag"], known, {**OFF, k: G.THRESHOLDS[k]})[0]]
        alone[k] = {"kept": len(one), "inaccurate": sum(r["inaccurate"] for r in one)}
        th[k] = G.THRESHOLDS[k]
        c = [r for r in av if G.ring_validity(r["diag"], known, th)[0]]
        cum.append({"added": k, "kept": len(c), "catastrophic": sum(r["catastrophic"] for r in c), "inaccurate": sum(r["inaccurate"] for r in c), "center_p95_mm": (dist([r["ctr"] for r in c]) or {}).get("p95")})
    out["each_check_alone"], out["checks_added_in_order"] = alone, cum
    if not known:                                                         # accuracy against coverage: other operating points of the thickness check
        pts = []
        for hd in (None, 8, 10, 12):
            for ww in (0.3, 0.5, 0.8, 1.0, 1.5):
                c = [r for r in av if G.ring_validity(r["diag"], False, {**G.THRESHOLDS, "min_hole_diameter_px": hd, "min_wall_width_px": ww})[0]]
                pts.append({"min_hole_diameter_px": hd, "min_wall_width_px": ww, "kept": len(c), "inaccurate": sum(r["inaccurate"] for r in c), "above_1mm": sum(r["ctr"] > 1 for r in c), "center_max_mm": (dist([r["ctr"] for r in c]) or {}).get("max")})
        out["thickness_check_operating_points"] = pts
    out["by_resolution"] = {res: {"S0": len([r for r in av if r["resolution"] == res]), "S0_inaccurate": sum(r["inaccurate"] for r in av if r["resolution"] == res), "S1": len([r for r in ok if r["resolution"] == res])} for res in sorted({r["resolution"] for r in rows})}
    out["by_wrench"] = {w: {"S0": len([r for r in av if r["wrench"] == w]), "S0_inaccurate": sum(r["inaccurate"] for r in av if r["wrench"] == w), "S1": len([r for r in ok if r["wrench"] == w]), "S1_inaccurate": sum(r["inaccurate"] for r in ok if r["wrench"] == w)}
                        for w in sorted({r["wrench"] for r in rows})}
    units = {}
    for r in rows:
        u = units.setdefault((r["set"], r["scene"], r["wrench"]), [0, 0])
        u[0] += r["available"]
        u[1] += r["valid"]
    out["units_scene_wrench"] = {"units": len(units), "with_an_S0_estimate": sum(1 for u in units.values() if u[0]), "with_a_valid_estimate": sum(1 for u in units.values() if u[1])}
    out["seconds_per_call_estimate_and_checks"] = dist([r["seconds"] for r in rows if r["visible"]])
    return out


def main(out_path, *pairs):
    pairs = [p.split("=") for p in pairs]
    out = {"sets": [json.loads((Path(rd) / "meta.json").read_text())["set"] for rd, _ in pairs], "thresholds": G.THRESHOLDS, "conditions": {}}
    for cond in ("unknown", "known"):
        rows = rows_of(pairs, cond)
        out["conditions"][cond] = {"pooled": summary(rows, cond == "known"), "per_set": {s: {k: v for k, v in summary([r for r in rows if r["set"] == s], cond == "known").items() if k in ("S0_estimator_alone", "S1_with_validity_checks", "of_S0_accurate_kept", "of_S0_inaccurate_rejected", "valid_but_inaccurate", "units_scene_wrench")} for s in out["sets"]}}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    for cond in ("unknown", "known"):
        p = out["conditions"][cond]["pooled"]
        print("=====", out["sets"], cond)
        print(json.dumps({k: p[k] for k in ("frames_with_the_wrench_in_view", "S0_estimator_alone", "S1_with_validity_checks", "of_S0_catastrophic_rejected", "of_S0_inaccurate_rejected", "of_S0_accurate_kept", "accurate_kept_share", "valid_but_inaccurate", "rejection_reasons_counted_per_estimate", "units_scene_wrench", "by_resolution", "by_wrench")}))
        print("CUM", json.dumps(p["checks_added_in_order"]))
        if "face_only" in p:
            print("FACE", json.dumps(p["face_only"]))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], *sys.argv[2:])
