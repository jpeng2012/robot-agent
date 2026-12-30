#!/usr/bin/env python3
"""PER002-A scoring: estimates (per002_estimate.py) against the privileged ring and shank geometry (truth.json).
This is the only place the truth is read.

  <VABAR python> per002_score.py <render_dir> <estimates.json> <scores.json>"""
import json
import sys
from pathlib import Path

import numpy as np


def angle(a, b):
    return float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))))))


def point_line(p, a, d):
    rel = np.asarray(p) - a
    return rel - (rel @ d) * d


def ring_score(est, tr):
    c, n, r = np.array(tr["center"]), np.array(tr["normal"]), tr["inner_r"]
    rel = np.array(est["center"]) - c
    out = {"center_error_mm": float(np.linalg.norm(rel)) * 1e3, "in_plane_error_mm": float(np.linalg.norm(rel - (rel @ n) * n)) * 1e3, "along_normal_error_mm": float(rel @ n) * 1e3, "radius_error_mm": (est["inner_r"] - r) * 1e3}
    if "normal" in est:
        out["normal_error_deg"] = angle(est["normal"], n)
    return {k: round(v, 3) for k, v in out.items()}


def hook_score(est, tr):
    a0, a1, r = np.array(tr["axis"][0]), np.array(tr["axis"][1]), tr["radius"]
    a, d = np.array(est["axis_point"]), np.array(est["axis_direction"])
    return {k: round(v, 3) for k, v in {"axis_angle_error_deg": angle(d, a1 - a0), "axis_position_error_mm": float(np.linalg.norm(point_line((a0 + a1) / 2, a, d))) * 1e3,
                                         "axis_position_error_at_tip_mm": float(np.linalg.norm(point_line(a0, a, d))) * 1e3, "radius_error_mm": (est["radius"] - r) * 1e3,
                                         "tip_error_mm": float(np.linalg.norm(np.array(est["tip"]) - a0)) * 1e3, "tip_error_along_axis_mm": float((np.array(est["tip"]) - a0) @ ((a1 - a0) / np.linalg.norm(a1 - a0))) * 1e3}.items()}


def relative_score(ring, hook, tr):
    """Ring centre relative to the hook: against the tip, and as the offset from the axis line (independent of the tip)."""
    c, a0, a1 = np.array(tr["ring"]["center"]), np.array(tr["shank"]["axis"][0]), np.array(tr["shank"]["axis"][1])
    ax = (a1 - a0) / np.linalg.norm(a1 - a0)
    ce, a, d = np.array(ring["center"]), np.array(hook["axis_point"]), np.array(hook["axis_direction"])
    return {"ring_to_tip_error_mm": round(float(np.linalg.norm((ce - np.array(hook["tip"])) - (c - a0))) * 1e3, 3), "ring_to_axis_offset_error_mm": round(float(np.linalg.norm(point_line(ce, a, d) - point_line(c, a0, ax))) * 1e3, 3)}


def main(render_dir, est_path, out_path):
    truth, est = json.loads((Path(render_dir) / "truth.json").read_text())["scenes"], json.loads(Path(est_path).read_text())["scenes"]
    rows = []
    for scene, cams in est.items():
        tr = truth[scene]
        for cam, e in cams.items():
            row = {"scene": scene, "camera": cam, "wrench_px": e["wrench_px"], "hook_px": e["hook_px"], "runtime_s": e["runtime_s"]}
            for key in (k for k in e if k.startswith(("ring_M", "hook_M"))):
                x = e[key]
                row[key] = {"available": x["available"], **({"rejected": x["rejected"]} if not x["available"] else (ring_score if key.startswith("ring") else hook_score)(x, tr["ring" if key.startswith("ring") else "shank"])),
                            **{k: x[k] for k in ("rim_inliers", "wall_inliers", "touching_points", "ordinary_circle_radius_mm", "arc_coverage_deg", "circle_residual_rms_mm", "rod_points", "cylinder_residual_rms_mm", "segment_length", "selected_by", "candidates", "mm_per_px", "visible_wall_depth", "hole_px") if k in x}}
            for rk in ("ring_M0", "ring_M1", "ring_M1_declared_thickness"):
                for hk in ("hook_M1", "hook_M1_declared_radius"):
                    if e.get(rk, {}).get("available") and e.get(hk, {}).get("available"):
                        row[f"relative:{rk}+{hk}"] = relative_score(e[rk], e[hk], tr)
            rows.append(row)
    Path(out_path).write_text(json.dumps({"rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
