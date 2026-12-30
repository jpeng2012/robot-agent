#!/usr/bin/env python3
"""PER002-A: summary of a scored set (per method: availability, error distributions; relative ring-to-hook error for
same-camera and cross-camera pairs).   <VABAR python> per002_summary.py <render_dir> <estimates.json> <scores.json> <summary.json>"""
import json
import sys
from pathlib import Path

import numpy as np

import per002_score as S


def dist(x):
    x = np.abs(np.asarray(x, dtype=np.float64))
    return None if len(x) == 0 else {"n": int(len(x)), "median": round(float(np.median(x)), 3), "p95": round(float(np.percentile(x, 95)), 3), "max": round(float(x.max()), 3)}


def main(render_dir, est_path, score_path, out_path):
    rows = json.loads(Path(score_path).read_text())["rows"]
    est = json.loads(Path(est_path).read_text())["scenes"]
    truth = json.loads((Path(render_dir) / "truth.json").read_text())["scenes"]
    out = {"frames": len(rows), "runtime_s_per_frame": dist([r["runtime_s"] for r in rows]), "methods": {}, "by_camera": {}, "relative": {}, "rejections": {}}
    ring_keys = {"center_error_mm", "in_plane_error_mm", "along_normal_error_mm", "normal_error_deg", "radius_error_mm"}
    hook_keys = {"axis_angle_error_deg", "axis_position_error_mm", "axis_position_error_at_tip_mm", "radius_error_mm", "tip_error_mm"}
    for m in ("ring_M0", "ring_M1", "ring_M1_declared_thickness", "hook_M1", "hook_M1_declared_radius"):
        vis = [r for r in rows if r["wrench_px" if m.startswith("ring") else "hook_px"] > 0 and m in r]
        ok = [r[m] for r in vis if r[m]["available"]]
        out["methods"][m] = {"views_with_the_object_visible": len(vis), "estimates": len(ok), **{k: dist([x[k] for x in ok if k in x]) for k in sorted(ring_keys if m.startswith("ring") else hook_keys)}}
        rej = {}
        for r in vis:
            if not r[m]["available"]:
                key = r[m]["rejected"].split("(")[0].strip()
                key = "inner profile seen over too small an arc" if key.startswith("inner profile") else key
                rej[key] = rej.get(key, 0) + 1
        out["rejections"][m] = rej
        cams = sorted({r["camera"] for r in vis})
        out["by_camera"][m] = {c: {"visible": sum(1 for r in vis if r["camera"] == c), "estimates": sum(1 for r in vis if r["camera"] == c and r[m]["available"]),
                                   **{k: dist([r[m][k] for r in vis if r["camera"] == c and r[m]["available"] and k in r[m]]) for k in (("in_plane_error_mm", "along_normal_error_mm") if m.startswith("ring") else ("axis_position_error_mm", "axis_angle_error_deg", "radius_error_mm"))}} for c in cams}
    for rk, hk in (("ring_M0", "hook_M1"), ("ring_M1", "hook_M1"), ("ring_M1_declared_thickness", "hook_M1_declared_radius")):
        same, cross = [], []
        for scene, cams in est.items():
            for ca, ea in cams.items():
                for cb, eb in cams.items():
                    if ea.get(rk, {}).get("available") and eb.get(hk, {}).get("available"):
                        (same if ca == cb else cross).append(S.relative_score(ea[rk], eb[hk], truth[scene]))
        out["relative"][f"{rk}+{hk}"] = {"same_camera": {k: dist([x[k] for x in same]) for k in ("ring_to_tip_error_mm", "ring_to_axis_offset_error_mm")}, "different_cameras": {k: dist([x[k] for x in cross]) for k in ("ring_to_tip_error_mm", "ring_to_axis_offset_error_mm")}}
    scenes = sorted(est)
    out["scene_availability"] = {m: {s: sum(1 for c in est[s].values() if c.get(m, {}).get("available")) for s in scenes} for m in ("ring_M1", "hook_M1")}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("methods", "relative", "rejections", "scene_availability", "runtime_s_per_frame")}, indent=0))


if __name__ == "__main__":
    main(*sys.argv[1:])
