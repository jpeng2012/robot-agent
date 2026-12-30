#!/usr/bin/env python3
"""PER001: simulated RGB-D feasibility probe for VABAR Tool Hanging (wrenches, level 1; the 260 mm wrench and its hook).
Runs under VABAR's own interpreter, never under this project's. No learned model and no reconstruction pipeline: it
renders the task's own four cameras with the simulator's segmentation at reset, without stepping, and measures the
frames against the camera model and against the privileged ring and hook geometry (the reference only).

  cd ../external/vabar_study/VABAR && uv run python <this file> run <out_dir> [episodes=0,1,2,3,4,5] [scale=1.0] [repeats=20]
  <VABAR python> <this file> analyze <out_dir>          recompute the measures from saved frames (no simulator)

Camera model checked here: pixel (u, v) has its centre at (u + 0.5, v + 0.5); depth is the distance along the optical
axis in metres; the camera frame is +z forward, +x right, +y down; `camera_to_world` maps camera points to the world."""
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

TASK, WRENCH, HOOK, TABLE, REFS = "tool_hanging/wrenches_level1", "wrench_1", "wrench_hook_1", "table", ("wrench_1.ring", "wrench_hook_1.shank")
FIXED, WRIST, TOOL_LENGTH_M, WARMUP = ("overhead", "side"), ("eye_in_hand_left", "eye_in_hand_right"), 0.260, 2


def gpu_mib():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return next((int(l.split(",")[1]) for l in out.splitlines() if l.split(",")[0].strip() == str(os.getpid())), None)


def backproject(depth, K, T, mask, as_range=False):
    """Pixels of `mask` with a depth reading -> world points (and their u, v)."""
    v, u = np.nonzero(mask & (depth > 0))
    x, y, z = (u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], depth[v, u].astype(np.float64)
    if as_range:                                                          # the WRONG reading, kept to show which one the data fit
        z = z / np.sqrt(1.0 + x * x + y * y)
    return (np.stack([x * z, y * z, z, np.ones_like(z)], axis=1) @ T.T)[:, :3], u, v


def project(points, K, T):
    """World points -> continuous pixel coordinates (pixel centres at +0.5) and depth along the optical axis."""
    cam = (np.c_[points, np.ones(len(points))] @ np.linalg.inv(T).T)[:, :3]
    z = cam[:, 2]
    return np.stack([K[0, 0] * cam[:, 0] / z + K[0, 2], K[1, 1] * cam[:, 1] / z + K[1, 2]], axis=1), z


def pct(x, scale=1e3):
    x = np.asarray(x, dtype=np.float64) * scale
    return None if len(x) == 0 else {"median": round(float(np.median(x)), 3), "p95": round(float(np.percentile(x, 95)), 3), "max": round(float(x.max()), 3), "n": int(len(x))}


def nearest(a, b):
    from scipy.spatial import cKDTree
    return cKDTree(b).query(a)[0]


def camera_measures(f, ids, feat):
    """Everything measured in ONE camera's frame. `f`: depth, seg, K, camera_to_world. Lengths in mm unless named _px."""
    from scipy import ndimage
    d, seg, K, T = f["depth"], f["seg"], f["K"], f["camera_to_world"]
    c, n, r_in = np.array(feat[REFS[0]]["center"]), np.array(feat[REFS[0]]["normal"]), float(feat[REFS[0]]["inner_r"])
    a0, a1, r_h = np.array(feat[REFS[1]]["axis"][0]), np.array(feat[REFS[1]]["axis"][1]), float(feat[REFS[1]]["radius"])
    H, W = d.shape
    wm, hm, tm = seg == ids[WRENCH], seg == ids[HOOK], seg == ids[TABLE]
    (uv, z) = project(np.stack([c, a0, a1]), K, T)
    inside = [bool(zz > 0 and 0 <= p[0] < W and 0 <= p[1] < H) for p, zz in zip(uv, z)]
    out = {"wrench_px": int(wm.sum()), "hook_px": int(hm.sum()), "depth_zero_fraction": round(float((d == 0).mean()), 5), "depth_nonfinite": int((~np.isfinite(d)).sum()), "depth_max_m": round(float(d.max()), 3),
           "ring_centre_in_view": inside[0], "shank_ends_in_view": inside[1:], "ring_inner_diameter_px": round(float(2 * r_in * K[0, 0] / z[0]), 2) if inside[0] else None,
           "shank_diameter_px": round(float(2 * r_h * K[0, 0] / z[1:].mean()), 2) if all(inside[1:]) else None,
           "mm_per_px_at_ring": round(float(z[0] / K[0, 0] * 1e3), 3) if inside[0] else None, "mm_per_px_at_shank": round(float(z[1:].mean() / K[0, 0] * 1e3), 3) if all(inside[1:]) else None}
    # conventions: the table top is a plane; which depth reading makes it one
    if tm.sum() >= 2000:
        res = {}
        for name, as_range in (("optical_axis_depth", False), ("range", True)):
            p = backproject(d, K, T, tm, as_range)[0]
            top = p[np.abs(p[:, 2] - np.median(p[:, 2])) < 0.05]          # the top surface, not the legs
            res[name] = round(float(np.median(np.abs(top[:, 2] - np.median(top[:, 2]))) * 1e3), 4)
        out["table_plane_mad_mm"] = res
    # whole object: the tool's length along its principal axis
    pw = backproject(d, K, T, wm)[0] if wm.sum() else np.zeros((0, 3))
    if len(pw) >= 50:
        q = pw - pw.mean(0)
        t = q @ np.linalg.svd(q, full_matrices=False)[2][0]
        out["wrench_length_mm"] = round(float(t.max() - t.min()) * 1e3, 2)
        out["wrench_length_error_mm"] = round(float(t.max() - t.min() - TOOL_LENGTH_M) * 1e3, 2)
    # mask distance: do the privileged features land where the masks are
    if all(inside[1:]) and hm.sum():
        dist = ndimage.distance_transform_edt(~hm)
        out["shank_ends_to_hook_mask_px"] = [round(float(dist[int(p[1]), int(p[0])]), 2) for p in uv[1:]]
    if inside[0] and wm.sum():
        dist = ndimage.distance_transform_edt(~wm)
        px = dist[int(uv[0][1]), int(uv[0][0])]
        out.update(ring_centre_on_wrench_mask=bool(wm[int(uv[0][1]), int(uv[0][0])]), ring_centre_to_wrench_mask_px=round(float(px), 2),
                   ring_centre_mask_distance_minus_projected_radius_px=round(float(px - r_in * K[0, 0] / z[0]), 2))
    # ring, local: the hole in the wrench mask (largest enclosed background region), no privileged input
    if wm.sum() >= 50:
        holes, k = ndimage.label(ndimage.binary_fill_holes(wm) & ~wm)
        if k:
            sizes = ndimage.sum(np.ones_like(holes), holes, range(1, k + 1))
            hole = holes == (1 + int(np.argmax(sizes)))
            rim = ndimage.binary_dilation(hole, iterations=2) & wm & (d > 0)
            vv, uu = np.nonzero(hole)
            if rim.sum() >= 5:
                zc, cu, cv = float(np.median(d[rim])), uu.mean() + 0.5, vv.mean() + 0.5
                est = (np.array([(cu - K[0, 2]) / K[0, 0] * zc, (cv - K[1, 2]) / K[1, 1] * zc, zc, 1.0]) @ T.T)[:3]
                rel = est - c
                out["ring_hole"] = {"hole_px": int(hole.sum()), "equivalent_diameter_px": round(float(2 * np.sqrt(hole.sum() / np.pi)), 2), "centre_estimate": est.round(6).tolist(),
                                    "in_plane_error_mm": round(float(np.linalg.norm(rel - (rel @ n) * n)) * 1e3, 3), "along_normal_offset_mm": round(float(rel @ n) * 1e3, 3),
                                    "inner_radius_estimate_mm": round(float(np.sqrt(hole.sum() / np.pi) * zc / K[0, 0]) * 1e3, 3), "inner_radius_reference_mm": round(r_in * 1e3, 3)}
    # shank, local: hook pixels inside the image region of the projected middle 70% of the shank axis (chosen by image position, not by depth)
    if all(inside[1:]) and hm.sum():
        p0, p1 = uv[1] + 0.15 * (uv[2] - uv[1]), uv[1] + 0.85 * (uv[2] - uv[1])
        vv, uu = np.nonzero(hm)
        q = np.stack([uu + 0.5, vv + 0.5], axis=1)
        s = np.clip(((q - p0) @ (p1 - p0)) / max(float((p1 - p0) @ (p1 - p0)), 1e-9), 0.0, 1.0)
        near = np.linalg.norm(q - (p0 + np.outer(s, p1 - p0)), axis=1) <= r_h * K[0, 0] / z[1:].mean() + 1.0
        roi = np.zeros_like(hm)
        roi[vv[near], uu[near]] = True
        ps = backproject(d, K, T, roi)[0]
        out["shank_roi_px"] = int(roi.sum())
        if len(ps) >= 8:
            ax = (a1 - a0) / np.linalg.norm(a1 - a0)
            rel = ps - a0
            rad = np.linalg.norm(rel - np.outer(rel @ ax, ax), axis=1)
            cen = ps.mean(0) - a0
            line = np.linalg.svd(ps - ps.mean(0), full_matrices=False)[2][0]
            out["shank"] = {"surface_distance_from_axis_mm": pct(rad), "surface_error_mm": pct(np.abs(rad - r_h)), "share_within_2mm_of_surface": round(float((np.abs(rad - r_h) < 0.002).mean()), 3),
                            "centroid_distance_from_axis_mm": round(float(np.linalg.norm(cen - (cen @ ax) * ax)) * 1e3, 3), "direction_error_deg": round(float(np.degrees(np.arccos(min(1.0, abs(line @ ax))))), 2),
                            "radius_reference_mm": round(r_h * 1e3, 3)}
    return out, {"wrench": pw, "hook": backproject(d, K, T, hm)[0] if hm.sum() else np.zeros((0, 3))}


def episode_measures(frames, ids, feat):
    """Per-camera measures plus the cross-camera comparisons."""
    cams, pts = {}, {}
    for name, f in frames.items():
        cams[name], pts[name] = camera_measures(f, ids, feat)
    cross = {}
    for obj, a, b in (("wrench", "overhead", "side"), ("hook", "overhead", "side"), ("hook", "eye_in_hand_left", "overhead"), ("hook", "eye_in_hand_right", "overhead"), ("hook", "eye_in_hand_left", "eye_in_hand_right")):
        if a in pts and b in pts and len(pts[a][obj]) >= 20 and len(pts[b][obj]) >= 20:
            cross[f"{obj}:{a}->{b}"] = pct(nearest(pts[a][obj], pts[b][obj]))
    ra, rb = cams.get("overhead", {}).get("ring_hole"), cams.get("side", {}).get("ring_hole")
    if ra and rb:
        cross["ring_centre_estimate:overhead-vs-side_mm"] = round(float(np.linalg.norm(np.array(ra["centre_estimate"]) - np.array(rb["centre_estimate"]))) * 1e3, 3)
    return {"cameras": cams, "cross_camera_nearest_point_mm": cross}


def analyze(out_dir):
    out_dir = Path(out_dir)
    report = json.loads((out_dir / "report.json").read_text())
    ids = {n: int(i) for i, n in report["segmentation_names"].items()}
    for row in report["episodes"]:
        frames = {p.stem.split("_", 1)[1]: dict(np.load(p)) for p in sorted(out_dir.glob(f"ep{row['episode']}_*.npz"))}
        row.update(episode_measures(frames, ids, row["features"]))
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    return report


def run(out_dir, episodes, scale, repeats):
    import vabar
    vabar.install()
    from robosimstudio.assetlib.semantics.snapshot import Snapshot
    from robosimstudio_bench.envs.env import get_task, make_env
    from robosimstudio_bench.goals.query import query

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task = get_task(TASK)
    cams = tuple(replace(c.scaled(int(c.width * scale), int(c.height * scale)) if scale != 1.0 else c, channels=("rgb", "depth", "seg")) for c in task.cameras)
    t0 = time.monotonic()
    env = make_env(replace(task, cameras=cams), renderer="tiled")
    handles = env.handles if hasattr(env, "handles") else env.scene.handles
    report = {"task": TASK, "renderer": "tiled", "scale": scale, "repeats": repeats, "warmup_renders": WARMUP, "build_s": round(time.monotonic() - t0, 2), "gpu_mib_after_build": gpu_mib(),
              "segmentation_names": {str(i): n for i, n in handles.segmentation_names().items()}, "episodes": []}
    for k, ep in enumerate(episodes):
        t = time.monotonic()
        env.reset(episode_id=int(ep))
        reset_s, times, mem = round(time.monotonic() - t, 2), [], []
        for i in range(WARMUP + repeats):
            t = time.monotonic()
            frames = env.renderer.render(env.state)
            for fr in frames.values():                                    # force the read-back into host memory inside the timed span
                for ch in fr.values():
                    np.asarray(ch)
            times.append(time.monotonic() - t)
            if i % 5 == 0 or i == WARMUP + repeats - 1:
                mem.append(gpu_mib())
        body_q = env.state.body_q.numpy()
        snap = Snapshot(ctx=env.make_context())
        feat = {r: {kk: vv for kk, vv in query(snap, "geometry", r, doc=env.doc).items() if kk in ("center", "normal", "inner_r", "axis", "radius")} for r in REFS}
        row = {"episode": int(ep), "reset_s": reset_s, "render_s_warmup": [round(x, 4) for x in times[:WARMUP]], "render_s": [round(x, 4) for x in times[WARMUP:]], "gpu_mib": mem, "features": feat, "calibration": {}}
        for spec in env.cameras:
            f = frames[spec.name]
            K, T, d = np.asarray(spec.intrinsics, dtype=np.float64), np.asarray(spec.pose_on_body(body_q), dtype=np.float64), np.asarray(f["depth"])
            # the simulator's own projection against this file's model, on back-projected wrench or hook points
            sample = backproject(d, K, T, np.asarray(f["seg"]) > 0)[0][::997]
            mine, theirs = project(sample, K, T)[0], spec.project(sample, camera_to_world=T)[0]
            row["calibration"][spec.name] = {"width": spec.width, "height": spec.height, "fov_y": getattr(spec, "fov_y", None), "K": K.round(4).tolist(), "camera_to_world": T.round(6).tolist(), "parent_frame": getattr(spec, "parent_frame", ""),
                                             "fixed_eye_equals_spec": None if spec.name in WRIST else bool(np.allclose(T[:3, 3], getattr(spec, "eye", None), atol=1e-6)),
                                             "rotation_orthonormal_error": float(np.abs(T[:3, :3] @ T[:3, :3].T - np.eye(3)).max()), "determinant": round(float(np.linalg.det(T[:3, :3])), 6),
                                             "projection_vs_simulator_px_max": round(float(np.abs(mine - theirs).max()), 4), "projection_vs_simulator_minus_half_px_max": round(float(np.abs(mine - 0.5 - theirs).max()), 4),
                                             "types": {ch: [str(np.asarray(f[ch]).dtype), list(np.asarray(f[ch]).shape)] for ch in ("rgb", "depth", "seg") if f.get(ch) is not None}}
            np.savez_compressed(out_dir / f"ep{ep}_{spec.name}.npz", rgb=np.asarray(f["rgb"]), depth=d, seg=np.asarray(f["seg"]), K=K, camera_to_world=T)
        report["episodes"].append(row)
        (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    report["gpu_mib_end"] = gpu_mib()
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    analyze(out_dir)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[3:] if "=" in x)
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        run(sys.argv[2], [int(e) for e in kw.get("episodes", "0,1,2,3,4,5").split(",")], float(kw.get("scale", 1.0)), int(kw.get("repeats", 20)))
    elif len(sys.argv) >= 3 and sys.argv[1] == "analyze":
        analyze(sys.argv[2])
    else:
        sys.exit(__doc__)
