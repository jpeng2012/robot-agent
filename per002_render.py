#!/usr/bin/env python3
"""PER002-A: render declared wrench poses from declared fixed viewpoints (ideal depth, simulator entity masks).
Runs under VABAR's own interpreter. Nothing is stepped: the wrench's body pose is written into the simulator state and
the scene is rendered. The poses are for perception only (the wrench may float; nothing holds it).

  cd ../external/vabar_study/VABAR && uv run python <this file> <set> <out_dir>        set: development

Two kinds of output, kept apart on purpose:
  <out_dir>/<scene>/<camera>.npz   depth, seg, K, camera_to_world     estimator INPUT
  <out_dir>/meta.json              label names, camera list, timing    estimator INPUT
  <out_dir>/truth.json             ring and shank geometry             SCORING ONLY; no estimator reads it"""
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

TASK, WRENCH, REFS = "tool_hanging/wrenches_level1", "wrench_1", ("wrench_1.ring", "wrench_hook_1.shank")
RES = (1280, 720)
# Declared extra viewpoints (fixed cameras aimed at nominal places of the scene, not at any measured feature).
EXTRA_CAMERAS = {"ring_top_near": {"eye": (0.70, 0.00, 1.20), "look_at": (0.74, 0.0, 0.74), "up": (1.0, 0.0, 0.0), "fov_y": 50.0},
                 "ring_oblique_near": {"eye": (0.45, 0.30, 1.05), "look_at": (0.74, 0.0, 0.74), "up": (0.0, 0.0, 1.0), "fov_y": 50.0},
                 "hook_near_left": {"eye": (0.58, 0.28, 1.28), "look_at": (0.84, 0.0, 1.12), "up": (0.0, 0.0, 1.0), "fov_y": 50.0},
                 "hook_near_front": {"eye": (0.48, -0.06, 1.22), "look_at": (0.84, 0.0, 1.12), "up": (0.0, 0.0, 1.0), "fov_y": 50.0}}


def yaw(deg):
    a = math.radians(deg)
    return (math.cos(a), math.sin(a), 0.0)


def tilt(axis, deg):
    """The unit z vector rotated by `deg` about the world x or y axis."""
    a = math.radians(deg)
    return (0.0, -math.sin(a), math.cos(a)) if axis == "x" else (math.sin(a), 0.0, math.cos(a))


# Declared wrench poses: ring centre [m], ring normal, direction from the ring towards the handle. "reset" keeps the benchmark's own pose.
SETS = {"development": {"episode": 0, "scenes": [
    ("d0_reset", None),
    ("d1_table_yaw40", ((0.74, 0.05, 0.7371), (0, 0, 1), yaw(180 + 40))),
    ("d2_table_yaw110", ((0.69, -0.06, 0.7371), (0, 0, 1), yaw(180 + 110))),
    ("d3_table_yaw200", ((0.77, 0.08, 0.7371), (0, 0, 1), yaw(180 + 200))),
    ("d4_table_yaw285", ((0.72, 0.00, 0.7371), (0, 0, 1), yaw(180 + 285))),
    ("d5_lifted_roll25", ((0.70, 0.05, 0.95), tilt("x", 25), (-1, 0, 0))),
    ("d6_lifted_pitch45", ((0.72, -0.06, 1.00), tilt("y", 45), (-math.cos(math.radians(45)), 0, math.sin(math.radians(45))))),
    ("d7_before_hook", ((0.769, 0.0, 1.1327), (1, 0, 0), (0, 0, -1))),
    ("d8_on_hook", ((0.850, 0.0, 1.1210), (1, 0, 0), (0, 0, -1))),
    ("d9_on_hook_swung", ((0.845, 0.0, 1.1215), (math.cos(math.radians(20)), math.sin(math.radians(20)), 0), (0, math.sin(math.radians(15)), -math.cos(math.radians(15)))))]}}


def gpu_mib():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return next((int(l.split(",")[1]) for l in out.splitlines() if l.split(",")[0].strip() == str(os.getpid())), None)


def quat_from_matrix(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()                              # x, y, z, w


def matrix_from_quat(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_matrix()


def main(set_name, out_dir):
    import vabar
    vabar.install()
    from robosimstudio.assetlib.semantics.snapshot import Snapshot
    from robosimstudio.core.cameras import CameraSpec
    from robosimstudio_bench.envs.env import get_task, make_env
    from robosimstudio_bench.goals.query import query

    cfg, out_dir = SETS[set_name], Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task = get_task(TASK)
    cams = [replace(c, channels=("rgb", "depth", "seg")) for c in task.cameras]
    cams += [CameraSpec(name=n, width=RES[0], height=RES[1], near=0.01, far=4.0, channels=("rgb", "depth", "seg"), **kw) for n, kw in EXTRA_CAMERAS.items()]
    env = make_env(replace(task, cameras=tuple(cams)), renderer="tiled")
    handles = env.handles if hasattr(env, "handles") else env.scene.handles
    env.reset(episode_id=int(cfg["episode"]))
    body = handles.entity(WRENCH).body
    q0 = env.state.body_q.numpy().copy()
    feat = {r: query(Snapshot(ctx=env.make_context()), "geometry", r, doc=env.doc) for r in REFS}
    ring0, shank = feat[REFS[0]], feat[REFS[1]]
    # the ring in the wrench's own frame, recovered from the reset pose (so the truth of a staged pose needs no simulator query)
    R0, p0 = matrix_from_quat(q0[body][3:7]), q0[body][:3]
    c_l, n_l, r_in = R0.T @ (np.array(ring0["center"]) - p0), R0.T @ np.array(ring0["normal"]), float(ring0["inner_r"])
    h_l = -c_l / np.linalg.norm(c_l)                                       # from the ring towards the body origin: the handle side
    h_l = h_l - (h_l @ n_l) * n_l
    h_l /= np.linalg.norm(h_l)
    meta = {"set": set_name, "task": TASK, "episode": cfg["episode"], "resolution": list(RES), "segmentation_names": {str(i): n for i, n in handles.segmentation_names().items()}, "cameras": [c.name for c in cams],
            "extra_cameras": EXTRA_CAMERAS, "scenes": [], "render_s": [], "gpu_mib": []}
    truth = {"note": "SCORING ONLY. Not an estimator input.", "ring_local": {"center": c_l.round(6).tolist(), "normal": n_l.round(6).tolist(), "inner_r": r_in}, "scenes": {}}
    for name, pose in cfg["scenes"]:
        q = q0.copy()
        if pose is not None:
            C, N, H = (np.array(v, dtype=np.float64) for v in pose)
            N /= np.linalg.norm(N)
            H = H - (H @ N) * N
            H /= np.linalg.norm(H)
            R = np.stack([N, H, np.cross(N, H)], axis=1) @ np.linalg.inv(np.stack([n_l, h_l, np.cross(n_l, h_l)], axis=1))
            q[body][:3], q[body][3:7] = C - R @ c_l, quat_from_matrix(R)
        env.state.body_q.assign(q)
        t = time.monotonic()
        frames = env.renderer.render(env.state)
        for fr in frames.values():
            for ch in fr.values():
                np.asarray(ch)
        meta["render_s"].append(round(time.monotonic() - t, 4))
        meta["gpu_mib"].append(gpu_mib())
        Rw, pw = matrix_from_quat(q[body][3:7]), q[body][:3]
        truth["scenes"][name] = {"ring": {"center": (pw + Rw @ c_l).round(6).tolist(), "normal": (Rw @ n_l).round(6).tolist(), "inner_r": r_in}, "shank": {"axis": shank["axis"], "radius": float(shank["radius"])},
                                 "wrench_body_q": q[body].round(6).tolist()}
        (out_dir / name).mkdir(exist_ok=True)
        for spec in env.cameras:
            f = frames[spec.name]
            np.savez_compressed(out_dir / name / f"{spec.name}.npz", depth=np.asarray(f["depth"]), seg=np.asarray(f["seg"]), K=np.asarray(spec.intrinsics, dtype=np.float64),
                                camera_to_world=np.asarray(spec.pose_on_body(q), dtype=np.float64))
        if name.endswith("reset") or name == cfg["scenes"][0][0]:
            np.savez_compressed(out_dir / name / "rgb_preview.npz", **{c: np.asarray(frames[c]["rgb"]) for c in frames})
        meta["scenes"].append(name)
    env.state.body_q.assign(q0)
    truth["reset_check_mm"] = round(float(np.linalg.norm(np.array(truth["scenes"][cfg["scenes"][0][0]]["ring"]["center"]) - np.array(ring0["center"]))) * 1e3, 4)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    (out_dir / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")
    print(json.dumps({"scenes": len(meta["scenes"]), "cameras": len(cams), "render_s": meta["render_s"], "gpu_mib": meta["gpu_mib"][-1], "reset_check_mm": truth["reset_check_mm"]}), file=sys.__stdout__)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in SETS:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
