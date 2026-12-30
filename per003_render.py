#!/usr/bin/env python3
"""PER003 (reliable feature estimation and selective observation): declared observation sets, rendered with ideal
depth and simulator entity masks. Nothing is stepped or controlled. Runs under VABAR's own interpreter.

  cd ../external/vabar_study/VABAR && uv run python <this file> <set> <out_dir>      set: D1 | D2 (development), X1 | X2 (render-only code checks), E1 | E2 (protected)

Development sets, new for PER003 (no pose and no declared camera of PER002's development or evaluation):
  D1  threshold selection: thresholds of the validity checks and the selection rule are chosen on this set
  D2  development check: other scenes AND other declared cameras; looked at only after D1 fixed the thresholds.
      Still development data, not an evaluation.
The protected sets (E1, E2) are declared below so that they can be frozen; this program refuses to render them unless
docs/per003/evaluation_protocol.json exists with status FROZEN.

Output, kept apart on purpose:
  <out>/<scene>/<camera>.npz   depth, seg, K, camera_to_world      estimator INPUT
  <out>/meta.json              label names, cameras, timing        estimator INPUT
  <out>/truth.json             ring and shank geometry             SCORING ONLY"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from per002_eval_render import approach, eye, on_hook, on_table
from per002_render import gpu_mib, matrix_from_quat, quat_from_matrix

ROOT = Path(__file__).resolve().parent
INVESTIGATION = ROOT / "docs/per002/shank_axis_investigation.json"
PROTOCOL = ROOT / "docs/per003/evaluation_protocol.json"
NOMINAL_RING, NOMINAL_HOOK = (0.72, 0.0, 0.74), (0.84, 0.0, 1.12)        # nominal places of the scene, not measured features
RESOLUTIONS = {"r1280": (1280, 720), "r640": (640, 360), "r320": (320, 180)}
ZA, RA = 0.7371, 0.014144                                                 # lying height and declared inner radius of the 260 mm wrench (benchmark values)


def cameras(hook_views, top_views, ring_views):
    """Declared fixed cameras. Hook views (distance, elevation, azimuth about the hook's nominal place) at three
    resolutions; steep views from above at two; ring views at full resolution."""
    out = {}
    for d, el, az in hook_views:
        for tag, (w, h) in RESOLUTIONS.items():
            out[f"hook_d{int(d * 100):03d}_el{el:02d}_az{az}_{tag}"] = {"eye": eye(NOMINAL_HOOK, d, el, az), "look_at": NOMINAL_HOOK, "up": (0.0, 0.0, 1.0), "fov_y": 50.0, "width": w, "height": h}
    for i, e in enumerate(top_views):
        for tag in ("r1280", "r640"):
            out[f"top_{i}_{tag}"] = {"eye": e, "look_at": NOMINAL_HOOK, "up": (-1.0, 0.0, 0.0), "fov_y": 50.0, "width": RESOLUTIONS[tag][0], "height": RESOLUTIONS[tag][1]}
    for d, el, az in ring_views:
        out[f"ring_d{int(d * 100):03d}_el{el:02d}_az{az}_r1280"] = {"eye": eye(NOMINAL_RING, d, el, az), "look_at": NOMINAL_RING, "up": (0.0, 0.0, 1.0), "fov_y": 50.0, "width": 1280, "height": 720}
    return out


W = "wrench_1"
SETS = {
    "D1": {"task": "tool_hanging/wrenches_level1", "episode": 0, "wrenches": (W,), "hooks": ("wrench_hook_1",), "pair": {W: "wrench_hook_1"},
           "cameras": cameras(((0.25, 5, 150), (0.35, 25, 200), (0.45, 50, 170), (0.60, 15, 215), (0.80, 35, 145), (1.00, 5, 180), (0.50, 75, 180), (0.90, 80, 180)),
                              ((0.88, 0.0, 1.90), (0.95, 0.0, 1.80)), ((0.35, 60, 170), (0.60, 45, 215), (0.90, 65, 190))),
           "scenes": [("u1_table", {W: on_table(0.67, 0.07, ZA, 95)}), ("u2_table", {W: on_table(0.76, -0.06, ZA, 320)}),
                      ("p1_approach_05", {W: approach(0.0, 0.005, 0.0, 0.0, 0, 0)}), ("p2_approach_15", {W: approach(0.0, 0.015, 0.010, -0.004, 12, 5)}),
                      ("p3_approach_25", {W: approach(0.0, 0.025, -0.012, 0.006, -18, -12)}), ("p4_approach_45", {W: approach(0.0, 0.045, 0.005, -0.010, 5, 22)}),
                      ("h1_on_hook_825", {W: on_hook(0.0, 0.825, RA, 0, 0)}), ("h2_on_hook_840", {W: on_hook(0.0, 0.840, RA, -10, 14)}),
                      ("h3_on_hook_855", {W: on_hook(0.0, 0.855, RA, 16, -20)}), ("h4_on_hook_868", {W: on_hook(0.0, 0.868, RA, -5, 8)})]},
    "D2": {"task": "tool_hanging/wrenches_level1", "episode": 0, "wrenches": (W,), "hooks": ("wrench_hook_1",), "pair": {W: "wrench_hook_1"},
           "cameras": cameras(((0.30, 15, 165), (0.40, 40, 210), (0.55, 60, 190), (0.70, 10, 140), (0.85, 25, 205), (1.10, 20, 175), (0.60, 80, 170), (0.45, 0, 185)),
                              ((0.84, 0.05, 1.85), (0.92, -0.05, 1.90)), ((0.40, 55, 205), (0.70, 50, 160), (1.00, 70, 180))),
           "scenes": [("u1_table", {W: on_table(0.63, -0.09, ZA, 40)}), ("u2_table", {W: on_table(0.79, 0.10, ZA, 205)}),
                      ("p1_approach_08", {W: approach(0.0, 0.008, -0.006, 0.003, -8, 10)}), ("p2_approach_20", {W: approach(0.0, 0.020, 0.014, -0.007, 20, -5)}),
                      ("p3_approach_35", {W: approach(0.0, 0.035, 0.0, 0.009, -14, 16)}), ("p4_approach_55", {W: approach(0.0, 0.055, -0.015, -0.004, 8, -22)}),
                      ("h1_on_hook_830", {W: on_hook(0.0, 0.830, RA, 6, -10)}), ("h2_on_hook_848", {W: on_hook(0.0, 0.848, RA, -14, 20)}),
                      ("h3_on_hook_862", {W: on_hook(0.0, 0.862, RA, 10, 4)}), ("h4_on_hook_873", {W: on_hook(0.0, 0.873, RA, -8, -16)})]},
}
# ---- protected sets: declared here so that they can be frozen; NOT rendered before the freeze (see render()).
W2, HK1, HK2, SC, SH = "wrench_2", "wrench_hook_1", "wrench_hook_2", "scissors_1", "scissor_hook_1"
YL, YR, RB = 0.100, -0.100, 0.020                                         # level-2 hook stations; hanging offset used for the scissors' bow
SETS["E1"] = {"task": "tool_hanging/wrenches_level2", "episode": 0, "wrenches": (W, W2), "hooks": (HK1, HK2), "pair": {W: HK1, W2: HK2},   # the task's own assignment; distractor tools stay where the benchmark puts them
              "cameras": cameras(((0.30, 10, 195), (0.40, 30, 155), (0.50, 55, 200), (0.65, 20, 160), (0.80, 45, 185), (1.05, 10, 205), (0.55, 70, 175), (0.35, 0, 170)),
                                 ((0.86, 0.08, 1.88), (0.93, -0.08, 1.85)), ((0.45, 65, 185), (0.65, 40, 200), (0.95, 60, 165))),
              "scenes": [("u1_table", {W: on_table(0.66, 0.12, ZA, 150), W2: on_table(0.75, -0.13, ZA, 20)}), ("u2_table", {W: on_table(0.78, 0.05, ZA, 275), W2: on_table(0.64, -0.04, ZA, 100)}),
                         ("u3_table", {W: on_table(0.70, -0.10, ZA, 335), W2: on_table(0.72, 0.14, ZA, 60)}),
                         ("p1_approach", {W: approach(YL, 0.004, 0.004, 0.002, 6, -6), W2: approach(YR, 0.060, -0.010, 0.006, -12, 14)}),
                         ("p2_approach", {W: approach(YL, 0.012, -0.008, -0.005, -15, 12), W2: approach(YR, 0.030, 0.012, -0.008, 18, -8)}),
                         ("p3_approach", {W: approach(YL, 0.022, 0.012, 0.007, 10, 4), W2: approach(YR, 0.007, 0.0, 0.0, 0, 0)}),
                         ("p4_approach", {W: approach(YL, 0.040, -0.004, -0.009, -6, -18), W2: approach(YR, 0.017, -0.012, 0.004, -20, 6)}),
                         ("p5_approach", {W: approach(YL, 0.070, 0.016, 0.004, 22, 9), W2: approach(YR, 0.048, 0.006, -0.003, 9, -14)}),
                         ("h1_on_hook", {W: on_hook(YL, 0.828, RA, 4, 6), W2: on_hook(YR, 0.866, RA, -9, -12)}), ("h2_on_hook", {W: on_hook(YL, 0.843, RA, -12, -16), W2: on_hook(YR, 0.836, RA, 14, 10)}),
                         ("h3_on_hook", {W: on_hook(YL, 0.858, RA, 18, 22), W2: on_hook(YR, 0.851, RA, -4, -24)}), ("h4_on_hook", {W: on_hook(YL, 0.871, RA, -7, -4), W2: on_hook(YR, 0.824, RA, 0, 18)})]}
# E2: the same hook mesh with a DIFFERENT occluding object (scissors). Shank only: no wrench, so no ring and no relative measure.
SETS["E2"] = {"task": "tool_hanging/scissors_level1", "episode": 0, "wrenches": (), "hooks": (SH,), "pair": {}, "movers": {SC: "bow"},
              "cameras": cameras(((0.28, 20, 185), (0.38, 5, 205), (0.48, 45, 160), (0.62, 30, 210), (0.78, 15, 150), (0.95, 40, 190), (0.52, 78, 185), (0.42, 60, 200)),
                                 ((0.83, -0.06, 1.86), (0.94, 0.04, 1.88)), ()),
              "scenes": [("u1_reset", {SC: None}), ("p1_approach", {SC: approach(0.0, 0.006, 0.003, 0.0, -5, 8)}), ("p2_approach", {SC: approach(0.0, 0.018, -0.010, 0.006, 14, -10)}),
                         ("p3_approach", {SC: approach(0.0, 0.032, 0.008, -0.006, -16, 20)}), ("p4_approach", {SC: approach(0.0, 0.058, -0.004, 0.008, 8, -4)}),
                         ("h1_on_hook", {SC: on_hook(0.0, 0.829, RB, 5, -8)}), ("h2_on_hook", {SC: on_hook(0.0, 0.847, RB, -12, 15)}), ("h3_on_hook", {SC: on_hook(0.0, 0.864, RB, 9, 4)})]}
# Render-only checks of the protected sets' code paths (their tasks at the benchmark's reset pose, two cameras). No estimator is run on them before the freeze.
SETS["X1"] = {**SETS["E1"], "cameras": cameras(((0.60, 30, 180),), (), ()), "scenes": [("u_reset", {W: None, W2: None})]}
SETS["X2"] = {**SETS["E2"], "cameras": cameras(((0.60, 30, 180),), (), ()), "scenes": [("u_reset", {SC: None}), ("h_check", {SC: on_hook(0.0, 0.850, RB, 0, 0)})]}
DEVELOPMENT, PROTECTED, CODE_CHECKS = ("D1", "D2"), ("E1", "E2"), ("X1", "X2")


def render(name, out_dir):
    import vabar
    vabar.install()
    from robosimstudio.assetlib.semantics.snapshot import Snapshot
    from robosimstudio.core.cameras import CameraSpec
    from robosimstudio_bench.envs.env import get_task, make_env
    from robosimstudio_bench.goals.query import query
    from scipy.spatial.transform import Rotation
    cfg, out_dir = SETS[name], Path(out_dir)
    if name in PROTECTED and not (PROTOCOL.exists() and json.loads(PROTOCOL.read_text()).get("status") == "FROZEN"):
        sys.exit(f"{name} is a protected set: not rendered before docs/per003/evaluation_protocol.json is FROZEN")
    if out_dir.exists():
        sys.exit(f"{out_dir} exists: nothing is overwritten")
    inv = json.loads(INVESTIGATION.read_text())
    arm_y, arm_z = inv["mesh_local_mm"]["straight_arm_centroid_y_z"]
    reach = inv["mesh_local_mm"]["bounds"][1][0]
    task = get_task(cfg["task"])
    cams = [replace(c, channels=("depth", "seg")) for c in task.cameras]
    cams += [CameraSpec(name=n, near=0.01, far=4.0, channels=("depth", "seg"), **kw) for n, kw in cfg["cameras"].items()]
    env = make_env(replace(task, cameras=tuple(cams)), renderer="tiled")
    env.reset(episode_id=int(cfg["episode"]))
    handles = env.handles if hasattr(env, "handles") else env.scene.handles
    out_dir.mkdir(parents=True)
    bq0 = env.state.body_q.numpy().copy()
    ring_local, shanks = {}, {}
    movers = cfg.get("movers", {w: "ring" for w in cfg["wrenches"]})     # object -> the loop feature its staged pose is stated for
    for w, feat in movers.items():
        body = int(handles.entity(w).body)
        f = query(Snapshot(ctx=env.make_context()), "geometry", f"{w}.{feat}", doc=env.doc)
        R0, p0 = matrix_from_quat(bq0[body][3:7]), bq0[body][:3]
        c_l, n_l = R0.T @ (np.array(f["center"]) - p0), R0.T @ np.array(f["normal"])
        h_l = -c_l - ((-c_l) @ n_l) * n_l
        ring_local[w] = (body, c_l, n_l, h_l / np.linalg.norm(h_l), float(f["inner_r"]))
    for h in cfg["hooks"]:
        f = query(Snapshot(ctx=env.make_context()), "geometry", f"{h}.shank", doc=env.doc)
        xf = np.asarray(handles.entity(h).xform, dtype=np.float64)
        Rh, s = Rotation.from_quat(xf[3:7]).as_matrix(), float(env.model.shape_scale.numpy()[int(handles.entity(h).visual_shapes[0])][0])
        vis = [(xf[:3] + Rh @ (np.array(p) * s)).round(6).tolist() for p in ([reach, arm_y, arm_z], [0.0, arm_y, arm_z])]
        shanks[h] = {"declared": {"axis": [[float(x) for x in p] for p in f["axis"]], "radius": float(f["radius"])}, "visible": {"axis": vis}}
    meta = {"set": name, "task": cfg["task"], "episode": cfg["episode"], "segmentation_names": {str(i): n for i, n in handles.segmentation_names().items()}, "wrenches": list(cfg["wrenches"]), "hooks": list(cfg["hooks"]),
            "pair": cfg["pair"], "cameras": [c.name for c in env.cameras], "camera_resolution": {c.name: [int(c.width), int(c.height)] for c in env.cameras}, "declared_cameras": cfg["cameras"], "scenes": [], "camera_pose": {}, "render_s": [], "gpu_mib": []}
    truth = {"note": "SCORING ONLY. Not an estimator input.", "shanks": shanks, "scenes": {}}
    for scene, poses in cfg["scenes"]:
        (out_dir / scene).mkdir()
        q = bq0.copy()
        truth["scenes"][scene], meta["camera_pose"][scene] = {"rings": {}, "movers": {}}, {}
        for w, pose in poses.items():
            body, c_l, n_l, h_l, r_in = ring_local[w]
            if pose is not None:                                           # None keeps the benchmark's reset pose
                C, N, H = (np.array(v, dtype=np.float64) for v in pose)
                N /= np.linalg.norm(N)
                H = H - (H @ N) * N
                H /= np.linalg.norm(H)
                R = np.stack([N, H, np.cross(N, H)], axis=1) @ np.linalg.inv(np.stack([n_l, h_l, np.cross(n_l, h_l)], axis=1))
                q[body][:3], q[body][3:7] = C - R @ c_l, quat_from_matrix(R)
            Rw = matrix_from_quat(q[body][3:7])
            truth["scenes"][scene]["rings" if w in cfg["wrenches"] else "movers"][w] = {"center": (q[body][:3] + Rw @ c_l).round(6).tolist(), "normal": (Rw @ n_l).round(6).tolist(), "inner_r": r_in}
        env.state.body_q.assign(q)
        t = time.monotonic()
        frames = env.renderer.render(env.state)
        for fr in frames.values():
            for ch in fr.values():
                np.asarray(ch)
        meta["render_s"].append(round(time.monotonic() - t, 4))
        meta["gpu_mib"].append(gpu_mib())
        for spec in env.cameras:
            T = np.asarray(spec.pose_on_body(q), dtype=np.float64)
            f = frames[spec.name]
            np.savez_compressed(out_dir / scene / f"{spec.name}.npz", depth=np.asarray(f["depth"]), seg=np.asarray(f["seg"]), K=np.asarray(spec.intrinsics, dtype=np.float64), camera_to_world=T)
            meta["camera_pose"][scene][spec.name] = {"position": T[:3, 3].round(5).tolist(), "forward": T[:3, 2].round(5).tolist()}
        meta["scenes"].append(scene)
    env.state.body_q.assign(bq0)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    (out_dir / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")
    print(json.dumps({"set": name, "scenes": len(meta["scenes"]), "cameras": len(meta["cameras"]), "pixels_per_render": int(sum(w * h for w, h in meta["camera_resolution"].values())),
                      "render_s_median": float(np.median(meta["render_s"])), "gpu_mib_max": max([x for x in meta["gpu_mib"] if x is not None], default=None)}), file=sys.__stdout__)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in SETS:
        sys.exit(__doc__)
    render(sys.argv[1], sys.argv[2])
