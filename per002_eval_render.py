#!/usr/bin/env python3
"""PER002 independent evaluation: declared scenes, viewpoints and robot postures, rendered once (ideal depth, simulator
entity masks). Nothing is stepped or controlled: body poses and joint angles are written into the simulator state.
Runs under VABAR's own interpreter. Development scenes and development cameras (per002_render.py) are not used.

  cd ../external/vabar_study/VABAR && uv run python <this file> postures            writes docs/per002/eval_postures.json (rule-based, no estimator involved)
  cd ../external/vabar_study/VABAR && uv run python <this file> render <out_dir>    renders strata A and B
  cd ../external/vabar_study/VABAR && uv run python <this file> smoke <out_dir>     pipeline check on development poses (S) and a render-only check of B's task (T)

Two strata, never pooled:
  A  pose and viewpoint generalization: the development wrench (260 mm) and hook, 24 new poses, new viewpoints
  B  object-shape generalization: two other wrenches (150 mm: another mesh; 200 mm: the development mesh at another
     scale) and the hook at two other stations, 8 scenes. Every hook in the benchmark is the same mesh, so hook
     GEOMETRY does not vary anywhere in this evaluation.

Output, kept apart on purpose:
  <out>/<stratum>/<scene>/<camera>.npz   depth, seg, K, camera_to_world      estimator INPUT
  <out>/<stratum>/meta.json              label names, cameras, timing        estimator INPUT
  <out>/<stratum>/truth.json             ring and shank geometry             SCORING ONLY"""
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from per002_render import gpu_mib, matrix_from_quat, quat_from_matrix, tilt, yaw

ROOT = Path(__file__).resolve().parent
POSTURES = ROOT / "docs/per002/eval_postures.json"
INVESTIGATION = ROOT / "docs/per002/shank_axis_investigation.json"
RES = (1280, 720)
NOMINAL_RING, NOMINAL_HOOK = (0.72, 0.0, 0.74), (0.84, 0.0, 1.12)        # nominal places of the scene, not measured features
TIP_X, ARM_TOP_Z = 0.8189, 1.13347                                       # the hook's reach end and the top of its arm (asset record and mesh)


def eye(look_at, dist, elev_deg, azim_deg):
    e, a = math.radians(elev_deg), math.radians(azim_deg)
    return tuple(round(look_at[i] + dist * v, 5) for i, v in enumerate((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))))


# Six declared fixed viewpoints: three distances, two elevations per target, each aimed at a nominal place.
FIXED = {f"{t}_d{int(d * 100)}_el{el}": {"eye": eye(L, d, el, az), "look_at": L, "up": (0.0, 0.0, 1.0), "fov_y": 50.0}
         for t, L, rows in (("ring", NOMINAL_RING, ((0.3, 70, 200), (0.5, 40, 150), (0.8, 70, 230))), ("hook", NOMINAL_HOOK, ((0.3, 10, 160), (0.5, 35, 205), (0.8, 10, 185)))) for d, el, az in rows}
POSTURE_RULE = {"target": NOMINAL_HOOK, "distance_m": (0.25, 0.35), "max_aim_error_deg": 8.0, "robot_x_max": 0.86, "robot_z_min": 0.75, "seed": 0, "max_samples": 60000,
                "P1": {"camera": "eye_in_hand_left", "joints": (0, 6)}, "P2": {"camera": "eye_in_hand_right", "joints": (8, 14)}}


def rot_z(v, deg):
    a = math.radians(deg)
    return (v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a), v[2])


def swing(deg):
    """The handle direction of a ring hanging on the hook, swung by `deg` in the board's plane."""
    return (0.0, math.sin(math.radians(deg)), -math.cos(math.radians(deg)))


def on_table(x, y, z, yaw_deg):
    return ((x, y, z), (0, 0, 1), yaw(180 + yaw_deg))


def lifted(x, y, z, axis, deg, handle_yaw):
    return ((x, y, z), tilt(axis, deg), yaw(180 + handle_yaw))             # the handle direction is projected onto the ring's plane when staged


def approach(hook_y, back, dy, dz, turn_deg, swing_deg):
    """Ring facing the hook, `back` metres in front of the tip, offset sideways and vertically, turned about the vertical."""
    return ((TIP_X - back, hook_y + dy, ARM_TOP_Z - 0.0006 + dz), rot_z((1.0, 0.0, 0.0), turn_deg), swing(swing_deg))


def on_hook(hook_y, x, inner_r, turn_deg, swing_deg):
    return ((x, hook_y, ARM_TOP_Z - inner_r), rot_z((1.0, 0.0, 0.0), turn_deg), swing(swing_deg))


ZA, RA = 0.7371, 0.014144                                                 # stratum A: lying height and declared inner radius of the 260 mm wrench (benchmark values)
STRATA = {
    "A": {"task": "tool_hanging/wrenches_level1", "episode": 0, "wrenches": ("wrench_1",), "hooks": ("wrench_hook_1",), "postures": True, "scenes": [
        ("a01_table_yaw15", {"wrench_1": on_table(0.64, 0.10, ZA, 15)}), ("a02_table_yaw65", {"wrench_1": on_table(0.70, -0.11, ZA, 65)}),
        ("a03_table_yaw140", {"wrench_1": on_table(0.78, 0.03, ZA, 140)}), ("a04_table_yaw175", {"wrench_1": on_table(0.66, -0.04, ZA, 175)}),
        ("a05_table_yaw230", {"wrench_1": on_table(0.74, 0.12, ZA, 230)}), ("a06_table_yaw255", {"wrench_1": on_table(0.80, -0.08, ZA, 255)}),
        ("a07_table_yaw310", {"wrench_1": on_table(0.62, 0.02, ZA, 310)}), ("a08_table_yaw345", {"wrench_1": on_table(0.71, 0.06, ZA, 345)}),
        ("a09_lifted_x15", {"wrench_1": lifted(0.68, 0.06, 0.86, "x", 15, 0)}), ("a10_lifted_y30", {"wrench_1": lifted(0.73, -0.05, 0.90, "y", 30, 0)}),
        ("a11_lifted_x40", {"wrench_1": lifted(0.70, 0.00, 0.94, "x", -40, 90)}), ("a12_lifted_y50", {"wrench_1": lifted(0.76, 0.07, 0.88, "y", -50, 180)}),
        ("a13_lifted_x60", {"wrench_1": lifted(0.66, -0.08, 0.92, "x", 60, 270)}), ("a14_lifted_y35", {"wrench_1": lifted(0.74, 0.03, 0.97, "y", 35, 135)}),
        ("a15_approach_30", {"wrench_1": approach(0.0, 0.03, 0.0, 0.0, 0, 0)}), ("a16_approach_50_left", {"wrench_1": approach(0.0, 0.05, 0.02, 0.005, 15, 0)}),
        ("a17_approach_80_right", {"wrench_1": approach(0.0, 0.08, -0.02, -0.008, -20, 10)}), ("a18_approach_100", {"wrench_1": approach(0.0, 0.10, 0.01, 0.01, 10, -15)}),
        ("a19_approach_60_low", {"wrench_1": approach(0.0, 0.06, -0.01, -0.012, -10, 20)}), ("a20_approach_40_high", {"wrench_1": approach(0.0, 0.04, 0.015, 0.008, 25, -8)}),
        ("a21_on_hook_835", {"wrench_1": on_hook(0.0, 0.835, RA, 0, 0)}), ("a22_on_hook_845", {"wrench_1": on_hook(0.0, 0.845, RA, 12, -12)}),
        ("a23_on_hook_860", {"wrench_1": on_hook(0.0, 0.860, RA, -15, 18)}), ("a24_on_hook_870", {"wrench_1": on_hook(0.0, 0.870, RA, 8, 25)})]},
    # the task assigns the 200 mm wrench (ring_spanner_17) to hook 1 and the 150 mm wrench (ring_spanner_19) to hook 2
    "B": {"task": "tool_hanging/wrenches", "episode": 0, "wrenches": ("ring_spanner_19", "ring_spanner_17"), "hooks": ("wrench_hook_1", "wrench_hook_2"), "postures": False, "scenes": [
        ("b01_table", {"ring_spanner_19": on_table(0.66, 0.09, 0.734, 25), "ring_spanner_17": on_table(0.74, -0.10, 0.735, 200)}),
        ("b02_table", {"ring_spanner_19": on_table(0.77, 0.02, 0.734, 130), "ring_spanner_17": on_table(0.65, -0.05, 0.735, 295)}),
        ("b03_table", {"ring_spanner_19": on_table(0.70, -0.09, 0.734, 250), "ring_spanner_17": on_table(0.72, 0.11, 0.735, 70)}),
        ("b04_lifted", {"ring_spanner_19": lifted(0.69, 0.07, 0.88, "x", 30, 0), "ring_spanner_17": lifted(0.75, -0.07, 0.92, "y", 45, 90)}),
        ("b05_lifted", {"ring_spanner_19": lifted(0.74, 0.04, 0.95, "y", -20, 180), "ring_spanner_17": lifted(0.67, -0.03, 0.87, "x", -55, 270)}),
        ("b06_approach", {"ring_spanner_19": approach(0.06, 0.04, 0.01, 0.004, 10, 0), "ring_spanner_17": approach(-0.06, 0.07, -0.015, -0.006, -15, 10)}),
        ("b07_approach", {"ring_spanner_19": approach(0.06, 0.09, -0.02, 0.008, -20, -10), "ring_spanner_17": approach(-0.06, 0.03, 0.0, 0.0, 0, 0)}),
        ("b08_on_hook", {"ring_spanner_19": on_hook(0.06, 0.850, 0.00816, 0, 10), "ring_spanner_17": on_hook(-0.06, 0.840, 0.01088, 10, -15)})]},
    # Pipeline checks only, never part of the evaluation. S: two DEVELOPMENT poses (d1, d8). T: stratum B's task at its own reset-like poses, rendered to check the code path; no estimator is run on T before the freeze.
    "S": {"task": "tool_hanging/wrenches_level1", "episode": 0, "wrenches": ("wrench_1",), "hooks": ("wrench_hook_1",), "postures": True, "scenes": [
        ("s1_dev_d1", {"wrench_1": ((0.74, 0.05, 0.7371), (0, 0, 1), yaw(180 + 40))}), ("s2_dev_d8", {"wrench_1": ((0.850, 0.0, 1.1210), (1, 0, 0), (0, 0, -1))})]},
    "T": {"task": "tool_hanging/wrenches", "episode": 0, "wrenches": ("ring_spanner_19", "ring_spanner_17"), "hooks": ("wrench_hook_1", "wrench_hook_2"), "postures": False, "scenes": [
        ("t1_reset_like", {"ring_spanner_19": on_table(0.4999, 0.14, 0.734, 90), "ring_spanner_17": on_table(0.4792, -0.14, 0.735, 90)})]},
}
EVALUATION_STRATA = ("A", "B")


def build(stratum):
    import vabar
    vabar.install()
    from robosimstudio.core.cameras import CameraSpec
    from robosimstudio_bench.envs.env import get_task, make_env
    cfg = STRATA[stratum]
    task = get_task(cfg["task"])
    cams = [replace(c, channels=("rgb", "depth", "seg")) for c in task.cameras]
    cams += [CameraSpec(name=n, width=RES[0], height=RES[1], near=0.01, far=4.0, channels=("rgb", "depth", "seg"), **kw) for n, kw in FIXED.items()]
    env = make_env(replace(task, cameras=tuple(cams)), renderer="tiled")
    env.reset(episode_id=int(cfg["episode"]))
    return cfg, env, (env.handles if hasattr(env, "handles") else env.scene.handles)


def fk(env, joint_q):
    import newton
    env.state.joint_q.assign(joint_q)
    newton.eval_fk(env.model, env.state.joint_q, env.state.joint_qd, env.state)
    return env.state.body_q.numpy().copy()


def postures():
    """P1 and P2 by a declared rule: the first sampled arm configuration whose wrist camera is 0.25 to 0.35 m from the
    hook's nominal place, aimed at it within 8 degrees, with every robot body in front of the board and above the table."""
    cfg, env, handles = build("A")
    rule, m = POSTURE_RULE, env.model
    q_home = env.state.joint_q.numpy().copy()
    lo, hi = m.joint_limit_lower.numpy(), m.joint_limit_upper.numpy()
    robot = sorted({int(b) for b in m.shape_body.numpy() if b >= 0} - {int(handles.entity(w).body) for w in cfg["wrenches"]})
    target, out = np.array(rule["target"]), {"rule": {k: v for k, v in rule.items()}, "home_joint_q": q_home.round(6).tolist()}
    for name in ("P1", "P2"):
        spec = next(c for c in env.cameras if c.name == rule[name]["camera"])
        a, b = rule[name]["joints"]
        rng, found = np.random.default_rng(rule["seed"]), None
        for i in range(rule["max_samples"]):
            q = q_home.copy()
            q[a:b] = rng.uniform(lo[a:b], hi[a:b])
            bq = fk(env, q)
            T = np.asarray(spec.pose_on_body(bq), dtype=np.float64)
            to = target - T[:3, 3]
            d = float(np.linalg.norm(to))
            if not rule["distance_m"][0] <= d <= rule["distance_m"][1]:
                continue
            aim = float(np.degrees(np.arccos(np.clip(T[:3, 2] @ to / d, -1, 1))))
            if aim > rule["max_aim_error_deg"] or bq[robot, 0].max() > rule["robot_x_max"] or bq[robot, 2].min() < rule["robot_z_min"]:
                continue
            found = {"joint_q": q.round(6).tolist(), "sample_index": i, "camera": spec.name, "camera_position": T[:3, 3].round(5).tolist(), "distance_to_target_m": round(d, 4), "aim_error_deg": round(aim, 3)}
            break
        out[name] = found
    fk(env, q_home)
    POSTURES.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("P1", "P2")}, indent=1), file=sys.__stdout__)


def render(out_root, strata=EVALUATION_STRATA):
    from robosimstudio.assetlib.semantics.snapshot import Snapshot
    from robosimstudio_bench.goals.query import query
    from scipy.spatial.transform import Rotation
    post = json.loads(POSTURES.read_text())
    inv = json.loads(INVESTIGATION.read_text())
    arm_y, arm_z = inv["mesh_local_mm"]["straight_arm_centroid_y_z"]      # the straight arm's centroid in the hook mesh's frame [mm], measured from the mesh
    reach = inv["mesh_local_mm"]["bounds"][1][0]
    for stratum in strata:
        cfg, env, handles = build(stratum)
        out_dir = Path(out_root) / stratum
        out_dir.mkdir(parents=True, exist_ok=True)
        q_home = env.state.joint_q.numpy().copy()
        bq0 = env.state.body_q.numpy().copy()
        ring_local, shanks = {}, {}
        for w in cfg["wrenches"]:
            body = int(handles.entity(w).body)
            f = query(Snapshot(ctx=env.make_context()), "geometry", f"{w}.ring", doc=env.doc)
            R0, p0 = matrix_from_quat(bq0[body][3:7]), bq0[body][:3]
            c_l, n_l = R0.T @ (np.array(f["center"]) - p0), R0.T @ np.array(f["normal"])
            h_l = -c_l - ((-c_l) @ n_l) * n_l                              # from the ring towards the body origin: the handle side
            ring_local[w] = (body, c_l, n_l, h_l / np.linalg.norm(h_l), float(f["inner_r"]))
        for h in cfg["hooks"]:
            f = query(Snapshot(ctx=env.make_context()), "geometry", f"{h}.shank", doc=env.doc)
            xf = np.asarray(handles.entity(h).xform, dtype=np.float64)
            Rh, s = Rotation.from_quat(xf[3:7]).as_matrix(), float(env.model.shape_scale.numpy()[int(handles.entity(h).visual_shapes[0])][0])
            vis = [(xf[:3] + Rh @ (np.array(p) * s)).round(6).tolist() for p in ([reach, arm_y, arm_z], [0.0, arm_y, arm_z])]
            shanks[h] = {"declared": {"axis": [[float(x) for x in p] for p in f["axis"]], "radius": float(f["radius"])}, "visible": {"axis": vis}}
        runs = [("home", q_home, None)] + ([("P1", np.array(post["P1"]["joint_q"]), post["P1"]["camera"]), ("P2", np.array(post["P2"]["joint_q"]), post["P2"]["camera"])] if cfg["postures"] else [])
        meta = {"stratum": stratum, "task": cfg["task"], "episode": cfg["episode"], "segmentation_names": {str(i): n for i, n in handles.segmentation_names().items()}, "wrenches": list(cfg["wrenches"]), "hooks": list(cfg["hooks"]),
                "cameras": [], "camera_resolution": {}, "fixed_cameras": FIXED, "scenes": [], "camera_pose": {}, "render_s": [], "gpu_mib": []}
        truth = {"note": "SCORING ONLY. Not an estimator input.", "shanks": shanks, "scenes": {}}
        for name, poses in cfg["scenes"]:
            (out_dir / name).mkdir(exist_ok=True)
            truth["scenes"][name], meta["camera_pose"][name] = {"rings": {}}, {}
            for run, jq, only in runs:
                q = fk(env, jq)
                for w, (C, N, H) in poses.items():
                    body, c_l, n_l, h_l, r_in = ring_local[w]
                    C, N, H = (np.array(v, dtype=np.float64) for v in (C, N, H))
                    N /= np.linalg.norm(N)
                    H = H - (H @ N) * N
                    H /= np.linalg.norm(H)
                    R = np.stack([N, H, np.cross(N, H)], axis=1) @ np.linalg.inv(np.stack([n_l, h_l, np.cross(n_l, h_l)], axis=1))
                    q[body][:3], q[body][3:7] = C - R @ c_l, quat_from_matrix(R)
                    Rw = matrix_from_quat(q[body][3:7])
                    truth["scenes"][name]["rings"][w] = {"center": (q[body][:3] + Rw @ c_l).round(6).tolist(), "normal": (Rw @ n_l).round(6).tolist(), "inner_r": r_in}
                env.state.body_q.assign(q)
                t = time.monotonic()
                frames = env.renderer.render(env.state)
                for fr in frames.values():
                    for ch in fr.values():
                        np.asarray(ch)
                meta["render_s"].append(round(time.monotonic() - t, 4))
                meta["gpu_mib"].append(gpu_mib())
                for spec in env.cameras:
                    if only is not None and spec.name != only:
                        continue
                    cam = spec.name if only is None else f"{spec.name}_{run}"
                    T = np.asarray(spec.pose_on_body(q), dtype=np.float64)
                    f = frames[spec.name]
                    np.savez_compressed(out_dir / name / f"{cam}.npz", depth=np.asarray(f["depth"]), seg=np.asarray(f["seg"]), K=np.asarray(spec.intrinsics, dtype=np.float64), camera_to_world=T)
                    meta["camera_pose"][name][cam] = {"position": T[:3, 3].round(5).tolist(), "forward": T[:3, 2].round(5).tolist()}
                    if cam not in meta["cameras"]:
                        meta["cameras"].append(cam)
                        meta["camera_resolution"][cam] = [int(spec.width), int(spec.height)]
            meta["scenes"].append(name)
        fk(env, q_home)
        env.state.body_q.assign(bq0)
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        (out_dir / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")
        print(json.dumps({"stratum": stratum, "scenes": len(meta["scenes"]), "cameras": meta["cameras"], "render_s_median": float(np.median(meta["render_s"])), "gpu_mib_max": max(x for x in meta["gpu_mib"] if x is not None) if any(meta["gpu_mib"]) else None}), file=sys.__stdout__)
        env.close()


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "postures":
        postures()
    elif len(sys.argv) == 3 and sys.argv[1] == "render":
        render(sys.argv[2])
    elif len(sys.argv) == 3 and sys.argv[1] == "smoke":
        render(sys.argv[2], ("S", "T"))
    else:
        sys.exit(__doc__)
