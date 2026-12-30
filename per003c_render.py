#!/usr/bin/env python3
"""PER003-C: declared observation SEQUENCES for the stateless-against-persistent comparison. Each step is a staged
static scene (nothing is stepped or controlled). A hook is displaced by changing the simulator's run-time shape
transform in this process only: no asset, annotation or evaluator is touched, and the transform is restored.

  cd ../external/vabar_study/VABAR && uv run python <this file> <sequence> <out_dir>      sequence: Q1, Q2 (development)

A step declares: the wrenches' poses, the displacement of each hook from its benchmark place, which cameras deliver a
frame, and which entity each identity's label points at (a swap stages identity ambiguity). The protected sequences
QE1, QE2 are declared for a later freeze and refused until docs/per003c/evaluation_protocol.json is FROZEN.

Output: <out>/<step>/<camera>.npz and meta.json (estimator INPUT: frames, calibration, labels per step);
        truth.json (SCORING ONLY: shank geometry per step, the phase names, when and how each hook moved)."""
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
PROTOCOL = ROOT / "docs/per003c/evaluation_protocol.json"
HOOK = (0.84, 0.0, 1.12)
S19, S17, H1, H2 = "ring_spanner_19", "ring_spanner_17", "wrench_hook_1", "wrench_hook_2"
Z19, Z17, R17, Y1 = 0.734, 0.735, 0.01088, -0.06
TASK_CAMS = ("overhead", "side", "side_right")


def cams(views, low):
    out = {f"q_d{int(d * 100):03d}_el{el:02d}_az{az}_r1280": {"eye": eye(HOOK, d, el, az), "look_at": HOOK, "up": (0.0, 0.0, 1.0), "fov_y": 50.0, "width": 1280, "height": 720} for d, el, az in views}
    out.update({f"q_d{int(d * 100):03d}_el{el:02d}_az{az}_r640": {"eye": eye(HOOK, d, el, az), "look_at": HOOK, "up": (0.0, 0.0, 1.0), "fov_y": 50.0, "width": 640, "height": 360} for d, el, az in low})
    return out


def shift(pose, d):
    return (tuple(c + x for c, x in zip(pose[0], d)), pose[1], pose[2])


def sequence(table, back1, on1, back2, hold2, move_a, move_b):
    """The common script. W17 works at hook 1; W19 and hook 2 are left alone (a control). `move_a` displaces hook 1 in
    plain view; `move_b` displaces it again while the ring hides its tip."""
    t17, a, ab = on_table(*table), move_a, tuple(x + y for x, y in zip(move_a, move_b))
    Z, ap, oh = (0.0, 0.0, 0.0), (lambda b, d: shift(approach(Y1, b, 0.004, -0.003, 6, -5), d)), (lambda x, d: shift(on_hook(Y1, x, R17, -4, 6), d))
    steps = [("ordinary", t17, Z)] * 3
    steps += [("gradual occlusion", ap(b, Z), Z) for b in back1]
    steps += [("complete occlusion", oh(x, Z), Z) for x in on1]
    steps += [("retreat", ap(b, Z), Z) for b in (0.03, 0.08)] + [("ordinary", t17, Z)]
    steps += [("after a visible disturbance", t17, a)] * 3
    steps += [("gradual occlusion", ap(b, a), a) for b in back2]
    steps += [("occluded, undisturbed", oh(hold2[0], a), a)]
    steps += [("after a hidden disturbance", oh(x, ab), ab) for x in hold2[1:]]
    steps += [("retreat", ap(b, ab), ab) for b in (0.03, 0.08)]
    steps += [("labels swapped", t17, ab)] * 2 + [("ordinary", t17, ab)] * 3
    out = []
    for i, (phase, pose, d1) in enumerate(steps):
        out.append({"phase": phase, "poses": {S17: pose, S19: on_table(0.66, 0.12, Z19, 70)}, "hook_shift": {H1: d1, H2: Z}, "cameras": "task" if i == 15 else "all",
                    "labels": {H1: H2, H2: H1} if phase == "labels swapped" else {H1: H1, H2: H2}})
    return out


SEQUENCES = {
    "Q1": {"task": "tool_hanging/wrenches", "episode": 0, "wrenches": (S19, S17), "hooks": (H1, H2), "pair": {S17: H1, S19: H2},
           "cameras": cams(((0.33, 12, 172), (0.44, 32, 196), (0.56, 58, 182), (0.70, 18, 152), (0.86, 38, 204), (0.50, 4, 188)), ((0.44, 32, 196), (0.70, 18, 152))),
           "steps": sequence((0.70, -0.10, Z17, 215), (0.09, 0.06, 0.04, 0.02, 0.008), (0.826, 0.838, 0.850), (0.05, 0.02, 0.006), (0.832, 0.840, 0.848), (0.0, 0.008, 0.005), (0.0, -0.006, 0.0))},
    # Q2: as Q1 with other cameras and poses, and the HIDDEN displacement along the hook's own axis (6 mm towards the board):
    # the rod stays on the cached axis line, so image evidence along that line is expected not to notice it.
    "Q2": {"task": "tool_hanging/wrenches", "episode": 0, "wrenches": (S19, S17), "hooks": (H1, H2), "pair": {S17: H1, S19: H2},
           "cameras": cams(((0.34, 10, 178), (0.46, 30, 162), (0.58, 56, 192), (0.72, 20, 208), (0.88, 40, 156), (0.51, 3, 182)), ((0.46, 30, 162), (0.72, 20, 208))),
           "steps": sequence((0.72, -0.11, Z17, 60), (0.095, 0.065, 0.042, 0.022, 0.009), (0.827, 0.839, 0.851), (0.055, 0.024, 0.007), (0.833, 0.841, 0.849), (0.0, -0.007, 0.006), (0.006, 0.0, 0.0))},
    # ---- protected sequences (declared for a later freeze; not rendered now): other cameras, other poses, other displacements
    "QE1": {"task": "tool_hanging/wrenches", "episode": 0, "wrenches": (S19, S17), "hooks": (H1, H2), "pair": {S17: H1, S19: H2},
            "cameras": cams(((0.36, 8, 184), (0.47, 28, 158), (0.60, 54, 198), (0.74, 22, 206), (0.90, 42, 164), (0.52, 2, 176)), ((0.47, 28, 158), (0.74, 22, 206))),
            "steps": sequence((0.74, -0.12, Z17, 140), (0.10, 0.07, 0.045, 0.025, 0.010), (0.828, 0.842, 0.854), (0.06, 0.03, 0.008), (0.830, 0.841, 0.852), (0.0, -0.009, 0.004), (0.0, 0.007, 0.003))},
    "QE2": {"task": "tool_hanging/wrenches", "episode": 0, "wrenches": (S19, S17), "hooks": (H1, H2), "pair": {S17: H1, S19: H2},
            "cameras": cams(((0.31, 16, 166), (0.42, 36, 190), (0.58, 62, 176), (0.68, 14, 210), (0.84, 34, 150), (0.48, 6, 194)), ((0.42, 36, 190), (0.68, 14, 210))),
            "steps": sequence((0.67, -0.08, Z17, 300), (0.085, 0.055, 0.035, 0.018, 0.006), (0.824, 0.836, 0.848), (0.045, 0.022, 0.007), (0.834, 0.843, 0.851), (0.0, 0.006, -0.006), (0.005, 0.0, 0.0))},     # QE2's hidden displacement is along the hook's axis
}
DEVELOPMENT, PROTECTED = ("Q1", "Q2"), ("QE1", "QE2")


def render(name, out_dir):
    import vabar
    vabar.install()
    from robosimstudio.assetlib.semantics.snapshot import Snapshot
    from robosimstudio.core.cameras import CameraSpec
    from robosimstudio_bench.envs.env import get_task, make_env
    from robosimstudio_bench.goals.query import query
    from scipy.spatial.transform import Rotation
    cfg, out_dir = SEQUENCES[name], Path(out_dir)
    if name in PROTECTED and not (PROTOCOL.exists() and json.loads(PROTOCOL.read_text()).get("status") == "FROZEN"):
        sys.exit(f"{name} is a protected sequence: not rendered before docs/per003c/evaluation_protocol.json is FROZEN")
    if out_dir.exists():
        sys.exit(f"{out_dir} exists: nothing is overwritten")
    inv = json.loads(INVESTIGATION.read_text())
    arm_y, arm_z = inv["mesh_local_mm"]["straight_arm_centroid_y_z"]
    reach = inv["mesh_local_mm"]["bounds"][1][0]
    task = get_task(cfg["task"])
    specs = [replace(c, channels=("depth", "seg")) for c in task.cameras] + [CameraSpec(name=n, near=0.01, far=4.0, channels=("depth", "seg"), **kw) for n, kw in cfg["cameras"].items()]
    env = make_env(replace(task, cameras=tuple(specs)), renderer="tiled")
    env.reset(episode_id=int(cfg["episode"]))
    handles, model = (env.handles if hasattr(env, "handles") else env.scene.handles), env.model
    out_dir.mkdir(parents=True)
    bq0, tf0 = env.state.body_q.numpy().copy(), model.shape_transform.numpy().copy()
    ids = {n: int(i) for i, n in handles.segmentation_names().items()}
    local, base = {}, {}
    for w in cfg["wrenches"]:
        body = int(handles.entity(w).body)
        f = query(Snapshot(ctx=env.make_context()), "geometry", f"{w}.ring", doc=env.doc)
        R0, p0 = matrix_from_quat(bq0[body][3:7]), bq0[body][:3]
        c_l, n_l = R0.T @ (np.array(f["center"]) - p0), R0.T @ np.array(f["normal"])
        h_l = -c_l - ((-c_l) @ n_l) * n_l
        local[w] = (body, c_l, n_l, h_l / np.linalg.norm(h_l), float(f["inner_r"]))
    for h in cfg["hooks"]:
        f = query(Snapshot(ctx=env.make_context()), "geometry", f"{h}.shank", doc=env.doc)
        xf = np.asarray(handles.entity(h).xform, dtype=np.float64)
        Rh, s, sid = Rotation.from_quat(xf[3:7]).as_matrix(), float(model.shape_scale.numpy()[int(handles.entity(h).visual_shapes[0])][0]), int(handles.entity(h).visual_shapes[0])
        base[h] = {"shape": sid, "declared": np.array(f["axis"], dtype=np.float64), "radius": float(f["radius"]), "visible": np.array([xf[:3] + Rh @ (np.array(p) * s) for p in ([reach, arm_y, arm_z], [0.0, arm_y, arm_z])])}
    meta = {"sequence": name, "task": cfg["task"], "segmentation_names": {str(i): n for n, i in ids.items()}, "wrenches": list(cfg["wrenches"]), "hooks": list(cfg["hooks"]), "pair": cfg["pair"],
            "cameras": [c.name for c in env.cameras], "camera_resolution": {c.name: [int(c.width), int(c.height)] for c in env.cameras}, "declared_cameras": cfg["cameras"], "steps": [], "render_s": [], "gpu_mib": []}
    truth = {"note": "SCORING ONLY. Not an estimator input.", "steps": []}
    try:
        for i, st in enumerate(cfg["steps"]):
            step, q, tf = f"s{i:02d}", bq0.copy(), tf0.copy()
            for w, (C, N, H) in st["poses"].items():
                body, c_l, n_l, h_l, r_in = local[w]
                C, N, H = (np.array(v, dtype=np.float64) for v in (C, N, H))
                N /= np.linalg.norm(N)
                H = H - (H @ N) * N
                H /= np.linalg.norm(H)
                R = np.stack([N, H, np.cross(N, H)], axis=1) @ np.linalg.inv(np.stack([n_l, h_l, np.cross(n_l, h_l)], axis=1))
                q[body][:3], q[body][3:7] = C - R @ c_l, quat_from_matrix(R)
            for h, d in st["hook_shift"].items():
                tf[base[h]["shape"]][:3] += np.array(d, dtype=tf.dtype)
            env.state.body_q.assign(q)
            model.shape_transform.assign(tf)
            t = time.monotonic()
            frames = env.renderer.render(env.state)
            for fr in frames.values():
                for ch in fr.values():
                    np.asarray(ch)
            meta["render_s"].append(round(time.monotonic() - t, 4))
            meta["gpu_mib"].append(gpu_mib())
            (out_dir / step).mkdir()
            delivered = [c.name for c in env.cameras if st["cameras"] == "all" or c.name in TASK_CAMS]
            for spec in env.cameras:
                if spec.name in delivered:
                    f = frames[spec.name]
                    np.savez_compressed(out_dir / step / f"{spec.name}.npz", depth=np.asarray(f["depth"]), seg=np.asarray(f["seg"]), K=np.asarray(spec.intrinsics, dtype=np.float64), camera_to_world=np.asarray(spec.pose_on_body(q), dtype=np.float64))
            meta["steps"].append({"step": step, "t": i, "cameras": delivered, "label_ids": {ident: ids[ent] for ident, ent in st["labels"].items()}, "calibration_id": "cal_0"})
            truth["steps"].append({"step": step, "t": i, "phase": st["phase"], "labels": st["labels"], "hook_shift_m": {h: list(d) for h, d in st["hook_shift"].items()},
                                   "shanks": {h: {"declared": {"axis": (base[h]["declared"] + np.array(st["hook_shift"][h])).round(6).tolist(), "radius": base[h]["radius"]}, "visible": {"axis": (base[h]["visible"] + np.array(st["hook_shift"][h])).round(6).tolist()}} for h in cfg["hooks"]}})
    finally:
        env.state.body_q.assign(bq0)
        model.shape_transform.assign(tf0)                                  # the run-time displacement never outlives this loop
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    (out_dir / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")
    print(json.dumps({"sequence": name, "steps": len(meta["steps"]), "cameras": len(meta["cameras"]), "render_s_median": float(np.median(meta["render_s"])), "gpu_mib_max": max([x for x in meta["gpu_mib"] if x is not None], default=None),
                      "phases": [s["phase"] for s in truth["steps"]]}), file=sys.__stdout__)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in SEQUENCES:
        sys.exit(__doc__)
    render(sys.argv[1], sys.argv[2])
