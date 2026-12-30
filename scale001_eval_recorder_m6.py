#!/usr/bin/env python3
"""SCALE001-M6-R1 cloth simulator process (ClothDojo on Newton). Runs in the ISOLATED M6 environment
(external/scale001_m6/venv), started only by the trusted driver m6_r1.py with an allowlisted environment.

The file name is deliberate: scale001_m4_simguard.py (unchanged, hash-pinned) recognises a python process whose first
arguments contain "scale001_eval_recorder", so every existing simulator start path refuses while this process lives.

DIAGNOSTIC ONLY. No agent, no model, no policy, no teacher. The only commands sent to the robot are NEUTRAL:
  hold      the joint angles and gripper openness the robot already has
  wiggle    one arm joint moved by a small fixed offset and back, both grippers closed and opened once in free space
            (action semantics and tracking; it reaches for nothing)
Nothing here selects a grasp point, a fold line or a waypoint.

  python scale001_eval_recorder_m6.py <run> <op> <out_json> <params_json>
  ops: envcheck | fold | score
It refuses to start unless the driver holds the cloth registration for <run> (m6_guard), so a direct or accidental
invocation (a test, a shell) starts no simulator."""
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import m6_guard as G

M6 = G.M6
SRC = M6 / "ClothDojo"
BENCH = M6 / "hf/benchmark"
ASSETS = BENCH / "assets"
COND = BENCH / "conditions/nocs-fold"
SCENARIO = SRC / "configs/rollout/shirt_fold_eval_40s.yaml"


def _rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def _gate(run):
    reg = G.registration()
    if reg is None or reg["state"] != "live" or reg["run"] != run:
        sys.exit(f"refused: no live cloth registration for run {run!r} (start through m6_r1.py)")
    why = G.busy(own_registration=True)
    if why:
        sys.exit(f"refused: {why}")


def _versions():
    import importlib.metadata as md
    out = {"python": sys.version.split()[0]}
    for p in ("newton", "warp-lang", "mujoco", "mujoco-warp", "usd-core", "newton-usd-schemas", "numpy", "scipy", "trimesh", "opencv-python-headless", "clothdojo"):
        try:
            out[p] = md.version(p)
        except Exception as e:  # noqa: BLE001
            out[p] = f"UNAVAILABLE ({type(e).__name__})"
    return out


def _device_facts(wp):
    d = wp.get_device("cuda:0")
    out = {"warp_config_cache": str(wp.config.kernel_cache_dir), "cuda_devices": [str(x) for x in wp.get_cuda_devices()], "name": d.name, "arch": getattr(d, "arch", None),
           "is_cuda": bool(d.is_cuda), "total_memory_mb": round(d.total_memory / 2**20, 1), "display_env": os.environ.get("DISPLAY"), "wayland_env": os.environ.get("WAYLAND_DISPLAY")}
    for k in ("driver_version", "toolkit_version"):
        try:
            v = getattr(wp.context.runtime, k, None)
            out[k] = list(v) if isinstance(v, tuple) else v
        except Exception:  # noqa: BLE001
            out[k] = None
    return out


def _gpu_mb(wp):
    d = wp.get_device("cuda:0")
    return {"free_mb": round(d.free_memory / 2**20, 1), "used_on_device_mb": round((d.total_memory - d.free_memory) / 2**20, 1)}


def envcheck(p):
    """Versions, device facts and upstream's own acceptance check (clothdojo.sim.check.run_shirt_flatten_check)."""
    t0 = time.perf_counter()
    import warp as wp
    wp.init()
    out = {"versions": _versions(), "device": _device_facts(wp), "import_s": round(time.perf_counter() - t0, 2), "gpu_before": _gpu_mb(wp)}
    from clothdojo.sim.check import run_shirt_flatten_check
    t = time.perf_counter()
    out["official_sim_check"] = run_shirt_flatten_check(ASSETS, device="cuda:0", world_count=1)
    out["official_sim_check_s"] = round(time.perf_counter() - t, 2)
    out["gpu_after"] = _gpu_mb(wp)
    return out


def _np(a):
    return a.numpy() if hasattr(a, "numpy") else a


def fold(p):
    """One official shirt_fold initialization on a diagnostic garment, neutral commands, official state saving."""
    import numpy as np
    t_start = time.perf_counter()
    import warp as wp
    wp.init()
    from dataclasses import replace

    from clothdojo.assets import GarmentLibrary
    from clothdojo.rollout.initial_states import InitialStatePool, validate_pool_compatibility
    from clothdojo.rollout.newton import NewtonTrajectoryEpisode
    from clothdojo.rollout.render import ShirtFlattenCameraObservation
    from clothdojo.rollout.scenario import load_rollout_scenario
    from clothdojo.sim import grasp as GR
    from clothdojo.sim.runtime import ShirtFlattenRuntime
    from clothdojo.sim.scene import ARM_JOINTS, GRIPPER_JOINTS, ShirtFlattenSpec, build_scene

    garment, index, steps, mode = p["garment"], int(p["state_index"]), int(p["steps"]), p["mode"]
    out_dir = Path(p["out_dir"])
    out = {"garment": garment, "state_index": index, "steps_requested": steps, "mode": mode, "import_s": round(time.perf_counter() - t_start, 2), "gpu_before": _gpu_mb(wp)}

    pool_path = COND / "states" / garment / "states.npz"
    pool = InitialStatePool.load(pool_path)
    scenario = replace(load_rollout_scenario(SCENARIO), garment_id=garment, seed=int(pool.seeds[index]))
    if p.get("steps_override_scenario"):
        scenario = replace(scenario, steps=steps)
    garment_path = GarmentLibrary(ASSETS).converted(garment)
    validate_pool_compatibility(pool, garment_path=garment_path, particle_count=pool.particle_count)
    out["pool"] = {"states": int(pool.state_count), "particles": int(pool.particle_count), "seed_of_this_state": int(pool.seeds[index]), "metadata_keys": sorted(pool.metadata),
                   "has_cold_robot_state": "cold_robot_state" in pool.metadata}
    out["scenario"] = scenario.to_json_dict()

    t = time.perf_counter()
    scene = build_scene(ASSETS, task_name=scenario.task_name, spec=ShirtFlattenSpec(garment_id=garment, world_count=1), device="cuda:0", visuals=True, cloth_visual="white")
    out["build_scene_s"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    runtime = ShirtFlattenRuntime(scene)
    out["runtime_init_s"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    camera = ShirtFlattenCameraObservation(scene, width=640, height=480)
    out["camera_init_s"] = round(time.perf_counter() - t, 2)
    model = runtime.model
    out["scene"] = {"robot_id": scene.robot_profile.robot_id, "bodies": int(model.body_count), "particles": int(model.particle_count), "joint_dofs": int(model.joint_dof_count),
                    "arm_joints": list(ARM_JOINTS), "gripper_joints": list(GRIPPER_JOINTS), "camera_names": list(camera.camera_names),
                    "control_fps": int(runtime.spec.control_fps), "sim_substeps": int(runtime.spec.sim_substeps), "control_dt_s": runtime.control_dt,
                    "cuda_graph": bool(runtime.cuda_graph_enabled), "table_position": list(runtime.spec.table_position), "table_half_extents": list(runtime.spec.table_half_extents)}
    lim = {"arm_lower_rad": _np(scene.arms.get_attribute("joint_limit_lower", model)).reshape(-1).tolist(), "arm_upper_rad": _np(scene.arms.get_attribute("joint_limit_upper", model)).reshape(-1).tolist(),
           "gripper_lower": _np(scene.grippers.get_attribute("joint_limit_lower", model)).reshape(-1).tolist(), "gripper_upper": _np(scene.grippers.get_attribute("joint_limit_upper", model)).reshape(-1).tolist(),
           "model_limit_attributes": sorted(a for a in dir(model) if a.startswith("joint_") and any(k in a for k in ("limit", "velocity", "effort", "armature", "target"))),
           "grasp_constants": {k: getattr(GR, k) for k in ("ATTACH_OPENNESS_THRESHOLD", "RELEASE_OPENNESS_THRESHOLD", "_CAPTURE_RADIUS", "_ATTACH_PATCH_MAX", "_ATTACH_FORCE_MAX", "_ATTACH_KE", "_ATTACH_KD")}}
    for a in ("joint_velocity_limit", "joint_effort_limit"):
        try:
            v = _np(scene.arms.get_attribute(a, model)).reshape(-1)
            lim[a + "_arms"] = v.tolist()
        except Exception as e:  # noqa: BLE001
            lim[a + "_arms"] = f"UNAVAILABLE ({type(e).__name__}: {str(e)[:80]})"
    out["limits"] = lim

    # the official restoration of a released initial state (rollout/trajectory_collection.py)
    t = time.perf_counter()
    runtime.reset()
    wi = np.asarray([index])
    runtime.restore_particles(np.ascontiguousarray(pool.particle_q[wi]), np.ascontiguousarray(pool.particle_qd[wi]))
    cold = pool.metadata.get("cold_robot_state")
    if cold is not None:
        joints = np.asarray(cold["joint_q"], dtype=np.float32)
        opened = np.asarray(cold["gripper_open_state"], dtype=np.float32)
        runtime.restore_rigid_state_batch(np.ascontiguousarray(joints[wi]), np.zeros((1, model.joint_dof_count), dtype=np.float32))
        runtime.grasp.previous_open.assign(np.ascontiguousarray(opened[wi]))
        for view in (scene.arms, scene.grippers):
            view.set_attribute("joint_target_q", runtime.control, view.get_attribute("joint_q", runtime.state_0))
    wp.synchronize_device("cuda:0")
    out["restore_initial_state_s"] = round(time.perf_counter() - t, 3)
    q0 = runtime.state_0.particle_q.numpy()
    table_top = runtime.spec.table_position[2] + runtime.spec.table_half_extents[2]
    out["initial_cloth"] = {"extent_xyz_m": (q0.max(0) - q0.min(0)).round(4).tolist(), "centre_xyz_m": q0.mean(0).round(4).tolist(), "height_above_table_p99_m": round(float(np.percentile(q0[:, 2], 99) - table_top), 4),
                            "note": "summary of privileged particle positions, for the trusted record only"}

    traj = out_dir / f"traj_{p['label']}" if p.get("save") else None
    meta = {"asset_id": garment, "policy_kind": "none", "policy": {"backend": "m6r1_neutral_diagnostic", "mode": mode}, "policy_seed": 0, "cloth_visual": "white",
            "initial_state": {"pool_sha256": hashlib.sha256(pool_path.read_bytes()).hexdigest(),
                              "index": index, "seed": int(pool.seeds[index])}}
    ep = NewtonTrajectoryEpisode(runtime, (traj,), (scenario,), assets_root=ASSETS, observation_provider=camera, trajectory_metadata=(meta,), producer="scale001-m6r1-diagnostic",
                                 training_eligible=False, compressed=True, storage_kind="full")
    ok = False
    try:
        t = time.perf_counter()
        obs = ep.observe()
        out["first_observation_s"] = round(time.perf_counter() - t, 3)
        out["observation"] = {k: {"shape": list(v.shape), "dtype": str(v.dtype), **({"min": int(v.min()), "max": int(v.max()), "mean": round(float(v.mean()), 2)} if v.dtype == np.uint8 else {})} for k, v in obs.items()}
        state0 = obs["observation.state"][0].astype(np.float32)
        out["state_vector_initial"] = state0.round(5).tolist()
        import cv2
        for k, v in obs.items():
            if v.dtype == np.uint8:
                cv2.imwrite(str(out_dir / f"{p['label']}_{k.split('.')[-1]}_first.png"), cv2.cvtColor(v[0], cv2.COLOR_RGB2BGR))

        hold = state0.copy()
        t_step, t_obs, t_sync, rigid_contacts, attached, track = [], [], [], [], [], []
        nonfinite_at = None
        every = max(1, int(p.get("observe_every", 8)))
        for i in range(steps):
            a = hold.copy()
            if mode == "wiggle":                                   # neutral: one joint out and back, grippers closed once and opened again, in free space
                if 50 <= i < 150:
                    a[0] = hold[0] + 0.05
                if 200 <= i < 300:
                    a[6] = a[13] = 0.0
            t = time.perf_counter()
            ep.step(a[None])
            wp.synchronize_device("cuda:0")
            t_step.append(time.perf_counter() - t)
            if i % every == every - 1:
                t = time.perf_counter()
                ep.synchronize()                                   # the official execution-window boundary: saved states are drained to the writer
                t_sync.append(time.perf_counter() - t)
                t = time.perf_counter()
                o = ep.observe()
                t_obs.append(time.perf_counter() - t)
                s = o["observation.state"][0]
                track.append([i + 1, float(s[0]), float(s[6]), float(s[13])])
                if not np.isfinite(s).all():
                    nonfinite_at = i + 1
                    break
            if i % 50 == 49:
                g = runtime.grasp.capture_all_states()[0]
                attached.append([i + 1, g["grasp_attached"].tolist(), g["grasp_pin_count"].tolist()])
                try:
                    rigid_contacts.append([i + 1, int(_np(runtime.rigid_contacts.rigid_contact_count)[0])])
                except Exception as e:  # noqa: BLE001
                    rigid_contacts = f"UNAVAILABLE ({type(e).__name__}: {str(e)[:80]})"
        steps_done = len(t_step)
        ts = np.asarray(t_step)
        out["stepping"] = {"steps_done": steps_done, "first_step_s": round(float(ts[0]), 3), "step_ms_median": round(float(np.median(ts[1:]) * 1e3), 3), "step_ms_p95": round(float(np.percentile(ts[1:], 95) * 1e3), 3),
                           "step_ms_max_after_first": round(float(ts[1:].max() * 1e3), 3), "sim_seconds": steps_done * runtime.control_dt, "wall_s_steps_only": round(float(ts.sum()), 2),
                           "realtime_factor_steps_only": round(steps_done * runtime.control_dt / float(ts.sum()), 3), "note": "each step is followed by a device synchronisation, so the time is the completed step"}
        if t_obs:
            to = np.asarray(t_obs)
            out["observation_latency"] = {"n": len(to), "ms_median": round(float(np.median(to) * 1e3), 3), "ms_p95": round(float(np.percentile(to, 95) * 1e3), 3), "what": "joint state read-back plus three 640x480 camera renders and their copy to the host"}
        if t_sync:
            out["state_saving_per_window_ms_median"] = round(float(np.median(t_sync) * 1e3), 3)
        tr = []
        for _ in range(5):
            t = time.perf_counter()
            camera(runtime)
            tr.append(time.perf_counter() - t)
        out["render_only_ms_median"] = round(float(np.median(tr) * 1e3), 3)
        out["nonfinite_state_at_step"] = nonfinite_at
        out["tracking_samples_step_joint1_gripL_gripR"] = [[r[0]] + [round(x, 4) for x in r[1:]] for r in track if r[0] in (48, 56, 104, 144, 152, 200, 248, 296, 304, 352, 400)] if mode == "wiggle" else track[-2:]
        out["grasp_attached_every_50_steps"] = attached[:12]
        out["grasp_ever_attached"] = any(any(x) for _, x, _ in attached)
        out["rigid_contact_count_every_50_steps"] = rigid_contacts[:12] if isinstance(rigid_contacts, list) else rigid_contacts
        final = ep.observe()
        for k, v in final.items():
            if v.dtype == np.uint8:
                cv2.imwrite(str(out_dir / f"{p['label']}_{k.split('.')[-1]}_last.png"), cv2.cvtColor(v[0], cv2.COLOR_RGB2BGR))
        out["state_vector_final"] = final["observation.state"][0].round(5).tolist()
        q1 = runtime.state_0.particle_q.numpy()
        out["final_particles_finite"] = bool(np.isfinite(q1).all())
        np.save(out_dir / f"final_particles_{p['label']}.npy", q1.astype(np.float32))
        out["cloth_displacement_from_initial_m"] = {"mean": round(float(np.linalg.norm(q1 - q0, axis=1).mean()), 5), "max": round(float(np.linalg.norm(q1 - q0, axis=1).max()), 5)}
        out["gpu_peak_point"] = _gpu_mb(wp)
        t = time.perf_counter()
        if traj is not None and steps_done == scenario.steps:
            ep.close()
            out["trajectory"] = {"dir": str(traj), "write_s": round(time.perf_counter() - t, 2), "files": {f.name: f.stat().st_size for f in sorted(traj.iterdir())}, "bytes": sum(f.stat().st_size for f in traj.iterdir())}
        else:
            ep.abort()
            out["trajectory"] = None
        ok = True
    finally:
        if not ok:
            try:
                ep.abort()
            except Exception:  # noqa: BLE001
                pass
    t = time.perf_counter()
    runtime.close()
    out["runtime_close_s"] = round(time.perf_counter() - t, 3)
    out["gpu_after_close"] = _gpu_mb(wp)
    return out


def score(p):
    """Upstream's offline scorer on a saved trajectory. No Newton, no GPU (the device is hidden by the driver)."""
    t0 = time.perf_counter()
    from clothdojo.evaluation.metric import load_canonical_template
    from clothdojo.evaluation.protocol import load_evaluation_protocol
    from clothdojo.evaluation.scoring import score_evaluation_trajectory
    protocol = load_evaluation_protocol(COND / "protocol.json")
    template = load_canonical_template(COND / "templates" / f"{p['garment']}.npz")
    out = {"import_and_load_s": round(time.perf_counter() - t0, 2), "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "protocol": {"id": protocol.protocol_id, "is_fold": bool(protocol.is_fold), "control_fps": protocol.control_fps, "horizon_steps": protocol.horizon_steps, "metric_stride": protocol.metric_stride},
           "template": {"asset_id": template.asset_id, "particles": int(template.particle_q.shape[0])}}
    t = time.perf_counter()
    scored = score_evaluation_trajectory(p["trajectory"], template, protocol, assets_root=ASSETS)
    out["scoring_s"] = round(time.perf_counter() - t, 2)
    out["result"] = scored.result.to_json_dict()
    out["curve"] = {"samples": int(len(scored.sample_steps)), "columns": ["fold_quality", "speed_rms_m_s"], "fold_quality_min": round(float(scored.curve[:, 0].min()), 5), "fold_quality_max": round(float(scored.curve[:, 0].max()), 5),
                    "first": [round(float(x), 5) for x in scored.curve[0]], "last": [round(float(x), 5) for x in scored.curve[-1]]}
    out["modules_loaded"] = {m: (m in sys.modules) for m in ("warp", "newton", "torch", "mujoco")}
    return out


OPS = {"envcheck": envcheck, "fold": fold, "score": score}

if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[2] not in OPS:
        sys.exit("usage: scale001_eval_recorder_m6.py <run> <op> <out_json> <params_json>   (ops: envcheck, fold, score)")
    run, op, dst, params = sys.argv[1], sys.argv[2], Path(sys.argv[3]), json.loads(sys.argv[4])
    _gate(run)
    t0 = time.time()
    try:
        res = {"op": op, "ok": True, **OPS[op](params)}
    except Exception as e:  # noqa: BLE001
        import traceback
        res = {"op": op, "ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
    res.update(wall_s=round(time.time() - t0, 2), host_peak_rss_mb=_rss_mb(), pid=os.getpid())
    dst.write_text(json.dumps(res, indent=1))
    sys.exit(0 if res["ok"] else 1)
