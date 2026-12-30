#!/usr/bin/env python3
"""SCALE001-M2 B4: exact state-branching feasibility inside the simulator process (no policy).

Replays a recorded action sequence on its seed through the pinned RoboTwin wrapper (OptiX as declared), and at step
B saves the simulator state with PhysxCpuSystem.pack() plus the wrapper step counter and every scalar / numpy
attribute of the task environment. It continues M recorded actions (continuation 1), restores the saved state, then
replays the same M actions again (continuation 2). Per step it records the 14-D returned state, SHA-256 of each
camera image, the success flag, and all task-object poses (pack_poses). Reports bitwise agreement.

  python scale001_m2_branch_test.py <steps.jsonl> <task> <seed> <B> <M> <out.json>"""
import copy
import hashlib
import json
import os
import sys


def main(steps_path, task, seed, B, M, out):
    import numpy as np
    import sapien
    import sapien.render as R
    _r = R.set_ray_tracing_denoiser
    R.set_ray_tracing_denoiser = sapien.render.set_ray_tracing_denoiser = lambda name: _r("optix")
    os.chdir(os.environ["ROBOTWIN_ROOT"])
    from lerobot.sim.integrations import robotwin as RT
    B, M = int(B), int(M)
    acts = [s["action"] for s in map(json.loads, open(steps_path)) if "action" in s]
    env = RT.RoboTwinEnv(task_name=task, episode_index=0, n_envs=1, episode_length=RT.DEFAULT_EPISODE_LENGTH, action_mode="joint")
    obs, _ = env.reset(seed=int(seed))
    E = env._env
    sysx = E.scene.physx_system

    def rec(o, info=None):
        return {"state": np.asarray(o["agent_pos"]).tolist(), "img": {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()[:16] for k, v in sorted(o["pixels"].items())},
                "poses": hashlib.sha256(E.scene.pack_poses() if isinstance(E.scene.pack_poses(), bytes) else str(E.scene.pack_poses()).encode()).hexdigest()[:16],
                "success": None if info is None else bool(info.get("is_success"))}
    for a in acts[:B]:
        obs, r, term, trunc, info = env.step(np.asarray(a, dtype=np.float32))
    snap_phys = sysx.pack()
    arts = E.scene.get_all_articulations()
    snap_art = [(a.get_qpos().copy(), a.get_qvel().copy(), a.get_qacc().copy() if hasattr(a, "get_qacc") else None,
                 [(j.get_drive_target().copy() if hasattr(j.get_drive_target(), "copy") else j.get_drive_target(), j.get_drive_velocity_target().copy() if hasattr(j.get_drive_velocity_target(), "copy") else j.get_drive_velocity_target()) for j in a.get_active_joints()],
                 a.get_root_pose()) for a in arts]
    dyn = sysx.get_rigid_dynamic_components()
    snap_dyn = [(c.entity.get_pose(), c.get_linear_velocity().copy(), c.get_angular_velocity().copy()) for c in dyn]
    snap_attr = {k: copy.deepcopy(v) for k, v in vars(E).items() if isinstance(v, (int, float, bool, str, np.ndarray, np.generic)) or v is None}
    snap_step = env._step_count
    at_branch = rec(obs, info)
    c1 = []
    for a in acts[B:B + M]:
        obs, r, term, trunc, info = env.step(np.asarray(a, dtype=np.float32))
        c1.append(rec(obs, info))
    sysx.unpack(snap_phys)
    if os.environ.get("M2_FULL_RESTORE") == "1":
        for a, (q, qv, qa, drv, root) in zip(arts, snap_art):
            a.set_root_pose(root)
            a.set_qpos(q)
            a.set_qvel(qv)
            if qa is not None and hasattr(a, "set_qacc"):
                a.set_qacc(qa)
            for j, (t, vt) in zip(a.get_active_joints(), drv):
                j.set_drive_target(t)
                j.set_drive_velocity_target(vt)
        for c, (pose, lv, av) in zip(dyn, snap_dyn):
            c.entity.set_pose(pose)
            c.set_linear_velocity(lv)
            c.set_angular_velocity(av)
    for k, v in snap_attr.items():
        setattr(E, k, copy.deepcopy(v))
    env._step_count = snap_step
    c2 = []
    for a in acts[B:B + M]:
        obs, r, term, trunc, info = env.step(np.asarray(a, dtype=np.float32))
        c2.append(rec(obs, info))
    n = min(len(c1), len(c2))
    first_state = next((i for i in range(n) if c1[i]["state"] != c2[i]["state"]), None)
    first_img = next((i for i in range(n) if c1[i]["img"] != c2[i]["img"]), None)
    first_pose = next((i for i in range(n) if c1[i]["poses"] != c2[i]["poses"]), None)
    maxdiff = max(float(np.max(np.abs(np.asarray(c1[i]["state"]) - np.asarray(c2[i]["state"])))) for i in range(n)) if n else None
    res = {"task": task, "seed": int(seed), "branch_step": B, "continuation_steps": n, "packed_bytes": len(snap_phys), "full_restore": os.environ.get("M2_FULL_RESTORE") == "1", "restored_scalar_attributes": len(snap_attr),
           "state_bitwise_identical_all_steps": first_state is None, "first_state_difference_step": None if first_state is None else B + 1 + first_state,
           "max_abs_state_difference": maxdiff, "images_identical_all_steps": first_img is None, "first_image_difference_step": None if first_img is None else B + 1 + first_img,
           "object_poses_identical_all_steps": first_pose is None, "success_sequences_equal": [x["success"] for x in c1] == [x["success"] for x in c2]}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    if len(sys.argv) != 7:
        sys.exit(__doc__)
    main(*sys.argv[1:])
