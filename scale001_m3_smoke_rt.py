#!/usr/bin/env python3
"""SCALE001-M3-A generic robot-control smoke test (inside the simulator image; non-declared smoke seed only; no policy,
no task attempt). Checks the 14-D action semantics, cadence, gripper convention, measured-vs-commanded tracking and the
runtime sidecar, and saves frames + calibration for the projection check (scale001_m3_runtime.py check-calibration).

  python scale001_m3_smoke_rt.py <out_dir> [seed=7030] [task=hanging_mug]"""
import json
import os
import sys
import time


def main(out, seed=7030, task="hanging_mug"):
    import numpy as np
    import sapien
    import sapien.render as R
    from PIL import Image
    _r = R.set_ray_tracing_denoiser
    R.set_ray_tracing_denoiser = sapien.render.set_ray_tracing_denoiser = lambda name: _r("optix")
    os.chdir(os.environ["ROBOTWIN_ROOT"])
    from lerobot.sim.integrations import robotwin as RT
    sys.path.insert(0, "/m0")
    import scale001_m3_sidecar as SC
    SC.install(RT, f"{out}/rt")
    env = RT.RoboTwinEnv(task_name=task, episode_index=0, n_envs=1, episode_length=RT.DEFAULT_EPISODE_LENGTH, action_mode="joint")
    t0 = time.time()
    obs, _ = env.reset(seed=int(seed))
    res = {"reset_s": round(time.time() - t0, 2), "pixels": {k: [list(v.shape), str(v.dtype)] for k, v in obs["pixels"].items()}, "agent_pos": np.asarray(obs["agent_pos"]).round(4).tolist()}
    os.makedirs(f"{out}/frames", exist_ok=True)

    def save(o, s):
        for k, v in o["pixels"].items():
            Image.fromarray(np.asarray(v)).save(f"{out}/frames/s{s:03d}_{k}.png")
    save(obs, 0)
    q0 = np.asarray(obs["agent_pos"], dtype=np.float32)
    plan = []                                                  # (label, target) generic joint moves, then back
    for j, d in ((0, 0.15), (1, 0.15), (7, -0.15), (8, 0.15)):
        t = q0.copy(); t[j] += d
        plan += [(f"joint{j}+{d}", t)] * 8 + [(f"joint{j} back", q0)] * 8
    for g in (6, 13):
        for val in (0.0, 1.0):
            t = q0.copy(); t[g] = val
            plan += [(f"grip{g}={val}", t)] * 6
    plan += [("big jump joint1 +0.8", (lambda t: (t.__setitem__(1, t[1] + 0.8), t)[1])(q0.copy()))] * 3 + [("back", q0)] * 3
    rows, s = [], 0
    for label, tgt in plan:
        t = time.time()
        o, rew, term, trunc, info = env.step(np.asarray(tgt, dtype=np.float32))
        s += 1
        rows.append({"step": s, "label": label, "dt": round(time.time() - t, 3), "cmd_err": float(np.abs(np.asarray(o["agent_pos"]) - tgt).max())})
        if s in (8, 16, 40, 60, 80):
            save(o, s)
    # generic IK phase: drive each TCP to points in front of the robot (position only), in bounded joint steps
    import scale001_m3_kin as K
    rt0 = [json.loads(l) for l in open(f"{out}/rt/rt_{task}_seed{seed}_ep00.jsonl")]
    kin = K.Kinematics("/m0/robot.urdf", rt0[0]["robot_base_pose"]["left"])
    ikrows = []
    cur = np.asarray(o["agent_pos"], dtype=np.float64)
    for side, goal in (("left", (-0.12, -0.12, 0.95)), ("left", (-0.05, 0.0, 0.88)), ("right", (0.12, -0.12, 0.95)), ("right", (0.05, 0.0, 0.88))):
        sl = slice(0, 6) if side == "left" else slice(7, 13)
        Tg = kin.fk(side, cur[sl])["tcp"].copy()
        Tg[:3, 3] = goal
        q, info = kin.ik(side, Tg, cur[sl], orientation=False)
        tgt = cur.copy(); tgt[sl] = q
        n = int(np.ceil(np.abs(tgt - cur).max() / 0.05))
        for i in range(1, n + 1):
            o, *_ = env.step(np.asarray(cur + (tgt - cur) * i / n, dtype=np.float32)); s += 1
        for _ in range(10):
            o, *_ = env.step(np.asarray(tgt, dtype=np.float32)); s += 1
        cur = tgt
        save(o, s)
        last = json.loads(open(f"{out}/rt/rt_{task}_seed{seed}_ep00.jsonl").readlines()[-1])
        meas = np.asarray(last["qpos_measured"][:6] if side == "left" else last["qpos_measured"][6:])
        ikrows.append({"side": side, "goal": goal, "ik": info, "steps_to_goal": n + 10, "frame_step": s, "tcp_from_measured_err_m": float(np.linalg.norm(kin.fk(side, meas)["tcp"][:3, 3] - np.asarray(goal))),
                       "tcp_reported_err_m": float(np.linalg.norm(np.asarray(last["tcp_pose"][side][:3]) - np.asarray(goal)))})
    res["ik_phase"] = ikrows
    rt = [json.loads(l) for l in open(f"{out}/rt/rt_{task}_seed{seed}_ep00.jsonl")]
    H, recs = rt[0], {r["step"]: r for r in rt[1:]}
    track = []
    for r in rows:
        m, a = recs[r["step"]], None
        track.append({"step": r["step"], "label": r["label"], "dt": r["dt"], "state_eq_target": r["cmd_err"] < 1e-3, "meas_minus_cmd_arm_max": round(float(np.abs(np.asarray(m["qpos_measured"]) - np.r_[np.asarray(o["agent_pos"])[:6], np.asarray(o["agent_pos"])[7:13]]).max()), 4) if r["step"] == s else None,
                      "gripper_cmd": m["gripper_cmd"], "gripper_measured": m["gripper_measured"]})
    res.update(header={k: H[k] for k in ("robot_base_pose", "arm_joint_names", "arm_joint_limits", "gripper_scale", "action_layout")}, steps=len(rows), dt_median=float(np.median([r["dt"] for r in rows])), dt_max=float(max(r["dt"] for r in rows)),
               all_states_equal_target=all(r["cmd_err"] < 1e-3 for r in rows), track=track, rt_lines=len(rt), rt_keys=sorted(recs[0].keys()), cameras=sorted(recs[0]["cameras"].keys()))
    json.dump(res, open(f"{out}/smoke_rt.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k in ("ik_phase", "dt_median", "all_states_equal_target")}, indent=1)[:3000])


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    main(sys.argv[1], **kw)
