#!/usr/bin/env python3
"""SCALE001-M3: RUNTIME SIDECAR (simulator side). Installed into the environment server next to the evaluation-only
privileged recorder. It records, for every observation the server sends, the robot-side quantities that the M3
runtime interface declares as legitimate (docs/scale001/m3/runtime_interface.md) and nothing else:

  - camera calibration of the three policy cameras, exactly as RoboTwin's own get_obs() returned it for that
    observation (intrinsic_cv 3x3, extrinsic_cv 3x4 world->camera in OpenCV convention, cam2world_gl 4x4);
  - MEASURED arm joint positions (6 + 6) and measured finger positions (base finger joint of each gripper, metres, and
    normalized with the embodiment's gripper scale), next to the commanded gripper values;
  - the robot's TCP and end-link poses as the robot model computes them from its own joint state (forward
    kinematics, world frame, [x y z qw qx qy qz]);
  - static robot facts in the header: robot base poses, joint names, joint limits, gripper scale, image size.

It never records object, fixture or contact state, the success flag, or anything the task computes. It wraps the
task's get_obs to CAPTURE its return value (no second render) and reads joint state; it writes no simulator state and
draws no random numbers. Its records go to a separate directory (M3_RT_DIR) and are written before the server replies
to that step, so a client that has the reply can read the record of the same step.

  rt_<task>_seed<seed>_ep<NN>.jsonl   line 0 header; line k: step k (0 = after reset)"""
import json
import os

import numpy as np

CAMS = ("head_camera", "left_camera", "right_camera")


def _l(a):
    return np.asarray(a, dtype=np.float64).round(6).tolist()


def _pose(p):
    return _l(list(p.p) + list(p.q))


class Sidecar:
    def __init__(self, out_dir):
        self.dir, self.f, self.n, self.raw = out_dir, None, 0, None
        os.makedirs(out_dir, exist_ok=True)

    def _close(self):
        if self.f is not None:
            self.f.close()
            self.f = None

    def _fingers(self, robot):
        out = []
        for ent, grip, scale in ((robot.left_entity, robot.left_gripper, robot.left_gripper_scale), (robot.right_entity, robot.right_gripper, robot.right_gripper_scale)):
            q, act = ent.get_qpos(), ent.get_active_joints()
            v = float(q[act.index(grip[0][0])])
            out.append((v, float(np.clip((v - scale[0]) / (scale[1] - scale[0]), 0, 1))))
        return out

    def record(self, env, step):
        e, raw = env._env, self.raw or {}
        r = e.robot
        cams = {c: {k: _l(raw["observation"][c][k]) for k in ("intrinsic_cv", "extrinsic_cv", "cam2world_gl")} for c in CAMS if c in raw.get("observation", {})}
        lq, rq = r.get_left_arm_real_jointState(), r.get_right_arm_real_jointState()
        fl, fr = self._fingers(r)
        line = {"step": step, "qpos_measured": _l(lq[:6] + rq[:6]), "gripper_cmd": _l([lq[6], rq[6]]), "finger_m": _l([fl[0], fr[0]]), "gripper_measured": _l([fl[1], fr[1]]),
                "tcp_pose": {"left": _l(r.get_left_tcp_pose()), "right": _l(r.get_right_tcp_pose())}, "endlink_pose": {"left": _pose(r.left_ee.global_pose), "right": _pose(r.right_ee.global_pose)},
                "cameras": cams}
        self.f.write(json.dumps(line) + "\n")
        self.f.flush()

    def on_reset(self, env, seed):
        self._close()
        e = env._env
        r = e.robot
        lim = {}
        for side, ent, names in (("left", r.left_entity, r.left_arm_joints_name), ("right", r.right_entity, r.right_arm_joints_name)):
            act = ent.get_active_joints()
            lim[side] = [_l(j.get_limits()[0]) for j in act if j.get_name() in names]
        self.f = open(os.path.join(self.dir, f"rt_{env.task_name}_seed{seed}_ep{self.n:02d}.jsonl"), "w")
        self.n += 1
        hdr = {"header": True, "task": env.task_name, "seed": int(seed), "image_hw": [env.observation_height, env.observation_width] if hasattr(env, "observation_height") else None,
               "robot_base_pose": {"left": _pose(r.left_entity_origion_pose), "right": _pose(r.right_entity_origion_pose)},
               "arm_joint_names": {"left": list(r.left_arm_joints_name), "right": list(r.right_arm_joints_name)}, "arm_joint_limits": lim,
               "gripper_scale": {"left": list(r.left_gripper_scale), "right": list(r.right_gripper_scale)}, "gripper_bias": [r.left_gripper_bias, r.right_gripper_bias],
               "action_layout": "14-D absolute joint targets: [left joints 1-6, left gripper (0 closed .. 1 open), right joints 1-6, right gripper]"}
        self.f.write(json.dumps(hdr) + "\n")
        self.record(env, 0)


def install(RT, out_dir):
    sc = Sidecar(out_dir)
    _go, _reset, _step, _close = RT.RoboTwinEnv._get_obs, RT.RoboTwinEnv.reset, RT.RoboTwinEnv.step, RT.RoboTwinEnv.close

    def _get_obs(self):
        orig = self._env.get_obs

        def cap():
            sc.raw = orig()
            return sc.raw
        self._env.get_obs = cap
        try:
            return _go(self)
        finally:
            del self._env.get_obs                     # restore the bound method

    def reset(self, seed=None, **kw):
        res = _reset(self, seed=seed, **kw)
        sc.on_reset(self, self.episode_index - self._reset_stride if seed is None else seed)
        return res

    def step(self, action):
        res = _step(self, action)
        sc.record(self, self._step_count)
        return res

    def close(self):
        sc._close()
        return _close(self)

    RT.RoboTwinEnv._get_obs, RT.RoboTwinEnv.reset, RT.RoboTwinEnv.step, RT.RoboTwinEnv.close = _get_obs, reset, step, close
    import atexit
    atexit.register(sc._close)
    return sc
