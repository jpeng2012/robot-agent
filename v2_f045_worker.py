#!/usr/bin/env python3
"""V2-F045 simulator side: the V2 goal-conditioned skills (F028 reach-to-grasp, F035 transport-and-place) on a RoboCasa
kitchen counter. (V1 has unrelated files named f045*; this milestone is v2_f045_*.)

  python v2_f045_worker.py probe                                        geometry and torso check (no policy)
  python v2_f045_worker.py expert <out.jsonl> <object> <first> <n>      scripted goal-conditioned experts, one object: grasp, then place
  python v2_f045_worker.py atomic <out.jsonl> <object> <first> <n>      frozen joint_s1000: learned grasp; learned place from the learned and from the scripted handoff

Scene: V1-F038's counter scene class (RoboCasa kitchen layout 1 / style 1, PandaOmron, lightwheel assets), imported
unchanged from f040_robocasa_worker.py. The robot stands in front of the clear stretch of counter and its torso is
raised so that the arm mount is as far above the counter as it is above the table the skills were trained on.

SKILL FRAME. Everything the skills, their experts and their completion checks read is expressed in the frame of the
training table: a fixed rigid transform of the kitchen world (rotation about the vertical, translation), chosen so
that the robot base and the support surface coincide with the training environment's. The 26-D state, the 24-D goal,
F028's and F035's scene sampling, tolerances and success checks are therefore used unchanged.

Monitor (every step; the stricter union of F028's and the V1 counter worker's rules): joint margin, workspace,
robot contact with anything but the manipulated object, contact with or displacement of an uninvolved object, base
drift, object disturbed before the grasp. Privileged simulator state is used by the harness only."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f028_worker as W  # noqa: E402
import v2_f035_skill as K35  # noqa: E402
import v2_f035_worker as X35  # noqa: E402
import v2_f036_worker as X36  # noqa: E402
import v2_f037_worker as X37  # noqa: E402
import f040_robocasa_worker as V1C  # noqa: E402

_yaw = X35._yaw
ASSETS = {"sugar_cube": "cube_red", "ice_cube_s": "cube_green", "ice_cube_m": "cube_blue", "ice_cube_l": "cube_yellow"}       # V1's validated lightwheel assets (2.8 / 3.0 / 3.4 / 4.8 cm)
BASE_XY, BASE_YAW = (2.42, -1.12), np.pi / 2                           # standing position: the workspace is the strip of counter in front of the wall cabinets (their doors start 0.40 m from the wall)
TRAIN_BASE, TRAIN_TABLE_Z, TRAIN_MOUNT_ABOVE_TABLE = np.array([-0.56, 0.0]), 0.8, 0.10      # F028's environment (robosuite Lift, PandaOmron)
TRAIN_R_DOWN = [[-0.0004886413576628947, 0.991914614573608, 0.12690610160631505], [0.9999998786606135, 0.0004926243561613917, 0.0], [-6.251703659676533e-05, 0.12690608620760666, -0.9919147349319323]]
TRAIN_CLOSING_ANGLE = -1.5703076854168332                               # v2_f028_worker.Sim().R_down / .closing_angle (the reset hand orientation of robosuite Lift, PandaOmron)
CAMERAS = {"agentview": "robot0_agentview_left", "sideview": "robot0_agentview_right", "robot0_eye_in_hand": "robot0_eye_in_hand"}     # F029's mapping of the three policy cameras
OBJECTS = list(ASSETS)
DISTURB_M, BASE_DRIFT_M = 0.005, 0.002                                  # V1 counter worker's limits
OFFICIAL_HORIZON = 750
SPLITS = {"development": (400000, 400999), "heldout": (410000, 419999)}


class CounterSim(X37.SimD):
    """F037's simulator interface on the kitchen counter. poses returned by eef(), cube() and base_pose() are in the
    skill frame (see the module docstring)."""

    def __init__(self, obj="ice_cube_m", others=()):
        import mujoco
        self.obj, self.others = obj, list(others)
        self.backend = V1C.Backend(cubes=[ASSETS[o] for o in [obj] + self.others])
        self.env = env = self.backend.env
        env.reset()
        self.robot = env.robots[0]
        r, m = self.robot, env.sim.model
        split = r.composite_controller._action_split_indexes
        assert env.action_dim == 12 and split["right"] == (0, 6) and split["right_gripper"] == (6, 7) and split["base"] == (7, 10) and split["torso"] == (10, 11), dict(split)
        self.site = r.eef_site_id["right"]
        self.base_bid = m.body_name2id("mobilebase0_base")              # the body under the arm mount (F029)
        self.qadr, self.vadr = np.array(r._ref_joint_pos_indexes), np.array(r._ref_joint_vel_indexes)
        self.fadr = np.array(r._ref_gripper_joint_pos_indexes["right"])
        self.jrange = m.jnt_range[np.array(r._ref_joint_indexes)].copy()
        grip = r.gripper["right"]
        self.pads = [list(grip.important_geoms["left_fingerpad"]), list(grip.important_geoms["right_fingerpad"])]
        self.robot_geoms = list(r.robot_model.contact_geoms) + list(grip.contact_geoms)
        self.torso_adr = int(m.joint("mobilebase0_joint_torso_height").qposadr[0])
        self.top_z = float(env.counter.pos[2] + env.counter.size[2] / 2)
        self.table_z = TRAIN_TABLE_Z
        self.Rt = K.rz(-BASE_YAW)                                       # kitchen world -> skill frame
        self.names = {o: ASSETS[o] for o in [obj] + self.others}
        self.bids = {o: m.body_name2id(env.objects[k].root_body) for o, k in self.names.items()}
        self.joints = {o: env.objects[k].joints[0] for o, k in self.names.items()}
        self.ogeoms = {o: list(env.objects[k].contact_geoms) for o, k in self.names.items()}
        self.all_robot = [m.geom(i).name for i in range(m.ngeom) if m.geom(i).name and m.geom(i).name.startswith(("robot0", "gripper0", "mobilebase0"))]
        objg = {g for gs in self.ogeoms.values() for g in gs}
        self.scene_geoms = [m.geom(i).name for i in range(m.ngeom) if m.geom(i).name and m.geom_contype[i] and m.geom(i).name not in objg and not m.geom(i).name.startswith(("robot0", "gripper0", "mobilebase0"))
                            and m.body(m.geom_bodyid[i]).name not in ("world",) and "floor" not in m.geom(i).name]
        self.table_geoms = self.scene_geoms
        env.cube = env.objects[self.names[obj]]                         # the name F028 / F035 use for the manipulated object
        self.cube_bid, self.cube_joint = self.bids[obj], self.joints[obj]
        self.cube_half = np.asarray(env.cube.size, float) / 2 if np.ndim(env.cube.size) else np.full(3, float(env.cube.size) / 2)
        self._place_robot()
        d = env.sim.data
        self.R_down, self.closing_angle = np.array(TRAIN_R_DOWN), TRAIN_CLOSING_ANGLE     # the hand frame of the training environment, in the skill frame
        self.arm_base = self._to_skill(d.body_xpos[m.jnt_bodyid[r._ref_joint_indexes[0]]])
        self.close_hand = self.R_down.T @ np.array([np.cos(self.closing_angle), np.sin(self.closing_angle), 0.0])
        self.robot_gids = [m.geom_name2id(g) for g in self.robot_geoms]
        self.table_gids = [m.geom_name2id(g) for g in self.table_geoms]
        self.q_ref = np.asarray(r.part_controllers["right"].initial_joint, float).copy()
        self._renderer = None
        self.info = {"environment": "RoboCasa kitchen layout 1 / style 1, V1-F038 counter scene", "robot": "PandaOmron", "control_hz": K.FPS, "object": obj, "others": self.others, "half_size_m": self.cube_half.tolist(),
                     "counter_top_z": self.top_z, "base_xy": list(BASE_XY), "torso_m": float(d.qpos[self.torso_adr]), "cameras": CAMERAS}

    # ------------------------------------------------------------------------------------------------------ frames
    def _to_skill(self, p):
        p = np.asarray(p, float)
        q = self.Rt @ (p - np.array([BASE_XY[0], BASE_XY[1], 0.0]))
        return q + np.array([TRAIN_BASE[0], TRAIN_BASE[1], TRAIN_TABLE_Z - self.top_z])

    def _to_world(self, p):
        p = np.asarray(p, float) - np.array([TRAIN_BASE[0], TRAIN_BASE[1], TRAIN_TABLE_Z - self.top_z])
        return self.Rt.T @ p + np.array([BASE_XY[0], BASE_XY[1], 0.0])

    def base_pose(self):
        d = self.env.sim.data
        Rb = self.Rt @ d.body_xmat[self.base_bid].reshape(3, 3)
        p = self._to_skill(d.body_xpos[self.base_bid])
        return np.array([p[0], p[1], np.arctan2(Rb[1, 0], Rb[0, 0])])

    def eef(self):
        d = self.env.sim.data
        return self._to_skill(d.site_xpos[self.site]), self.Rt @ d.site_xmat[self.site].reshape(3, 3)

    def pose_of(self, o):
        d = self.env.sim.data
        return self._to_skill(d.body_xpos[self.bids[o]]), self.Rt @ d.body_xmat[self.bids[o]].reshape(3, 3)

    def cube(self):
        return self.pose_of(self.obj)

    def _place_robot(self):
        from robocasa.utils import env_utils as EnvUtils
        env, d = self.env, self.env.sim.data
        EnvUtils.set_robot_to_position(env, [BASE_XY[0], BASE_XY[1], 0.0])
        d.qpos[self.torso_adr] = self.top_z + TRAIN_MOUNT_ABOVE_TABLE - 0.70          # arm mount 0.70 m above the floor with the torso down
        env.sim.forward()

    def _set_object(self, o, xy, yaw, lift=0.002):
        d = self.env.sim.data
        h = float(np.asarray(self.env.objects[self.names[o]].size, float).reshape(-1)[-1]) / 2
        pw = self._to_world([xy[0], xy[1], TRAIN_TABLE_Z + h + lift])
        yw = yaw + BASE_YAW
        d.set_joint_qpos(self.joints[o], np.array([pw[0], pw[1], pw[2], np.cos(yw / 2), 0, 0, np.sin(yw / 2)]))
        d.set_joint_qvel(self.joints[o], np.zeros(6))

    # ------------------------------------------------------------------------------------------------------ observation
    def observe(self, images=False):
        obs = W.Sim.observe(self, images=False)
        if self.subgoal["skill"] == "place":
            pass                                                        # X35.SimB.observe refreshed the object part before calling up
        if images:
            d = self.env.sim.data._data
            if self._renderer is None:
                import mujoco
                self._renderer = mujoco.Renderer(self.env.sim.model._model, *K.IMAGE_HW)
            obs["images"] = {}
            for c, name in CAMERAS.items():
                self._renderer.update_scene(d, camera=name)
                obs["images"][c] = np.ascontiguousarray(self._renderer.render())
        return obs

    def state_hash(self):
        return W.Sim.state_hash(self)

    def grasping(self):
        return bool(self.env._check_grasp(gripper=self.robot.gripper["right"], object_geoms=self.ogeoms[self.obj]))

    def set_active(self, o, grasp):
        """Make `o` the manipulated object (the others become obstacles for the monitor); `grasp`: its F028 grasp parameters."""
        everything = [self.obj] + self.others
        self.obj, self.others = o, [x for x in everything if x != o]
        self.env.cube = self.env.objects[self.names[o]]
        self.cube_bid, self.cube_joint = self.bids[o], self.joints[o]
        self.cube_half = np.asarray(self.env.cube.size, float) / 2
        self.scene = {**self.scene, "grasp": grasp}
        self.cube0 = self.cube()[0]
        self.others0 = {x: self.pose_of(x)[0] for x in self.others}
        self.rest_z = float(self.cube0[2])

    def ik_chain(self, waypoints, q0=None, **kw):
        """F037's chain check; the waypoints are given in the skill frame."""
        return X37.SimD.ik_chain(self, [(self._to_world(p), self.Rt.T @ np.asarray(R, float)) for p, R in waypoints], q0, **kw)

    # ------------------------------------------------------------------------------------------------------ monitor
    def monitor(self, grasped):
        d, env = self.env.sim.data, self.env
        q = d.qpos[self.qadr]
        mar = np.minimum(q - self.jrange[:, 0], self.jrange[:, 1] - q)
        if mar.min() < K.MONITOR["joint_margin_rad"]:
            return f"joint margin (joint {int(np.argmin(mar)) + 1})"
        p, _ = self.eef()
        if abs(p[0]) > K.MONITOR["workspace_xy_m"] or abs(p[1]) > K.MONITOR["workspace_xy_m"] or not (K.MONITOR["workspace_z_m"][0] <= p[2] <= K.MONITOR["workspace_z_m"][1]):
            return "end effector outside the workspace"
        if env.check_contact(self.all_robot, self.scene_geoms):
            return "robot contact with the kitchen"
        for o in self.others:
            if env.check_contact(self.all_robot, self.ogeoms[o]) or env.check_contact(self.ogeoms[self.obj], self.ogeoms[o]):
                return f"contact with another object ({o})"
            if np.linalg.norm(self.pose_of(o)[0] - self.others0[o]) > DISTURB_M:
                return f"another object displaced ({o})"
        if np.linalg.norm(self.base_pose()[:2] - self.base0[:2]) > BASE_DRIFT_M:
            return "base drift"
        if not grasped and np.linalg.norm(self.cube()[0] - self.cube0) > K.MONITOR["object_disturbed_m"]:
            return "object disturbed before the grasp"
        return None

    # ------------------------------------------------------------------------------------------------------ reset
    def reset(self, scene):
        """F028's reset (v2_f028_worker.Sim.reset) on the counter: environment reset, robot placed, objects set, the
        arm's start pose by the tracker prelude."""
        env = self.env
        if scene.get("reset_seed") is not None:                         # the kitchen's own reset draws random numbers; fixed per task so that every condition starts from the same state
            np.random.seed(scene["reset_seed"])
            env.rng = np.random.default_rng(np.random.SeedSequence(scene["reset_seed"]))
        if getattr(self, "_renderer", None) is not None:              # the kitchen rebuilds its model (and its graphics context) at every reset: the renderer is released first and rebuilt on demand
            try:
                self._renderer.close()
            except Exception:
                pass
        self._renderer = None
        V1C.ACTIVE = list(self.names.values())                          # the V1 scene class reads its object set from a module global at every reset: set it to this simulator's
        env.reset()
        self._place_robot()
        d = env.sim.data
        z = TRAIN_TABLE_Z + self.cube_half[2]
        cy = scene["cube_yaw"]
        self._set_object(self.obj, scene["cube_xy"], cy)
        for o, (xy, yaw) in (scene.get("others") or {}).items():
            self._set_object(o, xy, yaw)
        env.sim.forward()
        self.base0 = self.base_pose()
        gp, gR = K.grasp_pose([scene["cube_xy"][0], scene["cube_xy"][1], z], cy, scene["grasp"], self.R_down, self.closing_angle)
        st = scene["start"]
        sR = K.rz(st["yaw"]) @ K.rotvec_to_mat([st["tilt"][0], st["tilt"][1], 0.0]) @ self.R_down
        self.subgoal = K.make_subgoal("reach_to_grasp", object_ref="cube")
        self.cube0 = self.cube()[0]
        self.others0 = {o: self.pose_of(o)[0] for o in self.others}
        ok = False
        for i in range(240):
            p, R = self.eef()
            tgt = np.asarray(st["pos"], float)
            if p[2] - tgt[2] > 0.03:                                   # come down first, where the hand is: the reset pose is at the height of the wall cabinets
                tgt = np.array([p[0], p[1], tgt[2]])
            e_p, e_r = K.to_base(tgt - p + np.array([self.base0[0], self.base0[1], 0.0]), sR @ R.T, self.base0)
            e_r = K.mat_to_rotvec(e_r)
            if tgt[0] != st["pos"][0]:
                self.step(K.track_action(e_p, e_r, -1.0))
                continue
            if np.linalg.norm(e_p) < 0.004 and np.linalg.norm(e_r) < 0.03 and np.abs(d.qvel[self.vadr]).max() < 0.05:
                ok = True
                break
            self.step(K.track_action(e_p, e_r, -1.0))
        for _ in range(5):
            self.step(K.track_action(np.zeros(3), np.zeros(3), -1.0))
        self.cube0 = self.cube()[0]
        self.others0 = {o: self.pose_of(o)[0] for o in self.others}
        gp[2] += self.cube0[2] - z
        bp = self.base_pose()
        gpb, gRb = K.to_base(gp, gR, bp)
        self.subgoal = K.make_subgoal("reach_to_grasp", ee_pos=gpb, ee_R=gRb, object_ref="cube")
        self.goal_world = (gp, gR)
        stop = self.monitor(False)
        moved = float(np.linalg.norm(self.cube0[:2] - np.asarray(scene["cube_xy"])))
        return {"start_reached": ok, "prelude_steps": i, "valid": bool(ok and stop is None and moved < 0.003), "monitor_at_start": stop, "state_hash": self.state_hash(), "torso_m": float(d.qpos[self.torso_adr]),
                "object_settled_shift_m": moved, "cube_tilt": float(self.cube()[1][2, 2])}


def scene_for(seed, obj):
    """F035's scene for the seed (object pose, grasp parameters, arm start, destination and yaw change), unchanged."""
    scene = K35.sample_scene(seed, zone=bool(seed % 2))
    scene["carry"], scene["object"] = None, obj
    return scene


def episode(sim, scene, ctl_a, ctl_b, start=None):
    """One object: Skill A (grasp), then Skill B (place). ctl_*: controller factories taking the simulator. Steps are
    counted from the end of the reset prelude."""
    r0 = sim.reset_task(scene)
    rec = {"valid": bool(r0["valid"]), "reset": {k: r0[k] for k in ("start_reached", "prelude_steps", "monitor_at_start", "torso_m", "object_settled_shift_m", "state_hash")}}
    if not rec["valid"]:
        return rec
    a, acts = sim.run_grasp(ctl_a(sim))
    rec["skill_a"] = a
    rec["steps"] = a["steps"]
    if a["stable_grasp"]:
        if start is not None:
            start()
        sim.begin_place()
        b, _ = sim.run_place(ctl_b(sim))
        rec["skill_b"] = {k: b[k] for k in ("success", "reason", "stop", "steps", "stages", "final_xy_err_m", "final_yaw_err_rad", "final_height_err_m", "upright", "release_xy_err_m")}
        rec["steps"] += b["steps"] + K35.STABLE_HOLD_STEPS
    rec["complete"] = bool(a["stable_grasp"] and rec.get("skill_b", {}).get("success"))
    rec["within_official_horizon"] = bool(rec["complete"] and rec["steps"] <= OFFICIAL_HORIZON)
    return rec


def expert(out, obj, first, n):
    sim, done = CounterSim(obj), X35._append(out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            scene = scene_for(seed, obj)
            rec = {"seed": seed, "object": obj, "valid": False}
            if scene["destination"] is not None:
                t0 = time.time()
                rec.update(episode(sim, scene, W.expert, X35.expert_b))
                rec["wall_s"] = time.time() - t0
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(seed, rec.get("valid"), rec.get("complete"), rec.get("steps"), (rec.get("skill_a") or {}).get("stop"), (rec.get("skill_b") or {}).get("reason"), flush=True)


def atomic(out, obj, first, n, model="joint_s1000"):
    """Frozen policy, no retraining. Per scene: (1) learned grasp then learned place; (2) scripted grasp then learned
    place (Skill B from an expert handoff); the scripted expert's own episode is the reference."""
    import v2_f039_worker as W39
    sim, done = CounterSim(obj), X35._append(out)
    pol = W39._client(model, out)
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            scene = scene_for(seed, obj)
            rec = {"seed": seed, "object": obj, "model": model, "valid": False}
            if scene["destination"] is not None:
                rec["expert"] = episode(sim, scene, W.expert, X35.expert_b)
                rec["valid"] = rec["expert"]["valid"]
                if rec["valid"]:
                    def ctl_a(s):
                        pol.start(seed, "reach_to_grasp")
                        return pol
                    rec["learned"] = episode(sim, scene, ctl_a, lambda s: pol, start=lambda: pol.switch("transport_and_place"))
                    rec["learned"]["inference_s_mean"] = float(np.mean(pol.inference_s)) if pol.inference_s else None

                    def ctl_b(s):
                        pol.start(seed, "transport_and_place")
                        return pol
                    rec["learned_b_from_expert_grasp"] = episode(sim, scene, W.expert, ctl_b)
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(seed, rec["valid"], {k: (rec[k].get("complete"), (rec[k].get("skill_a") or {}).get("stable_grasp"), (rec[k].get("skill_a") or {}).get("stop"), (rec[k].get("skill_b") or {}).get("reason")) for k in ("expert", "learned", "learned_b_from_expert_grasp") if k in rec}, flush=True)
    pol.close()


# ---------------------------------------------------------------------------------------------------------- two objects
DEST_CLEAR_M = 0.09                                                     # V1 counter worker's placement clearance: destination centre to any other object
START_CLEAR_M = 0.09                                                    # initial distance between the two objects (V1: the same)
CONDITIONS = ["fixed", "local", "transition", "transition_replan"]
MAX_RETRIES = 1


def task_for(seed, p_obj, kind):
    """A two-object task. P: F035's scene for the seed. Q (the next object in OBJECTS): 'dependency' - resting within
    3 cm of P's destination; 'free' - resting clear of P and of both destinations. Q's destination is sampled clear of
    everything. None if no such layout exists for the seed."""
    objs = list(OBJECTS)
    q_obj = objs[(objs.index(p_obj) + 1) % len(objs)]
    P = scene_for(seed, p_obj)
    if P["destination"] is None:
        return None
    r = np.random.default_rng([45, int(seed)])
    pd, ps = np.asarray(P["destination"]["xy"]), np.asarray(P["cube_xy"])
    far = lambda a, b, m: np.linalg.norm(np.asarray(a) - np.asarray(b)) >= m     # noqa: E731
    box = lambda: np.array([r.uniform(*K.CUBE_X), r.uniform(*K.CUBE_Y)])         # noqa: E731
    for _ in range(400):
        if kind == "dependency":
            rad, ang = r.uniform(0.0, 0.03), r.uniform(-np.pi, np.pi)
            qs = pd + rad * np.array([np.cos(ang), np.sin(ang)])
        else:
            qs = box()
        qd = box()
        ok = far(qs, ps, START_CLEAR_M) and far(qd, ps, 0.10) and far(qd, pd, 0.10) and far(qd, qs, K35.MIN_TRANSPORT_M) and K.CUBE_X[0] <= qs[0] <= K.CUBE_X[1] and K.CUBE_Y[0] <= qs[1] <= K.CUBE_Y[1]
        if kind == "free":
            ok = ok and far(qs, pd, 0.10)
        if ok:
            Qg = K.sample_scene(seed + 500000)
            return {"id": f"{kind}_{p_obj}_{seed}", "seed": int(seed), "kind": kind, "objects": {"P": p_obj, "Q": q_obj}, "scene": P,
                    "Q": {"xy": qs.tolist(), "yaw": float(r.uniform(-np.pi / 4, np.pi / 4)), "grasp": Qg["grasp"], "destination": {"xy": qd.tolist(), "yaw": float(r.uniform(-K35.DEST_YAW, K35.DEST_YAW)), "radius_m": K35.REGION_RADIUS_M}}}
    return None


def reset_two(sim, t):
    scene = {**t["scene"], "others": {t["objects"]["Q"]: (t["Q"]["xy"], t["Q"]["yaw"])}, "reset_seed": int(t["seed"])}
    if sim.obj != t["objects"]["P"]:
        sim.obj, sim.others = t["objects"]["P"], [t["objects"]["Q"]]
        sim.env.cube = sim.env.objects[sim.names[sim.obj]]
        sim.cube_bid, sim.cube_joint = sim.bids[sim.obj], sim.joints[sim.obj]
        sim.cube_half = np.asarray(sim.env.cube.size, float) / 2
    r0 = sim.reset_task(scene)
    goals = {"P": {"dest": t["scene"]["destination"], "yaw_goal": _yaw(sim.pose_of(t["objects"]["P"])[1]) + t["scene"]["destination"]["yaw"], "grasp": t["scene"]["grasp"]},
             "Q": {"dest": t["Q"]["destination"], "yaw_goal": _yaw(sim.pose_of(t["objects"]["Q"])[1]) + t["Q"]["destination"]["yaw"], "grasp": t["Q"]["grasp"]}}
    return r0, goals


def plan_two(sim, t, goals, cond, todo=("P", "Q")):
    """Order and grasp faces for the objects still to be moved, from the observed object positions.
      fixed       P then Q; each object's default grasp face; nothing checked
      local       P then Q; per object the default face if its grasp alone is reachable with the planning margin, else the other
      transition  the first order (P first preferred) in which every destination is clear of the other object as it will
                  then stand, and per object the face whose grasp-then-place chain keeps the planning margin (F037's rule);
                  ABSTAIN if no order or no face passes"""
    import v2_f037_select as S37
    pos = {k: sim.pose_of(t["objects"][k])[0][:2] for k in ("P", "Q")}
    dest = {k: np.asarray(goals[k]["dest"]["xy"]) for k in ("P", "Q")}

    def faces(k, rule):
        d0 = int(goals[k]["grasp"]["face"])
        if rule == "fixed":
            return d0, {}
        sim.set_active(t["objects"][k], goals[k]["grasp"])
        out = {}
        for f in (d0, 1 - d0):
            if rule == "local":
                out[f] = float(sim.chain([("grasp", sim.grasp_goal(f))])["min_joint_margin_rad"])
            else:
                out[f] = float(sim.plan_face(f, goals[k]["dest"], goals[k]["yaw_goal"])["min_joint_margin_rad"])
        ok = [f for f in (d0, 1 - d0) if out[f] >= S37.CHAIN_MARGIN_RAD]
        return (ok[0] if ok else None), out
    orders = [list(todo)] if cond in ("fixed", "local") or len(todo) < 2 else [list(todo), list(todo)[::-1]]
    checked = []
    for order in orders:
        where, ok = dict(pos), True
        for k in order:
            other = [x for x in ("P", "Q") if x != k][0]
            clear = float(np.linalg.norm(dest[k] - where[other]))
            checked.append({"order": order, "object": k, "destination_clearance_m": clear})
            if cond.startswith("transition") and clear < DEST_CLEAR_M:
                ok = False
                break
            where[k] = dest[k]
        if ok:
            rule = "transition" if cond.startswith("transition") else cond
            fs, margins = {}, {}
            for k in order:
                fs[k], margins[k] = faces(k, rule)
            if all(fs[k] is not None for k in order):
                return {"action": "SELECT", "order": order, "faces": fs, "margins": margins, "checked": checked}
            if cond in ("fixed", "local"):
                return {"action": "SELECT", "order": order, "faces": {k: (fs[k] if fs[k] is not None else int(goals[k]["grasp"]["face"])) for k in order}, "margins": margins, "checked": checked}
    return {"action": "ABSTAIN", "order": None, "faces": None, "checked": checked, "reason": "no order with clear destinations and feasible grasps"}


def move_one(sim, t, goals, k, face, ctl_a, ctl_b, switch=None):
    """Grasp and place object k (P or Q) from the current state."""
    sim.set_active(t["objects"][k], goals[k]["grasp"])
    sim.set_destination(goals[k]["dest"], goals[k]["yaw_goal"])
    sim.begin_grasp(face)
    a, _ = sim.run_grasp(ctl_a(sim, k))
    rec = {"object": k, "face": int(face), "skill_a": a, "steps": a["steps"], "complete": False}
    if a["stable_grasp"]:
        if switch is not None:
            switch()
        sim.begin_place()
        b, _ = sim.run_place(ctl_b(sim, k))
        rec["skill_b"] = {x: b[x] for x in ("success", "reason", "stop", "steps", "final_xy_err_m", "final_yaw_err_rad", "upright")}
        rec["steps"] += b["steps"] + K35.STABLE_HOLD_STEPS
        rec["complete"] = bool(b["success"])
    rec["stop"] = a["stop"] or (rec.get("skill_b") or {}).get("stop")
    return rec


def run_two(sim, t, cond, ctl_a, ctl_b, switch=None):
    """One two-object episode under one planning condition. With transition_replan, a failed (not stopped) move is
    planned again once from the observed state."""
    r0, goals = reset_two(sim, t)
    rec = {"valid": bool(r0["valid"]), "condition": cond, "moves": [], "steps": 0, "complete": False, "retries": 0}
    if not rec["valid"]:
        return rec
    t0 = time.time()
    plan = plan_two(sim, t, goals, cond)
    rec["plan"], rec["planning_s"] = plan, time.time() - t0
    if plan["action"] != "SELECT":
        rec["end"] = "abstain"
        return rec
    todo, faces = list(plan["order"]), dict(plan["faces"])
    while todo:
        k = todo[0]
        m = move_one(sim, t, goals, k, faces[k], ctl_a, ctl_b, switch)
        rec["moves"].append(m)
        rec["steps"] += m["steps"]
        if m["complete"]:
            todo.pop(0)
            continue
        if m["stop"] or cond != "transition_replan" or rec["retries"] >= MAX_RETRIES or sim.grasping():
            rec["end"] = "monitor stop" if m["stop"] else "move failed"
            return rec
        rec["retries"] += 1                                             # observe, then plan the remaining objects again
        p2 = plan_two(sim, t, goals, "transition", tuple(todo))
        rec.setdefault("replans", []).append(p2)
        if p2["action"] != "SELECT":
            rec["end"] = "abstain after replan"
            return rec
        todo, faces = list(p2["order"]), dict(p2["faces"])
    rec["complete"], rec["end"] = True, "complete"
    rec["within_official_horizon"] = bool(rec["steps"] <= OFFICIAL_HORIZON)
    return rec


def scan_two(out, p_obj, first, n, kind):
    """No policy: two-object tasks for the seeds, with the scripted experts' outcome in both orders (labels)."""
    objs = list(OBJECTS)
    sim, done = CounterSim(p_obj, [objs[(objs.index(p_obj) + 1) % len(objs)]]), X35._append(out)
    E = (lambda s, k: W.expert(s)), (lambda s, k: X35.expert_b(s))
    with open(out, "a") as f:
        for seed in range(first, first + n):
            if seed in done:
                continue
            t = task_for(seed, p_obj, kind)
            rec = {"seed": seed, "object": p_obj, "kind": kind, "valid": False, "task": t}
            if t is not None:
                r0, goals = reset_two(sim, t)
                rec["valid"], rec["reset_hash"] = bool(r0["valid"]), r0["state_hash"]
                if rec["valid"]:
                    rec["scripted"] = {}
                    for name, order in (("PQ", ["P", "Q"]), ("QP", ["Q", "P"])):
                        reset_two(sim, t)
                        ms = []
                        for k in order:
                            ms.append(move_one(sim, t, goals, k, int(goals[k]["grasp"]["face"]), *E))
                            if not ms[-1]["complete"]:
                                break
                        rec["scripted"][name] = {"complete": bool(len(ms) == 2 and ms[-1]["complete"]), "steps": int(sum(m["steps"] for m in ms)), "stop": next((m["stop"] for m in ms if m["stop"]), None)}
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(seed, kind, rec["valid"], rec.get("scripted"), flush=True)


def compose(out, tasks, first=0, n=None, model="joint_s1000", conds=None):
    """Two-object episodes with the frozen policy, one per planning condition. transition and transition_replan share
    an episode unless a move fails without a stop (only then do they differ); fixed / local reuse it when they plan alike."""
    import v2_f039_worker as W39
    tasks, done = json.loads(Path(tasks).read_text())[first:None if n is None else first + n], X35._append(out, "id")
    conds = list(CONDITIONS) if conds is None else conds
    sims, pol = {}, W39._client(model, out)
    count = {"n": 0}

    def ctl_a(s, k):
        count["n"] += 1
        pol.start(seed_of[0] + (0 if k == "P" else 1) + 10 * count["n"], "reach_to_grasp")
        return pol
    seed_of = [0]
    with open(out, "a") as f:
        for t in tasks:
            if t["id"] in done:
                continue
            key = t["objects"]["P"]
            sim = sims[key] if key in sims else sims.setdefault(key, CounterSim(t["objects"]["P"], [t["objects"]["Q"]]))
            seed_of[0], rec, cache = t["seed"] * 100, {"id": t["id"], "seed": t["seed"], "kind": t["kind"], "variant": t.get("variant"), "conditions": {}}, {}
            first_hash = None
            for cond in conds:
                count["n"] = 0
                r0, goals = reset_two(sim, t)
                first_hash = first_hash if cond != conds[0] else r0["state_hash"]
                if not r0["valid"]:
                    rec["conditions"][cond] = {"valid": False}
                    continue
                rec.setdefault("reset_identical_across_conditions", True)
                rec["reset_identical_across_conditions"] &= bool(r0["state_hash"] == first_hash)
                plan = plan_two(sim, t, goals, cond)
                sig = (plan["action"], tuple(plan["order"] or ()), tuple(sorted((plan["faces"] or {}).items())))
                if sig in cache and not (cond == "transition_replan" and cache[sig].get("end") == "move failed"):
                    rec["conditions"][cond] = {**cache[sig], "condition": cond, "shared_episode": True}
                    continue
                e = run_two(sim, t, cond, ctl_a, lambda s, k: pol, switch=lambda: pol.switch("transport_and_place"))
                rec["conditions"][cond] = e
                cache.setdefault(sig, e)
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            print(t["id"], {c: (v.get("end"), v.get("complete"), v.get("steps"), (v.get("plan") or {}).get("order")) for c, v in rec["conditions"].items()}, flush=True)
    pol.close()


def probe():
    sim = CounterSim("ice_cube_m")
    scene = scene_for(SPLITS["development"][0], "ice_cube_m")
    r0 = sim.reset_task(scene)
    d = sim.env.sim.data
    print(json.dumps({"reset": r0, "info": sim.info, "eef": sim.eef()[0].tolist(), "cube": sim.cube()[0].tolist(), "base_pose": sim.base_pose().tolist(), "q": d.qpos[sim.qadr].round(3).tolist(),
                      "mount_above_counter": float(d.body_xpos[sim.env.sim.model.body_name2id("robot0_link0")][2] - sim.top_z), "closing_angle": sim.closing_angle, "scene_geoms": len(sim.scene_geoms)}, default=float, indent=1))
    for _ in range(40):
        sim.step(K.track_action(np.zeros(3), np.zeros(3), -1.0))
    print("torso after 40 steps", float(d.qpos[sim.torso_adr]), "monitor", sim.monitor(False))


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "probe":
        probe()
    elif cmd == "expert":
        expert(a[0], a[1], int(a[2]), int(a[3]))
    elif cmd == "atomic":
        atomic(a[0], a[1], int(a[2]), int(a[3]))
    elif cmd == "scan":
        scan_two(a[0], a[1], int(a[2]), int(a[3]), a[4])
    elif cmd == "compose":
        compose(a[0], a[1], *map(int, a[2:4]))
    else:
        sys.exit(__doc__)
