"""A stand-in for the RoboCasa kitchen, for CPU tests of ATT4-P2B's production path. NOT a simulator: no physics step is ever made.

The robot, the gripper and the objects are the real models, compiled with MuJoCo, on a plain box for a counter. `step` moves the hand the way the arm was measured to follow
commands (p2_model.TRACK), solves the joints by inverse kinematics, moves the fingers with the gripper's own driver, and carries a cube that both pads touch. Only
positions are set; `mj_forward` computes contacts. Everything above it is the production code: simulator class, set-up, executor, scripted controllers, contracts, guard,
watch, recorder, worker, launcher, verifier. It says nothing about whether a grasp would work."""
import contextlib
import math
import types
from pathlib import Path

import mujoco
import numpy as np

import p2b_bench as B
import p2b_scenes as S

TOP_Z, LAST = 0.92, []
FAULTS = {}                                                             # {"push": object} etc.: what the tests make go wrong


class _Part:
    input_ref_frame, goal_pos, goal_ori = "base", None, None

    def __init__(self, q):
        self.initial_joint = q

    def update(self, force=False):
        pass

    def reset(self):
        self.goal_pos = self.goal_ori = None


class Ghost:
    action_dim = 12

    def __init__(self, keys):
        import f040_robocasa_worker as V
        import robocasa
        from robocasa.models.objects.objects import MJCFObject
        from robosuite.environments.base import MujocoEnv
        from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
        from robosuite.models.bases import robot_base_factory
        from robosuite.models.grippers import gripper_factory
        from robosuite.models.robots import create_robot
        from robosuite.models.world import MujocoWorldBase
        from robosuite.utils.binding_utils import MjSim
        V.ASSET_ROOT, V.ACTIVE = str(Path(robocasa.__path__[0]) / "models/assets/objects"), list(keys)
        me = types.SimpleNamespace(counter=None, rng=np.random.default_rng(0), obj_registries=("lightwheel",), obj_instance_split=None)
        cls, world = V._make_scene_class(), MujocoWorldBase()
        r = create_robot("PandaOmron", idn=0)
        r.add_base(robot_base_factory(r.default_base, idn=0))
        g = gripper_factory("PandaGripper", idn="0_right")
        r.add_gripper(g, r.eef_name["right"])
        import v2_f045_worker as W45
        r.set_base_xpos([W45.BASE_XY[0], W45.BASE_XY[1], 0.0])
        r.set_base_ori([0.0, 0.0, W45.BASE_YAW])
        world.merge(r)
        self.objects = {}
        for cfg in cls._get_obj_cfgs(me):
            kw, _ = cls.sample_object(me, cfg["obj_groups"], object_scale=cfg.get("object_scale"), graspable=True)
            o = self.objects[cfg["name"]] = MJCFObject(cfg["name"], **kw)
            world.merge_assets(o)
            world.worldbody.append(o.get_obj())
        import xml.etree.ElementTree as ET
        c = ET.SubElement(world.worldbody, "body", name="counter_main_main", pos=f"1.5 -0.325 {TOP_Z - 0.02}")
        ET.SubElement(c, "geom", name="counter_main_g0", type="box", size="1.25 0.325 0.02")
        self.sim, self.counter = MjSim(world.get_model(mode="mujoco")), types.SimpleNamespace(pos=np.array([1.5, -0.325, 0.46]), size=np.array([2.5, 0.65, TOP_Z]))
        m = self.sim.model._model
        j = [m.joint(f"robot0_joint{k}").id for k in range(1, 8)]
        f = [k for k in range(m.njnt) if "finger_joint" in m.joint(k).name]
        self.q0, self.keys, self.held, self.g = np.asarray(r.init_qpos, float).copy(), list(keys), None, g
        parts = {"right": _Part(self.q0)}
        cc = types.SimpleNamespace(_action_split_indexes={"right": (0, 6), "right_gripper": (6, 7), "base": (7, 10), "torso": (10, 11)}, part_controllers=parts, grippers={"right_gripper": g}, update_state=lambda: None,
                                   reset=lambda: [p.reset() for p in parts.values()])
        self.robots = [types.SimpleNamespace(composite_controller=cc, part_controllers=parts, gripper={"right": g}, robot_model=r, eef_site_id={"right": next(k for k in range(m.nsite) if m.site(k).name.endswith("grip_site"))},
                                             _ref_joint_pos_indexes=[int(m.jnt_qposadr[k]) for k in j], _ref_joint_vel_indexes=[int(m.jnt_dofadr[k]) for k in j], _ref_joint_indexes=j,
                                             _ref_gripper_joint_pos_indexes={"right": [int(m.jnt_qposadr[k]) for k in f]})]
        self.check_contact, self._check_grasp = types.MethodType(MujocoEnv.check_contact, self), types.MethodType(ManipulationEnv._check_grasp, self)
        self.adr = {k: int(m.jnt_qposadr[m.joint(o.joints[0]).id]) for k, o in self.objects.items()}
        self.base = self.sim.data._data.qpos.copy()
        LAST[:] = [self]

    def reset(self):
        d, r = self.sim.data._data, self.robots[0]
        mujoco.mj_resetData(self.sim.model._model, d)
        d.qpos[:] = self.base
        d.qpos[r._ref_joint_pos_indexes] = self.q0
        for n, k in enumerate(self.keys):
            d.qpos[self.adr[k]:self.adr[k] + 7] = [0.5 + 0.3 * n, -0.2, TOP_Z + 0.05, 1, 0, 0, 0]
        self.held, self.g.current_action = None, np.array([1.0, -1.0])
        LAST[:] = [self]
        self.sim.forward()

    # ------------------------------------------------------------------ one control step, by kinematics
    def step(self, a):
        import p2_model as M
        import v2_f045_worker as W45
        m, d, r, K = self.sim.model._model, self.sim.data._data, self.robots[0], S.K
        q, v, site = np.array(r._ref_joint_pos_indexes), np.array(r._ref_joint_vel_indexes), r.eef_site_id["right"]
        Rt = K.rz(-W45.BASE_YAW)
        p, R = d.site_xpos[site] + Rt.T @ (M.TRACK * K.ARM_SCALE[0] * np.asarray(a[:3])), Rt.T @ K.rotvec_to_mat(M.TRACK * K.ARM_SCALE[3] * np.asarray(a[3:6])) @ Rt @ d.site_xmat[site].reshape(3, 3)
        held = None if self.held is None else self._in_hand(self.held)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(12):
            e = np.concatenate([p - d.site_xpos[site], K.mat_to_rotvec(R @ d.site_xmat[site].reshape(3, 3).T)])
            if np.abs(e).max() < 1e-7:
                break
            mujoco.mj_jacSite(m, d, jp, jr, site)
            J = np.vstack([jp[:, v], jr[:, v]])
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-8 * np.eye(6))
            d.qpos[q] += Jp @ e + 0.02 * (np.eye(7) - Jp @ J) @ (self.q0 - d.qpos[q])
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
        c = self.g.format_action(np.array([a[6]]))
        self._fingers(0.02 * (1.0 + float(c[0])), held)
        for k in self.keys:
            if k != self.held:                                          # what nobody holds lies on the counter
                d.qpos[self.adr[k] + 2] = TOP_Z + self._half(k)[2]
        if FAULTS.get("push") in self.objects and d.time > FAULTS.get("after", 0.0):
            d.qpos[self.adr[FAULTS["push"]]] += 0.002
        d.qvel[:] = 0.0
        d.time += 0.05
        self.sim.forward()

    def _half(self, k):
        return np.asarray(self.objects[k].size, float) / 2

    def _pose(self, k):
        d, i = self.sim.data._data, self.adr[k]
        M = np.zeros(9)
        mujoco.mju_quat2Mat(M, d.qpos[i + 3:i + 7])
        return d.qpos[i:i + 3].copy(), M.reshape(3, 3)

    def _put(self, k, p, R):
        d, i, q = self.sim.data._data, self.adr[k], np.zeros(4)
        mujoco.mju_mat2Quat(q, np.asarray(R).reshape(9))
        d.qpos[i:i + 3], d.qpos[i + 3:i + 7] = p, q

    def _hand(self):
        d, s = self.sim.data._data, self.robots[0].eef_site_id["right"]
        return d.site_xpos[s].copy(), d.site_xmat[s].reshape(3, 3).copy()

    def _in_hand(self, k):
        (p, R), (q, Q) = self._hand(), self._pose(k)
        return R.T @ (q - p), R.T @ Q

    def _fingers(self, want, held):
        import v2_f045_worker as W45
        d, f = self.sim.data._data, self.robots[0]._ref_gripper_joint_pos_indexes["right"]
        p, R = self._hand()
        if held is not None:
            self._put(self.held, p + R @ held[0], R @ held[1])
        local = np.array(W45.TRAIN_R_DOWN).T @ np.array([math.cos(W45.TRAIN_CLOSING_ANGLE), math.sin(W45.TRAIN_CLOSING_ANGLE), 0.0])
        u, now = R @ local, float(np.abs(d.qpos[f]).mean())
        u = np.array([u[0], u[1], 0.0]) / math.hypot(u[0], u[1])
        for k in self.keys:
            if S.HOLDER in B_NAME.get(k, k):
                continue
            q, Q = self._pose(k)
            rel, h = q - p, self._half(k)
            along, across = float(rel @ u), float(np.linalg.norm(rel[:2] - (rel[:2] @ u[:2]) * u[:2]))
            half = float(min(h[0] * abs(Q[:, 0] @ u) + h[1] * abs(Q[:, 1] @ u), max(h[:2])))
            if abs(along) < 0.040 and across < 0.012 and -h[2] - 0.004 < p[2] - q[2] < h[2] and want < now + 1e-9 and want < half + abs(along):
                room = max(want, half - 0.0008)                         # the pads push the object between them, turn it square and stop on it
                t = math.atan2(u[1], u[0])
                yaw = math.atan2(Q[1, 0], Q[0, 0])
                yaw = t + math.pi / 2 * round((yaw - t) / (math.pi / 2))
                self._put(k, np.array([*(q[:2] - np.sign(along) * max(0.0, abs(along) - max(room - half, 0.0)) * u[:2]), q[2]]), S.K.rz(yaw))
                want = room
                if room <= half:
                    self.held = k
        if self.held is not None and want > float(max(self._half(self.held)[:2])) + 0.0005:
            q, Q = self._pose(self.held)
            self._put(self.held, np.array([q[0], q[1], TOP_Z + self._half(self.held)[2]]), S.K.rz(math.atan2(Q[1, 0], Q[0, 0])))
            self.held = None
        d.qpos[f] = [want, -want]


B_NAME = {B.HOLD: S.HOLDER}


class Pretend:
    """The learned skill's client, answering with the scripted controllers on what the skill is SHOWN."""
    needs_images = False

    def __init__(self, model, out):
        with open(B.OUT / "policy_checkpoints.jsonl", "a") as f:
            f.write('{"worker": "%s", "sha256": "%s", "ok": true}\n' % (Path(str(out)).name[:3], B.BN.policy_sha256()))

    def start(self, seed, skill):
        import v2_f028_worker as W
        self.ctl = W.expert(self.sim())

    def switch(self, skill):
        import v2_f035_worker as X35
        self.ctl = X35.expert_b(self.sim())

    def sim(self):
        return LAST[0].owner

    def __call__(self, obs, t):
        return self.ctl(obs, t)

    def close(self):
        pass


@contextlib.contextmanager
def standin(monkeypatch):
    """The real classes on stand-in kitchens."""
    import f040_robocasa_worker as V
    import robocasa.utils.env_utils as EU
    import v2_f039_worker as W39
    monkeypatch.setattr(V, "Backend", lambda render=False, cubes=None: types.SimpleNamespace(env=Ghost(cubes)))
    monkeypatch.setattr(EU, "set_robot_to_position", lambda env, pos: None)
    monkeypatch.setattr(W39, "_client", Pretend)
    make = B.sim_class

    def owned(*a):
        Base = make(*a)

        class Owned(Base):
            def reset_task(self, scene):
                self.env.owner = self
                out = super().reset_task(scene)
                LAST[:] = [self.env]
                return out
        return Owned
    monkeypatch.setattr(B, "sim_class", owned)
    yield
