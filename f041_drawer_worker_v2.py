#!/usr/bin/env python3
"""F041 v2 (Phase 3, Optimization A): copy of f041_drawer_worker.py v1 (cd8aac2b..., unchanged and preserved) with ONLY:
  (1) bounded lookahead in free-space tracking (segments LOOKAHEAD_PHASES = lateral, transit): the commanded target runs
      at most LOOKAHEAD substeps ahead of the reached substep along the SAME reach-checked substeps; if the hand deviates
      more than DEV_TOL from the planned segment line it falls back to v1 tracking for that step. Every other segment
      (descend, approach, backoff, retreat), the pull, grasp, contact policy and safety thresholds are v1;
  (2) official-style episode accounting: robosuite's own env.timestep (from reset, so reset settle steps count) and
      RoboCasa _check_success() after every policy action; first success must come by OFFICIAL_HORIZON = 750 (the
      registered OpenDrawer horizon). If the horizon is reached without success, the motion stops (failure) and the
      recovery runs outside the episode; after a first success the skill continues to release/retreat/verify
      (reported separately; the official runner would already have ended the episode);
  (3) diagnostics only: per-step arm joint-limit margin and robot-to-environment collision distance (mj_geomDistance to
      non-robot geoms near the hand, the target handle reported separately); the grasp-roll event is no longer cleared.

F041 v1 description follows.
F041: evaluation-only RoboCasa OpenDrawer worker with one scripted articulated skill, open(container_id) (uncommitted).

  python f041_drawer_worker.py        JSON-lines protocol on stdin/stdout (ops: init, reset, observe, execute, info, e0,
                                      close), as src/robot_agent/robosuite_worker.py; must not import robot_agent

Runs under the `robocasa` conda env (Python 3.11). Task: RoboCasa's native OpenDrawer (behavior "open", drawer_id
TOP_DRAWER), layout 1 / style 1, PandaOmron, RoboCasa's own robot placement beside the drawer (left/right side chosen by
the task from the seed), robosuite composite controller (arm OSC_POSE delta in the base frame, 20 Hz), base and torso held
(arm mode: zero base/torso command; drift monitored). One worker process per seed: the seed is passed to robosuite.make
and the scene is built by env.reset().

Agent-visible state (unchanged WorldState schema): one object `drawer` of kind "container" whose `open` is RoboCasa's task
threshold (every drawer joint opening fraction >= 0.95, ManipulateDrawer._check_success); its pose is the drawer
fixture's static housing centre in the robot-base frame (not the handle, not the joint). The gripper pose is reported in
the same frame; `holding` is always None (the handle is not a held object). Handle geometry, joint values, fractions and
trajectories are privileged: they appear only in `info` / skill diagnostics, never in `observe`.

open(container_id): bounded state machine from privileged fixture geometry (no set_door_state / joint teleports):
  plan    identify the target drawer, its slide joint (opening direction = sign of the closed->open joint motion) and the
          handle bar (the handle collision geom farthest along the opening direction); grasp frame = approach along the
          closing direction, fingers across the bar; kinematic reach check (damped least-squares IK on a scratch MjData
          copy, joint-limit margins, scratch contact check) of every waypoint before any motion -> OUT_OF_WORKSPACE
  motion  lateral move keeping the current orientation (keep the current coordinate along the opening direction), then
          transit to a pre-grasp point in front of the handle at safe height with the orientation interpolated (slerp) to
          the grasp frame, descend, approach the bar with the gripper open; every segment tracks the same interpolated
          substeps the reach check verified. The grasp roll (finger-axis sign) is chosen by the reach check (feasible
          roll with the larger minimum joint margin), not per seed
  close   close; verify both finger pads contact the handle bar
  pull    servo along the opening direction in small steps until the opening fraction reaches PULL_FRACTION; monitor
          joint progress (stall), pad-handle contact continuity and bar-to-grip-site distance (slip)
  release open the gripper, back off along the opening direction (away from the drawer), rise, settle
  verify  after settling: drawer opening fraction >= RoboCasa threshold and _check_success(); gripper open with no
          contacts; base drift; counter objects undisturbed; the drawer's own object still inside the drawer
Failure details (code + detail are agent-visible through the loop's tool result) carry no joint values, fractions or
handle poses; those go to the privileged `info` diagnostics only.
Contact policy (every control step): any robot geom contacting a non-robot geom is a violation, except gripper geoms
(prefix gripper0) contacting the target handle's collision geoms during the approach/close/pull/release phases; any
robot contact with a RoboCasa object is a violation; arm/gripper contact with the mobile base that is absent at rest is
a violation; counter objects displaced > DISTURB_TOL and base drift > BASE_TOL are violations. A violation stops the
motion, opens the gripper, backs off and rises, and reports POSTCONDITION_FAILED ("safety_abort: ...").
"""
import hashlib
import json
import os
import platform
import sys
import time
import traceback

import numpy as np

LAYOUT_ID, STYLE_ID = 1, 1
CONTROL_FREQ = 20
OPEN_TH = 0.95            # RoboCasa ManipulateDrawer._check_success threshold (behavior "open")
PULL_FRACTION = 1.0       # pull end point (normalised opening; RoboCasa's 1.0 = 0.55 x drawer depth)
PULL_STOP = 0.98          # the pull completes at this opening (margin above OPEN_TH) or when the servo reaches the end
                          # point (E1 attempt 2: the fraction plateaued at 0.9988 < 1.0 and the stall check aborted)
APPROACH_OFF = 0.12       # pre-grasp standoff in front of the bar along the opening direction (m)
SAFE_DZ = 0.25            # transit height above the bar (m)
PAD_DZ = 0.0036           # finger pads sit this far behind the grip site along the approach axis (site frame)
BACKOFF = 0.08            # release back-off along the opening direction (m)
RETREAT_DZ = 0.20         # rise after back-off (m)
SERVO_TOL = 0.004
ROT_TOL = 0.05
MAX_STEP = 0.015          # m per control step (free motion)
MAX_PULL_STEP = 0.004     # m per control step while pulling (commanded)
PULL_MIN_RATE = 0.0005    # m per control step assumed for the pull budget (E1 attempt 1 measured ~0.001 achieved; the
                          # first budget of 260 steps assumed the commanded rate and ran out at fraction 0.80)
SLIP_TOL = 0.015          # bar centre to grasp point (m)
NO_CONTACT_STEPS = 10     # consecutive pull steps without pad-bar contact -> slip
STALL_STEPS, STALL_PROGRESS = 40, 0.005
DISTURB_TOL = 0.005
BASE_TOL = 0.002
JOINT_MARGIN = 0.05       # rad from arm joint limits in the reach check
IK_POS_TOL, IK_ROT_TOL = 0.003, 0.03
IK_ITERS = 200
LOOKAHEAD = 4                       # v2: free-space target at most this many substeps (<= 4 cm / 0.12 rad) ahead
LOOKAHEAD_PHASES = ("lateral", "transit")
DEV_TOL = 0.02                      # v2: hand-to-planned-line deviation beyond which tracking is conservative (m)
OFFICIAL_HORIZON = 750              # v2: RoboCasa OpenDrawer registered horizon (policy actions from reset)
CLEAR_RADIUS = 0.35                 # v2 diagnostics: environment geoms near the hand considered for collision distance
CLEAR_DISTMAX = 0.15
SUB_POS, SUB_ROT = 0.01, 0.03   # path interpolation for the reach check and the tracked motion (m, rad)
TRACK_POS, TRACK_ROT = 0.01, 0.08  # advance to the next intermediate pose when this close (m, rad)
BUDGET = {"lateral": 260, "transit": 300, "descend": 120, "approach": 80, "close": 20, "open": 15,
          "backoff": 60, "retreat": 80, "settle": 40}
CONTACT_ALLOWED_PHASES = ("approach", "close", "pull", "open", "backoff")
ARM_JOINTS = [f"robot0_joint{i}" for i in range(1, 8)]


def _l(v):
    return [float(x) for x in v]


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _git(path):
    import subprocess
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def _axis_angle(Rerr):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Rerr.reshape(-1))
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    return np.zeros(3) if s < 1e-12 else q[1:] / s * 2.0 * np.arctan2(s, q[0])


class HorizonReached(Exception):
    """v2: the official-style episode budget ended before RoboCasa success."""


class Backend:
    def __init__(self, seed, render=False):
        import robocasa  # noqa: F401  (registers the kitchen environments)
        import robosuite
        from robosuite.controllers import load_composite_controller_config
        self.seed = int(seed)
        t = time.time()
        self.env = robosuite.make(
            env_name="OpenDrawer", robots="PandaOmron",
            controller_configs=load_composite_controller_config(controller=None, robot="PandaOmron"),
            layout_ids=LAYOUT_ID, style_ids=STYLE_ID, seed=self.seed, obj_registries=("lightwheel",),
            translucent_robot=False, has_renderer=render, has_offscreen_renderer=False, use_camera_obs=False,
            ignore_done=True, control_freq=CONTROL_FREQ, horizon=1_000_000)
        self.build_s = round(time.time() - t, 1)
        self.n_resets = 0
        self.first_success, self.enforce_horizon = None, False

    # ---------------------------------------------------------------- scene references

    def _refs(self):
        e, m = self.env, self.env.sim.model
        self.m, self.d = m._model, e.sim.data._data
        r = e.robots[0]
        self.drawer = e.drawer
        self.jname = f"{self.drawer.name}_slidejoint"
        self.jid = m.joint_name2id(self.jname)
        self.jq = int(m._model.jnt_qposadr[self.jid])
        self.jmax = float(self.drawer.size[1] * 0.55)  # RoboCasa Drawer.get_door_state normalisation
        self._grip_site = m.site_name2id(r.gripper["right"].important_sites["grip_site"])
        self._base_bid = m.body_name2id("mobilebase0_base")
        name = lambda g: m._model.geom(g).name or ""
        bname = lambda g: m._model.body(m._model.geom_bodyid[g]).name
        pref = ("robot0", "gripper0", "mobilebase0")
        self._robot_geoms = {g for g in range(m._model.ngeom) if name(g).startswith(pref) or bname(g).startswith(pref)}
        self._gripper_geoms = {g for g in self._robot_geoms if name(g).startswith("gripper0") or bname(g).startswith("gripper0")}
        self._base_geoms = {g for g in self._robot_geoms if name(g).startswith("mobilebase0") or bname(g).startswith("mobilebase0")}
        self._pad_geoms = {g for g in self._gripper_geoms if "pad_collision" in name(g)}
        hp = f"{self.drawer.name}_door_handle_"
        self._handle_geoms = {g for g in range(m._model.ngeom) if name(g).startswith(hp) and m._model.geom_contype[g]}
        self._obj_geoms = {k: {m.geom_name2id(g) for g in o.contact_geoms} for k, o in e.objects.items()}
        self._obj_bid = {k: m.body_name2id(o.root_body) for k, o in e.objects.items()}
        # opening direction: world motion of the joint body per unit of opening (opening = negative qpos, Drawer sign -1)
        axis_w = self.d.xmat[m._model.jnt_bodyid[self.jid]].reshape(3, 3) @ m._model.jnt_axis[self.jid]
        self.open_dir = -axis_w / np.linalg.norm(axis_w)
        hg = sorted(self._handle_geoms, key=lambda g: float(self.d.geom_xpos[g] @ self.open_dir))
        self._bar = hg[-1]
        Rg = self.d.geom_xmat[self._bar].reshape(3, 3)
        long_axis = Rg[:, int(np.argmax(m._model.geom_size[self._bar]))]
        approach = -self.open_dir
        fx = np.cross(long_axis, approach)
        fx /= np.linalg.norm(fx)
        if fx[2] < 0:
            fx = -fx
        self.R_grasp = np.column_stack([fx, np.cross(approach, fx), approach])  # site x (fingers), y, z (approach)

    def _frac(self):
        return float(np.clip(-self.d.qpos[self.jq] / self.jmax, 0.0, None))

    def _eef(self):
        return self.d.site_xpos[self._grip_site].copy()

    def _eef_R(self):
        return self.d.site_xmat[self._grip_site].reshape(3, 3).copy()

    def _base(self):
        return self.d.xpos[self._base_bid].copy()

    def _base_R(self):
        return self.d.xmat[self._base_bid].reshape(3, 3).copy()

    def _bar_pos(self):
        return self.d.geom_xpos[self._bar].copy()

    def _w2b(self, p):
        return _l(self._base_R().T @ (np.asarray(p) - self.base0))

    def _obj_pos(self, k):
        return self.d.xpos[self._obj_bid[k]].copy()

    def _finger_qpos(self):
        r = self.env.robots[0]
        return _l(self.d.qpos[r._ref_gripper_joint_pos_indexes["right"]])

    def _contacts(self):
        """Robot contacts with non-robot geoms and arm-vs-base robot contacts: list of (robot geom, other geom)."""
        out = []
        for c in self.d.contact[: self.d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            r1, r2 = g1 in self._robot_geoms, g2 in self._robot_geoms
            if r1 and r2:
                b1, b2 = g1 in self._base_geoms, g2 in self._base_geoms
                if b1 != b2:
                    out.append((g2, g1) if b1 else (g1, g2))
                continue
            if r1 or r2:
                out.append((g1, g2) if r1 else (g2, g1))
        return out

    def _gname(self, g):
        return self.m.geom(g).name or f"geom{g}@{self.m.body(self.m.geom_bodyid[g]).name}"

    # ---------------------------------------------------------------- reset / observe / info

    def reset(self, layout, seed):
        if seed is not None and int(seed) != self.seed:
            raise ValueError(f"this worker was built for seed {self.seed}; got reset seed {seed} (one worker per seed)")
        if set(layout) != {"drawer"} or layout["drawer"][0] != "container":
            raise ValueError(f"f041 OpenDrawer scene has exactly one container 'drawer'; got layout {layout}")
        if self.n_resets:
            raise ValueError("f041 worker supports one reset per process (the scene is built by the first reset)")
        e = self.env
        e.reset()
        self.n_resets += 1
        self.first_success, self.enforce_horizon = None, True  # reset settle steps count toward the official budget
        assert e.action_dim == 12, e.action_dim
        self._refs()
        self.base0 = self._base()
        self.t0, self.step, self.execute_calls = float(self.d.time), 0, 0
        self._settle(10)
        self.rest_base_pairs = sorted({(self._gname(a), self._gname(b)) for a, b in self._contacts() if b in self._robot_geoms})
        self.init = {"seed": self.seed, "base_world": _l(self._base()), "eef_world": _l(self._eef()),
                     "frac": self._frac(), "success": bool(e._check_success()), "lang": e.get_ep_meta()["lang"],
                     "drawer_side": e.drawer_side, "rest_robot_base_contacts": self.rest_base_pairs,
                     "objects_world": {k: _l(self._obj_pos(k)) for k in e.objects}}
        return self.observe()

    def observe(self):
        t = round(float(self.d.time) - self.t0, 4)
        p = self._w2b(self.drawer.pos)
        return {"t": t, "step": self.step,
                "objects": {"drawer": {"id": "drawer", "kind": "container", "pose": {"x": p[0], "y": p[1], "z": p[2]},
                                       "visible": True, "confidence": 1.0, "observed_at": t,
                                       "open": bool(self.env._check_success())}},
                "gripper": {"pose": dict(zip("xyz", self._w2b(self._eef()))), "holding": None}}

    def privileged(self):
        return {"drawer_fixture": self.drawer.name, "joint": self.jname, "joint_qpos": float(self.d.qpos[self.jq]),
                "opening_fraction": self._frac(), "door_state": {k: float(v) for k, v in self.drawer.get_door_state(self.env).items()},
                "robocasa_check_success": bool(self.env._check_success()), "bar_world": _l(self._bar_pos()),
                "eef_world": _l(self._eef()), "base_world": _l(self._base()), "finger_qpos": self._finger_qpos()}

    def info(self):
        import mujoco
        import robocasa
        import robosuite
        e, m = self.env, self.m
        r = e.robots[0]
        return {"scene": "f041_open_drawer", "worker_version": "v2", "task": "OpenDrawer", "layout_style": [LAYOUT_ID, STYLE_ID], "seed": self.seed,
                "robot": "PandaOmron", "controller": type(r.composite_controller).__name__,
                "part_controllers": {k: type(v).__name__ for k, v in r.composite_controller.part_controllers.items()},
                "control_freq": CONTROL_FREQ, "action_dim": e.action_dim, "env_build_s": self.build_s,
                "drawer": {"fixture": self.drawer.name, "type": type(self.drawer).__name__, "pos_world": _l(self.drawer.pos),
                           "size": _l(self.drawer.size), "joint": self.jname, "joint_range": _l(m.jnt_range[self.jid]),
                           "joint_damping": float(m.dof_damping[m.jnt_dofadr[self.jid]]), "joint_stiffness": float(m.jnt_stiffness[self.jid]),
                           "normalisation_m": self.jmax, "open_threshold": OPEN_TH, "required_travel_m": OPEN_TH * self.jmax,
                           "opening_direction_world": _l(self.open_dir), "handle_geoms": sorted(self._gname(g) for g in self._handle_geoms),
                           "bar_geom": self._gname(self._bar), "bar_world": _l(self._bar_pos()), "bar_size": _l(m.geom_size[self._bar])},
                "grasp_R_world_columns": {k: [_l(c) for c in R.T] for k, R in self._grasp_rolls().items()}, "init": self.init,
                "constants": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, tuple, dict))},
                "versions": {"python": platform.python_version(), "robosuite": robosuite.__version__, "mujoco": mujoco.__version__,
                             "numpy": np.__version__, "robocasa_commit": _git(robocasa.__path__[0]),
                             "robosuite_commit": _git(robosuite.__path__[0]), "worker_sha256": _sha256(os.path.abspath(__file__))}}

    # ---------------------------------------------------------------- kinematic reach check (scratch data, no motion)

    def _grasp_rolls(self):
        """The two finger-axis signs of the grasp frame (the bar is symmetric under a 180 deg roll about the approach)."""
        return {"roll_a": self.R_grasp, "roll_b": self.R_grasp @ np.diag([-1.0, -1.0, 1.0])}

    def _segments(self, Rt):
        """Planned Cartesian segments for the skill (one plan for both the reach check and the motion):
        lateral (current orientation, keep the current coordinate along the opening direction) -> transit (to the
        pre-grasp point at safe height, orientation interpolated to Rt) -> descend -> approach -> pull -> backoff -> retreat.
        Each entry: (name, target position, target orientation, drawer travel at the segment end, handle contact allowed)."""
        cur, Rc = self._eef(), self._eef_R()
        bar = self._bar_pos()
        grasp = bar + Rt[:, 2] * PAD_DZ
        pre = grasp + self.open_dir * APPROACH_OFF
        hi = pre + np.array([0, 0, SAFE_DZ])
        lat = hi + self.open_dir * float((cur - hi) @ self.open_dir)
        pull = self.jmax * PULL_FRACTION
        end = grasp + self.open_dir * pull
        back = end + self.open_dir * BACKOFF
        return [("lateral", lat, Rc, 0.0, False), ("transit", hi, Rt, 0.0, False), ("descend", pre, Rt, 0.0, False),
                ("approach", grasp, Rt, 0.0, True), ("pull", end, Rt, pull, True), ("backoff", back, Rt, pull, True),
                ("retreat", back + np.array([0, 0, RETREAT_DZ]), Rt, pull, False)]

    @staticmethod
    def _substeps(p0, R0, p1, R1):
        """Interpolated intermediate poses (<= SUB_POS m, <= SUB_ROT rad apart; orientation by slerp), excluding the start."""
        from scipy.spatial.transform import Rotation, Slerp
        ang = float(np.linalg.norm(_axis_angle(R1 @ R0.T)))
        n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / SUB_POS, ang / SUB_ROT))))
        sl = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, R1])))
        return [(p0 + (p1 - p0) * i / n, sl(i / n).as_matrix(), i / n) for i in range(1, n + 1)]

    def reach_check(self, Rt):
        """Kinematic check of the planned path on a scratch MjData copy (no motion): damped least-squares IK continuation
        from the current arm configuration through every interpolated substep (the drawer joint of the scratch copy follows
        the planned travel), with joint-limit margins and a scratch contact check at every substep."""
        import mujoco
        m = self.m
        dd = mujoco.MjData(m)
        dd.qpos[:], dd.qvel[:] = self.d.qpos, 0.0
        qadr = [int(m.jnt_qposadr[m.joint(j).id]) for j in ARM_JOINTS]
        vadr = [int(m.jnt_dofadr[m.joint(j).id]) for j in ARM_JOINTS]
        rng = np.array([m.jnt_range[m.joint(j).id] for j in ARM_JOINTS])
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        out, ok = {}, True
        p_prev, R_prev, trav_prev = self._eef(), self._eef_R(), 0.0
        for name, p, R, trav, contact_ok in self._segments(Rt):
            worst_err, worst_rot, min_margin, bad, n_sub = 0.0, 0.0, np.inf, [], 0
            for ps, Rs, u in self._substeps(p_prev, R_prev, p, R):
                n_sub += 1
                dd.qpos[self.jq] = -(trav_prev + (trav - trav_prev) * u)
                for _ in range(IK_ITERS):
                    mujoco.mj_kinematics(m, dd)
                    mujoco.mj_comPos(m, dd)
                    err = ps - dd.site_xpos[self._grip_site]
                    rerr = _axis_angle(Rs @ dd.site_xmat[self._grip_site].reshape(3, 3).T)
                    if np.linalg.norm(err) < IK_POS_TOL * 0.3 and np.linalg.norm(rerr) < IK_ROT_TOL * 0.3:
                        break
                    mujoco.mj_jacSite(m, dd, jp, jr, self._grip_site)
                    J = np.vstack([jp[:, vadr], jr[:, vadr]])
                    dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([err, rerr]))
                    dd.qpos[qadr] = np.clip(dd.qpos[qadr] + np.clip(dq, -0.05, 0.05), rng[:, 0] + 0.01, rng[:, 1] - 0.01)
                mujoco.mj_forward(m, dd)
                q = dd.qpos[qadr]
                worst_err = max(worst_err, float(np.linalg.norm(err)))
                worst_rot = max(worst_rot, float(np.linalg.norm(rerr)))
                min_margin = min(min_margin, float(np.min(np.minimum(q - rng[:, 0], rng[:, 1] - q))))
                for c in dd.contact[: dd.ncon]:
                    g1, g2 = int(c.geom1), int(c.geom2)
                    r1, r2 = g1 in self._robot_geoms, g2 in self._robot_geoms
                    if r1 == r2:
                        continue
                    rg, og = (g1, g2) if r1 else (g2, g1)
                    if not (contact_ok and rg in self._gripper_geoms and og in self._handle_geoms):
                        bad.append(f"{self._gname(rg)}~{self._gname(og)}")
                if worst_err >= IK_POS_TOL or worst_rot >= IK_ROT_TOL or min_margin < JOINT_MARGIN or bad:
                    break
            s_ok = bool(worst_err < IK_POS_TOL and worst_rot < IK_ROT_TOL and min_margin >= JOINT_MARGIN and not bad)
            out[name] = {"ok": s_ok, "target_world": _l(p), "substeps": n_sub, "max_pos_err_m": worst_err, "max_rot_err_rad": worst_rot,
                         "min_joint_limit_margin_rad": float(min_margin), "contacts_disallowed": sorted(set(bad))[:10], "q_end": _l(dd.qpos[qadr])}
            ok &= s_ok
            if not s_ok:
                break
            p_prev, R_prev, trav_prev = p, R, trav
        return ok, out

    def choose_grasp(self):
        """Run the reach check for both grasp rolls; choose the feasible one with the larger minimum joint margin."""
        res = {k: self.reach_check(R) for k, R in self._grasp_rolls().items()}
        feasible = {k: min(v["min_joint_limit_margin_rad"] for v in out.values()) for k, (ok, out) in res.items() if ok}
        chosen = max(feasible, key=feasible.get) if feasible else None
        return chosen, {k: {"ok": ok, "segments": out} for k, (ok, out) in res.items()}

    # ---------------------------------------------------------------- control

    def _act(self, dpos_w, drot_w, grip):
        Rb = self._base_R()
        a = np.zeros(12)
        a[0:3] = np.clip(Rb.T @ dpos_w / 0.05, -1, 1)
        a[3:6] = np.clip(Rb.T @ drot_w / 0.5, -1, 1)
        a[6] = grip
        a[11] = -1.0  # arm mode: base and torso receive zero commands
        self.env.step(a)
        t = int(self.env.timestep)
        if self.first_success is None and self.env._check_success():
            self.first_success = t
        if self.enforce_horizon and self.first_success is None and t >= OFFICIAL_HORIZON:
            raise HorizonReached(t)

    def _rot_err(self, Rt):
        return _axis_angle(Rt @ self._eef_R().T)

    def _settle(self, n, grip=-1.0, Rt=None):
        for _ in range(n):
            self._act(np.zeros(3), np.zeros(3) if Rt is None else np.clip(0.5 * self._rot_err(Rt), -0.1, 0.1), grip)

    def _servo(self, target, Rt, grip, budget, check, phase, max_step=MAX_STEP, until=None):
        for n in range(budget):
            err, rerr = target - self._eef(), self._rot_err(Rt)
            if np.linalg.norm(err) < SERVO_TOL and np.linalg.norm(rerr) < ROT_TOL:
                return n, True, None
            if until is not None and until():
                return n, True, None
            d = 0.8 * err
            if np.linalg.norm(d) > max_step:
                d = d / np.linalg.norm(d) * max_step
            self._act(d, np.clip(0.5 * rerr, -0.1, 0.1), grip)
            self._log(phase)
            if (why := check(phase)) is not None:
                return n + 1, False, why
        return budget, False, None

    def _track(self, target, Rt, grip, budget, check, phase, max_step=MAX_STEP):
        """Follow the interpolated path (the same substeps as the reach check) from the current pose to (target, Rt).
        v2: in LOOKAHEAD_PHASES the commanded substep is up to LOOKAHEAD ahead of the reached one (bounded, on the same
        path), unless the hand is more than DEV_TOL from the planned segment line (then v1 behaviour for that step)."""
        p0 = self._eef()
        subs = self._substeps(p0, self._eef_R(), target, Rt)
        L = LOOKAHEAD if phase in LOOKAHEAD_PHASES else 0
        seg = target - p0
        i = 0
        for n in range(budget):
            while True:
                ps, Rs, _ = subs[i]
                err, rerr = ps - self._eef(), self._rot_err(Rs)
                if i < len(subs) - 1 and np.linalg.norm(err) < TRACK_POS and np.linalg.norm(rerr) < TRACK_ROT:
                    i += 1
                    continue
                # v2: the reached index may jump to the furthest substep within tolerance inside the lookahead window, so
                # a hand that passed beside subs[i] cannot settle on the lookahead target with i stuck (offline check)
                ahead = [k for k in range(i + 1, min(i + L, len(subs) - 1) + 1)
                         if np.linalg.norm(subs[k][0] - self._eef()) < TRACK_POS and np.linalg.norm(self._rot_err(subs[k][1])) < TRACK_ROT]
                if ahead:
                    i = ahead[-1]
                    continue
                break
            if i == len(subs) - 1 and np.linalg.norm(err) < SERVO_TOL and np.linalg.norm(rerr) < ROT_TOL:
                return n, True, None
            v = self._eef() - p0
            u = float(np.clip(v @ seg / max(seg @ seg, 1e-12), 0.0, 1.0))
            dev = float(np.linalg.norm(v - u * seg))
            j = min(i + L, len(subs) - 1) if dev <= DEV_TOL else i
            self.track_stats[phase] = st = self.track_stats.get(phase, {"steps": 0, "lookahead_steps": 0, "fallback_steps": 0, "max_dev_m": 0.0, "max_ahead": 0})
            st["steps"] += 1
            st["max_ahead"] = max(st["max_ahead"], j - i)
            st["lookahead_steps"] += int(j > i)
            st["fallback_steps"] += int(L > 0 and dev > DEV_TOL)
            st["max_dev_m"] = max(st["max_dev_m"], dev)
            if j != i:
                ps, Rs, _ = subs[j]
                err, rerr = ps - self._eef(), self._rot_err(Rs)
            d = 0.8 * err
            if np.linalg.norm(d) > max_step:
                d = d / np.linalg.norm(d) * max_step
            self._act(d, np.clip(0.5 * rerr, -0.1, 0.1), grip)
            self._log(phase)
            if (why := check(phase)) is not None:
                return n + 1, False, why
        return budget, False, None

    def _hold(self, n, Rt, grip, check, phase):
        for i in range(n):
            self._act(np.zeros(3), np.clip(0.5 * self._rot_err(Rt), -0.1, 0.1), grip)
            self._log(phase)
            if (why := check(phase)) is not None:
                return i + 1, why
        return n, None

    def _log(self, phase):
        jm, cd, hd = self._margins()
        self.trace.append({"k": len(self.trace), "t_env": int(self.env.timestep), "phase": phase, "eef": [round(v, 4) for v in self._eef()],
                           "frac": round(self._frac(), 4), "pad_handle_contacts": self._pad_handle(),
                           "bar": [round(v, 4) for v in self._bar_pos()], "joint_margin": round(jm, 4),
                           "env_dist": None if cd is None else round(cd, 4), "handle_dist": None if hd is None else round(hd, 4)})

    def _margins(self):
        """v2 diagnostics: arm joint-limit margin (rad); min distance from robot collision geoms to non-robot collision geoms
        within CLEAR_RADIUS of the hand (m, capped at CLEAR_DISTMAX; None if none in range), the target handle separately."""
        import mujoco
        m, d = self.m, self.d
        if not hasattr(self, "_arm_q"):
            self._arm_q = [int(m.jnt_qposadr[m.joint(j).id]) for j in ARM_JOINTS]
            self._arm_rng = np.array([m.jnt_range[m.joint(j).id] for j in ARM_JOINTS])
            self._rcol = [g for g in self._robot_geoms if m.geom_contype[g] or m.geom_conaffinity[g]]
            self._ecol = np.array([g for g in range(m.ngeom) if g not in self._robot_geoms and (m.geom_contype[g] or m.geom_conaffinity[g])])
        q = d.qpos[self._arm_q]
        jm = float(np.min(np.minimum(q - self._arm_rng[:, 0], self._arm_rng[:, 1] - q)))
        eef = self._eef()
        near = self._ecol[np.linalg.norm(d.geom_xpos[self._ecol] - eef, axis=1) - m.geom_rbound[self._ecol] < CLEAR_RADIUS]
        rnear = [g for g in self._rcol if np.linalg.norm(d.geom_xpos[g] - eef) - m.geom_rbound[g] < CLEAR_RADIUS]
        cd = hd = None
        for og in near:
            for rg in rnear:
                dist = float(mujoco.mj_geomDistance(m, d, int(rg), int(og), CLEAR_DISTMAX, None))
                if og in self._handle_geoms:
                    hd = dist if hd is None else min(hd, dist)
                else:
                    cd = dist if cd is None else min(cd, dist)
        return jm, cd, hd

    def _pad_handle(self):
        return len({rg for rg, og in self._contacts() if rg in self._pad_geoms and og in self._handle_geoms})

    def _monitor(self):
        """Per-step safety check for the open skill (returns a violation string or None)."""
        counter = [k for k in self.env.objects if k != "drawer_obj"]
        start = {k: self._obj_pos(k) for k in counter}
        base0 = self._base()
        rest = set(self.rest_base_pairs)

        def check(phase):
            for rg, og in self._contacts():
                pair = (self._gname(rg), self._gname(og))
                if og in self._robot_geoms:  # arm/gripper vs mobile base
                    if pair not in rest:
                        return f"robot self-contact with mobile base {pair[0]} ~ {pair[1]} ({phase})"
                    continue
                if rg in self._gripper_geoms and og in self._handle_geoms and phase in CONTACT_ALLOWED_PHASES:
                    continue
                obj = next((k for k, s in self._obj_geoms.items() if og in s), None)
                what = f"object {obj}" if obj else f"environment geom {pair[1]}"
                return f"robot contact with {what} (robot geom {pair[0]}) ({phase})"
            for k in counter:
                dd = float(np.linalg.norm(self._obj_pos(k)[:2] - start[k][:2]))
                if dd > DISTURB_TOL:
                    return f"counter object {k} displaced {dd:.4f} m ({phase})"
            drift = float(np.linalg.norm(self._base()[:2] - base0[:2]))
            if drift > BASE_TOL:
                return f"mobile base drifted {drift:.4f} m ({phase})"
            return None
        return check, start, base0

    def _abort(self, phases, why, Rt, code="POSTCONDITION_FAILED", prefix="safety_abort: "):
        """Stop, open, back off along the opening direction, rise (unmonitored recovery), settle; report."""
        self._hold(BUDGET["open"], Rt, -1.0, lambda p: None, "abort_open")
        self._servo(self._eef() + self.open_dir * BACKOFF, Rt, -1.0, BUDGET["backoff"], lambda p: None, "abort_backoff")
        self._servo(self._eef() + np.array([0, 0, RETREAT_DZ]), Rt, -1.0, BUDGET["retreat"], lambda p: None, "abort_retreat")
        self._settle(BUDGET["settle"], Rt=Rt)
        return self._report(False, phases, code, f"{prefix}{why}")

    def _report(self, ok, phases, code=None, detail="", extra=None):
        fs = self.first_success
        info = {"phases": phases, "control_steps": len(self.trace), "privileged_final": self.privileged(),
                "events": self.events, "trace": self.trace, "track_stats": getattr(self, "track_stats", {}),
                "official": {"horizon": OFFICIAL_HORIZON, "first_success_timestep": fs, "success_within_horizon": fs is not None and fs <= OFFICIAL_HORIZON,
                             "timestep_at_skill_start": getattr(self, "t_start", None), "timestep_at_skill_end": int(self.env.timestep)},
                **(extra or {})}
        out = {"ok": ok, "info": info}
        if not ok:
            out["failure"] = {"code": code, "detail": detail}
        return out

    def open_drawer(self, cid):
        self.trace, self.events, self.track_stats = [], [], {}
        self.t_start = int(self.env.timestep)
        try:
            return self._open_drawer(cid)
        except HorizonReached as h:
            self.enforce_horizon = False  # recovery runs outside the official episode
            self.events.append({"event": "official_horizon_reached", "timestep": int(h.args[0]), "fraction": self._frac()})
            Rt = self._eef_R()
            return self._abort(getattr(self, "_phases", []), "the episode step limit was reached before the drawer opened", Rt, prefix="")

    def _open_drawer(self, cid):
        t0 = time.time()
        if cid != "drawer":
            return {"ok": False, "failure": {"code": "UNKNOWN_OBJECT", "detail": f"{cid!r} is not a container"}}
        if self.env._check_success():
            return {"ok": False, "failure": {"code": "ALREADY_OPEN", "detail": f"{cid} is already open"}}
        grip_contact = [self._gname(og) for rg, og in self._contacts() if rg in self._gripper_geoms and og not in self._robot_geoms]
        if grip_contact:
            return {"ok": False, "failure": {"code": "ALREADY_HOLDING", "detail": f"gripper in contact with {grip_contact}"}}
        roll, reach = self.choose_grasp()
        if roll is None:
            bad = {k: next((n for n, v in r["segments"].items() if not v["ok"]), None) for k, r in reach.items()}
            return {"ok": False, "failure": {"code": "OUT_OF_WORKSPACE", "detail": f"no reachable handle approach/pull path (first failing segment per grasp roll: {bad})"},
                    "info": {"reach_check": reach, "privileged_final": self.privileged()}}
        Rt = self._grasp_rolls()[roll]
        self.events.append({"event": "grasp_roll", "chosen": roll})
        segs = {name: (p, R) for name, p, R, _, _ in self._segments(Rt)}
        check, start, base0 = self._monitor()
        phases = self._phases = []

        def run(name, fn):
            n, conv, why = fn()
            phases.append({"phase": name, "steps": n, "converged": conv})
            return why if why else (None if conv else f"{name} did not converge in {n} steps")

        for name in ("lateral", "transit", "descend", "approach"):
            p, R = segs[name]
            if (why := run(name, lambda: self._track(p, R, -1.0, BUDGET[name], check, name))) is not None:
                return self._abort(phases, why, Rt)
        n, why = self._hold(BUDGET["close"], Rt, 1.0, check, "close")
        phases.append({"phase": "close", "steps": n})
        if why:
            return self._abort(phases, why, Rt)
        pads = self._pad_handle()
        self.events.append({"event": "grasp_check", "pads_on_handle": pads, "finger_qpos": self._finger_qpos(),
                            "bar_to_grasp_m": float(np.linalg.norm(self._bar_pos() + Rt[:, 2] * PAD_DZ - self._eef()))})
        if pads < 2:
            return self._abort(phases, f"handle_grasp_failed: {pads} finger pad(s) on the handle after closing", Rt,
                               prefix="")
        # pull: servo toward the end point; stop early at the target fraction; monitor stall, slip and contact continuity
        g0 = self._eef()
        end = g0 + self.open_dir * self.jmax * PULL_FRACTION
        hist, lost = [], 0
        pull_budget = int(np.ceil(self.jmax * PULL_FRACTION / PULL_MIN_RATE))  # bounded; the stall check ends a non-moving pull
        for n in range(pull_budget):
            err = end - self._eef()
            if self._frac() >= PULL_STOP or np.linalg.norm(err) < SERVO_TOL:
                break
            d = 0.8 * err
            if np.linalg.norm(d) > MAX_PULL_STEP:
                d = d / np.linalg.norm(d) * MAX_PULL_STEP
            self._act(d, np.clip(0.5 * self._rot_err(Rt), -0.1, 0.1), 1.0)
            self._log("pull")
            if (why := check("pull")) is not None:
                phases.append({"phase": "pull", "steps": n + 1, "converged": False})
                return self._abort(phases, why, Rt)
            lost = lost + 1 if self._pad_handle() == 0 else 0
            slip = float(np.linalg.norm(self._bar_pos() + Rt[:, 2] * PAD_DZ - self._eef()))
            if lost >= NO_CONTACT_STEPS or slip > SLIP_TOL:
                phases.append({"phase": "pull", "steps": n + 1, "converged": False})
                self.events.append({"event": "slip", "fraction": self._frac(), "no_pad_contact_steps": lost, "bar_to_grasp_m": slip})
                return self._abort(phases, "the handle slipped out of the gripper during the pull", Rt, code="GRASP_SLIP", prefix="")
            hist.append(self._frac())
            if len(hist) > STALL_STEPS and hist[-1] - hist[-1 - STALL_STEPS] < STALL_PROGRESS:
                phases.append({"phase": "pull", "steps": n + 1, "converged": False})
                self.events.append({"event": "stall", "fraction": self._frac(), "window_steps": STALL_STEPS})
                return self._abort(phases, "the drawer stopped moving during the pull", Rt, prefix="")
        else:
            n = pull_budget
        phases.append({"phase": "pull", "steps": n, "budget": pull_budget, "converged": self._frac() >= PULL_STOP, "fraction": self._frac()})
        n, why = self._hold(BUDGET["open"], Rt, -1.0, check, "open")
        phases.append({"phase": "open", "steps": n})
        if why:
            return self._abort(phases, why, Rt)
        back = self._eef() + self.open_dir * BACKOFF
        for name, tgt in (("backoff", back), ("retreat", back + np.array([0, 0, RETREAT_DZ]))):
            if (why := run(name, lambda: self._track(tgt, Rt, -1.0, BUDGET[name], check, name))) is not None:
                return self._abort(phases, why, Rt)
        n, why = self._hold(BUDGET["settle"], Rt, -1.0, check, "settle")
        phases.append({"phase": "settle", "steps": n})
        if why:
            return self._abort(phases, why, Rt)
        # final verification from simulator state
        fin = {"opening_fraction": self._frac(), "robocasa_check_success": bool(self.env._check_success()),
               "gripper_contacts": [self._gname(og) for rg, og in self._contacts() if rg in self._gripper_geoms],
               "finger_qpos": self._finger_qpos(), "base_drift_m": float(np.linalg.norm(self._base()[:2] - base0[:2])),
               "counter_displacement_m": {k: float(np.linalg.norm(self._obj_pos(k)[:2] - start[k][:2])) for k in start},
               "drawer_obj_inside": self._drawer_obj_inside(), "wall_s": round(time.time() - t0, 2)}
        self.events.append({"event": "final_check", **fin})
        problems = []
        if not (fin["opening_fraction"] >= OPEN_TH and fin["robocasa_check_success"]):
            problems.append("the drawer is not open after release")
        if fin["gripper_contacts"]:
            problems.append(f"gripper still in contact with {fin['gripper_contacts']}")
        if fin["base_drift_m"] > BASE_TOL:
            problems.append(f"base drift {fin['base_drift_m']:.4f} m")
        if any(v > DISTURB_TOL for v in fin["counter_displacement_m"].values()):
            problems.append("counter object displaced")
        if fin["drawer_obj_inside"] is False:
            problems.append("drawer object no longer inside the drawer")
        if problems:
            return self._report(False, phases, "POSTCONDITION_FAILED", "; ".join(problems), {"final": fin})
        return self._report(True, phases, extra={"final": fin})

    def _drawer_obj_inside(self):
        if "drawer_obj" not in self.env.objects:
            return None
        from robocasa.utils import object_utils as OU
        return bool(OU.obj_inside_of(self.env, "drawer_obj", self.drawer, partial_check=True))

    def execute(self, name, args):
        self.execute_calls += 1
        self.step += 1
        if name == "open":
            return self.open_drawer(args["container_id"])
        return {"ok": False, "failure": {"code": "UNKNOWN_TOOL", "detail": f"f041 drawer env has no skill {name!r}"}}

    # ---------------------------------------------------------------- E0 (diagnostic only; mutates the joint, so it ends the process)

    def e0(self):
        """Read-only geometry/configuration inspection and the kinematic reach check, then an isolated threshold test that
        sets the drawer joint directly (permitted only here). The worker must be closed afterwards."""
        e = self.env
        out = {"info": self.info(), "observe": self.observe(), "privileged": self.privileged()}
        out["grasp_roll"], out["reach"] = self.choose_grasp()
        out["reach_ok"] = out["grasp_roll"] is not None
        rows = []
        for f in (0.0, 0.5, 0.94, 0.949, 0.951, 0.96, 1.0):
            self.d.qpos[self.jq], self.d.qvel[:] = -f * self.jmax, 0.0
            e.sim.forward()
            rows.append({"set_fraction": f, "independent_fraction": self._frac(), "door_state": float(self.drawer.get_door_state(e)["door"]),
                         "check_success": bool(e._check_success()), "observe_open": self.observe()["objects"]["drawer"]["open"]})
        self.drawer.set_door_state(min=1.0, max=1.0, env=e)
        e.sim.forward()
        rows.append({"robocasa_set_door_state": [1.0, 1.0], "independent_fraction": self._frac(),
                     "check_success": bool(e._check_success())})
        out["threshold_test"] = rows
        out["threshold_ok"] = all(r["check_success"] == (r["independent_fraction"] >= OPEN_TH - 1e-9) for r in rows) and \
            all(r.get("observe_open", r["check_success"]) == r["check_success"] for r in rows)
        self.diagnostic_mutated = True
        return out


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    backend = None
    for line in sys.stdin:
        req = json.loads(line)
        op = req["op"]
        try:
            if op == "init":
                if req.get("scene", "f041_open_drawer") != "f041_open_drawer":
                    raise ValueError(f"unknown scene {req.get('scene')!r}")
                backend = Backend(req["seed"], render=req.get("render", False))
                result = None
            elif op == "reset":
                result = backend.reset(req["layout"], req.get("seed"))
            elif op == "observe":
                result = backend.observe()
            elif op == "execute":
                if getattr(backend, "diagnostic_mutated", False):
                    raise RuntimeError("E0 diagnostics changed the joint state; this process may not execute skills")
                result = backend.execute(req["name"], req["args"])
            elif op == "info":
                result = backend.info()
            elif op == "privileged":
                result = backend.privileged()
            elif op == "e0":
                result = backend.e0()
            elif op == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            else:
                raise ValueError(f"unknown op {op!r}")
            proto.write(json.dumps({"ok": True, "result": result}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if backend is not None:
        backend.env.close()


if __name__ == "__main__":
    main()
