#!/usr/bin/env python3
"""F038 phase 3: evaluation-only RoboCasa worker (uncommitted). Runs under the `robocasa` conda env (Python 3.11).

  python f038_robocasa_worker.py                 JSON-lines protocol on stdin/stdout (same ops and reply shapes as
                                                 src/robot_agent/robosuite_worker.py: init, reset, observe, execute,
                                                 info, schedule_perturb, close); must not import robot_agent
  python f038_robocasa_worker.py gate1 OUT.json  Gate 1: scripted pick/place trials, verified on simulator state

Scene: RoboCasa kitchen layout 1 / style 1, PandaOmron, robosuite composite controller (arm OSC_POSE delta in the base
frame, 20 Hz), base held in arm mode (zero base/torso command; drift is monitored). The robot base is moved to BASE_XY,
in front of the clear stretch of counter_main (x 2.10-2.75 m: right of the paper-towel holder, nothing on it). Two
fixed RoboCasa lightwheel assets (registry scale), reset to identity orientation, under the F038 ids (the ids are the
only identity the agent sees; there is no perception, so "red"/"blue" are labels, not asset colours):
  cube_red  = SugarCube002 (~0.028 m)        cube_blue = IceCube004 (~0.034 m)
Regions are virtual (no geometry); they exist only in the reported state, as in the two_cube scene's semantics.

Agent frame (counter-relative): x = world x - ORIGIN_XY[0], y = world y - ORIGIN_XY[1] (axes parallel to the world;
+y points away from the robot), z = world z - z_ref, where z_ref is the cube's settled resting centre height on the
counter (so a resting cube has z ~= 0); the gripper is reported against GRIP_ZREF. REACH, PLACE_CLEARANCE, PLACE_TOL,
REGION_HALF and the failure codes are the two_cube values, except REACH y max (0.30, back wall), so the F038 layout
coordinates (all y <= 0.20) are reused unchanged.

Skills (scripted, top-down): pick = rise to transit height, move above the commanded (x, y), descend vertically,
close, lift; place = refuse (no motion) if the destination is within PLACE_CLEARANCE of another cube, move at transit
height, descend, open, retreat, settle. Every control step is monitored: robot-environment contact (any robot geom vs
counter/fixtures), gripper contact with the uninvolved cube, held cube vs the other cube, uninvolved-cube displacement
> DISTURB_TOL, base drift > BASE_TOL. A violation stops the motion, retreats upward and reports POSTCONDITION_FAILED
("safety_abort: ..."). Success is decided from the simulator state after settling, never from trajectory completion.
"""
import hashlib
import json
import os
import platform
import sys
import time
import traceback

import numpy as np

LAYOUT_ID, STYLE_ID, ENV_SEED = 1, 1, 0
BASE_XY = (2.40, -0.80)
ORIGIN_XY = (2.40, -0.45)
CONTROL_FREQ = 20
REACH = (-0.15, 0.15, -0.12, 0.30)  # two_cube y max 0.36 is unsafe here: gripper hits the back wall at y=0.36 (gate1 v1)
PLACE_CLEARANCE = 0.09
PLACE_TOL = 0.02
GRASP_TOL = 0.02
LIFTED_Z = 0.08
REST_Z_TOL = 0.025
RETREAT_Z = 0.12
REGION_HALF = 0.045
CUBE_OVERLAP = 0.04
GRIP_ZREF_ABOVE_TOP = 0.015
GRASP_DZ = 0.004  # eef (grip site) above the cube centre when closing
RELEASE_DZ = 0.006  # cube centre above its resting height when opening
SERVO_TOL = 0.004
MAX_STEP = 0.015  # m per control step
MAX_CARRY_STEP = 0.008  # m per control step while holding a cube (gate1 v0: a 2 g cube slipped at 0.015)
DISTURB_TOL = 0.005
BASE_TOL = 0.002
UPRIGHT_TOL_DEG = 15.0
BUDGET = {"transit": 260, "descend": 80, "close": 15, "lift": 80, "open": 12, "retreat": 60, "settle": 15}
ASSET_ROOT = None  # set after importing robocasa
# SugarCube001 rejected: collision body much thinner than its 0.028 m visual size (fingers close to 0.006, slips in
# transit); IceCube001 is 0.05 m. Chosen: finger closure ~ half the reported size, pick/carry/place verified (gate1 v1).
MODELS = {"cube_red": "lightwheel/sugar_cube/SugarCube002/model.xml",
          "cube_blue": "lightwheel/ice_cube/IceCube004/model.xml"}


def _l(v):
    return [float(x) for x in v]


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _git(path):
    import subprocess
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


def _make_scene_class():
    from robocasa.environments.kitchen.kitchen import FixtureType, Kitchen

    class F038Counter(Kitchen):
        """Two fixed graspable assets on counter_main (sampled placement is overridden in Backend.reset)."""

        def _setup_kitchen_references(self):
            super()._setup_kitchen_references()
            self.counter = self.register_fixture_ref("counter", dict(id=FixtureType.COUNTER, size=(0.6, 0.6)))
            self.init_robot_base_ref = self.counter

        def _get_obj_cfgs(self):
            return [dict(name=k, obj_groups=os.path.join(ASSET_ROOT, MODELS[k]), graspable=True,
                         placement=dict(fixture=self.counter, sample_region_kwargs=dict(ref=self.counter), size=(0.5, 0.3),
                                        pos=(0, -1.0), offset=(dx, 0.0)))
                    for k, dx in (("cube_red", -0.12), ("cube_blue", 0.12))]

    return F038Counter


class Backend:
    def __init__(self, render=False):
        global ASSET_ROOT
        import robocasa
        import robosuite
        from robosuite.controllers import load_composite_controller_config
        ASSET_ROOT = os.path.join(robocasa.__path__[0], "models/assets/objects")
        self.Scene = _make_scene_class()
        self.env = robosuite.make(
            env_name=self.Scene.__name__, robots="PandaOmron",
            controller_configs=load_composite_controller_config(controller=None, robot="PandaOmron"),
            obj_registries=("lightwheel",), layout_ids=LAYOUT_ID, style_ids=STYLE_ID, seed=ENV_SEED,
            translucent_robot=False, has_renderer=render, has_offscreen_renderer=False, use_camera_obs=False,
            ignore_done=True, control_freq=CONTROL_FREQ, horizon=1_000_000,
            robot_spawn_deviation_pos_x=0.0, robot_spawn_deviation_pos_y=0.0, robot_spawn_deviation_rot=0.0)
        self.cube_ids = list(MODELS)
        self.n_resets, self.perturb_at, self.init = 0, {}, None

    # ---------------------------------------------------------------- frames and state

    def _w2a(self, p, zref):
        return {"x": float(p[0] - ORIGIN_XY[0]), "y": float(p[1] - ORIGIN_XY[1]), "z": float(p[2] - zref)}

    def _a2w(self, x, y):
        return np.array([x + ORIGIN_XY[0], y + ORIGIN_XY[1]])

    def _pos(self, k):
        return self.env.sim.data.body_xpos[self._bid[k]].copy()

    def _quat(self, k):
        return self.env.sim.data.body_xquat[self._bid[k]].copy()  # w, x, y, z

    def _tilt_deg(self, k):
        w, x, y, z = self._quat(k)
        cz = 1.0 - 2.0 * (x * x + y * y)  # world z component of the body z axis
        return float(np.degrees(np.arccos(np.clip(cz, -1.0, 1.0))))

    def _eef(self):
        return self.env.sim.data.site_xpos[self._grip_site].copy()

    def _eef_R(self):
        return self.env.sim.data.site_xmat[self._grip_site].reshape(3, 3).copy()

    def _base(self):
        return self.env.sim.data.body_xpos[self._base_bid].copy()

    def _base_R(self):
        return self.env.sim.data.body_xmat[self._base_bid].reshape(3, 3).copy()

    def _grasped_obj(self, k):
        r = self.env.robots[0]
        return bool(self.env._check_grasp(gripper=r.gripper["right"], object_geoms=self.env.objects[k].contact_geoms))

    def _grasped_id(self):
        g = [k for k in self.cube_ids if self._grasped_obj(k)]
        return g[0] if g else None

    def observe(self):
        t = round(float(self.env.sim.data.time) - self.t0, 4)
        objects = {k: {"id": k, "kind": "cube", "pose": self._w2a(self._pos(k), self._zref[k]), "visible": True,
                       "confidence": 1.0, "observed_at": t} for k in self.cube_ids}
        for k, (x, y) in self.regions.items():
            objects[k] = {"id": k, "kind": "target_region", "pose": {"x": x, "y": y, "z": 0.0}, "visible": True,
                          "confidence": 1.0, "observed_at": t}
        return {"t": t, "step": self.step, "objects": objects,
                "gripper": {"pose": self._w2a(self._eef(), self.grip_zref), "holding": self._grasped_id()}}

    def info(self):
        e = self.env
        import mujoco
        import robocasa
        import robosuite
        return {"scene": "f038_robocasa_counter", "reach": list(REACH), "place_clearance": PLACE_CLEARANCE,
                "target_half_size": [REGION_HALF, REGION_HALF], "place_tol": PLACE_TOL, "control_freq": CONTROL_FREQ,
                "controller": type(e.robots[0].composite_controller).__name__,
                "frame": {"origin_world_xy": list(ORIGIN_XY), "counter_top_z": self.top_z, "grip_zref": self.grip_zref,
                          "axes": "x, y parallel to world x, y; +y away from the robot", "base_xy_world": list(BASE_XY)},
                "cubes": {k: {"model": MODELS[k], "model_sha256": _sha256(os.path.join(ASSET_ROOT, MODELS[k])),
                              "size": _l(e.objects[k].size), "z_ref": self._zref[k], "mass": float(e.sim.model.body_subtreemass[self._bid[k]])}
                          for k in self.cube_ids},
                "regions": {k: list(v) for k, v in self.regions.items()}, "init": self.init,
                "constants": {"GRASP_DZ": GRASP_DZ, "RELEASE_DZ": RELEASE_DZ, "RETREAT_Z": RETREAT_Z, "LIFTED_Z": LIFTED_Z,
                              "REST_Z_TOL": REST_Z_TOL, "DISTURB_TOL": DISTURB_TOL, "BASE_TOL": BASE_TOL, "BUDGET": BUDGET,
                              "UPRIGHT_TOL_DEG": UPRIGHT_TOL_DEG},
                "versions": {"python": platform.python_version(), "robosuite": robosuite.__version__, "mujoco": mujoco.__version__,
                             "numpy": np.__version__, "robocasa_commit": _git(robocasa.__path__[0]),
                             "robosuite_commit": _git(robosuite.__path__[0]),
                             "worker_sha256": _sha256(os.path.abspath(__file__)), "layout_style": [LAYOUT_ID, STYLE_ID]}}

    # ---------------------------------------------------------------- reset

    def reset(self, layout, seed):
        cubes = [k for k, (kind, _, _) in layout.items() if kind == "cube"]
        regions = [k for k, (kind, _, _) in layout.items() if kind == "target_region"]
        if sorted(cubes) != sorted(self.cube_ids) or len(regions) != 2 or len(layout) != 4:
            raise ValueError(f"f038 counter scene needs cubes {self.cube_ids} and two target_regions, got {layout}")
        for k, (_, x, y) in layout.items():
            if not (REACH[0] <= x <= REACH[1] and REACH[2] <= y <= REACH[3]):
                raise ValueError(f"{k} at ({x}, {y}) outside REACH {REACH}")
        (a, b) = cubes
        if np.hypot(layout[a][1] - layout[b][1], layout[a][2] - layout[b][2]) < PLACE_CLEARANCE:
            raise ValueError("initial cubes closer than PLACE_CLEARANCE")
        e = self.env
        if seed is not None:
            np.random.seed(seed)
            e.rng = np.random.default_rng(np.random.SeedSequence(seed))
        self.n_resets += 1
        e.reset()
        assert e.action_dim == 12, e.action_dim
        from robocasa.utils import env_utils as EnvUtils
        EnvUtils.set_robot_to_position(e, [BASE_XY[0], BASE_XY[1], 0.0])
        e.sim.forward()
        r = e.robots[0]
        self._grip_site = e.sim.model.site_name2id(r.gripper["right"].important_sites["grip_site"])
        self._base_bid = e.sim.model.body_name2id(r.robot_model.base.root_body) if hasattr(r.robot_model, "base") else \
            e.sim.model.body_name2id("mobilebase0_base")
        self._bid = {k: e.sim.model.body_name2id(e.objects[k].root_body) for k in self.cube_ids}
        self.top_z = float(e.counter.pos[2] + e.counter.size[2] / 2)
        self.grip_zref = self.top_z + GRIP_ZREF_ABOVE_TOP
        self._robot_geoms = {i for i in range(e.sim.model.ngeom)
                             if (e.sim.model.geom(i).name or "").startswith(("robot0", "gripper0", "mobilebase0"))
                             or e.sim.model.body(e.sim.model.geom_bodyid[i]).name.startswith(("robot0", "gripper0", "mobilebase0"))}
        self._obj_geoms = {k: {e.sim.model.geom_name2id(g) for g in e.objects[k].contact_geoms} for k in self.cube_ids}
        self._zref = {}
        for k in self.cube_ids:
            x, y = self._a2w(layout[k][1], layout[k][2])
            self._set_cube(k, x, y, self.top_z + e.objects[k].size[2] / 2 + 0.002)
        self._settle(BUDGET["settle"] * 2)
        self._zref = {k: float(self._pos(k)[2]) for k in self.cube_ids}
        self.regions = {k: (float(layout[k][1]), float(layout[k][2])) for k in regions}
        self.t0, self.step, self.execute_calls, self.perturb_at = float(e.sim.data.time), 0, 0, {}
        home = self._home()
        self.init = {"seed": seed, "base_world": _l(self._base()), "eef_world": _l(self._eef()), "home": home,
                     "cube_world": {k: _l(self._pos(k)) for k in self.cube_ids}, "z_ref": dict(self._zref),
                     "tilt_deg": {k: self._tilt_deg(k) for k in self.cube_ids}, "counter_top_z": self.top_z}
        self.t0 = float(e.sim.data.time)
        return self.observe()

    def _set_cube(self, k, x, y, z):
        j = self.env.objects[k].joints[0]
        self.env.sim.data.set_joint_qpos(j, np.array([x, y, z, 1.0, 0.0, 0.0, 0.0]))
        self.env.sim.data.set_joint_qvel(j, np.zeros(6))
        self.env.sim.forward()

    def _home(self):
        """Gripper straight down above the workspace centre (deterministic, part of reset)."""
        tgt = np.array([*self._a2w(0.0, 0.10), self.grip_zref + RETREAT_Z])
        n, ok, why = self._servo(tgt, -1.0, BUDGET["transit"], monitor=None)
        return {"steps": n, "converged": ok, "why": why}

    # ---------------------------------------------------------------- control

    R_DOWN = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # columns: gripper x, y, z in world

    def _act(self, dpos_w, drot_w, grip):
        Rb = self._base_R()
        a = np.zeros(12)
        a[0:3] = np.clip(Rb.T @ dpos_w / 0.05, -1, 1)
        a[3:6] = np.clip(Rb.T @ drot_w / 0.5, -1, 1)
        a[6] = grip
        a[11] = -1.0  # arm mode: base and torso receive zero commands
        self.env.step(a)

    def _rot_err(self):
        from robosuite.utils.transform_utils import mat2quat, quat2axisangle
        Re = self.R_DOWN @ self._eef_R().T
        return quat2axisangle(mat2quat(Re))

    def _settle(self, n, grip=None):
        for _ in range(n):
            self._act(np.zeros(3), np.zeros(3) if not hasattr(self, "_grip_site") else 0.5 * self._rot_err(),
                      -1.0 if grip is None else grip)

    def _servo(self, target_w, grip, budget, monitor, tol=SERVO_TOL, max_step=MAX_STEP):
        """Straight-line position servo with orientation hold (straight down). Returns (steps, converged, violation)."""
        for n in range(budget):
            err = target_w - self._eef()
            rerr = self._rot_err()
            if np.linalg.norm(err) < tol and np.linalg.norm(rerr) < 0.05:
                return n, True, None
            d = 0.8 * err
            if np.linalg.norm(d) > max_step:
                d = d / np.linalg.norm(d) * max_step
            self._act(d, np.clip(0.5 * rerr, -0.1, 0.1), grip)
            if monitor is not None and (why := monitor()) is not None:
                return n + 1, False, why
        return budget, False, None

    def _hold(self, n, grip, monitor):
        for i in range(n):
            self._act(np.zeros(3), np.clip(0.5 * self._rot_err(), -0.1, 0.1), grip)
            if monitor is not None and (why := monitor()) is not None:
                return i + 1, why
        return n, None

    def _monitor(self, active, phase):
        """Safety monitor for one skill: returns a violation string or None (called after every control step)."""
        e = self.env
        others = [k for k in self.cube_ids if k != active]
        start = {k: self._pos(k) for k in others}
        base0 = self._base()

        def check():
            for c in e.sim.data.contact[: e.sim.data.ncon]:
                g1, g2 = c.geom1, c.geom2
                r1, r2 = g1 in self._robot_geoms, g2 in self._robot_geoms
                o1 = next((k for k, s in self._obj_geoms.items() if g1 in s), None)
                o2 = next((k for k, s in self._obj_geoms.items() if g2 in s), None)
                if r1 and r2:
                    continue
                if (r1 or r2):
                    other_obj = o2 if r1 else o1
                    other_geom = g2 if r1 else g1
                    if other_obj is None:
                        rg = g1 if r1 else g2
                        return (f"robot contact with environment geom {e.sim.model.geom(other_geom).name or other_geom} "
                                f"(robot body {e.sim.model.body(e.sim.model.geom_bodyid[rg]).name}) ({phase[0]})")
                    if other_obj != active:
                        return f"gripper contact with uninvolved {other_obj} ({phase[0]})"
                elif o1 and o2 and o1 != o2:
                    if active in (o1, o2) and self._grasped_obj(active):
                        return f"held {active} contacted {o2 if o1 == active else o1} ({phase[0]})"
            for k in others:
                if np.linalg.norm(self._pos(k)[:2] - start[k][:2]) > DISTURB_TOL:
                    return f"uninvolved {k} displaced {np.linalg.norm(self._pos(k)[:2] - start[k][:2]):.4f} m ({phase[0]})"
            if np.linalg.norm(self._base()[:2] - base0[:2]) > BASE_TOL:
                return f"mobile base drifted {np.linalg.norm(self._base()[:2] - base0[:2]):.4f} m ({phase[0]})"
            return None
        return check

    def _report(self, oid, ok, before, steps, phases, code=None, detail="", extra=None):
        poses = {k: _l(self._pos(k)) for k in self.cube_ids}
        moved = {k: float(np.hypot(*(np.array(poses[k][:2]) - np.array(before[k][:2])))) for k in self.cube_ids if k != oid}
        info = {"control_steps": steps, "phases": phases, "object_id": oid, "grasped": self._grasped_id(),
                "cube_poses_world": poses, "cube_pose": self._w2a(self._pos(oid), self._zref[oid]) if oid in self._zref else None,
                "eef_pose_world": _l(self._eef()), "base_world": _l(self._base()),
                "tilt_deg": {k: self._tilt_deg(k) for k in self.cube_ids}, "uninvolved_displacement": moved, **(extra or {})}
        out = {"ok": ok, "info": info}
        if not ok:
            out["failure"] = {"code": code, "detail": detail}
        return out

    def _reach_failure(self, x, y):
        x0, x1, y0, y1 = REACH
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return {"code": "OUT_OF_WORKSPACE", "detail": f"({x:.3f}, {y:.3f}) outside robocasa counter reach x∈[{x0}, {x1}], y∈[{y0}, {y1}]"}
        return None

    def _abort(self, oid, before, steps, phases, why, extra):
        n, _, _ = self._servo(np.array([*self._eef()[:2], self.grip_zref + RETREAT_Z]), -1.0, BUDGET["retreat"], None)
        self._settle(BUDGET["settle"])
        return self._report(oid, False, before, steps + n + BUDGET["settle"], phases, "POSTCONDITION_FAILED",
                            f"safety_abort: {why}", extra)

    def pick(self, oid, x, y, extra):
        before = {k: _l(self._pos(k)) for k in self.cube_ids}
        if oid not in self.cube_ids:
            return {"ok": False, "failure": {"code": "UNKNOWN_OBJECT", "detail": f"{oid!r} is not graspable"}}
        if self._grasped_id() is not None:
            return {"ok": False, "failure": {"code": "ALREADY_HOLDING", "detail": f"already holding {self._grasped_id()}"}}
        if (f := self._reach_failure(x, y)) is not None:
            return {"ok": False, "failure": f}
        xw, yw = self._a2w(x, y)
        zr = self._zref[oid]
        hi = self.grip_zref + RETREAT_Z
        phases, steps = [], 0
        for name, tgt, budget in (("rise", np.array([*self._eef()[:2], hi]), BUDGET["retreat"]),
                                  ("transit", np.array([xw, yw, hi]), BUDGET["transit"]),
                                  ("descend", np.array([xw, yw, zr + GRASP_DZ]), BUDGET["descend"])):
            n, ok, why = self._servo(tgt, -1.0, budget, self._monitor(oid, [name]))
            phases.append({"phase": name, "steps": n, "converged": ok})
            steps += n
            if why:
                return self._abort(oid, before, steps, phases, why, extra)
            if not ok:
                return self._abort(oid, before, steps, phases, f"{name} did not converge", extra)
        n, why = self._hold(BUDGET["close"], 1.0, self._monitor(oid, ["close"]))
        phases.append({"phase": "close", "steps": n})
        steps += n
        if why:
            return self._abort(oid, before, steps, phases, why, extra)
        grasp_closed = self._grasped_obj(oid)
        n, ok, why = self._servo(np.array([xw, yw, hi]), 1.0, BUDGET["lift"], self._monitor(oid, ["lift"]), max_step=MAX_CARRY_STEP)
        phases.append({"phase": "lift", "steps": n, "converged": ok})
        steps += n
        if why:
            return self._abort(oid, before, steps, phases, why, extra)
        p = self._pos(oid)
        grasped, lifted = self._grasped_obj(oid), p[2] - zr >= LIFTED_Z
        if grasped and lifted:
            return self._report(oid, True, before, steps, phases, extra=extra)
        n, _, _ = self._servo(np.array([*self._eef()[:2], hi]), -1.0, BUDGET["retreat"], None)
        self._settle(BUDGET["settle"])
        steps += n + BUDGET["settle"]
        p = self._pos(oid)
        err = float(np.hypot(p[0] - xw, p[1] - yw))
        if grasp_closed and not grasped:
            return self._report(oid, False, before, steps, phases, "GRASP_SLIP", f"{oid} slipped out of the gripper during lift", extra)
        if not grasp_closed and err > GRASP_TOL:
            return self._report(oid, False, before, steps, phases, "OBJECT_NOT_AT_POSE",
                                f"closed gripper at ({x:.3f}, {y:.3f}) but {oid} is {err:.3f} m away", extra)
        return self._report(oid, False, before, steps, phases, "POSTCONDITION_FAILED",
                            f"pick ended with grasped={grasped}, cube z={p[2] - zr:.3f} (need >= {LIFTED_Z})", extra)

    def place(self, x, y, extra):
        before = {k: _l(self._pos(k)) for k in self.cube_ids}
        oid = self._grasped_id()
        if oid is None:
            return {"ok": False, "failure": {"code": "NOT_HOLDING", "detail": "gripper is empty"}}
        if (f := self._reach_failure(x, y)) is not None:
            return {"ok": False, "failure": f}
        xw, yw = self._a2w(x, y)
        for k in self.cube_ids:
            if k != oid:
                p = self._pos(k)
                d = float(np.hypot(p[0] - xw, p[1] - yw))
                if d < PLACE_CLEARANCE:
                    return self._report(oid, False, before, 0, [], "DESTINATION_OCCUPIED",
                                        f"place at ({x:.3f}, {y:.3f}) is {d:.3f} m from {k}; finger clearance needs >= {PLACE_CLEARANCE}", extra)
        zr = self._zref[oid]
        hi = self.grip_zref + RETREAT_Z
        offset = self._eef()[2] - self._pos(oid)[2]  # grip site above the held cube centre
        phases, steps = [], 0
        for name, tgt, budget in (("transit", np.array([xw, yw, hi]), BUDGET["transit"]),
                                  ("lower", np.array([xw, yw, zr + RELEASE_DZ + offset]), BUDGET["descend"])):
            n, ok, why = self._servo(tgt, 1.0, budget, self._monitor(oid, [name]), max_step=MAX_CARRY_STEP)
            phases.append({"phase": name, "steps": n, "converged": ok})
            steps += n
            if why:
                return self._abort(oid, before, steps, phases, why, extra)
            if not self._grasped_obj(oid):
                n2, _, _ = self._servo(np.array([*self._eef()[:2], hi]), -1.0, BUDGET["retreat"], None)
                self._settle(BUDGET["settle"])
                p = self._pos(oid)
                return self._report(oid, False, before, steps + n2, phases, "GRASP_SLIP",
                                    f"cube dropped during {name}; now at ({p[0] - ORIGIN_XY[0]:.3f}, {p[1] - ORIGIN_XY[1]:.3f})", extra)
            if not ok:
                return self._abort(oid, before, steps, phases, f"{name} did not converge", extra)
        n, why = self._hold(BUDGET["open"], -1.0, self._monitor(oid, ["open"]))
        phases.append({"phase": "open", "steps": n})
        steps += n
        if why:
            return self._abort(oid, before, steps, phases, why, extra)
        n, ok, why = self._servo(np.array([xw, yw, hi]), -1.0, BUDGET["retreat"], self._monitor(oid, ["retreat"]))
        phases.append({"phase": "retreat", "steps": n, "converged": ok})
        steps += n
        if why:
            return self._abort(oid, before, steps, phases, why, extra)
        self._settle(BUDGET["settle"])
        steps += BUDGET["settle"]
        p = self._pos(oid)
        err = float(np.hypot(p[0] - xw, p[1] - yw))
        z = float(p[2] - zr)
        grasped = self._grasped_obj(oid)
        tilt = self._tilt_deg(oid)
        if not grasped and err <= PLACE_TOL and abs(z) <= REST_Z_TOL and tilt <= UPRIGHT_TOL_DEG:
            return self._report(oid, True, before, steps, phases, extra=extra)
        return self._report(oid, False, before, steps, phases, "POSTCONDITION_FAILED",
                            f"place ended with grasped={grasped}, cube {err:.3f} m from ({x:.3f}, {y:.3f}) at z={z:.3f}, tilt {tilt:.1f} deg", extra)

    # ---------------------------------------------------------------- protocol ops

    def schedule_perturb(self, schedule):
        self.perturb_at = {int(k): (v[0], float(v[1]), float(v[2])) for k, v in schedule.items()}

    def _perturb_conflict(self, oid, x, y):
        if oid not in self.cube_ids:
            return f"unknown cube {oid!r}"
        if self._grasped_id() == oid:
            return f"{oid} is held"
        if (f := self._reach_failure(x, y)) is not None:
            return f["detail"]
        for k in self.cube_ids:
            if k != oid:
                p = self._pos(k)
                if abs(p[0] - ORIGIN_XY[0] - x) < CUBE_OVERLAP and abs(p[1] - ORIGIN_XY[1] - y) < CUBE_OVERLAP:
                    return f"overlaps {k}"
        return None

    def execute(self, name, args):
        applied = None
        if (p := self.perturb_at.get(self.execute_calls)) is not None:
            oid, x, y = p
            if (why := self._perturb_conflict(oid, x, y)) is not None:
                raise ValueError(f"invalid test perturbation at execute {self.execute_calls}: {why}")
            xw, yw = self._a2w(x, y)
            self._set_cube(oid, xw, yw, self._zref[oid])
            applied = {"execute_index": self.execute_calls, "object_id": oid, "to": [x, y]}
        self.execute_calls += 1
        self.step += 1
        extra = {"test_perturbation": applied} if applied else {}
        if name == "pick":
            out = self.pick(args["object_id"], args["x"], args["y"], extra)
        elif name == "place":
            out = self.place(args["x"], args["y"], extra)
        else:
            out = {"ok": False, "failure": {"code": "UNKNOWN_TOOL", "detail": f"robocasa env has no skill {name!r}"}}
        if extra and "info" not in out:
            out["info"] = dict(extra)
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
                if req.get("scene", "f038_robocasa_counter") != "f038_robocasa_counter":
                    raise ValueError(f"unknown scene {req.get('scene')!r}")
                backend = Backend(render=req.get("render", False))
                result = None
            elif op == "schedule_perturb":
                result = backend.schedule_perturb(req["schedule"])
            elif op == "reset":
                result = backend.reset(req["layout"], req.get("seed"))
            elif op == "observe":
                result = backend.observe()
            elif op == "execute":
                result = backend.execute(req["name"], req["args"])
            elif op == "info":
                result = backend.info()
            elif op == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            else:
                raise ValueError(f"unknown op {op!r}")
            proto.write(json.dumps({"ok": True, "result": result}) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if backend is not None:
        backend.env.close()


# ---------------------------------------------------------------- Gate 1 (scripted manipulation, no robot_agent)

GATE1_LAYOUT = {"target": ("target_region", 0.07, 0.20), "parking": ("target_region", -0.08, 0.20)}
# (sugar start, ice start, [(object, pick-from is its current pose, place destination)...]); positions in the agent frame
GATE1_TRIALS = [
    ("center_and_corners", (0.12, -0.07), (0.00, 0.08),
     [("cube_blue", (-0.08, 0.20)), ("cube_red", (0.07, 0.20)), ("cube_blue", (-0.10, 0.06)), ("cube_red", (0.12, -0.07))]),
    ("mirror", (-0.12, -0.07), (0.00, 0.08),
     [("cube_red", (0.00, -0.07)), ("cube_blue", (0.12, 0.28)), ("cube_red", (-0.14, 0.28)), ("cube_blue", (0.14, -0.11))]),
    ("far_near", (0.00, 0.29), (0.00, -0.10),
     [("cube_red", (-0.13, -0.10)), ("cube_blue", (0.13, 0.29)), ("cube_red", (0.00, 0.12)), ("cube_blue", (-0.12, -0.07))]),
    ("f038_history", (0.12, -0.07), (0.00, 0.08),
     [("cube_blue", (-0.08, 0.20)), ("cube_red", (0.07, 0.20)), ("cube_blue", (-0.10, 0.06)), ("cube_red", (-0.12, -0.07)),
      ("cube_blue", (0.00, -0.07))]),
]


def gate1(out_path):
    b = Backend()
    trials = []
    for name, s0, i0, moves in GATE1_TRIALS:
        layout = {"cube_red": ("cube", *s0), "cube_blue": ("cube", *i0), **GATE1_LAYOUT}
        t0 = time.time()
        st = b.reset(layout, seed=0)
        rec = {"trial": name, "reset_obs": st, "home": b.init["home"], "init_tilt": b.init["tilt_deg"], "moves": []}
        for oid, dest in moves:
            cur = b.observe()["objects"][oid]["pose"]
            r1 = b.execute("pick", {"object_id": oid, "x": cur["x"], "y": cur["y"]})
            r2 = b.execute("place", {"object_id": oid, "x": dest[0], "y": dest[1]}) if r1["ok"] else None
            after = b.observe()
            p = after["objects"][oid]["pose"]
            rec["moves"].append({
                "object": oid, "from": [cur["x"], cur["y"]], "dest": list(dest),
                "pick": {"ok": r1["ok"], "failure": r1.get("failure"), "phases": r1.get("info", {}).get("phases"),
                         "finger_qpos": _l(b.env.sim.data.qpos[b.env.robots[0]._ref_gripper_joint_pos_indexes["right"]])},
                "place": r2 and {"ok": r2["ok"], "failure": r2.get("failure"), "phases": r2["info"].get("phases"),
                                 "control_steps": r2["info"]["control_steps"]},
                "verified": {"err_xy": float(np.hypot(p["x"] - dest[0], p["y"] - dest[1])), "z": p["z"],
                             "holding": after["gripper"]["holding"], "tilt_deg": b._tilt_deg(oid),
                             "other_displacement": (r2 or r1).get("info", {}).get("uninvolved_displacement"),
                             "base_world": _l(b._base())},
                "physical_success": bool(r1["ok"] and r2 and r2["ok"] and np.hypot(p["x"] - dest[0], p["y"] - dest[1]) <= PLACE_TOL
                                         and abs(p["z"]) <= REST_Z_TOL and after["gripper"]["holding"] is None)})
            print(name, oid, rec["moves"][-1]["physical_success"], rec["moves"][-1]["pick"]["failure"],
                  rec["moves"][-1]["place"] and rec["moves"][-1]["place"]["failure"], round(rec["moves"][-1]["verified"]["err_xy"], 4), flush=True)
            if not rec["moves"][-1]["physical_success"]:
                break
        rec["wall_s"] = round(time.time() - t0, 1)
        trials.append(rec)
    out = {"trials": trials, "info": b.info()}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    b.env.close()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "gate1":
        gate1(sys.argv[2])
    else:
        main()
