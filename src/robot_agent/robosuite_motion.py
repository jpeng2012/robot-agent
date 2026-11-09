"""F023 worker-side motion API for the two_cube robosuite scene.

Runs inside the robosuite interpreter (Python 3.10); robosuite_worker.py loads it by path. It never runs model code:
generated programs live in a separate sandbox process and reach these functions only through validated JSON RPC.

Control: robosuite's default Panda OSC_POSE controller (delta input, base frame = world axes, 0.05 m / 0.5 rad per
step, 10 Hz), driven through the backend's `_act`, like the scripted expert. move_ee tracks a min-jerk position
reference along the straight line to the target and slerps yaw about +z; roll/pitch are held at the reset orientation.

Safety (fail closed):
- before any step: argument, workspace, duration/velocity, freshness (seq), budget and swept-clearance checks
  (motion_checks.py); a refusal changes nothing, and category "safety_refusal" is reported;
- before any step, also: every cube at rest (speed) and upright (the collision model assumes upright boxes);
- every step: deviation from the validated path (lateral or overshoot beyond MARGIN-scale LATERAL_ABORT; lag along
  the path up to TRACK_ABORT), displacement of cubes not being manipulated, contacts (gripper-table, gripper-unheld
  cube, held cube-other cube) and dropping a held cube; a violation stops commanding motion at once and holds the
  pose until cubes settle (category "safety_abort");
- ordinary manipulation outcomes (not converged) are category "manipulation".
seq is bumped as soon as a command starts executing, so no observation taken before it stays valid, even if the
command raises midway. Fixed skills are refused after a motion command in the same episode (worker).
Controller completion is not task success; goal checks are done by the caller on the authoritative state.
"""

import importlib.util
import math
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("motion_checks", Path(__file__).with_name("motion_checks.py"))
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)

HZ = 10
SETTLE_MAX = 20            # extra control steps after the reference ends
POS_TOL = 0.005            # converged position error (m)
YAW_TOL = 0.05             # converged yaw error (rad)
TRACK_ABORT = 0.03         # lag behind the reference along the validated path that aborts (m)
LATERAL_ABORT = mc.MARGIN  # deviation off the validated path (or past its end) that aborts: the swept check
                           # guarantees clearance only within MARGIN of the reference path
DISP_ABORT = 0.01          # displacement of a cube that is not being manipulated (m)
GRIP_STEPS = 10            # control steps per gripper command
HOLD_MIN, HOLD_MAX = 2, 20 # zero-motion steps after an abort: at least HOLD_MIN, until cubes are at rest
REST_SPEED = 0.02          # m/s; a cube faster than this is not at rest
REST_ANG_SPEED = 0.5       # rad/s
MAX_TILT = 0.15            # rad; the collision model assumes upright cubes
MAX_COMMANDS = 30          # executed move_ee + set_gripper per episode
MAX_STEPS = 1500           # control steps per episode (150 s simulated)
KP_POS, KP_ROT = 1.0, 1.0  # fraction of the reference error commanded per step

SAFETY_REFUSAL, SAFETY_ABORT, MANIPULATION = "safety_refusal", "safety_abort", "manipulation"


def quat_xyzw_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def axis_angle(r):
    """Rotation vector of a rotation matrix."""
    ang = math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2)))
    if ang < 1e-9:
        return np.zeros(3)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    n = np.linalg.norm(v)
    return v / n * ang if n > 1e-9 else np.zeros(3)


def minjerk(t):
    t = min(max(t, 0.0), 1.0)
    return t ** 3 * (10 - 15 * t + 6 * t * t)


def _int(v):
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 10_000


class Motion:
    def __init__(self, backend):
        self.b = backend
        m = backend.env.sim.model
        g = backend.env.robots[0].gripper["right"]
        self.gripper_geoms = {m.geom_name2id(n) for n in g.contact_geoms}
        self.table_geom = m.geom_name2id("table_collision")
        self.faults, self.active = {}, {}
        self.on_reset()

    # ------------------------------------------------------------ episode state

    def on_reset(self):
        b, m = self.b, self.b.env.sim.model
        self.cube_geoms = {k: {m.geom_name2id(n) for n in b._obj[k].contact_geoms} for k in b.cube_ids}
        self.geom_cube = {gid: k for k, s in self.cube_geoms.items() for gid in s}
        self.r0 = quat_xyzw_to_mat(b.obs["robot0_eef_quat"])
        self.seq, self.commands, self.steps = 0, 0, 0
        self._sync_grip()
        self.faults, self.active = {}, {}

    def _sync_grip(self):
        self.grip = "closed" if self.b._grasped_id() is not None else "open"

    def on_skill_execute(self):
        """A fixed skill moved the robot: invalidate observations and resync the gripper command."""
        self.seq += 1
        self._sync_grip()

    def schedule_fault(self, fault):
        """Test-only, consumed by the next executed command: {"stall_at": k} zeroes motion from step k;
        {"perturb_at": k, "cube": id, "dx", "dy", "dz"} teleports a resting cube at step k (k = 0: after the
        pre-motion checks passed but before the first step, i.e. the world changed after validation)."""
        f = dict(fault)
        unknown = set(f) - {"stall_at", "perturb_at", "cube", "dx", "dy", "dz"}
        if unknown:
            raise ValueError(f"unknown fault keys {sorted(unknown)}")
        for k in ("stall_at", "perturb_at"):
            if k in f and not _int(f[k]):
                raise ValueError(f"{k} must be a small non-negative int")
        if "perturb_at" in f:
            if f.get("cube") not in self.b.cube_ids:
                raise ValueError(f"unknown cube {f.get('cube')!r}")
            if not all(mc.finite(f.get(k, 0.0)) and abs(f.get(k, 0.0)) <= 0.5 for k in ("dx", "dy", "dz")):
                raise ValueError("dx, dy, dz must be finite and |.| <= 0.5")
        self.faults = f
        return None

    # ------------------------------------------------------------ observation

    def _eef(self):
        p = self.b.obs["robot0_eef_pos"]
        return np.array([p[0], p[1], p[2] - self.b.z_ref])

    def _yaw(self):
        r = quat_xyzw_to_mat(self.b.obs["robot0_eef_quat"]) @ self.r0.T
        return math.atan2(r[1, 0], r[0, 0])

    def _cube(self, k):
        b = self.b
        p = b._pos(k)
        w, x, y, z = b.env.sim.data.body_xquat[b._body[k]]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        tilt = math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))
        v = b.env.sim.data.get_joint_qvel(b._obj[k].joints[0])
        return {"position": [float(p[0]), float(p[1]), float(p[2] - b.z_ref)], "half_size": b._half[k],
                "yaw": float(yaw), "tilt": float(tilt), "speed": float(np.linalg.norm(v[:3])),
                "angular_speed": float(np.linalg.norm(v[3:])), "in_region": b._region_of(k)}

    def _cubes(self):
        return {k: self._cube(k) for k in self.b.cube_ids}

    def _table_z(self):
        return float(self.b.env.table_offset[2] - self.b.z_ref)

    def _gripper_model(self, holding):
        return "holding" if holding is not None else ("closed" if self.grip == "closed" else "open")

    def _held(self, holding, cubes, p, yaw):
        if holding is None:
            return None
        c = cubes[holding]
        d = np.array(c["position"]) - p
        cs, sn = math.cos(-yaw), math.sin(-yaw)
        return {"rel": [cs * d[0] - sn * d[1], sn * d[0] + cs * d[1], float(d[2])], "rel_yaw": c["yaw"] - yaw,
                "half_size": c["half_size"]}

    def _budget(self):
        return {"commands_left": MAX_COMMANDS - self.commands, "steps_left": MAX_STEPS - self.steps}

    def get_robot_state(self):
        q = self.b.obs["robot0_gripper_qpos"]
        return {"ee_position": [float(v) for v in self._eef()], "ee_yaw": self._yaw(), "gripper": self.grip,
                "gripper_width": float(q[0] - q[1]), "holding": self.b._grasped_id(), "seq": self.seq,
                "t_sim": round(float(self.b.env.sim.data.time) - self.b.t0, 4), "budget": self._budget()}

    def observe_scene(self):
        b = self.b
        return {"objects": self._cubes(),
                "regions": {k: {"center": [x, y], "half": [mc_half(b), mc_half(b)]} for k, (x, y) in b.regions.items()},
                "table_z": self._table_z(), "limits": mc.LIMITS, "seq": self.seq,
                "t_sim": round(float(b.env.sim.data.time) - b.t0, 4), "robot": self.get_robot_state()}

    # ------------------------------------------------------------ commands

    def _result(self, ok, code=None, category=None, detail="", executed=False, steps=0, extra=None):
        st = self.get_robot_state()
        out = {"ok": ok, "code": code, "category": category, "detail": detail, "executed": executed, "steps": steps,
               "final_ee": st["ee_position"], "ee_yaw": st["ee_yaw"], "holding": st["holding"], "gripper": st["gripper"],
               "seq": self.seq, "t_sim": st["t_sim"], "budget": st["budget"]}
        out.update(extra or {})
        return out

    def _refusal(self, r, extra=None):
        return self._result(False, r["code"], SAFETY_REFUSAL, r["detail"], extra=extra)

    def _pre(self, seq, planned_steps, cubes, holding=None):
        if isinstance(seq, bool) or not isinstance(seq, int):
            return mc.refuse("SAFETY_STALE", f"seq must be the int from the latest observation, got {seq!r}")
        if seq != self.seq:
            return mc.refuse("SAFETY_STALE", f"seq {seq} is stale (current {self.seq}); observe again")
        if self.commands + 1 > MAX_COMMANDS:
            return mc.refuse("SAFETY_BUDGET", f"command budget exhausted ({MAX_COMMANDS})")
        if self.steps + planned_steps > MAX_STEPS:
            return mc.refuse("SAFETY_BUDGET", f"needs up to {planned_steps} steps, {MAX_STEPS - self.steps} left")
        for k, c in cubes.items():
            if k == holding:  # the held cube moves with the gripper
                continue
            if c["speed"] > REST_SPEED or c["angular_speed"] > REST_ANG_SPEED:
                return mc.refuse("SAFETY_UNSETTLED", f"{k} is moving ({c['speed']:.3f} m/s); scene not at rest")
            if c["tilt"] > MAX_TILT:
                return mc.refuse("SAFETY_UNSUPPORTED_POSE", f"{k} is tilted {c['tilt']:.2f} rad (> {MAX_TILT}); "
                                                            f"the clearance model assumes upright cubes")
        return None

    def move_ee(self, position=None, yaw=None, duration=None, seq=None):
        r = mc.check_target(position, yaw)
        if r:
            return self._refusal(r)
        p0, yaw0 = self._eef(), self._yaw()
        p1 = np.array([float(v) for v in position])
        yaw1 = yaw0 if yaw is None else float(yaw)
        dist, dyaw = float(np.linalg.norm(p1 - p0)), yaw1 - yaw0
        dur = mc.default_duration(dist, dyaw) if duration is None else duration
        r = mc.check_timing(dist, dyaw, dur)
        if r:
            return self._refusal(r)
        n_ref = max(1, math.ceil(dur * HZ - 1e-9))
        cubes = self._cubes()
        holding = self.b._grasped_id()
        r = self._pre(seq, n_ref + SETTLE_MAX + HOLD_MAX, cubes, holding)
        if r:
            return self._refusal(r)
        held = self._held(holding, cubes, p0, yaw0)
        r = mc.check_sweep(list(p0), yaw0, list(p1), yaw1, self._gripper_model(holding), cubes, holding, held,
                           self._table_z())
        if r:
            return self._refusal(r)
        return self._execute(self._track, p0, yaw0, p1, yaw1, n_ref, holding, dur)

    def set_gripper(self, command=None, seq=None):
        if command not in ("open", "close"):
            return self._refusal(mc.refuse("SAFETY_ARGS", f"command must be 'open' or 'close', got {command!r}"))
        cubes = self._cubes()
        holding = self.b._grasped_id()
        r = self._pre(seq, GRIP_STEPS + HOLD_MAX, cubes, holding)
        if r:
            return self._refusal(r)
        p0, yaw0 = self._eef(), self._yaw()
        if command == "open":
            r = mc.check_release(self._held(holding, cubes, p0, yaw0), list(p0), yaw0, self._table_z())
            if r:
                return self._refusal(r)
            if self.grip == "closed":  # grasp detection can miss a cube still wedged between closed fingers
                for k in self._between_fingers() - {holding}:
                    c = cubes[k]
                    drop = c["position"][2] - c["half_size"] - self._table_z()
                    if drop > mc.RELEASE_MAX_DROP:
                        return self._refusal(mc.refuse("SAFETY_RELEASE", f"{k} is between the fingers {drop:.4f} m "
                                                                         f"above the table (max {mc.RELEASE_MAX_DROP})"))
        return self._execute(self._grip, command, p0, yaw0, holding)

    # ------------------------------------------------------------ execution

    def _execute(self, fn, *args):
        """Every executed command: count it, invalidate seq before the first step, consume the test fault."""
        self.commands += 1
        self.seq += 1
        self.active, self.faults = self.faults, {}
        try:
            return fn(*args)
        finally:
            self.active = {}

    def _action(self, ref, yaw_ref):
        a = np.zeros(7, dtype=np.float32)
        a[:3] = np.clip(KP_POS * (ref - self._eef()) / 0.05, -1.0, 1.0)
        r_err = (rot_z(yaw_ref) @ self.r0) @ quat_xyzw_to_mat(self.b.obs["robot0_eef_quat"]).T
        a[3:6] = np.clip(KP_ROT * axis_angle(r_err) / 0.5, -1.0, 1.0)
        a[6] = 1.0 if self.grip == "closed" else -1.0
        return a

    def _fault(self, k, a=None):
        f = self.active
        if a is not None and "stall_at" in f and k >= f["stall_at"]:
            a[:6] = 0.0
        if f.get("perturb_at") == k:
            b = self.b
            j = b._obj[f["cube"]].joints[0]
            q = b.env.sim.data.get_joint_qpos(j).copy()
            q[0] += float(f.get("dx", 0.0))
            q[1] += float(f.get("dy", 0.0))
            q[2] += float(f.get("dz", 0.0))
            b.env.sim.data.set_joint_qpos(j, q)
            b.env.sim.forward()
            b.obs = b.env._get_observations(force_update=True)
        return a

    def _violation(self, start, exempt, contact_ok):
        """Runtime monitors. exempt: cube ids allowed to move; contact_ok: cube ids the gripper may touch."""
        for k in self.b.cube_ids:
            if k in exempt:
                continue
            d = float(np.linalg.norm(self.b._pos(k) - start[k]))
            if d > DISP_ABORT:
                return "SAFETY_ABORT_DISPLACEMENT", f"{k} moved {d:.4f} m (> {DISP_ABORT})"
        data = self.b.env.sim.data
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = c.geom1, c.geom2
            for a, o in ((g1, g2), (g2, g1)):
                if a in self.gripper_geoms:
                    if o == self.table_geom:
                        return "SAFETY_ABORT_CONTACT", "gripper touched the table"
                    k = self.geom_cube.get(o)
                    if k is not None and k not in contact_ok:
                        return "SAFETY_ABORT_CONTACT", f"gripper touched {k}"
                ka, ko = self.geom_cube.get(a), self.geom_cube.get(o)
                if ka is not None and ka in exempt and ko is not None and ko != ka:
                    return "SAFETY_ABORT_CONTACT", f"held {ka} touched {ko}"
        return None

    def _step(self, a, k):
        self.b._act(self._fault(k, a))
        self.steps += 1

    def _quiet(self):
        return all(c["speed"] <= REST_SPEED and c["angular_speed"] <= REST_ANG_SPEED for c in self._cubes().values())

    def _abort(self, code, detail, steps, extra):
        """Stop: zero motion delta, gripper command unchanged, until cubes are at rest (HOLD_MIN..HOLD_MAX steps)."""
        for i in range(HOLD_MAX):
            if i >= HOLD_MIN and self._quiet():
                break
            a = np.zeros(7, dtype=np.float32)
            a[6] = 1.0 if self.grip == "closed" else -1.0
            self.b._act(a)
            self.steps += 1
            steps += 1
        return self._result(False, code, SAFETY_ABORT, detail, executed=True, steps=steps,
                            extra={**extra, "settled": self._quiet()})

    def _deviation(self, p0, p1, ref):
        """(lag along the path, off-path deviation incl. overshoot past the end) of the eef from the reference."""
        e, u = self._eef() - ref, p1 - p0
        n = float(np.linalg.norm(u))
        if n < 1e-9:
            return 0.0, float(np.linalg.norm(e))
        u = u / n
        along = float(e @ u)
        lateral = float(np.linalg.norm(e - along * u))
        beyond = float((self._eef() - p1) @ u)  # past the validated endpoint
        self._last_dev = (lateral, beyond)
        return max(0.0, -along), max(lateral, beyond)

    def _track(self, p0, yaw0, p1, yaw1, n_ref, holding, dur):
        self._fault(0)
        start = {k: self.b._pos(k) for k in self.b.cube_ids}
        exempt = {holding} if holding else set()
        steps, converged, err, yerr, max_lag, max_off = 0, False, None, None, 0.0, 0.0
        max_lat, max_beyond, self._last_dev = 0.0, 0.0, (0.0, 0.0)
        for k in range(1, n_ref + SETTLE_MAX + 1):
            s = minjerk(k / n_ref)
            ref, yref = p0 + (p1 - p0) * s, yaw0 + (yaw1 - yaw0) * s
            self._step(self._action(ref, yref), k)
            steps += 1
            err = float(np.linalg.norm(self._eef() - ref))
            yerr = abs(self._yaw() - yref)
            lag, off = self._deviation(p0, p1, ref)
            max_lag, max_off = max(max_lag, lag), max(max_off, off)
            max_lat, max_beyond = max(max_lat, self._last_dev[0]), max(max_beyond, self._last_dev[1])
            extra = {"position_error_m": err, "duration": dur, "max_lag_m": max_lag, "max_off_path_m": max_off}
            if off > LATERAL_ABORT:
                return self._abort("SAFETY_ABORT_TRACKING", f"{off:.4f} m off the validated path (> {LATERAL_ABORT}) "
                                                            f"at step {k}", steps, extra)
            if lag > TRACK_ABORT:
                return self._abort("SAFETY_ABORT_TRACKING", f"lagging {lag:.4f} m behind the reference "
                                                            f"(> {TRACK_ABORT}) at step {k}", steps, extra)
            v = self._violation(start, exempt, contact_ok=exempt)
            if v:
                return self._abort(*v, steps, extra)
            if holding and not self.b._grasped_obj(holding):
                return self._abort("SAFETY_ABORT_DROP", f"{holding} slipped out of the gripper at step {k}", steps, extra)
            if k >= n_ref and err < POS_TOL and yerr < YAW_TOL:
                converged = True
                break
        extra = {"position_error_m": err, "yaw_error": yerr, "duration": dur, "max_lag_m": max_lag,
                 "max_off_path_m": max_off, "max_lateral_m": max_lat, "max_overshoot_m": max_beyond}
        if not converged:
            return self._result(False, "NOT_CONVERGED", MANIPULATION, f"error {err:.4f} m / {yerr:.3f} rad after "
                                                                      f"{steps} steps", True, steps, extra)
        return self._result(True, executed=True, steps=steps, extra=extra)

    def _grip(self, command, p0, yaw0, holding):
        self.grip = "closed" if command == "close" else "open"
        self._fault(0)
        start = {k: self.b._pos(k) for k in self.b.cube_ids}
        steps = 0
        for k in range(1, GRIP_STEPS + 1):
            self._step(self._action(p0, yaw0), k)
            steps += 1
            grasped = self.b._grasped_id()
            exempt = {x for x in (holding, grasped) if x}
            err = float(np.linalg.norm(self._eef() - p0))
            if err > LATERAL_ABORT:
                return self._abort("SAFETY_ABORT_TRACKING", f"eef drifted {err:.4f} m during gripper command", steps, {})
            # closing may nudge the cube between the fingers; it is exempt only if it ends up grasped (checked below)
            between = self._between_fingers()
            v = self._violation(start, exempt | between, contact_ok=exempt | between)
            if v:
                return self._abort(*v, steps, {})
        grasped = self.b._grasped_id()
        for k in self._between_fingers() - {grasped, holding}:
            d = float(np.linalg.norm(self.b._pos(k) - start[k]))
            if d > DISP_ABORT:
                return self._abort("SAFETY_ABORT_DISPLACEMENT", f"{k} pushed {d:.4f} m by the gripper", steps, {})
        q = self.b.obs["robot0_gripper_qpos"]
        return self._result(True, executed=True, steps=steps, extra={"grasped": grasped, "gripper_width": float(q[0] - q[1])})

    def _between_fingers(self):
        """Cubes whose centre lies within the open-finger gap at the current pose (candidates for grasping)."""
        p, yaw = self._eef(), self._yaw()
        out = set()
        for k, c in self._cubes().items():
            d = np.array(c["position"]) - p
            cs, sn = math.cos(-yaw), math.sin(-yaw)
            lx, ly = cs * d[0] - sn * d[1], sn * d[0] + cs * d[1]
            if abs(lx) < 0.03 and abs(ly) < mc.FINGER_R_OPEN[1][0] and -0.03 < d[2] < 0.03:
                out.add(k)
        return out


def mc_half(b):
    return float(b.env.target_half_size[0])
