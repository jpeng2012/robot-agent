"""ATT4-P1: the two hand-written candidate actions (feasibility bench only; never imported by deployed code).

  A  retreat(sim)         raise the empty, open hand from a posture the planner refuses to start from
  B  aperture(sim, w)     hold a finger opening w (m per finger) wherever the skills command "open"

Neither changes a planner constant, the joint stop, the 12-D binary action contract or any gripper geometry. The limits
below are the bench-only safety contracts (ATT4_P1_SAFETY_CONTRACTS.md): they are stricter than the deployed monitor,
which stays active on every step."""
import contextlib
import math

import numpy as np

import v2_f028_skill as K

FULL_M = K.FINGER_OPEN_M                                                # 40 mm per finger
OPEN_READY_M = FULL_M - K.FINGER_CLOSING_MARGIN_M                       # 37 mm: what the skills call "open"
TIP_EXTENT_M = (0.0664, 0.0105, 0.0092)                                 # finger collision mesh around the grip point: closing axis, across, below (hand_model/hm_study.json)
MARKS = {"phase": None, "w": None, "stop": None}                        # notes for the passive recorder (p1_record.py); nothing here reads them
TALLEST_M = 0.0482                                                      # tallest object on the counter

# ------------------------------------------------------------------ A: contract R (retreat)
R = {"entry_min_rad": 0.060,                                            # never start closer to a joint limit than this (deployed stop: 0.050)
     "floor_rad": 0.055,                                                # stop while still inside the deployed stop
     "target_rad": 0.100,                                               # done: planner margin (0.080) + 0.020
     "rise_min_m": 0.030,                                               # and the hand has risen at least this much
     "max_steps": 30,                                                   # 1.5 s; D03 keeps its three moves up to 38 steps
     "stall_steps": 8, "stall_rise_m": 0.020}
R_LIVE = {"joint": 7,                                                   # the only joint contract R was analysed for
          "max_speed_rad_s": 0.10,                                      # one 50 ms step at this speed is 0.005 rad: the distance from entry to floor
          "range_tol_rad": 1e-3}
PANDA_RANGE = ((-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973), (-3.0718, -0.0698), (-2.8973, 2.8973), (-0.0175, 3.7525), (-2.8973, 2.8973))    # the arm's physical limits (pinned by test)
OVERVIEW_Z_ABOVE_TABLE_M = 0.30                                         # v2_f053_worker's overview height (pinned by test)


def joint_margin(sim):
    """Smallest distance of an arm joint to its limit, from the robot's own encoders (not simulator truth)."""
    q = np.asarray(sim.env.sim.data.qpos)[sim.qadr]
    mar = np.minimum(q - sim.jrange[:, 0], sim.jrange[:, 1] - q)
    return float(mar.min()), int(np.argmin(mar)) + 1


def live_start(sim, limits=R):
    """Contract R's check of the ACTUAL arm, made on the live joint sensors immediately before any motion. The angles
    reconstructed offline (p1_posture.json) are a hypothesis and are not used. Returns (record, reason to refuse or None)."""
    d = sim.env.sim.data
    q, v, rng = np.asarray(d.qpos, float)[sim.qadr], np.asarray(d.qvel, float)[sim.vadr], np.asarray(sim.jrange, float)
    mar = np.minimum(q - rng[:, 0], rng[:, 1] - q)
    rec = {"q_rad": q.tolist(), "qvel_rad_s": v.tolist(), "joint_range_rad": rng.tolist(), "joint_margins_rad": mar.tolist(), "fingers_m": fingers(sim), "grip_pos_m": np.asarray(sim.eef()[0], float).tolist()}
    if not (np.isfinite(q).all() and np.isfinite(v).all() and np.isfinite(rng).all()):
        return rec, "joint sensors or limits not finite"
    if rng.shape != (7, 2) or np.abs(rng - np.array(PANDA_RANGE)).max() > R_LIVE["range_tol_rad"]:
        return rec, "joint limits are not the arm's own"
    if np.abs(v).max() > R_LIVE["max_speed_rad_s"]:
        return rec, "the arm is still moving"
    if mar.min() < limits["entry_min_rad"]:
        return rec, "start margin below the contract's entry limit"
    if mar.min() < limits["target_rad"] and int(np.argmin(mar)) + 1 != R_LIVE["joint"]:
        return rec, f"the limiting joint is {int(np.argmin(mar)) + 1}, not the joint the contract covers"
    return rec, None


def live_gripper(sim):
    """The gripper object whose driver runs NOW. The kitchen builds a new robot at every reset, while `sim.robot` stays the first one
    (v2_f045_worker), so a change made on `sim.robot.gripper` would never act. Fails if the controller drives another object."""
    r = sim.env.robots[0]
    g = r.gripper["right"]
    if not any(x is g for x in r.composite_controller.grippers.values()):
        raise RuntimeError("the controller drives another gripper object")
    return g


def touching(sim):
    """Contact of the robot with ANY object. The deployed monitor leaves out the active object, which an empty hand must not touch either."""
    return next((f"contract: contact with an object ({o})" for o in [sim.obj, *sim.others] if sim.env.check_contact(sim.all_robot, sim.ogeoms[o])), None)


def fingers(sim):
    return [float(abs(v)) for v in np.asarray(sim.env.sim.data.qpos)[sim.fadr]]


def retreat(sim, limits=R):
    """Upward retreat under contract R: the control law of the deployed overview look's upward phase
    (v2_f053_worker.goto_overview), unchanged, ended as soon as the planner's margin is restored with a reserve.
    Returns {status, steps, ...}; status: not_needed | refused | reached | stopped. The caller counts `steps` on the
    task horizon and must look again and re-plan with the unchanged planner."""
    m0, j0 = joint_margin(sim)
    p0 = np.asarray(sim.eef()[0], float)
    live, why = live_start(sim, limits)
    rec = {"start_margin_rad": m0, "start_joint": j0, "start_z_m": float(p0[2]), "steps": 0, "margins_rad": [m0], "stop": None, "live_start": live}

    def end(status, why=None):
        MARKS["phase"], MARKS["stop"] = None, rec["stop"]
        m, j = joint_margin(sim)
        return {**rec, "status": status, "why": why, "end_margin_rad": m, "end_joint": j, "rise_m": float(sim.eef()[0][2] - p0[2]), "min_margin_rad": min(rec["margins_rad"]), "min_margin_step": int(np.argmin(rec["margins_rad"]))}
    if m0 >= limits["target_rad"]:                                      # no motion, so nothing to authorize
        return end("not_needed")
    if why:
        return end("refused", why)
    if sim.grasping() or min(fingers(sim)) < OPEN_READY_M:
        return end("refused", "the hand is not empty and open")
    top = sim.table_z + OVERVIEW_Z_ABOVE_TABLE_M
    if p0[2] > top - limits["rise_min_m"]:
        return end("refused", "no room to rise below the overview height")
    z_check = float(p0[2])
    MARKS["phase"] = "retreat (contract R)"
    for k in range(limits["max_steps"]):
        e = np.array([0.0, 0.0, max(0.0, top - float(sim.eef()[0][2]))])
        eb, _ = K.to_base(e + np.array([sim.base0[0], sim.base0[1], 0.0]), np.eye(3), sim.base0)
        sim.step(K.track_action(eb, np.zeros(3), -1.0))
        rec["steps"] = k + 1
        stop, (m, j) = sim.monitor(False) or touching(sim), joint_margin(sim)
        rec["margins_rad"].append(m)
        rise = float(sim.eef()[0][2] - p0[2])
        if stop:
            rec["stop"] = stop
            return end("stopped", stop)
        if m < limits["floor_rad"]:
            rec["stop"] = f"contract: joint margin floor (joint {j})"
            return end("stopped", rec["stop"])
        if m >= limits["target_rad"] and rise >= limits["rise_min_m"]:
            return end("reached")
        if (k + 1) % limits["stall_steps"] == 0:                         # every 8 steps, not once
            z = float(sim.eef()[0][2])
            if z - z_check < limits["stall_rise_m"]:
                rec["stop"] = "contract: the hand does not rise"
                return end("stopped", rec["stop"])
            z_check = z
    rec["stop"] = "contract: step limit reached before the margin was restored"
    return end("stopped", rec["stop"])


# ------------------------------------------------------------------ B: contract A (aperture)
A = {"min_side_m": 0.007,                                               # least room per side between finger and object (estimate); 95% closing error is 5.5 mm
     "wide_side_m": 0.010,
     "track_m": 0.003, "settle_steps": 5, "bad_steps": 3,               # each finger within 3 mm of w once settled; three bad steps in a row stop
     "preshape_steps": 15, "preshape_tol_m": 0.0015, "preshape_ok": 3,
     "reopen_steps": 25, "real_clear_m": 0.008}                         # least real-geometry clearance to a neighbour (estimate)
MASK_PLATEAU_M, MASK_RAMP_M = 0.002, 0.003
SPEED = 0.2                                                             # robosuite PandaGripper.speed, in its [-1, 1] units (4 mm per finger and step; pinned by test)


def opening_for(half_est_m, side_m):
    """Commanded opening for an object of estimated half width: half + side, rounded up to 1 mm, never above full."""
    if side_m < A["min_side_m"]:
        raise ValueError("less room per side than the contract allows")
    return min(FULL_M, math.ceil(round((half_est_m + side_m) * 1000, 6)) / 1000)


class Limiter:
    """A width limit in the gripper driver. The skills keep commanding binary open (-1) or close (+1). "Open" moves
    the fingers toward w instead of 40 mm, at the driver's own speed; "close" is unchanged. Pure; no simulator."""

    def __init__(self, w):
        if not 0.0 < w <= FULL_M:
            raise ValueError(f"opening {w}")
        self.w, self.goal = float(w), 2 * w / FULL_M - 1                 # finger 1's driver target: -1 closed .. +1 at 40 mm
        self.cmd, self.held, self.bad, self.closes = None, 0, 0, 0

    def drive(self, current, action):
        """One control step of the driver: (its two targets in [-1, 1]) -> the next two."""
        c, s = float(current[0]), float(np.sign(np.asarray(action, float).reshape(-1)[0]))
        self.cmd = s
        if s < 0:
            n = c + float(np.clip(self.goal - c, -SPEED, SPEED))
        else:
            n = float(np.clip(c - SPEED * s, -1.0, 1.0))
            self.closes += s > 0
            self.bad = 0                                                # commanded closed: a new count starts with the next opening
        self.held = self.held + 1 if s < 0 and abs(n - self.goal) < 1e-9 else 0
        return np.array([n, -n])

    def view(self, f, how):
        """The finger reading shown to the controller, never above 40 mm.
          true    unchanged
          offset  shifted so that w reads 40 mm: the scripted controllers' fixed thresholds become thresholds relative to w
                  ("closing" is f < w - 3 mm), with no other distortion
          open    for the learned skill: 40 mm at the held width, the true value more than 5 mm inside it, continuous between"""
        f = float(f)
        if how == "true":
            return f
        t = 1.0 if how == "offset" else float(np.clip((f - (self.w - MASK_PLATEAU_M - MASK_RAMP_M)) / MASK_RAMP_M, 0.0, 1.0))
        return min(FULL_M, f + t * (FULL_M - self.w))

    def fault(self, f):
        """Tracking check after a step; f = both true finger readings. A reason to stop, or None."""
        if self.held <= A["settle_steps"]:                               # fingers still travelling, or commanded closed (a single stray close command restarts this wait; contact is checked on every step regardless)
            return None
        lo, hi = min(f), max(f)
        self.bad = self.bad + 1 if (self.w - lo > A["track_m"] or hi - self.w > A["track_m"]) else 0
        if self.bad < A["bad_steps"]:
            return None
        return "contract: unintended closure or blocked finger" if self.w - lo > A["track_m"] else "contract: opened beyond the commanded width"


def _signed(raw, f):
    return np.array([math.copysign(x, r) for x, r in zip(f, raw)])


@contextlib.contextmanager
def aperture(sim, w, view="open"):
    """Opening limit `w` for one object's grasp and placement. Changes exist only as attributes of THIS simulator and
    gripper object, and are removed on exit: `gripper.format_action` (the limiter), `sim.monitor` (adds the tracking
    check), `sim.observe` and `sim.begin_place` (the finger reading shown to the controller, and the one the scripted
    placement compares it with), `sim.run_place` (ends at w - 3 mm instead of 37 mm). Yields the log. Entering while an aperture is active, or with something in the hand, is refused."""
    grip = live_gripper(sim)
    names = ((grip, "format_action"), (sim, "monitor"), (sim, "observe"), (sim, "begin_place"), (sim, "run_place"))
    if any(getattr(o, "_att4_aperture", False) for o, _ in names) or sim.grasping():
        raise RuntimeError("an aperture is already active, or the hand is not empty")
    if view not in ("open", "offset", "true"):
        raise ValueError(view)
    lim = Limiter(w)
    log = {"w_m": lim.w, "view": view, "stop": None, "contact_before_close": False, "first_close_pos_err_m": None, "readings_m": []}
    held = [(o, n, vars(o).get(n)) for o, n in names]                   # an instance attribute already there (a recorder's tap) is put back
    monitor0, observe0, begin0 = sim.monitor, sim.observe, sim.begin_place

    def format_action(action):
        grip.current_action = lim.drive(grip.current_action, action)
        return grip.current_action

    def monitor(grasped):
        stop, f = monitor0(grasped), fingers(sim)
        log["readings_m"].append(round(float(np.mean(f)), 5))
        if lim.closes == 1 and log["first_close_pos_err_m"] is None and sim.subgoal["skill"] == "reach_to_grasp":
            log["first_close_pos_err_m"] = float(np.linalg.norm(np.asarray(sim.goal_world[0]) - sim.eef()[0]))
        if not lim.closes and sim.env.check_contact(sim.robot_geoms, sim.ogeoms[sim.obj]):
            log["contact_before_close"] = True                          # evaluation only
        x = lim.fault(f)
        MARKS["stop"] = x
        if x and not stop:
            stop = x
        log["stop"] = log["stop"] or stop
        return stop

    def observe(*a, **kw):
        obs = observe0(*a, **kw)
        raw = np.asarray(obs["finger_qpos"], float)
        shown = _signed(raw, [lim.view(abs(v), view) for v in raw])
        obs["finger_qpos"] = shown
        st = np.array(obs["state"], copy=True)
        st[STATE_FINGERS] = shown.astype(st.dtype)
        obs["state"] = st
        return obs

    def begin_place(*a, **kw):
        out = begin0(*a, **kw)
        sim.finger0 = lim.view(sim.finger0, view)                       # the scripted placement opens when the SHOWN reading exceeds this one by 2 mm
        return out
    try:
        grip.format_action, sim.monitor = format_action, monitor
        if view != "true":
            sim.observe, sim.begin_place = observe, begin_place
        sim.run_place = lambda controller, record=False: run_place(sim, controller, record, open_ready_m=lim.w - K.FINGER_CLOSING_MARGIN_M)
        for o in {id(o): o for o, _ in names}.values():
            o._att4_aperture = True
        MARKS["w"] = lim.w
        yield log
    finally:
        MARKS["w"] = None
        for o, n, v in held:
            vars(o).pop(n, None)
            if v is not None:
                setattr(o, n, v)
        for o in {id(o): o for o, _ in names}.values():
            vars(o).pop("_att4_aperture", None)


STATE_FINGERS = slice(21, 23)                                           # v2_dataset.base_frame_state: 7 + 7 + 3 + 4, then the two fingers (pinned by test)


def hold_action(up_m=0.0, base0=None):
    if not up_m:
        return K.track_action(np.zeros(3), np.zeros(3), -1.0)
    eb, _ = K.to_base(np.array([base0[0], base0[1], up_m]), np.eye(3), base0)
    return K.track_action(eb, np.zeros(3), -1.0)


def clear_height(sim):
    """Grip-point height at which the lowest point of the fingers, at the hand's present tilt, is 10 mm above the tallest object."""
    R = np.asarray(sim.eef()[1], float)
    return sim.table_z + TALLEST_M + 0.010 + float(np.abs(R[2]) @ np.array(TIP_EXTENT_M))


def preshape(sim, log):
    """Inside `aperture`, before a grasp: arm still, bring the fingers to w (always inward from the open hand, so no
    new space is swept) and check they stay. Returns (steps, stop or None)."""
    ok = 0
    for k in range(A["preshape_steps"]):
        sim.step(hold_action())
        stop = sim.monitor(False) or touching(sim)
        if stop:
            return k + 1, stop
        ok = ok + 1 if max(abs(f - log["w_m"]) for f in fingers(sim)) <= A["preshape_tol_m"] else 0
        if ok >= A["preshape_ok"]:
            return k + 1, None
    return A["preshape_steps"], "contract: the opening was not reached"


def reopen(sim, w):
    """After a finished move: rise with the opening still limited to w until the fingers are clear of every object's
    height, then open fully. Returns (steps, stop or None)."""
    n = 0

    def go(up):
        sim.step(hold_action(up, sim.base0))
        return sim.monitor(False) or touching(sim)
    with aperture(sim, w, view="true"):
        while sim.eef()[0][2] < clear_height(sim):
            if n >= A["reopen_steps"]:
                return n, "contract: the hand did not reach the clear height"
            n, stop = n + 1, go(0.03)
            if stop:
                return n, stop
    while min(fingers(sim)) < OPEN_READY_M:
        if n >= A["reopen_steps"]:
            return n, "contract: the hand did not reopen"
        n, stop = n + 1, go(0.0)
        if stop:
            return n, stop
    return n, None


def move_at(sim, w, raw, m, i, est, tgt, cid, *a, view="open", **kw):
    """One pick-and-place through the deployed executor `raw` with opening w (None: the deployed full opening, and then
    exactly the deployed call). Pre-shaping and reopening steps are added to the move's own steps (task horizon)."""
    if w is None:
        return raw(sim, m, i, est, tgt, cid, *a, **kw)
    sim.activate(m.objs[i])                                             # the monitor's references are the scene as it stands, as in the deployed move
    with aperture(sim, w, view=view) as log:
        MARKS["phase"] = "preshape"
        n, stop = preshape(sim, log)
        MARKS["phase"] = None
        if stop:
            mv = {"object": int(i), "name": m.objs[i], "candidate": cid, "skill_a": None, "steps": 0, "complete": False, "grasped": False, "stop": stop, "xy_err_m": None}
        else:
            mv = raw(sim, m, i, est, tgt, cid, *a, **kw)
    k = 0
    if not mv["stop"]:
        if sim.grasping():
            mv["stop"] = "contract: the object is still held after the move"
        else:
            sim.cube0 = sim.cube()[0]                                   # the object now rests at its new place: the monitor's "disturbed" reference moves with it (others0 is kept)
            MARKS["phase"] = "reopen"
            k, mv["stop"] = reopen(sim, w)
            MARKS["phase"] = None
    log["stop"] = log["stop"] or mv["stop"]
    if (mv["stop"] or "").startswith("contract"):
        MARKS["stop"] = mv["stop"]
    mv["steps"] += n + k
    if mv["stop"]:
        mv["complete"] = False
    mv["aperture"] = {**{x: v for x, v in log.items() if x != "readings_m"}, "preshape_steps": n, "reopen_steps": k,
                      "reading_min_m": min(log["readings_m"], default=None), "reading_max_m": max(log["readings_m"], default=None)}
    return mv


def run_place(self, controller, record=False, open_ready_m=OPEN_READY_M):
    """v2_f035_worker.SimB.run_place, line for line, except (marked `# ATT4`; tests compare the two): the finger reading
    that counts as "released and open", and the monitor and the any-object contact check also run during the final ten still steps, and end them."""
    import v2_f035_skill as K35
    from v2_f035_worker import _yaw
    # >>> verbatim: v2_f035_worker.run_place
    d = {"radius_m": self.dest["radius_m"], "lifted": False, "reached_region_grasped": False, "grasp_lost": False, "released": False, "release_height_m": None, "release_xy_err_m": None, "release_step": None}
    rows, labels, stop, done, lost, min_err = [], [], None, False, 0, np.inf
    dest = np.asarray(self.dest["xy"])
    for t in range(K35.MAX_STEPS_B):
        obs = self.observe(images=record or getattr(controller, "needs_images", False))
        a, lab = controller(obs, t)
        if record:
            rows.append({"state": obs["state"], "goal": obs["goal"], "action": a.astype(np.float32), "sim_time": obs["sim_time"], "images": obs["images"], "label": lab, "cube_pos": self.cube()[0], "grasping": self.grasping()})
        labels.append(lab)
        self.step(a)
        g, pc = self.grasping(), self.cube()[0]
        clear, err = float(pc[2] - self.rest_z), float(np.linalg.norm(pc[:2] - dest))
        min_err = min(min_err, err)
        if not d["released"]:
            d["lifted"] |= bool(g and clear >= K35.LIFT_MIN_M)
            d["reached_region_grasped"] |= bool(g and err <= d["radius_m"])
            lost = lost + 1 if (a[6] > 0 and not g) else 0
            d["grasp_lost"] |= lost >= 3
            if a[6] < 0 and not g:
                d.update({"released": True, "release_height_m": clear, "release_xy_err_m": err, "release_step": t})
        stop = self.monitor(True)
        if stop:
            break
        if d["released"] and float(np.abs(self.env.sim.data.qpos[self.fadr]).mean()) >= open_ready_m and self.eef()[0][2] - self.goal_world_b[0][2] >= K35.RETREAT_DONE_M:  # ATT4
            done = True
            break
    p_before = self.cube()[0]
    if d["released"] and not stop:
        for _ in range(K35.STABLE_HOLD_STEPS):
            self.step(K.track_action(np.zeros(3), np.zeros(3), -1.0))
            stop = self.monitor(True) or touching(self)  # ATT4
            if stop:  # ATT4
                break  # ATT4
    pc, Rc = self.cube()
    d.update({"stop": stop, "steps": t + 1, "timeout": bool(not done and not stop), "hand_clear": bool(done and not self.env.check_contact(self.robot_geoms, self.env.cube.contact_geoms)),
              "final_xy_err_m": float(np.linalg.norm(pc[:2] - dest)), "final_yaw_err_rad": float(abs((_yaw(Rc) - self.yaw_goal + np.pi) % (2 * np.pi) - np.pi)), "final_height_err_m": float(abs(pc[2] - self.rest_z)),
              "upright": bool(Rc[2, 2] >= K35.UPRIGHT_MIN), "post_release_move_m": float(np.linalg.norm(pc - p_before)), "min_xy_err_m": float(min_err), "labels": {l: labels.count(l) for l in dict.fromkeys(labels)}})
    d.update(K35.place_outcome(d))
    res = K35.SkillResult(d["success"], self.world_state(), d["reason"], {k: v for k, v in d.items() if k not in ("success", "reason")})
    return {"success": res.success, "reason": res.failure_reason, "final_state": res.final_state, **res.metrics}, rows
    # <<< verbatim
