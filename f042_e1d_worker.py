#!/usr/bin/env python3
"""F042 E1d: stop-and-hold and descent-schedule investigation (evaluation-only, uncommitted; the registered env is NEVER stepped).

  python f042_e1d_worker.py        JSON-lines protocol: init {seed}, replay, hold, descent, hold_schedule, close     (robocasa env, Python 3.11)

Imports the UNCHANGED E1c worker (and through it E1b, E1a, E0d, E0c v3). There is no run operation.

Controller-level dynamic simulation on a scratch MjData copy (a full copy of the reset MjData; mj_step1 / torques / mj_step2,
25 substeps per policy step, as robosuite does with lite_physics). The arm torque law is a re-implementation of the
robosuite delta OSC as configured for this robot, read from the installed source:
    goal (policy step only, goal_update_mode "achieved"):  p_goal = p_site + delta,  R_goal = exp(drot) R_site
    every substep:  F = kp (p_goal - p) - kd v ;  T = kp ori_err(R_goal, R) - kd w
                    tau = J^T [Lambda_pos F ; Lambda_ori T] (uncoupled) + qfrc_bias + N^T M (10 (q_init - q) - 2 sqrt(10) qd)
                    tau clipped to the actuator limits
All parameters (gains, limits, indices, sites, initial_joint) are read from the live controller object, not assumed.
Non-arm robot joints (base, torso, fingers) are held at their reset values in the scratch copy (measured base drift in
E1a/E1c: < 0.1 mm). The simulation is accepted as evidence only through `replay`: the recorded E1a and E1c action
sequences are replayed open-loop from the reset state and compared with the recorded joint and hand trajectories.
"""
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f042_e1c_worker", ROOT / "f042_e1c_worker.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)
B, M, G, E1 = C.B, C.M, C.G, C.E1
axis_angle = G.axis_angle

E1D = {"traces": {"e1a": "traces/f042_e1a_v1/e1a_seed_18.json", "e1c": "traces/f042_e1c_v1/e1c_seed_18.json"},
       "nullspace_kp": 10.0, "hold_steps": 60,
       "hold_scenarios": [["e1c", 228, "E1c stop (end of fast descent)"], ["e1c", 224, "E1c, first step over the tracking threshold"], ["e1c", 215, "E1c fast descent, z 0.854"],
                          ["e1c", 190, "E1c fast descent above the counter, z 0.937"], ["e1a", 320, "E1a slow descent, z 0.858"], ["e1a", 60, "E1a lateral at the free cap"]],
       "hold_variants": ["zero", "zero_no_nullspace", "latch", "latch_servo"],
       "settle_speed_m": 1e-4, "settle_joint_rad": 2e-3,
       "descent_candidates": {"slow_only": None, "e1c_4cm_above_grasp": 0.04, "z0.94": 0.94, "z0.92": 0.92, "z0.90": 0.90},
       "recommended": {"descent_transition_z": 0.92, "lift_two_speed": True},
       "schedule_hold_points": [["descend_fast", "last"], ["descend", "first+8"], ["descend", "z0.86"], ["descend", "z0.83"], ["lift_off", "mid"], ["reorient", "mid"],
                                ["slide", "mid"], ["lift", "mid"], ["lift_fast", "mid"], ["lift_fast", "last"]],
       "grasp_hold_steps": E1["close_steps"] + E1["verify_steps"], "lift_slow_zone_m": B.E1B["slow_zone_m"]}


def ori_err(Rd, Rc):  # robosuite.utils.control_utils.orientation_error
    return 0.5 * (np.cross(Rc[:, 0], Rd[:, 0]) + np.cross(Rc[:, 1], Rd[:, 1]) + np.cross(Rc[:, 2], Rd[:, 2]))


class Dyn:
    """Scratch dynamic simulation of the arm under the delta OSC."""

    def __init__(self, g):
        import mujoco
        self.g, self.m = g, g.m
        m, env = g.m, g.env
        r = env.robots[0]
        cc = r.composite_controller.part_controllers["right"]
        self.cc = cc
        self.qi, self.vi = np.array(cc.qpos_index), np.array(cc.qvel_index)
        self.site = m.site(cc.ref_name).id if isinstance(cc.ref_name, str) else None
        self.kp, self.kd = np.array(cc.kp, float), np.array(cc.kd, float)
        self.q0 = np.array(cc.initial_joint, float)
        self.amin, self.amax = np.array(cc.actuator_min, float), np.array(cc.actuator_max, float)
        self.act = np.array(r._ref_arm_joint_actuator_indexes if hasattr(r, "_ref_arm_joint_actuator_indexes") else r._ref_joint_actuator_indexes)
        self.nsub = int(round(env.control_timestep / env.model_timestep))
        self.out_max = np.array(cc.output_max, float)
        rob = [j for j in range(m.njnt) if m.joint(j).name.startswith(("robot0", "gripper0", "mobilebase0"))]
        arm = set(int(x) for x in self.vi)
        self.hold_q, self.hold_v = [], []
        for j in rob:
            va, qa = int(m.jnt_dofadr[j]), int(m.jnt_qposadr[j])
            if va not in arm:
                self.hold_q.append(qa)
                self.hold_v.append(va)
        self.info = {"ref_site": cc.ref_name, "grip_site_matches_executor": self.site == g.site, "uncoupling": bool(cc.uncoupling), "lite_physics": bool(getattr(env, "lite_physics", False)),
                     "substeps": self.nsub, "model_timestep": float(env.model_timestep), "kp": self.kp.tolist(), "kd": self.kd.tolist(), "initial_joint": self.q0.tolist(),
                     "actuator_min": self.amin.tolist(), "actuator_max": self.amax.tolist(), "arm_actuators": self.act.tolist(), "goal_update_mode": cc._goal_update_mode,
                     "interpolator_pos": cc.interpolator_pos is not None, "interpolator_ori": cc.interpolator_ori is not None, "input_type": cc.input_type,
                     "held_joints": [m.joint(j).name for j in rob if int(m.jnt_dofadr[j]) not in arm], "env_timestep": int(env.timestep),
                     "torque_gear": m.actuator_gear[self.act, 0].tolist(), "actuator_ctrlrange": m.actuator_ctrlrange[self.act].tolist()}
        self.reset()

    def reset(self):
        import copy
        self.d = copy.copy(self.g.d)   # full state copy (MjData.__copy__); the live data is not modified
        self.hq, self.t = self.d.qpos[self.hold_q].copy(), 0
        self.sat, self.null_on = 0, True

    def snapshot(self):
        import mujoco
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        st = np.zeros(mujoco.mj_stateSize(self.m, spec))
        mujoco.mj_getState(self.m, self.d, st, spec)
        return st, self.t, self.d.qpos.copy()

    def restore(self, snap):
        import mujoco
        mujoco.mj_setState(self.m, self.d, snap[0], mujoco.mjtState.mjSTATE_INTEGRATION)   # same MjData object: references stay valid
        mujoco.mj_forward(self.m, self.d)
        self.t, self.null_on = snap[1], True

    def step(self, dpos, drot):
        """One policy step: world-frame deltas (the executor's dpos/drot before scaling), clipped like Gate.act."""
        import mujoco
        from scipy.spatial.transform import Rotation
        m, d = self.m, self.d
        Rb = d.xmat[self.g.base_bid].reshape(3, 3)
        dp = Rb @ (np.clip(Rb.T @ np.asarray(dpos) / self.out_max[0], -1, 1) * self.out_max[0])
        dr = Rb @ (np.clip(Rb.T @ np.asarray(drot) / self.out_max[3], -1, 1) * self.out_max[3])
        jp, jr, Mf = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((m.nv, m.nv))
        n = len(self.vi)
        for i in range(self.nsub):
            mujoco.mj_step1(m, d)
            p, R = d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()
            if i == 0:
                self.goal_p, self.goal_R = p + dp, Rotation.from_rotvec(dr).as_matrix() @ R
            mujoco.mj_jacSite(m, d, jp, jr, self.site)
            Jp, Jr = jp[:, self.vi], jr[:, self.vi]
            J = np.vstack([Jp, Jr])
            qd = d.qvel[self.vi]
            v, w = jp @ d.qvel, jr @ d.qvel
            mujoco.mj_fullM(m, Mf, d.qM)
            Mm = Mf[np.ix_(self.vi, self.vi)]
            Mi = np.linalg.inv(Mm)
            lam_full = np.linalg.pinv(J @ Mi @ J.T)
            lam_p, lam_o = np.linalg.pinv(Jp @ Mi @ Jp.T), np.linalg.pinv(Jr @ Mi @ Jr.T)
            F = self.kp[:3] * (self.goal_p - p) - self.kd[:3] * v
            Tq = self.kp[3:] * ori_err(self.goal_R, R) - self.kd[3:] * w
            wrench = np.concatenate([lam_p @ F, lam_o @ Tq]) if self.info["uncoupling"] else lam_full @ np.concatenate([F, Tq])
            N = np.eye(n) - Mi @ J.T @ lam_full @ J
            kpn = E1D["nullspace_kp"]
            tau = J.T @ wrench + d.qfrc_bias[self.vi]
            if self.null_on:
                tau = tau + N.T @ (Mm @ (kpn * (self.q0 - d.qpos[self.qi]) - 2 * np.sqrt(kpn) * qd))
            tc = np.clip(tau, self.amin, self.amax)
            self.sat += int(np.any(tc != tau))
            d.ctrl[self.act] = tc
            mujoco.mj_step2(m, d)
            d.qpos[self.hold_q], d.qvel[self.hold_v] = self.hq, 0.0
        mujoco.mj_forward(m, d)
        self.t += 1


class E1d(C.E1c):
    def replay(self):
        """Open-loop replay of the recorded action sequences; comparison with the recorded telemetry."""
        dyn = Dyn(self)
        out = {"controller": dyn.info}
        for name, path in E1D["traces"].items():
            T = json.loads((ROOT / path).read_text())["physical"]["trace"]
            dyn.reset()
            eq, ee, er, rows = [], [], [], []
            for t in T:
                dyn.step(t["action_dpos"], t["action_drot"])
                q, e = dyn.d.qpos[self.qadr], dyn.d.site_xpos[self.site]
                eq.append(float(np.max(np.abs(q - np.array(t["q"])))))
                ee.append(float(np.linalg.norm(e - np.array(t["eef"]))))
                Rr = self.eef_R(dyn.d)
                er.append(float(np.linalg.norm(axis_angle(Rr @ _R(t["eef_quat"]).T))))
                rows.append({"k": t["k"], "phase": t["phase"], "eef_sim": M._l(e), "eef_rec": t["eef"], "q_sim": M._l(q), "q_rec": t["q"]})
            ph = np.array([t["phase"] for t in T])
            H = np.where(ph == "stopped_hold")[0]
            k0 = H[0] - 1
            out[name] = {"steps": len(T), "max_q_err_rad": max(eq), "max_eef_err_m": max(ee), "max_rot_err_rad": max(er),
                         "final_q_err_rad": eq[-1], "final_eef_err_m": ee[-1], "torque_saturated_substeps": dyn.sat,
                         "err_by_phase": {p: {"max_q_err_rad": max(eq[i] for i in np.where(ph == p)[0]), "max_eef_err_m": max(ee[i] for i in np.where(ph == p)[0])} for p in dict.fromkeys(ph)},
                         "stopped_hold_drift_recorded_m": float(np.linalg.norm(np.subtract(T[H[-1]]["eef"], T[k0]["eef"]))),
                         "stopped_hold_drift_simulated_m": float(np.linalg.norm(np.subtract(rows[H[-1]]["eef_sim"], rows[k0]["eef_sim"]))),
                         "hold_rows": [rows[i] for i in range(k0, H[-1] + 1)]}
        out["env_timestep"] = int(self.env.timestep)
        return out


# --------------------------------------------------------------------------------------------- hold tests and descent schedules
def _hold(self):
    """Stop-and-hold variants from recorded stop states (scratch dynamic simulation)."""
    dyn = Dyn(self)
    out = {"scenarios": {}, "variants": {"zero": "E1c behaviour: zero delta every step (goal re-latched to the measured pose each step)",
                                         "zero_no_nullspace": "diagnostic only: zero delta with the null-space posture torque removed",
                                         "latch": "pose measured at the stop is latched; every step commands delta = latched pose - measured pose (full gain, controller clipping only)",
                                         "latch_servo": "latched pose with the executor's existing hold(): 0.8 gain, 4 mm / 0.03 rad per-step cap"}}
    traces = {n: json.loads((ROOT / p).read_text())["physical"]["trace"] for n, p in E1D["traces"].items()}
    for name, k, label in E1D["hold_scenarios"]:
        dyn.reset()
        for t in traces[name][: k + 1]:
            dyn.step(t["action_dpos"], t["action_drot"])
        snap = dyn.snapshot()
        pL, RL = dyn.d.site_xpos[self.site].copy(), self.eef_R(dyn.d)
        v0 = float(np.linalg.norm(pL - _prev_eef(dyn, self, traces[name], k)))
        sc = {"label": label, "trace": name, "k": k, "latched_eef": M._l(pL), "hand_speed_at_stop_m_per_step": v0, "variants": {}}
        for var in E1D["hold_variants"]:
            dyn.restore(snap)
            dyn.null_on = var != "zero_no_nullspace"
            rows, qprev, pprev = [], dyn.d.qpos[self.qadr].copy(), pL.copy()
            for i in range(E1D["hold_steps"]):
                p, R = dyn.d.site_xpos[self.site], self.eef_R(dyn.d)
                if var == "latch":
                    dp, dr = pL - p, axis_angle(RL @ R.T)
                elif var == "latch_servo":
                    dp = 0.8 * (pL - p)
                    if np.linalg.norm(dp) > E1["near_max_step_m"]:
                        dp = dp / np.linalg.norm(dp) * E1["near_max_step_m"]
                    dr = np.clip(0.5 * axis_angle(RL @ R.T), -E1["near_max_rot_rad"], E1["near_max_rot_rad"])
                else:
                    dp, dr = np.zeros(3), np.zeros(3)
                dyn.step(dp, dr)
                p, q = dyn.d.site_xpos[self.site].copy(), dyn.d.qpos[self.qadr].copy()
                ac, ap = self.arm_clear(dyn.d)
                rows.append({"i": i + 1, "disp_m": float(np.linalg.norm(p - pL)), "rot_rad": float(np.linalg.norm(axis_angle(RL @ self.eef_R(dyn.d).T))),
                             "hand_step_m": float(np.linalg.norm(p - pprev)), "joint_step_rad": float(np.max(np.abs(q - qprev))),
                             "arm_clear_m": ac, "arm_pair": ap, "joint_margin_rad": float(np.min(np.minimum(q - self.rng[:, 0], self.rng[:, 1] - q))),
                             "contact": self.bad_contact(dyn.d, False, False)})
                qprev, pprev = q, p
            D = np.array([r["disp_m"] for r in rows])
            hs, js = np.array([r["hand_step_m"] for r in rows]), np.array([r["joint_step_rad"] for r in rows])
            last = lambda a, thr: int(np.max(np.where(a > thr)[0]) + 2) if np.any(a > thr) else 1
            sc["variants"][var] = {"max_disp_m": float(D.max()), "step_of_max": int(D.argmax() + 1), "disp_after_10_steps_m": float(D[9]), "final_disp_m": float(D[-1]),
                                   "max_rot_rad": max(r["rot_rad"] for r in rows), "final_rot_rad": rows[-1]["rot_rad"],
                                   "hand_settled_from_step": last(hs, E1D["settle_speed_m"]), "joints_settled_from_step": last(js, E1D["settle_joint_rad"]),
                                   "hand_still_moving_at_end": bool(hs[-1] > E1D["settle_speed_m"]), "joints_still_moving_at_end": bool(js[-1] > E1D["settle_joint_rad"]),
                                   "max_joint_step_rad": float(js.max()), "total_joint_excursion_rad": float(np.max(np.abs(dyn.d.qpos[self.qadr] - snap[2][self.qadr]))),
                                   "min_arm_clear_m": min(r["arm_clear_m"] for r in rows), "arm_pair": min(rows, key=lambda r: r["arm_clear_m"])["arm_pair"],
                                   "min_joint_margin_rad": min(r["joint_margin_rad"] for r in rows), "contacts": sorted({r["contact"] for r in rows if r["contact"]}),
                                   "torque_saturated": dyn.sat, "disp_series_mm": [round(x * 1e3, 2) for x in D[[0, 1, 2, 4, 9, 19, 39, 59]]]}
        out["scenarios"][f"{name}_k{k}"] = sc
    out["env_timestep"] = int(self.env.timestep)
    return out


def _prev_eef(dyn, g, T, k):
    return np.array(T[k - 1]["eef"]) if k > 0 else dyn.d.site_xpos[g.site]


def _descent(self):
    """Closed-loop executor (the E1a/E1b tracker and monitors) on the scratch dynamic simulation: approach + descent for each
    transition candidate, then a free-space rehearsal of the remaining phases WITHOUT the cup (the cup is parked away; no
    grasp, retention or carried-cup effect is simulated), with the final lift slow and two-speed."""
    self.P = P = self.plan()
    zg = float(P["segs"]["descend"][0][2])
    dyn = Dyn(self)
    out = {"grasp_site_z": zg, "candidates": {}, "note": "arm-only rehearsal: cup parked; holds replace close/verify (same step counts)"}

    def begin():
        dyn.reset()
        self.dyn, self.dry, self.inject, self.park, self.x = dyn, True, None, False, dyn.d
        self.trace, self.cps, self.phases = [], [], []
        self.over = {"te": 0, "rot": 0, "pads": 0}
        self.rel0, self.dry_rel, self.cupR_grasp = None, None, None
        b = self.obj_bid["obj"]
        self.cup0, self.cup_low0, self.base0, self.t = dyn.d.xpos[b].copy(), float(self.verts(dyn.d)[:, 2].min()), dyn.d.xpos[self.base_bid].copy(), 0

    def stats(tr):
        ph = {}
        for i, r in enumerate(tr):
            s = ph.setdefault(r["phase"], {"steps": 0, "max_te_mm": 0.0, "max_rot_err_rad": 0.0, "max_joint_step_rad": 0.0, "max_hand_step_mm": 0.0,
                                           "min_arm_clear_m": 9.0, "min_joint_margin_rad": 9.0, "z_range": [r["eef"][2], r["eef"][2]]})
            s["steps"] += 1
            s["max_te_mm"], s["max_rot_err_rad"] = max(s["max_te_mm"], r["te_m"] * 1e3), max(s["max_rot_err_rad"], r["rot_err_rad"])
            if i:
                s["max_joint_step_rad"] = max(s["max_joint_step_rad"], float(np.max(np.abs(np.subtract(r["q"], tr[i - 1]["q"])))))
                s["max_hand_step_mm"] = max(s["max_hand_step_mm"], float(np.linalg.norm(np.subtract(r["eef"], tr[i - 1]["eef"]))) * 1e3)
            s["min_arm_clear_m"], s["min_joint_margin_rad"] = min(s["min_arm_clear_m"], r["arm_clear_m"]), min(s["min_joint_margin_rad"], min(r["joint_margins"]))
            s["z_range"][1] = r["eef"][2]
        return ph

    def run(fn):
        try:
            fn()
            return None
        except M.Stop as st:
            last = self.trace[-1]
            return {"reason": str(st), "phase": last["phase"], "k": last["k"], "eef": last["eef"], "te_m": last["te_m"]}

    for label, z in E1D["descent_candidates"].items():
        begin()
        self.fast = () if z is None else ("descend",)
        self.desc_zone = None if z is None else (z if z < 0.5 else z - zg)
        t0 = time.time()

        def approach():
            for name in M.FREE + ("descend",):
                self.track(name, *P["segs"][name], -1.0)
            self.hold("grasp_hold", *P["segs"]["descend"], -1.0, E1D["grasp_hold_steps"])
        stop = run(approach)
        tr = list(self.trace)
        ph = stats(tr)
        dsc = [r for r in tr if r["phase"] in ("descend", "descend_fast")]
        c = {"transition_site_z": None if z is None else (zg + self.desc_zone), "slow_zone_above_grasp_m": self.desc_zone, "stop": stop, "phase_stats": ph,
             "steps_to_grasp_checkpoint": len(tr), "descend_steps": len(dsc),
             "descend_max_te_mm": max((r["te_m"] for r in dsc), default=0) * 1e3, "descend_max_rot_err_rad": max((r["rot_err_rad"] for r in dsc), default=0),
             "descend_max_joint_step_rad": max((s["max_joint_step_rad"] for k, s in ph.items() if k.startswith("descend")), default=None),
             "descend_min_arm_clear_m": min((r["arm_clear_m"] for r in dsc), default=None), "descend_min_joint_margin_rad": min((min(r["joint_margins"]) for r in dsc), default=None),
             "te_by_band_mm": {f"{hi:.2f}-{hi - 0.04:.2f}": round(max((r["te_m"] for r in dsc if hi - 0.04 < r["eef"][2] <= hi), default=0) * 1e3, 2) for hi in (1.02, 0.98, 0.94, 0.90, 0.86, 0.82)},
             "joint_step_by_band_rad": {f"{hi:.2f}-{hi - 0.04:.2f}": round(max((float(np.max(np.abs(np.subtract(tr[r["k"]]["q"], tr[r["k"] - 1]["q"])))) for r in dsc if hi - 0.04 < r["eef"][2] <= hi), default=0), 4)
                                        for hi in (1.02, 0.98, 0.94, 0.90, 0.86, 0.82)},
             "final_pos_err_mm": tr[-1]["pos_err_m"] * 1e3, "post_grasp": {}, "wall_s": None}
        if stop is None:
            snap, n0 = dyn.snapshot(), len(tr)
            for lv, fast_lift in (("lift_slow", False), ("lift_two_speed", True)):
                dyn.restore(snap)
                self.trace, self.phases, self.over, self.t = [], [], {"te": 0, "rot": 0, "pads": 0}, n0
                self.fast = ("descend", "lift") if fast_lift else ("descend",)
                self.park = True

                def post():
                    for seg, cp in M.CHECKPOINTS:
                        p, R = P["segs"][seg]
                        self.track(seg, p, R, -1.0)
                        self.hold("cp_" + cp, p, R, -1.0, E1["checkpoint_hold_steps"])
                st2 = run(post)
                tr2 = list(self.trace)
                c["post_grasp"][lv] = {"stop": st2, "steps": len(tr2), "total_steps": n0 + len(tr2), "reserve_to_750": E1["horizon_steps"] - n0 - len(tr2), "phase_stats": stats(tr2),
                                       "max_te_mm": max((r["te_m"] for r in tr2), default=0) * 1e3, "min_arm_clear_m": min((r["arm_clear_m"] for r in tr2), default=None),
                                       "min_joint_margin_rad": min((min(r["joint_margins"]) for r in tr2), default=None),
                                       "max_joint_step_rad": max((s["max_joint_step_rad"] for s in stats(tr2).values()), default=None),
                                       "final_pos_err_mm": tr2[-1]["pos_err_m"] * 1e3 if tr2 else None}
                self.park = False
        c["wall_s"] = round(time.time() - t0, 1)
        out["candidates"][label] = c
    self.dyn = None
    out["env_timestep"] = int(self.env.timestep)
    return out


def _hold_schedule(self):
    """Latched hold (and the zero-command behaviour, for contrast) from states along the recommended schedule, closed loop."""
    self.P = P = self.plan()
    zg = float(P["segs"]["descend"][0][2])
    dyn = Dyn(self)
    dyn.reset()
    self.dyn, self.dry, self.inject, self.park, self.x = dyn, True, None, False, dyn.d
    self.trace, self.cps, self.phases, self.over = [], [], [], {"te": 0, "rot": 0, "pads": 0}
    self.rel0, self.dry_rel, self.cupR_grasp = None, None, None
    b = self.obj_bid["obj"]
    self.cup0, self.cup_low0, self.base0, self.t = dyn.d.xpos[b].copy(), float(self.verts(dyn.d)[:, 2].min()), dyn.d.xpos[self.base_bid].copy(), 0
    self.fast = ("descend", "lift") if E1D["recommended"]["lift_two_speed"] else ("descend",)
    self.desc_zone = E1D["recommended"]["descent_transition_z"] - zg
    self.snaps = []
    stop = None
    try:
        for name in M.FREE + ("descend",):
            self.track(name, *P["segs"][name], -1.0)
        self.hold("grasp_hold", *P["segs"]["descend"], -1.0, E1D["grasp_hold_steps"])
        self.park = True
        for seg, cp in M.CHECKPOINTS:
            self.track(seg, *P["segs"][seg], -1.0)
            self.hold("cp_" + cp, *P["segs"][seg], -1.0, E1["checkpoint_hold_steps"])
    except M.Stop as st:
        stop = str(st)
    tr, snaps = list(self.trace), self.snaps
    self.snaps = None
    out = {"schedule": E1D["recommended"], "schedule_stop": stop, "schedule_steps": len(tr), "points": {}}
    for ph, sel in E1D["schedule_hold_points"]:
        idx = [i for i, r in enumerate(tr) if r["phase"] == ph]
        if not idx:
            continue
        if sel == "last":
            i = idx[-1]
        elif sel == "mid":
            i = idx[len(idx) // 2]
        elif sel.startswith("first+"):
            i = idx[min(int(sel[6:]), len(idx) - 1)]
        else:
            i = min(idx, key=lambda j: abs(tr[j]["eef"][2] - float(sel[1:])))
        parked = snaps[i][3]
        res = {"k": i, "phase": ph, "eef": tr[i]["eef"], "hand_speed_m_per_step": float(np.linalg.norm(np.subtract(tr[i]["eef"], tr[i - 1]["eef"]))), "variants": {}}
        for var in ("latch", "zero"):
            dyn.restore(snaps[i])
            self.park = parked
            pL, RL = dyn.d.site_xpos[self.site].copy(), self.eef_R(dyn.d)
            D, cl, mg, js, hs, ct = [], [], [], [], [], set()
            qp, pp = dyn.d.qpos[self.qadr].copy(), pL.copy()
            for _ in range(E1D["hold_steps"]):
                p, R = dyn.d.site_xpos[self.site], self.eef_R(dyn.d)
                dp, dr = (pL - p, axis_angle(RL @ R.T)) if var == "latch" else (np.zeros(3), np.zeros(3))
                _dyn_step(self, dp, dr, -1.0)
                p, q = dyn.d.site_xpos[self.site].copy(), dyn.d.qpos[self.qadr].copy()
                D.append(float(np.linalg.norm(p - pL)))
                cl.append(self.arm_clear(dyn.d)[0])
                mg.append(float(np.min(np.minimum(q - self.rng[:, 0], self.rng[:, 1] - q))))
                js.append(float(np.max(np.abs(q - qp))))
                hs.append(float(np.linalg.norm(p - pp)))
                c = self.bad_contact(dyn.d, False, False)
                if c and not (parked and c.startswith("robot-cup")):
                    ct.add(c)
                qp, pp = q, p
            D, js, hs = np.array(D), np.array(js), np.array(hs)
            last = lambda a, thr: int(np.max(np.where(a > thr)[0]) + 2) if np.any(a > thr) else 1
            res["variants"][var] = {"max_disp_m": float(D.max()), "step_of_max": int(D.argmax() + 1), "final_disp_m": float(D[-1]), "hand_settled_from_step": last(hs, E1D["settle_speed_m"]),
                                    "joints_settled_from_step": last(js, E1D["settle_joint_rad"]), "min_arm_clear_m": min(cl), "arm_clear_at_stop_m": tr[i]["arm_clear_m"],
                                    "min_joint_margin_rad": min(mg), "contacts": sorted(ct), "disp_series_mm": [round(x * 1e3, 2) for x in D[[0, 1, 2, 4, 9, 19, 39, 59]]]}
        out["points"][f"{ph}:{sel}"] = res
    self.dyn = None
    out["env_timestep"] = int(self.env.timestep)
    return out


def _dyn_step(self, dpos, drot, grip):
    import mujoco
    if getattr(self, "dyn", None) is None:
        return C.E1c._dry_step(self, dpos, drot, grip)
    self.dyn.step(dpos, drot)
    self.x = self.dyn.d
    if self.park:   # cup parked away from the arm for the arm-only rehearsal (scratch data only)
        d = self.dyn.d
        d.qpos[self.ojq:self.ojq + 3], d.qvel[self.m.jnt_dofadr[self.m.joint(self.env.objects["obj"].joints[0]).id]:][:6] = self.cup0 + np.array([0.0, -1.5, 0.5]), 0.0
        mujoco.mj_forward(self.m, d)
    if getattr(self, "snaps", None) is not None:
        self.snaps.append(self.dyn.snapshot() + (self.park,))


def _arm_check(self, r):
    """Arm-only stop rules of the executor (the cup rules need a grasp and are not exercised here)."""
    if getattr(self, "dyn", None) is None:
        return C.E1c.check(self, r)
    ph, ov = r["phase"], self.over
    if r["robot_fixture_contacts"]:
        return f"non-target contact {r['robot_fixture_contacts'][:3]}"
    if r["robot_cup_contacts"] and not self.park:
        return f"robot-cup contact {[c['geom'] for c in r['robot_cup_contacts']][:3]}"
    jm = np.array(r["joint_margins"])
    if jm.min() < E1["joint_margin_stop_rad"]:
        return f"joint margin {jm.min():.4f} rad"
    free = ph in M.FREE
    thr = E1["free_clear_stop_m"] if free else E1["near_clear_stop_m"]
    if r["arm_clear_m"] < thr:
        return f"clearance {r['arm_clear_m']:.4f} m < {thr} ({r['arm_pair']})"
    if not self.park and r["cup_shift_m"] > E1["cup_disturb_stop_m"]:
        return f"cup moved {r['cup_shift_m']:.4f} m"
    te_thr, rot_thr, n = (E1["te_free_stop_m"], E1["rot_free_stop_rad"], E1["free_sustain_steps"]) if free else (E1["te_near_stop_m"], E1["rot_near_stop_rad"], E1["near_sustain_steps"])
    ov["te"] = ov["te"] + 1 if r["te_m"] > te_thr else 0
    ov["rot"] = ov["rot"] + 1 if r["rot_err_rad"] > rot_thr else 0
    if ov["te"] >= n:
        return f"tracking error > {te_thr} m for {n} steps"
    if ov["rot"] >= n:
        return f"orientation error > {rot_thr} rad for {n} steps"
    return None


def _track(self, name, p, R, grip):
    """E1b two-speed tracker with a per-segment slow zone (descent: fixed transition height; lift: E1b's 4 cm)."""
    old = B.E1B["slow_zone_m"]
    try:
        if name == "descend" and getattr(self, "desc_zone", None) is not None:
            B.E1B["slow_zone_m"] = self.desc_zone
        elif name == "lift":
            B.E1B["slow_zone_m"] = E1D["lift_slow_zone_m"]
        return C.E1c.track(self, name, p, R, grip)
    finally:
        B.E1B["slow_zone_m"] = old


E1d.hold_schedule = _hold_schedule
E1d.hold_test, E1d.descent, E1d._dry_step, E1d.check, E1d.track = _hold, _descent, _dyn_step, _arm_check, _track


def _R(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "init":
                assert int(req["seed"]) == E1["seed"]
                g, res = E1d(req["seed"], M.D.E0D["group"]), None
                g.prep()
            elif req["op"] in ("replay", "hold", "descent", "hold_schedule"):
                t0 = time.time()
                res = getattr(g, {"hold": "hold_test"}.get(req["op"], req["op"]))()
                res["wall_s"] = round(time.time() - t0, 1)
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            else:
                raise ValueError(req["op"])
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if g is not None:
        g.env.close()


if __name__ == "__main__":
    main()
