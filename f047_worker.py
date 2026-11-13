#!/usr/bin/env python3
"""F047: pre-manipulation base retreat for reset-blocked scenes (PROTOTYPE; evaluation-only, uncommitted; scratch only, NO registered episode).

  python f047_worker.py        JSON-lines protocol: init {seed}, <op> {config}, close      (robocasa env, Python 3.11)

Imports the UNCHANGED frozen F046 worker (and through it F042-F045). No extraction threshold or monitor is changed, and the
extraction scratch dynamics (base joints held) is not modified: the base is simulated ONLY inside `retreat`, by DynB below.

Skill `retreat` (one attempt, no retry, never continues into extraction by itself):
  preflight   reset state, no robot contact, link 1 below the 3 cm free-space rule, every fixed robot part (arm base link,
              mobile base) at least fixed_gap_floor_m from the fixtures; a straight base translation chosen by a
              kinematic scan (24 directions) along which no robot part gets closer to any fixture; target travel = first
              distance with predicted arm clearance (link 1 and every other moving arm part) >= target_clear_m, at most max_target_m.
  motion      base commands only, from bounded velocity feedback: each step changes the two base joint commands by at most
              cmd_step_max, in proportion to the wanted change of the MEASURED velocity (itself limited to a_max per step) and
              to a bounded running estimate of the plant gain. No friction offset, no sign switching, yaw never commanded.
              Arm commanded to hold its pose in the base frame
              (the "desired" goal mode of the composite controller in base mode), gripper command unchanged.
  monitors    every policy step: robot contact with anything (checked every physics substep), clearance of every robot part
              group to the fixtures, lateral / yaw / overspeed, arm joint deviation, travel, speed, stall, duration.
  stop        any violation: zero base velocity, hold, report. Completion needs measured arm clearance >= final_clear_m.

Ops: retreat (skill only), downstream (retreat, then UNCHANGED F045 grasp generation and F046 auto46 from the settled state).
"""
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f046_worker", ROOT / "f046_worker.py")
J6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(J6)
J5, F = J6.J5, J6.F
P0 = J6.A.P5W.X.P0
DW = P0.DW
FREE = F.FREE                                    # the existing 3 cm free-space arm rule (read, never changed)

BASE_JOINTS = ("mobilebase0_joint_mobile_forward", "mobilebase0_joint_mobile_side", "mobilebase0_joint_mobile_yaw")
BASE_ACTS = ("mobilebase0_actuator_mobile_forward", "mobilebase0_actuator_mobile_side", "mobilebase0_actuator_mobile_yaw")

R47 = {
    # preflight
    "scan_dirs_deg": 15, "scan_step_m": 0.005, "scan_reach_clear_m": 0.035, "refine_step_m": 0.001,
    "target_clear_m": 0.036, "max_target_m": 0.028,
    "fixed_gap_floor_m": 0.0005,
    # motion (policy rate 20 Hz): velocity feedback on the base joint commands, no friction offset
    "v_max_mps": 0.004, "a_max_mps2": 0.04, "accel_use_frac": 0.2, "k_approach_per_s": 1.5, "k_lateral_per_s": 4.0, "v_lateral_max_mps": 0.002,
    "fb_gain": 0.8, "plant_gain_init": 0.05, "plant_gain_min_step": 0.001, "plant_gain_min": 0.015, "plant_gain_max": 1.5, "cmd_step_max": 0.06, "cmd_max": 0.22,
    # recovery conditions (stop and hold)
    "max_travel_m": 0.03, "speed_stop_mps": 0.008, "overspeed_tol_mps": 0.002, "overspeed_steps": 2, "lateral_stop_m": 0.002, "yaw_stop_rad": 0.0087,
    "arm_joint_dev_stop_rad": 0.02, "link1_degrade_stop_m": 0.001, "part_degrade_stop_m": 0.0005, "part_degrade_frac": 0.5,
    "stall_steps": 20, "stall_progress_m": 0.0002, "max_steps": 220,
    # completion
    "arrive_tol_m": 0.0005, "arrive_speed_mps": 0.002, "arrive_steps": 5, "final_clear_m": 0.035, "hold_steps": 20,
    # verification-only injections (None = nominal skill)
    "inject_dir_offset_deg": None, "inject_stop_at_step": None, "inject_friction_scale": None, "inject_cmd_scale": None,
}


class DynB(P0.DynG):
    """DynG with the three planar base joints simulated (model velocity actuators). Used for the retreat only."""

    def __init__(self, g):
        super().__init__(g)
        m = g.m
        ids = [m.joint(n).id for n in BASE_JOINTS]
        self.bq, self.bv = [int(m.jnt_qposadr[j]) for j in ids], [int(m.jnt_dofadr[j]) for j in ids]
        self.hold_q = [q for q in self.hold_q if q not in self.bq]
        self.hold_v = [v for v in self.hold_v if v not in self.bv]
        self.bact = [m.actuator(n).id for n in BASE_ACTS]
        self.bcr = m.actuator_ctrlrange[self.bact].copy()
        self.info.update({"base_frictionloss": m.dof_frictionloss[self.bv].tolist(), "base_joints_simulated": list(BASE_JOINTS), "base_actuators": list(BASE_ACTS), "base_ctrlrange": self.bcr.tolist(),
                          "base_gain": m.actuator_gainprm[self.bact, 0].tolist(), "base_bias_qvel": m.actuator_biasprm[self.bact, 2].tolist(),
                          "held_joints": [n for n in self.info["held_joints"] if n not in BASE_JOINTS]})
        self.reset()

    def hold_goal(self):
        """Arm goal fixed in the base frame (goal_update_mode "desired" with a zero delta, input_ref_frame "base")."""
        d, b = self.d, self.g.base_bid
        Rb, pb = d.xmat[b].reshape(3, 3), d.xpos[b]
        self.gp_b, self.gR_b = Rb.T @ (d.site_xpos[self.site] - pb), Rb.T @ d.site_xmat[self.site].reshape(3, 3)

    def step_base(self, qvel_cmd, grip=-1.0):
        """One policy step: base actuator commands (forward, side, yaw; the base part of the action); arm holds its base-frame goal. Returns robot contacts seen in any substep."""
        import mujoco
        m, d, g = self.m, self.d, self.g
        self.cur = np.clip(self.cur + np.array([-1.0, 1.0]) * self.gspeed * np.sign(grip), -1.0, 1.0)
        d.ctrl[self.gact] = self.gbias + self.gweight * self.cur
        d.ctrl[self.bact] = np.clip(qvel_cmd, self.bcr[:, 0], self.bcr[:, 1])
        jp, jr, Mf = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((m.nv, m.nv))
        n, seen, self.acc_sub = len(self.vi), {}, 0.0
        for _ in range(self.nsub):
            mujoco.mj_step1(m, d)
            vb0 = d.qvel[self.bv[:2]].copy()
            Rb, pb = d.xmat[g.base_bid].reshape(3, 3), d.xpos[g.base_bid]
            goal_p, goal_R = pb + Rb @ self.gp_b, Rb @ self.gR_b
            p, R = d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()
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
            Fp = self.kp[:3] * (goal_p - p) - self.kd[:3] * v              # as robosuite: damping on the world velocity of the site
            Tq = self.kp[3:] * DW.ori_err(goal_R, R) - self.kd[3:] * w
            wrench = np.concatenate([lam_p @ Fp, lam_o @ Tq]) if self.info["uncoupling"] else lam_full @ np.concatenate([Fp, Tq])
            N = np.eye(n) - Mi @ J.T @ lam_full @ J
            kpn = DW.E1D["nullspace_kp"]
            tau = J.T @ wrench + d.qfrc_bias[self.vi] + N.T @ (Mm @ (kpn * (self.q0 - d.qpos[self.qi]) - 2 * np.sqrt(kpn) * qd))
            tc = np.clip(tau, self.amin, self.amax)
            self.sat += int(np.any(tc != tau))
            d.ctrl[self.act] = tc
            mujoco.mj_step2(m, d)
            d.qpos[self.hold_q], d.qvel[self.hold_v] = self.hq, 0.0
            self.acc_sub = max(self.acc_sub, float(np.linalg.norm(d.qvel[self.bv[:2]] - vb0)) / m.opt.timestep)   # base acceleration at physics-substep resolution
            for ct in d.contact[: d.ncon]:
                a, b = int(ct.geom1), int(ct.geom2)
                if (a in g.robot) != (b in g.robot):
                    r, o = (a, b) if a in g.robot else (b, a)
                    seen[(g.gname(r), g.gname(o))] = min(float(ct.dist), seen.get((g.gname(r), g.gname(o)), 9.0))
        mujoco.mj_forward(m, d)
        self.t += 1
        return [[a, b, round(x, 6)] for (a, b), x in seen.items()]


class Retreat(J6.Contact):
    # ------------------------------------------------------------ geometry
    def groups47(self):
        nm = self.gname
        link1 = [g for g in self.armcol if nm(g).startswith("robot0_link1")]
        link0 = [g for g in self.staticcol if nm(g).startswith("robot0_link0")]
        self.G47 = {"link1": link1, "arm_other": [g for g in self.armcol if g not in link1], "link0": link0,
                    "mobile_base": [g for g in set(self.staticcol) | set(self.basecol) if g not in link0]}
        floor = [g for g in self.env_nt if nm(int(g)).startswith("floor")]
        self.fix47, self.floor47 = np.array([g for g in self.env_nt if g not in floor]), np.array(floor)
        self.all47 = [g for gs in self.G47.values() for g in gs]

    def clear47(self, d):
        """Clearance of each robot part group to the fixtures (floor excluded), plus whole robot to floor and to the cup."""
        out = {k: self._mind(d, gs, self.fix47) for k, gs in self.G47.items()}
        out["floor"] = self._mind(d, self.all47, self.floor47)
        out["cup"] = self._mind(d, self.all47, np.array(sorted(self.tgt)))
        return out

    def contacts47(self, d):
        out = []
        for ct in d.contact[: d.ncon]:
            a, b = int(ct.geom1), int(ct.geom2)
            if (a in self.robot) != (b in self.robot):
                r, o = (a, b) if a in self.robot else (b, a)
                out.append([self.gname(r), self.gname(o), round(float(ct.dist), 6)])
        return out

    def base_pose(self, d):
        R = d.xmat[self.base_bid].reshape(3, 3)
        return d.xpos[self.base_bid][:2].copy(), float(np.arctan2(R[1, 0], R[0, 0]))

    # ------------------------------------------------------------ preflight (kinematic; nothing is stepped)
    def preflight47(self, cfg):
        import mujoco
        m = self.m
        self.prep()
        self.groups47()
        c0, con0 = self.clear47(self.d), self.contacts47(self.d)
        pre = {"reset_clear_m": {k: v[0] for k, v in c0.items()}, "reset_pairs": {k: v[1] for k, v in c0.items()}, "reset_contacts": con0,
               "arm_clear_m": self.arm_clear(self.d)[0], "free_rule_m": FREE}
        if pre["arm_clear_m"] >= FREE:
            return {**pre, "status": "not_needed"}
        if con0:
            return {**pre, "status": "declined", "reason": "robot_contact_at_reset"}
        if c0["link1"][0] >= FREE:
            return {**pre, "status": "declined", "reason": "deficit_not_on_link1"}
        if min(c0["link0"][0], c0["mobile_base"][0]) < cfg["fixed_gap_floor_m"]:
            return {**pre, "status": "declined", "reason": "fixed_part_gap_below_floor"}
        sq = [int(m.jnt_qposadr[m.joint(n).id]) for n in BASE_JOINTS[:2]]
        dd = mujoco.MjData(m)

        def at(q):
            dd.qpos[:] = self.d.qpos
            dd.qpos[sq] += q
            mujoco.mj_forward(m, dd)
            return dd

        p0 = self.d.xpos[self.base_bid][:2].copy()
        Jm = np.column_stack([(at(np.eye(2)[k] * 0.01).xpos[self.base_bid][:2] - p0) / 0.01 for k in range(2)])   # world xy per unit slide joint
        Ji = np.linalg.inv(Jm)
        keys = ("link1", "arm_other", "link0", "mobile_base", "floor", "cup")

        def walk(u, step, stop_clear, limit):
            prev, k = {x: c0[x][0] for x in keys}, 0
            while (k + 1) * step <= limit + 1e-9:
                k += 1
                dk = at(Ji @ (u * step * k))
                c = {x: v[0] for x, v in self.clear47(dk).items()}
                if self.contacts47(dk) or any(c[x] < prev[x] - 1e-5 for x in keys):
                    return None
                prev = c
                if min(c["link1"], c["arm_other"]) >= stop_clear:        # whole moving arm, as the 3 cm rule measures it
                    return step * k, c
            return None

        scan = []
        for ang in range(0, 360, cfg["scan_dirs_deg"]):
            u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
            r = walk(u, cfg["scan_step_m"], cfg["scan_reach_clear_m"], 0.12)
            scan.append([ang, None if r is None else round(r[0], 4)])
        ok = [s for s in scan if s[1] is not None]
        pre["scan"] = scan
        if not ok:
            return {**pre, "status": "declined", "reason": "no_monotone_direction"}
        ang = min(ok, key=lambda s: s[1])[0]
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        r = walk(u, cfg["refine_step_m"], cfg["target_clear_m"], cfg["max_target_m"])
        pre.update({"dir_deg": ang, "u": u.tolist()})
        if r is None:
            return {**pre, "status": "declined", "reason": "target_clearance_not_reachable_within_max_target"}
        pre.update({"status": "ready", "target_m": round(r[0], 4), "predicted_clear_m": r[1], "slide_map": Jm.tolist()})
        return pre

    # ------------------------------------------------------------ the skill (scratch dynamics)
    def retreat(self, cfg):
        t0 = time.time()
        cfg = {**R47, **cfg}
        h0 = hashlib.sha256(self.d.qpos.tobytes()).hexdigest()
        pre = self.preflight47(cfg)
        res = {"seed": self.seed, "config": cfg, "preflight": pre, "state_sha_before": h0}
        if pre["status"] != "ready":
            res.update({"outcome": pre["status"] if pre["status"] == "not_needed" else f"declined:{pre['reason']}", "steps": 0,
                        "state_sha_after": hashlib.sha256(self.d.qpos.tobytes()).hexdigest(), "wall_s": round(time.time() - t0, 1)})
            return res, None
        fl0 = self.m.dof_frictionloss.copy()
        try:
            return self._move47(cfg, pre, res, t0)
        finally:
            self.m.dof_frictionloss[:] = fl0                              # verification-only friction scaling never outlives the call

    def _move47(self, cfg, pre, res, t0):
        dyn = DynB(self)
        dyn.hold_goal()
        if cfg["inject_friction_scale"] is not None:                  # verification only: the simulated base friction differs from the nominal model
            self.m.dof_frictionloss[dyn.bv] *= cfg["inject_friction_scale"]
        d, dt = dyn.d, dyn.nsub * float(self.m.opt.timestep)
        u, target = np.array(pre["u"]), pre["target_m"]
        n = np.array([-u[1], u[0]])
        Jm = np.array(pre["slide_map"])
        Ji = np.linalg.inv(Jm)
        uc, cs = u, 1.0 if cfg["inject_cmd_scale"] is None else cfg["inject_cmd_scale"]
        if cfg["inject_dir_offset_deg"] is not None:                  # verification only: the base is driven along a rotated line; the monitors keep the nominal line
            a = np.radians(cfg["inject_dir_offset_deg"])
            uc = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ u
        p0, yaw0 = self.base_pose(d)
        p_prev = p0
        q0 = d.qpos[self.qadr].copy()
        c0 = pre["reset_clear_m"]
        cap = J6.D.E0D["dist_cap_m"]
        tol = {k: min(cfg["part_degrade_stop_m"], cfg["part_degrade_frac"] * c0[k]) for k in ("arm_other", "link0", "mobile_base", "floor", "cup")}
        best1, arrived, last_prog, s_prog, over = c0["link1"], 0, 0, 0.0, 0
        ctrl, dctrl, ghat, vjm, vjm_prev, v_ref, v_des = np.zeros(2), np.zeros(2), np.full(2, cfg["plant_gain_init"]), np.zeros(2), np.zeros(2), 0.0, 0.0
        mins = {k: c0[k] for k in c0}
        peak = {"lateral_m": 0.0, "yaw_rad": 0.0, "arm_joint_dev_rad": 0.0, "speed_mps": 0.0, "accel_step_mps2": 0.0, "accel_substep_mps2": 0.0, "decel_stop_step_mps2": 0.0,
                "vel_error_mps": 0.0, "overshoot_m": 0.0, "backward_step_m": 0.0, "cmd": 0.0}
        trace, contacts, stop, stop_step, s_at_stop, phase, hold, vw_prev = [], [], None, None, None, "move", 0, np.zeros(2)
        t = 0
        while True:
            p, yaw = self.base_pose(d)
            s, e_lat, e_yaw = float((p - p0) @ u), float((p - p0) @ n), yaw - yaw0
            if phase == "move":
                v_des = max(0.0, min(cfg["v_max_mps"], cfg["k_approach_per_s"] * (target - s))) if target - s > cfg["arrive_tol_m"] else 0.0   # inside the arrival band: zero velocity reference
                v_lat = float(np.clip(-cfg["k_lateral_per_s"] * e_lat, -cfg["v_lateral_max_mps"], cfg["v_lateral_max_mps"]))
                dv = Ji @ (uc * v_des + n * v_lat) - vjm                  # wanted change of the measured base joint velocities (forward, side)
                lim = cfg["a_max_mps2"] * cfg["accel_use_frac"] * dt
                if np.linalg.norm(Jm @ dv) > lim:                         # acceleration bound, relative to the MEASURED velocity
                    dv = dv * lim / np.linalg.norm(Jm @ dv)
                v_ref = float((Jm @ (vjm + dv)) @ u)
                moved = np.abs(dctrl) > cfg["plant_gain_min_step"]                             # plant gain (velocity per unit command) from the last step's response, bounded
                ghat[moved] = np.clip((vjm - vjm_prev)[moved] / dctrl[moved], cfg["plant_gain_min"], cfg["plant_gain_max"])
                new = np.clip(ctrl + np.clip(cfg["fb_gain"] * dv / ghat, -cfg["cmd_step_max"], cfg["cmd_step_max"]), -cfg["cmd_max"], cfg["cmd_max"])
                dctrl, ctrl = new - ctrl, new
                cmd = np.concatenate([ctrl * cs, [0.0]])                  # yaw is never commanded
            else:
                cmd = np.zeros(3)                                         # stop / settle: zero base command
            con = dyn.step_base(cmd)
            t += 1
            p, yaw = self.base_pose(d)
            vw = (p - p_prev) / dt                                        # measured base velocity (from poses), world frame
            ds = float((p - p_prev) @ u)
            p_prev = p
            vjm_prev, vjm = vjm, Ji @ vw
            s, e_lat, e_yaw = float((p - p0) @ u), float((p - p0) @ n), yaw - yaw0
            speed, acc = float(np.linalg.norm(vw)), float(np.linalg.norm(vw - vw_prev)) / dt
            vw_prev = vw
            cl = {k: v[0] for k, v in self.clear47(d).items()}
            jdev = float(np.max(np.abs(d.qpos[self.qadr] - q0)))
            for k in mins:
                mins[k] = min(mins[k], cl[k])
            peak["lateral_m"], peak["yaw_rad"], peak["arm_joint_dev_rad"] = max(peak["lateral_m"], abs(e_lat)), max(peak["yaw_rad"], abs(e_yaw)), max(peak["arm_joint_dev_rad"], jdev)
            peak["speed_mps"], peak["overshoot_m"], peak["backward_step_m"] = max(peak["speed_mps"], speed), max(peak["overshoot_m"], s - target), max(peak["backward_step_m"], -ds)
            if phase == "move":
                peak["accel_step_mps2"], peak["accel_substep_mps2"] = max(peak["accel_step_mps2"], acc), max(peak["accel_substep_mps2"], dyn.acc_sub)
                peak["vel_error_mps"], peak["cmd"] = max(peak["vel_error_mps"], abs(float(vw @ u) - v_ref)), max(peak["cmd"], float(np.max(np.abs(ctrl))))
            else:
                peak["decel_stop_step_mps2"] = max(peak["decel_stop_step_mps2"], acc)
            if con:
                contacts.append([t, phase, con])
            trace.append({"t": t, "phase": phase, "s_m": s, "v_des_mps": v_des if phase == "move" else 0.0, "v_ref_mps": v_ref if phase == "move" else 0.0, "speed_mps": speed, "accel_step_mps2": acc,
                          "accel_substep_mps2": dyn.acc_sub, "cmd": cmd[:2].tolist(), "plant_gain": ghat.tolist(), "lateral_m": e_lat, "yaw_rad": e_yaw,
                          "arm_joint_dev_rad": jdev, "clear_m": cl, "n_contacts": len(con)})
            if phase == "move":
                why = None
                over = over + 1 if float(vw @ u) > v_des + cfg["overspeed_tol_mps"] else 0     # v_des: the reference this step was commanded with
                if con:
                    why = f"contact {con[0][0]}~{con[0][1]}"
                elif cl["link1"] < best1 - cfg["link1_degrade_stop_m"]:
                    why = f"link1 clearance degraded {cl['link1']:.4f} < {best1:.4f}"
                elif any(c0[k] < cap and cl[k] < c0[k] - tol[k] for k in tol):
                    k = next(k for k in tol if c0[k] < cap and cl[k] < c0[k] - tol[k])
                    why = f"{k} clearance degraded {cl[k]:.5f} < {c0[k]:.5f}"
                elif abs(e_lat) > cfg["lateral_stop_m"]:
                    why = f"lateral error {e_lat:.4f} m"
                elif abs(e_yaw) > cfg["yaw_stop_rad"]:
                    why = f"yaw error {e_yaw:.4f} rad"
                elif jdev > cfg["arm_joint_dev_stop_rad"]:
                    why = f"arm joint deviation {jdev:.4f} rad"
                elif s > cfg["max_travel_m"]:
                    why = f"travel {s:.4f} m"
                elif speed > cfg["speed_stop_mps"]:
                    why = f"speed {speed:.4f} m/s"
                elif over >= cfg["overspeed_steps"]:
                    why = f"overspeed {float(vw @ u):.4f} m/s against {v_des:.4f}"
                elif cfg["inject_stop_at_step"] is not None and t >= cfg["inject_stop_at_step"]:
                    why = "injected stop (verification only)"
                best1 = max(best1, cl["link1"])
                if s > s_prog + cfg["stall_progress_m"]:
                    s_prog, last_prog = s, t
                arrived = arrived + 1 if (abs(target - s) <= cfg["arrive_tol_m"] and speed <= cfg["arrive_speed_mps"]) else 0
                if why is None and arrived < cfg["arrive_steps"] and t - last_prog > cfg["stall_steps"]:
                    why = "stall"
                if why is None and arrived < cfg["arrive_steps"] and t >= cfg["max_steps"]:
                    why = "step budget"
                if why is not None:
                    stop, stop_step, s_at_stop, phase = why, t, s, "hold_after_stop"
                elif arrived >= cfg["arrive_steps"]:
                    stop_step, s_at_stop, phase = t, s, "settle"
            else:
                hold += 1
                if hold >= cfg["hold_steps"]:
                    break
        p, yaw = self.base_pose(d)
        s = float((p - p0) @ u)
        cl = self.clear47(d)
        final1 = min(cl["link1"][0], cl["arm_other"][0])
        hold_con = [c for c in contacts if c[1] != "move"]
        if stop is None and final1 < cfg["final_clear_m"]:
            stop = f"final arm clearance {final1:.4f} m"
        if stop is None and hold_con:
            stop = "contact while settling"
        last = trace[-cfg["hold_steps"]:]
        res.update({
            "outcome": "recovered" if stop is None else "stopped", "stop_reason": stop, "steps": t, "move_steps": stop_step, "dt_s": dt,
            "commanded_m": target, "observed_m": s, "displacement_error_m": s - target, "displacement_xy_m": (p - p0).tolist(),
            "travel_after_stop_m": s - s_at_stop, "speed_at_stop_mps": trace[stop_step - 1]["speed_mps"], "hold_drift_m": float(max(abs(r["s_m"] - s_at_stop) for r in last)), "hold_max_speed_mps": float(max(r["speed_mps"] for r in last[5:])),
            "final_clear_m": {k: v[0] for k, v in cl.items()}, "final_pairs": {k: v[1] for k, v in cl.items()}, "min_clear_m": mins, "peak": peak,
            "contacts": contacts, "arm_torque_saturated_substeps": dyn.sat, "final_arm_clear_m": self.arm_clear(d)[0],
            "final_lateral_m": float((p - p0) @ n), "final_yaw_rad": yaw - yaw0, "controller": dyn.info, "wall_s": round(time.time() - t0, 1),
            "state_sha_after": hashlib.sha256(self.d.qpos.tobytes()).hexdigest()})
        self._settled = (d.qpos.copy(), stop is None)
        return res, {"seed": self.seed, "trace": trace}

    # ------------------------------------------------------------ retreat, then the UNCHANGED F045 grasp generation and F046 auto46
    def downstream(self, cfg):
        import mujoco
        res, tr = self.retreat(cfg.get("retreat", {}))
        out = {"seed": self.seed, "retreat": res, "admission_recovered": res["outcome"] == "recovered", "grasps": None, "auto46": None}
        if res["outcome"] != "recovered":
            return out, tr
        self.d.qpos[:], self.d.qvel[:] = self._settled[0], 0.0           # observed settled state, in this scratch process only (no environment step)
        mujoco.mj_forward(self.m, self.d)
        gr = self.grasps(dict(J5.J["grasp_cfg"]))
        gdir = Path(cfg["grasp_dir"])
        (ROOT / gdir).mkdir(parents=True, exist_ok=True)
        (ROOT / gdir / f"seed_{self.seed}.json").write_text(json.dumps(gr, default=float))
        out["grasps"] = {"blocked_at_reset": gr["blocked_at_reset"], "reset_arm_clear_m": gr["reset_arm_clear_m"], "funnel": gr["funnel"],
                         "n_plausible": sum(g["retention_plausible"] for g in gr["grasps"])}
        a, atr = self.auto46({"grasp_dir": str(gdir)})
        out["auto46"] = a
        return out, {"seed": self.seed, "retreat_trace": tr["trace"], "auto46_trace": atr}


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            res = None
            if req["op"] == "init":
                g = Retreat(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] in ("retreat", "downstream"):
                res, tr = getattr(g, req["op"])(req.get("config", {}))
                if tr is not None and req.get("trace_path"):
                    Path(req["trace_path"]).write_text(json.dumps(tr, default=float))
            else:
                raise ValueError(req["op"])
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if g is not None:
        g.env.close()


if __name__ == "__main__":
    main()
