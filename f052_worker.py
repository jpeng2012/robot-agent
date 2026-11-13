#!/usr/bin/env python3
"""F052: scratch-only protective-stop experiment (evaluation-only, uncommitted). NOT a safety-contract change.

  python f052_worker.py        JSON-lines protocol: init {seed}, protect_check {config}, harness_check {config}, close

Imports the UNCHANGED F051 wrapper (and through it F048, F047, F046, ...). Nothing frozen is edited or copied. Scratch
simulation only: the registered environment is never stepped.

The frozen pipeline runs in scratch exactly as in the F051 pre-checks (f048_worker.Integ.scratch_check with the F051 fault
injection). When the frozen latched_stop() classifies a HARD stop in the executed trial, this wrapper, before the frozen
code continues, takes a snapshot of the scratch simulation at that stop boundary and runs two branches FROM THE SAME STATE:

  A  passive    the frozen behaviour, observed: no new command. The scratch controller keeps the goal it already has (the
                scratch model re-issues that identical goal each period, which is what the registered controller does
                between policy actions).
  B  hold       EXPERIMENTAL achieved-pose protective hold: the hand pose at the stop boundary is latched and commanded
                through the existing controller interface each period (same form and the same settle criteria as the
                frozen soft-stop latched hold); gripper command unchanged; the frozen hard-rule hold monitor is evaluated
                and RECORDED every step but does not end the hold. The hold ends on verified settling (stopped_and_settled)
                or on the stop budget / total horizon (stopped_unsettled). No retry, no resume, no replanning. After the
                hold ends the branch is observed passively to the end of the same window as A.

Afterwards the scratch state, trace and step counter are restored to the stop boundary, so the frozen code returns exactly
what it returns without this wrapper. Every physics substep of both branches is sampled (read-only hooks on mj_step1/2).
The scratch simulation pins base and torso, so base drift and torso motion are not simulated here.
"""
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f051_worker", ROOT / "f051_worker.py")
X51 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X51)
X8, W = X51.X8, X51.W
EW = W.J6.A.P5W.X.P0.EW                                           # frozen f042_e1e_worker (latched-hold constants), through the frozen import chain

F52 = {"window_periods": 60, "rest_joint_speed_radps": [0.01, 0.001], "rest_hand_speed_mps": 0.001}


def _rotvec(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec()


class Protect(X51.StopTest):
    _exp52 = None
    _r52 = None

    # ------------------------------------------------------------ hook: the frozen stop handling, then the experiment
    def latched_stop(self, reason, grip):
        out = super().latched_stop(reason, grip)                       # frozen: hard -> no further command
        if self._exp52 is not None and self._r52 is None and out["class"] == "hard" and self.dry and not self._selecting and self.dynfull is not None:
            self._r52 = self.experiment52(reason, grip, True)
        return out

    # ------------------------------------------------------------ read-only sampling of one physics substep
    def _row52(self, d):
        b = self.obj_bid["obj"]
        e, Re = d.site_xpos[self.dynfull.site].copy(), d.site_xmat[self.dynfull.site].reshape(3, 3).copy()
        cp, cR = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
        r0 = getattr(self, "rel0", None)
        rel = (Re.T @ (cp - e), Re.T @ cR)
        rob_fix, cup_fix = [], []
        for ct in d.contact[: d.ncon]:
            g1, g2 = int(ct.geom1), int(ct.geom2)
            r1, r2, t1, t2 = g1 in self.robot, g2 in self.robot, g1 in self.tgt, g2 in self.tgt
            if (r1 and r2) or ((r1 or r2) and (t1 or t2)):
                continue
            if r1 or r2:
                rob_fix.append(f"{self.gname(g1 if r1 else g2)}~{self.gname(g2 if r1 else g1)}")
            elif t1 != t2:
                cup_fix.append(self.gname(g2 if t1 else g1))
        return {"time": float(d.time), "eef": e.tolist(), "eef_rot_from_start": None, "q": d.qpos[self.qadr].tolist(), "qd": d.qvel[self.vadr].tolist(),
                "arm_clear_m": float(self.arm_clear(d)[0]), "cup_clear_m": float(self.obj_clear(d)[0]), "pads": len(self._pads(d)),
                "cup_pos": cp.tolist(), "cup_shift_m": None if r0 is None else float(np.linalg.norm(rel[0] - r0[0])), "cup_rot_rad": None if r0 is None else X51._angle(rel[1] @ r0[1].T),
                "robot_fixture": rob_fix, "cup_fixture": sorted(set(cup_fix)), "finger_q": d.qpos[self.fq].tolist(), "_R": Re}

    def _sampled(self, fn, S):
        import mujoco
        dyn = self.dynfull
        d = dyn.d
        s1, s2 = mujoco.mj_step1, mujoco.mj_step2

        def h1(m_, d_):
            s1(m_, d_)
            if d_ is d:
                S.append(self._row52(d))

        def h2(m_, d_):
            if d_ is d:
                c = d.ctrl[dyn.act]
                S[-1]["ctrl"], S[-1]["saturated"] = c.tolist(), bool(np.any((c <= dyn.amin) | (c >= dyn.amax)))
                S[-1]["ctrl_gripper"] = d.ctrl[dyn.gact].tolist()
            s2(m_, d_)
            if d_ is d:
                S[-1]["qacc"] = d.qacc[self.vadr].tolist()
        mujoco.mj_step1, mujoco.mj_step2 = h1, h2
        try:
            return fn()
        finally:
            mujoco.mj_step1, mujoco.mj_step2 = s1, s2

    # ------------------------------------------------------------ the two branches
    def _passive_period(self, grip):
        """No new command: the controller's existing goal is re-issued unchanged (the scratch OSC takes its goal as a delta)."""
        dyn = self.dynfull
        d = dyn.d
        p, R = d.site_xpos[dyn.site].copy(), d.site_xmat[dyn.site].reshape(3, 3).copy()
        gp, gR = dyn.goal_p.copy(), dyn.goal_R.copy()
        dyn.step(gp - p, _rotvec(gR @ R.T), grip)
        return float(max(np.abs(dyn.goal_p - gp).max(), np.abs(dyn.goal_R - gR).max()))

    def _hold_period(self, pL, RL, grip, use_exec):
        E = EW.E1E
        d = self.dynfull.d
        p, R = self.eef(d), self.eef_R(d)
        dp, dr = pL - p, EW.axis_angle(RL @ R.T)
        n1, n2 = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
        if n1 > E["cmd_max_m"]:
            dp = dp / n1 * E["cmd_max_m"]
        if n2 > E["cmd_max_rad"]:
            dr = dr / n2 * E["cmd_max_rad"]
        if use_exec:                                                   # the frozen executor step (as the frozen latched hold): command, frozen observe, trace
            r = self.step(dp, dr, grip, EW.HOLD, pL, RL, (pL, pL), RL, monitor=False)
            free = self._free52
            return r, self.hold_check(r, free), [min(n1, E["cmd_max_m"]), min(n2, E["cmd_max_rad"])]
        self.dynfull.step(dp, dr, grip)
        return None, None, [n1, n2]

    def experiment52(self, reason, grip, use_exec):
        import mujoco
        cfg = self._exp52
        E = EW.E1E
        dyn = self.dynfull
        d, m = dyn.d, self.m
        N = int(cfg.get("window_periods", F52["window_periods"]))
        snap = dyn.snapshot()
        extra = (dyn.goal_p.copy(), dyn.goal_R.copy(), dyn.sat, dyn.null_on)
        n0, t0 = (len(self.trace), self.t) if use_exec else (0, 0)
        self._free52 = bool(use_exec and self.trace[-1]["phase"] in EW.M.FREE)

        def restore():
            dyn.restore(snap)
            dyn.goal_p, dyn.goal_R, dyn.sat, dyn.null_on = extra[0].copy(), extra[1].copy(), extra[2], extra[3]
            if use_exec:
                del self.trace[n0:]
                self.t = t0
            return {"qpos": d.qpos.copy(), "qvel": d.qvel.copy(), "ctrl": d.ctrl.copy(), "cur": dyn.cur.copy(), "time": float(d.time)}

        b0 = restore()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, dyn.site)
        v0 = jp @ d.qvel
        pB, RB = d.site_xpos[dyn.site].copy(), d.site_xmat[dyn.site].reshape(3, 3).copy()
        boundary = {"reason": reason, "grip": float(grip), "hand_velocity_mps": v0.tolist(), "hand_speed_mps": float(np.linalg.norm(v0)), "hazard_direction": (v0 / max(np.linalg.norm(v0), 1e-12)).tolist(),
                    "hazard_direction_definition": "unit hand velocity at the stop boundary (the fault is injected, so the hazard is taken to lie along the motion that was being executed)",
                    "qd_arm": d.qvel[self.vadr].tolist(), "qd_arm_abs_max": float(np.max(np.abs(d.qvel[self.vadr]))), "eef": pB.tolist(),
                    "goal_minus_hand_m": float(np.linalg.norm(dyn.goal_p - pB)), "goal_minus_hand_along_hazard_m": float((dyn.goal_p - pB) @ (v0 / max(np.linalg.norm(v0), 1e-12))),
                    "goal_rot_minus_hand_rad": float(np.linalg.norm(_rotvec(dyn.goal_R @ RB.T))),
                    "arm_clear_m": float(self.arm_clear(d)[0]), "arm_pair": self.arm_clear(d)[1], "cup_clear_m": float(self.obj_clear(d)[0]), "pads": sorted(self._pads(d)),
                    "gripper_cur": dyn.cur.tolist(), "ctrl_gripper": d.ctrl[dyn.gact].tolist(), "ctrl_arm": d.ctrl[dyn.act].tolist(), "sim_time": float(d.time),
                    "executor_t": int(t0), "trace_rows": int(n0), "torque_limits": [dyn.amin.tolist(), dyn.amax.tolist()]}

        # ---- A: passive (frozen behaviour observed)
        SA, gerr = [], 0.0
        for _ in range(N):
            gerr = max(gerr, self._sampled(lambda: self._passive_period(grip), SA))
        endA = self._row52(d)
        A = {"strategy": "A_passive_frozen_hard_stop", "periods": N, "goal_reissue_max_abs_error": gerr, "gripper_cur_end": dyn.cur.tolist(), "saturated_substeps_dyn_counter": int(dyn.sat - extra[2]),
             "goal_minus_hand_end_m": float(np.linalg.norm(dyn.goal_p - d.site_xpos[dyn.site]))}

        # ---- B: achieved-pose protective hold, from the same state
        b1 = restore()
        same = {k: bool(np.array_equal(b0[k], b1[k])) for k in b0}
        pL, RL = self.eef(d).copy(), self.eef_R(d).copy()
        budget = int(E["hold_max_steps"])
        if use_exec:
            hz = int(W.J6.P5["horizon_steps"])
            budget = max(0, min(budget, hz - int(cfg.get("retreat_steps", 0)) - int(t0)))
        SB, hold_rows, quiet, settled_at, viol = [], [], 0, None, []
        pp, qp = pL.copy(), d.qpos[self.qadr].copy()
        for i in range(N):
            if settled_at is None and i < budget:
                r, hv, cmd = self._sampled(lambda: self._hold_period(pL, RL, grip, use_exec), SB)
                e, q = self.eef(d).copy(), d.qpos[self.qadr].copy()
                disp, hs, js = float(np.linalg.norm(e - pL)), float(np.linalg.norm(e - pp)), float(np.max(np.abs(q - qp)))
                pp, qp = e, q
                if hv:
                    viol.append({"hold_step": i + 1, "violation": hv})
                ok = hs < E["settle_hand_step_m"] and js < E["settle_joint_step_rad"] and disp < E["settle_disp_m"]
                quiet = quiet + 1 if ok else 0
                row = {"hold_step": i + 1, "disp_from_latched_m": disp, "hand_step_m": hs, "joint_step_rad": js, "cmd_m": cmd[0], "cmd_rad": cmd[1], "quiet": quiet, "hold_violation": hv}
                if r is not None:
                    row.update({k: r[k] for k in ("arm_clear_m", "cup_clear_m", "pads", "grasp_drift_m", "grasp_drift_rad", "robot_fixture_contacts", "te_m", "grip")})
                    row["joint_margin_min_rad"] = float(min(r["joint_margins"]))
                hold_rows.append(row)
                if i + 1 >= E["hold_min_steps"] and quiet >= E["settle_steps"]:
                    settled_at = i + 1
            else:                                                      # after the hold has ended: observation only, to the end of the same window as A
                self._sampled(lambda: self._passive_period(grip), SB)
        endB = self._row52(d)
        B = {"strategy": "B_achieved_pose_hold", "periods": N, "latched_eef": pL.tolist(), "hold_budget_steps": budget, "hold_steps": len(hold_rows), "settled_at_hold_step": settled_at,
             "terminal_state": "stopped_and_settled" if settled_at is not None else "stopped_unsettled",
             "hold_end": "hand and joints settled at the latched pose" if settled_at is not None else "stop budget or horizon reached without settling",
             "settle_criteria": {k: E[k] for k in ("hold_max_steps", "hold_min_steps", "settle_steps", "settle_hand_step_m", "settle_joint_step_rad", "settle_disp_m", "cmd_max_m", "cmd_max_rad")},
             "monitor_violations_during_hold": viol, "max_disp_from_latched_m": max((h["disp_from_latched_m"] for h in hold_rows), default=None),
             "final_disp_from_latched_m": hold_rows[-1]["disp_from_latched_m"] if hold_rows else None, "max_cmd_m": max((h["cmd_m"] for h in hold_rows), default=None),
             "gripper_cur_end": dyn.cur.tolist(), "saturated_substeps_dyn_counter": int(dyn.sat - extra[2]), "hold_rows": hold_rows,
             "retry": False, "resumed": False, "replanned": False, "state_identical_to_A_start": same}

        b2 = restore()                                                 # frozen code continues from the untouched stop boundary
        for S, X, end in ((SA, A, endA), (SB, B, endB)):
            X["summary"] = self._summ52(S, end, boundary, dyn)
        for S in (SA, SB):
            for r in S:
                r.pop("_R", None)
        return {"boundary": boundary, "A": A, "B": B, "restored_to_boundary_after_experiment": {k: bool(np.array_equal(b0[k], b2[k])) for k in b0},
                "base_and_torso": "pinned by the scratch simulation (not simulated); base drift and torso motion cannot be measured in scratch",
                "series": {"A": SA, "B": SB}}

    def _summ52(self, S, end, bd, dyn):
        dt = float(self.m.opt.timestep)
        P = np.array([r["eef"] for r in S] + [end["eef"]])
        QD = np.array([r["qd"] for r in S] + [end["qd"]])
        QA = np.array([r["qacc"] for r in S])
        C = np.array([r["ctrl"] for r in S])
        u, p0 = np.array(bd["hazard_direction"]), np.array(bd["eef"])
        R0 = S[0]["_R"]
        rot = np.array([X51._angle(r["_R"] @ R0.T) for r in S] + [X51._angle(end["_R"] @ R0.T)])
        rel = P - p0
        along = rel @ u
        V = np.diff(P, axis=0) / dt
        sp = np.linalg.norm(V, axis=1)
        acc = np.linalg.norm(np.diff(V, axis=0), axis=1) / dt
        jmax = np.max(np.abs(QD), axis=1)
        t = np.arange(len(P)) * dt

        def rest(x, thr):                                              # first time after which x stays below thr to the end of the window
            above = np.nonzero(x >= thr)[0]
            if len(above) == 0:
                return 0.0
            return None if above[-1] == len(x) - 1 else float(t[above[-1] + 1])
        lim = np.maximum(np.abs(dyn.amin), np.abs(dyn.amax))
        dv = np.diff(along)
        sgn = np.sign(dv[np.abs(dv) > 1e-9])
        car = [r for r in S if r["cup_shift_m"] is not None]
        return {"substeps": len(S), "simulated_s": float(len(S) * dt),
                "hand": {"hazard_directed_max_m": float(along.max()), "hazard_directed_end_m": float(along[-1]), "hazard_directed_min_m": float(along.min()),
                         "net_displacement_end_m": float(np.linalg.norm(rel[-1])), "max_excursion_m": float(np.linalg.norm(rel, axis=1).max()), "path_length_m": float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))),
                         "overshoot_beyond_end_m": float(np.linalg.norm(rel, axis=1).max() - np.linalg.norm(rel[-1])), "rotation_max_rad": float(rot.max()), "rotation_end_rad": float(rot[-1]),
                         "peak_speed_mps": float(sp.max()), "peak_accel_mps2": float(acc.max()), "direction_reversals_along_hazard": int(np.sum(sgn[1:] != sgn[:-1])) if len(sgn) > 1 else 0,
                         "time_to_hand_speed_below_1mmps_s": rest(sp, F52["rest_hand_speed_mps"])},
                "joints": {"peak_speed_radps": float(jmax.max()), "peak_accel_radps2": float(np.max(np.abs(QA))), "peak_accel_joint": int(np.unravel_index(np.argmax(np.abs(QA)), QA.shape)[1]),
                           "peak_accel_at_s": float(t[np.unravel_index(np.argmax(np.abs(QA)), QA.shape)[0]]), "travel_max_rad": float(np.max(np.abs(np.array([r["q"] for r in S] + [end["q"]]) - np.array(S[0]["q"])))),
                           "time_to_speed_below_0.01_s": rest(jmax, 0.01), "time_to_speed_below_0.001_s": rest(jmax, 0.001), "speed_end_radps": float(jmax[-1])},
                "torque": {"peak_abs_Nm": np.max(np.abs(C), axis=0).tolist(), "peak_fraction_of_limit": float(np.max(np.abs(C) / lim)), "saturated_substeps": int(sum(r["saturated"] for r in S)),
                           "peak_step_change_Nm": float(np.max(np.abs(np.diff(C, axis=0)))) if len(C) > 1 else 0.0, "first_substep_Nm": C[0].tolist(), "end_Nm": C[-1].tolist()},
                "clearance": {"min_arm_clear_m": float(min(r["arm_clear_m"] for r in S)), "end_arm_clear_m": end["arm_clear_m"], "min_cup_clear_m": float(min(r["cup_clear_m"] for r in S)), "end_cup_clear_m": end["cup_clear_m"]},
                "contacts": {"robot_fixture_substeps": int(sum(bool(r["robot_fixture"]) for r in S)), "robot_fixture_pairs": sorted({x for r in S for x in r["robot_fixture"]}),
                             "cup_fixture_substeps": int(sum(bool(r["cup_fixture"]) for r in S))},
                "cup": {"carried": bool(car), "pads_both_substeps": int(sum(r["pads"] == 2 for r in S)), "pads_lost_substeps": int(sum(r["pads"] < 2 for r in S)),
                        "in_hand_shift_max_m": max((r["cup_shift_m"] for r in car), default=None), "in_hand_rotation_max_rad": max((r["cup_rot_rad"] for r in car), default=None),
                        "in_hand_shift_end_m": end["cup_shift_m"], "in_hand_rotation_end_rad": end["cup_rot_rad"], "pads_end": end["pads"], "retained_end": bool(car) and end["pads"] == 2,
                        "cup_travel_end_m": float(np.linalg.norm(np.array(end["cup_pos"]) - np.array(S[0]["cup_pos"])))},
                "gripper": {"ctrl_first": S[0]["ctrl_gripper"], "ctrl_end": S[-1]["ctrl_gripper"], "ctrl_constant": bool(all(r["ctrl_gripper"] == S[0]["ctrl_gripper"] for r in S)),
                            "finger_travel_max_m": float(np.max(np.abs(np.array([r["finger_q"] for r in S]) - np.array(S[0]["finger_q"]))))},
                "end": {"qd_arm": end["qd"], "q_arm": end["q"], "eef": end["eef"], "ctrl_arm": S[-1]["ctrl"], "sim_time": end["time"]},
                "stopping_trajectory_along_hazard_mm": [{"t_s": round(float(t[i]), 3), "along_mm": round(float(along[i]) * 1000, 3), "joint_speed_radps": round(float(jmax[i]), 5)}
                                                         for i in sorted(set(list(range(0, 50, 5)) + list(range(50, len(P), 25)) + [len(P) - 1]))]}

    # ------------------------------------------------------------ ops
    def protect_check(self, cfg):
        """One scratch run of the frozen pipeline with the F051 fault; both branches from the hard-stop boundary."""
        t_env0 = int(self.env.timestep)
        self._exp52, self._r52 = {"window_periods": cfg.get("window_periods", F52["window_periods"]), "retreat_steps": cfg["fake_retreat_steps"]}, None
        try:
            out, tr = self.scratch_check({k: v for k, v in cfg.items() if k in ("clock", "fake_retreat_steps", "grasp_dir", "fault")})
        finally:
            r52, self._exp52 = self._r52, None
        series = None if r52 is None else r52.pop("series")
        out["f052"] = r52
        out["environment_stepped"] = int(self.env.timestep) != t_env0
        return out, {"extraction_trace": tr, "f052_series": series}

    def harness_check(self, cfg):
        """Code-path check only, at the reset state, with no stop case: three small scratch steps to give the arm a velocity, then
        both branches for a few periods without the executor (no trace, no monitors). The registered environment is not stepped."""
        t_env0 = int(self.env.timestep)
        self.prep()
        self.groups47()
        self.dynfull = W.J6.A.P5W.X.P0.DynG(self)
        for _ in range(3):
            self.dynfull.step(np.array([0.0, 0.0, 0.01]), np.zeros(3), -1.0)
        self._exp52 = {"window_periods": int(cfg.get("periods", 25))}
        try:
            r = self.experiment52("harness", -1.0, False)
        finally:
            self._exp52, self.dynfull = None, None
        r.pop("series")
        r["B"].pop("hold_rows")
        return {"seed": self.seed, "environment_stepped": int(self.env.timestep) != t_env0, **r}, None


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
                g = Protect(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] in ("protect_check", "harness_check"):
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
