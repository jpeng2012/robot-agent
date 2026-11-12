#!/usr/bin/env python3
"""F042 E1e: one conditional physical attempt with the E1d executor changes (evaluation-only, uncommitted).

  python f042_e1e_worker.py        JSON-lines protocol: init {seed}, preflight, run, close      (robocasa env, Python 3.11)

Imports the UNCHANGED E1d worker (and through it E1c, E1b, E1a, E0d, E0c v3). Same registered E0d grasp, waypoints, budgets,
thresholds and checkpoints. Only three executor changes (E1d registration):
  1. latched end-effector hold at a stop: the pose measured at the stop is latched and every hold step commands
     delta = latched pose - measured pose through the existing delta OSC interface (bounded by the controller's own
     0.05 m / 0.5 rad action limits); the hold is monitored and ends when the hand AND the joints have settled, or at the hold limit / horizon
     (then it is reported as not stabilised);
  2. descent: 15 mm command cap above grip-site z = 0.92 m, the registered 4 mm cap below;
  3. final lift: 4 mm cap for the first 4 cm, then 15 mm (E1b/E1c rule).

Stop handling. Registered violations are split by what is safe to do next:
  soft (tracking, stall, budget, checkpoint, slip / pad loss / cup lost, cup disturbed, cup contact, carried-cup clearance)
       -> trajectory progression stops, latched hold with safety monitoring every step;
  hard (robot contact with a non-target geom or non-gripper contact with the cup, arm clearance, joint margin, base drift,
       horizon) -> no further command is issued (the simulator is not stepped again). The same applies if a hard
       monitor trips during a latched hold.
A stop is reported as stabilised only if the hand stayed at the latched pose AND the joints stopped moving AND no hard
monitor tripped for the last SETTLE_STEPS hold steps. No retry, no resume, no replanning.

The executor (`sequence`) runs on three backends with identical tracker, monitors, checkpoints and stop handling:
  physical (env.step), scratch dynamic simulation (E1d's validated OSC re-implementation; arm only, cup parked after the
  grasp point) and the kinematic response model of E1b (cup carried rigidly). Preflight uses the last two only.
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
_spec = importlib.util.spec_from_file_location("f042_e1d_worker", ROOT / "f042_e1d_worker.py")
DW = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(DW)
C, B, M, G, E1 = DW.C, DW.B, DW.M, DW.G, DW.E1
axis_angle = G.axis_angle

E1E = {"descent_transition_z": 0.92, "fast_segments": ["descend", "lift"], "lift_slow_zone_m": 0.04, "horizon_steps": E1["horizon_steps"],
       "hold_max_steps": 120, "hold_min_steps": 20, "settle_steps": 10, "settle_hand_step_m": 1e-4, "settle_joint_step_rad": 2e-3, "settle_disp_m": 1e-3,
       "cmd_max_m": 0.05, "cmd_max_rad": 0.5,
       "hard_prefixes": ["non-target contact", "robot-cup contact", "joint margin", "clearance", "base drift", "official horizon"],
       "e1d": {"replay": "traces/f042_e1d_v1/replay_seed_18.json", "descent": "traces/f042_e1d_v1/descent_seed_18.json", "candidate": "z0.92", "lift": "lift_two_speed",
               "predicted_steps": 669, "predicted_reserve": 81},
       "reference_q": "traces/f042_e1c_v1/e1c_seed_18.json", "replay_eef_tol_m": 0.002, "replay_drift_tol_m": 0.001,
       "fault_tests": {"soft_tracking_descend_fast": [["descend_fast", 20, "te_m", 0.02]], "soft_tracking_lift_fast": [["lift_fast", 10, "te_m", 0.02]],
                       "hard_clearance_descend": [["descend", 30, "arm_clear_m", 0.017]],
                       "hard_during_hold": [["descend_fast", 20, "te_m", 0.02], ["latched_hold", 5, "joint_margins", 0.04]]},
       "fault_hold_peak_max_m": 0.005, "cmd_record_tol_m": 2e-5}
HOLD = "latched_hold"


class E1e(DW.E1d):
    fast = tuple(E1E["fast_segments"])
    dyn = None
    faults = ()
    park = False

    # ------------------------------------------------------------ telemetry and (dry-run only) fault injection
    def observe(self, phase, *a):
        r = super().observe(phase, *a)
        r["qd"] = M._l(self.x.qvel[self.vadr])
        r["steps_remaining"] = E1E["horizon_steps"] - self.t
        for i, (ph, after, field, val) in enumerate(self.faults):
            assert self.dry, "fault injection is a dry-run facility"
            if phase == ph:
                self._fn[i] = self._fn.get(i, 0) + 1
                if self._fn[i] > after:
                    r["injected"] = field
                    r[field] = ([val] + r[field][1:]) if field == "joint_margins" else val
        return r

    # ------------------------------------------------------------ hold monitor (hard rules only; the rest is recorded)
    def hold_check(self, r, free):
        if r["robot_fixture_contacts"]:
            return f"non-target contact {r['robot_fixture_contacts'][:3]}"
        bad = [c["geom"] for c in r["robot_cup_contacts"] if not (c["gripper"] and r["grip"] > 0)]
        if bad and not self.park:
            return f"robot-cup contact {bad[:3]}"
        jm = np.array(r["joint_margins"])
        if jm.min() < E1["joint_margin_stop_rad"]:
            return f"joint margin {jm.min():.4f} rad < {E1['joint_margin_stop_rad']}"
        thr = E1["free_clear_stop_m"] if free else E1["near_clear_stop_m"]
        if r["arm_clear_m"] < thr:
            return f"clearance {r['arm_clear_m']:.4f} m < {thr} ({r['arm_pair']})"
        if r["base_drift_m"] > E1["base_drift_stop_m"]:
            return f"base drift {r['base_drift_m']:.4f} m"
        return None

    def latched_stop(self, reason, grip):
        """After a Stop: hard -> no further step; soft -> monitored latched hold. Returns the hold summary."""
        last = self.trace[-1]
        hard = any(reason.startswith(p) for p in E1E["hard_prefixes"])
        out = {"class": "hard" if hard else "soft", "invoked": False, "steps": 0, "stabilised": False, "terminated": None, "end": None}
        if hard:
            out["end"] = out["terminated"] = "hard violation: no further command issued"
            return out
        d = self.x
        pL, RL = self.eef(d), self.eef_R(d)
        free = last["phase"] in M.FREE
        out.update({"invoked": True, "latched_eef": M._l(pL), "latched_quat": M._l(M._quat(RL)), "stop_phase": last["phase"]})
        disp, hs, js, cmd, quiet, qp, pp = [], [], [], [], 0, np.array(last["q"]), np.array(last["eef"])
        clr, mg, viol_free = [], [], 0
        for i in range(E1E["hold_max_steps"]):
            if not self.dry and int(self.env.timestep) >= E1E["horizon_steps"]:
                out["end"] = out["terminated"] = "horizon reached during the hold"
                break
            p, R = self.eef(d), self.eef_R(d)
            dp, dr = pL - p, axis_angle(RL @ R.T)
            n1, n2 = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
            if n1 > E1E["cmd_max_m"]:
                dp = dp / n1 * E1E["cmd_max_m"]
            if n2 > E1E["cmd_max_rad"]:
                dr = dr / n2 * E1E["cmd_max_rad"]
            cmd.append([min(n1, E1E["cmd_max_m"]), min(n2, E1E["cmd_max_rad"])])
            r = self.step(dp, dr, grip, HOLD, pL, RL, (pL, pL), RL, monitor=False)
            hv = self.hold_check(r, free)
            r["hold_checked"], r["hold_violation"] = True, hv
            q, e = np.array(r["q"]), np.array(r["eef"])
            disp.append(float(np.linalg.norm(e - pL)))
            hs.append(float(np.linalg.norm(e - pp)))
            js.append(float(np.max(np.abs(q - qp))))
            clr.append(r["arm_clear_m"])
            mg.append(min(r["joint_margins"]))
            qp, pp = q, e
            if hv:
                out["end"] = out["terminated"] = f"hard violation during the hold: {hv}"
                break
            viol_free += 1
            ok = hs[-1] < E1E["settle_hand_step_m"] and js[-1] < E1E["settle_joint_step_rad"] and disp[-1] < E1E["settle_disp_m"]
            quiet = quiet + 1 if ok else 0
            if i + 1 >= E1E["hold_min_steps"] and quiet >= E1E["settle_steps"]:
                out["stabilised"], out["end"] = True, "hand and joints settled at the latched pose with no hard violation"
                break
        else:
            out["end"] = "hold step limit reached without settling"
        tail = self.trace[-1]
        out.update({"steps": len(disp), "max_disp_m": max(disp, default=None), "step_of_max": (int(np.argmax(disp)) + 1) if disp else None,
                    "final_disp_m": disp[-1] if disp else None, "max_cmd_m": max((c[0] for c in cmd), default=None), "max_cmd_rad": max((c[1] for c in cmd), default=None),
                    "max_joint_step_rad": max(js, default=None), "final_joint_step_rad": js[-1] if js else None, "final_hand_step_m": hs[-1] if hs else None,
                    "min_arm_clear_m": min(clr, default=None), "min_joint_margin_rad": min(mg, default=None),
                    "cup_at_end": {"pads": tail["pads"], "grasp_drift_m": tail["grasp_drift_m"], "cup_contacts": tail["cup_contacts"], "cup_clear_m": tail["cup_clear_m"],
                                   "finger_gap_m": tail["finger_gap_m"]}})
        return out

    # ------------------------------------------------------------ the executor (physical / scratch dynamic / kinematic model)
    def sequence(self, dry, beta=0.0):
        import mujoco
        P = self.P
        mode = "physical" if not dry else ("dynamic" if self.dyn is not None else "kinematic")
        self.dry, self.beta, self._fn, self._inj_n = dry, beta, {}, {}
        self.desc_zone = E1E["descent_transition_z"] - float(P["segs"]["descend"][0][2])
        self.park = False
        if mode == "kinematic":
            self.x = mujoco.MjData(self.m)
            self.x.qpos[:], self.x.qvel[:] = self.d.qpos, 0.0
            mujoco.mj_forward(self.m, self.x)
            self.t, self.md, self.mw = 0, np.zeros(3), np.zeros(3)
        elif mode == "dynamic":
            self.dyn.reset()
            self.x, self.t = self.dyn.d, 0
        else:
            self.x, self.t = self.d, int(self.env.timestep)
        d, b = self.x, self.obj_bid["obj"]
        arm_only = mode == "dynamic"
        self.trace, self.cps, self.phases = [], [], []
        self.over = {"te": 0, "rot": 0, "pads": 0}
        self.rel0, self.dry_rel, self.cupR_grasp = None, None, None
        self.cup0, self.cup_low0, self.base0 = d.xpos[b].copy(), float(self.verts(d)[:, 2].min()), d.xpos[self.base_bid].copy()
        stop, hold, grip = None, None, -1.0
        pg, Rg = P["segs"]["descend"]
        try:
            for name in M.FREE + ("descend",):
                self.track(name, *P["segs"][name], grip)
            if arm_only:
                self.hold("grasp_hold", pg, Rg, grip, E1["close_steps"] + E1["verify_steps"])
                self.park = True
            else:
                grip = 1.0
                self.hold("close", pg, Rg, grip, E1["close_steps"])
                e, Re = self.eef(d), self.eef_R(d)
                self.rel0 = (Re.T @ (d.xpos[b] - e), Re.T @ d.xmat[b].reshape(3, 3))
                self.cupR_grasp = d.xmat[b].reshape(3, 3).copy()
                self.hold("verify", pg, Rg, grip, E1["verify_steps"])
                self.checkpoint("grasp", pg, Rg)
            for seg, cp in M.CHECKPOINTS:
                p, R = P["segs"][seg]
                self.track(seg, p, R, grip)
                self.hold("cp_" + cp, p, R, grip, E1["checkpoint_hold_steps"])
                if not arm_only:
                    self.checkpoint(cp, p, R)
        except M.Stop as s:
            last = self.trace[-1] if self.trace else None
            stop = {"reason": str(s), "phase": None if last is None else last["phase"], "k": None if last is None else last["k"],
                    "t_env": None if last is None else last["t_env"],
                    "commanded": None if last is None else {"pos": last["cmd_pos"], "quat": last["cmd_quat"], "action_dpos": last["action_dpos"],
                                                            "action_drot": last["action_drot"], "grip": last["grip"]},
                    "observed": last, "checkpoints_passed": [c["checkpoint"] for c in self.cps if c["passed"]]}
            if last is not None:
                hold = self.latched_stop(str(s), grip)
        n_motion = len([t for t in self.trace if t["phase"] != HOLD])
        return {"mode": mode + ("" if mode != "kinematic" else ("_posture" if beta else "_no_posture")), "completed": stop is None, "stop": stop, "hold": hold,
                "checkpoints": self.cps, "phases": self.phases, "phase_stats": self.phase_stats(), "steps": len(self.trace), "motion_steps": n_motion,
                "phase_steps": {k: v["steps"] for k, v in self.phase_stats().items()}, "t_env_end": self.t, "trace": self.trace}

    # ------------------------------------------------------------ preflight
    def preflight(self):
        t0 = time.time()
        self.dyn, self.faults = None, ()
        pf = super().preflight()          # E1c: P1-P4, C1-C4 on the kinematic backend, now through this executor and schedule
        checks, detail = pf["checks"], pf["detail"]
        # E1: live reset = registered seed-18 scene and robot configuration
        ref = json.loads((ROOT / E1E["reference_q"]).read_text())["preflight"]
        rec = json.loads((ROOT / E1["record"]).read_text())
        q_now = self.d.qpos[self.qadr].copy()
        dq = float(np.max(np.abs(q_now - np.array(ref["detail"]["controller"]["q_now"]))))
        tg = max(abs(self.tg[k] - rec["tight"][k]) for k in ("top_z", "bottom_z", "length_m", "width_m", "y_min", "y_max"))
        opn = max(abs(self.op[k] - rec["opening"][k]) for k in ("counter_lip_y", "counter_lip_underside_z", "front_panel_inner_y", "front_panel_top_z"))
        detail["e1e_scene"] = {"max_abs_q_diff_vs_e1c_reset": dq, "cup_extent_diff_vs_e0d_m": tg, "opening_diff_vs_e0d_m": opn, "model": self.geo["object"]["model"],
                               "base": self.geo["base"], "seed": self.seed}
        checks["E1_live_reset_matches_registered_scene_and_robot"] = bool(dq <= 2e-5 and tg <= 1e-9 and opn <= 1e-9 and self.geo["object"]["model"] == rec["model"] and self.seed == 18)
        # E2: E1d controller-replay assumptions
        rp = self.replay()
        reg = json.loads((ROOT / E1E["e1d"]["replay"]).read_text())
        same_ctrl = {k: v for k, v in rp["controller"].items()} == {k: v for k, v in reg["controller"].items()}
        cmp = {n: {"max_eef_err_m": rp[n]["max_eef_err_m"], "registered_max_eef_err_m": reg[n]["max_eef_err_m"], "drift_sim_m": rp[n]["stopped_hold_drift_simulated_m"],
                   "drift_recorded_m": rp[n]["stopped_hold_drift_recorded_m"]} for n in ("e1a", "e1c")}
        detail["e1e_replay"] = {"controller_identical_to_e1d": same_ctrl, "controller": rp["controller"], "comparison": cmp}
        checks["E2_controller_configuration_identical_to_e1d"] = bool(same_ctrl)
        checks["E2_replay_reproduces_recorded_telemetry"] = bool(all(c["max_eef_err_m"] <= E1E["replay_eef_tol_m"] and abs(c["max_eef_err_m"] - c["registered_max_eef_err_m"]) <= 1e-6
                                                                    and abs(c["drift_sim_m"] - c["drift_recorded_m"]) <= E1E["replay_drift_tol_m"] for c in cmp.values()))
        # E3: this executor on the scratch dynamic simulation reproduces the registered E1d schedule
        dsc = json.loads((ROOT / E1E["e1d"]["descent"]).read_text())["candidates"][E1E["e1d"]["candidate"]]
        exp = {k: v["steps"] for k, v in dsc["phase_stats"].items()}
        exp.update({k: v["steps"] for k, v in dsc["post_grasp"][E1E["e1d"]["lift"]]["phase_stats"].items()})
        self.dyn = DW.Dyn(self)
        try:
            dr = self.sequence(True)
            tr = dr["trace"]
            fast_z = [t["eef"][2] for t in tr if t["phase"] == "descend_fast"]
            slow_first = next((t for t in tr if t["phase"] == "descend"), None)
            mx = lambda names, f: max((f(t) for t in tr if t["phase"] in names), default=None)
            detail["e1e_dynamic_rehearsal"] = {"completed": dr["completed"], "stop": None if dr["stop"] is None else {k: dr["stop"][k] for k in ("reason", "phase", "k")},
                                               "steps": dr["steps"], "phase_steps": dr["phase_steps"], "registered_phase_steps": exp,
                                               "lowest_site_z_at_fast_cap": min(fast_z, default=None), "first_slow_step_site_z": None if slow_first is None else slow_first["eef"][2],
                                               "max_cmd_step_fast_m": mx(("descend_fast", "lift_fast"), lambda t: float(np.linalg.norm(t["action_dpos"]))),
                                               "max_cmd_step_slow_near_m": mx(("descend", "lift_off", "reorient", "slide", "lift"), lambda t: float(np.linalg.norm(t["action_dpos"]))),
                                               "min_arm_clear_m": min(s["min_arm_clear_m"] for k, s in dr["phase_stats"].items() if k not in M.FREE),
                                               "min_joint_margin_rad": min(s["min_joint_margin_rad"] for s in dr["phase_stats"].values()),
                                               "max_te_m": max(s["max_te_m"] for s in dr["phase_stats"].values())}
            x = detail["e1e_dynamic_rehearsal"]
            checks["E3_dynamic_rehearsal_completes"] = bool(dr["completed"])
            checks["E3_phase_steps_equal_registered_e1d_schedule"] = bool(dr["phase_steps"] == exp and dr["steps"] == E1E["e1d"]["predicted_steps"])
            checks["E3_speed_schedule_as_registered"] = bool(x["lowest_site_z_at_fast_cap"] is not None and x["lowest_site_z_at_fast_cap"] > E1E["descent_transition_z"] - 0.005
                                                             and x["max_cmd_step_fast_m"] <= B.E1B["fast_step_m"] + E1E["cmd_record_tol_m"] and x["max_cmd_step_slow_near_m"] <= E1["near_max_step_m"] + E1E["cmd_record_tol_m"])
            # E4: monitors and stop behaviour of this executor (scratch dynamic simulation, injected faults)
            ft = {}
            for label, faults in E1E["fault_tests"].items():
                self.faults = tuple(tuple(f) for f in faults)
                r = self.sequence(True)
                self.faults = ()
                trr, st, h = r["trace"], r["stop"], r["hold"]
                first = next((t["k"] for t in trr if t.get("injected")), None)
                hrec = [t for t in trr if t["phase"] == HOLD]
                ft[label] = {"faults": faults, "first_injected_k": first, "stop": None if st is None else {k: st[k] for k in ("reason", "phase", "k")},
                             "steps_to_stop": None if (st is None or first is None) else st["k"] - first + 1, "hold": h,
                             "hold_records": len(hrec), "all_hold_steps_monitored": all(t.get("hold_checked") for t in hrec),
                             "records_after_stop_without_hold": len(trr) - 1 - (st["k"] if st else 0) - len(hrec)}
            detail["e1e_fault_tests"] = ft
            a, b_, c, d_ = (ft[k] for k in ("soft_tracking_descend_fast", "soft_tracking_lift_fast", "hard_clearance_descend", "hard_during_hold"))
            # a soft stop must invoke the hold, monitor every hold step, keep commands and hand displacement bounded and trip no hard monitor;
            # it must end either settled ("stabilised") or at the hold limit with stabilised False (joints still settling is reported, never hidden)
            def soft_ok(f, ph):
                h = f["hold"]
                behaved = bool(f["stop"] and f["stop"]["phase"] == ph and f["steps_to_stop"] == E1["near_sustain_steps"] and h["invoked"] and h["terminated"] is None
                               and f["all_hold_steps_monitored"] and h["max_disp_m"] <= E1E["fault_hold_peak_max_m"] and h["final_disp_m"] <= E1E["settle_disp_m"]
                               and h["max_cmd_m"] <= E1E["cmd_max_m"] and h["max_cmd_rad"] <= E1E["cmd_max_rad"] and h["steps"] <= E1E["hold_max_steps"])
                honest = bool(h["stabilised"] == (h["final_joint_step_rad"] < E1E["settle_joint_step_rad"] and h["steps"] < E1E["hold_max_steps"]) or
                              (not h["stabilised"] and h["steps"] == E1E["hold_max_steps"]))
                return behaved and honest
            checks["E4_soft_stop_invokes_monitored_bounded_latched_hold"] = soft_ok(a, "descend_fast") and soft_ok(b_, "lift_fast")
            checks["E4_descent_soft_stop_stabilises_hand_and_joints"] = bool(a["hold"]["stabilised"])
            detail["e1e_hold_settling"] = {k: {"steps": f["hold"]["steps"], "stabilised": f["hold"]["stabilised"], "end": f["hold"]["end"], "final_joint_step_rad": f["hold"].get("final_joint_step_rad"),
                                               "max_joint_step_rad": f["hold"].get("max_joint_step_rad")} for k, f in ft.items() if f["hold"]["invoked"]}
            checks["E4_hard_stop_issues_no_further_command"] = bool(c["stop"] and c["steps_to_stop"] == 1 and not c["hold"]["invoked"] and c["hold_records"] == 0
                                                                    and c["records_after_stop_without_hold"] == 0 and c["hold"]["terminated"])
            checks["E4_hard_violation_during_hold_terminates_immediately"] = bool(d_["hold"]["invoked"] and d_["hold"]["terminated"] and not d_["hold"]["stabilised"]
                                                                                  and d_["hold_records"] == faults_after(E1E["fault_tests"]["hard_during_hold"]) and d_["all_hold_steps_monitored"])
            checks["E4_stop_commands_bounded"] = bool(all((f["hold"].get("max_cmd_m") or 0) <= E1E["cmd_max_m"] and (f["hold"].get("max_cmd_rad") or 0) <= E1E["cmd_max_rad"] for f in ft.values()))
            detail["e1e_horizon"] = {"predicted_steps": dr["steps"], "predicted_reserve": E1E["horizon_steps"] - dr["steps"], "hold_max_steps": E1E["hold_max_steps"],
                                     "horizon": E1E["horizon_steps"], "hard_limit": "no step is issued at env step 750 (motion or hold); a hold is cut short by the horizon"}
            checks["E5_predicted_horizon_and_reserve_as_registered"] = bool(dr["steps"] == E1E["e1d"]["predicted_steps"] and E1E["horizon_steps"] - dr["steps"] == E1E["e1d"]["predicted_reserve"])
        except Exception:
            detail["e1e_error"] = traceback.format_exc()
            checks["E3_dynamic_rehearsal_completes"] = False
        finally:
            self.dyn, self.faults, self.park = None, (), False
        checks["P3_live_state_untouched_by_preflight"] = bool(int(self.env.timestep) == 0 and np.allclose(self.d.qpos[self.qadr], q_now, atol=1e-9)
                                                              and np.allclose(self.d.qpos[self.qadr], detail["controller"]["q_now"], atol=1e-5))
        pf["checks"] = {k: bool(v) for k, v in checks.items()}
        pf["passed"] = all(pf["checks"].values())
        pf["e1e_constants"], pf["worker_sha256"] = E1E, M._sha(__file__)
        pf["wall_s"] = round(time.time() - t0, 1)
        return pf

    def run_e1e(self):
        pf = self.preflight()
        res = {"seed": self.seed, "preflight": pf, "executed": False, "physical": None}
        if not pf["passed"]:
            res["outcome"] = "preflight_failed_no_motion"
            return res
        t0 = time.time()
        self.dyn, self.faults = None, ()
        res["executed"] = True
        res["physical"] = ph = self.sequence(False)
        ph["wall_s"] = round(time.time() - t0, 1)
        ph["extraction_success"] = bool(ph["completed"] and len(ph["checkpoints"]) == 5 and all(c["passed"] for c in ph["checkpoints"]))
        ph["native_task_success"] = bool(self.env._check_success())
        ph["env_timestep_end"] = int(self.env.timestep)
        res["outcome"] = "extraction_complete" if ph["extraction_success"] else "stopped"
        return res


def faults_after(faults):
    return faults[-1][1] + 1


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "init":
                assert int(req["seed"]) == E1["seed"], "registered for seed 18 only"
                g, res = E1e(req["seed"], M.D.E0D["group"]), None
            elif req["op"] == "preflight":
                res = g.preflight()
            elif req["op"] == "run":
                res = g.run_e1e()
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
