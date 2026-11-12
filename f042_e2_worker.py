#!/usr/bin/env python3
"""F042 E2: one full native-task attempt = E1e extraction + E2 Phase 0 placement (evaluation-only, uncommitted).

  python f042_e2_worker.py        JSON-lines protocol: init {seed}, carry_test, preflight, run, close    (robocasa env, Python 3.11)

Imports the UNCHANGED E2 Phase 0 worker (and through it E1e ... E0c v3).

Trajectory. Extraction: the E1e executor statements, unchanged (same grasp, waypoints, two-speed descent / lift, checkpoints,
thresholds, latched-hold stop handling). Placement (E2 Phase 0 profile, +19.5 cm):
  carry (fast cap) -> [carry_settle, only if the registered scratch test showed it helps] -> place_lower (slow cap, until the
  cup is 1.5 mm above the counter top) -> place_settle -> release -> clear (+3 cm) -> withdraw (fast cap) -> settle (20
  steps; cup stability, counter support and the native success predicate evaluated every step).

Horizon. This experiment uses a 1,050-step executor horizon instead of 750 (E2F["horizon_steps"]). The env is built exactly
as before (Gate: horizon=1_000_000, ignore_done=True; robosuite uses `horizon` only for its `done` flag), so control
frequency, physics and termination semantics are unchanged; the limit is enforced by the executor (no step is issued at env
step 1050). The registered E1e preflight is still evaluated against the 750-step values it was registered with. A success
here is NOT a success under the 750-step protocol.

Placement contact rules (all others unchanged):
  carry / carry_settle : retention + carried-cup clearance >= 1.8 cm; any cup contact stops.
  place_lower .. release: the cup may approach and touch ONLY the registered target counter-top geom; clearance of the cup
                         to everything else stays >= 1.8 cm; arm / finger / joint-margin / tracking monitors unchanged.
  after release        : any gripper-cup contact is a hard stop; the cup must stay put (<= 1 cm, <= 0.1 rad) and supported
                         by the target counter top.
"""
import hashlib
import importlib.util
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f042_e2p0_worker", ROOT / "f042_e2p0_worker.py")
P0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P0)
EW, DW, C, B, M, G, E1, E2 = P0.EW, P0.DW, P0.C, P0.B, P0.M, P0.G, P0.E1, P0.E2
axis_angle = G.axis_angle

E2F = {"horizon_steps": 1050, "previous_horizon_steps": 750, "dy_m": 0.195, "carry_settle_steps": 8, "carry_test_steps": [0, 8, 10],
       "carry_rule": "adopt the smallest tested hold whose place_lower peak tracking error is >= 1 mm below the no-hold case, provided min arm clearance is not more than 1 mm lower, "
                     "max grasp drift not more than 0.5 mm higher and max joint step not more than 0.002 rad higher than the no-hold case; otherwise no hold",
       "target_counter_geom": "counter_main_main_group_top_left_0", "support_loss_sustain_steps": 3, "cup_other_clear_stop_m": C.E1C["cup_clear_stop_m"],
       "e1e_result": "traces/f042_e1e_v1/e1e_seed_18.json", "p0_place": "traces/f042_e2p0_v1/place_seed_18.json", "scratch_vs_e1e_eef_tol_m": 0.005, "scratch_vs_e1e_phase_step_tol": 1, "scratch_vs_e1e_total_step_tol": 2,
       "evaluator_sha256": {"_check_success": "c1d8e8ef43204aa4ebc9a074b00092d2e623b11a3e58f864a503db31927f0a27", "check_obj_any_counter_contact": "50a222238b61318c06c579e7abf0fda0c9cd4a0e8f7a81d2c34269c169f5e545", "gripper_obj_far": "aa0e4c509572ee5fdaec1014c3df949ebc62d9972a698720a52748fee988fb86", "check_contact": "861dbd0d43a6e1f9341d4081445a45fe0f26852792de76873b6cf0a56d700713"},
       "fault_tests": {"cup_touches_other_fixture_while_lowering": [["place_lower", 10, "cup_contacts", ["distr_g2"]], "soft"],
                       "cup_near_other_fixture_while_lowering": [["place_lower", 10, "cup_clear_other_m", 0.01], "soft"],
                       "cup_contact_during_carry": [["carry", 20, "cup_contacts", ["counter_main_main_group_top_left_0"]], "soft"],
                       "carried_cup_clearance_during_carry": [["carry", 20, "cup_clear_m", 0.01], "soft"],
                       "robot_fixture_contact_during_carry": [["carry", 20, "robot_fixture_contacts", ["injected~fault"]], "hard"],
                       "gripper_recontact_after_release": [["clear", 5, "robot_cup_contacts", [{"geom": "gripper0_right_finger1_pad_collision", "gripper": True}]], "hard"],
                       "cup_displaced_after_release": [["withdraw", 10, "cup_pos", [0.5, -0.5, 0.95]], "soft"],
                       "cup_loses_support_after_release": [["withdraw", 10, "cup_contacts", []], "soft"]}}
CARRY, LOWER, REL, AFTER = ("carry", "carry_settle"), ("place_lower", "place_settle"), ("release",), ("clear", "withdraw", "settle")
PLACE = CARRY + LOWER + REL + AFTER
EW.E1E["hard_prefixes"] = EW.E1E["hard_prefixes"] + ["robot-cup recontact"]   # gripper touching the released cup: no further command


def set_horizon(h):
    E1["horizon_steps"] = h
    EW.E1E["horizon_steps"] = h


def _src_sha(f):
    return hashlib.sha256(inspect.getsource(f).encode()).hexdigest()


class E2full(P0.E2p0):
    dynfull = None
    in_place = False

    # ------------------------------------------------------------ backend and monitor dispatch
    def _dry_step(self, dpos, drot, grip):
        if self.dynfull is not None:
            self.dynfull.step(dpos, drot, grip)
        else:
            DW.E1d._dry_step(self, dpos, drot, grip)

    def observe(self, phase, *a):
        r = EW.E1e.observe(self, phase, *a)
        if self.in_place and (phase in PLACE or phase == EW.HOLD):
            d = self.x
            r["cup_clear_other_m"] = round(self._mind(d, self.tgt, self.obj_other_nt)[0], 5)
            r["native_reimpl"] = self.native(d)
            if not self.dry:
                r["native_env"] = bool(self.env._check_success())
            for i, (ph, after, field, val) in enumerate(self.faults):   # re-apply faults on the fields added here
                if phase == ph and self._fn.get(i, 0) > after and field in ("cup_clear_other_m",):
                    r[field] = val
        return r

    def check(self, r):
        if r["phase"] in PLACE:
            return self.place_check(r)
        return DW.E1d.check(self, r)     # extraction: E1c rules (arm-only rules on the arm-only backend)

    def place_check(self, r):
        ph, ov, tgt = r["phase"], self.over, E2F["target_counter_geom"]
        if r["robot_fixture_contacts"]:
            return f"non-target contact {r['robot_fixture_contacts'][:3]}"
        bad = [c["geom"] for c in r["robot_cup_contacts"] if not c["gripper"]]
        if bad:
            return f"robot-cup contact (non-gripper) {bad[:3]}"
        if ph == "release" and not r["robot_cup_contacts"]:
            self.released = True
        elif self.released and r["robot_cup_contacts"]:
            return f"robot-cup recontact after release ({[c['geom'] for c in r['robot_cup_contacts']][:2]})"
        other = [c for c in r["cup_contacts"] if c != tgt]
        if other:
            return f"cup contact with a non-target fixture {other[:3]}"
        if ph in CARRY and r["cup_contacts"]:
            return f"cup contact during the carry {r['cup_contacts'][:3]}"
        jm = np.array(r["joint_margins"])
        if jm.min() < E1["joint_margin_stop_rad"]:
            return f"joint margin {jm.min():.4f} rad < {E1['joint_margin_stop_rad']}"
        if r["arm_clear_m"] < E1["near_clear_stop_m"]:
            return f"clearance {r['arm_clear_m']:.4f} m < {E1['near_clear_stop_m']} ({r['arm_pair']})"
        if r["base_drift_m"] > E1["base_drift_stop_m"]:
            return f"base drift {r['base_drift_m']:.4f} m"
        if ph in CARRY and r["cup_clear_m"] < C.E1C["cup_clear_stop_m"]:
            return f"carried cup clearance {r['cup_clear_m']:.4f} m < {C.E1C['cup_clear_stop_m']} ({r['cup_pair']})"
        if ph in LOWER + REL and not self.released and r["cup_clear_other_m"] < E2F["cup_other_clear_stop_m"]:
            return f"carried cup clearance to non-target geometry {r['cup_clear_other_m']:.4f} m < {E2F['cup_other_clear_stop_m']}"
        if ph in CARRY + LOWER:
            if r["grasp_drift_m"] > E1["slip_stop_m"] or r["grasp_drift_rad"] > E1["slip_rot_stop_rad"]:
                return f"grasp slip: cup moved {r['grasp_drift_m']:.4f} m / {r['grasp_drift_rad']:.3f} rad in the hand"
            if r["finger_gap_m"] < E1["min_finger_gap_m"]:
                return f"fingers closed to {r['finger_gap_m']:.4f} m (cup lost)"
            ov["pads"] = ov["pads"] + 1 if len(r["pads"]) < 2 else 0
            if ov["pads"] >= E1["pad_loss_sustain_steps"]:
                return f"pad contact lost for {E1['pad_loss_sustain_steps']} steps"
        if self.placed is not None:
            dp = float(np.linalg.norm(np.array(r["cup_pos"]) - self.placed["pos"]))
            tilt = float(np.linalg.norm(axis_angle(DW._R(r["cup_quat"]) @ self.placed["R"].T)))
            r["cup_moved_since_place_m"], r["cup_tilt_since_place_rad"] = round(dp, 5), round(tilt, 5)
            if dp > E2["cup_disturb_m"] or tilt > E2["cup_tilt_rad"]:
                return f"cup disturbed after placement: {dp:.4f} m / {tilt:.3f} rad"
            if ph in AFTER:
                ov["support"] = ov.get("support", 0) + 1 if tgt not in r["cup_contacts"] else 0
                if ov["support"] >= E2F["support_loss_sustain_steps"]:
                    return f"cup lost counter support for {E2F['support_loss_sustain_steps']} steps"
        ov["te"] = ov["te"] + 1 if r["te_m"] > E1["te_near_stop_m"] else 0
        ov["rot"] = ov["rot"] + 1 if r["rot_err_rad"] > E1["rot_near_stop_rad"] else 0
        if ov["te"] >= E1["near_sustain_steps"]:
            return f"tracking error > {E1['te_near_stop_m']} m for {E1['near_sustain_steps']} steps"
        if ov["rot"] >= E1["near_sustain_steps"]:
            return f"orientation error > {E1['rot_near_stop_rad']} rad for {E1['near_sustain_steps']} steps"
        return None

    # ------------------------------------------------------------ the full-task executor (physical / scratch with cup and gripper)
    def extraction(self):
        """The E1e executor statements for the extraction (see E1e.sequence), on the physical or the full scratch backend."""
        P, d, b = self.P, self.x, self.obj_bid["obj"]
        grip = -1.0
        pg, Rg = P["segs"]["descend"]
        for name in M.FREE + ("descend",):
            self.track(name, *P["segs"][name], grip)
        self.grip = grip = 1.0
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
            self.checkpoint(cp, p, R)

    def placement(self):
        d, b = self.x, self.obj_bid["obj"]
        top = self.geo["counter"]["top_z"]
        e, Re, cs0 = self.eef(d), self.eef_R(d), self.cup_state(d)
        p1 = e + np.array([0.0, E2F["dy_m"], 0.0])
        p2 = p1 - np.array([0.0, 0.0, cs0["low_z"] - top - E2["drop_m"]])
        p3 = p2 + np.array([0.0, 0.0, E2["clear_dz_m"]])
        p4 = p3 + np.array(E2["withdraw"])
        self.in_place = True
        self.place_info = info = {"plan": {"start": M._l(e), "carry": M._l(p1), "place": M._l(p2), "clear": M._l(p3), "withdraw": M._l(p4), "quat": M._l(M._quat(Re)),
                                           "cup_low_z_at_start": cs0["low_z"], "counter_top_z": top, "cup_y_after_carry": [cs0["y"][0] + E2F["dy_m"], cs0["y"][1] + E2F["dy_m"]]},
                                  "release": {}, "settle": []}
        self.ctrack("carry", p1, Re, 1.0, E2["fast_cap_m"])
        if self.carry_settle:
            self.hold("carry_settle", p1, Re, 1.0, self.carry_settle)
        self.ctrack("place_lower", p2, Re, 1.0, E2["slow_cap_m"])
        self.hold("place_settle", p2, Re, 1.0, E2["place_settle_steps"])
        cs = self.cup_state(d)
        self.placed = {"pos": cs["pos"], "R": cs["R"]}
        last = self.trace[-1]
        info["release"]["before"] = {"t_env": last["t_env"], "cup_low_above_counter_m": cs["low_z"] - top, "cup_contacts": last["cup_contacts"], "pads": last["pads"],
                                     "grasp_drift_m": last["grasp_drift_m"], "grasp_drift_rad": last["grasp_drift_rad"], "finger_gap_m": last["finger_gap_m"], "cup_pos": last["cup_pos"]}
        self.grip = -1.0
        self.hold("release", p2, Re, -1.0, E2["release_steps"])
        rs = [t for t in self.trace if t["phase"] == "release"]
        info["release"]["during"] = {"pads_off_after_steps": next((i + 1 for i, t in enumerate(rs) if not t["robot_cup_contacts"]), None), "finger_gap_end_m": rs[-1]["finger_gap_m"],
                                     "max_cup_moved_m": max(t.get("cup_moved_since_place_m", 0) for t in rs), "max_cup_tilt_rad": max(t.get("cup_tilt_since_place_rad", 0) for t in rs),
                                     "cup_contacts_end": rs[-1]["cup_contacts"], "released": bool(self.released)}
        if not self.released:
            raise M.Stop("release failed: the gripper is still touching the cup at the end of the release")
        self.ctrack("clear", p3, Re, -1.0, E2["slow_cap_m"])
        self.ctrack("withdraw", p4, Re, -1.0, E2["fast_cap_m"])
        for _ in range(E2["settle_steps"]):
            self.hold("settle", p4, Re, -1.0, 1)
            t = self.trace[-1]
            info["settle"].append({"t_env": t["t_env"], "native_reimpl": t["native_reimpl"]["success"], "native_env": t.get("native_env"), "gripper_to_cup_m": t["native_reimpl"]["gripper_to_cup_m"],
                                   "cup_moved_m": t.get("cup_moved_since_place_m"), "cup_tilt_rad": t.get("cup_tilt_since_place_rad"), "cup_contacts": t["cup_contacts"]})

    def begin(self, dry):
        self.dry, self.beta, self._fn, self._inj_n, self.inject, self.park, self.dyn, self.in_place = dry, 0.0, {}, {}, None, False, None, False
        self.desc_zone = EW.E1E["descent_transition_z"] - float(self.P["segs"]["descend"][0][2])
        if dry:
            self.dynfull.reset()
            self.x, self.t = self.dynfull.d, 0
        else:
            self.dynfull = None
            self.x, self.t = self.d, int(self.env.timestep)
        d, b = self.x, self.obj_bid["obj"]
        self.trace, self.cps, self.phases = [], [], []
        self.over = {"te": 0, "rot": 0, "pads": 0}
        self.rel0, self.dry_rel, self.cupR_grasp, self.placed, self.released, self.grip, self.place_info = None, None, None, None, False, -1.0, None
        self.cup0, self.cup_low0, self.base0 = d.xpos[b].copy(), float(self.verts(d)[:, 2].min()), d.xpos[self.base_bid].copy()

    def finish(self, stop_exc, mode, n_ext):
        stop, hold = None, None
        if stop_exc is not None:
            last = self.trace[-1] if self.trace else None
            stop = {"reason": str(stop_exc), "phase": None if last is None else last["phase"], "k": None if last is None else last["k"], "t_env": None if last is None else last["t_env"],
                    "commanded": None if last is None else {"pos": last["cmd_pos"], "quat": last["cmd_quat"], "action_dpos": last["action_dpos"], "action_drot": last["action_drot"], "grip": last["grip"]},
                    "observed": last, "checkpoints_passed": [c["checkpoint"] for c in self.cps if c["passed"]]}
            if last is not None:
                hold = self.latched_stop(str(stop_exc), self.grip)
        ps = self.phase_stats()
        tr = self.trace
        jstep = {}
        for i in range(1, len(tr)):
            jstep[tr[i]["phase"]] = max(jstep.get(tr[i]["phase"], 0.0), float(np.max(np.abs(np.subtract(tr[i]["q"], tr[i - 1]["q"])))))
        ext_ok = bool(len(self.cps) == 5 and all(c["passed"] for c in self.cps))
        settle = (self.place_info or {}).get("settle", [])
        return {"mode": mode, "completed": stop is None, "stop": stop, "hold": hold, "checkpoints": self.cps, "phases": self.phases, "phase_stats": ps,
                "phase_steps": {k: v["steps"] for k, v in ps.items()}, "max_joint_step_rad_by_phase": jstep, "steps": len(tr), "t_env_end": self.t,
                "extraction_success": ext_ok, "extraction_steps": n_ext, "placement": self.place_info,
                "native_reimpl_all_settle_steps": bool(len(settle) == E2["settle_steps"] and all(s["native_reimpl"] for s in settle)),
                "native_reimpl_final": self.native(self.x), "cup_final": {k: (M._l(v) if isinstance(v, np.ndarray) and v.ndim == 1 else v) for k, v in self.cup_state(self.x).items() if k != "R"},
                "trace": tr}

    def sequence_full(self, dry):
        self.begin(dry)
        exc, n_ext = None, None
        try:
            self.extraction()
            n_ext = len(self.trace)
            if dry:
                self._snap = (self.dynfull.snapshot(), n_ext, list(self.cps), list(self.phases), self.rel0, self.cupR_grasp, self.t)
            self.placement()
        except M.Stop as s:
            exc = s
        return self.finish(exc, "scratch_full" if dry else "physical", n_ext)

    def placement_from_snapshot(self, faults=(), carry_settle=None):
        """Scratch only: restore the end-of-extraction state of the last scratch run and execute the placement."""
        snap, n_ext, cps, phases, rel0, cupR, t = self._snap
        self.dynfull.restore(snap)
        self.x, self.dry, self.t = self.dynfull.d, True, t
        self.trace, self.cps, self.phases = self.trace[:n_ext], list(cps), list(phases)
        self.over, self.rel0, self.cupR_grasp, self.placed, self.released, self.grip, self.place_info = {"te": 0, "rot": 0, "pads": 0}, rel0, cupR, None, False, 1.0, None
        self.faults, self._fn, self.in_place = tuple((f[0], f[1], f[2], f[3]) for f in faults), {}, False
        old = self.carry_settle
        if carry_settle is not None:
            self.carry_settle = carry_settle
        exc = None
        try:
            self.placement()
        except M.Stop as s:
            exc = s
        out = self.finish(exc, "scratch_placement", n_ext)
        self.faults, self.carry_settle = (), old
        return out

    def setup(self):
        self.prep()
        self.P = self.plan()
        self.carry_settle = E2F["carry_settle_steps"]
        tg = [g for g in self.counter_g if self.gname(g) == E2F["target_counter_geom"]]
        self.obj_other_nt = np.array([g for g in self.obj_other if g not in tg])
        return bool(tg)

    # ------------------------------------------------------------ op: carry_test (scratch)
    def carry_test(self):
        set_horizon(E2F["horizon_steps"])
        self.setup()
        self.dynfull = P0.DynG(self)
        base = self.sequence_full(True)
        out = {"extraction_success": base["extraction_success"], "extraction_steps": base["extraction_steps"], "rule": E2F["carry_rule"], "tests": {}}
        for n in E2F["carry_test_steps"]:
            r = self.placement_from_snapshot(carry_settle=n)
            ps = r["phase_stats"]
            pl = [t for t in r["trace"] if t["phase"] in PLACE]
            out["tests"][str(n)] = {"completed": r["completed"], "stop": None if r["stop"] is None else r["stop"]["reason"], "steps": r["steps"],
                                    "place_lower_peak_te_mm": ps.get("place_lower", {}).get("max_te_m", 0) * 1e3, "carry_peak_te_mm": ps.get("carry", {}).get("max_te_m", 0) * 1e3,
                                    "carry_settle_peak_te_mm": ps.get("carry_settle", {}).get("max_te_m", 0) * 1e3, "place_lower_steps": ps.get("place_lower", {}).get("steps"),
                                    "min_arm_clear_m": min(t["arm_clear_m"] for t in pl), "min_joint_margin_rad": min(min(t["joint_margins"]) for t in pl),
                                    "max_grasp_drift_m": max((t["grasp_drift_m"] for t in pl if t["phase"] in CARRY + LOWER), default=None),
                                    "max_joint_step_rad": max(v for k, v in r["max_joint_step_rad_by_phase"].items() if k in PLACE),
                                    "min_carried_cup_clear_m": min(t["cup_clear_m"] for t in pl if t["phase"] in CARRY), "native_all_settle": r["native_reimpl_all_settle_steps"]}
        b0 = out["tests"]["0"]
        pick = 0
        for n in E2F["carry_test_steps"][1:]:
            x = out["tests"][str(n)]
            if (x["completed"] and x["native_all_settle"] and b0["place_lower_peak_te_mm"] - x["place_lower_peak_te_mm"] >= 1.0 and x["min_arm_clear_m"] >= b0["min_arm_clear_m"] - 0.001
                    and x["max_grasp_drift_m"] <= b0["max_grasp_drift_m"] + 0.0005 and x["max_joint_step_rad"] <= b0["max_joint_step_rad"] + 0.002):
                pick = n
                break
        out["decision_carry_settle_steps"] = pick
        out["env_timestep"] = int(self.env.timestep)
        self.dynfull = None
        return out

    # ------------------------------------------------------------ preflight
    def preflight(self):
        t0 = time.time()
        set_horizon(E2F["previous_horizon_steps"])
        self.dynfull, self.in_place = None, False
        pf = EW.E1e.preflight(self)          # the registered E1e preflight (31 checks), against its registered 750-step values
        set_horizon(E2F["horizon_steps"])
        checks, detail = pf["checks"], pf["detail"]
        try:
            from robocasa.environments.kitchen.atomic.kitchen_pick_place import PickPlaceDrawerToCounter
            import robocasa.utils.object_utils as OU
            has_target = self.setup()
            ev = {"_check_success": _src_sha(PickPlaceDrawerToCounter._check_success), "check_obj_any_counter_contact": _src_sha(OU.check_obj_any_counter_contact),
                  "gripper_obj_far": _src_sha(OU.gripper_obj_far), "check_contact": _src_sha(type(self.env).check_contact)}
            detail["f_evaluator"] = {"sha256": ev, "task_class_uses_native_predicate": type(self.env)._check_success is PickPlaceDrawerToCounter._check_success,
                                     "native_success_at_reset": bool(self.env._check_success())}
            checks["F1_native_goal_evaluator_unchanged"] = bool(ev == E2F["evaluator_sha256"] and detail["f_evaluator"]["task_class_uses_native_predicate"] and not detail["f_evaluator"]["native_success_at_reset"])
            env = self.env
            detail["f_horizon"] = {"executor_horizon": E1["horizon_steps"], "latched_hold_horizon": EW.E1E["horizon_steps"], "env_horizon_arg": int(env.horizon), "env_ignore_done": bool(env.ignore_done),
                                   "control_freq": float(env.control_freq), "model_timestep": float(env.model_timestep), "substeps": int(round(env.control_timestep / env.model_timestep)),
                                   "env_timestep": int(env.timestep), "note": "robosuite uses horizon only for the done flag (environments/base.py); with ignore_done the env never terminates itself"}
            h = detail["f_horizon"]
            checks["F2_horizon_override_is_executor_only_and_env_unchanged"] = bool(h["executor_horizon"] == h["latched_hold_horizon"] == E2F["horizon_steps"] and h["env_ignore_done"]
                                                                                    and h["env_horizon_arg"] >= E2F["horizon_steps"] and h["control_freq"] == G.CONTROL_FREQ
                                                                                    and h["model_timestep"] == 0.002 and h["substeps"] == 25 and h["env_timestep"] == 0)
            checks["F3_target_counter_geom_exists"] = bool(has_target)
            # scratch replay of the recorded E1e run (open loop, incl. gripper)
            _, rep = self._replay()
            detail["f_replay"] = {k: rep[k] for k in ("terminal_state_restored", "max_eef_err_m", "max_cup_err_m", "max_finger_gap_err_m", "pad_state_matches_share", "terminal")}
            checks["F4_scratch_replay_reproduces_e1e_extraction"] = bool(rep["terminal_state_restored"])
            # full task, closed loop, scratch
            self.dynfull = P0.DynG(self)
            fr = self.sequence_full(True)
            e1e = json.loads((ROOT / E2F["e1e_result"]).read_text())["physical"]
            n = fr["extraction_steps"] or 0
            eef_err = max((float(np.linalg.norm(np.subtract(a["eef"], b_["eef"]))) for a, b_ in zip(fr["trace"][:n], e1e["trace"])), default=None)
            ext_steps = {k: v for k, v in fr["phase_steps"].items() if k not in PLACE}
            pl = [t for t in fr["trace"] if t["phase"] in PLACE]
            ps = fr["phase_stats"]
            detail["f_full_scratch"] = {"completed": fr["completed"], "stop": None if fr["stop"] is None else {k: fr["stop"][k] for k in ("reason", "phase", "k")}, "steps": fr["steps"],
                                        "reserve": E2F["horizon_steps"] - fr["steps"], "phase_steps": fr["phase_steps"], "extraction_steps": n, "extraction_phase_steps_e1e_physical": e1e["phase_steps"],
                                        "extraction_phase_step_diff_vs_e1e_physical": {k: ext_steps.get(k, 0) - v for k, v in e1e["phase_steps"].items() if ext_steps.get(k, 0) != v},
                                        "extraction_phases_match_e1e_physical": bool(set(ext_steps) == set(e1e["phase_steps"]) and all(abs(ext_steps[k] - v) <= E2F["scratch_vs_e1e_phase_step_tol"] for k, v in e1e["phase_steps"].items())
                                                                                     and abs(n - len(e1e["trace"])) <= E2F["scratch_vs_e1e_total_step_tol"]),
                                        "max_eef_diff_vs_e1e_physical_m": eef_err, "checkpoints": {c["checkpoint"]: c["passed"] for c in fr["checkpoints"]},
                                        "native_reimpl_all_settle_steps": fr["native_reimpl_all_settle_steps"], "release": None if not fr["placement"] else fr["placement"]["release"],
                                        "plan": None if not fr["placement"] else fr["placement"]["plan"], "carry_settle_steps": self.carry_settle,
                                        "placement_min_arm_clear_m": min((t["arm_clear_m"] for t in pl), default=None), "placement_min_joint_margin_rad": min((min(t["joint_margins"]) for t in pl), default=None),
                                        "carry_min_cup_clear_m": min((t["cup_clear_m"] for t in pl if t["phase"] in CARRY), default=None),
                                        "lower_min_cup_clear_other_m": min((t["cup_clear_other_m"] for t in pl if t["phase"] in LOWER), default=None),
                                        "place_lower_peak_te_mm": ps.get("place_lower", {}).get("max_te_m", 0) * 1e3, "max_te_mm": max(s["max_te_m"] for s in ps.values()) * 1e3,
                                        "cup_moved_end_m": pl[-1].get("cup_moved_since_place_m") if pl else None, "cup_tilt_end_rad": pl[-1].get("cup_tilt_since_place_rad") if pl else None}
            x = detail["f_full_scratch"]
            checks["F5_full_task_completes_in_scratch_with_native_success"] = bool(fr["completed"] and fr["extraction_success"] and fr["native_reimpl_all_settle_steps"])
            checks["F5_scratch_extraction_matches_e1e_physical"] = bool(x["extraction_phases_match_e1e_physical"] and eef_err is not None and eef_err <= E2F["scratch_vs_e1e_eef_tol_m"])
            checks["F5_predicted_steps_within_horizon"] = bool(fr["steps"] <= E2F["horizon_steps"])
            # contact-phase rules: injected invalid contacts
            ft = {}
            if fr["extraction_success"]:
                for label, (fault, cls) in E2F["fault_tests"].items():
                    r = self.placement_from_snapshot(faults=[fault])
                    first = next((t["k"] for t in r["trace"] if t.get("injected")), None)
                    st, h_ = r["stop"], r["hold"]
                    hrec = [t for t in r["trace"] if t["phase"] == EW.HOLD]
                    ft[label] = {"fault": fault, "expected_class": cls, "first_injected_k": first, "stop": None if st is None else {k: st[k] for k in ("reason", "phase", "k")},
                                 "steps_to_stop": None if (st is None or first is None) else st["k"] - first + 1,
                                 "hold": None if h_ is None else {k: h_.get(k) for k in ("class", "invoked", "steps", "stabilised", "terminated", "max_disp_m", "max_cmd_m", "max_cmd_rad", "min_arm_clear_m")},
                                 "hold_records": len(hrec), "all_hold_steps_monitored": all(t.get("hold_checked") for t in hrec)}
                    f = ft[label]
                    f["ok"] = bool(st is not None and st["phase"] == fault[0] and f["steps_to_stop"] is not None and f["steps_to_stop"] <= E2F["support_loss_sustain_steps"]
                                   and h_["class"] == cls and ((cls == "hard" and not h_["invoked"] and f["hold_records"] == 0) or
                                                                 (cls == "soft" and h_["invoked"] and h_["terminated"] is None and f["all_hold_steps_monitored"]
                                                                  and h_["max_cmd_m"] <= EW.E1E["cmd_max_m"] and h_["max_cmd_rad"] <= EW.E1E["cmd_max_rad"])))
            detail["f_fault_tests"] = ft
            checks["F6_contact_phase_rules_detect_injected_invalid_contacts"] = bool(len(ft) == len(E2F["fault_tests"]) and all(f["ok"] for f in ft.values()))
        except Exception:
            detail["f_error"] = traceback.format_exc()
            checks["F0_no_preflight_error"] = False
        finally:
            self.dynfull, self.faults = None, ()
        checks["P3_live_state_untouched_by_preflight"] = bool(int(self.env.timestep) == 0 and np.allclose(self.d.qpos[self.qadr], detail["controller"]["q_now"], atol=1e-5))
        pf["checks"] = {k: bool(v) for k, v in checks.items()}
        pf["passed"] = all(pf["checks"].values())
        pf["e2_constants"], pf["e2p0_constants"], pf["worker_sha256"] = E2F, E2, M._sha(__file__)
        pf["wall_s"] = round(time.time() - t0, 1)
        return pf

    def run_e2(self):
        pf = self.preflight()
        res = {"seed": self.seed, "preflight": pf, "executed": False, "physical": None}
        if not pf["passed"]:
            res["outcome"] = "preflight_failed_no_motion"
            return res
        set_horizon(E2F["horizon_steps"])
        t0 = time.time()
        res["executed"] = True
        res["physical"] = ph = self.sequence_full(False)
        ph["wall_s"] = round(time.time() - t0, 1)
        ph["native_task_success"] = bool(self.env._check_success())
        settle = (ph["placement"] or {}).get("settle", [])
        ph["native_env_all_settle_steps"] = bool(len(settle) == E2["settle_steps"] and all(s["native_env"] for s in settle))
        ph["native_reimpl_agrees_with_env"] = bool(all(s["native_env"] == s["native_reimpl"] for s in settle))
        ph["env_timestep_end"] = int(self.env.timestep)
        ph["horizon"] = {"used": E2F["horizon_steps"], "remaining": E2F["horizon_steps"] - int(self.env.timestep), "previous_protocol": E2F["previous_horizon_steps"],
                         "within_previous_protocol": bool(int(self.env.timestep) <= E2F["previous_horizon_steps"])}
        res["outcome"] = "native_task_success" if (ph["completed"] and ph["native_task_success"]) else ("stopped" if not ph["completed"] else "completed_without_native_success")
        return res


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
                g, res = E2full(req["seed"], M.D.E0D["group"]), None
            elif req["op"] == "carry_test":
                res = g.carry_test()
            elif req["op"] == "preflight":
                res = g.preflight()
            elif req["op"] == "run":
                res = g.run_e2()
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
