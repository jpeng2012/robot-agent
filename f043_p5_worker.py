#!/usr/bin/env python3
"""F043 Phase 5: pitch-assisted extraction, scratch dynamic feasibility (evaluation-only, uncommitted; NO registered episode).

  python f043_p5_worker.py        JSON-lines protocol: init {seed}, trial {candidate}, close      (robocasa env, Python 3.11)

Imports the UNCHANGED F042 E2 worker (executor, monitors, scratch dynamic simulation with gripper) and the UNCHANGED F043
Phase 4 worker (only for the registered path constructors). The registered environment is built and reset, never stepped.

One trial = one registered candidate (grasp + path), one attempt:
  preflight (kinematic, scratch): grasp rebuilt from the Phase 1 record and re-checked (L1-L3); the extraction path re-checked by
     the F042 swept-path checker and compared with the Phase 3/4 record; the complete joint-space path (approach + extraction)
     reconstructed by IK continuation and tested for continuity and predicted per-step joint motion. Any failure -> no dynamics.
  dynamics (scratch, F042 OSC + gripper simulation): approach, close, verify (grasp checkpoint), then the registered extraction.

Executor extension (the only addition to the F042 E2 executor): a segment list for the new paths, followed by the EXISTING
tracker, which already interpolates translation and rotation together (<= 0.01 m / 0.03 rad sub-targets, 4 mm / 0.03 rad
per-step command caps):
  pitch    lift_off -> reorient -> withdraw_lift (translation + pitch together) -> lift (pitched) -> level
  coupled  lift_off -> reorient -> withdraw_lift (translation only) -> lift
  f042     the E1e/E2 extraction unchanged
New phase names are added to the existing monitor groups (gripper-cup contact allowed, retention, both pads, 1.8 cm carried-cup
clearance); no threshold is changed. Approach: E1e profile (fast free phases, descent fast above z = 0.92 m). Every carried
phase: slow cap. Angled approach is used only for the registered seed-9 control.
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


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


X = _load("f042_e2_worker")
P4W = _load("f043_p4_worker")
P3W, P2W, P1W = P4W.P3W, P4W.P2W, P4W.P1W
P0, EW, DW, C, B, M, G, E1, E2 = X.P0, X.EW, X.DW, X.C, X.B, X.M, X.G, X.E1, X.E2
D = M.D
axis_angle = G.axis_angle

P5 = {"horizon_steps": 1050, "max_attempts_per_candidate": 1, "continuity_limit_rad": 0.10, "per_step_joint_motion_limit_rad": 0.03,
      "model_speed": {"fast_m_per_step": 0.0038, "slow_m_per_step": 0.00105, "near_rot_rad_per_step": 0.03 * 0.235, "free_rot_rad_per_step": 0.1 * 0.235},
      "budget": {"withdraw_lift": 300, "level": 200}, "record_tol": 1e-9, "cup_monitor_m": C.E1C["cup_clear_stop_m"],
      "slip_event": {"translation_m": 0.002, "rotation_rad": 0.03}, "slip_stop": {"translation_m": E1["slip_stop_m"], "rotation_rad": E1["slip_rot_stop_rad"]},
      "pad_loss_sustain_steps": E1["pad_loss_sustain_steps"], "lift_off_m": P4W.P4["lift_off_m"], "end_tol_m": E1["cp_slide_tol_m"],
      "sequence": {"pitch": [["lift_off", "lift"], ["reorient", "yaw"], ["withdraw_lift", "withdraw"], ["lift", "raised"], ["level", "extraction"]],
                   "coupled": [["lift_off", "lift"], ["reorient", "yaw"], ["withdraw_lift", "withdraw"], ["lift", "extraction"]]}}
NEW = ("withdraw_lift", "cp_withdraw", "cp_raised", "level")
M.GRIP_OK, M.RETAIN, M.PADS, C.CUP_CLEAR = M.GRIP_OK + NEW, M.RETAIN + NEW, M.PADS + NEW, C.CUP_CLEAR + NEW
E1["budget"].update(P5["budget"])
CARRIED = ("lift_off", "cp_lift", "reorient", "cp_yaw", "slide", "cp_slide", "lift", "lift_fast", "cp_extraction") + NEW


def _pitch(R, Rref):
    Mx = R @ Rref.T
    return float(-np.arctan2(Mx[2, 1], Mx[1, 1]))


class Trial(X.E2full):
    _grasp = None

    def candidate(self):
        return self._grasp if self._grasp is not None else super().candidate()

    # ------------------------------------------------------------ plan for a registered candidate
    def build(self, c):
        self.prep()
        out = {"grasp_rebuilt": None}
        if c["kind"] == "f042":
            self._grasp = None
            self.P = self.plan()
            self.seq = [list(x) for x in M.CHECKPOINTS]
            ex = self.P.get("extraction") or {}
            out.update({"grasp_rebuilt": True, "L3": bool(self.P["approach"]["L3"]), "path_ok": bool(self.P.get("extract_ok")),
                        "matches_record": bool(self.P.get("extract_ok") and all(abs(ex[k] - c["recorded"][k]) <= P5["record_tol"] for k in ("min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad"))),
                        "min_arm_clear_m": ex.get("min_arm_clear_m"), "min_cup_clear_m": ex.get("min_cup_clear_m"), "min_joint_margin_rad": ex.get("min_joint_margin_rad")})
            return out
        p1 = json.loads((ROOT / P4W.P4["phase1_dir"] / f"seed_{self.seed}.json").read_text())
        g = c["grasp"]
        rec = next(r for r in p1[g["family"]]["records"] if r["L3"] and all(r[k] == g[k] for k in ("cand", "tilt_deg", "azimuth_deg", "roll")))
        geo = self.geo2
        if g["family"] == "B":
            geo = json.loads(json.dumps(self.geo2, default=float))
            geo["counter"]["front_y"] = 1e9
        cands = P1W._sub(self.candidates(geo, self.tg)[0], P1W.P1["max_grasp_points"][g["family"]])
        pg, Rg = P2W.Extract.rebuild(self, rec, cands)
        out["grasp_rebuilt"] = bool(np.allclose(pg, rec["grasp_site"], atol=1e-9))
        ap = self.approach(pg, Rg)
        S = ap.pop("_state", None)
        out["L3"] = bool(S is not None and ap["L3"] and ap.get("retention_plausible"))
        if S is None:
            return out
        self._grasp = (pg, Rg)
        pth = c["path"]
        if c["kind"] == "pitch":
            segs = P4W.Pitch.pitch_segs(self, S, pth["yaw_deg"], pth["dx_m"], pth["theta_deg"], pth["sequencing"], pth["phi_deg"])[0]
        else:
            segs = P3W.Coupled.segs(self, S, pth["yaw_deg"], pth["dx_m"], pth["phi_deg"])[0]
        self.dd.qpos[:] = S["q"]
        try:
            st = self.run(segs, S["p"], S["R"], rel=S["rel"], st=dict(S["st"], min_cup_clear_m=9.0, cup_pair=None))
            out.update({"path_ok": True, "min_arm_clear_m": st["min_arm_clear_m"], "min_cup_clear_m": st["min_cup_clear_m"], "min_joint_margin_rad": st["min_joint_margin_rad"],
                        "monitor_compatible": bool(st["min_cup_clear_m"] >= P5["cup_monitor_m"]),
                        "matches_record": bool(all(abs(st[k] - c["recorded"][k]) <= P5["record_tol"] for k in ("min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad")))})
        except D.Fail as f:
            out.update({"path_ok": False, "path_fail": {"segment": f.seg, "reason": f.reason}})
            return out
        a = Rg[:, 2]
        zpre = max(self.geo["counter"]["top_z"], self.tg["top_z"]) + G.PRE_DZ          # approach waypoints: formulas of E0d.approach / E1a.plan
        pre = pg - a * ((zpre - pg[2]) / max(-a[2], 0.2))
        hi = np.array([pre[0], pre[1], max(self.geo["counter"]["top_z"] + G.SAFE_DZ, pre[2])])
        cur, Rc = self.eef(), self.eef_R()
        lat = np.array([hi[0], cur[1], hi[2]])
        zc = max(self.geo["counter"]["top_z"], self.op["front_panel_top_z"]) + D.E0D["clear_above_m"]
        sg = {"lateral": (lat, Rc), "transit": (hi, Rg), "pre_grasp": (pre, Rg), "descend": (pg, Rg)}
        sg.update({n: (p, R) for n, p, R, *_ in segs})
        self.P = {"pg": pg, "Rg": Rg, "approach": ap, "S": S, "segs": sg, "zc": zc, "extraction_segs": segs}
        self.seq = P5["sequence"][c["kind"]]
        E1["lift_m"], E1["yaw_deg"] = P5["lift_off_m"], pth["yaw_deg"]
        return out

    def joint_path(self):
        """Complete joint-space path (approach + extraction) by IK continuation; continuity and predicted per-step joint motion."""
        import mujoco
        P, S, m, dd, sp = self.P, self.P["S"], self.m, self.dd, P5["model_speed"]
        dd.qpos[:], dd.qvel[:] = self.d.qpos, 0.0
        dd.qpos[self.fq[0]], dd.qpos[self.fq[1]] = G.FINGER_OPEN, -G.FINGER_OPEN
        ztr = EW.E1E["descent_transition_z"]
        ex = self.P.get("extraction_segs") or [(n, *P["segs"][n], None, True, True) for n, _ in M.CHECKPOINTS]
        segs = [(n, *P["segs"][n], False) for n in M.FREE + ("descend",)] + [(s[0], s[1], s[2], True) for s in ex]
        p_prev, R_prev = self.eef(), self.eef_R()
        q = dd.qpos[self.qadr].copy()
        per = {}
        worst = {"substep_joint_step_rad": 0.0, "per_step_joint_motion_rad": 0.0}
        n_sub = 0
        for name, p, R, carried in segs:
            if carried and name == ex[0][0]:
                dd.qpos[:] = S["q"]
                q = dd.qpos[self.qadr].copy()
                p_prev, R_prev = S["p"], S["R"]
            pp, Rp = p_prev, R_prev
            for ps, Rs, _ in G.substeps(p_prev, R_prev, p, R):
                e = self._ik(dd, ps, Rs)
                mujoco.mj_forward(m, dd)
                qn = dd.qpos[self.qadr].copy()
                dq = float(np.max(np.abs(qn - q)))
                dpos, drot = float(np.linalg.norm(ps - pp)), float(np.linalg.norm(axis_angle(Rs @ Rp.T)))
                free = name in M.FREE or (name == "descend" and ps[2] > ztr)
                v = sp["fast_m_per_step"] if free else sp["slow_m_per_step"]
                w = sp["free_rot_rad_per_step"] if name in M.FREE else sp["near_rot_rad_per_step"]
                steps = max(dpos / v, drot / w, 1.0)
                d_ = per.setdefault(name, {"substeps": 0, "max_substep_joint_step_rad": 0.0, "max_per_step_joint_motion_rad": 0.0, "max_ik_pos_err_m": 0.0, "max_ik_rot_err_rad": 0.0, "predicted_steps": 0.0})
                d_["substeps"] += 1
                d_["predicted_steps"] += steps
                d_["max_substep_joint_step_rad"], d_["max_per_step_joint_motion_rad"] = max(d_["max_substep_joint_step_rad"], dq), max(d_["max_per_step_joint_motion_rad"], dq / steps)
                d_["max_ik_pos_err_m"], d_["max_ik_rot_err_rad"] = max(d_["max_ik_pos_err_m"], e[0]), max(d_["max_ik_rot_err_rad"], e[1])
                worst["substep_joint_step_rad"], worst["per_step_joint_motion_rad"] = max(worst["substep_joint_step_rad"], dq), max(worst["per_step_joint_motion_rad"], dq / steps)
                q, pp, Rp = qn, ps, Rs
                n_sub += 1
            p_prev, R_prev = p, R
        return {"substeps": n_sub, "by_segment": per, "max_substep_joint_step_rad": worst["substep_joint_step_rad"], "max_predicted_per_step_joint_motion_rad": worst["per_step_joint_motion_rad"],
                "continuous": bool(worst["substep_joint_step_rad"] <= P5["continuity_limit_rad"]), "per_step_motion_within_limit": bool(worst["per_step_joint_motion_rad"] <= P5["per_step_joint_motion_limit_rad"]),
                "predicted_motion_steps": float(sum(d_["predicted_steps"] for d_ in per.values()))}

    # ------------------------------------------------------------ dynamic extraction for the new path kinds
    def extraction_new(self):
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
        for seg, cp in self.seq:
            p, R = P["segs"][seg]
            self.track(seg, p, R, grip)
            self.hold("cp_" + cp, p, R, grip, E1["checkpoint_hold_steps"])
            self.checkpoint(cp, p, R)
            if cp == "withdraw":
                ymax = float(self.verts(d)[:, 1].max())
                ok = ymax <= self.op["counter_lip_y"] - D.E0D["extract_margin_m"] + P5["end_tol_m"]
                self.cps[-1]["criteria"]["cup_in_front_of_counter_lip"] = bool(ok)
                self.cps[-1]["passed"] = bool(self.cps[-1]["passed"] and ok)
                if not ok:
                    raise M.Stop("checkpoint withdraw failed: ['cup_in_front_of_counter_lip']")

    def trial(self, c):
        t0 = time.time()
        assert c["seed"] == self.seed
        res = {"id": c["id"], "seed": self.seed, "role": c["role"], "kind": c["kind"], "candidate": c, "constants": P5, "model": None, "attempt": 1}
        pre = self.build(c)
        res["model"] = self.geo["object"]["model"]
        res["cup"] = {k: self.tg[k] for k in ("length_m", "height_m", "mass_kg")}
        checks = {"reset_state_untouched": int(self.env.timestep) == 0, "grasp_rebuilt_from_phase1_record": bool(pre.get("grasp_rebuilt")), "grasp_L1_L3_and_retention_plausible": bool(pre.get("L3")),
                  "swept_path_passes_checker": bool(pre.get("path_ok")), "swept_path_matches_recorded_margins": bool(pre.get("matches_record")),
                  "carried_cup_clearance_at_least_monitor": bool(pre.get("min_cup_clear_m") is not None and pre["min_cup_clear_m"] >= P5["cup_monitor_m"])}
        jp = None
        if pre.get("path_ok"):
            jp = self.joint_path()
            checks["ik_path_continuous"] = jp["continuous"]
            checks["predicted_per_step_joint_motion_within_limit"] = jp["per_step_motion_within_limit"]
            checks["predicted_steps_within_horizon"] = bool(jp["predicted_motion_steps"] + E1["close_steps"] + E1["verify_steps"] + E1["checkpoint_hold_steps"] * len(self.seq) <= P5["horizon_steps"])
        res["preflight"] = {"checks": {k: bool(v) for k, v in checks.items()}, "passed": all(checks.values()) and jp is not None, "kinematic": pre, "joint_path": jp}
        res["dynamic"] = None
        if not res["preflight"]["passed"]:
            res["outcome"] = "preflight_failed_no_dynamics"
            res["wall_s"] = round(time.time() - t0, 1)
            return res, None
        X.set_horizon(P5["horizon_steps"])
        self.fast = ("descend",) if c["kind"] != "f042" else X.E2full.fast
        self.dynfull = P0.DynG(self)
        self.begin(True)
        exc = None
        try:
            if c["kind"] == "f042":
                self.extraction()
            else:
                self.extraction_new()
        except M.Stop as s:
            exc = s
        r = self.finish(exc, "scratch_dynamic", None)
        self.dynfull = None
        tr = r["trace"]
        exp = ["grasp"] + [cp for _, cp in self.seq]
        cps = {c_["checkpoint"]: c_["passed"] for c_ in r["checkpoints"]}
        car = [t for t in tr if t["phase"] in CARRIED]
        held = [t for t in tr if t["grasp_drift_m"] is not None and t["phase"] != EW.HOLD]
        ev = P5["slip_event"]
        first = next((t for t in held if t["grasp_drift_m"] > ev["translation_m"] or t["grasp_drift_rad"] > ev["rotation_rad"]), None)
        near = [t for t in tr if t["phase"] not in M.FREE and t["phase"] != EW.HOLD]
        ps = r["phase_stats"]
        pitch = None
        if c["kind"] == "pitch":
            Rref = self.P["segs"]["reorient"][1]
            ref = next((t for t in reversed(tr) if t["phase"] == "cp_yaw"), None)
            seg = [t for t in tr if t["phase"] in ("withdraw_lift", "cp_withdraw", "lift", "cp_raised", "level", "cp_extraction")]
            if ref is not None and seg:
                cref = DW._R(ref["cup_quat"])
                pl = [np.degrees(_pitch(DW._R(t["cmd_quat"]), Rref)) for t in seg]
                ha = [np.degrees(_pitch(DW._R(t["eef_quat"]), Rref)) for t in seg]
                ca = [np.degrees(_pitch(DW._R(t["cup_quat"]), cref)) for t in seg]
                pitch = {"planned_peak_deg": float(max(pl)), "hand_peak_deg": float(max(ha)), "cup_peak_deg": float(max(ca)), "max_hand_minus_planned_deg": float(max(abs(a - b) for a, b in zip(ha, pl))),
                         "max_cup_minus_hand_deg": float(max(abs(a - b) for a, b in zip(ca, ha))), "final_hand_deg": float(ha[-1]), "final_cup_deg": float(ca[-1]),
                         "samples": [[t["t_env"], t["phase"], round(a, 2), round(b_, 2), round(c_, 2)] for t, a, b_, c_ in list(zip(seg, pl, ha, ca))[::10]]}
        V = self.verts(self.x)
        stop = None if r["stop"] is None else {k: r["stop"][k] for k in ("reason", "phase", "k", "t_env")}
        res["dynamic"] = {"completed": r["completed"], "stop": stop, "hold": None if r["hold"] is None else {k: r["hold"].get(k) for k in ("class", "invoked", "steps", "stabilised", "terminated", "end", "max_disp_m", "final_disp_m", "min_arm_clear_m", "cup_at_end")},
                          "steps": r["steps"], "within_horizon": bool(r["steps"] <= P5["horizon_steps"]), "phase_steps": r["phase_steps"], "expected_checkpoints": exp, "checkpoints": cps,
                          "failed_checkpoint_criteria": {c_["checkpoint"]: [k for k, v in c_["criteria"].items() if not v] for c_ in r["checkpoints"] if not c_["passed"]},
                          "grasp_established": bool(cps.get("grasp")), "extraction_complete": bool(r["completed"] and all(cps.get(k) for k in exp)),
                          "grasp_checkpoint": next(({k: c_["observed"][k] for k in ("pads", "finger_gap_m", "cup_shift_m", "grasp_drift_m", "grasp_drift_rad")} for c_ in r["checkpoints"] if c_["checkpoint"] == "grasp"), None),
                          "first_slip_event": None if first is None else {"t_env": first["t_env"], "phase": first["phase"], "drift_m": first["grasp_drift_m"], "drift_rad": first["grasp_drift_rad"]},
                          "max_grasp_drift_m": max((t["grasp_drift_m"] for t in held), default=None), "max_grasp_drift_rad": max((t["grasp_drift_rad"] for t in held), default=None),
                          "drift_by_phase": {k: [s["max_grasp_drift_m"], s["max_grasp_drift_rad"]] for k, s in ps.items() if s["max_grasp_drift_m"] is not None},
                          "pads_lost_steps_while_carried": sum(len(t["pads"]) < 2 for t in car), "both_pads_maintained": bool(car and all(len(t["pads"]) == 2 for t in car)),
                          "min_finger_gap_carried_m": min((t["finger_gap_m"] for t in car), default=None), "pitch": pitch,
                          "max_te_mm": max((s["max_te_m"] for k, s in ps.items() if k != EW.HOLD), default=0) * 1e3, "max_rot_err_rad": max((s["max_rot_err_rad"] for k, s in ps.items() if k != EW.HOLD), default=None),
                          "te_by_phase_mm": {k: round(s["max_te_m"] * 1e3, 2) for k, s in ps.items()}, "rot_err_by_phase_rad": {k: round(s["max_rot_err_rad"], 4) for k, s in ps.items()},
                          "min_arm_clear_m": min((t["arm_clear_m"] for t in near), default=None), "min_arm_clear_phase": min(near, key=lambda t: t["arm_clear_m"])["phase"] if near else None,
                          "min_carried_cup_clear_m": min((t["cup_clear_m"] for t in car if t["phase"] != "lift_off"), default=None),
                          "min_carried_cup_clear_phase": min((t for t in car if t["phase"] != "lift_off"), key=lambda t: t["cup_clear_m"], default={}).get("phase"),
                          "min_joint_margin_rad": min((min(t["joint_margins"]) for t in tr), default=None), "max_joint_step_rad": max(r["max_joint_step_rad_by_phase"].values(), default=None),
                          "max_joint_step_by_phase": {k: round(v, 4) for k, v in r["max_joint_step_rad_by_phase"].items()},
                          "robot_fixture_contact_steps": sum(bool(t["robot_fixture_contacts"]) for t in tr), "cup_fixture_contact_steps_after_lift_off": sum(bool(t["cup_contacts"]) for t in car if t["phase"] != "lift_off"),
                          "final_cup": {"max_y": float(V[:, 1].max()), "lip_y": self.op["counter_lip_y"], "in_front_of_lip_m": float(self.op["counter_lip_y"] - V[:, 1].max()), "lowest_z": float(V[:, 2].min()),
                                        "above_counter_m": float(V[:, 2].min() - self.geo["counter"]["top_z"]), "cleared_lip": bool(V[:, 1].max() <= self.op["counter_lip_y"] - D.E0D["extract_margin_m"] + P5["end_tol_m"])}}
        res["outcome"] = "dynamic_extraction_complete" if res["dynamic"]["extraction_complete"] else "dynamic_stopped"
        res["env_timestep"] = int(self.env.timestep)
        res["wall_s"] = round(time.time() - t0, 1)
        return res, tr


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "init":
                g, res = Trial(req["seed"], "measuring_cup"), None
            elif req["op"] == "trial":
                res, tr = g.trial(req["candidate"])
                if tr is not None and req.get("trace_path"):
                    Path(req["trace_path"]).write_text(json.dumps(tr, default=float))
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
