#!/usr/bin/env python3
"""F042 E1a: monitored measuring-cup grasp and extraction on ONE registered E0d candidate (evaluation-only, uncommitted).

  python f042_e1a_worker.py        JSON-lines protocol: init {seed}, preflight, run, close      (robocasa env, Python 3.11)

Imports the UNCHANGED E0d worker (f042_e0d_worker.py, which imports the unchanged E0c v3 worker) and subclasses E0d.
No search: the grasp and the extraction parameters are the registered E0d candidate (E1 below). No placement, no
retreat, no retry, no replanning. The first violation stops the run; the arm then holds its position.

Preflight (no env.step; scratch MjData only). All must pass or there is no motion:
  P1 evidence: sha256 of the E0d record, the E0d worker and the E0c v3 worker equal the registered values.
  P2 record match: the candidate rebuilt from the live scene (same code path as E0d) equals the recorded grasp, and the
     E0d checker re-run on it reproduces the recorded slide, clearances and joint margin.
  P3 controller: the arm controller is the delta OSC the executor assumes (output scaling, base-frame deltas, 20 Hz).
  P4 executor dry-runs: the SAME executor, monitors, thresholds and checkpoints as the physical run are driven against a
     kinematic model of the execution controller instead of env.step: each commanded delta is resolved with the
     controller's dynamically consistent (mass-weighted) pseudo-inverse, (a) with its null-space posture term relaxed to
     equilibrium at every step (target = the controller's own initial_joint) and (b) with no posture term. The real
     controller lies between these two redundancy resolutions; both must finish with every checkpoint passed.
     The cup is carried rigidly once both pads touch it.

Execution (env.step, only after the preflight passes): lateral -> transit -> pre_grasp (free) -> descend -> close ->
verify [checkpoint grasp] -> lift_off [checkpoint lift] -> reorient [checkpoint yaw] -> slide [checkpoint slide] ->
lift [checkpoint extraction]. Every policy step is logged (commanded and observed) and monitored (E1 thresholds).
Reaching the last checkpoint is extraction success only; it is not task success (nothing is placed).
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
_spec = importlib.util.spec_from_file_location("f042_e0d_worker", ROOT / "f042_e0d_worker.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)
G = D.G
axis_angle = G.axis_angle

E1 = {
    "seed": 18, "record": "traces/f042_e0d_v1/seed_18.json",
    "record_sha256": "fbe1cf13d6b3eb700acaa42c0468e2303d2b919c8fc9fffd6b217e19ce9cbcd6",
    "e0d_worker_sha256": "d02cdd72bdb71dffaabd574eb2d32235905e7b01cb157302625b58d91ea02969",
    "gate_worker_sha256": "f91dfffda87e77b01a93deeb7f1725b4a2284dac4ad6b69941fae3a6c37a1295",
    "grasp_index": 0, "roll": "roll_a", "lift_m": 0.04, "yaw_deg": 30, "dx_m": -0.06, "record_match_tol": 1e-6,
    # stop rules (immediate unless a sustain count is given)
    "free_clear_stop_m": D.E0D["free_clear_m"], "near_clear_stop_m": D.E0D["near_clear_m"], "joint_margin_stop_rad": D.E0D["joint_margin_rad"],
    "te_free_stop_m": 0.03, "rot_free_stop_rad": 0.15, "free_sustain_steps": 10,
    "te_near_stop_m": G.E1A["te_near_stop_m"], "rot_near_stop_rad": G.E1A["rot_near_stop_rad"], "near_sustain_steps": 5,
    "base_drift_stop_m": 0.002, "stall_window_steps": 40, "stall_progress_m": 0.002,
    "slip_stop_m": G.E1A["slip_stop_m"], "slip_rot_stop_rad": 0.15, "pad_loss_sustain_steps": 3, "min_finger_gap_m": 0.002,
    "cup_disturb_stop_m": 0.005, "horizon_steps": 750,
    # motion
    "near_max_step_m": G.E1A["near_max_step_m"], "near_max_rot_rad": 0.03, "close_steps": G.E1A["close_steps"],
    "verify_steps": G.E1A["verify_steps"], "checkpoint_hold_steps": 10, "stopped_hold_steps": 10,
    "budget": {"lateral": 300, "transit": 300, "pre_grasp": 200, "descend": 200, "lift_off": 60, "reorient": 200, "slide": 200, "lift": 300},
    # checkpoint criteria
    "cp_pos_tol_m": 0.008, "cp_rot_tol_rad": 0.08, "cp_lift_tol_m": 0.01, "cp_yaw_tol_rad": 0.10, "cp_slide_tol_m": 0.01, "cp_final_z_tol_m": 0.01,
    "max_finger_gap_m": 0.075,
    # preflight controller model
    "dry_posture_gain": 0.3, "dry_ik_iters": 100, "dry_finger_step_m": 0.002, "assumed_output_max": [0.05, 0.05, 0.05, 0.5, 0.5, 0.5],
}
FREE = ("lateral", "transit", "pre_grasp")
REST_OK = FREE + ("descend", "close", "verify", "lift_off")          # the cup may touch what it rested on
GRIP_OK = ("close", "verify", "lift_off", "cp_lift", "reorient", "cp_yaw", "slide", "cp_slide", "lift", "cp_extraction")
RETAIN = GRIP_OK[1:]                                                   # drift monitored against the grasp reference
PADS = GRIP_OK[2:]                                                     # both pads must touch the cup
CHECKPOINTS = (("lift_off", "lift"), ("reorient", "yaw"), ("slide", "slide"), ("lift", "extraction"))


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _l(v, n=5):
    return [round(float(x), n) for x in np.asarray(v).ravel()]


def _quat(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(-1))
    return q


class Stop(Exception):
    pass


class E1a(D.E0d):
    # ------------------------------------------------------------ candidate and plan (no motion)
    def candidate(self):
        """Rebuild the registered grasp with E0d's own candidate ordering (copied from E0d.e0d; no search)."""
        self.prep()
        cands, _ = self.candidates(self.geo2, self.tg)
        if len(cands) > G.E0C["max_candidates_stage_a"]:
            cands = sorted(cands, key=lambda c: (c["xy"][1], c["axis"], c["depth_m"]))
            idx = np.unique(np.linspace(0, len(cands) - 1, G.E0C["max_candidates_stage_a"]).round().astype(int))
            cands = [cands[i] for i in idx]
        sa, _ = self.stage_a(self.geo2, self.tg, cands)
        l3 = sorted([c for c in sa if c["L3_closure"]],
                    key=lambda c: (c["retention_plausible"], min(c["clear_env_m"] or 9, c["finger_to_floor_m"] or 9)), reverse=True)
        c = l3[E1["grasp_index"]]
        f3 = np.array(c["finger_axis"])
        x = f3 if E1["roll"] == "roll_a" else -f3
        return np.array([c["xy"][0], c["xy"][1], c["grasp_site_z"]]), np.column_stack([x, np.cross(D.Z, x), D.Z])

    def plan(self):
        """Waypoints of the registered candidate (formulas of E0d.approach / E0d.extract) + the E0d checker on them."""
        pg, Rg = self.candidate()
        ap = self.approach(pg, Rg)
        S = ap.pop("_state", None)
        out = {"pg": pg, "Rg": Rg, "approach": ap, "S": S}
        if S is None:
            return out
        h, psi, dx = E1["lift_m"], E1["yaw_deg"], E1["dx_m"]
        ok, ex = self.extract(S, h, psi, dx)
        out.update({"extract_ok": ok, "extraction": ex})
        if not ok:
            return out
        a = Rg[:, 2]
        zpre = max(self.geo["counter"]["top_z"], self.tg["top_z"]) + G.PRE_DZ
        pre = pg - a * ((zpre - pg[2]) / max(-a[2], 0.2))
        hi = np.array([pre[0], pre[1], max(self.geo["counter"]["top_z"] + G.SAFE_DZ, pre[2])])
        cur, Rc = self.eef(), self.eef_R()
        lat = np.array([hi[0], cur[1], hi[2]])
        p0, R0, Vs = S["p"], S["R"], S["Vs"]
        p1 = p0 + np.array([0, 0, h])
        R2 = D.rz(psi) @ R0
        p2 = p1 + np.array([dx, 0, 0])
        V2 = p2 + Vs @ R2.T
        p3 = p2 + np.array([0, -ex["slide_m"], 0])
        zc = max(self.geo["counter"]["top_z"], self.op["front_panel_top_z"]) + D.E0D["clear_above_m"]
        p4 = p3 + np.array([0, 0, max(0.0, zc - V2[:, 2].min())])
        out["segs"] = {"lateral": (lat, Rc), "transit": (hi, Rg), "pre_grasp": (pre, Rg), "descend": (pg, Rg),
                       "lift_off": (p1, R0), "reorient": (p2, R2), "slide": (p3, R2), "lift": (p4, R2)}
        out["zc"] = zc
        return out

    # ------------------------------------------------------------ controller model for the dry-run (scratch only)
    def _ik_ctrl(self, dd, p, R):
        import mujoco
        m, n = self.m, len(self.qadr)
        jp, jr, Mf = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((m.nv, m.nv))
        I = np.eye(n)
        for _ in range(E1["dry_ik_iters"]):
            mujoco.mj_kinematics(m, dd)
            mujoco.mj_comPos(m, dd)
            mujoco.mj_crb(m, dd)
            mujoco.mj_fullM(m, Mf, dd.qM)
            Mi = np.linalg.inv(Mf[np.ix_(self.vadr, self.vadr)])
            err = p - dd.site_xpos[self.site]
            rerr = axis_angle(R @ dd.site_xmat[self.site].reshape(3, 3).T)
            mujoco.mj_jacSite(m, dd, jp, jr, self.site)
            J = np.vstack([jp[:, self.vadr], jr[:, self.vadr]])
            Jbar = Mi @ J.T @ np.linalg.inv(J @ Mi @ J.T + 1e-8 * np.eye(6))
            q = dd.qpos[self.qadr]
            nul = self.beta * (I - Jbar @ J) @ (self.q0 - q)
            if np.linalg.norm(err) < 1e-4 and np.linalg.norm(rerr) < 1e-3 and np.abs(nul).max() < 1e-3:
                break
            dq = np.clip(Jbar @ np.concatenate([err, rerr]) + nul, -0.05, 0.05)
            dd.qpos[self.qadr] = np.clip(q + dq, self.rng[:, 0], self.rng[:, 1])
        mujoco.mj_kinematics(m, dd)

    def _pads(self, d):
        pads = set()
        for ct in d.contact[: d.ncon]:
            g1, g2 = int(ct.geom1), int(ct.geom2)
            for a, b in ((g1, g2), (g2, g1)):
                if a in self.grip_g and b in self.tgt:
                    n = self.gname(a)
                    if "finger1_pad" in n:
                        pads.add("pad1")
                    elif "finger2_pad" in n:
                        pads.add("pad2")
        return pads

    def _dry_step(self, dpos, drot, grip):
        import mujoco
        from scipy.spatial.transform import Rotation
        m, dd = self.m, self.x
        p = dd.site_xpos[self.site] + dpos
        R = Rotation.from_rotvec(drot).as_matrix() @ dd.site_xmat[self.site].reshape(3, 3)
        self._ik_ctrl(dd, p, R)
        if grip > 0 and self.dry_rel is None:
            f = max(0.0, abs(dd.qpos[self.fq[0]]) - E1["dry_finger_step_m"])
            dd.qpos[self.fq[0]], dd.qpos[self.fq[1]] = f, -f
            mujoco.mj_forward(m, dd)
            if len(self._pads(dd)) == 2:
                Rw, ps, b = dd.site_xmat[self.site].reshape(3, 3), dd.site_xpos[self.site], self.obj_bid["obj"]
                self.dry_rel = (Rw.T @ (dd.xpos[b] - ps), Rw.T @ dd.xmat[b].reshape(3, 3))
        elif self.dry_rel is not None:
            Rw = dd.site_xmat[self.site].reshape(3, 3)
            dd.qpos[self.ojq:self.ojq + 3] = dd.site_xpos[self.site] + Rw @ self.dry_rel[0]
            dd.qpos[self.ojq + 3:self.ojq + 7] = _quat(Rw @ self.dry_rel[1])
        mujoco.mj_forward(m, dd)

    # ------------------------------------------------------------ one policy step: command, log, monitor
    def step(self, dpos, drot, grip, phase, cmd_p, cmd_R, line, R_ref, monitor=True):
        if self.dry:
            self._dry_step(dpos, drot, grip)
            self.t += 1
        else:
            if int(self.env.timestep) >= E1["horizon_steps"]:
                raise Stop(f"official horizon ({E1['horizon_steps']} steps) reached")
            self.act(dpos, drot, grip)
            self.t = int(self.env.timestep)
        rec = self.observe(phase, cmd_p, cmd_R, line, R_ref, dpos, drot, grip)
        self.trace.append(rec)
        if monitor:
            why = self.check(rec)
            if why:
                raise Stop(why)
        return rec

    def observe(self, phase, cmd_p, cmd_R, line, R_ref, dpos, drot, grip):
        d = self.x
        q = d.qpos[self.qadr]
        jm = np.minimum(q - self.rng[:, 0], self.rng[:, 1] - q)
        e, Re = self.eef(d), self.eef_R(d)
        p0, p1 = line
        dv = p1 - p0
        u = float(np.clip((e - p0) @ dv / max(dv @ dv, 1e-12), 0, 1))
        te = float(np.linalg.norm(e - p0 - u * dv))
        rot = float(np.linalg.norm(axis_angle(R_ref @ Re.T)))
        ac, ap = self.arm_clear(d)
        oc, opair = self.obj_clear(d)
        robot_fix, robot_cup, cup_other, cup_new = [], [], [], []
        for ct in d.contact[: d.ncon]:
            g1, g2 = int(ct.geom1), int(ct.geom2)
            r1, r2, t1, t2 = g1 in self.robot, g2 in self.robot, g1 in self.tgt, g2 in self.tgt
            if r1 and r2:
                continue
            if (r1 or r2) and (t1 or t2):
                rg = g1 if r1 else g2
                robot_cup.append({"geom": self.gname(rg), "gripper": rg in self.grip_g})
            elif r1 or r2:
                rg, og = (g1, g2) if r1 else (g2, g1)
                robot_fix.append(f"{self.gname(rg)}~{self.gname(og)}")
            elif t1 != t2:
                og = g2 if t1 else g1
                cup_other.append(self.gname(og))
                if og not in self.resting:
                    cup_new.append(self.gname(og))
        b = self.obj_bid["obj"]
        cp, cR = d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()
        rel = (Re.T @ (cp - e), Re.T @ cR)
        drift = None if self.rel0 is None else [float(np.linalg.norm(rel[0] - self.rel0[0])), float(np.linalg.norm(axis_angle(rel[1] @ self.rel0[1].T)))]
        f = d.qpos[self.fq]
        bp = d.xpos[self.base_bid]
        return {"k": len(self.trace), "t_env": self.t, "phase": phase,
                "cmd_pos": _l(cmd_p), "cmd_quat": _l(_quat(cmd_R)), "action_dpos": _l(dpos), "action_drot": _l(drot), "grip": grip,
                "eef": _l(e), "eef_quat": _l(_quat(Re)), "pos_err_m": round(float(np.linalg.norm(cmd_p - e)), 5),
                "q": _l(q), "joint_margins": _l(jm), "te_m": round(te, 5), "rot_err_rad": round(rot, 5),
                "arm_clear_m": round(ac, 5), "arm_pair": ap, "cup_clear_m": round(oc, 5), "cup_pair": opair,
                "robot_fixture_contacts": robot_fix, "robot_cup_contacts": robot_cup, "cup_contacts": sorted(set(cup_other)), "cup_new_contacts": sorted(set(cup_new)),
                "pads": sorted(self._pads(d)), "finger_q": _l(f), "finger_gap_m": round(float(abs(f[0]) + abs(f[1])), 5),
                "cup_pos": _l(cp), "cup_quat": _l(_quat(cR)), "cup_shift_m": round(float(np.linalg.norm(cp - self.cup0)), 5),
                "grasp_drift_m": None if drift is None else round(drift[0], 5), "grasp_drift_rad": None if drift is None else round(drift[1], 5),
                "base_drift_m": round(float(np.linalg.norm(bp[:2] - self.base0[:2])), 6)}

    def check(self, r):
        ph, ov = r["phase"], self.over
        if r["robot_fixture_contacts"]:
            return f"non-target contact {r['robot_fixture_contacts'][:3]}"
        bad = [c["geom"] for c in r["robot_cup_contacts"] if not (c["gripper"] and ph in GRIP_OK)]
        if bad:
            return f"robot-cup contact outside the grasp {bad[:3]}"
        if r["cup_new_contacts"] or (r["cup_contacts"] and ph not in REST_OK):
            return f"cup contact {(r['cup_new_contacts'] or r['cup_contacts'])[:3]}"
        jm = np.array(r["joint_margins"])
        if jm.min() < E1["joint_margin_stop_rad"]:
            return f"joint margin {jm.min():.4f} rad < {E1['joint_margin_stop_rad']} ({G.ARM_JOINTS[int(np.argmin(jm))]})"
        thr = E1["free_clear_stop_m"] if ph in FREE else E1["near_clear_stop_m"]
        if r["arm_clear_m"] < thr:
            return f"clearance {r['arm_clear_m']:.4f} m < {thr} ({r['arm_pair']})"
        if r["base_drift_m"] > E1["base_drift_stop_m"]:
            return f"base drift {r['base_drift_m']:.4f} m"
        if ph in FREE + ("descend",) and r["cup_shift_m"] > E1["cup_disturb_stop_m"]:
            return f"cup moved {r['cup_shift_m']:.4f} m before the grasp"
        if ph in RETAIN:
            if r["grasp_drift_m"] > E1["slip_stop_m"] or r["grasp_drift_rad"] > E1["slip_rot_stop_rad"]:
                return f"grasp slip: cup moved {r['grasp_drift_m']:.4f} m / {r['grasp_drift_rad']:.3f} rad in the hand"
            if r["finger_gap_m"] < E1["min_finger_gap_m"]:
                return f"fingers closed to {r['finger_gap_m']:.4f} m (cup lost)"
        if ph in PADS:
            ov["pads"] = ov["pads"] + 1 if len(r["pads"]) < 2 else 0
            if ov["pads"] >= E1["pad_loss_sustain_steps"]:
                return f"pad contact lost for {E1['pad_loss_sustain_steps']} steps (pads touching: {r['pads']})"
        free = ph in FREE
        te_thr, rot_thr, n = (E1["te_free_stop_m"], E1["rot_free_stop_rad"], E1["free_sustain_steps"]) if free else \
            (E1["te_near_stop_m"], E1["rot_near_stop_rad"], E1["near_sustain_steps"])
        ov["te"] = ov["te"] + 1 if r["te_m"] > te_thr else 0
        ov["rot"] = ov["rot"] + 1 if r["rot_err_rad"] > rot_thr else 0
        if ov["te"] >= n:
            return f"tracking error > {te_thr} m for {n} steps"
        if ov["rot"] >= n:
            return f"orientation error > {rot_thr} rad for {n} steps"
        return None

    # ------------------------------------------------------------ motion primitives
    def track(self, name, p, R, grip):
        d = self.x
        p_start = self.eef(d)
        subs = G.substeps(p_start, self.eef_R(d), p, R)
        free = name in FREE
        L = G.LOOKAHEAD if name in ("lateral", "transit") else 0
        mstep, mrot = (G.MAX_STEP, 0.1) if free else (E1["near_max_step_m"], E1["near_max_rot_rad"])
        i, hist = 0, []
        for n in range(E1["budget"][name]):
            while True:
                ps, Rs, _ = subs[i]
                err, rerr = ps - self.eef(d), axis_angle(Rs @ self.eef_R(d).T)
                if i < len(subs) - 1 and np.linalg.norm(err) < G.TRACK_POS and np.linalg.norm(rerr) < G.TRACK_ROT:
                    i += 1
                    continue
                ahead = [k for k in range(i + 1, min(i + L, len(subs) - 1) + 1)
                         if np.linalg.norm(subs[k][0] - self.eef(d)) < G.TRACK_POS and np.linalg.norm(axis_angle(subs[k][1] @ self.eef_R(d).T)) < G.TRACK_ROT]
                if ahead:
                    i = ahead[-1]
                    continue
                break
            if i == len(subs) - 1 and np.linalg.norm(err) < G.SERVO_TOL and np.linalg.norm(rerr) < G.ROT_TOL:
                self.phases.append({"phase": name, "steps": n, "converged": True})
                return
            R_ref = subs[i][1]
            ps, Rs, _ = subs[min(i + L, len(subs) - 1)]
            err, rerr = ps - self.eef(d), axis_angle(Rs @ self.eef_R(d).T)
            dv = 0.8 * err
            if np.linalg.norm(dv) > mstep:
                dv = dv / np.linalg.norm(dv) * mstep
            self.step(dv, np.clip(0.5 * rerr, -mrot, mrot), grip, name, ps, Rs, (p_start, p), R_ref)
            hist.append(float(np.linalg.norm(p - self.eef(d))))
            w = E1["stall_window_steps"]
            if len(hist) > w and hist[-1 - w] - hist[-1] < E1["stall_progress_m"] and hist[-1] > G.SERVO_TOL:
                raise Stop(f"stall: < {E1['stall_progress_m']} m progress in {w} steps")
        self.phases.append({"phase": name, "steps": E1["budget"][name], "converged": False})
        raise Stop(f"{name} did not converge in {E1['budget'][name]} steps")

    def hold(self, phase, p, R, grip, n):
        d = self.x
        for _ in range(n):
            dv = 0.8 * (p - self.eef(d))
            if np.linalg.norm(dv) > E1["near_max_step_m"]:
                dv = dv / np.linalg.norm(dv) * E1["near_max_step_m"]
            self.step(dv, np.clip(0.5 * axis_angle(R @ self.eef_R(d).T), -E1["near_max_rot_rad"], E1["near_max_rot_rad"]), grip, phase, p, R, (p, p), R)
        self.phases.append({"phase": phase, "steps": n, "converged": True})

    def checkpoint(self, name, p, R):
        d, r = self.x, self.trace[-1]
        V = self.verts(d)
        cR = d.xmat[self.obj_bid["obj"]].reshape(3, 3)
        Rrel = cR @ self.cupR_grasp.T if self.cupR_grasp is not None else np.eye(3)
        yaw = float(np.arctan2(Rrel[1, 0], Rrel[0, 0]))
        jm = np.array(r["joint_margins"])
        obs = {"eef": r["eef"], "eef_quat": r["eef_quat"], "pos_err_m": r["pos_err_m"], "rot_err_rad": r["rot_err_rad"], "q": r["q"],
               "min_joint_margin_rad": float(jm.min()), "min_joint": G.ARM_JOINTS[int(np.argmin(jm))],
               "arm_clear_m": r["arm_clear_m"], "arm_pair": r["arm_pair"], "cup_clear_m": r["cup_clear_m"], "cup_pair": r["cup_pair"],
               "cup_pos": r["cup_pos"], "cup_quat": r["cup_quat"], "cup_lowest_z": float(V[:, 2].min()), "cup_max_y": float(V[:, 1].max()),
               "cup_rise_m": float(V[:, 2].min() - self.cup_low0), "cup_yaw_since_grasp_deg": float(np.degrees(yaw)),
               "cup_contacts": r["cup_contacts"], "pads": r["pads"], "finger_gap_m": r["finger_gap_m"],
               "grasp_drift_m": r["grasp_drift_m"], "grasp_drift_rad": r["grasp_drift_rad"], "cup_shift_m": r["cup_shift_m"]}
        crit = {"position_within_tol": r["pos_err_m"] <= E1["cp_pos_tol_m"], "orientation_within_tol": r["rot_err_rad"] <= E1["cp_rot_tol_rad"],
                "both_pads_on_cup": len(r["pads"]) == 2, "finger_gap_plausible": E1["min_finger_gap_m"] < r["finger_gap_m"] < E1["max_finger_gap_m"]}
        if name == "grasp":
            crit["cup_shift_during_close_within_slip_limit"] = r["cup_shift_m"] <= E1["slip_stop_m"]
        else:
            crit["cup_touches_only_the_gripper"] = not r["cup_contacts"]
            crit["cup_lifted"] = obs["cup_rise_m"] >= E1["lift_m"] - E1["cp_lift_tol_m"]
        if name in ("yaw", "slide", "extraction"):
            crit["cup_yaw_as_commanded"] = abs(yaw - np.radians(E1["yaw_deg"])) <= E1["cp_yaw_tol_rad"]
        if name in ("slide", "extraction"):
            crit["cup_in_front_of_counter_lip"] = obs["cup_max_y"] <= self.op["counter_lip_y"] - D.E0D["extract_margin_m"] + E1["cp_slide_tol_m"]
        if name == "extraction":
            crit["cup_above_counter_and_front_panel"] = obs["cup_lowest_z"] >= self.P["zc"] - E1["cp_final_z_tol_m"]
        crit = {k: bool(v) for k, v in crit.items()}
        cp = {"checkpoint": name, "k": r["k"], "t_env": r["t_env"], "commanded": {"pos": _l(p), "quat": _l(_quat(R))}, "observed": obs,
              "criteria": crit, "passed": all(crit.values())}
        self.cps.append(cp)
        if not cp["passed"]:
            raise Stop(f"checkpoint {name} failed: {[k for k, v in crit.items() if not v]}")

    # ------------------------------------------------------------ the monitored sequence (dry or physical)
    def sequence(self, dry, beta=0.0):
        import mujoco
        P = self.P
        self.dry, self.beta = dry, beta
        if dry:
            self.x = mujoco.MjData(self.m)
            self.x.qpos[:], self.x.qvel[:] = self.d.qpos, 0.0
            mujoco.mj_forward(self.m, self.x)
            self.t = 0
        else:
            self.x = self.d
            self.t = int(self.env.timestep)
        d, b = self.x, self.obj_bid["obj"]
        self.trace, self.cps, self.phases = [], [], []
        self.over = {"te": 0, "rot": 0, "pads": 0}
        self.rel0, self.dry_rel, self.cupR_grasp = None, None, None
        self.cup0, self.cup_low0, self.base0 = d.xpos[b].copy(), float(self.verts(d)[:, 2].min()), d.xpos[self.base_bid].copy()
        stop, grip = None, -1.0
        pg, Rg = P["segs"]["descend"]
        try:
            for name in FREE + ("descend",):
                self.track(name, *P["segs"][name], grip)
            grip = 1.0
            self.hold("close", pg, Rg, grip, E1["close_steps"])
            e, Re = self.eef(d), self.eef_R(d)
            self.rel0 = (Re.T @ (d.xpos[b] - e), Re.T @ d.xmat[b].reshape(3, 3))
            self.cupR_grasp = d.xmat[b].reshape(3, 3).copy()
            self.hold("verify", pg, Rg, grip, E1["verify_steps"])
            self.checkpoint("grasp", pg, Rg)
            for seg, cp in CHECKPOINTS:
                p, R = P["segs"][seg]
                self.track(seg, p, R, grip)
                self.hold("cp_" + cp, p, R, grip, E1["checkpoint_hold_steps"])
                self.checkpoint(cp, p, R)
        except Stop as s:
            last = self.trace[-1] if self.trace else None
            stop = {"reason": str(s), "phase": None if last is None else last["phase"], "k": None if last is None else last["k"],
                    "t_env": None if last is None else last["t_env"],
                    "commanded": None if last is None else {"pos": last["cmd_pos"], "quat": last["cmd_quat"], "action_dpos": last["action_dpos"],
                                                            "action_drot": last["action_drot"], "grip": last["grip"]},
                    "observed": last, "last_checkpoint_passed": self.cps[-1]["checkpoint"] if self.cps and self.cps[-1]["passed"] else
                    (self.cps[-2]["checkpoint"] if len(self.cps) > 1 else None)}
            if not dry and last is not None:
                for _ in range(E1["stopped_hold_steps"]):  # hold in place; logged, not monitored, no further approach
                    if int(self.env.timestep) >= E1["horizon_steps"]:
                        break
                    e, Re = self.eef(d), self.eef_R(d)
                    self.step(np.zeros(3), np.zeros(3), grip, "stopped_hold", e, Re, (e, e), Re, monitor=False)
        return {"mode": ("dry_posture_equilibrium" if beta else "dry_no_posture") if dry else "physical", "completed": stop is None, "stop": stop,
                "checkpoints": self.cps, "phases": self.phases, "phase_stats": self.phase_stats(), "steps": len(self.trace),
                "t_env_end": self.t, "trace": self.trace}

    def phase_stats(self):
        out = {}
        for r in self.trace:
            s = out.setdefault(r["phase"], {"steps": 0, "t_env_first": r["t_env"], "max_te_m": 0.0, "max_rot_err_rad": 0.0, "max_pos_err_m": 0.0,
                                            "min_joint_margin_rad": 9.0, "min_joint": None, "min_arm_clear_m": 9.0, "arm_pair": None,
                                            "min_cup_clear_m": 9.0, "cup_pair": None, "max_grasp_drift_m": None, "max_grasp_drift_rad": None})
            s["steps"] += 1
            s["t_env_last"] = r["t_env"]
            s["max_te_m"], s["max_rot_err_rad"], s["max_pos_err_m"] = max(s["max_te_m"], r["te_m"]), max(s["max_rot_err_rad"], r["rot_err_rad"]), max(s["max_pos_err_m"], r["pos_err_m"])
            jm = np.array(r["joint_margins"])
            if jm.min() < s["min_joint_margin_rad"]:
                s["min_joint_margin_rad"], s["min_joint"] = float(jm.min()), G.ARM_JOINTS[int(np.argmin(jm))]
            if r["arm_clear_m"] < s["min_arm_clear_m"]:
                s["min_arm_clear_m"], s["arm_pair"] = r["arm_clear_m"], r["arm_pair"]
            if r["cup_clear_m"] < s["min_cup_clear_m"]:
                s["min_cup_clear_m"], s["cup_pair"] = r["cup_clear_m"], r["cup_pair"]
            if r["grasp_drift_m"] is not None:
                s["max_grasp_drift_m"] = max(s["max_grasp_drift_m"] or 0.0, r["grasp_drift_m"])
                s["max_grasp_drift_rad"] = max(s["max_grasp_drift_rad"] or 0.0, r["grasp_drift_rad"])
        return out

    # ------------------------------------------------------------ preflight and run
    def preflight(self):
        t0 = time.time()
        checks, detail = {}, {}
        sh = {"record": _sha(ROOT / E1["record"]), "e0d_worker": _sha(ROOT / "f042_e0d_worker.py"), "gate_worker": _sha(ROOT / "f042_gate_worker.py")}
        detail["sha256"] = sh
        checks["P1_evidence_hashes_match"] = (sh["record"] == E1["record_sha256"] and sh["e0d_worker"] == E1["e0d_worker_sha256"]
                                             and sh["gate_worker"] == E1["gate_worker_sha256"])
        rec = json.loads((ROOT / E1["record"]).read_text())
        r0 = next(r for r in rec["stage1"] if r["grasp_index"] == E1["grasp_index"] and r["roll"] == E1["roll"])
        best = r0["extraction"]["best"]
        checks["P2_registered_candidate_is_recorded_best"] = (rec["seed"] == self.seed == E1["seed"] and r0["complete_L1_L4"]
                                                             and (best["lift_m"], best["yaw_deg"], best["dx_m"]) == (E1["lift_m"], E1["yaw_deg"], E1["dx_m"]))
        self.P = P = self.plan()
        tol = E1["record_match_tol"]
        checks["P2_grasp_matches_record"] = bool(np.allclose(P["pg"], [*r0["xy"], r0["grasp_site_z"]], atol=tol))
        ap = P["approach"]
        checks["P2_approach_L1_L3_and_retention"] = bool(ap["L1"] and ap["L2"] and ap["L3"] and ap.get("retention_plausible"))
        ex = P.get("extraction") or {}
        keys = ("slide_m", "final_lift_m", "min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad")
        checks["P2_extraction_checker_reproduces_record"] = bool(P.get("extract_ok") and all(abs(ex[k] - best[k]) <= tol for k in keys))
        checks["P2_recorded_clearance_and_margin_meet_requirements"] = bool(best["min_arm_clear_m"] >= E1["near_clear_stop_m"]
                                                                           and best["min_joint_margin_rad"] >= E1["joint_margin_stop_rad"])
        detail["recorded_best"] = best
        detail["recomputed"] = {"approach": ap, "extraction": ex}
        cc = self.env.robots[0].composite_controller.part_controllers["right"]
        self.q0 = np.array(cc.initial_joint, float)
        ctrl = {"type": type(cc).__name__, "output_max": _l(cc.output_max), "input_max": _l(cc.input_max), "kp": _l(cc.kp), "kd": _l(cc.kd),
                "use_delta": bool(getattr(cc, "use_delta", True)), "goal_update_mode": getattr(cc, "_goal_update_mode", None),
                "input_ref_frame": getattr(cc, "input_ref_frame", None), "control_freq": float(self.env.control_freq),
                "initial_joint": _l(self.q0), "q_now": _l(self.d.qpos[self.qadr]), "env_timestep": int(self.env.timestep)}
        detail["controller"] = ctrl
        checks["P3_controller_is_delta_osc_with_assumed_scaling"] = bool(ctrl["type"] == "OperationalSpaceController" and ctrl["use_delta"]
                                                                        and np.allclose(cc.output_max, E1["assumed_output_max"]) and np.allclose(cc.input_max, 1.0)
                                                                        and ctrl["control_freq"] == G.CONTROL_FREQ and ctrl["input_ref_frame"] == "base")
        checks["P3_no_motion_so_far"] = ctrl["env_timestep"] == 0
        dry = {}
        if "segs" in P:
            detail["waypoints"] = {k: {"pos": _l(p, 6), "quat": _l(_quat(R), 6)} for k, (p, R) in P["segs"].items()}
            for label, beta in (("posture_equilibrium", E1["dry_posture_gain"]), ("no_posture", 0.0)):
                try:
                    dry[label] = self.sequence(True, beta)
                except Exception:
                    dry[label] = {"completed": False, "error": traceback.format_exc(), "checkpoints": [], "phase_stats": {}}
                r = dry[label]
                st = r["phase_stats"].values()
                checks[f"P4_dry_run_{label}_completes_all_checkpoints"] = bool(r["completed"] and len(r["checkpoints"]) == 5 and all(c["passed"] for c in r["checkpoints"]))
                detail[f"dry_{label}"] = {"completed": r["completed"], "stop": None if r.get("stop") is None else {k: r["stop"][k] for k in ("reason", "phase", "k")},
                                          "error": r.get("error"), "steps": r.get("steps"),
                                          "min_arm_clear_m": min((s["min_arm_clear_m"] for s in st), default=None),
                                          "min_near_arm_clear_m": min((s["min_arm_clear_m"] for k, s in r["phase_stats"].items() if k not in FREE), default=None),
                                          "min_joint_margin_rad": min((s["min_joint_margin_rad"] for s in st), default=None),
                                          "min_cup_clear_carried_m": min((s["min_cup_clear_m"] for k, s in r["phase_stats"].items() if k not in REST_OK), default=None)}
            checks["P4_dry_runs_within_horizon"] = all(r.get("steps", 10 ** 6) <= E1["horizon_steps"] for r in dry.values())
        checks["P3_live_state_untouched_by_preflight"] = int(self.env.timestep) == 0 and bool(np.allclose(self.d.qpos[self.qadr], ctrl["q_now"], atol=1e-5))
        checks = {k: bool(v) for k, v in checks.items()}
        return {"seed": self.seed, "passed": all(checks.values()), "checks": checks, "detail": detail, "dry_runs": dry, "constants": E1,
                "tight": self.tg, "opening": self.op, "info": self.info(), "worker_sha256": _sha(__file__), "wall_s": round(time.time() - t0, 1)}

    def run_e1a(self):
        pf = self.preflight()
        res = {"seed": self.seed, "preflight": pf, "executed": False, "physical": None}
        if not pf["passed"]:
            res["outcome"] = "preflight_failed_no_motion"
            return res
        t0 = time.time()
        res["executed"] = True
        res["physical"] = ph = self.sequence(False)
        ph["wall_s"] = round(time.time() - t0, 1)
        ph["native_task_success"] = bool(self.env._check_success())
        res["outcome"] = "extraction_complete" if ph["completed"] else "stopped"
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
                assert int(req["seed"]) == E1["seed"], "E1a is registered for seed 18 only"
                g, res = E1a(req["seed"], D.E0D["group"]), None
            elif req["op"] == "preflight":
                res = g.preflight()
            elif req["op"] == "run":
                res = g.run_e1a()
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
