#!/usr/bin/env python3
"""F046: contact-aware manipulation (evaluation-only, uncommitted; scratch only, NO registered episode).

  python f046_worker.py        JSON-lines protocol: init {seed}, <op> {config}, close      (robocasa env, Python 3.11)

Imports the UNCHANGED frozen F045 worker (and through it F042-F044). No threshold or monitor is changed.

Contact model of a two-pad pinch (reusable; nothing in it is specific to the cup or the task):
  patch      the pad-object contact points at closure (kinematic closure, fingers squeezed a little further), in the hand frame;
  grip force from the finger actuator law of the model (position servo, force-limited), so it depends on the grasped width;
  demand     the gravity wrench of the object about the hand, for any hand attitude;
  utilisation  the smallest fraction s of the friction coefficient with which the contact forces (normal forces limited by the
             grip force) can balance that wrench (linear programme, bisection on s). s > 1: the pinch cannot hold the load.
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
_spec = importlib.util.spec_from_file_location("f045_worker", ROOT / "f045_worker.py")
J5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(J5)
F, A, D, G, M, E1, P5 = J5.F, J5.A, J5.D, J5.G, J5.M, J5.E1, J5.P5

C = {"squeeze_step_m": 1e-4, "squeeze_max_steps": 30, "squeeze_depth_m": 3e-4, "s_max": 4.0, "bisect_iters": 14, "pitch_deg": [0, 20, 40], "roll_deg": [0, 10, -10]}


def utilisation(con, com, mass, f_grip, g_hand, mu):
    """Minimum friction utilisation s for the contact set to balance gravity (direction g_hand, unit, hand frame)."""
    from scipy.optimize import linprog
    n = len(con)
    if n == 0:
        return None
    Wm, pads = np.zeros((6, 3 * n)), sorted({c["pad"] for c in con})
    basis = []
    for i, c in enumerate(con):
        nn = np.array(c["n"])
        t1 = np.cross(nn, [0.0, 0.0, 1.0])
        if np.linalg.norm(t1) < 1e-6:
            t1 = np.cross(nn, [0.0, 1.0, 0.0])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(nn, t1)
        basis.append((nn, t1, t2))
        for k, v in enumerate((nn, t1, t2)):
            Wm[:3, 3 * i + k] = v
            Wm[3:, 3 * i + k] = np.cross(c["p"], v)
    w = np.concatenate([mass * 9.81 * np.asarray(g_hand), np.cross(com, mass * 9.81 * np.asarray(g_hand))])
    scale = np.array([1.0, 1.0, 1.0, 50.0, 50.0, 50.0])              # N and N*m to comparable size

    def feasible(s):
        A_ub, b_ub = [], []
        for i in range(n):                                             # friction pyramid, 8 sides
            for a in np.arange(8) * np.pi / 4:
                r = np.zeros(3 * n)
                r[3 * i], r[3 * i + 1], r[3 * i + 2] = -s * mu, np.cos(a), np.sin(a)
                A_ub.append(r)
                b_ub.append(0.0)
        for p in pads:                                                 # squeeze available per pad
            r = np.zeros(3 * n)
            for i, c in enumerate(con):
                if c["pad"] == p:
                    r[3 * i] = 1.0
            A_ub.append(r)
            b_ub.append(f_grip)
        res = linprog(np.zeros(3 * n), A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=Wm * scale[:, None], b_eq=-w * scale,
                      bounds=[(0, None), (None, None), (None, None)] * n, method="highs")
        return res.status == 0

    if not feasible(C["s_max"]):
        return float("inf")
    lo, hi = 0.0, C["s_max"]
    for _ in range(C["bisect_iters"]):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if feasible(mid) else (mid, hi)
    return float(hi)


class Contact(J5.Joint):
    def patch(self, g):
        """Contact patch, grip force and object inertia in the hand frame for a grasp record."""
        import mujoco
        m, dd = self.m, self.dd
        S, _, cl = self.grasp_state(g)                                # dd: arm at the grasp, fingers at first two-pad contact
        pads = {x: ("pad1" if "finger1_pad" in self.gname(x) else "pad2") for x in self.grip_g if "pad" in self.gname(x) and "finger" in self.gname(x)}

        def contacts():
            out = []
            for ct in dd.contact[: dd.ncon]:
                g1, g2 = int(ct.geom1), int(ct.geom2)
                if (g1 in pads and g2 in self.tgt) or (g2 in pads and g1 in self.tgt):
                    pg, og = (g1, g2) if g1 in pads else (g2, g1)
                    nrm = np.array(ct.frame[:3]) * (1.0 if g1 in pads else -1.0)      # from the pad into the object
                    out.append((pads[pg], np.array(ct.pos), nrm, float(ct.dist), self.gname(og)))
            return out

        for _ in range(C["squeeze_max_steps"]):
            cs = contacts()
            deep = {p: min([c[3] for c in cs if c[0] == p], default=1.0) for p in ("pad1", "pad2")}
            if all(v <= -C["squeeze_depth_m"] for v in deep.values()):
                break
            for k, p in enumerate(("pad1", "pad2")):
                if deep[p] > -C["squeeze_depth_m"]:
                    dd.qpos[self.fq[k]] -= np.sign(dd.qpos[self.fq[k]]) * C["squeeze_step_m"]
            mujoco.mj_forward(m, dd)
        cs = contacts()
        Rw, ps = dd.site_xmat[self.site].reshape(3, 3).copy(), dd.site_xpos[self.site].copy()
        b = self.obj_bid["obj"]
        con = [{"pad": c[0], "p": (Rw.T @ (c[1] - ps)).tolist(), "n": (Rw.T @ c[2]).tolist(), "dist": c[3], "geom": c[4]} for c in cs]
        half = [abs(float(dd.qpos[self.fq[0]])), abs(float(dd.qpos[self.fq[1]]))]
        act = [a for a in range(m.nu) if "gripper" in m.actuator(a).name]
        kp, fmax = float(m.actuator_gainprm[act[0]][0]), float(m.actuator_forcerange[act[0]][1])
        mu = float(max(max(m.geom_friction[x][0] for x in pads), max(m.geom_friction[x][0] for x in self.tgt)))
        ext = {}
        for p in ("pad1", "pad2"):
            P = np.array([c["p"] for c in con if c["pad"] == p])
            ext[p] = {"points": len(P), "extent_y_mm": float(np.ptp(P[:, 1]) * 1e3) if len(P) else 0.0, "extent_z_mm": float(np.ptp(P[:, 2]) * 1e3) if len(P) else 0.0}
        return {"contacts": con, "patch": ext, "closure_gap_mm": 1e3 * sum(half), "grip_force_N": float(min(fmax, kp * min(half))), "mu": mu, "mass_kg": float(m.body_subtreemass[b]),
                "com_hand": (Rw.T @ (dd.subtree_com[b] - ps)).tolist(), "R_hand": Rw.tolist(), "retention_plausible": cl["retention_plausible"]}

    def load_cases(self, pt, Rs):
        """Utilisation for a list of hand orientations (world rotation matrices)."""
        out = []
        for R in Rs:
            gh = np.asarray(R).T @ np.array([0.0, 0.0, -1.0])
            out.append(utilisation(pt["contacts"], np.array(pt["com_hand"]), pt["mass_kg"], pt["grip_force_N"], gh, pt["mu"]))
        return out

    def analyse(self, cfg):
        """Contact model for the grasp that a recorded run executed, next to what that run measured."""
        t0 = time.time()
        self.prep44()
        res = json.loads((ROOT / cfg["result"].format(seed=self.seed)).read_text())
        if not res.get("chosen"):
            return {"seed": self.seed, "outcome": "no_chosen_grasp", "brief": ["no_chosen_grasp"], "wall_s": 0}
        gk = res["chosen"]["grasp"]
        gr = json.loads((ROOT / cfg["grasps"].format(seed=self.seed)).read_text())["grasps"]
        g = next(x for x in gr if all(x[k] == gk[k] for k in ("cand", "tilt_deg", "azimuth_deg", "roll", "depth_m")))
        pt = self.patch(g)
        R0 = np.array(pt["R_hand"])
        cases = {}
        for th in C["pitch_deg"]:
            for ro in C["roll_deg"]:
                Rp = A.P4W.rx(-th) @ R0                                          # the path family pitches about world x
                yh = Rp[:, 1]
                from scipy.spatial.transform import Rotation
                Rr = Rotation.from_rotvec(np.radians(ro) * yh).as_matrix() @ Rp  # extra roll about the handle axis
                cases[f"pitch{th}_roll{ro}"] = self.load_cases(pt, [Rr])[0]
        dy = (res.get("trial") or {}).get("dynamic") or {}
        out = {"seed": self.seed, "model": self.geo["object"]["model"], "grasp": {k: gk[k] for k in ("tilt_deg", "azimuth_deg", "depth_m", "roll")}, "skew_deg": J5.skew(g),
               "patch": pt["patch"], "n_contacts": len(pt["contacts"]), "closure_gap_mm": pt["closure_gap_mm"], "grip_force_N": pt["grip_force_N"], "mu": pt["mu"], "mass_g": pt["mass_kg"] * 1e3,
               "com_hand_mm": [1e3 * v for v in pt["com_hand"]], "contacts": pt["contacts"], "utilisation": cases, "utilisation_max": max(v for v in cases.values()),
               "observed": {"outcome": res["outcome"], "stop": (dy.get("stop") or {}).get("reason"), "max_grasp_drift_rad": dy.get("max_grasp_drift_rad"), "max_grasp_drift_m": dy.get("max_grasp_drift_m"),
                            "drift_by_phase": dy.get("drift_by_phase")}, "wall_s": round(time.time() - t0, 1)}
        out["brief"] = [res["outcome"][:16], round(out["skew_deg"], 1), out["n_contacts"], round(out["grip_force_N"], 1), round(cases["pitch0_roll0"], 3), round(out["utilisation_max"], 3), dy.get("max_grasp_drift_rad")]
        return out


    # ------------------------------------------------------------ dynamic contact state (scratch dynamics)
    def contact_state(self):
        """Gripper-object contacts of the scratch dynamic state: points and forces in the hand frame, friction utilisation."""
        import mujoco
        m, d = self.m, self.x
        Rw, ps = d.site_xmat[self.site].reshape(3, 3), d.site_xpos[self.site]
        out, f6 = [], np.zeros(6)
        for i in range(d.ncon):
            ct = d.contact[i]
            g1, g2 = int(ct.geom1), int(ct.geom2)
            if (g1 in self.grip_g) == (g2 in self.grip_g) or not ({g1, g2} & self.tgt):
                continue
            gg = g1 if g1 in self.grip_g else g2
            mujoco.mj_contactForce(m, d, i, f6)
            fr = np.array(ct.frame).reshape(3, 3)
            sgn = 1.0 if g1 in self.grip_g else -1.0
            n = self.gname(gg)
            out.append({"finger": "f1" if "finger1" in n else "f2" if "finger2" in n else "hand", "pad": "pad" in n, "p": (Rw.T @ (np.array(ct.pos) - ps)).tolist(), "n": (Rw.T @ (sgn * fr[0])).tolist(),
                        "fn": float(f6[0]), "ft": float(np.hypot(f6[1], f6[2])), "ft_hand": (Rw.T @ (sgn * (f6[1] * fr[1] + f6[2] * fr[2]))).tolist(), "mu": float(ct.friction[0]), "dist": float(ct.dist)})
        act = [c for c in out if c["fn"] > 1e-4]
        summ = {"points": len(act), "points_by_finger": {k: sum(c["finger"] == k for c in act) for k in ("f1", "f2", "hand")}, "non_pad_points": sum(not c["pad"] for c in act),
                "normal_force_N": {k: float(sum(c["fn"] for c in act if c["finger"] == k)) for k in ("f1", "f2")},
                "utilisation_max": max((c["ft"] / (c["mu"] * c["fn"]) for c in act), default=None), "utilisation_force_weighted": (sum(c["ft"] for c in act) / max(sum(c["mu"] * c["fn"] for c in act), 1e-9)) if act else None,
                "extent_y_mm": float(np.ptp([c["p"][1] for c in act]) * 1e3) if act else 0.0, "extent_z_mm": float(np.ptp([c["p"][2] for c in act]) * 1e3) if act else 0.0,
                "normal_tilt_deg": max((float(np.degrees(np.arccos(min(1.0, abs(c["n"][0]))))) for c in act), default=None),
                "finger_q": [float(d.qpos[self.fq[0]]), float(d.qpos[self.fq[1]])]}
        return summ, act

    def probe46(self, cfg):
        """Grasp micro-rollout (scratch dynamics): start at the planned pre-grasp posture, descend, close, verify, lift off, settle,
        hold. Records the dynamic contact state and the in-hand motion. No approach replay, no extraction."""
        import mujoco
        t0 = time.time()
        cfg = {**A.DEFAULT, **F.PLAN, **J5.J, **cfg}
        self.prep44()
        gr = json.loads((ROOT / cfg["grasps"].format(seed=self.seed)).read_text())["grasps"]
        res = json.loads((ROOT / cfg["result"].format(seed=self.seed)).read_text()) if cfg.get("result") else {}
        if not res.get("chosen"):
            return {"seed": self.seed, "outcome": "no_chosen_grasp", "brief": ["no_chosen_grasp"], "wall_s": 0}, None
        gk = res["chosen"]["grasp"]
        g = next(x for x in gr if all(x[k] == gk[k] for k in ("cand", "tilt_deg", "azimuth_deg", "roll", "depth_m")))
        h = self.lift_height(cfg)
        A.P4W.P4["lift_off_m"], P5["lift_off_m"] = h, h
        A.P6["gate_m"] = A.MON + cfg["gate_margin_m"]
        self.cfg, self.sync = cfg, bool(cfg["sync_rotation"])
        S, route, cl = self.grasp_state(g)
        p1 = S["p"] + np.array([0.0, 0.0, h])
        self._plan45 = {"segs": [("lift_off", p1, S["R"], J5.NEAR, True, True)], "zc": 0.0, "recorded": {"min_arm_clear_m": 0.0, "min_cup_clear_m": 0.0, "min_joint_margin_rad": 0.0}, "final_yaw_deg": 0.0, "lift_h_m": h}
        try:
            self.build({"f044": g})
        except D.Fail as f:
            return {"seed": self.seed, "outcome": "lift_not_feasible", "brief": ["lift_not_feasible", f.reason], "wall_s": round(time.time() - t0, 1)}, None
        dd = self._reset_dd()                                           # posture at the pre-grasp point (kinematic, posture model)
        self.run([(n, p, R, F.FREE, False, False) for n, p, R in self.route44[:-1]], self.eef(dd), self.eef_R(dd))
        q_pre = dd.qpos[self.qadr].copy()
        X = A.P5W.X
        X.set_horizon(P5["horizon_steps"])
        self.fast, self.stage = ("descend",), "B"
        self.dynfull = X.P0.DynG(self)
        self.begin(True)
        d, b = self.x, self.obj_bid["obj"]
        d.qpos[self.qadr], d.qvel[:] = q_pre, 0.0
        mujoco.mj_forward(self.m, d)
        log, exc, grip = [], None, -1.0
        pg, Rg = self.P["segs"]["descend"]

        def snap(tag):
            cs, pts = self.contact_state()
            t = self.trace[-1]
            log.append({"at": tag, "k": t["k"], "drift_rad": t["grasp_drift_rad"], "drift_m": t["grasp_drift_m"], **cs, "points_detail": pts if tag in ("verify", "hold_end") else None})

        try:
            self.track(*self.route44[-1], grip)
            self.grip = grip = 1.0
            self.hold("close", pg, Rg, grip, E1["close_steps"])
            e, Re = self.eef(d), self.eef_R(d)
            self.rel0 = (Re.T @ (d.xpos[b] - e), Re.T @ d.xmat[b].reshape(3, 3))
            self.cupR_grasp = d.xmat[b].reshape(3, 3).copy()
            self.hold("verify", pg, Rg, grip, E1["verify_steps"])
            snap("verify")
            self.checkpoint("grasp", pg, Rg)
            self.track("lift_off", p1, S["R"], grip)
            snap("lift_off")
            self.lift_settle(p1, S["R"], grip)
            snap("settle")
            for k in range(cfg.get("probe_hold_blocks", 4)):
                self.hold("cp_lift", p1, S["R"], grip, 10)
                snap(f"hold_{k}")
            snap("hold_end")
        except M.Stop as st:
            exc = st
        r = self.finish(exc, "scratch_dynamic", None)
        self.dynfull = None
        tr = r["trace"]
        hold = [t for t in tr if t["phase"] == "cp_lift"]
        rate = (hold[-1]["grasp_drift_rad"] - hold[0]["grasp_drift_rad"]) / max(len(hold) - 1, 1) if len(hold) > 5 else None
        ob = (res.get("trial") or {}).get("dynamic") or {}
        out = {"seed": self.seed, "model": self.geo["object"]["model"], "mass_g": self.tg["mass_kg"] * 1e3, "grasp": {k: gk[k] for k in ("tilt_deg", "azimuth_deg", "depth_m", "roll")}, "skew_deg": J5.skew(g),
               "kinematic_closure_gap_mm": cl["closure_gap_m"] * 1e3, "stop": None if r["stop"] is None else {k: r["stop"][k] for k in ("reason", "phase")}, "steps": r["steps"], "log": log,
               "hold_drift_rate_mrad_per_step": None if rate is None else 1e3 * rate, "full_run": {"outcome": res.get("outcome"), "stop": (ob.get("stop") or {}).get("reason"), "max_grasp_drift_rad": ob.get("max_grasp_drift_rad"),
               "drift_by_phase": ob.get("drift_by_phase")}, "wall_s": round(time.time() - t0, 1)}
        v = next((x for x in log if x["at"] == "hold_end"), log[-1] if log else {})
        out["outcome"] = "probe_complete" if exc is None else "probe_stopped"
        out["brief"] = [out["outcome"], round(out["skew_deg"], 1), v.get("points"), v.get("points_by_finger"), None if v.get("utilisation_max") is None else round(v["utilisation_max"], 2), v.get("normal_force_N"),
                        None if rate is None else round(1e3 * rate, 3), ob.get("max_grasp_drift_rad")]
        return out, tr


    # ------------------------------------------------------------ predictive carried rollout and contact-aware selection
    _selecting, _g46 = False, None

    def build(self, c):
        self._g46 = c["f044"]
        return super().build(c)

    def rollout(self):
        """Predict the carried phase of the CURRENT candidate (grasp + extraction plan set by build): scratch dynamics started at
        the planned pre-grasp posture, then descend, close, lift off and the whole extraction with every monitor active.
        Returns what a runtime could observe: in-hand motion, pad contact, clearances, and the monitor stop if one fires."""
        import mujoco
        t0 = time.time()
        route = self.route44
        dd = self._reset_dd()
        self.run([(n, p, R, F.FREE, False, False) for n, p, R in route[:-1]], self.eef(dd), self.eef_R(dd))
        q_pre = dd.qpos[self.qadr].copy()
        X = A.P5W.X
        X.set_horizon(P5["horizon_steps"])
        self.fast, self.stage = ("descend",), "B"
        self.dynfull = X.P0.DynG(self)
        self.begin(True)
        self.x.qpos[self.qadr], self.x.qvel[:] = q_pre, 0.0
        mujoco.mj_forward(self.m, self.x)
        self.route44, exc = route[-2:], None
        try:
            self.extraction_new()
        except M.Stop as st:
            exc = st
        r = self.finish(exc, "scratch_dynamic", None)
        self.route44, self.dynfull = route, None
        tr = r["trace"]
        held = [t for t in tr if t["grasp_drift_rad"] is not None and t["phase"] != A.EW.HOLD]
        car = [t for t in tr if t["phase"] in A.P5W.CARRIED and t["phase"] != "lift_off"]
        cps = {c["checkpoint"]: c["passed"] for c in r["checkpoints"]}
        return {"completed": bool(r["completed"] and cps.get("extraction")), "stop": None if r["stop"] is None else r["stop"]["reason"], "stop_phase": None if r["stop"] is None else r["stop"]["phase"],
                "max_drift_rad": max((t["grasp_drift_rad"] for t in held), default=None), "max_drift_m": max((t["grasp_drift_m"] for t in held), default=None),
                "min_cup_clear_m": min((t["cup_clear_m"] for t in car), default=None), "min_arm_clear_m": min((t["arm_clear_m"] for t in tr), default=None),
                "pads_lost_steps": sum(len(t["pads"]) < 2 for t in car), "carried_steps": r["steps"], "wall_s": round(time.time() - t0, 1)}

    def joint_path(self):
        """Whole-path preflight of F045, plus (during selection only) the predictive rollout: a candidate is accepted only if the
        predicted carried phase completes with in-hand motion inside a fraction of the slip limits."""
        jp = super().joint_path()
        if not self._selecting or not (jp["continuous"] and jp["per_step_motion_within_limit"]):
            return jp
        cfg, g = self.cfg, self._g46
        key = (g["cand"], g["tilt_deg"], g["azimuth_deg"], g["roll"], g["depth_m"])
        if len(self._pred) >= cfg["max_rollouts"]:
            jp["per_step_motion_within_limit"] = False
            return jp
        pr = self.rollout()
        ok = bool(pr["completed"] and pr["max_drift_rad"] <= cfg["rollout_drift_frac"] * E1["slip_rot_stop_rad"] and pr["max_drift_m"] <= cfg["rollout_drift_frac"] * E1["slip_stop_m"] and pr["pads_lost_steps"] == 0)
        self._pred.append({"grasp": {"cand": key[0], "tilt_deg": key[1], "azimuth_deg": key[2], "roll": key[3], "depth_m": key[4]}, "skew_deg": J5.skew(g), "accepted": ok, **pr})
        if not ok:
            jp["per_step_motion_within_limit"] = False            # makes the F045 selection loop move on to its next candidate
        return jp

    def trial6(self, c, stage, faults):
        self._selecting = False
        return super().trial6(c, stage, faults)

    def auto46(self, cfg):
        cfg = {**C46, **cfg}
        self._selecting, self._pred = bool(cfg["use_rollout"]), []
        if cfg.get("carried_cap_m"):                                  # experiment only: command cap of the slow (near / carried) phases
            E1["near_max_step_m"] = cfg["carried_cap_m"]
        res, tr = self.auto45(cfg)
        self._selecting = False
        res["rollouts"] = self._pred
        acc = next((p for p in self._pred if p["accepted"]), None)
        res["predicted"] = acc
        if res.get("outcome") == "no_extraction_plan" and self._pred:
            res["outcome"] = "predicted_unstable_not_attempted"
            res["brief"] = [res["outcome"]] + res["brief"][1:]
        dy = (res.get("trial") or {}).get("dynamic") or {}
        if acc and dy:
            res["prediction_error"] = {"drift_rad": None if dy.get("max_grasp_drift_rad") is None else dy["max_grasp_drift_rad"] - acc["max_drift_rad"],
                                       "cup_clear_m": None if dy.get("min_carried_cup_clear_m") is None else dy["min_carried_cup_clear_m"] - acc["min_cup_clear_m"], "completed_match": bool(dy.get("extraction_complete")) == acc["completed"]}
        res["brief"] = res["brief"] + [len(self._pred), None if acc is None else round(acc["max_drift_rad"], 3), dy.get("max_grasp_drift_rad")]
        return res, tr


C46 = {"use_rollout": True, "max_rollouts": 8, "rollout_drift_frac": 0.8}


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
                g = Contact(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "analyse":
                res = g.analyse(req.get("config", {}))
            elif req["op"] in ("probe46", "auto46"):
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
