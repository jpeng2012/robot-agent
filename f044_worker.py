#!/usr/bin/env python3
"""F044: grasp and approach planner (evaluation-only, uncommitted; scratch only, NO registered episode).

  python f044_worker.py        JSON-lines protocol: init {seed}, <op> {config}, close      (robocasa env, Python 3.11)

Imports the UNCHANGED frozen F043 algorithm (f043_auto_worker.py) and, through it, the F042 checker, executor, monitors and
scratch dynamics. The registered environment is built and reset, never stepped. No threshold is changed.

  grasps   grasp-first generation: grasp frames over the cup's graspable points x approach directions x wrist rolls;
           1. floating-gripper prefilter (hand, fingers, link 7 placed at the pose; no arm): clearance at the grasp and along
              the retreat, fingertip height, no cup penetration;
           2. arm IK at the grasp pose, joint margin, whole-arm clearance (near limit), contact rules;
           3. closing sweep (the F042 two-pad closure test, same code path as E0d.approach);
           4. retreat along the approach axis until the whole arm is back at the free-space limit -> pre-grasp.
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
_spec = importlib.util.spec_from_file_location("f043_auto_worker", ROOT / "f043_auto_worker.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)
D, G, M, E1, P5 = A.D, A.G, A.M, A.E1, A.P5
FREE, NEAR = D.E0D["free_clear_m"], D.E0D["near_clear_m"]

CFG = {"tilt_deg": [15, 30, 45, 60], "azimuth_deg": [0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180], "min_projected_finger_axis": 0.5,
       "float_retreat_m": [0.02, 0.04, 0.06, 0.08], "retreat_step_m": 0.01, "retreat_max_m": 0.30, "pre_margin_m": 0.010, "max_full_checks": 4000, "ik_starts": 16, "max_postures": 3, "waypoint_joint_step_rad": 0.7, "far_extra_m": 0.12, "far_clear_m": 0.05, "long_way_min_rad": 1.6, "extra_depths_m": []}


POSTURE = {"gain": 0.3, "max_iters": 80, "mass_refresh": 4, "null_tol_rad": 1e-3, "step_clip_rad": 0.05}


class Plan(A.Auto):
    # ------------------------------------------------------------ posture model of the OSC controller
    def _ik(self, dd, p, R):
        """Replaces the plain IK continuation of the F042 checker. The controller's null-space term pulls the arm toward its
        initial joints, so at a hand pose the arm settles at the posture closest to them in the mass metric. Continuation from
        the current dd posture (keeps the branch); returns the task error like the original."""
        import mujoco
        m, qa, va = self.m, self.qadr, self.vadr
        if not hasattr(self, "_qi"):
            self._qi = np.array(self.env.robots[0].composite_controller.part_controllers["right"].initial_joint, float)
            self._Mf = np.zeros((m.nv, m.nv))
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        I7 = np.eye(len(qa))
        q_in = dd.qpos[qa].copy()
        for it in range(POSTURE["max_iters"]):
            mujoco.mj_kinematics(m, dd)
            mujoco.mj_comPos(m, dd)
            err = p - dd.site_xpos[self.site]
            rerr = G.axis_angle(R @ dd.site_xmat[self.site].reshape(3, 3).T)
            mujoco.mj_jacSite(m, dd, jp, jr, self.site)
            J = np.vstack([jp[:, va], jr[:, va]])
            if it % POSTURE["mass_refresh"] == 0:
                mujoco.mj_crb(m, dd)
                mujoco.mj_fullM(m, self._Mf, dd.qM)
                Mi = np.linalg.inv(self._Mf[np.ix_(va, va)])
            Jp = Mi @ J.T @ np.linalg.inv(J @ Mi @ J.T + 1e-6 * np.eye(6))
            q = dd.qpos[qa]
            dn = (I7 - Jp @ J) @ (POSTURE["gain"] * (self._qi - q))
            dq = Jp @ np.concatenate([err, rerr]) + dn
            dd.qpos[qa] = np.clip(q + np.clip(dq, -POSTURE["step_clip_rad"], POSTURE["step_clip_rad"]), self.rng[:, 0] + 0.01, self.rng[:, 1] - 0.01)
            if np.linalg.norm(err) < G.IK_POS_TOL * 0.3 and np.linalg.norm(rerr) < G.IK_ROT_TOL * 0.3 and np.linalg.norm(dn) < POSTURE["null_tol_rad"]:
                break
        self._dq = max(getattr(self, "_dq", 0.0), float(np.max(np.abs(dd.qpos[qa] - q_in))))
        return float(np.linalg.norm(err)), float(np.linalg.norm(rerr))

    # ------------------------------------------------------------ floating gripper (no arm): fast necessary condition
    def prep44(self):
        import mujoco
        self.prep()
        m = self.m
        fd = mujoco.MjData(m)
        fd.qpos[:] = self.d.qpos
        fd.qpos[self.fq[0]], fd.qpos[self.fq[1]] = G.FINGER_OPEN, -G.FINGER_OPEN
        mujoco.mj_forward(m, fd)
        ps, Rs = fd.site_xpos[self.site].copy(), fd.site_xmat[self.site].reshape(3, 3).copy()
        self.fl_g = [g for g in self.armcol if g in self.grip_g or "link7" in self.gname(g)]
        self.fl_rel = {g: (Rs.T @ (fd.geom_xpos[g] - ps), Rs.T @ fd.geom_xmat[g].reshape(3, 3)) for g in self.fl_g}
        self.fd = fd
        self.q0 = self.d.qpos[self.qadr].copy()
        self.floor_z = self.geo["drawer"]["interior_bottom_z"]
        self.tgt_l = np.array(sorted(self.tgt))
        self.kd = mujoco.MjData(m)
        self.kd.qpos[:] = self.d.qpos
        self.rs = np.random.default_rng(1000 + self.seed)

    def float_clear(self, p, R):
        fd = self.fd
        for g, (rp, rR) in self.fl_rel.items():
            fd.geom_xpos[g] = p + R @ rp
            fd.geom_xmat[g] = (R @ rR).reshape(-1)
        ce, pair = self._mind(fd, self.fl_g, self.env_nt)
        self._fpair = pair
        return ce, self._mind(fd, self.fl_g, self.tgt_l)[0]

    # ------------------------------------------------------------ grasp frames
    def frames(self, cfg):
        gb = json.loads(json.dumps(self.geo2, default=float))
        gb["counter"]["front_y"] = 1e9
        cands, why = self.candidates(gb, self.tg)
        dirs = [(0, 0)] + [(t, az) for t in cfg["tilt_deg"] for az in cfg["azimuth_deg"]]
        out = []
        cands = cands + [{**c, "depth_m": d} for c in cands if c["depth_m"] == min(G.E0C["grasp_depths_m"]) for d in cfg["extra_depths_m"]]
        for ci, c in enumerate(cands):
            top = np.array([c["xy"][0], c["xy"][1], c["local_top_z"]])
            for t, az in dirs:
                a = D.rz(az) @ np.array([0.0, np.sin(np.radians(t)), -np.cos(np.radians(t))])
                f = np.array(c["finger_axis"], float)
                f = f - (f @ a) * a
                if np.linalg.norm(f) < cfg["min_projected_finger_axis"]:
                    continue
                f /= np.linalg.norm(f)
                for rs in (1, -1):
                    x = rs * f
                    out.append({"cand": ci, "xy": c["xy"], "axis": c["axis"], "depth_m": c["depth_m"], "tilt_deg": t, "azimuth_deg": az, "roll": "roll_a" if rs > 0 else "roll_b",
                                "pg": top + a * c["depth_m"], "Rg": np.column_stack([x, np.cross(a, x), a])})
        return out, len(cands), why

    def closure(self, dd, Rg):
        """Two-pad closing sweep at the grasp configuration in dd (E0d.approach logic, unchanged thresholds)."""
        import mujoco
        m, f3, Ns = self.m, Rg[:, 0], D.E0D["sweep_steps"]
        first, normal = {}, {}
        for k in range(1, Ns + 1):
            dd.qpos[self.fq[0]], dd.qpos[self.fq[1]] = G.FINGER_OPEN * (1 - k / Ns), -G.FINGER_OPEN * (1 - k / Ns)
            mujoco.mj_forward(m, dd)
            for ct in dd.contact[: dd.ncon]:
                g1, g2 = int(ct.geom1), int(ct.geom2)
                x, y = g1 in self.grip_g, g2 in self.grip_g
                if x == y:
                    continue
                gg, og = (g1, g2) if x else (g2, g1)
                if og in self.robot:
                    continue
                if og not in self.tgt:
                    return {"ok": False, "reason": "sweep_contact", "detail": self.gname(og)}
                n = self.gname(gg)
                if "finger" not in n:
                    return {"ok": False, "reason": "hand_body_contact_with_cup", "detail": n}
                key = "pad1" if "finger1_pad" in n else "pad2" if "finger2_pad" in n else None
                if key and key not in first:
                    first[key], normal[key] = k, float(abs(np.array(ct.frame[:3]) @ f3))
            if len(first) == 2:
                break
        if len(first) < 2:
            return {"ok": False, "reason": "no_two_pad_closure", "detail": first}
        ac, ap = self.arm_clear(dd)
        if ac < NEAR:
            return {"ok": False, "reason": "arm_clearance_closed", "detail": {"m": ac, "pair": ap}}
        asym = abs(first["pad1"] - first["pad2"]) * G.FINGER_OPEN / Ns
        align = min(normal.values())
        return {"ok": True, "closure_gap_m": float(abs(dd.qpos[self.fq[0]]) + abs(dd.qpos[self.fq[1]])), "closing_asymmetry_m": float(asym), "pad_normal_alignment": align,
                "retention_plausible": bool(align >= D.E0D["retention_alignment"] and asym <= D.E0D["retention_asymmetry_m"])}

    def home_rotation(self, Rg, way):
        """Orientation waypoints for turning the hand to Rg at the reset position: the short way, or the long way round
        (other wrist branch), in steps below 120 degrees so the direction is unambiguous."""
        R0 = self.eef_R()
        v = G.axis_angle(Rg @ R0.T)
        th = float(np.linalg.norm(v))
        if way == "short" or th < 1e-6:
            return [Rg]
        from scipy.spatial.transform import Rotation
        ax, tot = v / th, th - 2 * np.pi
        return [Rotation.from_rotvec(ax * tot * k / 3).as_matrix() @ R0 for k in (1, 2)] + [Rg]

    def _reset_dd(self):
        import mujoco
        dd = self.dd
        dd.qpos[:], dd.qvel[:] = self.d.qpos, 0.0
        dd.qpos[self.fq[0]], dd.qpos[self.fq[1]] = G.FINGER_OPEN, -G.FINGER_OPEN
        mujoco.mj_forward(self.m, dd)
        return dd

    def relax(self, dd, p, R):
        """Posture-model equilibrium at a fixed hand pose, from the posture in dd."""
        for _ in range(12):
            q = dd.qpos[self.qadr].copy()
            e = self._ik(dd, p, R)
            if np.max(np.abs(dd.qpos[self.qadr] - q)) < 2e-3:
                break
        return e

    def static_ok(self, dd, e, thr):
        import mujoco
        mujoco.mj_forward(self.m, dd)
        if e[0] >= G.IK_POS_TOL or e[1] >= G.IK_ROT_TOL:
            return "ik", None
        mg = self._margin(dd)
        if mg < D.E0D["joint_margin_rad"]:
            return "joint_margin", mg
        bc = self.bad_contact(dd, False, False)
        if bc:
            return "contact", bc
        ac, ap = self.arm_clear(dd)
        if ac < thr:
            return "arm_clearance", {"m": ac, "pair": ap}
        return None, (ac, ap, mg)

    def goal_postures(self, pg, Rg, cfg):
        """Arm postures that hold the hand at the grasp pose AND are equilibria of the controller's posture law: multi-start IK
        (reset posture first, then seeded random starts), each relaxed with the posture model; statically valid ones only."""
        plain = G.GateE0c._ik
        out, why = [], {}
        for k in range(cfg["ik_starts"]):
            dd = self._reset_dd()
            if k:
                dd.qpos[self.qadr] = self.rs.uniform(self.rng[:, 0] + 0.1, self.rng[:, 1] - 0.1)
            for _ in range(6):
                e = plain(self, dd, pg, Rg)
                if e[0] < G.IK_POS_TOL and e[1] < G.IK_ROT_TOL:
                    break
            else:
                why["ik"] = why.get("ik", 0) + 1
                continue
            e = self.relax(dd, pg, Rg)
            bad, info = self.static_ok(dd, e, NEAR)
            if bad:
                why[bad] = why.get(bad, 0) + 1
                continue
            q = dd.qpos[self.qadr].copy()
            if any(np.max(np.abs(q - o["q"])) < 0.05 for o in out):
                continue
            out.append({"q": q, "arm_clear_m": info[0], "arm_pair": info[1], "joint_margin_rad": info[2], "start": k})
            if len(out) >= cfg["max_postures"]:
                break
        return sorted(out, key=lambda o: -min(o["arm_clear_m"], 0.03) - 0.01 * o["joint_margin_rad"]), why

    def fk(self, q):
        import mujoco
        fd = self.kd
        fd.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, fd)
        return fd.site_xpos[self.site].copy(), fd.site_xmat[self.site].reshape(3, 3).copy()

    def proposals(self, q_pre, pre, Rg, cfg):
        """Free-space route proposals reset -> pre-grasp, as hand-pose waypoints (the controller is a hand-pose controller):
        joint-space interpolation toward the pre-grasp posture, directly and through a raised posture."""
        q0 = self.q0
        n = max(2, int(np.ceil(np.max(np.abs(q_pre - q0)) / cfg["waypoint_joint_step_rad"])))
        direct = [self.fk(q0 + (q_pre - q0) * k / n) for k in range(1, n)] + [(pre, Rg)]
        out = [("joint", direct)]
        hi = np.array([pre[0], pre[1], max(pre[2], self.geo["counter"]["top_z"] + G.SAFE_DZ)])
        if hi[2] - pre[2] > 0.03:
            out.append(("joint_hover", direct[:-1] + [(hi, Rg), (pre, Rg)]))
        p0 = self.eef()
        th = float(np.linalg.norm(G.axis_angle(Rg @ self.eef_R().T)))
        front = np.array([pre[0], min(pre[1], self.op["counter_lip_y"] - 0.15), hi[2]])
        for way in ["short"] + (["long"] if th > cfg["long_way_min_rad"] else []):       # hand-pose templates: turn at the reset position, then go
            turn = [(p0, R) for R in self.home_rotation(Rg, way)]
            for via, mid in (("direct", []), ("hover", [(hi, Rg)]), ("front", [(front, Rg)])):
                out.append((f"turn_{way}_{via}", turn + mid + [(pre, Rg)]))
        return out

    def grasp_check(self, pg, Rg, cfg):
        """Arm-level check of one grasp frame. Returns (stage reached, record)."""
        import mujoco
        m, a = self.m, Rg[:, 2]
        posts, why = self.goal_postures(pg, Rg, cfg)
        if not posts:
            k = max(why, key=why.get) if why else "ik"
            return ("ik" if k in ("ik", "joint_margin") else "arm"), {"reason": k, "detail": why}
        order = {"retreat": 2, "route": 3, "closure": 4}
        last = None
        for po in posts:
            dd = self._reset_dd()
            dd.qpos[self.qadr] = po["q"]
            s, pre = 0.0, None
            while s < cfg["retreat_max_m"]:                            # retreat along the approach axis to the free-space limit
                s += cfg["retreat_step_m"]
                e = self._ik(dd, pg - a * s, Rg)
                bad, info = self.static_ok(dd, e, NEAR)
                if bad:
                    break
                if info[0] >= self.pre_thr:
                    pre, q_pre = pg - a * s, dd.qpos[self.qadr].copy()
                    break
            if pre is None:
                r = ("retreat", {"reason": bad or "no_free_pre_grasp", "detail": {"at_m": s}})
                last = r if last is None or order[r[0]] >= order[last[0]] else last
                continue
            far, q_far, sf = pre, q_pre, s
            while sf < s + cfg["far_extra_m"]:                          # keep backing out to a roomier point: the free route ends there
                sf += cfg["retreat_step_m"]
                e = self._ik(dd, pg - a * sf, Rg)
                bad, info = self.static_ok(dd, e, self.pre_thr)
                if bad:
                    break
                far, q_far = pg - a * sf, dd.qpos[self.qadr].copy()
                if info[0] >= cfg["far_clear_m"]:
                    break
            for kind, wps in self.proposals(q_far, far, Rg, cfg):       # forward check with the F042 swept-path checker
                segs = [("transit", p, R, FREE, False, False) for p, R in wps] + [("pre_grasp", pre, Rg, FREE, False, False), ("descend", pg, Rg, NEAR, False, False)]
                dd = self._reset_dd()
                self._dq = 0.0
                try:
                    st = self.run(segs, self.eef(dd), self.eef_R(dd))
                except D.Fail as f:
                    r = ("route", {"reason": f"{f.seg}:{f.reason}" + (":" + f.detail["pair"][0].split("_")[-2] + "~" + f.detail["pair"][1][-12:] if isinstance(f.detail, dict) and f.detail.get("pair") else ""), "detail": f.detail, "kind": kind})
                    last = r if last is None or order[r[0]] >= order[last[0]] else last
                    continue
                tip = float((dd.site_xpos[self.site] + a * G.FINGERTIP_BELOW_SITE)[2] - self.floor_z)
                if tip < D.E0D["fingertip_floor_m"]:
                    return "route", {"reason": "fingertip_floor", "detail": tip}
                qg = dd.qpos.copy()
                cl = self.closure(dd, Rg)
                if not cl["ok"]:
                    r = ("closure", cl)
                    last = r if last is None or order[r[0]] >= order[last[0]] else last
                    continue
                return "ok", {"kind": kind, "retreat_m": s, "pre": pre.tolist(), "q_grasp": qg[self.qadr].tolist(), "q_goal": po["q"].tolist(), "arrival_posture_gap_rad": float(np.max(np.abs(qg[self.qadr] - po["q"]))),
                              "waypoints": [[p.tolist(), R.tolist()] for p, R in wps], "far_m": sf, "route_min_arm_clear_m": st["min_arm_clear_m"], "route_arm_pair": st["arm_pair"],
                              "route_min_joint_margin_rad": st["min_joint_margin_rad"], "route_substeps": st["substeps"], "route_max_joint_step_rad": self._dq, **{k: v for k, v in cl.items() if k != "ok"}}
        return last

    def grasps(self, cfg):
        t0 = time.time()
        cfg = {**CFG, **cfg}
        self.prep44()
        rc = self.arm_clear(self.d)
        if rc[0] < FREE:
            return {"seed": self.seed, "model": self.geo["object"]["model"], "blocked_at_reset": True, "reset_arm_clear_m": rc, "funnel": {"blocked_at_reset": round(rc[0], 4)}, "grasps": [],
                    "static_base_link_clear_m": self._mind(self.d, self.staticcol, self.env_nt), "wall_s": {"total": round(time.time() - t0, 1)}, "env_timestep": int(self.env.timestep)}
        self.pre_thr = min(FREE + cfg["pre_margin_m"], rc[0] - 0.0005)      # a static link (link 1) can cap the whole-arm clearance
        fr, n_pts, why = self.frames(cfg)
        fun = {"frames": len(fr), "float_grasp": 0, "float_retreat": 0, "arm_ik": 0, "arm_clear": 0, "pre_grasp": 0, "route": 0, "closure": 0, "retention_plausible": 0}
        rej, ok, by_dir = {}, [], {}
        t_float = time.time()
        surv = []
        for f in fr:
            pg, Rg, a = f["pg"], f["Rg"], f["Rg"][:, 2]
            if (pg + a * G.FINGERTIP_BELOW_SITE)[2] - self.floor_z < D.E0D["fingertip_floor_m"]:
                rej["float:fingertip_floor"] = rej.get("float:fingertip_floor", 0) + 1
                continue
            ce, cc = self.float_clear(pg, Rg)
            if ce < NEAR or cc <= 0.0:
                k = f"float:gripper_clearance:{self._fpair[0].split('_')[-2]}~{self._fpair[1][-24:]}" if ce < NEAR else "float:cup_penetration"
                rej[k] = rej.get(k, 0) + 1
                continue
            fun["float_grasp"] += 1
            f["float_clear_m"] = ce
            if any(self.float_clear(pg - a * s, Rg)[0] < NEAR for s in cfg["float_retreat_m"]):
                rej["float:retreat_clearance"] = rej.get("float:retreat_clearance", 0) + 1
                continue
            fun["float_retreat"] += 1
            surv.append(f)
        t_float = time.time() - t_float
        truncated = len(surv) > cfg["max_full_checks"]
        if truncated:
            idx = np.unique(np.linspace(0, len(surv) - 1, cfg["max_full_checks"]).round().astype(int))
            surv = [surv[i] for i in idx]
        for f in surv:
            stage, rec = self.grasp_check(f["pg"], f["Rg"], cfg)
            lvl = {"ik": 0, "arm": 1, "retreat": 2, "route": 3, "closure": 4, "ok": 5}[stage]
            for i, k in enumerate(("arm_ik", "arm_clear", "pre_grasp", "route", "closure")):
                fun[k] += lvl > i
            d = by_dir.setdefault(f"{f['tilt_deg']}/{f['azimuth_deg']}", [0, 0])
            d[0] += 1
            d[1] += stage == "ok"
            if stage != "ok":
                k = f"{stage}:{rec['reason']}"
                rej[k] = rej.get(k, 0) + 1
                continue
            fun["retention_plausible"] += bool(rec["retention_plausible"])
            ok.append({**{k: f[k] for k in ("cand", "xy", "axis", "depth_m", "tilt_deg", "azimuth_deg", "roll", "float_clear_m")}, "grasp_site": f["pg"].tolist(), "Rg": f["Rg"].tolist(), **rec})
        tg = self.tg
        return {"seed": self.seed, "model": self.geo["object"]["model"], "cup": {k: tg[k] for k in ("length_m", "width_m", "height_m", "mass_kg", "y_min", "y_max", "top_z")}, "opening": self.op,
                "blocked_at_reset": False, "reset_arm_clear_m": rc, "grasp_points": n_pts, "prefilter_rejections": why, "funnel": fun, "truncated_full_checks": truncated,
                "rejections": dict(sorted(rej.items(), key=lambda kv: -kv[1])), "by_direction": {k: v for k, v in by_dir.items() if v[1]}, "grasps": ok, "config": cfg,
                "wall_s": {"float": round(t_float, 1), "total": round(time.time() - t0, 1)}, "env_timestep": int(self.env.timestep)}


    # ------------------------------------------------------------ extraction planning and dynamics for a planned grasp + route
    def grasp_state(self, g):
        """Re-run the recorded route (swept-path checker, posture model), close, and return the grasp state like E0d.approach."""
        pg, Rg, pre = np.array(g["grasp_site"]), np.array(g["Rg"]), np.array(g["pre"])
        route = [("transit", np.array(p), np.array(R)) for p, R in g["waypoints"]] + [("pre_grasp", pre, Rg), ("descend", pg, Rg)]
        dd = self._reset_dd()
        self._dq = 0.0
        st = self.run([(n, p, R, NEAR if n == "descend" else FREE, False, False) for n, p, R in route], self.eef(dd), self.eef_R(dd))
        cl = self.closure(dd, Rg)
        if not cl["ok"]:
            raise D.Fail("close", cl["reason"], cl.get("detail"))
        Rw, ps, b = dd.site_xmat[self.site].reshape(3, 3).copy(), dd.site_xpos[self.site].copy(), self.obj_bid["obj"]
        S = {"q": dd.qpos.copy(), "rel": (Rw.T @ (dd.xpos[b] - ps), Rw.T @ dd.xmat[b].reshape(3, 3)), "p": ps, "R": Rw, "Vs": (self.verts(dd) - ps) @ Rw, "st": dict(st)}
        return S, route, {**cl, "route_max_joint_step_rad": self._dq}

    def extract_search(self, S, cfg):
        """The frozen F043 extraction search (same grid, checker, end-state test and required margins) for one grasp state."""
        b = self.obj_bid["obj"]
        r = self.d.subtree_com[b] - S["p"]
        tq = float(abs(np.cross(r, [0.0, 0.0, -float(self.m.body_subtreemass[b]) * 9.81]) @ S["R"][:, 0]))
        ok, rej = [], {}
        for psi in cfg["yaw_deg"]:
            for dx in cfg["dx_m"]:
                for th in cfg["theta_deg"]:
                    for phi in cfg["phi_deg"]:
                        segs = A.P4W.Pitch.pitch_segs(self, S, psi, dx, th, "pitch_while_withdraw", phi)[0]
                        self.dd.qpos[:] = S["q"]
                        try:
                            st = self.run(segs, S["p"], S["R"], rel=S["rel"], st=dict(S["st"], min_cup_clear_m=9.0, cup_pair=None))
                        except D.Fail as f:
                            k = f"{f.seg}:{f.reason}"
                            rej[k] = rej.get(k, 0) + 1
                            continue
                        e = A.P3W.Coupled.end(self)
                        if not (e["cup_clear_of_lip"] and e["cup_above_counter_and_drawer"] and e["cup_contact"] is None):
                            rej["end_state"] = rej.get("end_state", 0) + 1
                            continue
                        if st["min_cup_clear_m"] < A.MON + cfg["cup_margin_m"] or st["min_arm_clear_m"] < A.ARM + cfg["arm_margin_m"] or st["min_joint_margin_rad"] < cfg["plan_joint_margin_rad"]:
                            rej["below_required_margin"] = rej.get("below_required_margin", 0) + 1
                            continue
                        ok.append({"path": {"yaw_deg": psi, "dx_m": dx, "theta_deg": th, "sequencing": "pitch_while_withdraw", "phi_deg": phi},
                                   "recorded": {k: st[k] for k in ("min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad")}, "pinch_torque_mNm": tq * 1e3,
                                   "margin_m": min(st["min_cup_clear_m"] - A.MON, st["min_arm_clear_m"] - A.ARM), "_segs": segs})
        return ok, rej

    def build(self, c):
        """Plan for the executor from an F044 grasp + route + extraction path (replaces the Phase-1-record rebuild of F043)."""
        g, pth = c["f044"], c["path"]
        S, route, cl = self.grasp_state(g)
        pg, Rg = np.array(g["grasp_site"]), np.array(g["Rg"])
        segs = A.P4W.Pitch.pitch_segs(self, S, pth["yaw_deg"], pth["dx_m"], pth["theta_deg"], pth["sequencing"], pth["phi_deg"])[0]
        self.dd.qpos[:] = S["q"]
        st = self.run(segs, S["p"], S["R"], rel=S["rel"], st=dict(S["st"], min_cup_clear_m=9.0, cup_pair=None))
        sg = {"descend": (pg, Rg)}
        sg.update({n: (p, R) for n, p, R, *_ in segs})
        self.route44 = route
        self._grasp = (pg, Rg)
        self.P = {"pg": pg, "Rg": Rg, "approach": {"L1": True, "L2": True, "L3": True, **cl}, "S": S, "segs": sg, "extraction_segs": segs,
                  "zc": max(self.geo["counter"]["top_z"], self.op["front_panel_top_z"]) + D.E0D["clear_above_m"]}
        self.seq = P5["sequence"]["pitch"]
        E1["lift_m"], E1["yaw_deg"] = P5["lift_off_m"], pth["yaw_deg"]
        return {"grasp_rebuilt": True, "L3": bool(cl["retention_plausible"]), "path_ok": True, "min_arm_clear_m": st["min_arm_clear_m"], "min_cup_clear_m": st["min_cup_clear_m"],
                "min_joint_margin_rad": st["min_joint_margin_rad"], "monitor_compatible": bool(st["min_cup_clear_m"] >= P5["cup_monitor_m"]),
                "matches_record": bool(all(abs(st[k] - c["recorded"][k]) <= 1e-6 for k in ("min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad")))}

    def joint_path(self):
        """Trial.joint_path for a multi-waypoint route: joint continuity and predicted per-step joint motion, approach + extraction."""
        import mujoco
        P, S, m, sp = self.P, self.P["S"], self.m, P5["model_speed"]
        dd = self._reset_dd()
        ztr = A.EW.E1E["descent_transition_z"]
        ex = P["extraction_segs"]
        segs = [(n, p, R, False) for n, p, R in self.route44] + [(x[0], x[1], x[2], True) for x in ex]
        p_prev, R_prev = self.eef(dd), self.eef_R(dd)
        q = dd.qpos[self.qadr].copy()
        per, worst, n_sub, first = {}, [0.0, 0.0], 0, True
        for name, p, R, carried in segs:
            if carried and first:
                first = False
                dd.qpos[:] = S["q"]
                q = dd.qpos[self.qadr].copy()
                p_prev, R_prev = S["p"], S["R"]
            pp, Rp = p_prev, R_prev
            for ps, Rs, _ in G.substeps(p_prev, R_prev, p, R):
                self._ik(dd, ps, Rs)
                qn = dd.qpos[self.qadr].copy()
                dq = float(np.max(np.abs(qn - q)))
                dpos, drot = float(np.linalg.norm(ps - pp)), float(np.linalg.norm(G.axis_angle(Rs @ Rp.T)))
                free = name in M.FREE or (name == "descend" and ps[2] > ztr)
                steps = max(dpos / (sp["fast_m_per_step"] if free else sp["slow_m_per_step"]), drot / (sp["free_rot_rad_per_step"] if name in M.FREE else sp["near_rot_rad_per_step"]), 1.0)
                d_ = per.setdefault(name, {"substeps": 0, "max_substep_joint_step_rad": 0.0, "max_per_step_joint_motion_rad": 0.0, "predicted_steps": 0.0})
                d_["substeps"] += 1
                d_["predicted_steps"] += steps
                d_["max_substep_joint_step_rad"], d_["max_per_step_joint_motion_rad"] = max(d_["max_substep_joint_step_rad"], dq), max(d_["max_per_step_joint_motion_rad"], dq / steps)
                worst = [max(worst[0], dq), max(worst[1], dq / steps)]
                q, pp, Rp = qn, ps, Rs
                n_sub += 1
            p_prev, R_prev = p, R
        return {"substeps": n_sub, "by_segment": per, "max_substep_joint_step_rad": worst[0], "max_predicted_per_step_joint_motion_rad": worst[1],
                "continuous": bool(worst[0] <= P5["continuity_limit_rad"]), "per_step_motion_within_limit": bool(worst[1] <= P5["per_step_joint_motion_limit_rad"]),
                "predicted_motion_steps": float(sum(d_["predicted_steps"] for d_ in per.values()))}

    # ------------------------------------------------------------ efficient approach execution (same caps, step function and monitors)
    def track_route(self, route, grip):
        """The free route as ONE blended path: the F042 free tracker (look-ahead, 0.015 m / 0.1 rad command caps) over the
        concatenated sub-targets of all waypoints, converging only at the last one instead of stopping at each."""
        d = self.x
        subs, p_prev, R_prev = [], self.eef(d), self.eef_R(d)
        for name, p, R in route:
            subs += [(ps, Rs, name, p_prev, p) for ps, Rs, _ in G.substeps(p_prev, R_prev, p, R)]
            p_prev, R_prev = p, R
        L, last, i, since, hist = G.LOOKAHEAD, len(subs) - 1, 0, 0, []
        boost, dd = float(self.cfg.get("free_boost", 1.0)), self.dd       # faster only where the posture model predicts little joint motion
        dd.qpos[:] = d.qpos
        q, pp, cap = dd.qpos[self.qadr].copy(), self.eef(d), []
        for ps, Rs, *_ in subs:
            self._ik(dd, ps, Rs)
            qn = dd.qpos[self.qadr].copy()
            steps = max(float(np.linalg.norm(ps - pp)) / (P5["model_speed"]["fast_m_per_step"] * boost), 1.0)
            cap.append(G.MAX_STEP * (boost if np.max(np.abs(qn - q)) / steps <= self.cfg["fast_joint_rad_per_step"] else 1.0))
            q, pp = qn, ps
        cap[-3:] = [G.MAX_STEP] * len(cap[-3:])
        near = lambda k: np.linalg.norm(subs[k][0] - self.eef(d)) < G.TRACK_POS and np.linalg.norm(G.axis_angle(subs[k][1] @ self.eef_R(d).T)) < G.TRACK_ROT
        for n in range(sum(E1["budget"][k] for k in ("transit", "pre_grasp"))):
            i0 = i
            while i < last and near(i):
                i += 1
            ahead = [k for k in range(i + 1, min(i + L, last) + 1) if near(k)]
            if ahead:
                i = ahead[-1]
            ps, Rs, name, a, b = subs[i]
            err, rerr = ps - self.eef(d), G.axis_angle(Rs @ self.eef_R(d).T)
            if i == last and np.linalg.norm(err) < G.SERVO_TOL and np.linalg.norm(rerr) < G.ROT_TOL:
                self.phases.append({"phase": "route", "steps": n, "converged": True})
                return
            pt, Rt = subs[min(i + L, last)][:2]
            dv = 0.8 * (pt - self.eef(d))
            if np.linalg.norm(dv) > cap[i]:
                dv = dv / np.linalg.norm(dv) * cap[i]
            self.step(dv, np.clip(0.5 * G.axis_angle(Rt @ self.eef_R(d).T), -0.1, 0.1), grip, name, pt, Rt, (a, b), Rs)
            since = 0 if i > i0 else since + 1
            hist.append(float(np.linalg.norm(subs[last][0] - self.eef(d))))
            w = E1["stall_window_steps"]
            if since > w and (i < last or (len(hist) > w and hist[-1 - w] - hist[-1] < E1["stall_progress_m"])):
                raise M.Stop(f"stall: no progress along the route in {w} steps")
        raise M.Stop("route did not converge within the transit + pre_grasp budget")

    def track(self, name, p, R, grip):
        if name != "descend" or not self.cfg.get("posture_speed_descent"):
            return super().track(name, p, R, grip)
        # descent speed from the posture model: fast only where the predicted joint motion per step is small and the grasp is
        # not close; otherwise the F042 slow cap. Same loop as the F042 two-speed descent.
        d, cfg = self.x, self.cfg
        p_start = self.eef(d)
        subs = G.substeps(p_start, self.eef_R(d), p, R)
        dd = self.dd
        dd.qpos[:] = d.qpos
        q, pp, fast = dd.qpos[self.qadr].copy(), p_start, []
        for ps, Rs, _ in subs:
            self._ik(dd, ps, Rs)
            qn = dd.qpos[self.qadr].copy()
            steps = max(float(np.linalg.norm(ps - pp)) / P5["model_speed"]["fast_m_per_step"], 1.0)
            fast.append(bool(np.max(np.abs(qn - q)) / steps <= cfg["fast_joint_rad_per_step"] and np.linalg.norm(p - ps) > cfg["slow_zone_m"]))
            q, pp = qn, ps
        i, hist = 0, []
        for n in range(E1["budget"][name]):
            while True:
                ps, Rs, _ = subs[i]
                err, rerr = ps - self.eef(d), G.axis_angle(Rs @ self.eef_R(d).T)
                if i < len(subs) - 1 and np.linalg.norm(err) < G.TRACK_POS and np.linalg.norm(rerr) < G.TRACK_ROT:
                    i += 1
                    continue
                break
            if i == len(subs) - 1 and np.linalg.norm(err) < G.SERVO_TOL and np.linalg.norm(rerr) < G.ROT_TOL:
                self.phases.append({"phase": name, "steps": n, "converged": True})
                return
            mstep = G.MAX_STEP if fast[i] else E1["near_max_step_m"]
            dv = 0.8 * err
            if np.linalg.norm(dv) > mstep:
                dv = dv / np.linalg.norm(dv) * mstep
            self.step(dv, np.clip(0.5 * rerr, -E1["near_max_rot_rad"], E1["near_max_rot_rad"]), grip, name + "_fast" if fast[i] else name, ps, Rs, (p_start, p), Rs)
            hist.append(float(np.linalg.norm(p - self.eef(d))))
            w = E1["stall_window_steps"]
            if len(hist) > w and hist[-1 - w] - hist[-1] < E1["stall_progress_m"] and hist[-1] > G.SERVO_TOL:
                raise M.Stop(f"stall: < {E1['stall_progress_m']} m progress in {w} steps")
        self.phases.append({"phase": name, "steps": E1["budget"][name], "converged": False})
        raise M.Stop(f"{name} did not converge in {E1['budget'][name]} steps")

    def extraction_new(self):
        """Trial6.extraction_new with the approach following the planned multi-waypoint route (same tracker, phases and monitors)."""
        P, d, b = self.P, self.x, self.obj_bid["obj"]
        grip = -1.0
        pg, Rg = P["segs"]["descend"]
        if self.cfg.get("blend_route"):
            self.track_route(self.route44[:-1], grip)
            self.track(*self.route44[-1], grip)
        else:
            for name, p, R in self.route44:
                self.track(name, p, R, grip)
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
            if seg == "lift_off":
                self.lift_settle(p, R, grip)
            self.hold("cp_" + cp, p, R, grip, E1["checkpoint_hold_steps"])
            self.checkpoint(cp, p, R)
            if cp == "withdraw":
                ymax = float(self.verts(d)[:, 1].max())
                ok = ymax <= self.op["counter_lip_y"] - D.E0D["extract_margin_m"] + P5["end_tol_m"]
                self.cps[-1]["criteria"]["cup_in_front_of_counter_lip"] = bool(ok)
                self.cps[-1]["passed"] = bool(self.cps[-1]["passed"] and ok)
                if not ok:
                    raise M.Stop("checkpoint withdraw failed: ['cup_in_front_of_counter_lip']")

    def auto44(self, cfg):
        t0 = time.time()
        cfg = {**A.DEFAULT, **PLAN, **cfg}
        self.prep44()
        gr = json.loads((ROOT / "traces" / "f044" / cfg["grasp_tag"] / f"seed_{self.seed}.json").read_text())
        res = {"seed": self.seed, "config": cfg, "model": self.geo["object"]["model"], "cup": {k: self.tg[k] for k in ("length_m", "height_m", "mass_kg")},
               "stages": {"accessible": not gr["blocked_at_reset"], "grasp": False, "approach": False, "dynamic_grasp": False, "extraction_plan": False, "dynamic_extraction": False}}
        st = res["stages"]

        def done(outcome):
            res.update({"outcome": outcome, "brief": [outcome] + [int(v) for v in st.values()], "wall_s": round(time.time() - t0, 1)})
            return res, None

        if gr["blocked_at_reset"]:
            return done("blocked_at_reset")
        gs = [g for g in gr["grasps"] if g["retention_plausible"]]
        res["n_grasps"] = len(gs)
        if not gs:
            st["grasp"] = gr["funnel"]["pre_grasp"] > 0
            return done("no_grasp_or_approach")
        st["grasp"] = st["approach"] = True
        h = self.lift_height(cfg)
        A.P4W.P4["lift_off_m"], P5["lift_off_m"] = h, h
        A.P6["gate_m"] = A.MON + cfg["gate_margin_m"]
        self.cfg, self.sync = cfg, bool(cfg["sync_rotation"])
        gs = [g for g in gs if g["route_max_joint_step_rad"] <= cfg["continuity_rad"]] or gs
        tier = lambda g: int(g["tilt_deg"] > 0 and g["depth_m"] < cfg["secure_depth_m"])       # a tilted, shallow pinch slipped at lift-off (iteration 1)
        groups = {}
        for g in sorted(gs, key=lambda g: (tier(g), g["tilt_deg"], -g["depth_m"], -round(g["route_min_arm_clear_m"], 3), g["route_max_joint_step_rad"])):
            groups.setdefault((g["tilt_deg"], g["azimuth_deg"], g["roll"], g["depth_m"]), []).append(g)
        pick = []
        while len(pick) < cfg["max_grasps"] and any(groups.values()):                            # round-robin over distinct grasp directions
            for k in list(groups):
                if groups[k] and len(pick) < cfg["max_grasps"]:
                    pick.append(groups[k].pop(0))
        gs = pick
        plans, info = [], []
        for gi, g in enumerate(gs):
            try:
                S, _, _ = self.grasp_state(g)
            except D.Fail as f:
                info.append([gi, f"{f.seg}:{f.reason}"])
                continue
            ok, rej = self.extract_search(S, cfg)
            info.append([gi, g["tilt_deg"], g["azimuth_deg"], g["depth_m"], g["kind"], len(ok), dict(sorted(rej.items(), key=lambda kv: -kv[1])[:3])])
            plans += [{**o, "gi": gi, "_S": S} for o in ok]
        res.update({"lift_off_m": h, "search": info, "plans": len(plans)})
        chosen, tried = None, []
        for c in sorted(plans, key=lambda c: (tier(gs[c["gi"]]), -round(c["margin_m"], 3), c["pinch_torque_mNm"], -c["recorded"]["min_joint_margin_rad"])):
            if len(tried) >= cfg["max_preflight"]:
                break
            if A.P3W.Coupled.measure(self, c["_S"], c["_segs"])["max_joint_step_rad"] > cfg["continuity_rad"]:
                continue
            self.build({"f044": gs[c["gi"]], "path": c["path"], "recorded": c["recorded"]})        # whole-path preflight is part of planning
            jp = self.joint_path()
            tried.append([c["gi"], c["path"], round(jp["max_substep_joint_step_rad"], 3), round(jp["max_predicted_per_step_joint_motion_rad"], 3)])
            if jp["continuous"] and jp["per_step_motion_within_limit"]:
                chosen = c
                break
        res["preflight_tried"] = tried[-12:]
        if chosen is None:
            return done("no_extraction_plan")
        st["extraction_plan"] = True
        g = gs[chosen["gi"]]
        res["chosen"] = {"grasp": {k: g[k] for k in ("cand", "xy", "axis", "depth_m", "tilt_deg", "azimuth_deg", "roll", "kind", "retreat_m", "route_min_arm_clear_m", "route_max_joint_step_rad")},
                         "path": chosen["path"], "recorded": chosen["recorded"], "margin_m": chosen["margin_m"], "pinch_torque_mNm": chosen["pinch_torque_mNm"], "waypoints": len(g["waypoints"])}
        c = {"id": f"f044_{self.seed}", "seed": self.seed, "role": "dev", "kind": "pitch", "grasp": res["chosen"]["grasp"], "path": chosen["path"], "recorded": chosen["recorded"], "f044": g}
        t, tr = self.trial6(c, "B", [])
        t.pop("candidate", None)
        res["trial"] = t
        dy = t.get("dynamic") or {}
        st["dynamic_grasp"], st["dynamic_extraction"] = bool(dy.get("grasp_established")), bool(dy.get("extraction_complete"))
        res.update({"outcome": t["outcome"], "wall_s": round(time.time() - t0, 1)})
        res["brief"] = [t["outcome"]] + [int(v) for v in st.values()] + [dy.get("steps"), (dy.get("stop") or {}).get("reason"), (dy.get("stop") or {}).get("phase"), dy.get("min_carried_cup_clear_m"),
                                                                        [k for k, v in t["preflight"]["checks"].items() if not v]]
        return res, tr


PLAN = {"grasp_tag": "g5", "max_grasps": 12, "secure_depth_m": 0.015, "max_preflight": 60, "blend_route": True, "posture_speed_descent": True, "fast_joint_rad_per_step": 0.02, "slow_zone_m": 0.04, "free_boost": 1.5}


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "init":
                g, res = Plan(req["seed"], "measuring_cup"), None
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "grasps":
                res = g.grasps(req.get("config", {}))
            elif req["op"] == "auto44":
                res, tr = g.auto44(req.get("config", {}))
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
