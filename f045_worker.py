#!/usr/bin/env python3
"""F045: joint grasp-and-manipulation planner (evaluation-only, uncommitted; scratch only, NO registered episode).

  python f045_worker.py        JSON-lines protocol: init {seed}, grasps | auto45 {config}, close      (robocasa env, Python 3.11)

Imports the UNCHANGED frozen F044 worker (and through it the F042/F043 chain). No threshold or monitor is changed.

What is new relative to F044:
  * extraction is planned by search instead of taken from the fixed F043 path family: after a lift-off, an A* search over a
    lattice of carried-cup motions (withdraw, rise, pitch, yaw, side shift about the grip site) finds a path to "cup in front
    of the counter lip, above the counter, level", every node checked with the posture model and the unchanged rules (arm and
    carried-cup clearance with the F043 planning margins, joint margin, contact rules, posture continuity);
  * the lattice path is shortened to a few straight segments and re-verified by the unchanged swept-path checker;
  * grasps are ranked by what they allow downstream (a verified extraction, its margin and length), not by grasp properties alone.
"""
import heapq
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f044_worker", ROOT / "f044_worker.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)
A, D, G, M, E1, P5 = F.A, F.D, F.G, F.M, F.E1, F.P5
NEAR = F.NEAR

J = {"grasp_dir": "traces/f045/g2", "grasp_cfg": {"tilt_deg": [15, 30, 45, 60], "aligned_tilt_deg": [10, 20, 30, 45, 60]}, "skew_ok_deg": 1.5, "skew_max_deg": 3.5, "use_family": True, "use_search": False, "joint_margin_levels_rad": [0.20, 0.10], "max_grasps": 12, "secure_depth_m": 0.015, "max_preflight": 40,
     "lift_dy_m": [0.0, 0.01, 0.02, 0.03], "lift_h_m": [0.02, 0.03, 0.04], "max_lifts": 3, "max_lift_len_m": 0.045, "probe": 0, "probe_max_tilt_deg": 60, "step_m": 0.01, "step_pitch_deg": 5.0, "step_yaw_deg": 15.0, "step_dx_m": 0.03,
     "max_pitch_deg": 40.0, "max_yaw_deg": 45.0, "max_dx_m": 0.09, "max_withdraw_m": 0.34, "max_rise_m": 0.30, "min_rise_m": -0.01,
     "max_nodes": 5000, "heuristic_weight": 1.5, "rot_cost": 0.7, "margin_target_m": 0.006, "margin_cost": 2.0, "time_budget_s": 600, "margin_levels_m": [0.008, 0.005, 0.002], "arm_margin_max_m": 0.005}


def skew(g):
    """Angle between the pad faces and the handle's side faces (deg), from the grasp frame: 0 for top-down and handle-aligned tilts."""
    R = np.asarray(g["Rg"])
    return float(np.degrees(np.arctan(abs(R[2, 0] / R[2, 2]))))


class Joint(F.Plan):
    # ------------------------------------------------------------ grasp frames: F044 directions + handle-aligned tilts
    def frames(self, cfg):
        """F044 frames plus tilts ALONG the handle's own axis (both ways): there the pad faces stay parallel to the handle's side
        faces at any tilt angle. The grasp-holding probe showed that in-hand rotation grows with that skew, not with tilt."""
        out, n, why = super().frames(cfg)
        gb = json.loads(json.dumps(self.geo2, default=float))
        gb["counter"]["front_y"] = 1e9
        cands, _ = self.candidates(gb, self.tg)
        for ci, c in enumerate(cands):
            f = np.array(c["finger_axis"], float)
            top = np.array([c["xy"][0], c["xy"][1], c["local_top_z"]])
            for sgn in (1.0, -1.0):
                l = sgn * np.cross([0.0, 0.0, 1.0], f)
                az = float(np.round(np.degrees(np.arctan2(-l[0], l[1])), 1))
                for t in cfg["aligned_tilt_deg"]:
                    a = l * np.sin(np.radians(t)) - np.array([0.0, 0.0, 1.0]) * np.cos(np.radians(t))
                    for rs in (1, -1):
                        x = rs * f
                        out.append({"cand": ci, "xy": c["xy"], "axis": c["axis"], "depth_m": c["depth_m"], "tilt_deg": t, "azimuth_deg": az, "roll": "roll_a" if rs > 0 else "roll_b",
                                    "pg": top + a * c["depth_m"], "Rg": np.column_stack([x, np.cross(a, x), a])})
        return out, n, why

    # ------------------------------------------------------------ carried-cup state checks (same rules as the swept-path checker)
    def carry_check(self, q_full, p, R, rel, cfg):
        import mujoco
        dd = self.dd
        dd.qpos[:] = q_full
        q0 = dd.qpos[self.qadr].copy()
        e = self._ik(dd, p, R)
        Rw = dd.site_xmat[self.site].reshape(3, 3)
        q4 = np.zeros(4)
        mujoco.mju_mat2Quat(q4, (Rw @ rel[1]).reshape(-1))
        dd.qpos[self.ojq:self.ojq + 3], dd.qpos[self.ojq + 3:self.ojq + 7] = dd.site_xpos[self.site] + Rw @ rel[0], q4
        mujoco.mj_forward(self.m, dd)
        if e[0] >= G.IK_POS_TOL or e[1] >= G.IK_ROT_TOL:
            return "ik"
        if np.max(np.abs(dd.qpos[self.qadr] - q0)) > cfg["continuity_rad"] * self._edge_substeps:      # same rate as the checker's <= 1 cm / 0.03 rad sub-steps
            return "posture_jump"
        if self._margin(dd) < cfg["plan_joint_margin_rad"]:
            return "joint_margin"
        bc = self.bad_contact(dd, True, True)
        if bc:
            return "contact:" + bc.split(":")[0]
        ac, ap = self.arm_clear(dd)
        if ac < A.ARM + cfg["arm_margin_m"]:
            return "arm:" + ap[0].split("_")[-2] + "~" + ap[1][-10:]
        oc, opair = self.obj_clear(dd)
        if oc < A.MON + cfg["cup_margin_m"]:
            return "cup~" + opair[1][-14:]
        return dd.qpos.copy(), min(ac - A.ARM, oc - A.MON)

    def pose(self, S, p1, s, cfg):
        d, z, th, psi, dx = s
        R = A.P4W.rx(-th * cfg["step_pitch_deg"]) @ D.rz(psi * cfg["step_yaw_deg"]) @ S["R"]
        return p1 + np.array([dx * cfg["step_dx_m"], -d * cfg["step_m"], z * cfg["step_m"]]), R

    def seg_ok(self, q_full, pa, Ra, pb, Rb, S, cfg, name="withdraw_lift"):
        """One straight carried segment with the unchanged swept-path checker; margins and continuity as required of a plan."""
        self.dd.qpos[:] = q_full
        self._dq = 0.0
        try:
            st = self.run([(name, pb, Rb, NEAR, True, True)], pa, Ra, rel=S["rel"], st={"min_arm_clear_m": 9.0, "arm_pair": None, "min_cup_clear_m": 9.0, "cup_pair": None, "min_joint_margin_rad": 9.0, "substeps": 0})
        except D.Fail as f:
            self._why = f"{f.reason}" + (":" + f.detail["pair"][0].split("_")[-2] + "~" + f.detail["pair"][1][-10:] if isinstance(f.detail, dict) and f.detail.get("pair") else (":" + str(f.detail)[:40] if isinstance(f.detail, str) else ""))
            return None
        if self._dq > cfg["continuity_rad"] or st["min_arm_clear_m"] < A.ARM + cfg["arm_margin_m"] or st["min_joint_margin_rad"] < cfg["plan_joint_margin_rad"]:
            self._why = "posture_jump" if self._dq > cfg["continuity_rad"] else "arm_margin:" + st["arm_pair"][0].split("_")[-2] + "~" + st["arm_pair"][1][-10:] if st["min_arm_clear_m"] < A.ARM + cfg["arm_margin_m"] else "joint_margin"
            return None
        if name != "lift_off" and st["min_cup_clear_m"] < A.MON + cfg["cup_margin_m"]:
            return None
        return self.dd.qpos.copy(), st

    def extract_plan(self, S, cfg, deadline):
        """Widest-margin plan first: the search is repeated with the required clearance margin lowered step by step."""
        why = {}
        for mg in cfg["margin_levels_m"]:
            pl, w = self._extract_plan(S, {**cfg, "cup_margin_m": mg, "arm_margin_m": min(mg, cfg["arm_margin_max_m"])}, deadline)
            why[f"margin_{mg}"] = w
            if pl is not None:
                pl["margin_level_m"] = mg
                return pl, why
        return None, why

    def _extract_plan(self, S, cfg, deadline):
        """Lift-off, then A* over carried-cup motions to the extracted, level state. Returns a plan dict or (None, reason)."""
        op, why = self.op, {}
        zc = max(self.geo["counter"]["top_z"], op["front_panel_top_z"]) + D.E0D["clear_above_m"]
        y_goal = op["counter_lip_y"] - D.E0D["extract_margin_m"]
        lifts = []
        for h in sorted({A.P4W.P4["lift_off_m"], *cfg["lift_h_m"]}):
            for dy in cfg["lift_dy_m"]:
                if np.hypot(dy, h) > cfg["max_lift_len_m"]:          # must fit the existing 60-step lift-off budget at the slow cap
                    continue
                p1 = S["p"] + np.array([0.0, -dy, h])
                self._why = "cup_clearance_after_lift"
                r = self.seg_ok(S["q"], S["p"], S["R"], p1, S["R"], S, cfg, "lift_off")
                oc = self.obj_clear(self.dd)[0] if r is not None else -1.0
                if r is None or oc < A.MON + cfg["cup_margin_m"] or self.bad_contact(self.dd, True, True):
                    k = "lift_off:" + self._why
                    why[k] = why.get(k, 0) + 1
                    continue
                lifts.append((-round(oc, 3), dy, h, p1, r[0]))
        for _, dy, h, p1, q1 in sorted(lifts, key=lambda x: x[:3])[: cfg["max_lifts"]]:
            self.dd.qpos[:] = q1
            import mujoco
            mujoco.mj_forward(self.m, self.dd)
            V = self.verts(self.dd)
            need = (max(0.0, V[:, 1].max() - y_goal) / cfg["step_m"], max(0.0, zc - V[:, 2].min()) / cfg["step_m"])
            lim = {"d": int(cfg["max_withdraw_m"] / cfg["step_m"]), "zhi": int(cfg["max_rise_m"] / cfg["step_m"]), "zlo": int(round(cfg["min_rise_m"] / cfg["step_m"])),
                   "th": int(cfg["max_pitch_deg"] / cfg["step_pitch_deg"]), "psi": int(cfg["max_yaw_deg"] / cfg["step_yaw_deg"]), "dx": int(cfg["max_dx_m"] / cfg["step_dx_m"])}
            hfun = lambda s: cfg["heuristic_weight"] * (max(0.0, need[0] - s[0]) + max(0.0, need[1] - s[1]) + cfg["rot_cost"] * abs(s[2]))
            start = (0, 0, 0, 0, 0)
            node = {start: (q1, None, 0.0)}
            heap, closed, n, goal, blk = [(hfun(start), 0, start)], set(), 0, None, {}
            while heap and n < cfg["max_nodes"] and time.time() < deadline:
                _, _, s = heapq.heappop(heap)
                if s in closed:
                    continue
                closed.add(s)
                qs, _, gs = node[s]
                if s[2] == 0 and s[0] >= need[0] - 2 and s[1] >= need[1] - 2:           # near the goal region: test it exactly
                    self.dd.qpos[:] = qs
                    mujoco.mj_forward(self.m, self.dd)
                    Vs = self.verts(self.dd)
                    if Vs[:, 1].max() <= y_goal and Vs[:, 2].min() >= zc:
                        goal = s
                        break
                for i, dv in ((0, 1), (1, 1), (1, -1), (2, 1), (2, -1), (3, 1), (3, -1), (4, 1), (4, -1)):
                    t = list(s)
                    t[i] += dv
                    t = tuple(t)
                    if t in closed or not (0 <= t[0] <= lim["d"] and lim["zlo"] <= t[1] <= lim["zhi"] and 0 <= t[2] <= lim["th"] and abs(t[3]) <= lim["psi"] and abs(t[4]) <= lim["dx"]):
                        continue
                    n += 1
                    self._edge_substeps = max(1.0, {2: np.radians(cfg["step_pitch_deg"]), 3: np.radians(cfg["step_yaw_deg"])}.get(i, 0.0) / 0.03, (cfg["step_dx_m"] if i == 4 else cfg["step_m"]) / 0.01)
                    c = self.carry_check(qs, *self.pose(S, p1, t, cfg), S["rel"], cfg)
                    if isinstance(c, str):
                        blk[c] = blk.get(c, 0) + 1
                        continue
                    g = gs + (1.0 if i in (0, 1, 4) else cfg["rot_cost"]) + cfg["margin_cost"] * max(0.0, cfg["margin_target_m"] - c[1]) / cfg["margin_target_m"]
                    if t not in node or g < node[t][2]:
                        node[t] = (c[0], s, g)
                        heapq.heappush(heap, (g + hfun(t), n, t))
            if goal is None:
                why["no_path"] = why.get("no_path", 0) + 1
                why["nodes"] = why.get("nodes", 0) + n
                why["blocked_by"] = dict(sorted(blk.items(), key=lambda kv: -kv[1])[:4])
                continue
            path = [goal]
            while node[path[-1]][1] is not None:
                path.append(node[path[-1]][1])
            path = path[::-1]
            poses = [self.pose(S, p1, s, cfg) for s in path]
            segs, i, q = [("lift_off", p1, S["R"], NEAR, True, True)], 0, q1
            while i < len(path) - 1:                                                      # shorten to straight segments, re-verified
                for j in range(len(path) - 1, i, -1):
                    r = self.seg_ok(q, *poses[i], *poses[j], S, cfg)
                    if r is not None:
                        break
                if r is None:
                    break
                segs.append(("withdraw_lift", poses[j][0], poses[j][1], NEAR, True, True))
                q, i = r[0], j
            if i < len(path) - 1:
                why["shortcut_failed"] = why.get("shortcut_failed", 0) + 1
                continue
            self.dd.qpos[:] = S["q"]                                                     # whole plan once more, from the grasp state
            try:
                st = self.run(segs, S["p"], S["R"], rel=S["rel"], st={"min_arm_clear_m": 9.0, "arm_pair": None, "min_cup_clear_m": 9.0, "cup_pair": None, "min_joint_margin_rad": 9.0, "substeps": 0})
            except D.Fail as f:
                why[f"verify:{f.seg}:{f.reason}"] = 1
                continue
            e = A.P3W.Coupled.end(self)
            ms = A.P3W.Coupled.measure(self, S, segs)
            bad = "end_state" if not (e["cup_clear_of_lip"] and e["cup_above_counter_and_drawer"] and e["cup_contact"] is None) else "posture_jump" if ms["max_joint_step_rad"] > cfg["continuity_rad"] \
                else "cup_margin" if st["min_cup_clear_m"] < A.MON + cfg["cup_margin_m"] else "arm_margin" if st["min_arm_clear_m"] < A.ARM + cfg["arm_margin_m"] else "joint_margin" if st["min_joint_margin_rad"] < cfg["plan_joint_margin_rad"] else None
            if bad:
                why["verify:" + bad] = why.get("verify:" + bad, 0) + 1
                continue
            length = float(sum(np.linalg.norm(b[1] - a[1]) for a, b in zip(segs[:-1], segs[1:])))
            return {"segs": segs, "zc": zc, "recorded": {k: st[k] for k in ("min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad")},
                    "margin_m": min(st["min_cup_clear_m"] - A.MON, st["min_arm_clear_m"] - A.ARM), "lift_dy_m": dy, "lift_h_m": h, "approach_min_arm_clear_m": S["st"]["min_arm_clear_m"], "nodes": n, "lattice_states": len(path), "segments": len(segs),
                    "path_m": length, "final_yaw_deg": float(goal[3] * cfg["step_yaw_deg"]), "peak_pitch_deg": float(max(s[2] for s in path) * cfg["step_pitch_deg"]), "max_joint_step_rad": ms["max_joint_step_rad"]}, why
        return None, why

    def family_plan(self, S, cfg):
        """Best plan of the frozen F043 path family (lift, yaw/shift, pitch while withdrawing, lift, level) from this grasp state,
        in the same plan format as the search. Margins are required of the extraction itself."""
        fresh = {"min_arm_clear_m": 9.0, "arm_pair": None, "min_cup_clear_m": 9.0, "cup_pair": None, "min_joint_margin_rad": 9.0, "substeps": 0}
        ok, rej = self.extract_search({**S, "st": fresh}, cfg)
        for c in sorted(ok, key=lambda c: (-round(c["margin_m"], 3), -c["recorded"]["min_joint_margin_rad"])):
            ms = A.P3W.Coupled.measure(self, S, c["_segs"])
            if ms["max_joint_step_rad"] > cfg["continuity_rad"]:
                continue
            segs = [x for x in c["_segs"] if not (x[0] == "reorient" and c["path"]["yaw_deg"] == 0 and c["path"]["dx_m"] == 0)]
            self.dd.qpos[:] = S["q"]
            try:
                st = self.run(segs, S["p"], S["R"], rel=S["rel"], st=dict(fresh))
            except D.Fail:
                continue
            c = {**c, "recorded": {k: st[k] for k in ("min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad")}, "margin_m": min(st["min_cup_clear_m"] - A.MON, st["min_arm_clear_m"] - A.ARM)}
            return {"segs": segs, "zc": max(self.geo["counter"]["top_z"], self.op["front_panel_top_z"]) + D.E0D["clear_above_m"], "recorded": c["recorded"], "margin_m": c["margin_m"],
                    "margin_level_m": None, "lift_dy_m": 0.0, "lift_h_m": A.P4W.P4["lift_off_m"], "approach_min_arm_clear_m": S["st"]["min_arm_clear_m"], "nodes": len(ok), "lattice_states": 0, "segments": len(segs),
                    "path_m": float(sum(np.linalg.norm(b[1] - a_[1]) for a_, b in zip(segs[:-1], segs[1:]))), "final_yaw_deg": float(c["path"]["yaw_deg"]), "peak_pitch_deg": float(c["path"]["theta_deg"]),
                    "max_joint_step_rad": ms["max_joint_step_rad"], "kind": "family", "family_path": c["path"]}, {"family_accepted": len(ok)}
        return None, {"family_accepted": len(ok), "family_rejections": dict(sorted(rej.items(), key=lambda kv: -kv[1])[:3])}

    # ------------------------------------------------------------ executor glue for a searched extraction
    def build(self, c):
        g, pl = c["f044"], self._plan45
        S, route, cl = self.grasp_state(g)
        pg, Rg = np.array(g["grasp_site"]), np.array(g["Rg"])
        self.dd.qpos[:] = S["q"]
        st = self.run(pl["segs"], S["p"], S["R"], rel=S["rel"], st={"min_arm_clear_m": 9.0, "arm_pair": None, "min_cup_clear_m": 9.0, "cup_pair": None, "min_joint_margin_rad": 9.0, "substeps": 0})
        self.route44, self._grasp = route, (pg, Rg)
        self.P = {"pg": pg, "Rg": Rg, "approach": {"L1": True, "L2": True, "L3": True, **cl}, "S": S, "segs": {"descend": (pg, Rg)}, "extraction_segs": pl["segs"], "zc": pl["zc"]}
        self.seq = [["lift_off", "lift"], ["withdraw_lift", "extraction"]]
        P5["lift_off_m"] = pl["lift_h_m"]
        E1["lift_m"], E1["yaw_deg"] = pl["lift_h_m"], pl["final_yaw_deg"]
        return {"grasp_rebuilt": True, "L3": bool(cl["retention_plausible"]), "path_ok": True, "min_arm_clear_m": st["min_arm_clear_m"], "min_cup_clear_m": st["min_cup_clear_m"],
                "min_joint_margin_rad": st["min_joint_margin_rad"], "monitor_compatible": bool(st["min_cup_clear_m"] >= P5["cup_monitor_m"]),
                "matches_record": bool(all(abs(st[k] - pl["recorded"][k]) <= 1e-6 for k in ("min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad")))}

    def extraction_new(self):
        """F044 approach execution unchanged; then lift-off (with the F043 guard), the searched segments, and the final checkpoint."""
        P, d, b = self.P, self.x, self.obj_bid["obj"]
        grip = -1.0
        pg, Rg = P["segs"]["descend"]
        self.track_route(self.route44[:-1], grip)
        self.track(*self.route44[-1], grip)
        self.grip = grip = 1.0
        self.hold("close", pg, Rg, grip, E1["close_steps"])
        e, Re = self.eef(d), self.eef_R(d)
        self.rel0 = (Re.T @ (d.xpos[b] - e), Re.T @ d.xmat[b].reshape(3, 3))
        self.cupR_grasp = d.xmat[b].reshape(3, 3).copy()
        self.hold("verify", pg, Rg, grip, E1["verify_steps"])
        self.checkpoint("grasp", pg, Rg)
        segs = P["extraction_segs"]
        for k, (name, p, R, *_) in enumerate(segs):
            self.track(name, p, R, grip)
            if name == "lift_off":
                self.lift_settle(p, R, grip)
                if self.stage == "A":            # grasp-holding probe: stop after the lift-off settle
                    return
                self.hold("cp_lift", p, R, grip, E1["checkpoint_hold_steps"])
                self.checkpoint("lift", p, R)
            elif k == len(segs) - 1:
                self.hold("cp_extraction", p, R, grip, E1["checkpoint_hold_steps"])
                self.checkpoint("extraction", p, R)

    def probe(self, cfg):
        """Grasp-holding probe (scratch dynamic): approach, close, vertical lift-off and settle only, for the k-th distinct
        grasp direction of the scene. Measures how far the cup moves in the hand; no extraction."""
        t0 = time.time()
        cfg = {**A.DEFAULT, **F.PLAN, **J, **cfg}
        self.prep44()
        gr = json.loads((ROOT / cfg["grasp_dir"] / f"seed_{self.seed}.json").read_text())
        gs = [g for g in gr.get("grasps", []) if g["retention_plausible"] and 0 < g["tilt_deg"] <= cfg["probe_max_tilt_deg"] and skew(g) <= cfg["skew_ok_deg"] and g["route_max_joint_step_rad"] <= cfg["continuity_rad"]]
        groups = {}
        for g in sorted(gs, key=lambda g: (g["tilt_deg"], -g["depth_m"], -g["route_min_arm_clear_m"])):
            groups.setdefault((g["tilt_deg"], round(g["azimuth_deg"]), g["depth_m"]), g)
        keys = list(groups)
        if cfg["probe"] >= len(keys):
            return {"seed": self.seed, "outcome": "no_such_grasp", "brief": ["no_such_grasp", len(keys)], "wall_s": 0}, None
        g = groups[keys[cfg["probe"]]]
        h = self.lift_height(cfg)
        A.P4W.P4["lift_off_m"], P5["lift_off_m"] = h, h
        A.P6["gate_m"] = A.MON + cfg["gate_margin_m"]
        self.cfg, self.sync = cfg, bool(cfg["sync_rotation"])
        S, _, cl = self.grasp_state(g)
        p1 = S["p"] + np.array([0.0, 0.0, h])
        segs = [("lift_off", p1, S["R"], NEAR, True, True)]
        self.dd.qpos[:] = S["q"]
        st = {"min_arm_clear_m": 9.0, "arm_pair": None, "min_cup_clear_m": 9.0, "cup_pair": None, "min_joint_margin_rad": 9.0, "substeps": 0}
        try:
            st = self.run(segs, S["p"], S["R"], rel=S["rel"], st=st)
        except D.Fail as f:
            return {"seed": self.seed, "outcome": "lift_not_feasible", "brief": ["lift_not_feasible", keys[cfg["probe"]], f.reason], "wall_s": round(time.time() - t0, 1)}, None
        R = np.array(g["Rg"])
        b = self.obj_bid["obj"]
        r = self.d.subtree_com[b] - S["p"]
        self._plan45 = {"segs": segs, "zc": 0.0, "recorded": {k: st[k] for k in ("min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad")}, "final_yaw_deg": 0.0, "lift_h_m": h}
        c = {"id": f"probe_{self.seed}", "seed": self.seed, "role": "dev", "kind": "coupled", "grasp": {}, "path": {}, "recorded": self._plan45["recorded"], "f044": g}
        t, tr = self.trial6(c, "A", [])
        dy, ls = t.get("dynamic") or {}, t.get("lift_off_settle") or {}
        gc = dy.get("grasp_checkpoint") or {}
        out = {"seed": self.seed, "model": self.geo["object"]["model"], "mass_g": round(self.tg["mass_kg"] * 1e3, 1), "tilt_deg": g["tilt_deg"], "azimuth_deg": g["azimuth_deg"], "depth_m": g["depth_m"],
               "pad_face_misalignment_deg": skew(g), "closure_gap_mm": cl["closure_gap_m"] * 1e3, "pad_normal_alignment": cl["pad_normal_alignment"],
               "pinch_torque_mNm": 1e3 * float(abs(np.cross(r, [0.0, 0.0, -float(self.m.body_subtreemass[b]) * 9.81]) @ S["R"][:, 0])),
               "preflight_failed": [k for k, v in t["preflight"]["checks"].items() if not v], "stop": (dy.get("stop") or {}).get("reason"), "stop_phase": (dy.get("stop") or {}).get("phase"),
               "drift_at_grasp_rad": gc.get("grasp_drift_rad"), "cup_shift_close_m": gc.get("cup_shift_m"), "max_drift_rad": dy.get("max_grasp_drift_rad"), "max_drift_m": dy.get("max_grasp_drift_m"),
               "drift_by_phase": dy.get("drift_by_phase"), "settle_final_drift": ls.get("grasp_drift_final"), "outcome": t["outcome"], "wall_s": round(time.time() - t0, 1)}
        out["brief"] = [out["outcome"], out["tilt_deg"], out["azimuth_deg"], out["depth_m"], round(out["pad_face_misalignment_deg"], 1), round(out["closure_gap_mm"]), out["max_drift_rad"], (out["stop"] or "")[:40]]
        return out, tr

    def auto45(self, cfg):
        t0 = time.time()
        cfg = {**A.DEFAULT, **F.PLAN, **J, **cfg}
        self.prep44()
        gr = json.loads((ROOT / cfg["grasp_dir"] / f"seed_{self.seed}.json").read_text())
        res = {"seed": self.seed, "config": cfg, "model": self.geo["object"]["model"], "cup": {k: self.tg[k] for k in ("length_m", "height_m", "mass_kg")},
               "stages": {"accessible": not gr["blocked_at_reset"], "grasp": False, "approach": False, "extraction_plan": False, "dynamic_grasp": False, "dynamic_extraction": False}}
        st = res["stages"]

        def done(outcome, extra=()):
            res.update({"outcome": outcome, "brief": [outcome] + [int(v) for v in st.values()] + list(extra), "wall_s": round(time.time() - t0, 1), "planning_s": round(time.time() - t0, 1)})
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
        res["n_grasps_low_skew"] = sum(skew(g) <= cfg["skew_max_deg"] for g in gs)
        tier = lambda g: 0 if skew(g) <= cfg["skew_ok_deg"] else 1 if skew(g) <= cfg["skew_max_deg"] else 2      # pads parallel to the handle faces first; skewed grasps (predicted to rotate in the hand) only as a last resort
        pick = []
        for tr_ in (0, 1, 2):                                             # stable grasps first; each tier spread over distinct directions
            groups = {}
            for g in sorted([g for g in gs if tier(g) == tr_], key=lambda g: (g["tilt_deg"], -g["depth_m"], -round(g["route_min_arm_clear_m"], 3), g["route_max_joint_step_rad"])):
                groups.setdefault((g["tilt_deg"], g["azimuth_deg"], g["roll"], g["depth_m"]), []).append(g)
            while len(pick) < cfg["max_grasps"] and any(groups.values()):
                for k in list(groups):
                    if groups[k] and len(pick) < cfg["max_grasps"]:
                        pick.append(groups[k].pop(0))
        gs = pick
        plans, info, deadline = [], [], t0 + cfg["time_budget_s"]
        for gi, g in enumerate(gs):
            if time.time() > deadline:
                info.append([gi, "time_budget"])
                break
            try:
                S, _, _ = self.grasp_state(g)
            except D.Fail as f:
                info.append([gi, f"{f.seg}:{f.reason}"])
                continue
            tp = time.time()
            pl, why = None, {}
            for jm in cfg["joint_margin_levels_rad"]:                 # the F043 planning margin first, then a smaller one (monitor limit 0.05 rad unchanged)
                c2 = {**cfg, "plan_joint_margin_rad": jm}
                pl, w = self.family_plan(S, c2) if cfg["use_family"] else (None, {})
                why[f"jm_{jm}"] = w
                if pl is None and cfg["use_search"]:
                    pl, w2 = self.extract_plan(S, c2, deadline)
                    why[f"jm_{jm}"] = {**w, **w2}
                    if pl is not None:
                        pl["kind"] = "search"
                if pl is not None:
                    pl["joint_margin_level_rad"] = jm
                    break
            info.append([gi, g["tilt_deg"], g["azimuth_deg"], g["depth_m"], g["kind"], None if pl is None else {k: pl[k] for k in ("kind", "joint_margin_level_rad", "margin_m", "path_m", "segments", "lift_dy_m", "lift_h_m", "approach_min_arm_clear_m", "peak_pitch_deg", "final_yaw_deg")}, why, round(time.time() - tp, 1)])
            if pl is not None:
                b = self.obj_bid["obj"]
                r = self.d.subtree_com[b] - S["p"]
                pl.update({"gi": gi, "pinch_torque_mNm": 1e3 * float(abs(np.cross(r, [0.0, 0.0, -float(self.m.body_subtreemass[b]) * 9.81]) @ S["R"][:, 0]))})
                plans.append(pl)
        res.update({"lift_off_m": h, "search": info, "plans": len(plans)})
        chosen, tried = None, []
        for c in sorted(plans, key=lambda c: (tier(gs[c["gi"]]), -c["joint_margin_level_rad"], c["kind"] != "family", -round(c["margin_m"], 3), -gs[c["gi"]]["depth_m"], c["pinch_torque_mNm"], c["path_m"])):
            if len(tried) >= cfg["max_preflight"]:
                break
            self._plan45 = c
            self.build({"f044": gs[c["gi"]]})
            jp = self.joint_path()
            tried.append([c["gi"], round(jp["max_substep_joint_step_rad"], 3), round(jp["max_predicted_per_step_joint_motion_rad"], 3)])
            if jp["continuous"] and jp["per_step_motion_within_limit"]:
                chosen = c
                break
        res["preflight_tried"] = tried
        res["planning_s"] = round(time.time() - t0, 1)
        if chosen is None:
            return done("no_extraction_plan")
        st["extraction_plan"] = True
        g = gs[chosen["gi"]]
        self._plan45 = chosen
        res["chosen"] = {"grasp": {k: g[k] for k in ("cand", "xy", "axis", "depth_m", "tilt_deg", "azimuth_deg", "roll", "kind", "retreat_m", "route_min_arm_clear_m", "route_max_joint_step_rad")},
                         "plan": {k: v for k, v in chosen.items() if k != "segs"}, "tier": tier(g), "waypoints": len(g["waypoints"]),
                         "segments": [[n, [float(x) for x in p], np.asarray(R).tolist()] for n, p, R, *_ in chosen["segs"]]}
        c = {"id": f"f045_{self.seed}", "seed": self.seed, "role": "dev", "kind": "coupled", "grasp": res["chosen"]["grasp"], "path": {"yaw_deg": chosen["final_yaw_deg"]}, "recorded": chosen["recorded"], "f044": g}
        t, tr = self.trial6(c, "B", [])
        t.pop("candidate", None)
        res["trial"] = t
        dy = t.get("dynamic") or {}
        st["dynamic_grasp"], st["dynamic_extraction"] = bool(dy.get("grasp_established")), bool(dy.get("extraction_complete"))
        res.update({"outcome": t["outcome"], "wall_s": round(time.time() - t0, 1)})
        res["brief"] = [t["outcome"]] + [int(v) for v in st.values()] + [dy.get("steps"), (dy.get("stop") or {}).get("reason"), (dy.get("stop") or {}).get("phase"), dy.get("min_carried_cup_clear_m"),
                                                                        [k for k, v in t["preflight"]["checks"].items() if not v]]
        return res, tr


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
                g = Joint(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "grasps":
                res = g.grasps({**J["grasp_cfg"], **req.get("config", {})})
            elif req["op"] in ("auto45", "probe"):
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
