#!/usr/bin/env python3
"""F042 E0d: measuring-cup grasp and extraction feasibility search (evaluation-only, uncommitted; NO robot motion).

  python f042_e0d_worker.py        JSON-lines protocol: init {seed}, e0d, close      (robocasa env, Python 3.11)

Imports the UNCHANGED E0c v3 worker (f042_gate_worker.py) and subclasses GateE0c; everything runs on scratch MjData
copies (IK continuation + mj_forward); env.step is never called after reset.

Stage 1 (grasp unchanged): for every E0c-v3 L3 handle grasp of the scene and both wrist rolls, re-validate the approach
and closure with the stricter checker below, then search extraction paths
    lift_off (+h) -> reorient (yaw psi about the vertical through the grip site, lateral shift dx) ->
    slide (toward the opening direction until the carried cup is EXTRACT_MARGIN in front of the counter lip) -> lift
over the registered grid (h, psi, dx).
Stage 2 (only if stage 1 finds no solution for the scene): the same grasp points with the approach axis tilted toward
the robot by theta (hand body leaning away from the counter lip), L1-L3 re-evaluated for each, then a reduced
extraction grid.

Checker (every interpolated substep, <= 1 cm / 0.03 rad): IK position/rotation tolerance; arm joint margin >= 0.05 rad;
no contact between any robot geom and anything except gripper-target contact once the cup is grasped; the cup may touch
only what it rested on, and only until it is lifted; after that any cup contact with a fixture, the distractor, or a
non-gripper robot geom fails; clearance of ALL moving arm/gripper geoms to all non-robot, non-target geoms >= 0.03 m in
free segments and >= 0.018 m in near segments (descend and all carried segments); fingertips >= 0.02 m above the drawer
floor at the grasp; carried cup clearance is recorded from the reorient segment onward (not thresholded) and a lift that would bring a part of the cup
lying under the counter lip within 0.018 m of the lip underside is pruned. Retention heuristics as E0c (pad-normal
alignment >= 0.7, closing asymmetry <= 0.015 m).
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
_spec = importlib.util.spec_from_file_location("f042_gate_worker", ROOT / "f042_gate_worker.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

E0D = {"group": "measuring_cup", "lift_m": (0.02, 0.04, 0.06, 0.08), "yaw_deg": (0, 30, -30, 60, -60, 90, -90), "dx_m": (0.0, 0.06, -0.06, 0.12, -0.12),
       "tilt_deg": (15, 30, 45), "stage2_yaw_deg": (0, 45, -45, 90, -90), "stage2_dx_m": (0.0, 0.08, -0.08), "stage2_max_grasp_points": 2,
       "extract_margin_m": G.E1A["extract_margin_m"], "clear_above_m": G.E1A["clear_above_m"],
       "free_clear_m": G.E1A["clearance_free_stop_m"], "near_clear_m": G.E1A["plan_clearance_min_m"],
       "joint_margin_rad": G.JOINT_MARGIN_OK, "fingertip_floor_m": G.E0C["fingertip_above_bottom_min_m"],
       "retention_alignment": G.E0C["retention_min_normal_alignment"], "retention_asymmetry_m": G.E0C["retention_max_asymmetry_m"],
       "pinch_depth_m": 0.005, "sweep_steps": 40, "lip_under_clear_m": G.E1A["plan_clearance_min_m"], "dist_cap_m": 0.06}
Z = np.array([0.0, 0.0, -1.0])


def rz(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Fail(Exception):
    def __init__(self, seg, reason, detail=None):
        self.seg, self.reason, self.detail = seg, reason, detail


class E0d(G.GateE0c):
    def prep(self):
        import mujoco
        m = self.m
        self.geo = self.geometry()
        self.op = self.opening(self.geo)
        self.geo2 = json.loads(json.dumps(self.geo, default=float))
        self.geo2["counter"]["front_y"] = self.op["counter_lip_y"]
        self.tg = self.tight(self.geo2)
        self.geo2["object"].update({"top_z": self.tg["top_z"], "bottom_z": self.tg["bottom_z"]})
        self.tgt = set(self.obj_g["obj"])
        self.env_nt = np.array([g for g in self.envcol if g not in self.tgt])
        self.obj_other = np.array(list(self.env_nt) + [g for g in self.armcol if g not in self.grip_g] + list(self.staticcol))
        self.fq = self._finger_q()
        self.fingers = [g for g in self.grip_g if "finger" in (m.geom(g).name or "") and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.floor_g = [g for g in self.drawer_g if "inner_bottom" in (m.geom(g).name or "")]
        self.ojq = int(m.jnt_qposadr[m.joint(self.env.objects["obj"].joints[0]).id])
        d0 = mujoco.MjData(m)
        d0.qpos[:] = self.d.qpos
        mujoco.mj_forward(m, d0)
        self.resting = set()
        for ct in d0.contact[: d0.ncon]:
            g1, g2 = int(ct.geom1), int(ct.geom2)
            if (g1 in self.tgt) != (g2 in self.tgt):
                self.resting.add(g2 if g1 in self.tgt else g1)
        self.dd = mujoco.MjData(m)

    # ------------------------------------------------------------ distances and contacts
    def _mind(self, d, A, B):
        import mujoco
        m, cap = self.m, E0D["dist_cap_m"]
        best, pair = cap, None
        B = np.asarray(B)
        for a in A:
            near = B[np.linalg.norm(d.geom_xpos[B] - d.geom_xpos[a], axis=1) - m.geom_rbound[B] - m.geom_rbound[a] < cap]
            for b in near:
                x = float(mujoco.mj_geomDistance(m, d, int(a), int(b), cap, None))
                if x < best:
                    best, pair = x, [self.gname(a), self.gname(int(b))]
        return best, pair

    def arm_clear(self, d):
        return self._mind(d, self.armcol, self.env_nt)

    def obj_clear(self, d):
        return self._mind(d, self.tgt, self.obj_other)

    def bad_contact(self, d, carried, lifted):
        for ct in d.contact[: d.ncon]:
            g1, g2 = int(ct.geom1), int(ct.geom2)
            r1, r2, t1, t2 = g1 in self.robot, g2 in self.robot, g1 in self.tgt, g2 in self.tgt
            if r1 and r2:
                continue
            if (r1 or r2) and (t1 or t2):
                rg = g1 if r1 else g2
                if not (carried and rg in self.grip_g):
                    return f"robot-cup:{self.gname(rg)}"
            elif r1 or r2:
                rg, og = (g1, g2) if r1 else (g2, g1)
                return f"robot-fixture:{self.gname(rg)}~{self.gname(og)}"
            elif t1 != t2:
                og = g2 if t1 else g1
                if lifted or og not in self.resting:
                    return f"cup-fixture:{self.gname(og)}"
        return None

    # ------------------------------------------------------------ path runner
    def run(self, segs, p_prev, R_prev, rel=None, st=None):
        """segs: (name, p, R, clearance threshold, carried, lifted). Raises Fail; returns stats."""
        import mujoco
        m, dd = self.m, self.dd
        st = st or {"min_arm_clear_m": 9.0, "arm_pair": None, "min_cup_clear_m": 9.0, "cup_pair": None, "min_joint_margin_rad": 9.0, "substeps": 0}
        for name, p, R, thr, carried, lifted in segs:
            for ps, Rs, _ in G.substeps(p_prev, R_prev, p, R):
                st["substeps"] += 1
                e = self._ik(dd, ps, Rs)
                if carried:
                    Rw = dd.site_xmat[self.site].reshape(3, 3)
                    q = np.zeros(4)
                    mujoco.mju_mat2Quat(q, (Rw @ rel[1]).reshape(-1))
                    dd.qpos[self.ojq:self.ojq + 3], dd.qpos[self.ojq + 3:self.ojq + 7] = dd.site_xpos[self.site] + Rw @ rel[0], q
                mujoco.mj_forward(m, dd)
                if e[0] >= G.IK_POS_TOL or e[1] >= G.IK_ROT_TOL:
                    raise Fail(name, "ik", {"pos_err": e[0], "rot_err": e[1], "joint_margin": self._margin(dd)})
                mg = self._margin(dd)
                st["min_joint_margin_rad"] = min(st["min_joint_margin_rad"], mg)
                if mg < E0D["joint_margin_rad"]:
                    raise Fail(name, "joint_margin", mg)
                bc = self.bad_contact(dd, carried, lifted)
                if bc:
                    raise Fail(name, "contact", bc)
                ac, ap = self.arm_clear(dd)
                if ac < st["min_arm_clear_m"]:
                    st["min_arm_clear_m"], st["arm_pair"] = ac, ap
                if ac < thr:
                    raise Fail(name, "arm_clearance", {"m": ac, "pair": ap, "required": thr})
                if carried:
                    oc, opair = self.obj_clear(dd)
                    if lifted and name != "lift_off" and oc < st["min_cup_clear_m"]:  # lift-off starts from resting contact
                        st["min_cup_clear_m"], st["cup_pair"] = oc, opair
            p_prev, R_prev = p, R
        return st

    # ------------------------------------------------------------ approach + closure for one grasp frame
    def approach(self, pg, Rg):
        import mujoco
        m, dd = self.m, self.dd
        a = Rg[:, 2]
        dd.qpos[:], dd.qvel[:] = self.d.qpos, 0.0
        dd.qpos[self.fq[0]], dd.qpos[self.fq[1]] = G.FINGER_OPEN, -G.FINGER_OPEN
        zpre = max(self.geo["counter"]["top_z"], self.tg["top_z"]) + G.PRE_DZ
        pre = pg - a * ((zpre - pg[2]) / max(-a[2], 0.2))
        hi = np.array([pre[0], pre[1], max(self.geo["counter"]["top_z"] + G.SAFE_DZ, pre[2])])
        cur, Rc = self.eef(), self.eef_R()
        lat = np.array([hi[0], cur[1], hi[2]])
        F, N = E0D["free_clear_m"], E0D["near_clear_m"]
        out = {"L1": False, "L2": False, "L3": False}
        try:
            st = self.run([("lateral", lat, Rc, F, False, False), ("transit", hi, Rg, F, False, False), ("pre_grasp", pre, Rg, F, False, False)], cur, Rc)
            out["L1"] = True
            st = self.run([("descend", pg, Rg, N, False, False)], pre, Rg, st=st)
            tip = float((dd.site_xpos[self.site] + a * G.FINGERTIP_BELOW_SITE)[2] - self.geo["drawer"]["interior_bottom_z"])
            fl = self.min_dist(self.fingers, self.floor_g, dd)[0]
            out.update({"fingertip_above_floor_m": tip, "finger_to_floor_m": fl})
            if tip < E0D["fingertip_floor_m"]:
                raise Fail("descend", "fingertip_floor", tip)
            out["L2"] = True
            f3 = Rg[:, 0]
            first, normal = {}, {}
            Ns = E0D["sweep_steps"]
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
                        raise Fail("close", "sweep_contact", self.gname(og))
                    n = self.gname(gg)
                    key = "pad1" if "finger1_pad" in n else "pad2" if "finger2_pad" in n else None
                    if key and key not in first:
                        first[key], normal[key] = k, float(abs(np.array(ct.frame[:3]) @ f3))
                if len(first) == 2:
                    break
            if len(first) < 2:
                raise Fail("close", "no_two_pad_closure", first)
            ac, ap = self.arm_clear(dd)
            if ac < N:
                raise Fail("close", "arm_clearance", {"m": ac, "pair": ap, "required": N})
            asym = abs(first["pad1"] - first["pad2"]) * G.FINGER_OPEN / Ns
            align = min(normal.values())
            out.update({"L3": True, "closure_gap_m": float(abs(dd.qpos[self.fq[0]]) + abs(dd.qpos[self.fq[1]])), "closing_asymmetry_m": float(asym),
                        "pad_normal_alignment": align, "retention_plausible": bool(align >= E0D["retention_alignment"] and asym <= E0D["retention_asymmetry_m"])})
            Rw = dd.site_xmat[self.site].reshape(3, 3).copy()
            ps = dd.site_xpos[self.site].copy()
            b = self.obj_bid["obj"]
            out["_state"] = {"q": dd.qpos.copy(), "rel": (Rw.T @ (dd.xpos[b] - ps), Rw.T @ dd.xmat[b].reshape(3, 3)), "p": ps, "R": Rw,
                             "Vs": (self.verts(dd) - ps) @ Rw, "st": dict(st)}
            out["approach_stats"] = {k: st[k] for k in ("min_arm_clear_m", "arm_pair", "min_joint_margin_rad")}
        except Fail as f:
            out["fail"] = {"segment": f.seg, "reason": f.reason, "detail": f.detail}
        return out

    def extract(self, S, h, psi, dx):
        """One extraction path from grasp state S. Returns (ok, record)."""
        dd = self.dd
        op, N = self.op, E0D["near_clear_m"]
        p0, R0, Vs = S["p"], S["R"], S["Vs"]
        V0 = p0 + Vs @ R0.T
        under = V0[:, 1] > op["counter_lip_y"] - 0.005
        if under.any() and V0[under, 2].max() + h > op["counter_lip_underside_z"] - E0D["lip_under_clear_m"]:
            return False, {"fail": {"segment": "lift_off", "reason": "pruned_lip_underside"}}
        p1 = p0 + np.array([0, 0, h])
        R2 = rz(psi) @ R0
        p2 = p1 + np.array([dx, 0, 0])
        V2 = p2 + Vs @ R2.T
        dslide = max(0.0, float(V2[:, 1].max() - (op["counter_lip_y"] - E0D["extract_margin_m"])))
        if V2[:, 1].min() - dslide < op["front_panel_inner_y"] + N:
            return False, {"fail": {"segment": "slide", "reason": "pruned_cup_does_not_fit_opening",
                                    "detail": {"cup_y_extent": float(np.ptp(V2[:, 1])), "slide_m": dslide}}}
        p3 = p2 + np.array([0, -dslide, 0])
        zc = max(self.geo["counter"]["top_z"], op["front_panel_top_z"]) + E0D["clear_above_m"]
        p4 = p3 + np.array([0, 0, max(0.0, zc - V2[:, 2].min())])
        dd.qpos[:] = S["q"]
        segs = [("lift_off", p1, R0, N, True, True), ("reorient", p2, R2, N, True, True), ("slide", p3, R2, N, True, True), ("lift", p4, R2, N, True, True)]
        try:
            st = self.run(segs, p0, R0, rel=S["rel"], st=dict(S["st"], min_cup_clear_m=9.0, cup_pair=None))
            return True, {"slide_m": dslide, "final_lift_m": float(p4[2] - p3[2]), **{k: st[k] for k in ("min_arm_clear_m", "arm_pair", "min_cup_clear_m", "cup_pair", "min_joint_margin_rad")}}
        except Fail as f:
            return False, {"slide_m": dslide, "fail": {"segment": f.seg, "reason": f.reason, "detail": f.detail}}

    def search(self, S, lifts, yaws, dxs):
        n, sols, fails, near = 0, [], {}, None
        for h in lifts:
            for psi in yaws:
                for dx in dxs:
                    n += 1
                    ok, rec = self.extract(S, h, psi, dx)
                    rec.update({"lift_m": h, "yaw_deg": psi, "dx_m": dx})
                    if ok:
                        sols.append(rec)
                    else:
                        k = f"{rec['fail']['segment']}:{rec['fail']['reason']}"
                        fails[k] = fails.get(k, 0) + 1
                        dt = rec["fail"].get("detail")
                        if rec["fail"]["reason"] == "arm_clearance" and (near is None or dt["m"] > near["fail"]["detail"]["m"]):
                            near = rec
        best = max(sols, key=lambda r: (min(r["min_arm_clear_m"], r["min_cup_clear_m"]), r["min_joint_margin_rad"])) if sols else None
        return {"paths_tested": n, "solutions": len(sols), "best": best, "fail_counts": dict(sorted(fails.items(), key=lambda kv: -kv[1])),
                "nearest_clearance_miss": near, "all_solutions": sols[:40]}

    def e0d(self):
        t0 = time.time()
        self.prep()
        cands, why = self.candidates(self.geo2, self.tg)
        if len(cands) > G.E0C["max_candidates_stage_a"]:
            cands = sorted(cands, key=lambda c: (c["xy"][1], c["axis"], c["depth_m"]))
            idx = np.unique(np.linspace(0, len(cands) - 1, G.E0C["max_candidates_stage_a"]).round().astype(int))
            cands = [cands[i] for i in idx]
        sa, _ = self.stage_a(self.geo2, self.tg, cands)
        l3 = sorted([c for c in sa if c["L3_closure"]],
                    key=lambda c: (c["retention_plausible"], min(c["clear_env_m"] or 9, c["finger_to_floor_m"] or 9)), reverse=True)
        res = {"seed": self.seed, "group": self.group, "model": self.geo["object"]["model"], "opening": self.op,
               "tight": self.tg, "e0c_v3_l3_grasps": len(l3), "stage1": [], "stage2": [], "e0d_constants": E0D}

        def evaluate(pg, Rg, lifts, yaws, dxs, meta):
            ap = self.approach(pg, Rg)
            S = ap.pop("_state", None)
            rec = {**meta, "approach": ap}
            if S is not None:
                rec["extraction"] = self.search(S, lifts, yaws, dxs)
                rec["complete_L1_L4"] = bool(rec["extraction"]["solutions"] and ap["retention_plausible"])
            else:
                rec["complete_L1_L4"] = False
            return rec

        for gi, c in enumerate(l3):
            f3 = np.array(c["finger_axis"])
            pg = np.array([c["xy"][0], c["xy"][1], c["grasp_site_z"]])
            for roll, x in (("roll_a", f3), ("roll_b", -f3)):
                Rg = np.column_stack([x, np.cross(Z, x), Z])
                res["stage1"].append(evaluate(pg, Rg, E0D["lift_m"], E0D["yaw_deg"], E0D["dx_m"],
                                              {"grasp_index": gi, "roll": roll, "xy": c["xy"], "grasp_site_z": c["grasp_site_z"], "tilt_deg": 0}))
        res["stage1_solution"] = any(r["complete_L1_L4"] for r in res["stage1"])
        if not res["stage1_solution"]:
            for gi, c in enumerate(l3[: E0D["stage2_max_grasp_points"]]):
                s3 = np.array(c["finger_axis"])
                top = np.array([c["xy"][0], c["xy"][1], c["local_top_z"]])
                for th in E0D["tilt_deg"]:
                    a = np.array([0.0, np.sin(np.radians(th)), -np.cos(np.radians(th))])  # hand body leans toward the robot (-y)
                    f = s3 - (s3 @ a) * a
                    if np.linalg.norm(f) < 0.5:
                        continue
                    f /= np.linalg.norm(f)
                    pg = top + a * E0D["pinch_depth_m"]
                    for roll, x in (("roll_a", f), ("roll_b", -f)):
                        Rg = np.column_stack([x, np.cross(a, x), a])
                        res["stage2"].append(evaluate(pg, Rg, E0D["lift_m"], E0D["stage2_yaw_deg"], E0D["stage2_dx_m"],
                                                      {"grasp_index": gi, "roll": roll, "xy": c["xy"], "grasp_site_z": float(pg[2]), "tilt_deg": th}))
        res["stage2_solution"] = any(r["complete_L1_L4"] for r in res["stage2"])
        res["complete_solution_exists"] = bool(res["stage1_solution"] or res["stage2_solution"])
        res["info"] = self.info()
        res["wall_s"] = round(time.time() - t0, 1)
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
                g, res = E0d(req["seed"], E0D["group"]), None
            elif req["op"] == "e0d":
                res = g.e0d()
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
