#!/usr/bin/env python3
"""F043 Phase 3: coupled lift-and-withdrawal extraction primitive (evaluation-only, uncommitted; NO MOTION, no dynamics).

  python f043_p3_worker.py        JSON-lines protocol: init {seed}, coupled, close      (robocasa env, Python 3.11)

Imports the UNCHANGED F043 Phase 2 worker (and through it Phase 1 and the F042 E0d / E0c v3 workers). Scratch MjData only;
the registered environment is built and reset, never stepped.

For every grasp Phase 1 accepted on the scene (rebuilt exactly as in Phase 2), one new extraction family is searched:

    lift_off      +H0 vertical (H0 = 0.02 m, the smallest registered lift: the cup is then 2 cm above what it rested on)
    reorient      yaw psi about the vertical through the grip site + lateral dx        (the existing F042 step and grid)
    withdraw_lift ONE straight translation: outward (-y) by d and up by d * tan(phi) simultaneously, where d is the F042
                  slide distance (until the cup is 0.03 m in front of the counter lip)   <- the new coupled primitive
    lift          vertical, until the cup is 0.03 m above max(counter top, drawer front top)

    grid: psi {0, +-30, +-60, +-90} deg  x  dx {0, +-0.06, +-0.12} m  x  phi {10, 20, 30, 45} deg  = 140 paths per grasp

Every path goes through the UNCHANGED F042 swept-path checker E0d.run (IK continuation, <= 1 cm / 0.03 rad substeps, cup
carried rigidly with the full grasp transform): IK tolerance, joint margin >= 0.05 rad, robot contact with anything but the
gripped cup, cup contact with anything, whole-arm clearance >= 0.018 m. No F042 pruning shortcut is applied: every path is
checked on its geometry. Path classes:
    rejected        the checker fails (first failing segment / constraint recorded)
    accepted        the checker passes and the end state has the cup clear of the lip and above counter and drawer front
    compatible      accepted AND carried-cup clearance >= 0.018 m at every substep after the lift-off (the F042 executor's
                    carried-cup monitor, which starts when the lift-off ends)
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
_spec = importlib.util.spec_from_file_location("f043_p2_worker", ROOT / "f043_p2_worker.py")
P2W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P2W)
P1W, D, G, P1, P2 = P2W.P1W, P2W.D, P2W.G, P2W.P1, P2W.P2

P3 = {"seeds": [6, 7, 9, 12, 15, 16, 18], "phase1_dir": "traces/f043_p1_v1", "lift_off_m": 0.02, "yaw_deg": list(D.E0D["yaw_deg"]), "dx_m": list(D.E0D["dx_m"]), "phi_deg": [10, 20, 30, 45],
      "extract_margin_m": D.E0D["extract_margin_m"], "clear_above_m": D.E0D["clear_above_m"], "arm_clear_m": D.E0D["near_clear_m"], "joint_margin_rad": D.E0D["joint_margin_rad"],
      "cup_monitor_m": 0.018, "end_state_tol_m": G.IK_POS_TOL, "f042_control": {"seed": 18, "record": "traces/f042_e0d_v1/seed_18.json", "lift_m": 0.04, "yaw_deg": 30, "dx_m": -0.06}}


def _where(detail):
    s = json.dumps(detail)
    return "counter" if "counter" in s else "drawer_front" if "door" in s else "drawer_body" if "stack" in s else "distractor" if "distr" in s else "other"


class Coupled(P2W.Extract):
    def segs(self, S, psi, dx, phi):
        p0, R0, Vs = S["p"], S["R"], S["Vs"]
        N = P3["arm_clear_m"]
        p1 = p0 + np.array([0.0, 0.0, P3["lift_off_m"]])
        R2 = D.rz(psi) @ R0
        p2 = p1 + np.array([dx, 0.0, 0.0])
        V2 = p2 + Vs @ R2.T
        d = max(0.0, float(V2[:, 1].max() - (self.op["counter_lip_y"] - P3["extract_margin_m"])))
        rise = d * float(np.tan(np.radians(phi)))
        p3 = p2 + np.array([0.0, -d, rise])
        zc = max(self.geo["counter"]["top_z"], self.op["front_panel_top_z"]) + P3["clear_above_m"]
        p4 = p3 + np.array([0.0, 0.0, max(0.0, zc - (float(V2[:, 2].min()) + rise))])
        return [("lift_off", p1, R0, N, True, True), ("reorient", p2, R2, N, True, True), ("withdraw_lift", p3, R2, N, True, True), ("lift", p4, R2, N, True, True)], d, rise, float(p4[2] - p3[2])

    def end(self):
        dd = self.dd
        V = self.verts(dd)
        zc = max(self.geo["counter"]["top_z"], self.op["front_panel_top_z"]) + P3["clear_above_m"]
        return {"cup_in_front_of_lip_m": float(self.op["counter_lip_y"] - V[:, 1].max()), "cup_above_counter_m": float(V[:, 2].min() - self.geo["counter"]["top_z"]),
                "cup_above_front_panel_m": float(V[:, 2].min() - self.op["front_panel_top_z"]),
                "cup_clear_of_lip": bool(V[:, 1].max() <= self.op["counter_lip_y"] - P3["extract_margin_m"] + P3["end_state_tol_m"]),
                "cup_above_counter_and_drawer": bool(V[:, 2].min() >= zc - P3["end_state_tol_m"]), "cup_contact": self.bad_contact(dd, True, True)}

    def path(self, S, psi, dx, phi):
        segs, d, rise, fl = self.segs(S, psi, dx, phi)
        rec = {"yaw_deg": psi, "dx_m": dx, "phi_deg": phi, "withdraw_m": d, "rise_m": rise, "final_lift_m": fl}
        self.dd.qpos[:] = S["q"]
        try:
            st = self.run(segs, S["p"], S["R"], rel=S["rel"], st=dict(S["st"], min_cup_clear_m=9.0, cup_pair=None))
        except D.Fail as f:
            rec.update({"class": "rejected", "fail": {"segment": f.seg, "reason": f.reason, "where": _where(f.detail), "detail": f.detail}})
            return rec
        e = self.end()
        ok = e["cup_clear_of_lip"] and e["cup_above_counter_and_drawer"] and e["cup_contact"] is None
        rec.update({k: st[k] for k in ("min_arm_clear_m", "arm_pair", "min_cup_clear_m", "cup_pair", "min_joint_margin_rad")})
        rec["end_state"] = e
        if not ok:
            rec.update({"class": "rejected", "fail": {"segment": "end", "reason": "end_state", "where": "end", "detail": e}})
        else:
            rec["class"] = "compatible" if st["min_cup_clear_m"] >= P3["cup_monitor_m"] else "accepted_incompatible"
        return rec

    def measure(self, S, segs):
        """Measurement pass over an accepted path (same stepping as the checker): IK residuals and joint continuity."""
        import mujoco
        dd = self.dd
        dd.qpos[:] = S["q"]
        p_prev, R_prev = S["p"], S["R"]
        out = {"max_ik_pos_err_m": 0.0, "max_ik_rot_err_rad": 0.0, "max_joint_step_rad": 0.0, "substeps": 0, "min_cup_clear_by_segment": {}, "min_arm_clear_by_segment": {}}
        q = dd.qpos[self.qadr].copy()
        for name, p, R, _, _, _ in segs:
            for ps, Rs, _ in G.substeps(p_prev, R_prev, p, R):
                e = self._ik(dd, ps, Rs)
                Rw = dd.site_xmat[self.site].reshape(3, 3)
                qq = np.zeros(4)
                mujoco.mju_mat2Quat(qq, (Rw @ S["rel"][1]).reshape(-1))
                dd.qpos[self.ojq:self.ojq + 3], dd.qpos[self.ojq + 3:self.ojq + 7] = dd.site_xpos[self.site] + Rw @ S["rel"][0], qq
                mujoco.mj_forward(self.m, dd)
                qn = dd.qpos[self.qadr].copy()
                out["max_ik_pos_err_m"], out["max_ik_rot_err_rad"] = max(out["max_ik_pos_err_m"], e[0]), max(out["max_ik_rot_err_rad"], e[1])
                out["max_joint_step_rad"] = max(out["max_joint_step_rad"], float(np.max(np.abs(qn - q))))
                out["substeps"] += 1
                q = qn
                oc, ac = self.obj_clear(dd)[0], self.arm_clear(dd)[0]
                out["min_cup_clear_by_segment"][name] = min(out["min_cup_clear_by_segment"].get(name, 9.0), oc)
                out["min_arm_clear_by_segment"][name] = min(out["min_arm_clear_by_segment"].get(name, 9.0), ac)
            p_prev, R_prev = p, R
        return out

    def coupled_scene(self):
        t0 = time.time()
        self.prep()
        p1 = json.loads((ROOT / P3["phase1_dir"] / f"seed_{self.seed}.json").read_text())
        ca, _ = self.candidates(self.geo2, self.tg)
        gb = json.loads(json.dumps(self.geo2, default=float))
        gb["counter"]["front_y"] = 1e9
        cb, _ = self.candidates(gb, self.tg)
        ca, cb = P1W._sub(ca, P1["max_grasp_points"]["A"]), P1W._sub(cb, P1["max_grasp_points"]["B"])
        res = {"seed": self.seed, "model": self.geo["object"]["model"], "drawer": self.geo["drawer"]["fixture"], "opening": self.op,
               "cup": {k: self.tg[k] for k in ("length_m", "width_m", "height_m", "y_min", "y_max", "top_z", "bottom_z")}, "constants": P3, "families": {}, "control": None}
        rank = lambda r: (min(r["min_arm_clear_m"], r["min_cup_clear_m"]), r["min_joint_margin_rad"])
        for name, cands in (("A", ca), ("B", cb)):
            out = []
            for r in [x for x in p1[name]["records"] if x["L3"]]:
                pg, Rg = self.rebuild(r, cands)
                same = bool(np.allclose(pg, r["grasp_site"], atol=P2["rebuild_tol_m"]))
                ap = self.approach(pg, Rg)
                S = ap.pop("_state", None)
                g = {"family": name, "cand": r["cand"], "tilt_deg": r["tilt_deg"], "azimuth_deg": r["azimuth_deg"], "roll": r["roll"], "grasp_site": r["grasp_site"], "approach_axis": r["approach_axis"],
                     "rebuilt_equals_phase1": same, "L3_reproduced": bool(S is not None and ap["L3"]), "retention_plausible": ap.get("retention_plausible"),
                     "approach_min_arm_clear_m": (ap.get("approach_stats") or {}).get("min_arm_clear_m"), "paths": 0, "class_counts": {}, "fail_counts": {}, "best_accepted": None, "best_compatible": None}
                if S is not None and same:
                    acc, comp = [], []
                    for psi in P3["yaw_deg"]:
                        for dx in P3["dx_m"]:
                            for phi in P3["phi_deg"]:
                                rec = self.path(S, psi, dx, phi)
                                g["paths"] += 1
                                g["class_counts"][rec["class"]] = g["class_counts"].get(rec["class"], 0) + 1
                                if rec["class"] == "rejected":
                                    k = f"{rec['fail']['segment']}:{rec['fail']['reason']}:{rec['fail']['where']}"
                                    g["fail_counts"][k] = g["fail_counts"].get(k, 0) + 1
                                else:
                                    acc.append(rec)
                                    if rec["class"] == "compatible":
                                        comp.append(rec)
                    for key, pool in (("best_accepted", acc), ("best_compatible", comp)):
                        if pool:
                            b = max(pool, key=rank)
                            b = dict(b)
                            b["measure"] = self.measure(S, self.segs(S, b["yaw_deg"], b["dx_m"], b["phi_deg"])[0])
                            g[key] = b
                    g["accepted_parameters"] = [[r_["yaw_deg"], r_["dx_m"], r_["phi_deg"], r_["class"], round(r_["min_arm_clear_m"], 4), round(r_["min_cup_clear_m"], 4)] for r_ in acc][:60]
                    if self.seed == P3["f042_control"]["seed"] and name == "A" and r["cand"] == 0 and r["roll"] == "roll_a":
                        c = P3["f042_control"]
                        ok, ex = self.extract(S, c["lift_m"], c["yaw_deg"], c["dx_m"])
                        ref = next(x for x in json.loads((ROOT / c["record"]).read_text())["stage1"] if x["grasp_index"] == 0 and x["roll"] == "roll_a")["extraction"]["best"]
                        res["control"] = {"f042_path_feasible": bool(ok), "identical_to_f042_record": bool(ok and all(abs(ex[k] - ref[k]) <= 1e-9 for k in ("slide_m", "final_lift_m", "min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad"))),
                                          "min_arm_clear_m": ex.get("min_arm_clear_m"), "min_cup_clear_m": ex.get("min_cup_clear_m"), "min_joint_margin_rad": ex.get("min_joint_margin_rad"),
                                          "monitor_compatible": bool(ok and ex["min_cup_clear_m"] >= P3["cup_monitor_m"])}
                out.append(g)
            res["families"][name] = {"phase1_accepted_grasps": len(out), "grasps": out}
        res["info"] = self.info()
        res["wall_s"] = round(time.time() - t0, 1)
        res["env_timestep"] = int(self.env.timestep)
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
                assert int(req["seed"]) in P3["seeds"]
                g, res = Coupled(req["seed"], P1["group"]), None
            elif req["op"] == "coupled":
                res = g.coupled_scene()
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
