#!/usr/bin/env python3
"""F043 Phase 4: pitch-assisted extraction (evaluation-only, uncommitted; NO MOTION, no dynamics).

  python f043_p4_worker.py        JSON-lines protocol: init {seed}, pitch, close      (robocasa env, Python 3.11)

Imports the UNCHANGED F043 Phase 3 worker (and through it Phases 2 and 1 and the F042 E0d / E0c v3 workers). Scratch MjData
only; the registered environment is built and reset, never stepped.

Pitch: rotation of the hand (and the rigidly held cup) about the horizontal world x axis through the grip site -- the axis
perpendicular to the withdrawal direction -- in the direction that RAISES the cup's near end (toward the drawer front, -y)
and lowers its far end (under the counter lip, +y): R_pitched = Rx(-theta) R.

Two sequencings, both on every Phase 1 grasp:
  pitch_then_withdraw   lift_off +0.02 -> reorient (yaw psi, lateral dx) -> pitch in place -> withdraw_lift (straight: -y by d,
                        +z by d tan(phi), pitched) -> lift (pitched) -> level (pitch back to 0 in place at the top)
  pitch_while_withdraw  lift_off +0.02 -> reorient -> withdraw_lift with the pitch interpolated from 0 to theta along the same
                        straight translation -> lift (pitched) -> level
  d = distance that puts BOTH the pitched and the level cup 0.03 m in front of the counter lip; the final height puts the
  LEVEL cup 0.03 m above max(counter top, drawer front top); the endpoint is the level cup, as in F042.

  grid: psi {0, +-30} deg x dx {0, +-0.06} m x theta {10, 20, 30, 40} deg x sequencing {2} x phi {20, 40} deg = 144 paths/grasp

Checker, classes and the 1.8 cm carried-cup monitor are exactly those of Phase 3 (E0d.run unchanged, every substep, no pruning).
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
_spec = importlib.util.spec_from_file_location("f043_p3_worker", ROOT / "f043_p3_worker.py")
P3W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P3W)
P2W, P1W, D, G, P1, P2, P3 = P3W.P2W, P3W.P1W, P3W.D, P3W.G, P3W.P1, P3W.P2, P3W.P3

P4 = {"seeds": [6, 7, 9, 12, 15, 16, 18], "primary": [6, 7, 12, 15, 16], "controls": [9, 18], "phase1_dir": "traces/f043_p1_v1", "phase3_dir": "traces/f043_p3_v1", "lift_off_m": P3["lift_off_m"],
      "yaw_deg": [0, 30, -30], "dx_m": [0.0, 0.06, -0.06], "theta_deg": [10, 20, 30, 40], "sequencing": ["pitch_then_withdraw", "pitch_while_withdraw"], "phi_deg": [20, 40],
      "extract_margin_m": P3["extract_margin_m"], "clear_above_m": P3["clear_above_m"], "arm_clear_m": P3["arm_clear_m"], "joint_margin_rad": P3["joint_margin_rad"], "cup_monitor_m": P3["cup_monitor_m"],
      "end_state_tol_m": P3["end_state_tol_m"]}


def rx(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


class Pitch(P3W.Coupled):
    def pitch_segs(self, S, psi, dx, theta, seq, phi):
        p0, R0, Vs = S["p"], S["R"], S["Vs"]
        N = P4["arm_clear_m"]
        p1 = p0 + np.array([0.0, 0.0, P4["lift_off_m"]])
        R2 = D.rz(psi) @ R0
        p2 = p1 + np.array([dx, 0.0, 0.0])
        R3 = rx(-theta) @ R2
        Vl, Vp = p2 + Vs @ R2.T, p2 + Vs @ R3.T
        d = max(0.0, float(max(Vl[:, 1].max(), Vp[:, 1].max()) - (self.op["counter_lip_y"] - P4["extract_margin_m"])))
        rise = d * float(np.tan(np.radians(phi)))
        p3 = p2 + np.array([0.0, -d, rise])
        zc = max(self.geo["counter"]["top_z"], self.op["front_panel_top_z"]) + P4["clear_above_m"]
        p4 = p3 + np.array([0.0, 0.0, max(0.0, zc - (float(Vl[:, 2].min()) + rise))])
        s = [("lift_off", p1, R0, N, True, True), ("reorient", p2, R2, N, True, True)]
        if seq == "pitch_then_withdraw":
            s += [("pitch", p2, R3, N, True, True), ("withdraw_lift", p3, R3, N, True, True)]
        else:
            s += [("withdraw_lift", p3, R3, N, True, True)]
        s += [("lift", p4, R3, N, True, True), ("level", p4, R2, N, True, True)]
        return s, d, rise, float(p4[2] - p3[2])

    def ppath(self, S, psi, dx, theta, seq, phi):
        segs, d, rise, fl = self.pitch_segs(S, psi, dx, theta, seq, phi)
        rec = {"yaw_deg": psi, "dx_m": dx, "theta_deg": theta, "sequencing": seq, "phi_deg": phi, "withdraw_m": d, "rise_m": rise, "final_lift_m": fl}
        self.dd.qpos[:] = S["q"]
        try:
            st = self.run(segs, S["p"], S["R"], rel=S["rel"], st=dict(S["st"], min_cup_clear_m=9.0, cup_pair=None))
        except D.Fail as f:
            rec.update({"class": "rejected", "fail": {"segment": f.seg, "reason": f.reason, "where": P3W._where(f.detail), "detail": f.detail}})
            return rec, segs
        e = self.end()
        rec.update({k: st[k] for k in ("min_arm_clear_m", "arm_pair", "min_cup_clear_m", "cup_pair", "min_joint_margin_rad")})
        rec["end_state"] = e
        if not (e["cup_clear_of_lip"] and e["cup_above_counter_and_drawer"] and e["cup_contact"] is None):
            rec.update({"class": "rejected", "fail": {"segment": "end", "reason": "end_state", "where": "end", "detail": e}})
        else:
            rec["class"] = "compatible" if st["min_cup_clear_m"] >= P4["cup_monitor_m"] else "accepted_incompatible"
        return rec, segs

    def fragility(self, S):
        """Static quantities only (no retention claim): how the cup hangs from the pinch."""
        m, d = self.m, self.d
        b = self.obj_bid["obj"]
        com = d.subtree_com[b].copy()
        mass = float(m.body_subtreemass[b])
        r = com - S["p"]
        V = self.verts()
        return {"cup_mass_kg": mass, "com_offset_from_grip_site_m": [float(v) for v in r], "com_lever_arm_m": float(np.linalg.norm(r)), "com_horizontal_lever_arm_m": float(np.linalg.norm(r[:2])),
                "gravity_torque_about_pinch_mNm": float(mass * 9.81 * np.linalg.norm(r) * 1e3), "farthest_cup_point_from_grip_site_m": float(np.linalg.norm(V - S["p"], axis=1).max()),
                "pinch_depth_m": float(D.E0D["pinch_depth_m"])}

    def pitch_scene(self):
        t0 = time.time()
        self.prep()
        p1 = json.loads((ROOT / P4["phase1_dir"] / f"seed_{self.seed}.json").read_text())
        ca, _ = self.candidates(self.geo2, self.tg)
        gb = json.loads(json.dumps(self.geo2, default=float))
        gb["counter"]["front_y"] = 1e9
        cb, _ = self.candidates(gb, self.tg)
        ca, cb = P1W._sub(ca, P1["max_grasp_points"]["A"]), P1W._sub(cb, P1["max_grasp_points"]["B"])
        res = {"seed": self.seed, "model": self.geo["object"]["model"], "drawer": self.geo["drawer"]["fixture"], "opening": self.op,
               "cup": {k: self.tg[k] for k in ("length_m", "width_m", "height_m", "y_min", "y_max", "top_z", "bottom_z", "mass_kg")}, "constants": P4, "families": {}, "controls": {}}
        rank = lambda r: (min(r["min_arm_clear_m"], r["min_cup_clear_m"]), r["min_joint_margin_rad"])
        p3best = None
        if self.seed in P4["controls"]:   # the Phase 3 best compatible coupled path must be reproduced
            p3 = json.loads((ROOT / P4["phase3_dir"] / f"seed_{self.seed}.json").read_text())
            pool = [(n, g) for n in "AB" for g in p3["families"][n]["grasps"] if g["best_compatible"] and g["retention_plausible"]]
            p3best = max(pool, key=lambda x: rank(x[1]["best_compatible"])) if pool else None
        for name, cands in (("A", ca), ("B", cb)):
            out = []
            for r in [x for x in p1[name]["records"] if x["L3"]]:
                pg, Rg = self.rebuild(r, cands)
                same = bool(np.allclose(pg, r["grasp_site"], atol=P2["rebuild_tol_m"]))
                ap = self.approach(pg, Rg)
                S = ap.pop("_state", None)
                g = {"family": name, "cand": r["cand"], "tilt_deg": r["tilt_deg"], "azimuth_deg": r["azimuth_deg"], "roll": r["roll"], "grasp_site": r["grasp_site"], "approach_axis": r["approach_axis"],
                     "rebuilt_equals_phase1": same, "L3_reproduced": bool(S is not None and ap["L3"]), "retention_plausible": ap.get("retention_plausible"), "closing_asymmetry_m": ap.get("closing_asymmetry_m"),
                     "paths": 0, "class_counts": {}, "fail_counts": {}, "fail_by_theta": {}, "past_withdrawal": 0, "best_accepted": None, "best_compatible": None}
                if S is not None and same:
                    acc, comp = [], []
                    for psi in P4["yaw_deg"]:
                        for dx in P4["dx_m"]:
                            for th in P4["theta_deg"]:
                                for seq in P4["sequencing"]:
                                    for phi in P4["phi_deg"]:
                                        rec, _ = self.ppath(S, psi, dx, th, seq, phi)
                                        g["paths"] += 1
                                        g["class_counts"][rec["class"]] = g["class_counts"].get(rec["class"], 0) + 1
                                        if rec["class"] == "rejected":
                                            k = f"{rec['fail']['segment']}:{rec['fail']['reason']}:{rec['fail']['where']}"
                                            g["fail_counts"][k] = g["fail_counts"].get(k, 0) + 1
                                            t = g["fail_by_theta"].setdefault(str(th), {})
                                            t[rec["fail"]["segment"]] = t.get(rec["fail"]["segment"], 0) + 1
                                            if rec["fail"]["segment"] in ("lift", "level", "end"):
                                                g["past_withdrawal"] += 1
                                        else:
                                            g["past_withdrawal"] += 1
                                            acc.append(rec)
                                            if rec["class"] == "compatible":
                                                comp.append(rec)
                    for key, pool in (("best_accepted", acc), ("best_compatible", comp)):
                        if pool:
                            b = dict(max(pool, key=rank))
                            b["measure"] = self.measure(S, self.pitch_segs(S, b["yaw_deg"], b["dx_m"], b["theta_deg"], b["sequencing"], b["phi_deg"])[0])
                            g[key] = b
                    g["accepted_parameters"] = [[x["yaw_deg"], x["dx_m"], x["theta_deg"], x["sequencing"], x["phi_deg"], x["class"], round(x["min_arm_clear_m"], 4), round(x["min_cup_clear_m"], 4)] for x in acc][:80]
                    if acc:
                        g["fragility"] = self.fragility(S)
                    if self.seed == P3["f042_control"]["seed"] and name == "A" and r["cand"] == 0 and r["roll"] == "roll_a":
                        c = P3["f042_control"]
                        ok, ex = self.extract(S, c["lift_m"], c["yaw_deg"], c["dx_m"])
                        ref = next(x for x in json.loads((ROOT / c["record"]).read_text())["stage1"] if x["grasp_index"] == 0 and x["roll"] == "roll_a")["extraction"]["best"]
                        res["controls"]["f042_seed18_path"] = {"feasible": bool(ok), "identical_to_f042_record": bool(ok and all(abs(ex[k] - ref[k]) <= 1e-9 for k in ("slide_m", "final_lift_m", "min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad"))),
                                                               "min_arm_clear_m": ex.get("min_arm_clear_m"), "min_cup_clear_m": ex.get("min_cup_clear_m"), "min_joint_margin_rad": ex.get("min_joint_margin_rad")}
                    if p3best and p3best[0] == name and all(p3best[1][k] == r[k] for k in ("cand", "tilt_deg", "azimuth_deg", "roll")):
                        b3 = p3best[1]["best_compatible"]
                        rc = self.path(S, b3["yaw_deg"], b3["dx_m"], b3["phi_deg"])
                        res["controls"]["phase3_best_coupled_path"] = {"class": rc["class"], "identical_to_phase3_record": bool(rc["class"] == "compatible" and all(abs(rc[k] - b3[k]) <= 1e-9 for k in ("min_arm_clear_m", "min_cup_clear_m", "min_joint_margin_rad"))),
                                                                       "min_arm_clear_m": rc.get("min_arm_clear_m"), "min_cup_clear_m": rc.get("min_cup_clear_m"), "min_joint_margin_rad": rc.get("min_joint_margin_rad")}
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
                assert int(req["seed"]) in P4["seeds"]
                g, res = Pitch(req["seed"], P1["group"]), None
            elif req["op"] == "pitch":
                res = g.pitch_scene()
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
