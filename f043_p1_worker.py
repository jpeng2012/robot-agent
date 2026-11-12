#!/usr/bin/env python3
"""F043 Phase 1: one additional gripper approach family, geometric L1-L3 screen (evaluation-only, uncommitted; NO MOTION).

  python f043_p1_worker.py        JSON-lines protocol: init {seed}, screen, close      (robocasa env, Python 3.11)

Imports the UNCHANGED F042 E0d worker (and through it the E0c v3 worker). Scratch MjData only: the registered environment
is built and reset, never stepped. No extraction search, no dynamic simulation.

Both families are evaluated by the same unchanged F042 checker, E0d.approach(pg, Rg), which follows the whole approach path
(lateral -> transit -> pre-grasp -> descend along the approach axis) by IK continuation and checks every substep:
  L1  pre-grasp reached: IK tolerance, joint margin >= 0.05 rad, no contact, whole-arm clearance >= 0.03 m
  L2  open gripper at the grasp pose: no contact with anything (cup included), whole-arm clearance >= 0.018 m along the
      descent, fingertips >= 0.02 m above the drawer floor
  L3  closing sweep: both pads reach the cup, no gripper contact with any non-target geom, clearance >= 0.018 m
plus one rule added here for BOTH families: at closure no gripper geom other than the fingers (i.e. the hand body / palm) may touch the cup.

Family A (baseline, F042): top-down approach; grasp points from GateE0c.candidates (ray prefilters incl. "under counter").
Family B (new, angled): approach axis a = Rz(az) (0, sin(tilt), -cos(tilt)) -- the fingers point down and in under the counter
  overhang (+y) while the hand body stays over the drawer opening; grasp points from the same generator with ONLY the
  "under counter" prefilter removed; grasp site = local top + a * depth; finger axis = the candidate's closing axis projected
  perpendicular to a (skipped if its norm < 0.5); both wrist rolls.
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
_spec = importlib.util.spec_from_file_location("f042_e0d_worker", ROOT / "f042_e0d_worker.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)
G = D.G

P1 = {"group": "measuring_cup", "tilt_deg": [15, 30, 45], "azimuth_deg": [0, 25, -25], "max_grasp_points": {"A": G.E0C["max_candidates_stage_a"], "B": 120},
      "grasp_depths_m": list(G.E0C["grasp_depths_m"]), "min_projected_finger_axis": 0.5,
      "thresholds": {"free_clear_m": D.E0D["free_clear_m"], "near_clear_m": D.E0D["near_clear_m"], "joint_margin_rad": D.E0D["joint_margin_rad"], "fingertip_floor_m": D.E0D["fingertip_floor_m"],
                     "retention_alignment": D.E0D["retention_alignment"], "retention_asymmetry_m": D.E0D["retention_asymmetry_m"]}}
Z = D.Z


def _sub(cands, n):
    if len(cands) <= n:
        return cands
    cands = sorted(cands, key=lambda c: (c["xy"][1], c["axis"], c["depth_m"]))
    idx = np.unique(np.linspace(0, len(cands) - 1, n).round().astype(int))
    return [cands[i] for i in idx]


class Screen(D.E0d):
    def evaluate(self, c, a, roll_sign, meta):
        import mujoco
        f = np.array(c["finger_axis"], float)
        f = f - (f @ a) * a
        if np.linalg.norm(f) < P1["min_projected_finger_axis"]:
            return None
        x = roll_sign * f / np.linalg.norm(f)
        top = np.array([c["xy"][0], c["xy"][1], c["local_top_z"]])
        pg = top + a * c["depth_m"]
        Rg = np.column_stack([x, np.cross(a, x), a])
        ap = self.approach(pg, Rg)
        S = ap.pop("_state", None)
        rec = {**meta, "xy": c["xy"], "axis": c["axis"], "depth_m": c["depth_m"], "under_counter": bool(c["xy"][1] >= self.op["counter_lip_y"]),
               "grasp_site": [float(v) for v in pg], "approach_axis": [float(v) for v in a], "L1": ap["L1"], "L2": ap["L2"], "L3": ap["L3"], "fail": ap.get("fail"),
               "fingertip_above_floor_m": ap.get("fingertip_above_floor_m"), "retention_plausible": ap.get("retention_plausible"), "closing_asymmetry_m": ap.get("closing_asymmetry_m"),
               "pad_normal_alignment": ap.get("pad_normal_alignment"), "closure_gap_m": ap.get("closure_gap_m")}
        if S is not None:
            dd = self.dd
            dd.qpos[:] = S["q"]
            mujoco.mj_forward(self.m, dd)
            nonpad = set()
            for ct in dd.contact[: dd.ncon]:
                g1, g2 = int(ct.geom1), int(ct.geom2)
                for u, v in ((g1, g2), (g2, g1)):
                    if u in self.grip_g and v in self.tgt and "finger" not in self.gname(u):
                        nonpad.add(self.gname(u))
            st = S["st"]
            rec.update({"hand_cup_contact_at_closure": sorted(nonpad), "path_min_arm_clear_m": st["min_arm_clear_m"], "path_arm_pair": st["arm_pair"], "path_min_joint_margin_rad": st["min_joint_margin_rad"]})
            dd.qpos[self.fq[0]], dd.qpos[self.fq[1]] = G.FINGER_OPEN, -G.FINGER_OPEN       # open gripper at the grasp pose: clearance by part
            mujoco.mj_forward(self.m, dd)
            fing = [g for g in self.grip_g if "finger" in self.gname(g) and g in self.armcol]
            wrist = [g for g in self.armcol if (g in self.grip_g and g not in fing) or "link7" in self.gname(g) or "link6" in self.gname(g)]
            fc, wc = self._mind(dd, fing, self.env_nt), self._mind(dd, wrist, self.env_nt)
            rec.update({"finger_clear_m": fc[0], "finger_pair": fc[1], "wrist_clear_m": wc[0], "wrist_pair": wc[1], "q_grasp": [float(v) for v in S["q"][self.qadr]]})
            if nonpad:
                rec["L3"] = False
                rec["fail"] = {"segment": "close", "reason": "hand_body_contact_with_cup", "detail": sorted(nonpad)}
        return rec

    def family(self, name, cands):
        recs = []
        for ci, c in enumerate(cands):
            if name == "A":
                for rs, rn in ((1, "roll_a"), (-1, "roll_b")):
                    r = self.evaluate(c, Z.copy(), rs, {"family": "A", "cand": ci, "tilt_deg": 0, "azimuth_deg": 0, "roll": rn})
                    if r:
                        recs.append(r)
            else:
                for th in P1["tilt_deg"]:
                    for az in P1["azimuth_deg"]:
                        a = D.rz(az) @ np.array([0.0, np.sin(np.radians(th)), -np.cos(np.radians(th))])
                        for rs, rn in ((1, "roll_a"), (-1, "roll_b")):
                            r = self.evaluate(c, a, rs, {"family": "B", "cand": ci, "tilt_deg": th, "azimuth_deg": az, "roll": rn})
                            if r:
                                recs.append(r)
        ok = [r for r in recs if r["L3"]]
        best = max(ok, key=lambda r: (bool(r["retention_plausible"]), r["path_min_arm_clear_m"], r["path_min_joint_margin_rad"])) if ok else None
        level = 3 if ok else 2 if any(r["L2"] for r in recs) else 1 if any(r["L1"] for r in recs) else 0
        at = [r for r in recs if (r["L3"], r["L2"], r["L1"]) == (False, level >= 2, level >= 1) and r["fail"]]
        fails, near = {}, None
        for r in at:
            k = f"{r['fail']['segment']}:{r['fail']['reason']}"
            fails[k] = fails.get(k, 0) + 1
            dt = r["fail"].get("detail")
            if r["fail"]["reason"] == "arm_clearance" and (near is None or dt["m"] > near["m"]):
                near = {"m": dt["m"], "required": dt["required"], "pair": dt["pair"], "segment": r["fail"]["segment"], "tilt_deg": r["tilt_deg"], "azimuth_deg": r["azimuth_deg"], "under_counter": r["under_counter"]}
        return {"family": name, "grasp_points": len(cands), "grasp_points_under_counter": sum(c["xy"][1] >= self.op["counter_lip_y"] for c in cands), "evaluations": len(recs),
                "L1": any(r["L1"] for r in recs), "L2": any(r["L2"] for r in recs), "L3": bool(ok), "n_L1": sum(r["L1"] for r in recs), "n_L2": sum(r["L2"] for r in recs), "n_L3": len(ok),
                "n_L3_retention_plausible": sum(bool(r["retention_plausible"]) for r in ok), "n_L3_under_counter": sum(r["under_counter"] for r in ok), "best": best,
                "furthest_level": level, "first_failed_constraint": dict(sorted(fails.items(), key=lambda kv: -kv[1])), "nearest_clearance_miss": near, "records": recs}

    def screen(self):
        t0 = time.time()
        self.prep()
        ca, why_a = self.candidates(self.geo2, self.tg)
        gb = json.loads(json.dumps(self.geo2, default=float))
        gb["counter"]["front_y"] = 1e9                       # family B: the "under counter" prefilter is the only one removed
        cb, why_b = self.candidates(gb, self.tg)
        A = self.family("A", _sub(ca, P1["max_grasp_points"]["A"]))
        tA = time.time() - t0
        Bf = self.family("B", _sub(cb, P1["max_grasp_points"]["B"]))
        tg = self.tg
        return {"seed": self.seed, "model": self.geo["object"]["model"], "drawer": self.geo["drawer"]["fixture"], "base": self.geo["base"]["pos"], "opening": self.op,
                "cup": {k: tg[k] for k in ("length_m", "width_m", "height_m", "exposed_vertex_share", "y_min", "y_max", "top_z", "bottom_z")}, "cup_under_counter_m": max(0.0, tg["y_max"] - self.op["counter_lip_y"]),
                "prefilter": {"A": {"passed": len(ca), "rejections": why_a}, "B": {"passed": len(cb), "rejections": why_b}}, "A": A, "B": Bf,
                "union": {"L1": A["L1"] or Bf["L1"], "L2": A["L2"] or Bf["L2"], "L3": A["L3"] or Bf["L3"]}, "constants": P1, "info": self.info(),
                "wall_s": {"A": round(tA, 1), "total": round(time.time() - t0, 1)}, "env_timestep": int(self.env.timestep)}


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "init":
                g, res = Screen(req["seed"], P1["group"]), None
            elif req["op"] == "screen":
                res = g.screen()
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
