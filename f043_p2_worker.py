#!/usr/bin/env python3
"""F043 Phase 2: extraction feasibility from the Phase 1 grasps (evaluation-only, uncommitted; NO MOTION, no dynamics).

  python f043_p2_worker.py        JSON-lines protocol: init {seed}, extract, close      (robocasa env, Python 3.11)

Imports the UNCHANGED F043 Phase 1 worker (and through it the F042 E0d and E0c v3 workers). Scratch MjData only; the
registered environment is built and reset, never stepped.

For every grasp that Phase 1 accepted (L3) on the scene -- family A (top-down) and family B (angled) -- the grasp frame is
rebuilt from the Phase 1 record (same candidate generator, same index; the rebuilt grasp site must equal the recorded one),
the F042 path checker E0d.approach re-derives the closed-gripper state, and the UNCHANGED F042 extraction search
E0d.search runs on the registered stage-1 grid for both families:
    lift {0.02, 0.04, 0.06, 0.08} m  x  yaw {0, +-30, +-60, +-90} deg  x  lateral {0, +-0.06, +-0.12} m   (140 paths per grasp)
    lift_off -> reorient (yaw about the vertical through the grip site + lateral) -> slide out -> lift
The cup is carried rigidly with the full grasp transform (tilted grasps included); every IK substep checks IK tolerance,
joint margin >= 0.05 rad, contacts (robot with anything but the gripped cup; cup with anything once lifted) and whole-arm
clearance >= 0.018 m; carried-cup clearance is recorded. A path ends with the cup 0.03 m in front of the counter lip and
0.03 m above max(counter top, drawer front top). For the best path of each grasp the end state is re-checked explicitly
(within the path checker's IK position tolerance, 3 mm).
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
_spec = importlib.util.spec_from_file_location("f043_p1_worker", ROOT / "f043_p1_worker.py")
P1W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P1W)
D, G, P1 = P1W.D, P1W.G, P1W.P1

P2 = {"seeds": [6, 7, 9, 12, 15, 16, 18], "phase1_dir": "traces/f043_p1_v1", "grid": {"lift_m": list(D.E0D["lift_m"]), "yaw_deg": list(D.E0D["yaw_deg"]), "dx_m": list(D.E0D["dx_m"])},
      "extract_margin_m": D.E0D["extract_margin_m"], "clear_above_m": D.E0D["clear_above_m"], "near_clear_m": D.E0D["near_clear_m"], "joint_margin_rad": D.E0D["joint_margin_rad"],
      "rebuild_tol_m": 1e-9, "end_state_tol_m": G.IK_POS_TOL}


class Extract(P1W.Screen):
    def rebuild(self, r, cands):
        c = cands[r["cand"]]
        a = np.array(r["approach_axis"], float)
        f = np.array(c["finger_axis"], float)
        f = f - (f @ a) * a
        x = (1 if r["roll"] == "roll_a" else -1) * f / np.linalg.norm(f)
        pg = np.array([c["xy"][0], c["xy"][1], c["local_top_z"]]) + a * c["depth_m"]
        return pg, np.column_stack([x, np.cross(a, x), a])

    def end_state(self, S, b):
        """Re-run the best path and inspect the final scratch state: is the cup clear of the lip and above the counter?"""
        ok, rec = self.extract(S, b["lift_m"], b["yaw_deg"], b["dx_m"])
        dd = self.dd
        V = self.verts(dd)
        zc = max(self.geo["counter"]["top_z"], self.op["front_panel_top_z"]) + P2["clear_above_m"]
        oc, opair = self.obj_clear(dd)
        return {"reproduced": bool(ok), "cup_max_y": float(V[:, 1].max()), "lip_y": self.op["counter_lip_y"], "cup_in_front_of_lip_m": float(self.op["counter_lip_y"] - V[:, 1].max()),
                "cup_lowest_z": float(V[:, 2].min()), "cup_above_counter_m": float(V[:, 2].min() - self.geo["counter"]["top_z"]), "cup_above_front_panel_m": float(V[:, 2].min() - self.op["front_panel_top_z"]),
                "cup_clear_of_lip": bool(V[:, 1].max() <= self.op["counter_lip_y"] - P2["extract_margin_m"] + P2["end_state_tol_m"]), "cup_above_counter_and_drawer": bool(V[:, 2].min() >= zc - P2["end_state_tol_m"]),
                "cup_contact": self.bad_contact(dd, True, True), "cup_clear_m": oc, "cup_pair": opair, "hand_xyz": [float(v) for v in dd.site_xpos[self.site]]}

    def run_family(self, name, recs, cands):
        out = []
        for r in recs:
            pg, Rg = self.rebuild(r, cands)
            same = bool(np.allclose(pg, r["grasp_site"], atol=P2["rebuild_tol_m"]))
            ap = self.approach(pg, Rg)
            S = ap.pop("_state", None)
            g = {"family": name, "cand": r["cand"], "tilt_deg": r["tilt_deg"], "azimuth_deg": r["azimuth_deg"], "roll": r["roll"], "xy": r["xy"], "depth_m": r["depth_m"], "axis": r["axis"],
                 "grasp_site": r["grasp_site"], "approach_axis": r["approach_axis"], "rebuilt_equals_phase1": same, "L3_reproduced": bool(S is not None and ap["L3"]),
                 "retention_plausible": ap.get("retention_plausible"), "closing_asymmetry_m": ap.get("closing_asymmetry_m"),
                 "approach_min_arm_clear_m": (ap.get("approach_stats") or {}).get("min_arm_clear_m"), "approach_min_joint_margin_rad": (ap.get("approach_stats") or {}).get("min_joint_margin_rad")}
            if S is not None and same:
                s = self.search(S, P2["grid"]["lift_m"], P2["grid"]["yaw_deg"], P2["grid"]["dx_m"])
                g.update({"paths_tested": s["paths_tested"], "solutions": s["solutions"], "best": s["best"], "fail_counts": s["fail_counts"], "nearest_clearance_miss": s["nearest_clearance_miss"],
                          "all_solutions": s["all_solutions"], "complete": bool(s["solutions"] and ap.get("retention_plausible"))})
                if s["best"]:
                    g["best_end_state"] = self.end_state(S, s["best"])
            else:
                g.update({"paths_tested": 0, "solutions": 0, "best": None, "fail_counts": {}, "nearest_clearance_miss": None, "all_solutions": [], "complete": False})
            out.append(g)
        return out

    def extract_scene(self):
        t0 = time.time()
        self.prep()
        p1 = json.loads((ROOT / P2["phase1_dir"] / f"seed_{self.seed}.json").read_text())
        ca, _ = self.candidates(self.geo2, self.tg)
        gb = json.loads(json.dumps(self.geo2, default=float))
        gb["counter"]["front_y"] = 1e9
        cb, _ = self.candidates(gb, self.tg)
        ca, cb = P1W._sub(ca, P1["max_grasp_points"]["A"]), P1W._sub(cb, P1["max_grasp_points"]["B"])
        res = {"seed": self.seed, "model": self.geo["object"]["model"], "drawer": self.geo["drawer"]["fixture"], "opening": self.op,
               "cup": {k: self.tg[k] for k in ("length_m", "width_m", "height_m", "y_min", "y_max")}, "constants": P2, "families": {}}
        for name, cands in (("A", ca), ("B", cb)):
            recs = [r for r in p1[name]["records"] if r["L3"]]
            res["families"][name] = {"phase1_accepted_grasps": len(recs), "grasps": self.run_family(name, recs, cands)}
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
                assert int(req["seed"]) in P2["seeds"], "Phase 2 is registered for seeds 6, 7, 9, 12, 15, 16, 18"
                g, res = Extract(req["seed"], P1["group"]), None
            elif req["op"] == "extract":
                res = g.extract_scene()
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
