#!/usr/bin/env python3
"""F043 Phase 0: measuring-cup generalisation audit (evaluation-only, uncommitted; scratch only, NO registered episode).

  python f043_p0_worker.py        JSON-lines protocol: init {seed}, scene, close      (robocasa env, Python 3.11)

Imports the UNCHANGED F042 E2 worker (and through it every F042 worker). The registered environment of each seed is built
and reset, never stepped; there is no run operation. One frozen, automatic pipeline for every scene (no per-scene tuning):

 A. Geometric screening with the F042 planner as committed:
      GateE0c.e0c()  mesh-based levels L1 (reachable pre-grasp), L2 (collision-free gripper placement), L3 (two-pad closure)
      E0d.e0d()      extraction search on the registered E0d grid (grasp point x roll x lift x yaw x lateral; tilted
                     grasps only if the top-down search finds nothing)
 B. Candidate selection (automatic): every grasp/roll record with a complete L1-L4 solution, ranked by
      (min(arm clearance, carried-cup clearance), joint margin) of its best path, descending; ties: top-down before
      tilted, lower grasp index, roll_a. For seed 18 this reproduces the F042 choice.
 C. Executor parameters (automatic):
      grasp index / roll / lift / yaw / lateral  <- the selected record's best path
      placement shift dy  <- smallest multiple of 5 mm that puts the cup's predicted footprint >= 2 cm behind the counter
                             lip (the F042 rule; 0.195 m on seed 18); allowed range [0.05, 0.30] m
      target counter-top geom  <- the counter geom at counter-top height under the cup's predicted centroid
    Everything else is the F042 E2 executor unchanged: descent transition z = 0.92 m, two-speed final lift, 8-step carry
    settle, release / clear / withdraw profile, all monitors, thresholds, checkpoints and stop handling.
 D. Scratch dynamic validation: the full task, closed loop, on the F042 scratch simulation (OSC + gripper), for at most
    MAX_DYNAMIC candidates per scene in rank order, stopping at the first native success.
 A tilted grasp cannot be executed by the F042 executor (top-down only): it is recorded as an executor blocker, not replaced.
"""
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f042_e2_worker", ROOT / "f042_e2_worker.py")
X = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X)
P0, EW, DW, C, B, M, G, E1, E2, E2F = X.P0, X.EW, X.DW, X.C, X.B, X.M, X.G, X.E1, X.E2, X.E2F
D = M.D

F43 = {"group": "measuring_cup", "max_dynamic_candidates": 3, "dy_step_m": 0.005, "dy_min_m": 0.05, "dy_max_m": 0.30, "lip_margin_m": E2["lip_margin_full_m"],
       "horizons": [750, 1050], "placement_clear_m": C.E1C["cup_clear_stop_m"], "near_miss_m": 0.001,
       "fixed": {"descent_transition_z": EW.E1E["descent_transition_z"], "carry_settle_steps": E2F["carry_settle_steps"], "withdraw": E2["withdraw"], "clear_dz_m": E2["clear_dz_m"],
                 "drop_m": E2["drop_m"], "release_steps": E2["release_steps"], "settle_steps": E2["settle_steps"], "fast_cap_m": E2["fast_cap_m"], "slow_cap_m": E2["slow_cap_m"]},
       "e0d_grid": {k: D.E0D[k] for k in ("lift_m", "yaw_deg", "dx_m", "tilt_deg", "stage2_yaw_deg", "stage2_dx_m", "stage2_max_grasp_points")}}
PLACE = X.PLACE


def _brief(r):
    a, e = r["approach"], r.get("extraction") or {}
    return {"grasp_index": r["grasp_index"], "roll": r["roll"], "tilt_deg": r["tilt_deg"], "xy": r["xy"], "grasp_site_z": r["grasp_site_z"], "complete_L1_L4": r["complete_L1_L4"],
            "L1": a.get("L1"), "L2": a.get("L2"), "L3": a.get("L3"), "retention_plausible": a.get("retention_plausible"), "approach_fail": a.get("fail"),
            "approach_min_arm_clear_m": (a.get("approach_stats") or {}).get("min_arm_clear_m"), "approach_min_joint_margin_rad": (a.get("approach_stats") or {}).get("min_joint_margin_rad"),
            "paths_tested": e.get("paths_tested", 0), "solutions": e.get("solutions", 0), "best": e.get("best"), "fail_counts": e.get("fail_counts"),
            "nearest_clearance_miss": e.get("nearest_clearance_miss")}


class F43scene(X.E2full):
    def placement_rule(self, cup_min_y, centroid_xy):
        """dy from the lip rule and the counter-top geom under the placed cup; (dy, geom name, reason if none)."""
        m, d = self.m, self.d
        need = self.op["counter_lip_y"] + F43["lip_margin_m"] - cup_min_y
        dy = math.ceil(round(need / F43["dy_step_m"], 6)) * F43["dy_step_m"]
        if not (F43["dy_min_m"] <= dy <= F43["dy_max_m"]):
            return dy, None, f"placement shift {dy:.3f} m outside [{F43['dy_min_m']}, {F43['dy_max_m']}]"
        top = self.geo["counter"]["top_z"]
        c = np.array(centroid_xy) + np.array([0.0, dy])
        for g in sorted(self.counter_g):
            p, ext = d.geom_xpos[g], np.abs(d.geom_xmat[g].reshape(3, 3)) @ m.geom_size[g]
            if abs(p[2] + ext[2] - top) < 0.005 and abs(c[0] - p[0]) <= ext[0] and abs(c[1] - p[1]) <= ext[1]:
                return dy, self.gname(g), None
        return dy, None, "no counter-top geom under the placed cup"

    def placement_availability(self):
        """Geometry only (all scenes): the cup, as it rests, translated onto the counter by the dy rule; clearance of the
        cup to everything except the target counter top."""
        import mujoco
        V = self.verts()
        dy, geom, why = self.placement_rule(float(V[:, 1].min()), V[:, :2].mean(0))
        out = {"dy_rule_m": dy, "target_counter_geom": geom, "reason": why, "available": False, "cup_clear_other_m": None, "pair": None}
        if geom is None:
            return out
        dd = mujoco.MjData(self.m)
        dd.qpos[:] = self.d.qpos
        dd.qpos[self.ojq + 1] += dy
        dd.qpos[self.ojq + 2] += self.geo["counter"]["top_z"] - float(V[:, 2].min()) + E2["drop_m"]
        mujoco.mj_forward(self.m, dd)
        tg = [g for g in self.counter_g if self.gname(g) == geom]
        others = np.array([g for g in self.env_nt if g not in tg] + list(self.staticcol))
        cl, pair = self._mind(dd, self.tgt, others)
        out.update({"cup_clear_other_m": cl, "pair": pair, "available": bool(cl >= F43["placement_clear_m"])})
        return out

    def dynamic(self, cand):
        """Full task, closed loop, scratch dynamic simulation, for one selected candidate. Returns (summary, trace)."""
        best = cand["best"]
        E1["grasp_index"], E1["roll"], E1["lift_m"], E1["yaw_deg"], E1["dx_m"] = cand["grasp_index"], cand["roll"], best["lift_m"], best["yaw_deg"], best["dx_m"]
        out = {"candidate": {k: cand[k] for k in ("grasp_index", "roll", "tilt_deg")} | {k: best[k] for k in ("lift_m", "yaw_deg", "dx_m", "slide_m", "final_lift_m")}, "stage": None}
        P = self.plan()
        ok = bool(P.get("extract_ok") and "segs" in P and np.allclose(P["pg"], [*cand["xy"], cand["grasp_site_z"]], atol=1e-6))
        out["plan_reproduces_search"] = ok
        if not ok:
            out.update({"stage": "plan", "completed": False, "stop": {"reason": "the executor plan does not reproduce the search record", "phase": None, "k": None}})
            return out, None
        p4, R2 = P["segs"]["lift"]
        V4 = p4 + P["S"]["Vs"] @ R2.T
        dy, geom, why = self.placement_rule(float(V4[:, 1].min()), V4[:, :2].mean(0))
        out["placement_rule"] = {"dy_m": dy, "target_counter_geom": geom, "reason": why, "predicted_cup_min_y": float(V4[:, 1].min())}
        if geom is None:
            out.update({"stage": "placement_rule", "completed": False, "stop": {"reason": why, "phase": None, "k": None}})
            return out, None
        E2F["dy_m"], E2F["target_counter_geom"] = dy, geom
        X.set_horizon(E2F["horizon_steps"])
        self.setup()
        self.dynfull = P0.DynG(self)
        try:
            r = self.sequence_full(True)
        finally:
            self.dynfull = None
        tr, ps = r["trace"], r["phase_stats"]
        pl = [t for t in tr if t["phase"] in PLACE]
        near = [t for t in tr if t["phase"] not in M.FREE and t["phase"] != EW.HOLD]
        car = [t for t in tr if t["phase"] in ("cp_lift", "reorient", "cp_yaw", "slide", "cp_slide", "lift", "lift_fast", "cp_extraction", "carry", "carry_settle")]
        first = next((t["t_env"] for t in pl if t.get("native_reimpl", {}).get("success")), None)
        stop = None if r["stop"] is None else {k: r["stop"][k] for k in ("reason", "phase", "k", "t_env")}
        gcp = next((c for c in r["checkpoints"] if c["checkpoint"] == "grasp"), None)
        out.update({"stage": "dynamic", "completed": r["completed"], "stop": stop,
                    "hold": None if r["hold"] is None else {k: r["hold"].get(k) for k in ("class", "invoked", "steps", "stabilised", "terminated", "max_disp_m", "final_disp_m")},
                    "steps": r["steps"], "extraction_steps": r["extraction_steps"], "extraction_success": r["extraction_success"],
                    "checkpoints": {c["checkpoint"]: c["passed"] for c in r["checkpoints"]}, "failed_checkpoint_criteria": {c["checkpoint"]: [k for k, v in c["criteria"].items() if not v] for c in r["checkpoints"] if not c["passed"]},
                    "phase_steps": r["phase_steps"], "native_first_true_step": first, "native_all_verification_steps": r["native_reimpl_all_settle_steps"], "native_final": r["native_reimpl_final"]["success"],
                    "min_arm_clear_m": min((t["arm_clear_m"] for t in near), default=None), "min_arm_clear_phase": min(near, key=lambda t: t["arm_clear_m"])["phase"] if near else None,
                    "min_carried_cup_clear_m": min((t["cup_clear_m"] for t in car), default=None), "min_joint_margin_rad": min((min(t["joint_margins"]) for t in tr), default=None),
                    "max_te_mm": max((s["max_te_m"] for s in ps.values()), default=0) * 1e3, "max_rot_err_rad": max((s["max_rot_err_rad"] for s in ps.values()), default=None),
                    "grasp": None if gcp is None else {"passed": gcp["passed"], "pads": gcp["observed"]["pads"], "finger_gap_m": gcp["observed"]["finger_gap_m"], "cup_shift_m": gcp["observed"]["cup_shift_m"]},
                    "max_grasp_drift_m": max((t["grasp_drift_m"] for t in car if t["grasp_drift_m"] is not None), default=None), "pads_lost_steps_while_carried": sum(len(t["pads"]) < 2 for t in car),
                    "release": None if not r["placement"] else r["placement"]["release"],
                    "cup_moved_after_place_m": pl[-1].get("cup_moved_since_place_m") if pl else None, "cup_tilt_after_place_rad": pl[-1].get("cup_tilt_since_place_rad") if pl else None})
        for hz in F43["horizons"]:
            out[f"native_success_within_{hz}"] = bool(first is not None and first <= hz and (stop is None or stop["t_env"] > first))
            out[f"verified_completion_within_{hz}"] = bool(r["completed"] and r["native_reimpl_all_settle_steps"] and r["steps"] <= hz)
        return out, tr

    def scene(self):
        t0 = time.time()
        a = self.e0c()
        sa = a["stage_a"]
        l3 = sorted([c for c in sa if c["L3_closure"]], key=lambda c: (c["retention_plausible"], min(c["clear_env_m"] or 9, c["finger_to_floor_m"] or 9)), reverse=True)
        tg, op = a["tight"], a["opening"]
        screen = {"model": a["geometry"]["object"]["model"], "drawer": a["geometry"]["drawer"]["fixture"], "drawer_fraction": a["geometry"]["drawer"]["fraction_robocasa"],
                  "base": a["geometry"]["base"]["pos"], "levels": a["levels"], "reason_counts": a["reason_counts"], "n_candidates_stage_a": a["n_candidates_stage_a"], "n_L3_grasps": len(l3),
                  "cup": {k: tg[k] for k in ("length_m", "width_m", "height_m", "height_above_drawer_floor_m", "exposed_vertex_share", "y_min", "y_max", "mass_kg", "fits_opening_along_y")},
                  "cup_y_extent_m": tg["y_max"] - tg["y_min"], "opening": op, "cup_behind_lip_m": max(0.0, tg["y_max"] - op["counter_lip_y"]),
                  "best_L3_grasp": None if not l3 else {k: l3[0].get(k) for k in ("xy", "axis", "depth_m", "ray_width_m", "local_top_z", "fingertip_above_bottom_m", "to_counter_edge_m",
                                                                                 "joint_margin_rad", "clear_env_m", "finger_to_floor_m", "retention_plausible")},
                  "pre_grasp": {k: {kk: v.get(kk) for kk in ("ok", "min_joint_margin_rad", "min_clear_m")} for k, v in (a["pre_grasp"] or {}).items()}}
        s = self.e0d()
        recs = [_brief(r) | {"stage": 1} for r in s["stage1"]] + [_brief(r) | {"stage": 2} for r in s["stage2"]]
        search = {"stage1_solution": s["stage1_solution"], "stage2_solution": s["stage2_solution"], "complete_solution_exists": s["complete_solution_exists"],
                  "records": recs, "grasp_roll_records": len(recs), "paths_tested": sum(r["paths_tested"] for r in recs), "solutions": sum(r["solutions"] for r in recs)}
        screen["placement_availability"] = self.placement_availability()
        ranked = sorted([r for r in recs if r["complete_L1_L4"]],
                        key=lambda r: (-min(r["best"]["min_arm_clear_m"], r["best"]["min_cup_clear_m"]), -r["best"]["min_joint_margin_rad"], r["stage"], r["grasp_index"], r["roll"]))
        dyn, traces = [], {}
        for i, c in enumerate(ranked):
            if len([x for x in dyn if x["stage"] != "executor_blocker"]) >= F43["max_dynamic_candidates"]:
                break
            if c["tilt_deg"]:
                dyn.append({"candidate": {k: c[k] for k in ("grasp_index", "roll", "tilt_deg")}, "stage": "executor_blocker", "completed": False,
                            "stop": {"reason": "tilted grasp: the F042 executor plans top-down grasps only", "phase": None, "k": None}})
                continue
            try:
                r, tr = self.dynamic(c)
            except Exception:
                r, tr = {"candidate": {k: c[k] for k in ("grasp_index", "roll", "tilt_deg")}, "stage": "error", "completed": False, "error": traceback.format_exc(),
                         "stop": {"reason": "pipeline error", "phase": None, "k": None}}, None
            r["rank"] = i
            dyn.append(r)
            if tr is not None:
                traces[str(i)] = tr
            if r.get("native_success_within_1050"):
                break
        return {"seed": self.seed, "screen": screen, "search": search, "ranked_candidates": len(ranked), "dynamic": dyn, "constants": F43,
                "e0c_levels_full": a["levels"], "info": self.info(), "wall_s": round(time.time() - t0, 1), "env_timestep": int(self.env.timestep)}, traces


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "init":
                g, res = F43scene(req["seed"], F43["group"]), None
            elif req["op"] == "scene":
                res, traces = g.scene()
                if req.get("trace_path"):
                    Path(req["trace_path"]).write_text(json.dumps(traces, default=float))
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
