#!/usr/bin/env python3
"""F043 Phase 6: lift-off completion and clearance gate (evaluation-only, uncommitted; scratch only, NO registered episode).

  python f043_p6_worker.py        JSON-lines protocol: init {seed}, trial {candidate, stage, faults}, close    (robocasa env, Python 3.11)

Imports the UNCHANGED F043 Phase 5 worker (and through it the F042 executor / scratch dynamics and the Phase 4 path
constructors). Same frozen Phase 5 candidates, paths, speeds, thresholds and monitors. The only change is what happens between
the lift_off segment and the lift checkpoint:

  lift_off_settle   the hand keeps servoing to the ORIGINAL lift-off waypoint (same 0.8 gain / 4 mm cap as every hold).
                    Monitors of the lift-off phase stay active (contacts, arm clearance, joint margin, retention, both pads,
                    tracking). As in F042, the carried-cup clearance monitor is not yet armed during lift-off.
  completion guard  lift-off is complete only when, for GUARD_STEPS consecutive policy steps, the hand is within POS_TOL of
                    the waypoint AND the measured carried-cup clearance (cup to everything but the gripper) is >= GATE.
                    Not satisfied within BUDGET steps -> soft stop (monitored latched hold); no later phase is entered.
  After the guard the F042 sequence continues unchanged (lift checkpoint hold with the 1.8 cm carried-cup monitor armed, ...).

Stage A (measurement): approach, grasp, lift_off, then the settle phase for the full BUDGET without advancing; the guard is
evaluated on the recorded series. Stage B: the registered path with the guard as the lift-off completion condition.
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
_spec = importlib.util.spec_from_file_location("f043_p5_worker", ROOT / "f043_p5_worker.py")
P5W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P5W)
X, M, C, G, E1, EW, D, P5 = P5W.X, P5W.M, P5W.C, P5W.G, P5W.E1, P5W.EW, P5W.D, P5W.P5
axis_angle = G.axis_angle

P6 = {"monitor_m": P5["cup_monitor_m"], "gate_margin_m": 0.001, "gate_m": P5["cup_monitor_m"] + 0.001, "pos_tol_m": 0.0015, "guard_steps": 5, "budget_steps": 60,
      "stage_a_pass": {"guard_first_satisfied_within_budget": True, "clearance_stays_at_or_above_gate_until_budget_end": True, "no_monitor_stop": True,
                       "cup_motion_in_hand_below_slip_event": P5["slip_event"], "both_pads": True}}
SETTLE = "lift_off_settle"
M.GRIP_OK, M.RETAIN, M.PADS = M.GRIP_OK + (SETTLE,), M.RETAIN + (SETTLE,), M.PADS + (SETTLE,)


class Trial6(P5W.Trial):
    stage = "B"

    def lift_settle(self, p, R, grip):
        d, run = self.x, 0
        for i in range(P6["budget_steps"]):
            dv = 0.8 * (p - self.eef(d))
            if np.linalg.norm(dv) > E1["near_max_step_m"]:
                dv = dv / np.linalg.norm(dv) * E1["near_max_step_m"]
            r = self.step(dv, np.clip(0.5 * axis_angle(R @ self.eef_R(d).T), -E1["near_max_rot_rad"], E1["near_max_rot_rad"]), grip, SETTLE, p, R, (p, p), R)
            good = r["pos_err_m"] <= P6["pos_tol_m"] and r["cup_clear_m"] >= P6["gate_m"]
            run = run + 1 if good else 0
            r["guard_run"] = run
            if self.stage == "B" and run >= P6["guard_steps"]:
                self.phases.append({"phase": SETTLE, "steps": i + 1, "converged": True})
                return
        self.phases.append({"phase": SETTLE, "steps": P6["budget_steps"], "converged": self.stage == "A"})
        if self.stage == "A":
            return
        last = self.trace[-1]
        raise M.Stop(f"lift-off completion guard not satisfied within {P6['budget_steps']} steps (position error {last['pos_err_m']:.4f} m, carried-cup clearance {last['cup_clear_m']:.4f} m)")

    def extraction_new(self):
        P, d, b = self.P, self.x, self.obj_bid["obj"]
        grip = -1.0
        pg, Rg = P["segs"]["descend"]
        for name in M.FREE + ("descend",):
            self.track(name, *P["segs"][name], grip)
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
                if self.stage == "A":
                    return
            self.hold("cp_" + cp, p, R, grip, E1["checkpoint_hold_steps"])
            self.checkpoint(cp, p, R)
            if cp == "withdraw":
                ymax = float(self.verts(d)[:, 1].max())
                ok = ymax <= self.op["counter_lip_y"] - D.E0D["extract_margin_m"] + P5["end_tol_m"]
                self.cps[-1]["criteria"]["cup_in_front_of_counter_lip"] = bool(ok)
                self.cps[-1]["passed"] = bool(self.cps[-1]["passed"] and ok)
                if not ok:
                    raise M.Stop("checkpoint withdraw failed: ['cup_in_front_of_counter_lip']")

    def trial6(self, c, stage, faults):
        self.stage, self.faults = stage, tuple(tuple(f) for f in faults)
        assert c["kind"] != "f042"
        res, tr = self.trial(c)
        self.faults = ()
        res["stage"], res["faults"], res["phase6_constants"] = stage, [list(f) for f in faults], P6
        if tr is None:
            return res, tr
        floor = self.geo["drawer"]["interior_bottom_z"]
        st = [t for t in tr if t["phase"] == SETTLE]
        lo = [t for t in tr if t["phase"] == "lift_off"]
        kin = res["preflight"]["kinematic"].get("min_cup_clear_m")
        if st:
            cl = [t["cup_clear_m"] for t in st]
            first = next((i + 1 for i, t in enumerate(st) if t.get("guard_run", 0) >= P6["guard_steps"]), None)
            after = cl[first - 1:] if first else []
            ev = P5["slip_event"]
            s = {"steps": len(st), "lift_off_track_steps": len(lo), "pos_err_at_lift_off_end_mm": (lo[-1]["pos_err_m"] * 1e3) if lo else None,
                 "commanded_cup_clear_m": kin, "cup_clear_first_m": cl[0], "cup_clear_max_m": max(cl), "step_of_max": int(np.argmax(cl)) + 1, "cup_clear_final_m": cl[-1],
                 "commanded_minus_measured_final_mm": None if kin is None else (kin - cl[-1]) * 1e3, "commanded_minus_measured_best_mm": None if kin is None else (kin - max(cl)) * 1e3,
                 "cup_clear_pair_final": st[-1]["cup_pair"], "cup_low_above_floor_final_m": st[-1]["cup_low_z"] - floor, "pos_err_final_mm": st[-1]["pos_err_m"] * 1e3, "pos_err_min_mm": min(t["pos_err_m"] for t in st) * 1e3,
                 "steps_at_or_above_gate": sum(v >= P6["gate_m"] for v in cl), "steps_at_or_above_monitor": sum(v >= P6["monitor_m"] for v in cl),
                 "guard_first_satisfied_step": first, "cup_clear_min_after_guard_m": min(after) if after else None,
                 "clearance_trend_last_20_mm": (cl[-1] - cl[-21]) * 1e3 if len(cl) > 20 else None,
                 "max_grasp_drift_m": max(t["grasp_drift_m"] for t in st), "max_grasp_drift_rad": max(t["grasp_drift_rad"] for t in st), "grasp_drift_final": [st[-1]["grasp_drift_m"], st[-1]["grasp_drift_rad"]],
                 "both_pads_every_step": all(len(t["pads"]) == 2 for t in st), "cup_contacts": sorted({x for t in st for x in t["cup_contacts"]}), "robot_fixture_contacts": sum(bool(t["robot_fixture_contacts"]) for t in st),
                 "min_arm_clear_m": min(t["arm_clear_m"] for t in st), "min_joint_margin_rad": min(min(t["joint_margins"]) for t in st), "max_te_mm": max(t["te_m"] for t in st) * 1e3,
                 "series_every_5": [[t["t_env"], round(t["pos_err_m"] * 1e3, 2), round(t["cup_clear_m"] * 1e3, 2), round((t["cup_low_z"] - floor) * 1e3, 2), round(t["grasp_drift_m"] * 1e3, 2), round(t["grasp_drift_rad"], 4), t.get("guard_run")] for t in st[::5]]}
            stop = res["dynamic"]["stop"]
            if stage == "A":
                s["pass"] = bool(first is not None and after and min(after) >= P6["gate_m"] and stop is None and s["both_pads_every_step"]
                                 and s["max_grasp_drift_m"] <= ev["translation_m"] and s["max_grasp_drift_rad"] <= ev["rotation_rad"])
                s["fail_reasons"] = [k for k, v in {"guard never satisfied within the budget": first is None, "clearance fell below the gate after the guard": bool(after) and min(after) < P6["gate_m"],
                                                    "monitor stop": stop is not None, "pad contact lost": not s["both_pads_every_step"],
                                                    "cup moved in the hand beyond the slip-event level": s["max_grasp_drift_m"] > ev["translation_m"] or s["max_grasp_drift_rad"] > ev["rotation_rad"]}.items() if v]
            res["lift_off_settle"] = s
        if stage == "A":
            res["outcome"] = "stage_a_pass" if res.get("lift_off_settle", {}).get("pass") else "stage_a_fail"
        return res, tr


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "init":
                g, res = Trial6(req["seed"], "measuring_cup"), None
            elif req["op"] == "trial":
                res, tr = g.trial6(req["candidate"], req["stage"], req.get("faults", []))
                if tr is not None and req.get("trace_path"):
                    Path(req["trace_path"]).write_text(json.dumps(tr, default=float))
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
