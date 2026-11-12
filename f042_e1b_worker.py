#!/usr/bin/env python3
"""F042 E1b: controller-speed and horizon feasibility of the E1a extraction (evaluation-only, uncommitted; NO MOTION).

  python f042_e1b_worker.py        JSON-lines protocol: init {seed}, e1b, close      (robocasa env, Python 3.11)

Imports the UNCHANGED E1a worker (f042_e1a_worker.py) and subclasses E1a. This worker cannot move the robot: it has no
`run` operation and its sequence() refuses anything but a dry-run (scratch MjData; env.step is never called).

Two changes relative to the E1a preflight, nothing else (same candidate, waypoints, monitors, thresholds, checkpoints):
  1. Measured controller response in the dry-run. E1a's dry-run assumed that every commanded delta is reached within one
     policy step. Here the grip site moves by  d_k = a d_{k-1} + b u_k  (rotation: w_k = ar w_{k-1} + br r_k) with the
     coefficients fitted to the E1a physical telemetry (f042_e1b_analysis.py: fitted on the free phases, held out on the
     descent). Joints are still resolved with the controller's mass-weighted pseudo-inverse, with and without posture.
  2. Two-speed segments (variants). The per-step command cap is the free-phase cap (G.MAX_STEP, already used on this
     controller in lateral/transit/pre_grasp) while the hand is outside the slow zone, and the registered 4 mm near cap
     inside it. Steps commanded at the fast cap are logged as "<segment>_fast"; they keep every near-phase stop rule
     (1.8 cm clearance, 0.05 rad joint margin, near tracking thresholds, contact rules).
       A  original E1a executor (model validation against the physical run)
       B  descend: fast until SLOW_ZONE above the grasp, then the original near behaviour
       C  B + final lift: original near behaviour for the first SLOW_ZONE, then fast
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
_spec = importlib.util.spec_from_file_location("f042_e1a_worker", ROOT / "f042_e1a_worker.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
G, E1 = M.G, M.E1
axis_angle = G.axis_angle

E1B = {"e1a_worker_sha256": "6040311b993942591736532aa145fe073bcb325b18a7c8089828f269f0b9e165", "analysis": "traces/f042_e1b_v1/telemetry_analysis.json",
       "fast_step_m": G.MAX_STEP, "slow_zone_m": 0.04, "target_steps": 675, "horizon_steps": E1["horizon_steps"],
       "variants": {"A": [], "B": ["descend"], "C": ["descend", "lift"]},
       "physical_reference": {"lateral": 99, "transit": 30, "pre_grasp": 35, "descend_steps_run": 200, "descend_z_after_200_steps": 0.8118}}
# phase groups for the fast labels (near-phase rules stay in force; see M.E1a.check)
M.REST_OK = M.REST_OK + ("descend_fast",)
M.GRIP_OK = M.GRIP_OK + ("lift_fast",)
M.RETAIN = M.RETAIN + ("lift_fast",)
M.PADS = M.PADS + ("lift_fast",)


class E1b(M.E1a):
    fast = ()

    def sequence(self, dry, beta=0.0):
        assert dry, "E1b is a no-motion investigation"
        self.md, self.mw = np.zeros(3), np.zeros(3)
        return super().sequence(True, beta)

    def _dry_step(self, dpos, drot, grip):
        c = self.coef
        d = c["a"] * self.md + c["b"] * np.asarray(dpos)
        w = c["ar"] * self.mw + c["br"] * np.asarray(drot)
        e0 = self.x.site_xpos[self.site].copy()
        super()._dry_step(d, w, grip)
        self.md, self.mw = self.x.site_xpos[self.site] - e0, w

    def check(self, r):
        why = super().check(r)
        if why is None and r["phase"] == "descend_fast" and r["cup_shift_m"] > E1["cup_disturb_stop_m"]:
            why = f"cup moved {r['cup_shift_m']:.4f} m before the grasp"
        return why

    def track(self, name, p, R, grip):
        if name not in self.fast:
            return super().track(name, p, R, grip)
        # copy of M.E1a.track for a near segment (no lookahead) with the per-step cap chosen by the slow zone
        d = self.x
        p_start = self.eef(d)
        subs = G.substeps(p_start, self.eef_R(d), p, R)
        i, hist = 0, []
        for n in range(E1["budget"][name]):
            while True:
                ps, Rs, _ = subs[i]
                err, rerr = ps - self.eef(d), axis_angle(Rs @ self.eef_R(d).T)
                if i < len(subs) - 1 and np.linalg.norm(err) < G.TRACK_POS and np.linalg.norm(rerr) < G.TRACK_ROT:
                    i += 1
                    continue
                break
            if i == len(subs) - 1 and np.linalg.norm(err) < G.SERVO_TOL and np.linalg.norm(rerr) < G.ROT_TOL:
                self.phases.append({"phase": name, "steps": n, "converged": True})
                return
            e = self.eef(d)
            is_fast = (np.linalg.norm(p - e) > E1B["slow_zone_m"]) if name == "descend" else (np.linalg.norm(e - p_start) > E1B["slow_zone_m"])
            mstep = E1B["fast_step_m"] if is_fast else E1["near_max_step_m"]
            dv = 0.8 * err
            if np.linalg.norm(dv) > mstep:
                dv = dv / np.linalg.norm(dv) * mstep
            self.step(dv, np.clip(0.5 * rerr, -E1["near_max_rot_rad"], E1["near_max_rot_rad"]), grip, name + "_fast" if is_fast else name, ps, Rs, (p_start, p), Rs)
            hist.append(float(np.linalg.norm(p - self.eef(d))))
            w = E1["stall_window_steps"]
            if len(hist) > w and hist[-1 - w] - hist[-1] < E1["stall_progress_m"] and hist[-1] > G.SERVO_TOL:
                raise M.Stop(f"stall: < {E1['stall_progress_m']} m progress in {w} steps")
        self.phases.append({"phase": name, "steps": E1["budget"][name], "converged": False})
        raise M.Stop(f"{name} did not converge in {E1['budget'][name]} steps")

    def e1b(self):
        t0 = time.time()
        an = json.loads((ROOT / E1B["analysis"]).read_text())
        self.coef = {"a": an["position"]["a"], "b": an["position"]["b"], "ar": an["rotation"]["a"], "br": an["rotation"]["b"]}
        res = {"seed": self.seed, "constants": E1B, "response_model": self.coef, "analysis_sha256": M._sha(ROOT / E1B["analysis"]),
               "e1a_worker_sha256": M._sha(ROOT / "f042_e1a_worker.py"), "worker_sha256": M._sha(__file__), "variants": {}}
        res["e1a_worker_unchanged"] = res["e1a_worker_sha256"] == E1B["e1a_worker_sha256"]
        for v, fast in E1B["variants"].items():
            self.fast = tuple(fast)
            pf = self.preflight()
            runs = {}
            for label, r in pf["dry_runs"].items():
                ps = r.get("phase_stats", {})
                tr = r.get("trace", [])
                sw = next((t for t in tr if t["phase"] == "descend" and tr[t["k"] - 1]["phase"] == "descend_fast"), None)
                runs[label] = {"completed": r["completed"], "stop": None if not r.get("stop") else {k: r["stop"][k] for k in ("reason", "phase", "k")},
                               "error": r.get("error"), "steps": r.get("steps"), "phase_steps": {k: s["steps"] for k, s in ps.items()},
                               "checkpoints": {c["checkpoint"]: {"passed": c["passed"], "t": c["t_env"], "criteria": c["criteria"]} for c in r.get("checkpoints", [])},
                               "min_arm_clear_m": min((s["min_arm_clear_m"] for k, s in ps.items() if k not in M.FREE), default=None),
                               "min_arm_clear_by_phase": {k: [s["min_arm_clear_m"], s["arm_pair"]] for k, s in ps.items()},
                               "min_joint_margin_rad": min((s["min_joint_margin_rad"] for s in ps.values()), default=None),
                               "min_joint_margin_by_phase": {k: [s["min_joint_margin_rad"], s["min_joint"]] for k, s in ps.items()},
                               "min_cup_clear_carried_m": min((s["min_cup_clear_m"] for k, s in ps.items() if k not in M.REST_OK), default=None),
                               "max_te_m": max((s["max_te_m"] for s in ps.values()), default=None),
                               "max_step_m_by_phase": {k: float(max(np.linalg.norm(np.subtract(tr[t["k"]]["eef"], tr[t["k"] - 1]["eef"])) for t in tr if t["phase"] == k and t["k"] > 0)) for k in ps},
                               "speed_change": None if sw is None else {
                                   "k": sw["k"], "site_above_grasp_m": sw["eef"][2] - pf["detail"]["waypoints"]["descend"]["pos"][2],
                                   "fingertip_above_cup_top_m": sw["eef"][2] - G.FINGERTIP_BELOW_SITE - self.tg["top_z"],
                                   "step_mm_after_change": [round(float(tr[j]["eef"][2] - tr[j + 1]["eef"][2]) * 1e3, 3) for j in range(sw["k"] - 1, min(sw["k"] + 9, len(tr) - 1))],
                                   "site_z_when_fingertip_reaches_cup_top": self.tg["top_z"] + G.FINGERTIP_BELOW_SITE}}
            worst = max((r["steps"] or 10 ** 6) for r in runs.values())
            checks = dict(pf["checks"])
            checks["E1b_within_target_steps"] = bool(worst <= E1B["target_steps"])
            res["variants"][v] = {"fast_segments": fast, "gate_checks": checks, "passes_registered_preflight": bool(pf["passed"]),
                                  "passes_with_target": bool(pf["passed"] and checks["E1b_within_target_steps"]), "steps": worst,
                                  "reserve_to_horizon": E1B["horizon_steps"] - worst, "runs": runs}
        a = res["variants"]["A"]["runs"]["posture_equilibrium"]
        ref = E1B["physical_reference"]
        res["model_validation_vs_physical"] = {"predicted_phase_steps": {k: a["phase_steps"].get(k) for k in ("lateral", "transit", "pre_grasp", "descend")},
                                               "physical": ref, "predicted_total_original_executor": res["variants"]["A"]["steps"],
                                               "original_stop": a["stop"]}
        res["env_timestep"] = int(self.env.timestep)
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
                assert int(req["seed"]) == E1["seed"]
                g, res = E1b(req["seed"], M.D.E0D["group"]), None
            elif req["op"] == "e1b":
                res = g.e1b()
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
