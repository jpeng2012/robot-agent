#!/usr/bin/env python3
"""F042 E1c: one monitored physical attempt of the E1a extraction with the E1b Variant C executor (evaluation-only, uncommitted).

  python f042_e1c_worker.py        JSON-lines protocol: init {seed}, preflight, run, close      (robocasa env, Python 3.11)

Imports the UNCHANGED E1b worker (which imports the unchanged E1a, E0d and E0c v3 workers) and subclasses E1b.
Executor = E1a's sequence with E1b's two-speed rule on the descent and the final lift (Variant C). Same registered E0d
grasp, waypoints, budgets, stop rules and checkpoints as E1a. Additions in this stage (all in the safe direction):
  * run-time stop on carried-cup clearance < CUP_CLEAR_STOP once the cup is lifted (E1a only recorded it);
  * cup extents (max y, lowest z) logged every step.

Preflight (no env.step). All must pass or there is no motion:
  P1-P4  the registered E1a preflight (evidence hashes, live-scene match, controller configuration, executor dry-runs with
         and without the null-space posture term), with the measured controller response of E1b in the dry-run;
  C1     hashes of the E1a/E1b workers, the E1b response-model file and the E1a/E1b results;
  C2     accelerated final lift: in both dry-runs every "lift_fast" step keeps arm clearance >= FAST_LIFT_ARM_CLEAR and
         carried-cup clearance >= CUP_CLEAR_STOP, and the cup stays in front of the counter lip for the whole lift;
  C3     monitors at the fast cap: fault injection into the observed state of the dry-run (clearance, joint margin,
         contact, tracking, slip, pad loss, cup clearance; during descend_fast / lift_fast) must stop the executor at the
         expected step, and the travel after a stop (zero commands, measured response) must stay below COAST_MAX;
         the largest per-step travel at the fast cap must be below the clearance stop distance;
  C4     predicted horizon: dry-run steps + stopped-hold overhead <= 750 and dry-run steps <= the E1b target (675).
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
_spec = importlib.util.spec_from_file_location("f042_e1b_worker", ROOT / "f042_e1b_worker.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)
M, G, E1, E1B = B.M, B.G, B.E1, B.E1B

E1C = {"variant": "C", "fast_segments": ["descend", "lift"],
       "sha256": {"f042_e1b_worker.py": "045b940ffdde52f241c30aff9a5baa1c724dfa953f565d8b2ad1725bb29a0b8c", "f042_e1a_worker.py": "6040311b993942591736532aa145fe073bcb325b18a7c8089828f269f0b9e165", "traces/f042_e1b_v1/telemetry_analysis.json": "633cfffe489ca7cf280e943261b83c0558be463f207bf319ec41b8eaed98021f",
                  "traces/f042_e1b_v1/e1b_seed_18.json": "11edc04cf506dead68d65e7c1c659cdedc02980b787d82f1248b5e5e8bdb60d8", "traces/f042_e1a_v1/e1a_seed_18.json": "21b4c8ff54a34c13a7e7a498ba1b446014c787665309df80ad1765eeec31b2c9"},
       "cup_clear_stop_m": E1["near_clear_stop_m"], "fast_lift_arm_clear_min_m": E1["free_clear_stop_m"], "coast_max_m": 0.008,
       "target_steps": E1B["target_steps"], "horizon_steps": E1["horizon_steps"], "coast_steps": 10,
       "faults": [  # (label, phase, steps into the phase, field, value, expected steps until the stop)
           ["clearance", "descend_fast", 20, "arm_clear_m", 0.017, 1], ["joint_margin", "descend_fast", 20, "joint_margins", 0.04, 1],
           ["fixture_contact", "descend_fast", 20, "robot_fixture_contacts", "injected", 1], ["tracking", "descend_fast", 20, "te_m", 0.02, E1["near_sustain_steps"]],
           ["clearance_lift", "lift_fast", 10, "arm_clear_m", 0.017, 1], ["slip", "lift_fast", 10, "grasp_drift_m", 0.02, 1],
           ["pad_loss", "lift_fast", 10, "pads", "none", E1["pad_loss_sustain_steps"]], ["cup_clearance", "lift_fast", 10, "cup_clear_m", 0.01, 1]]}
CUP_CLEAR = ("cp_lift", "reorient", "cp_yaw", "slide", "cp_slide", "lift", "lift_fast", "cp_extraction")


class E1c(B.E1b):
    fast = tuple(E1C["fast_segments"])
    inject = None

    def sequence(self, dry, beta=0.0):
        self.md, self.mw = np.zeros(3), np.zeros(3)
        self._inj_n = {}
        return M.E1a.sequence(self, dry, beta)

    def observe(self, phase, *a):
        r = super().observe(phase, *a)
        V = self.verts(self.x)
        r["cup_max_y"], r["cup_min_y"], r["cup_low_z"] = round(float(V[:, 1].max()), 5), round(float(V[:, 1].min()), 5), round(float(V[:, 2].min()), 5)
        if self.inject is not None:
            assert self.dry, "fault injection is a dry-run facility"
            _, ph, after, field, val, _ = self.inject
            if phase == ph:
                self._inj_n[ph] = self._inj_n.get(ph, 0) + 1
                if self._inj_n[ph] > after:
                    r["injected"] = field
                    if field == "joint_margins":
                        r[field] = [val] + r[field][1:]
                    elif field == "robot_fixture_contacts":
                        r[field] = ["injected~fault"]
                    elif field == "pads":
                        r[field] = []
                    else:
                        r[field] = val
        return r

    def check(self, r):
        why = super().check(r)
        if why is None and r["phase"] in CUP_CLEAR and r["cup_clear_m"] < E1C["cup_clear_stop_m"]:
            why = f"carried cup clearance {r['cup_clear_m']:.4f} m < {E1C['cup_clear_stop_m']} ({r['cup_pair']})"
        return why

    def preflight(self):
        t0 = time.time()
        an = json.loads((ROOT / E1B["analysis"]).read_text())
        self.coef = {"a": an["position"]["a"], "b": an["position"]["b"], "ar": an["rotation"]["a"], "br": an["rotation"]["b"]}
        self.inject = None
        pf = super().preflight()
        checks, detail = pf["checks"], pf["detail"]
        sh = {p: M._sha(ROOT / p) for p in E1C["sha256"]}
        detail["e1c_sha256"] = sh
        checks["C1_e1a_e1b_evidence_and_worker_hashes_match"] = sh == E1C["sha256"]
        lip_ok_y = self.op["counter_lip_y"] - M.D.E0D["extract_margin_m"] + E1["cp_slide_tol_m"]
        pred = {}
        for label, r in pf["dry_runs"].items():
            tr = r.get("trace", [])
            lf = [t for t in tr if t["phase"] == "lift_fast"]
            la = [t for t in tr if t["phase"] in ("lift", "lift_fast", "cp_extraction")]
            fs = [float(np.linalg.norm(np.subtract(tr[t["k"]]["eef"], tr[t["k"] - 1]["eef"]))) for t in tr if t["phase"].endswith("_fast")]
            d = {"lift_fast_steps": len(lf), "lift_fast_min_arm_clear_m": min((t["arm_clear_m"] for t in lf), default=None),
                 "lift_fast_arm_pair": min(lf, key=lambda t: t["arm_clear_m"])["arm_pair"] if lf else None,
                 "lift_fast_min_cup_clear_m": min((t["cup_clear_m"] for t in lf), default=None),
                 "lift_fast_cup_pair": min(lf, key=lambda t: t["cup_clear_m"])["cup_pair"] if lf else None,
                 "lift_fast_starts_cup_low_z": lf[0]["cup_low_z"] if lf else None, "lift_fast_starts_site_z": lf[0]["eef"][2] if lf else None,
                 "whole_lift_cup_max_y": max((t["cup_max_y"] for t in la), default=None), "lip_limit_y": lip_ok_y,
                 "whole_lift_min_cup_clear_m": min((t["cup_clear_m"] for t in la), default=None),
                 "whole_lift_min_arm_clear_m": min((t["arm_clear_m"] for t in la), default=None),
                 "max_step_at_fast_cap_m": max(fs, default=None), "steps": r.get("steps"),
                 "phase_steps": {k: s["steps"] for k, s in r.get("phase_stats", {}).items()}}
            pred[label] = d
            checks[f"C2_fast_lift_clear_{label}"] = bool(lf and d["lift_fast_min_arm_clear_m"] >= E1C["fast_lift_arm_clear_min_m"]
                                                         and d["lift_fast_min_cup_clear_m"] >= E1C["cup_clear_stop_m"] and d["whole_lift_cup_max_y"] <= lip_ok_y
                                                         and d["whole_lift_min_cup_clear_m"] >= E1C["cup_clear_stop_m"])
        detail["e1c_prediction"] = pred
        # C3: monitors and stopping at the fast cap (posture-equilibrium dry-run, injected faults)
        faults = {}
        if all(r.get("completed") for r in pf["dry_runs"].values()):
            for f in E1C["faults"]:
                self.inject = f
                try:
                    r = self.sequence(True, E1["dry_posture_gain"])
                    tr = r["trace"]
                    first = next((t["k"] for t in tr if t.get("injected")), None)
                    stop_k = None if r["stop"] is None else r["stop"]["k"]
                    e0 = self.x.site_xpos[self.site].copy()
                    last = float(np.linalg.norm(self.md))
                    clr = []
                    for _ in range(E1C["coast_steps"]):   # stopped hold: zero commands through the measured response
                        self._dry_step(np.zeros(3), np.zeros(3), 1.0 if f[1] == "lift_fast" else -1.0)
                        clr.append(self.arm_clear(self.x)[0])
                    coast = float(np.linalg.norm(self.x.site_xpos[self.site] - e0))
                    faults[f[0]] = {"phase": f[1], "first_injected_k": first, "stop_k": stop_k, "steps_to_stop": None if None in (first, stop_k) else stop_k - first + 1,
                                    "expected_steps_to_stop": f[5], "stop_phase": None if r["stop"] is None else r["stop"]["phase"],
                                    "reason": None if r["stop"] is None else r["stop"]["reason"], "speed_at_stop_m_per_step": last, "coast_m": coast,
                                    "min_arm_clear_during_coast_m": min(clr), "contact_during_coast": self.bad_contact(self.x, f[1] == "lift_fast", f[1] == "lift_fast")}
                    faults[f[0]]["ok"] = bool(r["stop"] is not None and faults[f[0]]["steps_to_stop"] == f[5] and r["stop"]["phase"] == f[1]
                                              and coast <= E1C["coast_max_m"] and min(clr) >= E1["near_clear_stop_m"] and faults[f[0]]["contact_during_coast"] is None)
                except Exception:
                    faults[f[0]] = {"ok": False, "error": traceback.format_exc()}
                finally:
                    self.inject = None
        detail["e1c_fault_injection"] = faults
        checks["C3_all_injected_faults_stop_the_executor_as_expected"] = bool(len(faults) == len(E1C["faults"]) and all(v["ok"] for v in faults.values()))
        ms = max((d["max_step_at_fast_cap_m"] or 9) for d in pred.values()) if pred else 9
        cm = max((v.get("coast_m") or 0) for v in faults.values()) if faults else 9
        detail["e1c_stop_distance"] = {"max_step_at_fast_cap_m": ms, "max_coast_m": cm, "sum_m": ms + cm, "clearance_stop_m": E1["near_clear_stop_m"]}
        checks["C3_step_plus_coast_below_clearance_stop_distance"] = bool(ms + cm < E1["near_clear_stop_m"])
        worst = max((d["steps"] or 10 ** 6) for d in pred.values()) if pred else 10 ** 6
        detail["e1c_horizon"] = {"predicted_steps": worst, "stopped_hold_overhead": E1["stopped_hold_steps"], "predicted_with_overhead": worst + E1["stopped_hold_steps"],
                                 "horizon": E1C["horizon_steps"], "target": E1C["target_steps"], "hard_stop": "the executor refuses to step at env step 750"}
        checks["C4_predicted_horizon_with_overhead_within_750"] = bool(worst + E1["stopped_hold_steps"] <= E1C["horizon_steps"])
        checks["C4_predicted_steps_within_target"] = bool(worst <= E1C["target_steps"])
        checks["P3_live_state_untouched_by_preflight"] = bool(int(self.env.timestep) == 0 and np.allclose(self.d.qpos[self.qadr], detail["controller"]["q_now"], atol=1e-5))
        pf["checks"] = {k: bool(v) for k, v in checks.items()}
        pf["passed"] = all(pf["checks"].values())
        pf["e1c_constants"], pf["response_model"], pf["worker_sha256"] = E1C, self.coef, M._sha(__file__)
        pf["wall_s"] = round(time.time() - t0, 1)
        return pf

    def run_e1c(self):
        pf = self.preflight()
        res = {"seed": self.seed, "preflight": pf, "executed": False, "physical": None}
        if not pf["passed"]:
            res["outcome"] = "preflight_failed_no_motion"
            return res
        t0 = time.time()
        res["executed"] = True
        res["physical"] = ph = self.sequence(False)
        ph["wall_s"] = round(time.time() - t0, 1)
        ph["extraction_success"] = bool(ph["completed"] and len(ph["checkpoints"]) == 5 and all(c["passed"] for c in ph["checkpoints"]))
        ph["native_task_success"] = bool(self.env._check_success())
        res["outcome"] = "extraction_complete" if ph["extraction_success"] else "stopped"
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
                assert int(req["seed"]) == E1["seed"], "registered for seed 18 only"
                g, res = E1c(req["seed"], M.D.E0D["group"]), None
            elif req["op"] == "preflight":
                res = g.preflight()
            elif req["op"] == "run":
                res = g.run_e1c()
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
