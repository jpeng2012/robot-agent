#!/usr/bin/env python3
"""F043 registered-simulation transfer validation (evaluation-only, uncommitted).

  python f043_transfer_worker.py        JSON-lines protocol: init {seed}, preflight, transfer, close      (robocasa env, Python 3.11)

Imports the UNCHANGED frozen algorithm (f043_auto_worker.py) and adds validation infrastructure only:
  preflight (scratch; the registered environment is not stepped)
     V1 the environment is at its reset state
     V2 the live scene equals the scene of the frozen scratch run
     V3 the plan re-derived from the live scene equals the frozen plan
     V4 a closed-loop scratch run reproduces the frozen scratch result (dynamic summary and per-step trace hash)
     V5 fault injection on the frozen executor: soft stop -> monitored latched hold; hard stop -> no further command; lift-off
        guard blocks on a tracking fault; a hard violation during a hold terminates it
     V6 the environment is still at its reset state
  transfer = preflight, then (only if every check passes) ONE registered run of the same frozen pipeline: the only difference
     is the backend switch (env.step instead of the scratch simulation), done by overriding begin(). Extraction only.
"""
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f043_auto_worker", ROOT / "f043_auto_worker.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

FROZEN = ROOT / "traces" / "f043_frozen_v1"
TV = {"horizon_steps": A.P5["horizon_steps"], "mismatch": {"phase_steps": 1, "cup_clearance_loss_m": 0.001, "cup_rotation_gain_rad": 0.02},
      "faults": {"soft_tracking": [["withdraw_lift", 10, "te_m", 0.02]], "hard_arm_clearance": [["withdraw_lift", 10, "arm_clear_m", 0.017]],
                 "guard_blocks_on_tracking": [["lift_off_settle", 0, "pos_err_m", 0.004]],
                 "hard_during_hold": [["withdraw_lift", 10, "te_m", 0.02], ["latched_hold", 5, "joint_margins", 0.04]]}}
KEYS = ("steps", "phase_steps", "checkpoints", "first_slip_event", "max_grasp_drift_m", "max_grasp_drift_rad", "both_pads_maintained", "pads_lost_steps_while_carried", "min_finger_gap_carried_m",
        "max_te_mm", "max_rot_err_rad", "min_arm_clear_m", "min_arm_clear_phase", "min_carried_cup_clear_m", "min_carried_cup_clear_phase", "min_joint_margin_rad", "max_joint_step_rad",
        "robot_fixture_contact_steps", "cup_fixture_contact_steps_after_lift_off", "final_cup", "pitch", "stop", "hold", "extraction_complete", "grasp_established", "te_by_phase_mm", "rot_err_by_phase_rad",
        "max_joint_step_by_phase", "drift_by_phase")


def _tsha(tr):
    return hashlib.sha256(json.dumps(tr, default=float).encode()).hexdigest()


class Transfer(A.Auto):
    _registered = False

    def begin(self, dry):
        return super().begin(False if self._registered else dry)

    def preflight(self):
        t0 = time.time()
        fz = json.loads((FROZEN / f"seed_{self.seed}.json").read_text())
        fsum = json.loads((FROZEN / "summary.json").read_text())
        checks, detail = {}, {}
        checks["V1_environment_at_reset"] = int(self.env.timestep) == 0
        q0 = self.d.qpos.copy()
        r, tr = self.auto({})
        detail["scene"] = {k: [r.get(k), fz.get(k)] for k in ("model", "lift_off_m", "cup_top_z", "lip_underside_z")} | {"cup": [r["cup"], fz["cup"]], "static_best_clear_m": [r["lift_scan"]["best_static_clear_m"], fz["lift_scan"]["best_static_clear_m"]]}
        checks["V2_live_scene_matches_frozen_scratch_scene"] = bool(r["model"] == fz["model"] and all(abs(r[k] - fz[k]) <= 1e-9 for k in ("lift_off_m", "cup_top_z", "lip_underside_z"))
                                                                   and all(abs(r["cup"][k] - fz["cup"][k]) <= 1e-9 for k in r["cup"]) and abs(r["lift_scan"]["best_static_clear_m"] - fz["lift_scan"]["best_static_clear_m"]) <= 1e-9)
        c0, c1 = r.get("chosen"), fz.get("chosen")
        checks["V3_plan_equals_frozen_plan"] = bool(c0 and c1 and c0["grasp"] == c1["grasp"] and c0["path"] == c1["path"] and all(abs(c0["recorded"][k] - c1["recorded"][k]) <= 1e-9 for k in c0["recorded"]))
        detail["plan"] = None if not c0 else {"grasp": c0["grasp"], "path": c0["path"], "planned": c0["recorded"]}
        d0, d1 = (r.get("trial") or {}).get("dynamic"), (fz.get("trial") or {}).get("dynamic")
        sha = None if tr is None else _tsha(tr)
        detail["scratch_replay"] = {"outcome": r["outcome"], "frozen_outcome": fz["outcome"], "trace_sha256": sha, "frozen_trace_sha256": fsum["trace_sha256"].get(f"trace_{self.seed}.json"), "steps": None if not d0 else d0["steps"]}
        checks["V4_scratch_replay_reproduces_frozen_result"] = bool(r["outcome"] == fz["outcome"] == "dynamic_extraction_complete" and d0 == d1 and sha == detail["scratch_replay"]["frozen_trace_sha256"])
        self.scratch = d0
        ft = {}
        if c0:
            c = {"id": f"auto_{self.seed}", "seed": self.seed, "role": "validation", "kind": "pitch", "grasp": c0["grasp"], "path": c0["path"], "recorded": c0["recorded"]}
            for label, faults in TV["faults"].items():
                t, trf = self.trial6(c, "B", faults)
                d = t["dynamic"] or {}
                st, h = d.get("stop"), d.get("hold")
                first = next((x["k"] for x in (trf or []) if x.get("injected")), None)
                hrec = [x for x in (trf or []) if x["phase"] == A.EW.HOLD]
                ft[label] = {"stop": st, "first_injected_k": first, "steps_to_stop": None if (st is None or first is None) else st["k"] - first + 1, "hold": None if h is None else {k: h.get(k) for k in ("class", "invoked", "steps", "stabilised", "terminated")},
                             "hold_records": len(hrec), "all_hold_steps_monitored": all(x.get("hold_checked") for x in hrec), "checkpoints": d.get("checkpoints")}
            a, b, g, hd = (ft[k] for k in ("soft_tracking", "hard_arm_clearance", "guard_blocks_on_tracking", "hard_during_hold"))
            ok = {"soft_tracking": bool(a["stop"] and a["stop"]["phase"] == "withdraw_lift" and a["steps_to_stop"] == A.E1["near_sustain_steps"] and a["hold"]["class"] == "soft" and a["hold"]["invoked"] and a["hold"]["terminated"] is None
                                        and a["hold_records"] > 0 and a["all_hold_steps_monitored"]),
                  "hard_arm_clearance": bool(b["stop"] and b["stop"]["phase"] == "withdraw_lift" and b["steps_to_stop"] == 1 and b["hold"]["class"] == "hard" and not b["hold"]["invoked"] and b["hold_records"] == 0),
                  "guard_blocks_on_tracking": bool(g["stop"] and g["stop"]["phase"] == "lift_off_settle" and g["stop"]["reason"].startswith("lift-off completion guard") and g["hold"]["class"] == "soft" and g["hold"]["invoked"]
                                                   and list((g["checkpoints"] or {}).keys()) == ["grasp"]),
                  "hard_during_hold": bool(hd["hold"] and hd["hold"]["invoked"] and hd["hold"]["terminated"] and not hd["hold"]["stabilised"] and hd["all_hold_steps_monitored"])}
            for k, v in ok.items():
                ft[k]["ok"] = v
            checks["V5_fault_injection_behaviour"] = all(ok.values())
        else:
            checks["V5_fault_injection_behaviour"] = False
        detail["fault_tests"] = ft
        checks["V6_environment_still_at_reset"] = bool(int(self.env.timestep) == 0 and np.array_equal(self.d.qpos, q0))
        return {"seed": self.seed, "passed": all(checks.values()), "checks": {k: bool(v) for k, v in checks.items()}, "detail": detail, "constants": TV, "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "wall_s": round(time.time() - t0, 1)}

    def transfer(self):
        pf = self.preflight()
        res = {"seed": self.seed, "preflight": pf, "executed": False, "registered": None, "comparison": None}
        if not pf["passed"]:
            res["outcome"] = "preflight_failed_no_registered_motion"
            return res, None
        t0 = time.time()
        self._registered = True
        try:
            r, tr = self.auto({})
        finally:
            self._registered = False
        res["executed"] = True
        d, s = r["trial"]["dynamic"], self.scratch
        res["registered"] = {"outcome": r["outcome"], "chosen": {k: r["chosen"][k] for k in ("grasp", "path", "recorded")}, "lift_off_m": r["lift_off_m"], "preflight_of_algorithm": r["trial"]["preflight"]["checks"],
                             "dynamic": {k: d.get(k) for k in KEYS}, "env_timestep_end": int(self.env.timestep), "horizon_steps": TV["horizon_steps"], "wall_s": round(time.time() - t0, 1), "trace_sha256": _tsha(tr),
                             "settle": r["trial"].get("lift_off_settle")}
        ph = sorted(set(d["phase_steps"]) | set(s["phase_steps"]))
        diff = {k: d["phase_steps"].get(k, 0) - s["phase_steps"].get(k, 0) for k in ph if d["phase_steps"].get(k, 0) != s["phase_steps"].get(k, 0)}
        mm = TV["mismatch"]
        cmpn = {"steps": [s["steps"], d["steps"]], "phase_step_differences": diff, "carried_cup_clearance_m": [s["min_carried_cup_clear_m"], d["min_carried_cup_clear_m"]],
                "arm_clearance_m": [s["min_arm_clear_m"], d["min_arm_clear_m"]], "cup_translation_in_hand_m": [s["max_grasp_drift_m"], d["max_grasp_drift_m"]], "cup_rotation_in_hand_rad": [s["max_grasp_drift_rad"], d["max_grasp_drift_rad"]],
                "tracking_error_mm": [s["max_te_mm"], d["max_te_mm"]], "orientation_error_rad": [s["max_rot_err_rad"], d["max_rot_err_rad"]], "joint_margin_rad": [s["min_joint_margin_rad"], d["min_joint_margin_rad"]],
                "joint_step_rad": [s["max_joint_step_rad"], d["max_joint_step_rad"]]}
        flags = {"phase_steps_differ_by_more_than_1": bool(d["extraction_complete"] and any(abs(v) > mm["phase_steps"] for v in diff.values())),
                 "carried_cup_clearance_more_than_1mm_below_scratch": bool(d["min_carried_cup_clear_m"] is not None and s["min_carried_cup_clear_m"] - d["min_carried_cup_clear_m"] > mm["cup_clearance_loss_m"]),
                 "cup_rotation_more_than_0.02rad_above_scratch": bool(d["max_grasp_drift_rad"] is not None and d["max_grasp_drift_rad"] - s["max_grasp_drift_rad"] > mm["cup_rotation_gain_rad"])}
        cmpn["material_mismatch_flags"] = flags
        cmpn["material_mismatch"] = any(flags.values())
        res["comparison"] = cmpn
        res["outcome"] = "registered_extraction_complete" if d["extraction_complete"] else "registered_stopped"
        res["sequence_may_continue"] = bool(d["extraction_complete"] and not cmpn["material_mismatch"])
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
                g, res = Transfer(req["seed"], "measuring_cup"), None
            elif req["op"] == "preflight":
                res = g.preflight()
            elif req["op"] == "transfer":
                res, tr = g.transfer()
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
