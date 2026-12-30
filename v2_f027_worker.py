#!/usr/bin/env python3
"""F027 counterfactual grasp-candidate evaluation (simulator environment's Python; scratch only).

The frozen `scratch_task` op runs unchanged (retreat handling, grasp generation, plan search, candidate ordering, joint-
path preflight, predictive rollout, acceptance rule). This diagnostic subclass only (a) raises the configuration cap on
predictive rollouts, (b) records every candidate as the frozen selection loop reaches it, with the verdict of the frozen
acceptance rule, and then (c) reports "not accepted" to the loop so that it continues to the next planned candidate. No
planner code, ordering, threshold or stop rule is changed; the registered environment is not stepped; nothing is
executed after selection (no candidate is left accepted).

Per candidate: lineage (generator candidate id and geometry), plan parameters and planned margins, preflight result,
predictive-rollout result, the frozen verdict, and hashes of the scratch state every rollout starts from and of the
live registered state. Ops: init {seed}; counterfactual {config: {grasp_dir, registered_grasps}}; close."""
import hashlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load("v2_collect_worker")
ROLLOUT_CAP = 99                                                        # frozen default 8; plans are capped at 12 by the frozen max_grasps
GRASP_FIELDS = ("cand", "xy", "axis", "depth_m", "tilt_deg", "azimuth_deg", "roll", "kind", "retreat_m", "grasp_site", "route_min_arm_clear_m", "route_min_joint_margin_rad", "route_max_joint_step_rad",
                "closure_gap_m", "closing_asymmetry_m", "pad_normal_alignment", "float_clear_m")


def _h(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, np.float64).tobytes())
    return h.hexdigest()[:16]


class Counterfactual(C.Collect):
    _rec = None

    def _reset_dd(self):
        dd = super()._reset_dd()
        if self._rec is not None:
            self._rec["reset_hashes"].append(_h(dd.qpos, dd.qvel))
        return dd

    def joint_path(self):
        jp = super().joint_path()
        rec = self._rec
        if rec is None or not self._selecting:
            return jp
        c, g = self._plan45, self._g46
        new = len(self._pred) > rec["n_pred"]
        rec["n_pred"] = len(self._pred)
        rec["candidates"].append({
            "order": len(rec["candidates"]), "gi": c.get("gi"), "grasp": {k: g.get(k) for k in GRASP_FIELDS},
            "plan": {k: c.get(k) for k in ("kind", "joint_margin_level_rad", "margin_m", "path_m", "segments", "lift_dy_m", "lift_h_m", "approach_min_arm_clear_m", "peak_pitch_deg", "final_yaw_deg", "family_path", "pinch_torque_mNm", "recorded")},
            "preflight": {"continuous": bool(jp["continuous"]), "max_substep_joint_step_rad": float(jp["max_substep_joint_step_rad"]), "max_predicted_per_step_joint_motion_rad": float(jp["max_predicted_per_step_joint_motion_rad"])},
            "rollout": dict(self._pred[-1]) if new else None,
            "accepted_by_frozen_rule": bool(jp["continuous"] and jp["per_step_motion_within_limit"]),
            "live_state_hash": _h(self.d.qpos, self.d.qvel, [self.d.time]), "env_timestep": int(self.env.timestep)})
        jp["per_step_motion_within_limit"] = False                      # continue to the next planned candidate
        return jp

    def counterfactual(self, cfg):
        self._rec = {"candidates": [], "reset_hashes": [], "n_pred": 0}
        kept = {}
        frozen = self.auto46

        def auto46(c):
            a, tr = frozen({**c, "max_rollouts": ROLLOUT_CAP})
            kept.update({k: a.get(k) for k in ("search", "preflight_tried", "plans", "n_grasps", "n_grasps_low_skew", "planning_s", "lift_off_m")})
            return a, tr
        self.auto46 = auto46
        live0 = _h(self.d.qpos, self.d.qvel, [self.d.time])
        try:
            out, _ = self.scratch_task({"grasp_dir": cfg["grasp_dir"]})
        finally:
            del self.auto46
        rec, self._rec = self._rec, None
        new = json.loads((ROOT / cfg["grasp_dir"] / f"seed_{self.seed}.json").read_text())
        reg = json.loads((ROOT / cfg["registered_grasps"]).read_text())
        strip = lambda g_: json.dumps([{k: x.get(k) for k in GRASP_FIELDS + ("Rg", "retention_plausible")} for x in g_["grasps"]], sort_keys=True)
        return {"seed": self.seed, "environment_stepped": out.get("environment_stepped"), "retreat": out.get("retreat"), "kept": kept, "candidates": rec["candidates"],
                "rollout_reset_hashes": rec["reset_hashes"], "live_state_hash_before": live0, "live_state_hash_after": _h(self.d.qpos, self.d.qvel, [self.d.time]),
                "regenerated_candidates_equal_registered": strip(new) == strip(reg), "generated_candidates": len(new["grasps"]), "registered_candidates": len(reg["grasps"])}


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            res = None
            if req["op"] == "init":
                g = Counterfactual(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "counterfactual":
                res = g.counterfactual(req.get("config", {}))
            else:
                raise ValueError(req["op"])
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if g is not None:
        g.env.close()


if __name__ == "__main__":
    main()
