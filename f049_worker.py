#!/usr/bin/env python3
"""F049: conditional lattice-search fallback for extraction planning (evaluation-only, uncommitted; scratch only, NO registered episode).

  python f049_worker.py        JSON-lines protocol: init {seed}, <op> {config}, close      (robocasa env, Python 3.11)

Imports the UNCHANGED frozen F047 worker (and through it F046, F045, ...). Nothing is copied and no threshold is changed.

auto49 = two planning passes over the SAME grasp file, scene state and limits:
  primary    frozen auto46 with its defaults (path templates only). If it selects a plan, that plan is executed and its result
             is final, whatever it is: the fallback is never reached after any motion, monitor stop, failed grasp or failed
             extraction.
  fallback   only if the primary pass ended BEFORE motion with no extraction plan or with every candidate declined as predicted
             unstable, the live state is unchanged, and rollouts remain in the budget: frozen auto46 again with the frozen
             lattice search switched on (`use_search`, the existing default-off option of F045). In this pass only searched
             plans are candidates: template plans were already judged by the primary pass and are skipped without a rollout.
             The frozen rollout filter decides; an accepted plan is executed once by the frozen pipeline.
  rollouts   one budget of F046's `max_rollouts` (8) for both passes: the fallback gets what the primary pass left.

Ops: auto49 (given a grasp directory), downstream49 (F047 retreat if needed, then F045 grasp generation - or, for the
     development reproduction only, the recorded development grasp file - then auto49).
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
_spec = importlib.util.spec_from_file_location("f047_worker", ROOT / "f047_worker.py")
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)
J6, J5 = W.J6, W.J5

F49 = {"fallback_outcomes": ["no_extraction_plan", "predicted_unstable_not_attempted"], "fallback_config": {"use_search": True}}
PHYSICAL = ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat")


def brief(a):
    d = ((a.get("trial") or {}).get("dynamic")) or {}
    ch = a.get("chosen") or {}
    return {"outcome": a.get("outcome"), "stages": a.get("stages"), "n_grasps": a.get("n_grasps"), "n_grasps_low_skew": a.get("n_grasps_low_skew"), "plans": a.get("plans"),
            "plan_kinds": [e[5].get("kind") for e in a.get("search", []) if len(e) > 5 and e[5]], "preflight_tried": len(a.get("preflight_tried") or []),
            "rollouts": [{"tilt_deg": r["grasp"]["tilt_deg"], "skew_deg": r["skew_deg"], "accepted": r["accepted"], "completed": r["completed"], "stop": r["stop"], "stop_phase": r["stop_phase"],
                          "max_drift_rad": r["max_drift_rad"], "wall_s": r["wall_s"]} for r in (a.get("rollouts") or [])],
            "chosen": None if not ch else {"grasp": {k: ch["grasp"][k] for k in ("cand", "tilt_deg", "azimuth_deg", "roll", "depth_m", "kind")},
                                           "plan": {k: ch["plan"].get(k) for k in ("kind", "margin_m", "path_m", "segments", "peak_pitch_deg", "lift_dy_m", "lift_h_m", "joint_margin_level_rad")}},
            "executed": "trial" in a and bool(d), "extraction_steps": d.get("steps"), "stop": d.get("stop") and {k: d["stop"].get(k) for k in ("reason", "phase", "k")},
            "dynamic": {k: d.get(k) for k in ("grasp_established", "extraction_complete", "max_grasp_drift_rad", "max_grasp_drift_m", "min_arm_clear_m", "min_carried_cup_clear_m", "min_joint_margin_rad",
                                              "max_te_mm", "robot_fixture_contact_steps", "cup_fixture_contact_steps_after_lift_off", "pads_lost_steps_while_carried")} if d else None,
            "planning_s": a.get("planning_s"), "wall_s": a.get("wall_s")}


class Fallback(W.Retreat):
    _fallback = False

    def snapshot49(self):
        d = self.d
        h = lambda x: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        return {**{k: h(getattr(d, k)) for k in PHYSICAL}, "time": float(d.time), "env_timestep": int(self.env.timestep)}

    def joint_path(self):
        """Fallback pass only: a template (family) plan was already judged by the primary pass - skip it without a rollout."""
        if self._fallback and self._selecting and (self._plan45 or {}).get("kind") != "search":
            self._selecting = False
            try:
                jp = super().joint_path()
            finally:
                self._selecting = True
            jp["per_step_motion_within_limit"] = False
            self._skipped49 += 1
            return jp
        return super().joint_path()

    def auto49(self, cfg):
        t0 = time.time()
        gd = cfg["grasp_dir"]
        budget = J6.C46["max_rollouts"]
        s0 = self.snapshot49()
        self._fallback = False
        a, tr = self.auto46({"grasp_dir": gd})                         # primary pass: frozen defaults
        used = len(a.get("rollouts") or [])
        out = {"seed": self.seed, "primary": brief(a), "fallback": None, "rollout_budget": {"total": budget, "primary": used, "fallback": 0},
               "fallback_invoked": False, "fallback_reason_not_invoked": None, "path": "primary"}
        s1 = self.snapshot49()
        ok_state = s1 == s0
        out["state_between_passes"] = {"unchanged": ok_state, "differences": [k for k in s0 if s0[k] != s1[k]]}
        final, ftr = a, tr
        if a.get("outcome") not in F49["fallback_outcomes"]:
            out["fallback_reason_not_invoked"] = "primary pass selected a plan" if "trial" in a else f"primary outcome {a.get('outcome')}"
        elif "trial" in a:
            out["fallback_reason_not_invoked"] = "primary pass reached the execution stage"
        elif not ok_state:
            out["fallback_reason_not_invoked"] = "state changed during the primary pass"
        elif budget - used <= 0:
            out["fallback_reason_not_invoked"] = "rollout budget exhausted by the primary pass"
        else:
            self._fallback, self._skipped49 = True, 0
            try:
                b, trb = self.auto46({"grasp_dir": gd, **F49["fallback_config"], "max_rollouts": budget - used})
            finally:
                self._fallback = False
            out["fallback_invoked"] = True
            out["fallback"] = {**brief(b), "template_plans_skipped": self._skipped49}
            out["rollout_budget"]["fallback"] = len(b.get("rollouts") or [])
            if "trial" in b:                                           # a searched plan was accepted and executed once: that result is final
                final, ftr, out["path"] = b, trb, "fallback"
        fb = brief(final)
        out.update({"outcome": final.get("outcome"), "stages": final.get("stages"), "extraction_steps": fb["extraction_steps"], "stop": fb["stop"], "executions": int(out["primary"]["executed"]) + int(bool(out["fallback"] and out["fallback"]["executed"])),
                    "final": final, "wall_s": round(time.time() - t0, 1)})
        assert out["executions"] <= 1
        return out, ftr

    def downstream49(self, cfg):
        import mujoco
        rt, _ = self.retreat(cfg.get("retreat", {}))
        out = {"seed": self.seed, "retreat": {k: rt.get(k) for k in ("outcome", "stop_reason", "steps", "observed_m", "final_arm_clear_m", "state_sha_before", "state_sha_after")}, "retreat_contacts": len(rt.get("contacts") or []), "auto49": None}
        if rt["outcome"] not in ("recovered", "not_needed"):
            return out, None
        if rt["outcome"] == "recovered":
            self.d.qpos[:], self.d.qvel[:] = self._settled[0], 0.0       # observed settled state, in this scratch process only (as f047_worker.downstream)
            mujoco.mj_forward(self.m, self.d)
        if cfg.get("recorded_grasp_dir"):
            gdir = cfg["recorded_grasp_dir"]                           # development reproduction only
        else:
            gr = self.grasps(dict(J5.J["grasp_cfg"]))
            gdir = cfg["grasp_dir"]
            (ROOT / gdir).mkdir(parents=True, exist_ok=True)
            (ROOT / gdir / f"seed_{self.seed}.json").write_text(json.dumps(gr, default=float))
        a, tr = self.auto49({"grasp_dir": str(gdir)})
        out["auto49"] = a
        return out, tr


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
                g = Fallback(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] in ("auto49", "downstream49"):
                res, tr = getattr(g, req["op"])(req.get("config", {}))
                if tr is not None and req.get("trace_path"):
                    Path(req["trace_path"]).write_text(json.dumps(tr, default=float))
            else:
                raise ValueError(req["op"])
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if g is not None:
        g.env.close()


if __name__ == "__main__":
    main()
