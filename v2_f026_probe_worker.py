#!/usr/bin/env python3
"""F026 scratch probe (simulator environment's Python): re-run the frozen planner's scratch planning for one scene and
keep what its stored summary drops: the per-candidate plan-search record and the per-candidate predictive-rollout
outcomes. The frozen `scratch_task` op is called unchanged; only the return value of the frozen `auto46` is copied on
its way through. The registered environment is not stepped. Ops: init {seed}; probe {config: {grasp_dir}}; close."""
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load("v2_collect_worker")


class Probe(C.Collect):
    def probe(self, cfg):
        kept = {}
        frozen = self.auto46

        def auto46(c):
            a, tr = frozen(c)
            kept.update({k: a.get(k) for k in ("rollouts", "search", "preflight_tried", "plans", "n_grasps", "n_grasps_low_skew", "outcome", "planning_s")})
            kept["chosen_grasp"] = (a.get("chosen") or {}).get("grasp")
            return a, tr
        self.auto46 = auto46
        try:
            out, _ = self.scratch_task({"grasp_dir": cfg["grasp_dir"]})
        finally:
            del self.auto46
        return {"seed": self.seed, "environment_stepped": out.get("environment_stepped"), "scratch_outcome": out.get("outcome"), "planning": out.get("planning"), "kept": kept}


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
                g = Probe(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "probe":
                res = g.probe(req.get("config", {}))
            else:
                raise ValueError(req["op"])
            proto.write(json.dumps({"ok": True, "result": res}, default=float) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")
    if g is not None:
        g.env.close()


if __name__ == "__main__":
    main()
