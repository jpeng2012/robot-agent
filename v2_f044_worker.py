#!/usr/bin/env python3
"""V2-F044 worker: the frozen V1 drawer-to-counter pipeline (through v2_collect_worker.Collect, both unchanged) with two
independent, switchable changes. Nothing in a frozen file is edited; constants are set on the frozen modules' dicts for
the lifetime of this process only, and every execution monitor and threshold stays as it is.

  placement  a bounded search over counter targets: lateral offsets up to +-0.20 m (frozen: +-0.12 m) x three depths
             past the frozen lip rule (0, 0.04, 0.08 m). Each target goes through the frozen placement rule and the
             frozen whole-trajectory prediction with the frozen requirements (cup 23 mm, arm 20 mm, joint margin
             0.10 rad, continuity 0.10 rad). The feasible target with the smallest lateral offset, then the smallest
             extra depth, is used - so wherever the frozen rule finds a target, this one finds the same.
  near_cap   the command cap of the slow (near / carried) phases: 0.008 m per step instead of 0.004 m, through the
             frozen pipeline's own experiment knob (carried_cap_m). The hand achieves about 27% of a commanded step, so
             this is about 2.1 mm of motion per step - below the 3.8 mm per step at which the frozen pipeline already
             carries the cup in its fast phases. The planner's speed model is updated to match, so its per-step
             joint-motion and horizon checks are made at the true speed.

Ops (JSON lines on stdin): init {seed}; collect {config: {..., f044: {"placement": bool, "near_cap": bool}}}; close."""
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v2_collect_worker", ROOT / "v2_collect_worker.py")
CW = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CW)
V1W = CW.V1W
P0W = V1W.P0W
OFFSETS_M = [0.0] + [s * 0.02 * k for k in range(1, 11) for s in (1, -1)]       # 0, +-0.02 ... +-0.20
EXTRA_DEPTH_M = [0.0, 0.04, 0.08]
NEAR_CAP_M, SLOW_MODEL_M = 0.008, 0.0021


class Collect44(CW.Collect):
    f044 = {"placement": False, "near_cap": False}

    def _plan_place(self, V):
        if not self.f044.get("placement"):
            return super()._plan_place(V)
        t0, cands, chosen = time.time(), [], None
        lo = float(V[:, 1].min())
        for dx in OFFSETS_M:
            for extra in EXTRA_DEPTH_M:
                dy, geom, why = P0W.F43scene.placement_rule(self, lo - extra, V[:, :2].mean(0) + [dx, 0.0])     # the frozen rule, asked for a target `extra` deeper
                if geom is None:
                    cands.append({"dx_m": dx, "extra_depth_m": extra, "feasible": False, "fail": {"leg": "placement_rule", "reason": why}, "dy_m": dy, "target_counter_geom": None})
                    continue
                r = self._predict(dx, dy, geom)                         # the frozen prediction and requirements
                r.update({"dy_m": dy, "target_counter_geom": geom, "extra_depth_m": extra})
                cands.append(r)
                if chosen is None and r["feasible"]:
                    chosen = r
            if chosen is not None:
                break
        return chosen, cands, round(time.time() - t0, 2)

    def collect(self, cfg):
        self.f044 = {**Collect44.f044, **(cfg.pop("f044", None) or {})}
        if self.f044["near_cap"]:
            J6 = V1W.W.J6
            J6.C46["carried_cap_m"] = NEAR_CAP_M
            J6.P5["model_speed"]["slow_m_per_step"] = SLOW_MODEL_M
        res, tr = super().collect(cfg)
        res["f044"] = {**self.f044, "near_cap_m": V1W.E1["near_max_step_m"], "slow_model_m_per_step": V1W.W.J6.P5["model_speed"]["slow_m_per_step"]}
        return res, tr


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
                g = Collect44(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "collect":
                res, tr = g.collect(req.get("config", {}))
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
