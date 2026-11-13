#!/usr/bin/env python3
"""F047 paired evaluation worker (evaluation-only, uncommitted; scratch only, NO registered episode).

  python f047_eval_worker.py    JSON-lines protocol: init {seed}, pair {config}, close

Imports the UNCHANGED F047 candidate (and through it the unchanged F046 / F045). One scene, both algorithms, one attempt each:
  F046   F045 grasp generation on the reset state, then auto46.                       (reset-blocked scene -> blocked_at_reset)
  F047   reset-accessible scene: the retreat is not needed (checked: no step, state unchanged) and the F046 result IS the F047
         result (same code, same state, same grasp file) - it is not run twice.
         reset-blocked scene: retreat, then the same grasp generation and auto46 from the observed settled state (downstream).
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import importlib.util

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("f047_worker", ROOT / "f047_worker.py")
W = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(W)


class Pair(W.Retreat):
    def pair(self, cfg):
        t0 = time.time()
        g46, g47 = Path(cfg["grasp_dir_f046"]), cfg["grasp_dir_f047"]
        gr = self.grasps(dict(W.J5.J["grasp_cfg"]))
        (ROOT / g46).mkdir(parents=True, exist_ok=True)
        (ROOT / g46 / f"seed_{self.seed}.json").write_text(json.dumps(gr, default=float))
        a46, tr46 = self.auto46({"grasp_dir": str(g46)})
        out = {"seed": self.seed, "blocked_at_reset": bool(gr["blocked_at_reset"]), "reset_arm_clear_m": gr["reset_arm_clear_m"], "f046": a46,
               "grasp_generation_s_f046": gr.get("wall_s", {}).get("total")}
        if not gr["blocked_at_reset"]:
            rt, _ = self.retreat({})
            out["f047"] = {"retreat": {k: rt.get(k) for k in ("outcome", "steps", "state_sha_before", "state_sha_after")}, "admission_recovered": None, "grasps": None,
                           "auto46": a46, "shared_with_f046": True}
            tr = {"seed": self.seed, "f046_trace": tr46}
        else:
            d, tr47 = self.downstream({"retreat": {}, "grasp_dir": g47})
            d["shared_with_f046"] = False
            out["f047"] = d
            tr = {"seed": self.seed, "f046_trace": tr46, "f047_trace": tr47}
        out["wall_s"] = round(time.time() - t0, 1)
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
                g = Pair(req["seed"], "measuring_cup")
            elif req["op"] == "close":
                proto.write(json.dumps({"ok": True, "result": None}) + "\n")
                break
            elif req["op"] == "pair":
                res, tr = g.pair(req.get("config", {}))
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
