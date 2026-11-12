#!/usr/bin/env python3
"""F043 fresh-scene generalisation evaluation (evaluation-only, uncommitted; scratch only, no registered episode).

  python f043_gen_worker.py        JSON-lines protocol: init {seed}, screen | auto, close      (robocasa env, Python 3.11)

Imports the UNCHANGED frozen algorithm (f043_auto_worker.py) and the UNCHANGED Phase 1 grasp screen (f043_p1_worker.py).
The only thing this wrapper changes is WHERE the grasp records of the new scenes are read from and written to
(traces/f043_gen_v1/phase1 instead of traces/f043_p1_v1, which holds the original 20 scenes and is not touched).
  screen  the frozen Phase 1 geometric grasp screen for the scene (families A and B, L1-L3)
  auto    the frozen algorithm with default settings, once
"""
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P1DIR = "traces/f043_gen_v1/phase1"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    g = None
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "init":
                if req["mode"] == "screen":
                    W = _load("f043_p1_worker")
                    g = W.Screen(req["seed"], W.P1["group"])
                else:
                    W = _load("f043_auto_worker")
                    W.P4W.P4["phase1_dir"] = P1DIR
                    g = W.Auto(req["seed"], "measuring_cup")
                res = None
            elif req["op"] == "screen":
                res = g.screen()
            elif req["op"] == "auto":
                res, tr = g.auto({})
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
        try:
            g.env.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
