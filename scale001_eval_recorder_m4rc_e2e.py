#!/usr/bin/env python3
"""SCALE001-M10 Stage 4 harness client: scale001_eval_recorder_m4rc.py, unchanged, plus a log. Observation only: every decision a
recovery program made goes to <record>/decisions.jsonl (the frozen recorder keeps the last six of each call)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_eval_recorder_m4rc as M  # noqa: E402

REC = M.REC


def close(self, inner=REC._RT.CapabilityRunner.close):
    inner(self)
    with open(os.path.join(REC.OUT, "decisions.jsonl"), "a") as f:
        f.write(json.dumps({"episode": REC._st["ep"], "seed": REC._st["seed"], "program": self.src.name, "log": self.log}, default=str) + "\n")


REC._RT.CapabilityRunner.close = close

if __name__ == "__main__":                                             # as in scale001_eval_recorder_m4rc.py
    from lerobot.scripts.lerobot_eval import main
    REC.event(kind="evaluator_start", argv=sys.argv[1:], derived="scale001_eval_recorder_m4rc_e2e")
    try:
        main()
    finally:
        REC._close_episode("evaluator exit")
        REC.event(kind="evaluator_exit")
