#!/usr/bin/env python3
"""SCALE001-M10 turn_switch S3 harness client (turn 86; CPU-tested only, never run in a simulator). Human-provided
orchestration; TRUSTED SIDE. Protocol: docs/scale001/m10/turn_switch/s3/S3_PROTOCOL.md.

m10_ts2_client.py, unchanged, with one more stage name: plans with "calling": "m10ho" and "ts": {"stage": "S3"} get exactly the
S2 behaviour (the m10ts/1 schedule hands a pending trigger to the unchanged m10ho rule after every 100th step while the episode
is open and before success; gripper events never trigger). S3 plans have no replay prefix, so calls are possible from the first
opportunity (step 100) of a full episode; trigger inputs are saved only for "S2_prep", never here."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m10_ts2_client as T2  # noqa: E402

T2.STAGES = T2.STAGES + ("S3",)
REC = T2.REC

if __name__ == "__main__":                                      # as in m10_ts2_client.py
    from lerobot.scripts.lerobot_eval import main
    REC.event(kind="evaluator_start", argv=sys.argv[1:], derived="m10_ts3_client")
    try:
        main()
    finally:
        REC._close_episode("evaluator exit")
        REC.event(kind="evaluator_exit")
