#!/usr/bin/env python3
"""SCALE001-M10 turn_switch S2 harness client (turn 81; CPU-tested only, never run in a simulator). Human-provided
orchestration; TRUSTED SIDE. Protocol: docs/scale001/m10/turn_switch/s2/S2_PROTOCOL.md.

m10_ts_client.py (S1 / S1b, unchanged) over scale001_eval_recorder_m10ho.py (unchanged), and through them the Stage 4 / M4-RC
/ frozen M4 recorders. For plans with "calling": "m10ho" and "ts": {"stage": "S2" | "S2_prep"} only:

  trigger   the frozen rule m10ts/1 replaces the gripper-release trigger: after every step s that is a positive multiple of
            100 (m10_ts_s1.opportunity) while the episode is open and the official success has not been seen, a pending
            trigger at s is handed to the m10ho rule unchanged (scale001_eval_recorder_m10ho._m2_step, with no gripper
            event): that rule decides whether the call starts (replay prefix, a call still running, 6 calls / 2 that move
            the robot, arm A) and logs it. Gripper events never trigger a call here. Each opportunity is logged in
            ts_schedule.jsonl.
  S2_prep   after the FIRST call of an episode ends, the runtime's own input files of that call (history.npz: what reset()
            received; obs.npz: what the first step() received) are copied to <episode>/trigger_inputs/. Nothing is sent
            to the program or the simulator that it would not get anyway.

Everything else (calls, limits, observation calls that keep pi0.5's chunk, hand-back, budget end, records) is the m10ho
client's. Plans without these keys run the earlier clients unchanged."""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m10_ho_calling as CR  # noqa: E402
import m10_ts_client as TC  # noqa: E402  (S1 / S1b hooks, unchanged)
import m10_ts_s1 as TS  # noqa: E402

H = TC.H
REC = TC.REC
_prev_m2_step, _prev_cap_end = REC._m2_step, REC._cap_end
STAGES = ("S2", "S2_prep")


def _ts():
    plan = REC._st.get("plan") or {}
    p = plan.get("ts") or {}
    return p if plan.get("calling") == CR.RULE and p.get("stage") in STAGES else None


def _m2_step(s, g):
    p = _ts()
    if p is None:
        return _prev_m2_step(s, g)
    o = TS.opportunity(s)
    if o and REC._st.get("f") is not None and not REC._st.get("succ"):
        REC._iv["pending"] = {"release_step": s, "release_index": o["index"], "trigger_step": s}
        TC._note("scheduled_opportunity", **o)
    return _prev_m2_step(s, None)                                 # no gripper event: only the schedule can trigger


def _cap_end(why, detail=None, active_only=False):
    n0 = len(REC._cap["log"])
    _prev_cap_end(why, detail, active_only)
    p = _ts()
    if p and p["stage"] == "S2_prep" and n0 == 0 and len(REC._cap["log"]) == 1 and REC._cap.get("runner") is not None:
        src = REC._cap["runner"].dir / "obs"
        dst = os.path.join(REC.OUT, f"ep{REC._st['ep']:02d}_seed{REC._st['seed']}", "trigger_inputs")
        os.makedirs(dst, exist_ok=True)
        for f in ("history.npz", "obs.npz"):
            if (src / f).exists():
                shutil.copyfile(src / f, os.path.join(dst, f))
        TC._note("trigger_inputs_saved", step=REC._st["step"], files=sorted(os.listdir(dst)))


REC._m2_step, REC._cap_end = _m2_step, _cap_end

if __name__ == "__main__":                                      # as in scale001_eval_recorder_m10ho.py
    from lerobot.scripts.lerobot_eval import main
    REC.event(kind="evaluator_start", argv=sys.argv[1:], derived="m10_ts2_client")
    try:
        main()
    finally:
        REC._close_episode("evaluator exit")
        REC.event(kind="evaluator_exit")
