#!/usr/bin/env python3
"""SCALE001-M10 turn_switch S1 / S1b harness client (turn 80). Human-provided orchestration; TRUSTED SIDE.
Protocol: docs/scale001/m10/turn_switch/S1_PROTOCOL.md (frozen before any launch).

scale001_eval_recorder_m10ho.py, unchanged (and through it the Stage 4 / M4-RC / frozen M4 recorders). For plans with a
"ts" entry only, and nothing else:
  S1   arm A (pi0.5 alone; the frozen recorder never intervenes). After every step that is a positive multiple of
       m10_ts_s1.SCHEDULE_EVERY while the episode is still open, one "scheduled_opportunity" line is logged: the frozen
       rule m10ts/1's call points. NOTHING IS CALLED; the log reads the step count only.
  S1b  arm A with the frozen recorder's replay prefix (recorded actions 1..until); the episode is ended at "end_at" by the
       frozen recorder's end_at mechanism (closed as "stopped_after_capability", logged here as "replay_end").
Log: <record>/ts_schedule.jsonl."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m10_ts_s1 as TS  # noqa: E402
import scale001_eval_recorder_m10ho as H  # noqa: E402

REC = H.REC
ENV = REC.C.RemoteVectorEnv
_prev_reset, _prev_step, _prev_close = ENV.reset, ENV.step, REC._close_episode
_log = open(os.path.join(REC.OUT, "ts_schedule.jsonl"), "a")


def _p():
    return (REC._st.get("plan") or {}).get("ts")


def _note(kind, **kw):
    _log.write(json.dumps({"episode": REC._st["ep"], "seed": REC._st.get("seed"), "stage": (_p() or {}).get("stage"), "kind": kind, **kw}) + "\n")
    _log.flush()


def reset(self, *a, **kw):
    out = _prev_reset(self, *a, **kw)
    p = _p()
    if p:
        if p.get("end_at"):
            REC._st["end_at"] = int(p["end_at"])
        _note("reset", end_at=REC._st.get("end_at"), replay_until=(REC._st.get("replay") or {}).get("until"))
    return out


def step(self, actions):
    out = _prev_step(self, actions)
    p = _p()
    if p and p.get("stage") == "S1" and REC._st.get("f") is not None:
        s = REC._st["step"]
        o = TS.opportunity(s)
        if o:
            _note("scheduled_opportunity", **o)
    return out


def _close_episode(reason):
    p = _p()
    if p and REC._st.get("f") is not None:
        _note("close", reason="replay_end" if reason == "stopped_after_capability" else reason, step=REC._st["step"], success_signal_seen=REC._st["succ"])
    return _prev_close(reason)


ENV.reset, ENV.step = reset, step
REC._close_episode = _close_episode

if __name__ == "__main__":                                      # as in scale001_eval_recorder_m10ho.py
    from lerobot.scripts.lerobot_eval import main
    REC.event(kind="evaluator_start", argv=sys.argv[1:], derived="m10_ts_client")
    try:
        main()
    finally:
        REC._close_episode("evaluator exit")
        REC.event(kind="evaluator_exit")
