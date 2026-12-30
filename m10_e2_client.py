#!/usr/bin/env python3
"""SCALE001-M10 E2 harness client (turn 77). Human-provided orchestration; TRUSTED SIDE. Protocol: docs/scale001/m10/handover/compat/e2/E2_PROTOCOL.md.

scale001_eval_recorder_m10ho.py, unchanged (and through it the Stage 4 / M4-RC / frozen M4 recorders, unchanged). For plans
with an "e2" entry only (arm "A": no runtime trigger ever acts), and nothing else:

  reset   the episode end is the source episode's (handover: "end_at", the source's budget end; stacking: the 1,200-step
          limit), so transition steps come out of the same budget in both conditions;
  step    steps 1..T replay the source's executed actions (the frozen recorder's replay prefix). After step T
          (m10_e2.decide_at_T, from the privileged rows of T, read by the trusted side only):
            condition A, or B without a recovered state or without an incompatible joint: pi0.5's queue is cleared, so its
              next action is predicted from the observation at T (as at the recorded hand-back);
            condition B otherwise: the fixed transition program starts as a capability under the unchanged runtime
              (sandbox, validate_chunk: bounds, 0.25 rad per step, TCP height, budget). Every transition step is monitored
              from the privileged row of that step (m10_e2.monitor: recovery label, contacts, objects, wrist cameras);
              if recovery is lost or the row is missing, the invocation is ended at once and control returns to pi0.5.
              A rejected chunk ends it through the frozen runtime. Never retried. When it completes, the frozen hand-back
              clears pi0.5's queue.
  close   "stopped_after_capability" (the frozen name of an end_at close) is logged as "budget_end".
Log: <record>/e2.jsonl. The capability (program) never sees privileged state; the monitor never reaches the policy."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m10_e2 as E2  # noqa: E402
import scale001_eval_recorder_m10ho as H  # noqa: E402

REC = H.REC
ENV = REC.C.RemoteVectorEnv
_prev_reset, _prev_step, _prev_close, _prev_query = ENV.reset, ENV.step, REC._close_episode, REC._cap_query
_log = open(os.path.join(REC.OUT, "e2.jsonl"), "a")
_m = {}
_SUP = {}


def _p():
    return (REC._st.get("plan") or {}).get("e2")


def _note(kind, **kw):
    p = _p() or {}
    _log.write(json.dumps({"episode": REC._st["ep"], "seed": REC._st.get("seed"), "situation": (REC._st.get("plan") or {}).get("situation"),
                           "condition": p.get("condition"), "kind": kind, **kw}, default=str) + "\n")
    _log.flush()


def _read():
    """New complete rows of this episode's privileged record (written by the server before it replied to the step)."""
    if _m.get("fh") is None:
        f = os.path.join(REC.CFG["priv_dir"], f"priv_{REC.CFG['task']}_seed{REC._st['seed']}_ep{REC._st['ep']:02d}.jsonl")
        if not os.path.exists(f):
            return
        _m["fh"] = open(f)
    while True:
        pos = _m["fh"].tell()
        line = _m["fh"].readline()
        if not line.endswith("\n"):
            _m["fh"].seek(pos)
            return
        r = json.loads(line)
        if "step" not in r:
            if _m["hdr"] is None:                               # the first line is the header (a closing trailer has no step either)
                _m["hdr"] = r
        elif r["step"] >= _m["keep_from"]:
            _m["rows"][r["step"]] = r


def reset(self, *a, **kw):
    out = _prev_reset(self, *a, **kw)
    if _m.get("fh") is not None:
        _m["fh"].close()
    _m.clear()
    p = _p()
    if p:
        _m.update(fh=None, hdr=None, rows={}, keep_from=int(p["handback_step"]) - E2.GATE_WINDOW + 1, state="replay")
        if p.get("end_at"):
            REC._st["end_at"] = int(p["end_at"])
        _SUP.setdefault(p["task"], E2.support(p["task"]))
        _note("reset", handback_step=p["handback_step"], end_at=REC._st["end_at"], policy_seed=REC._st["plan"].get("policy_seed"))
    return out


def _end_transition(why, step, mon):
    r = REC._cap.get("runner")
    if r is not None and r.inv is not None:
        r._end(why, "trusted monitor")
    REC._cap_end(why, detail="trusted monitor")
    _m["state"] = "policy"
    _note("transition_stop", step=step, why=why, recovered=mon["recovered"])


def step(self, actions):
    out = _prev_step(self, actions)
    p = _p()
    if not p or not _m or REC._st.get("f") is None:
        return out
    s, T = REC._st["step"], int(p["handback_step"])
    if s < _m["keep_from"]:
        return out
    _read()
    if _m["state"] == "replay" and s == T:
        q = REC._split(REC._st["last_obs"])[1]
        d = E2.decide_at_T(p["task"], p["condition"], {k: _m["rows"].get(k) for k in E2.gate_rows(p["task"], T)}, _m["hdr"], q, _SUP[p["task"]])
        mon = E2.monitor(p["task"], _m["rows"].get(T), _m["hdr"])
        _note("at_T", step=s, state=q, source=REC._cap.get("src"), **d, monitor=mon)
        if d["action"] == "transition":
            REC._cap["start"] = {"release_step": -1, "trigger_step": s, "release_index": -1}
            _m["state"] = "transition"
        else:
            REC._iv["clear_queue"] = True
            _m["state"] = "policy"
            _note("handback", step=s, how="direct")
    elif _m["state"] == "transition":
        if REC._cap.get("src") == "capability":
            mon = E2.monitor(p["task"], _m["rows"].get(s), _m["hdr"])
            _note("transition_step", step=s, **mon)
            if mon["stop"]:
                _end_transition(mon["why"], s, mon)
        else:                                               # the invocation ended (completed / rejected / failed) before this step
            log = REC._cap["log"][-1] if REC._cap["log"] else {}
            _m["state"] = "policy"
            _note("handback", step=log.get("end_step"), how="after_transition", end=log.get("end"), detail=log.get("detail"), transition_steps=log.get("steps"),
                  first_policy_step=s)
    return out


def _close_episode(reason):
    p = _p()
    if p and reason == "stopped_after_capability":
        reason = "budget_end"
    if p and REC._st.get("f") is not None:
        _note("close", reason=reason, step=REC._st["step"], success_signal_seen=REC._st["succ"], state=_m.get("state"))
    return _prev_close(reason)


def _cap_query():
    """As the frozen _cap_query, with the remaining budget counted to the episode's end_at when the E2 plan has one."""
    if not _p() or REC._st.get("end_at") is None:
        return _prev_query()
    cap = REC._cap
    obs, state = REC._cap_obs()
    d = cap["runner"].query(obs, state, min(REC.EPISODE_STEPS, REC._st["end_at"]) - REC._st["step"])
    if d.get("actions") is not None:
        cap["queue"] = [REC.np.asarray(x, dtype=REC.np.float32) for x in d["actions"]]
        return
    REC._cap_end(d.get("end") or "ended", detail=d.get("detail") or d.get("evidence"))


ENV.reset, ENV.step = reset, step
REC._close_episode, REC._cap_query = _close_episode, _cap_query

if __name__ == "__main__":                                      # as in scale001_eval_recorder_m10ho.py
    from lerobot.scripts.lerobot_eval import main
    REC.event(kind="evaluator_start", argv=sys.argv[1:], derived="m10_e2_client")
    try:
        main()
    finally:
        REC._close_episode("evaluator exit")
        REC.event(kind="evaluator_exit")
