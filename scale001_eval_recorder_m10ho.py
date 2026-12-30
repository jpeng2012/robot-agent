#!/usr/bin/env python3
"""SCALE001-M10 handover harness client (PREPARED 2026-12-11, Stage 0; not run). Human-provided orchestration engineering.

scale001_eval_recorder_m4rc_e2e.py (decision log), unchanged, over scale001_eval_recorder_m4rc.py (VLA provenance of
openings), unchanged, over the FROZEN M4 recorder, unchanged. For plans with "calling": "m10ho" only, three of the
recorder's module functions are replaced at import (the frozen code resolves them through its module globals):

  _m2_step    as the M4-RC rule (only an opening executed by pi0.5 counts; capability openings are logged as internal
              events), with M3_CFG release_index_n (1 here: the first opening) and the limits of m10_ho_calling.refusal
              instead of "2 invocations";
  _cap_end    after the frozen end: the call is classified (m10_ho_calling.classify) and logged with its kind; for an
              OBSERVATION the queue clear the frozen hand-back asked for is withdrawn, so pi0.5 executes the action it
              would have executed without the call (same chunk, same place in it, same step);
  _cap_begin  a call that cannot start (frozen: logged and handed back directly) is labelled FAILED.

Added in turn 61 (continuation scoring), again only for "calling": "m10ho" plans:
  budget      a plan with "budget_after_trigger": B and a replay prefix up to T ends at step T + B (the frozen recorder's own
              end_at), whatever the program does: program steps are part of the same budget pi0.5 alone gets. The end is
              logged as "budget_end" (the frozen code's name for it is "stopped_after_capability");
  hand-back   after a call that executed actions, the robot's camera frames at the hand-back step are saved (frames/
              s<step>_handback_*.jpg) and the call_end note carries the robot's 14-D joint state there.

Added in turn 67 (audit F2), again only for "calling": "m10ho" plans:
  episode end a call still running when the episode closes is logged by the frozen code with end "episode_end"; its log
              entry now also says why the episode closed ("episode_end_reason": task_completed when the episode
              terminated with the official success seen, else the close reason, e.g. budget_end, truncated, terminated),
              so reports do not call it an error (m10_ho_calling.ending). The call's kind is unchanged;
  remaining   with an episode budget (end_at), the program's remaining_budget is the steps left to end_at (at most the
              frozen 1,200-step limit), not to step 1,200; the frozen check that a chunk fits remaining_budget then keeps
              the program inside the authorized horizon. The total-step cap (end_at) is enforced as before.

Plans without "calling" run the M4-RC / frozen functions unchanged; earlier experiments are not affected."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m10_ho_calling as CR  # noqa: E402
import scale001_eval_recorder_m4rc_e2e as E  # noqa: E402
import scale001_m4rc_provenance as PV  # noqa: E402

REC = E.REC
_prev_m2_step, _prev_cap_end, _prev_cap_begin, _prev_close, _prev_cap_query = REC._m2_step, REC._cap_end, REC._cap_begin, REC._close_episode, REC._cap_query
_log = open(os.path.join(REC.OUT, "calling.jsonl"), "a")


def _on():
    return (REC._st.get("plan") or {}).get("calling") == CR.RULE


def _note(kind, **kw):
    _log.write(json.dumps({"episode": REC._st["ep"], "seed": REC._st.get("seed"), "kind": kind, **kw}) + "\n")
    _log.flush()


def _m2_step(s, g):
    if not _on():
        return _prev_m2_step(s, g)
    iv, cap, st, cfg = REC._iv, REC._cap, REC._st, REC.CFG
    if st["plan"].get("budget_after_trigger") is not None and st.get("replay") and st.get("end_at") is None:
        st["end_at"] = st["replay"]["until"] + int(st["plan"]["budget_after_trigger"])
    src, prev = cap.get("src", "policy"), st["prev_grip"]
    if g is not None and prev is not None:
        for side, a0, a1 in (("left", prev[0], g[0]), ("right", prev[1], g[1])):
            if (a0 >= 0.5) != (a1 >= 0.5):
                if not PV.external_eligible(src):
                    _note("internal_gripper_event", step=s, arm=side, to="open" if a1 >= 0.5 else "closed", source=src)
                    continue
                iv["pending"] = None                            # a newer gripper event supersedes a pending trigger
                if a1 >= 0.5:
                    iv["n_open"] += 1
                    if iv["n_open"] >= cfg["release_index_n"]:
                        iv["pending"] = {"release_step": s, "release_index": iv["n_open"], "trigger_step": s + cfg["settle_window"]}
    p = iv["pending"]
    if p is None or s != p["trigger_step"]:
        return
    iv["pending"] = None
    orc = REC._oracle(s)                                        # evaluation-only log, as in the frozen recorder
    cand = {**p, "oracle": orc, "release_source": "vla"}
    why = ("capability owns execution" if cap["active"] or cap["start"] is not None else
           "replay prefix" if st.get("replay") and s < st["replay"]["until"] else
           CR.refusal(cap["log"], cfg["max_interventions"]) if st["plan"]["arm"] == "F" else "arm without a program")
    act = why is None
    cand["acted"], cand["not_acted_because"] = act, why
    iv["candidates"].append(cand)
    _note("external_initiation" if act else "trigger_refused", step=s, why=why, release_step=p["release_step"], release_index=p["release_index"], counts=CR.counts(cap["log"]))
    if act:
        iv["n"] += 1
        cap["start"] = {"release_step": p["release_step"], "trigger_step": s, "release_index": p["release_index"]}
        iv["log"].append({"step": s, "arm": "F", "release_step": p["release_step"], "release_index": p["release_index"], "oracle_status": orc["status"],
                          "instruction": "original", "kind": "capability", "calling": CR.RULE})
        REC.event(kind="intervention", episode=st["ep"], step=s, arm="F", oracle=orc["status"])


def _cap_end(why, detail=None, active_only=False):
    if not _on():
        return _prev_cap_end(why, detail, active_only)
    cap, iv = REC._cap, REC._iv
    was, n0, queued = cap["active"], len(cap["log"]), iv["clear_queue"]
    _prev_cap_end(why, detail, active_only)
    if len(cap["log"]) == n0:                                   # nothing was running
        return
    e, r = cap["log"][-1], cap["runner"]
    accepted = r.log[-1].get("steps") if r is not None and r.log else None
    e["kind"] = CR.classify(why, accepted, e.get("steps"))
    if why == "episode_end":
        e["episode_end_reason"] = REC._st.get("closing")
    if was and CR.keeps_policy_queue(e["kind"]):
        iv["clear_queue"] = queued                              # withdraw the hand-back's queue clear: pi0.5 goes on as it was
    state = REC._split(REC._st["last_obs"])[1] if REC._st.get("last_obs") is not None else None
    if e.get("steps") and REC._st.get("last_obs") is not None:
        REC._frames(REC._st["last_obs"], f"s{REC._st['step']:04d}_handback")
    _note("call_end", step=REC._st["step"], end=why, call_kind=e["kind"], accepted_steps=accepted, executed_steps=e.get("steps"), policy_queue_kept=CR.keeps_policy_queue(e["kind"]),
          counts=CR.counts(cap["log"]), state=state)


def _cap_begin():
    if not _on():
        return _prev_cap_begin()
    n0 = len(REC._cap["log"])
    _prev_cap_begin()
    if len(REC._cap["log"]) > n0:                               # could not start: logged and handed back by the frozen code
        REC._cap["log"][-1]["kind"] = CR.FAILED
        _note("call_end", step=REC._st["step"], end=REC._cap["log"][-1].get("end"), call_kind=CR.FAILED, policy_queue_kept=False, counts=CR.counts(REC._cap["log"]))


def _close_episode(reason):
    if reason == "stopped_after_capability" and _on() and REC._st["plan"].get("budget_after_trigger") is not None:
        reason = "budget_end"
    if _on() and REC._st.get("f") is not None:
        REC._st["closing"] = "task_completed" if reason == "terminated" and REC._st.get("succ") else reason
    try:
        _prev_close(reason)
    finally:
        REC._st["closing"] = None


def _cap_query():
    """The frozen _cap_query with the remaining budget counted to the episode's end_at when the plan has one."""
    if not _on() or REC._st.get("end_at") is None:
        return _prev_cap_query()
    cap = REC._cap
    obs, state = REC._cap_obs()
    remaining = min(REC.EPISODE_STEPS, REC._st["end_at"]) - REC._st["step"]
    d = cap["runner"].query(obs, state, remaining)
    if d.get("actions") is not None:
        cap["queue"] = [REC.np.asarray(x, dtype=REC.np.float32) for x in d["actions"]]
        return
    REC._cap_end(d.get("end") or "ended", detail=d.get("detail") or d.get("evidence"))


REC._m2_step, REC._cap_end, REC._cap_begin, REC._close_episode, REC._cap_query = _m2_step, _cap_end, _cap_begin, _close_episode, _cap_query

if __name__ == "__main__":                                      # as in scale001_eval_recorder_m4rc.py
    from lerobot.scripts.lerobot_eval import main
    REC.event(kind="evaluator_start", argv=sys.argv[1:], derived="scale001_eval_recorder_m10ho")
    try:
        main()
    finally:
        REC._close_episode("evaluator exit")
        REC.event(kind="evaluator_exit")
