#!/usr/bin/env python3
"""SCALE001-M4-RC-R0 DERIVED harness client (human-authored orchestration; the acquired provider is NOT modified).

Imports the FROZEN M4 recorder (scale001_eval_recorder_m4.py, sha256 e5f757fc..., unchanged) and overrides exactly two
of its module functions, which the frozen code resolves through its module globals at call time:

  _m2_step  external-initiation provenance: a commanded gripper opening counts toward the runtime trigger (release
            index, 50-step settle window) ONLY if the action executed at that step came from the frozen VLA (recorder
            source "policy", or "replay" = recorded pi0.5 actions in diagnostics). Openings executed by the capability
            are logged as internal events (ownership.jsonl) and never create an external initiation. In arm F a trigger
            is also refused once the frozen per-episode invocation limit (2) is used.
  _cap_end  internal continuation (plan "ownership": "continuation" only): when the provider itself ends an
            invocation "completed", the orchestrator immediately starts ONE fresh invocation of the same frozen provider
            in the same recovery episode (trigger record {"continuation": 1}), with the truthful history; no policy step
            runs in between. Every other end hands control back exactly as the frozen recorder does.

Episodes whose plan has no "ownership" key run the frozen functions unchanged (arms A / R / F of M4). Decision rules
live in scale001_m4rc_provenance.py (unit-tested). The history given to the provider is the frozen history_record:
gripper events are NOT removed, relabelled or fabricated."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_eval_recorder_m4 as REC  # noqa: E402  (frozen; installs its wrappers on import)
import scale001_m4rc_provenance as PV  # noqa: E402

_own = {"n_cont": 0, "ep": None}
_log = open(os.path.join(REC.OUT, "ownership.jsonl"), "a")
_frozen_m2_step, _frozen_cap_end = REC._m2_step, REC._cap_end


def _note(kind, **kw):
    _log.write(json.dumps({"episode": REC._st["ep"], "seed": REC._st.get("seed"), "kind": kind, **kw}) + "\n")
    _log.flush()


def _mode():
    p = REC._st.get("plan") or {}
    if _own["ep"] != REC._st["ep"]:
        _own.update(n_cont=0, ep=REC._st["ep"])
    return p.get("ownership")


def _m2_step(s, g):
    mode = _mode()
    if mode is None:
        return _frozen_m2_step(s, g)
    iv, cap, st, cfg = REC._iv, REC._cap, REC._st, REC.CFG
    arm = st["plan"]["arm"]
    src = cap.get("src", "policy")
    prev = st["prev_grip"]
    if g is not None and prev is not None:
        for side, a0, a1 in (("left", prev[0], g[0]), ("right", prev[1], g[1])):
            if (a0 >= 0.5) != (a1 >= 0.5):
                if not PV.external_eligible(src):
                    _note("internal_gripper_event", step=s, arm=side, to="open" if a1 >= 0.5 else "closed", source=src)
                    continue
                iv["pending"] = None
                if a1 >= 0.5:
                    iv["n_open"] += 1
                    if iv["n_open"] >= cfg["release_index_n"]:
                        iv["pending"] = {"release_step": s, "release_index": iv["n_open"], "trigger_step": s + cfg["settle_window"]}
    p = iv["pending"]
    if p is None or s != p["trigger_step"]:
        return
    iv["pending"] = None
    orc = REC._oracle(s)                                    # evaluation-only log, as in the frozen recorder
    cand = {**p, "oracle": orc, "release_source": "vla"}
    act, why = False, None
    if cap["active"] or cap["start"] is not None:
        why = "capability owns execution"
    elif iv["n"] >= cfg["max_interventions"]:
        why = "intervention limit"
    elif arm in ("E", "F") and cap["inv"] >= REC._RT.BOUNDS["max_invocations"]:
        why = "invocation limit"
    elif st.get("replay") and s < st["replay"]["until"]:
        why = "replay prefix"
    else:
        act = (arm in ("B", "E") and orc["status"] == "violated") or arm in ("F", "R")
    cand["acted"], cand["not_acted_because"] = act, why
    iv["candidates"].append(cand)
    _note("external_initiation" if act else "trigger_refused", step=s, why=why, release_step=p["release_step"], release_index=p["release_index"])
    if act:
        iv["n"] += 1
        if arm in ("B", "R"):
            iv["clear_queue"] = True
        else:
            cap["start"] = {"release_step": p["release_step"], "trigger_step": s, "release_index": p["release_index"]}
        iv["log"].append({"step": s, "arm": arm, "release_step": p["release_step"], "release_index": p["release_index"], "oracle_status": orc["status"],
                          "instruction": "original", "kind": "queue_clear" if arm in ("B", "R") else "capability", "ownership": _mode()})
        REC.event(kind="intervention", episode=st["ep"], step=s, arm=arm, oracle=orc["status"])


def _cap_end(why, detail=None, active_only=False):
    mode = _mode()
    if mode is None:
        return _frozen_cap_end(why, detail, active_only)
    cap, st = REC._cap, REC._st
    was = cap["active"]
    cont = was and PV.continue_after(mode, why, _own["n_cont"], cap["inv"], REC._RT.BOUNDS["max_invocations"], REC.EPISODE_STEPS - st["step"])
    _frozen_cap_end(why, detail, active_only)
    if not was:
        return
    if not cont:
        _note("recovery_closed", step=st["step"], why=why)
        return
    _own["n_cont"] += 1
    _note("internal_continuation", step=st["step"], after=why, invocation=cap["inv"] + 1)
    cap["start"] = {"release_step": -1, "trigger_step": st["step"], "release_index": -1, "continuation": 1}
    REC._cap_begin()                                         # same step: no policy action between the two invocations
    if not cap["active"]:                                    # the continuation could not start (fail closed, handed back)
        _note("recovery_closed", step=st["step"], why="continuation_start_failed")
    else:
        REC._cap_query()                                     # fills the queue, or ends (and hands back) immediately


REC._m2_step, REC._cap_end = _m2_step, _cap_end

if __name__ == "__main__":
    from lerobot.scripts.lerobot_eval import main
    REC.event(kind="evaluator_start", argv=sys.argv[1:], derived="scale001_eval_recorder_m4rc")
    try:
        main()
    finally:
        REC._close_episode("evaluator exit")
        REC.event(kind="evaluator_exit")
