#!/usr/bin/env python3
"""SCALE001-M10 calling rule for the handover experiment (user approval of 2026-12-11, item C). Pure Python, no numpy;
usable from .venv and policy-venv. HUMAN-PROVIDED ORCHESTRATION ENGINEERING: these rules were written by people, not
acquired by DDCE. Earlier frozen experiments keep their own rules (plans without "calling": RULE are not affected).

What changes, compared with the M4-RC rule used for stacking:
  - when: a runtime trigger 50 steps after EVERY commanded gripper opening by pi0.5 (release index 1, not 2);
  - a call that ends with the program's own status before any of its actions was accepted or executed is an
    OBSERVATION: pi0.5 keeps its pending action chunk and its place in it (no queue clear), and the call does not use
    up a physical attempt;
  - every other call is an ATTEMPT and hands back as before (pi0.5's queue is cleared, so its next chunk is predicted
    from the current observation): PHYSICAL (it moved and ended by its own status or the step budget), PARTIAL (it moved
    and then failed: rejected chunk, error, timeout, compute budget, cut off by the episode end), FAILED (it did not
    move and did not end by its own status: load / reset / step error, rejected first chunk, timeout);
  - limits per episode: at most PHYSICAL_MAX attempts (as before) and at most TOTAL_MAX calls of any kind.
Each call is still bounded by the frozen runtime limits (300 steps, 30 s a call, 240 s compute a call), so declines are
bounded too: at most TOTAL_MAX x 240 s of program compute per episode, and the simulator does not advance during a call."""

RULE = "m10ho"
TOTAL_MAX, PHYSICAL_MAX, RELEASE_INDEX_N = 6, 2, 1
DECLINES = ("abstain", "handoff", "completed", "failed")      # a program's own end statuses (scale001_m3_runtime.STATUSES without "continue")
OBSERVATION, PHYSICAL, PARTIAL, FAILED = "observation", "physical", "partial", "failed"
ATTEMPTS = (PHYSICAL, PARTIAL, FAILED)


def classify(end, accepted_steps, executed_steps):
    """end: how the call ended (runtime / recorder reason); accepted_steps: actions the runtime accepted from the program;
    executed_steps: environment steps executed under the program's control. Unknown counts are treated as movement."""
    moved = accepted_steps is None or executed_steps is None or accepted_steps > 0 or executed_steps > 0
    if not moved:
        return OBSERVATION if end in DECLINES else FAILED
    return PHYSICAL if end in DECLINES or end == "step_budget" else PARTIAL


ENDINGS = ("returned", "task_completed", "episode_budget", "error", "ended_before_returning")
ERRORS = ("rejected_action", "step_error", "invalid_status", "timeout_or_sandbox_error", "sandbox_error", "compute_budget", "load_error", "reset_error")


def ending(entry):
    """For reports only (turn 67, audit F2): how a call that moved the robot ended, or None for a call that did not move
    it. returned: by the program's own status or its step budget; task_completed: the episode ended at the official success
    while the call was running; episode_budget: the episode reached its step budget (or the 1,200-step limit) while the call
    was running; error: the runtime ended the call (rejected chunk, error, timeout, compute limit); ended_before_returning:
    anything else (for example an episode end whose reason was not recorded). The call's kind is not changed."""
    kind, end = entry.get("kind", FAILED), entry.get("end")
    if kind not in (PHYSICAL, PARTIAL):
        return None
    if kind == PHYSICAL:
        return "returned"
    if end == "episode_end":
        why = entry.get("episode_end_reason")
        return "task_completed" if why == "task_completed" else "episode_budget" if why in ("budget_end", "truncated") else "ended_before_returning"
    return "error" if end in ERRORS else "ended_before_returning"


ENDING_TEXT = {"returned": "returned", "task_completed": "ended when the task was completed", "episode_budget": "ended at the step budget",
               "error": "ended by an error", "ended_before_returning": "ended before returning"}


def moved_text(c):
    """Agent-facing: how the calls that moved the robot ended, from c (calls by kind, with "endings" from ending()). Without
    endings (records made before turn 67) a call that did not return by itself is only said to have ended before returning."""
    n = c.get(PHYSICAL, 0) + c.get(PARTIAL, 0)
    e = c.get("endings") or {"returned": c.get(PHYSICAL, 0), "ended_before_returning": c.get(PARTIAL, 0)}
    parts = [f"{e[k]} {ENDING_TEXT[k]}" for k in ENDING_TEXT if e.get(k)]
    return f"{n} moved the robot" + (f" ({', '.join(parts)})" if parts else "")


def counts(log):
    """{kind: n} over one episode's call log (recorder _cap["log"]). An entry without a kind is a call that could not
    start (the frozen recorder logs it directly): FAILED."""
    out = {k: 0 for k in (OBSERVATION, *ATTEMPTS)}
    for e in log:
        out[e.get("kind", FAILED)] += 1
    return out


def refusal(log, max_interventions=TOTAL_MAX):
    """Why a new call may not start, or None."""
    c = counts(log)
    if len(log) >= min(TOTAL_MAX, max_interventions):
        return "invocation limit"
    if sum(c[k] for k in ATTEMPTS) >= PHYSICAL_MAX:
        return "physical attempt limit"
    return None


def keeps_policy_queue(kind):
    """True only for an observation: pi0.5 goes on with the chunk it had. Every attempt hands back with a queue clear."""
    return kind == OBSERVATION
