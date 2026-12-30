#!/usr/bin/env python3
"""Which part of the system should be improved after a failed task? (SCALE001-M10 turn 56.) Agent side: pure Python, no model call,
no simulator state. A prototype: docs/scale001/m10/attribution/REPORT.md.

Adapted, not invented:
  RoboRSI (arXiv 2610.12424)  a step fails when what it promised is not seen; the earliest failing step is WHERE it failed
  AdaRSI (arXiv 2610.20474)   whether calling or ability is at fault is decided by changing only one of them and looking again
  Skeptic (arXiv 2611.33560)  a diagnosis is not believed on the word of the program that failed
  M7 (m7_experience.py)       the status words: established | hypothesis | undetermined

Two rules follow. Where and why are separate: the earliest failure is reported, and never taken for the cause on that ground
alone. And only a comparison that changes one part can establish a cause; a program's own message can at most suggest one.

An episode (all of it visible to the robot, plus whether the task succeeded):
  calls    [{"step", "end", "says", "moved", "new"}]     each call of an acquired program: how it ended, its last message,
                                                         whether it moved the robot, whether a new chance or a follow-up
  refused  [step]                                        times a program should have been called and the limit forbade it
  compare  [{"changed": [parts], "success": bool}]       the same scene, with only those parts changed; one part, or it settles nothing
A program declares what its messages mean: [(pattern, parts)], parts () meaning "nothing is wrong"."""
import re

PARTS = {"seeing": "a new way to observe or estimate", "moving": "a new plan, grasp or motion", "calling": "the rule for when a program is called",
         "policy": "the base policy, or a program that replaces it", "together": "how one part hands over to the next"}
FOLLOWS = {"established": "acquire", "hypothesis": "acquire, and check the diagnosis first", "undetermined": "do not acquire yet"}


def meaning(call, messages):
    """The parts a call's own record points to; () if nothing went wrong, None if it does not say."""
    if call["end"] in ("episode_end",):
        return None
    if call["end"] in ("timeout_or_sandbox_error", "compute_budget", "step_budget", "rejected_action"):
        return ("moving",)
    return next((parts for pat, parts in messages if re.search(pat, call["says"] or "")), None)


def locate(ep, messages):
    if ep.get("success"):
        return None
    found, idle = [], 0                                                # (step, parts, evidence)
    for c in ep.get("calls", []):
        m = meaning(c, messages)
        if m:
            found.append((c["step"], m, f"call at {c['step']}: {c['says'] or c['end']}"))
        elif m == ():
            idle += 1
            if c["moved"]:
                found.append((c["step"] + c["moved"], ("together", "policy"), f"the call at {c['step']} did its work, yet the task was not finished"))
    if ep.get("refused") and idle:
        found.append((min(ep["refused"]), ("calling",), f"{len(ep['refused'])} later calls were refused; {idle} of the calls used found nothing wrong"))
    found.sort(key=lambda f: f[0])
    one = [(c["changed"][0], c["success"]) for c in ep.get("compare", []) if len(c["changed"]) == 1]
    helped = sorted({p for p, ok in one if ok})
    ruled_out = sorted({p for p, ok in one if not ok} - set(helped))
    out = {"where": found[0][2] if found else None, "evidence": [f[2] for f in found], "helped_when_changed": helped, "no_help_when_changed": ruled_out}
    parts = sorted({p for f in found for p in f[1]})
    if len(helped) == 1:
        out.update(status="established", part=helped[0], others=[p for p in parts if p != helped[0]])
    elif not helped and len(parts) == 1 and parts[0] not in ruled_out:
        out.update(status="hypothesis", part=parts[0], others=[])
    else:                                                               # nothing, several, or comparisons that disagree
        rest = sorted(set(helped + parts) - set(ruled_out)) or sorted(set(PARTS) - set(ruled_out))
        out.update(status="undetermined", part=None, others=rest)
    out["target"] = PARTS[out["part"]] if out["part"] else None
    out["next"] = FOLLOWS[out["status"]] + ("" if out["part"] else ": run the same scene changing only one of: " + ", ".join(out["others"]))
    return out


# ------------------------------------------------------------------ two simple baselines
def last_message(ep, messages):
    """Blame what the last call said; if it said nothing was wrong or there was no call, the policy."""
    m = meaning(ep["calls"][-1], messages) if ep.get("calls") else ()
    return (m or ("policy",))[0]


def first_failure(ep, messages):
    """Blame whatever failed first. A recovery program is only called after the policy let a block fall, so this is the policy."""
    return "policy"
