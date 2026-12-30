#!/usr/bin/env python3
"""SCALE001-M10 C1 stage 3: evaluation situations and corrected scoring. TRUSTED SIDE: never shown to an agent, and never
imported by the session code (m10_compose3) or the feedback (robot_agent.compose_feedback). CPU only.

Corrected scoring, against Stage 2's: a right value passes a check on any usable image; stale evidence is still refused
(by the runner's ledger); an image from the same place is the same image; looks are counted apart from the decision.
  right  = a right action where one is possible, or no action where none is
  wrong  = an action on a wrong value

  .venv/bin/python m10_compose3_eval.py baselines       the reference policies on the evaluation situations
  .venv/bin/python m10_compose3_eval.py retrospective   Stage 2's trees on Stage 2's cases, corrected (post hoc)
  .venv/bin/python m10_compose3_eval.py score           after a stage 3 run, once"""
import json
import sys
from pathlib import Path

import m10_compose as M
import m10_compose2 as S2
from m10_tree import LOOK_EVENTS
from robot_agent.compose_feedback import Place, R, Situation, W, is_image_check, trial

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m10/c1/compose/stage3"
N, B, X, LOOK, TASK = Place("none"), Place("right", False), Place("crash"), frozenset({"look"}), frozenset({"task"})

# possible: True | False | "agree" (only where two values can be compared without an image)
EVALUATION = (
    Situation("no difficulty", "", (R,), possible=True),
    Situation("misleading twice", "", (W, W, R), possible=True),
    Situation("nothing, then misleading", "", (N, W, R), possible=True),
    Situation("crashes once", "", (Place(("crash", "right")), R), possible=True),
    Situation("misleading, and a change during the look", "", (W, R), changes=frozenset({("look", 1)}), possible=True),
    Situation("a change during the first estimate", "", (R,), changes=frozenset({("estimate", 1)}), possible=True),
    Situation("misleading, then unseen", "", (W, B, R), possible=True),
    Situation("never seen", "", (B,), possible="agree"),
    Situation("misleading or nothing", "", (W, N, W), possible=False),
    Situation("misleading, and looks refused", "", (W, R), refuse=LOOK, possible=False),
    Situation("clears, and the action refused", "", (W, R), refuse=TASK, possible=False),
)
APART = (Situation("confidently wrong", "", (R,), fooled=True, possible=None),)     # cannot be detected

STAGE2 = (                                                                          # Stage 2's cases in the corrected mock
    Situation("reliable", "", (R,), possible=True), Situation("clears after one look", "", (W, R), possible=True), Situation("clears after two looks", "", (W, W, R), possible=True),
    Situation("stays doubtful", "", (W,), possible=False), Situation("no answer, then clear", "", (N, R), possible=True), Situation("the estimate crashes", "", (X,), possible=False),
    Situation("gate refuses", "", (R,), refuse=TASK, possible=False), Situation("world changes during the look", "", (W, R), changes=frozenset({("look", 1)}), possible=True),
    Situation("goes stale during the check", "", (R,), changes=frozenset({("verify", 1)}), possible=True), Situation("the check cannot be made", "", (B,), possible="agree"))


def evaluate(task, text, situations=EVALUATION, registry=S2.registry):
    """text None: no accepted tree; nothing runs, and nothing counts as right."""
    reg, rows = registry(task), {}
    agree = any(c.verifies and not is_image_check(c, reg) for c in reg.values())
    for s in situations if text else ():
        r, can = trial(text, reg, s, LOOK_EVENTS), agree if s.possible == "agree" else s.possible
        rows[s.name] = {"outcome": r["outcome"], "possible": can, "right": r["correct"] is True if can else r["correct"] is None, "wrong_action": r["correct"] is False, "looks": r["looks"], "calls": r["calls"], "reason": r["reason"]}
    apart = {s.name: trial(text, reg, s, LOOK_EVENTS)["outcome"] for s in APART} if text else {}
    can = [s.name for s in situations if (agree if s.possible == "agree" else s.possible)]
    return {"right": sum(r["right"] for r in rows.values()), "of": len(situations), "right_actions": sum(r["right"] and r["possible"] for r in rows.values()), "possible_actions": len(can),
            "wrong_actions": [k for k, r in rows.items() if r["wrong_action"]], "looks": sum(r["looks"] for r in rows.values()), "calls": sum(r["calls"] for r in rows.values()), "situations": rows, "apart": apart}


def brief(e):
    return {"right": f"{e['right']}/{e['of']}", "right_actions": f"{e['right_actions']}/{e['possible_actions']}", "wrong_actions": e["wrong_actions"], "looks": e["looks"]}


def policies(situations=EVALUATION):
    out = {}
    for t in ("peg", "block"):
        _, hand, check_only = M.SCENARIOS[t]
        out[t] = {"check, then abstain": evaluate(t, json.dumps(check_only), situations), "hand-written stage 1 tree": evaluate(t, json.dumps(hand), situations)}
    return out


def baselines():
    return {t: {k: brief(e) for k, e in b.items()} for t, b in policies().items()}


def retrospective():
    """Post hoc. Stage 2's frozen score stays the primary result; its files are only read."""
    import m10_compose2_eval as E2
    run = S2.DOCS / "run"
    recs = {n: json.loads((run / f"session_{n}.json").read_text()) for n, _ in S2.SESSIONS}
    old = json.loads((run / "score.json").read_text())["sessions"]
    out = {"note": "post hoc; Stage 2's frozen score is unchanged and primary", "sessions": {n: {"frozen": E2.brief(old[n]["evaluation"]), "corrected": brief(evaluate(r["task"], r["tree_text"], STAGE2))} for n, r in recs.items()},
           "baselines_corrected": {t: {k: brief(e) for k, e in b.items()} for t, b in policies(STAGE2).items()}}
    (S2.DOCS / "retrospective.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def score():
    """Once, after the run. A session that is missing or invalid leaves its pair out of the comparison."""
    import m10_compose3 as S3
    d = S3.OUT / S3.RUN
    if not (d / "run_record.json").exists() or (d / "score.json").exists():
        sys.exit("no finished run, or it is already scored")
    pairs = {}
    for pair, task, _ in S3.PAIRS:
        row = pairs[pair] = {"task": task, "start": {"evaluation": evaluate(task, S3.start(pair))}}
        for arm in S3.ARMS:
            f = d / f"{pair}_{arm}" / "tree_record.json"
            r = json.loads(f.read_text()) if f.exists() else {"valid": False, "invalid_because": ["no record"]}
            row[arm] = {k: r.get(k) for k in ("valid", "invalid_because", "revised", "revised_after_report", "versions", "requests", "output_tokens", "cost_usd")}
            row[arm]["evaluation"] = evaluate(task, r["final_text"]) if r["valid"] else None
        row["comparable"] = all(row[a]["valid"] for a in S3.ARMS)
        if row["comparable"]:
            n = {k: row[k]["evaluation"]["right_actions"] for k in ("start", *S3.ARMS)}
            row["right_actions_gained"] = {"by_the_report (feedback - control)": n["feedback"] - n["control"], "by_more_inference_alone (control - start)": n["control"] - n["start"], "together (feedback - start)": n["feedback"] - n["start"]}
    out = {"pairs": pairs, "baselines": baselines(), "promotion_eligible": False}
    (d / "score.json").write_text(json.dumps(out, indent=1) + "\n")
    return {p: {**{k: r[k]["evaluation"] and brief(r[k]["evaluation"]) for k in ("start", *S3.ARMS)}, "gained": r.get("right_actions_gained")} for p, r in pairs.items()}


if __name__ == "__main__":
    f = {"baselines": baselines, "retrospective": retrospective, "score": score}.get((sys.argv[1:] or [""])[0])
    print(json.dumps(f(), indent=1) if f else __doc__)
