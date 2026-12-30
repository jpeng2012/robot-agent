#!/usr/bin/env python3
"""SCALE001-M10 C1 stage c1_reuse1: scoring. TRUSTED SIDE: never shown to an agent or imported by m10_reuse. CPU only.
Situations and scoring are c1_compose3's (m10_compose3_eval), unchanged; here they run on the new task.

  .venv/bin/python m10_reuse_eval.py baselines       reference trees on the new task
  .venv/bin/python m10_reuse_eval.py score           after the run, once"""
import json
import sys

import m10_compose2_eval as E2
import m10_compose3_eval as E
import m10_reuse as R
import m10_tree as T
from robot_agent import compose_feedback as F

E2.ROLE.update({"observe_wall": "observe", "look_from_new_spot": "look", "locate_hook": "estimate", "read_handle": "estimate", "check_hook": "check", "check_handle": "check", "hang_mug": "act"})
D = ["use", "doubtful"]
LOOK, ACT = {"call": "look_from_new_spot"}, {"call": "hang_mug"}


def values(view, tag):
    return [{"call": "locate_hook", "in": [view], "out": f"h{tag}", "accept": D}, {"call": "read_handle", "in": [view], "out": f"a{tag}", "accept": D}]


def checks(tag, view, hook, angle):
    return [{"call": "check_hook", "in": [f"h{tag}", view], "out": hook}, {"call": "check_handle", "in": [f"a{tag}", view], "out": angle}]


def hang(hook, angle):
    return {**ACT, "in": [hook, angle]}


CHECK_ONLY = {"sequence": [{"call": "observe_wall", "out": "v"}, *values("v", 1), *checks(1, "v", "hook", "angle"), hang("hook", "angle")]}
HAND = {"sequence": [{"fallback": [{"sequence": [{"call": "observe_wall", "out": "v0"}, *values("v0", 0), *checks(0, "v0", "hook", "angle")]},
                                   {"retry": 1, "node": {"sequence": [{**LOOK, "out": "v1"}, *values("v1", 1), *checks(1, "v1", "hook", "angle")]}}]}, hang("hook", "angle")]}


def copied(tree):
    """The stored block tree with its names replaced and each estimate and check doubled for the second value: reuse without
    any other adaptation. None if it is not of the expected kind."""
    def walk(n):
        if "call" not in n:
            return [{k: [c for x in v for c in walk(x)] if isinstance(v, list) else walk(v)[0] if k == "node" else v for k, v in n.items()}]
        c = n["call"]
        if c in ("observe_table", "look_from_other_side"):
            return [{"call": "observe_wall" if c == "observe_table" else "look_from_new_spot", "out": n["out"]}]
        if c == "locate_stack":
            return [{"call": x, "in": n["in"], "out": f"{n['out']}_{t}", "accept": D} for x, t in (("locate_hook", "h"), ("read_handle", "a"))]
        if c == "check_support":
            p, v = n["in"]
            return [{"call": x, "in": [f"{p}_{t}", v], "out": f"{n['out']}_{t}"} for x, t in (("check_hook", "h"), ("check_handle", "a"))]
        return [hang(f"{n['in'][0]}_h", f"{n['in'][0]}_a")]
    return walk(tree)[0]


def evaluate(text):
    e = E.evaluate(R.TASK, text, registry=R.registry)
    if text:                                                     # how often a value or check was lost because the robot had driven in between
        e["lost_by_looking"] = sum("stale: base_move" in x.get("why", "") for s in E.EVALUATION for x in F.trial(text, R.mug(), s, T.LOOK_EVENTS)["trace"])
    return e


def brief(e):
    return {**E.brief(e), "calls": e["calls"], "lost_by_looking": e.get("lost_by_looking")}


def practice(text):
    _, runs = F.report(text, R.mug(), look_events=T.LOOK_EVENTS)
    return {"missed": [k for k, r in runs.items() if r["missed"]], "wrong": [k for k, r in runs.items() if r["correct"] is False]}


def baselines():
    out = {}
    for k, t in (("check, then abstain", CHECK_ONLY), ("hand-written tree", HAND), ("stored tree, copied without adaptation", copied(json.loads(R.stored()[2])))):
        out[k] = {"evaluation": brief(evaluate(json.dumps(t))), "practice": practice(json.dumps(t))}
    return out


def score():
    """Once, after the run. Every saved version is scored; the final one of a valid session is the result."""
    d = R.OUT / R.RUN
    if not (d / "run_record.json").exists() or (d / "score.json").exists():
        sys.exit("no finished run, or it is already scored")
    source, out = json.loads(R.stored()[2]), {}
    for name in R.names():
        f = d / name / "tree_record.json"
        r = json.loads(f.read_text()) if f.exists() else {"valid": False, "invalid_because": ["no record"]}
        row = out[name] = {k: r.get(k) for k in ("valid", "invalid_because", "final_version", "versions", "requests", "output_tokens", "cost_usd", "revised_after_report")}
        row["each_version"], clean = [], None
        for p in sorted((d / name / "programs").glob("v*.py")) if f.exists() else ():
            text, tree = p.read_text(), json.loads(p.read_text())
            pr = practice(text)
            turn = next(x["turn"] for x in r["feedback"] if f"v{x['version']}" == p.stem)
            clean = clean or (turn if not pr["missed"] and not pr["wrong"] else None)
            s, o = E2.structure(tree), E2.structure(source)
            row["each_version"].append({"version": p.stem, "saved_in_reply": turn, "practice": pr, "evaluation": evaluate(text), "similarity_to_stored": E2.similarity(tree, source), "names_shared_with_stored": sorted(set(s["names"]) & set(o["names"])),
                                        "structure": {k: s[k] for k in ("nodes", "depth", "calls_by_role", "fallbacks", "retries")}})
        row["first_clean_in_practice_in_reply"] = clean
        row["final"] = next((v["evaluation"] for v in row["each_version"] if r["valid"] and v["version"] == f"v{r['final_version']}"), None)
        row["first"] = row["each_version"][0]["evaluation"] if row["each_version"] else None
    arms = {}
    for arm in ("scratch", "reuse"):
        ok = [x for n, x in out.items() if n.endswith(arm) and x["valid"]]
        arms[arm] = {"valid_sessions": len(ok), "right_actions_first": [x["first"]["right_actions"] for x in ok], "right_actions_final": [x["final"]["right_actions"] for x in ok], "wrong_actions_final": sum(len(x["final"]["wrong_actions"]) for x in ok),
                     "first_clean_in_practice_in_reply": [x["first_clean_in_practice_in_reply"] for x in ok], **{k: sum(x[k] for x in ok) for k in ("requests", "versions", "output_tokens", "cost_usd")}}
    res = {"arms": arms, "sessions": out, "baselines": baselines(), "promotion_eligible": False}
    (d / "score.json").write_text(json.dumps(res, indent=1) + "\n")
    return arms


if __name__ == "__main__":
    f = {"baselines": baselines, "score": score}.get((sys.argv[1:] or [""])[0])
    print(json.dumps(f(), indent=1) if f else __doc__)
