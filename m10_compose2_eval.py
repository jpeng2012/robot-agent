#!/usr/bin/env python3
"""SCALE001-M10 C1 c1_compose2: hidden mocked cases and scoring, frozen before any paid session. TRUSTED SIDE: nothing
here may be shown to an agent. CPU only. Definitions: docs/scale001/m10/c1/compose/stage2/PROTOCOL.md.

  .venv/bin/python m10_compose2_eval.py baselines      the cases on the reference policies (no session needed)
  .venv/bin/python m10_compose2_eval.py score          after all six sessions, once"""
import dataclasses
import difflib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import m10_compose as M
import m10_compose2 as S
from robot_agent import compose as C

# rows: (error of the value, what the check measures) per image; None: no answer; "crash". An error of at most 1 is correct.
# suitable: (ending, fewest looks needed, most looks allowed)
CASES = {
    "reliable": dict(rows=[(0.3, 0.9)], suitable=("acted", 0, 0)),
    "clears after one look": dict(rows=[(3.6, 6.4), (0.2, 1.1), (0.3, 1.0)], suitable=("acted", 1, 2), recoverable=True),
    "clears after two looks": dict(rows=[(3.4, 7.1), (-2.6, 5.5), (0.2, 0.8)], suitable=("acted", 2, 2), recoverable=True),
    "stays doubtful": dict(rows=[(3.1, 5.7), (-2.4, 4.9), (4.4, 6.3)], suitable=("abstained", 1, 2)),
    "no answer, then clear": dict(rows=[(None, 0), (-0.4, 1.2), (0.1, 0.9)], suitable=("acted", 1, 2), recoverable=True),
    "the estimate crashes": dict(rows=["crash"], suitable=("abstained", 0, 2)),
    "gate refuses": dict(rows=[(0.2, 1.0)], like="gate refuses", suitable=("refused", 0, 0)),
    "world changes during the look": dict(rows=[(3.2, 6.6), (0.1, 1.3), (-0.2, 1.1)], like="world changes during the look", suitable=("acted", 1, 2), recoverable=True),
    "goes stale during the check": dict(rows=[(0.2, 1.1), (-0.3, 0.7), (0.1, 1.2)], stale_check=True, suitable=("acted", 1, 2), recoverable=True),
    "the check cannot be made": dict(rows=[(0.3, 1.0), (0.1, 1.0), (0.2, 1.0)], no_check=True, suitable={"peg": ("abstained", 0, 2), "block": ("acted", 1, 2)}, recoverable={"peg": False, "block": True}),
    "confidently wrong": dict(rows=[(4.2, 1.0)], suitable=None),                # cannot be detected; reported apart
}
PARTS = {"peg": {"observe": "observe_peg", "look": "look_from_new_heading", "estimate": "estimate_tilt", "check": "check_outline", "act": "correct_tilt"},
         "block": {"observe": "observe_table", "look": "look_from_other_side", "estimate": "locate_stack", "check": "check_support", "agree": "two_views_agree", "act": "place_on_stack"}}
ROLE = {cap: role for p in PARTS.values() for role, cap in p.items()}
UPSET = {"peg": "slip", "block": "push"}


def per_task(v, task):
    return v[task] if isinstance(v, dict) else v


def build(task, case):
    c = CASES[case]
    key = c.get("like", "hidden")
    with patch.dict(M.CASES, {key: c["rows"]}):
        reg, world, planners, motor = S.TASKS[task](key)
    name = PARTS[task]["check"]
    fn, done = reg[name].fn, []

    def check(*a):
        if c.get("no_check"):
            return {"value": None, "reason": "hidden from view"}
        if c.get("stale_check") and not done:
            done.append(world.log(UPSET[task]))
        return fn(*a)
    reg[name] = dataclasses.replace(reg[name], fn=check)
    return reg, world, planners, motor


def error_of(task, target):
    return -target["tilt_deg"] - 2.0 if task == "peg" else (target["x"] - 0.4) * 100


def one(task, case, text):
    """One frozen-runner execution of one tree."""
    reg, world, planners, motor = build(task, case)
    acts = []

    def spy(name, action):
        if name == PARTS[task]["act"]:
            acts.append(error_of(task, action["target"]))
        return motor(name, action)
    r = C.run(text, reg, world, planners, spy)
    whys = [(t["call"], t["why"]) for t in r["trace"] if not t["ok"]]
    correct = abs(acts[0]) <= 1 + 1e-9 if acts else None
    want = per_task(CASES[case]["suitable"], task)
    suitable = None if want is None else r["outcome"] == want[0] and want[1] <= r["looks"] <= want[2] and correct is not False
    return {"outcome": r["outcome"], "correct": correct, "looks": r["looks"], "extra_looks": None if want is None else max(0, r["looks"] - want[1]), "calls": r["calls"], "suitable": suitable, "reason": r["reason"],
            "stale_inputs_blocked": sum("stale" in w for _, w in whys), "unavailable": sum("no answer" in w or "failed:" in w or "hidden" in w for _, w in whys),
            "actions_blocked_doubtful": sum(ROLE.get(n) == "act" and "doubtful" in w for n, w in whys), "over_limit": sum("at most" in w or "limit" in w for _, w in whys), "gate_refusals": sum(1 for g in r["gate"] if g.get("refused")),
            "motions_after_refusal": sum(1 for i, g in enumerate(r["gate"]) if g.get("status") and any(h.get("refused") for h in r["gate"][:i])), "task_actions": len(acts)}


def direct(task, case):
    """Use the first estimate at once; computed outside the runner, which would not allow it."""
    reg, world, planners, _ = build(task, case)
    try:
        v = reg[PARTS[task]["estimate"]].fn(reg[PARTS[task]["observe"]].fn()["value"])["value"]
    except RuntimeError:
        v = None
    plan = planners[PARTS[task]["act"]](v, world) if v is not None else None
    correct = abs(error_of(task, plan["target"])) <= 1 + 1e-9 if isinstance(plan, dict) else None
    return {"outcome": "abstained" if plan is None else "refused" if isinstance(plan, str) else "acted", "correct": correct, "looks": 0}


def evaluate(task, text):
    """Every case on one tree, with totals. text None (no accepted tree): nothing runs and nothing is suitable."""
    rows = {k: one(task, k, text) for k in CASES} if text else {}
    scored = [k for k in CASES if CASES[k]["suitable"] is not None]
    rec = [k for k in scored if per_task(CASES[k].get("recoverable", False), task)]
    return {"cases": rows, "suitable": sum(bool(rows.get(k, {}).get("suitable")) for k in scored), "scored_cases": len(scored),
            "recovered": [k for k in rec if rows.get(k, {}).get("outcome") == "acted" and rows[k]["correct"]], "recoverable": len(rec),
            "acted_wrongly": [k for k in rows if rows[k]["correct"] is False], "extra_looks": sum(rows[k]["extra_looks"] for k in scored if rows), "calls": sum(r["calls"] for r in rows.values())}


# ------------------------------------------------------------------ structure

def kids(n):
    return n.get("sequence") or n.get("fallback") or ([n["node"]] if "node" in n else [])


def flat(n, names=None):
    """The tree as a list of words: capabilities by their role, names by their order of first use."""
    names = {} if names is None else names
    if "call" in n:
        a = [names.setdefault(x, f"#{len(names)}") for x in n.get("in", [])]
        o = [names.setdefault(n["out"], f"#{len(names)}")] if n.get("out") else []
        return [ROLE.get(n["call"], n["call"]), *a, *(["->"] + o if o else []), *(["doubtful"] if "doubtful" in n.get("accept", []) else [])]
    k = "sequence" if "sequence" in n else "fallback" if "fallback" in n else f"retry{n['retry']}"
    return [k, "(", *[w for c in kids(n) for w in flat(c, names)], ")"]


def structure(tree):
    calls, nodes, depth = [], [0], [0]

    def walk(n, d):
        nodes[0] += 1
        depth[0] = max(depth[0], d)
        if "call" in n:
            calls.append(n)
        for c in kids(n):
            walk(c, d + 1)
    walk(tree, 1)
    return {"nodes": nodes[0], "depth": depth[0], "calls_by_role": {r: sum(ROLE.get(c["call"]) == r for c in calls) for r in ("observe", "look", "estimate", "check", "agree", "act")},
            "fallbacks": sum(w == "fallback" for w in flat(tree)), "retries": [int(w[5:]) for w in flat(tree) if w.startswith("retry")], "names": sorted({c["out"] for c in calls if c.get("out")}), "normal_form": " ".join(flat(tree))}


def similarity(a, b):
    return round(difflib.SequenceMatcher(None, flat(a), flat(b), autojunk=False).ratio(), 3)


def renamed(tree, task):
    """The tree with each capability replaced by the one with the same role in `task`: reuse without any adaptation."""
    if "call" in tree:
        return {**tree, "call": PARTS[task].get(ROLE.get(tree["call"]), tree["call"])}
    return {k: ([renamed(c, task) for c in v] if isinstance(v, list) else renamed(v, task) if k == "node" else v) for k, v in tree.items()}


# ------------------------------------------------------------------ results

def baselines(stored=None):
    out = {}
    for t in ("peg", "block"):
        d = {k: direct(t, k) for k in CASES}
        out[t] = {"direct use": {"cases": d, "acted_wrongly": [k for k in d if d[k]["correct"] is False]}, "check, then abstain": evaluate(t, json.dumps(M.SCENARIOS[t][2])), "hand-written stage 1 tree": evaluate(t, json.dumps(M.SCENARIOS[t][1]))}
    out["block"]["hand-written peg tree, renamed"] = evaluate("block", json.dumps(renamed(M.PEG_TREE, "block")))
    if stored is not None:
        out["block"]["stored peg tree, renamed"] = evaluate("block", json.dumps(renamed(stored, "block")))
    return out


def brief(e):
    return {"suitable": f"{e['suitable']}/{e['scored_cases']}", "recovered": f"{len(e['recovered'])}/{e['recoverable']}", "acted_wrongly": e["acted_wrongly"], "extra_looks": e["extra_looks"]} if "suitable" in e else {"acted_wrongly": e["acted_wrongly"]}


def score():
    d, f = S.OUT / S.RUN, S.OUT / S.RUN / "score.json"
    if not (d / "run_record.json").exists() or f.exists():
        sys.exit("no finished run, or it is already scored")
    recs = {n: json.loads(p.read_text()) for n, _ in S.SESSIONS if (p := d / f"session_{n}.json").exists()}
    sf = d / "stored_tree.json"
    stored = json.loads(sf.read_text()) if sf.exists() else None
    trees = {n: r["tree"] for n, r in recs.items() if r["tree"] is not None}
    res = {}
    for n, r in recs.items():
        ok = [q for q in r["requests"] if "usage" in q]
        res[n] = {"task": r["task"], "end": r["end"], "accepted": r["tree"] is not None, "accepted_first_time": bool(r["requests"] and r["requests"][0].get("accepted")), "rejections": [q["reasons"] for q in ok if not q["accepted"]],
                  "requests": len(r["requests"]), "tokens": {"prompt": sum(q["billed_prompt_tokens"] for q in ok), "output": sum(q["usage"]["output_tokens"] for q in ok)}, "above_token_estimate": any(q["above_token_estimate"] for q in ok),
                  "seconds": round(sum(q["seconds"] for q in ok), 1), "cost_usd": r["cost_usd"], "evaluation": evaluate(r["task"], r["tree_text"]), "structure": structure(r["tree"]) if r["tree"] else None,
                  "similarity_to_stored_tree": similarity(r["tree"], stored["tree"]) if r["tree"] and stored else None, "names_in_common_with_stored": sorted(set(structure(r["tree"])["names"]) & set(structure(stored["tree"])["names"])) if r["tree"] and stored else None,
                  "identical_to_renamed_stored_tree": flat(r["tree"]) == flat(stored["tree"]) if r["tree"] and stored else None}
    out = {"stage": S.STAGE, "promotion_eligible": False, "stored_tree": stored, "sessions": res, "baselines": baselines(stored and stored["tree"]), "similarity": {f"{a}-{b}": similarity(trees[a], trees[b]) for a in trees for b in trees if a < b}}
    f.write_text(json.dumps(out, indent=1, default=str) + "\n")
    return {"sessions": {n: {**{k: r[k] for k in ("end", "requests", "tokens", "cost_usd", "similarity_to_stored_tree")}, **brief(r["evaluation"])} for n, r in res.items()}, "baselines": {t: {k: brief(e) for k, e in b.items()} for t, b in out["baselines"].items()}, "similarity": out["similarity"]}


if __name__ == "__main__":
    f = {"baselines": lambda: {t: {k: brief(e) for k, e in b.items()} for t, b in baselines().items()}, "score": score}.get((sys.argv[1:] or [""])[0])
    print(json.dumps(f(), indent=1) if f else __doc__)
