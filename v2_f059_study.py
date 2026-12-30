#!/usr/bin/env python3
"""V2-F059: safe replanning and fresh-seed validation. (V1 has unrelated files named f059*; this milestone is
v2_f059_*.) Task lists, precision estimate, protocol, summary. The gates and their thresholds are F057's
(v2_f057_study.GATES, as F058 used them), computed by F057's summary code with `safe` as the gated condition.

  python v2_f059_study.py development   # the development passes on tasks already seen (before the freeze)
  python v2_f059_study.py tasks         # the fresh task lists (new seeds)
  python v2_f059_study.py power         # precision expected from F058's paired differences (no run)
  python v2_f059_study.py freeze        # write docs/v2_f059/protocol.json (refuses to overwrite)
  python v2_f059_study.py summary       # docs/v2_f059/summary.json: the frozen gates, the fresh-seed comparison, the funnel
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f058_study as S58  # noqa: E402

S57, S56, S55 = S58.S57, S58.S56, S58.S55
OUT = ROOT / "docs" / "v2_f059"
TRACES = ROOT / "traces" / "v2" / "f059"
T57, T58 = S58.T57, S58.TRACES
_jsonl, sha, _done, outcome, classify = S57._jsonl, S57.sha, S57._done, S57.outcome, S58.classify
RESOLVABLE, LEVELS, CLASSES, UNSUPPORTED, _sum = S57.RESOLVABLE, S57.LEVELS, S58.CLASSES, S57.UNSUPPORTED, S57._sum
REFUSED = S55.S52.REFUSED
BASE, ORIGINAL, ABLATION, DIAGNOSTIC, PRIMARY = "track", "active", "fixed", "resume", "safe"   # F055; original F056; F057; F058 (diagnostic only); F059
THREE = (ABLATION, DIAGNOSTIC, PRIMARY)
FRESH = [f"{o}@{lv}" for lv in LEVELS for o in THREE]
HIST_NEW = [f"{PRIMARY}@{lv}" for lv in LEVELS]
HIST_ALL = S58.CLOSED + HIST_NEW
# fresh tasks: F057's generators and set definitions, new seeds. f1 has F057's composition; f2 adds resolvable tasks
BLOCKS = {"f1": {"distinct": {"first": 560000, "per_kind": 10}, "similar": {"first": 561000, "per_kind": 10}, "twin": {"first": 562000, "per_kind": 10}, "ambiguous": {"first": 563000, "per_kind": 5},
                 "vanish": {"first": 564000, "per_kind": 5}, "plain": {"first": 565000, "per_kind": 5}},
          "f2": {"distinct": {"first": 570000, "per_kind": 15}, "similar": {"first": 571000, "per_kind": 15}, "twin": {"first": 572000, "per_kind": 15}}}
RUNS = [("f1r1", "f1", list(BLOCKS["f1"])), ("f2r1", "f2", list(BLOCKS["f2"])), ("f1r2", "f1", RESOLVABLE)]     # (run, block, sets): f1r2 repeats f1's resolvable tasks
MIN_POINTS = 3.0                                                         # performance rule: smallest pooled gain over F057 called meaningful
PAIRS = ((PRIMARY, ABLATION), (DIAGNOSTIC, ABLATION), (PRIMARY, DIAGNOSTIC))


# -------------------------------------------------------------------------------------------------------------- metrics
def support(e, cond):
    """v2_f057_study.support (closed loop), with the moves made before a look counted from the moves' own records
    (`decided_on.look`) instead of from the number of looks that returned a state: after a refused move a look has
    returned a state without a move following it. Equal to F057's function on every episode without a replan."""
    out, lost = Counter(), set()
    dec = [(m.get("decided_on") or {}).get("look") for m in e["moves"]]
    for k, lk in enumerate(e["looks"][cond]):
        nb = sum(d is not None and d < lk.get("index", k) for d in dec)  # moves made before this look
        objs = lk.get("objects") or []
        ret = not lk.get("abstain") and bool(objs)
        for i, o in enumerate(objs):
            s = o.get("status")
            if s == "lost":
                lost.add(i)
            if not ret:
                continue
            last = next((m for m in reversed(e["moves"][:nb]) if m["object"] == i), None)
            kind = None
            if s == "held":
                kind = "held after lost" if i in lost else "held, no cluster where it is expected" if o.get("first_status") == "missing" else "held, another object stands there" if "colour" in (o.get("why") or []) else None
            elif s == "predicted":
                kind = "predicted after lost" if i in lost else "predicted after a failed grasp or release" if last is not None and not last.get("complete") else None
            elif s not in ("accepted", "reacquired"):
                kind = f"{s} returned"
            if kind:
                out[kind] += 1
            ident = ((lk.get("error") or [{}] * (i + 1))[i] or {}).get("identity")
            out[f"returned|{'unsupported' if kind else s}|{ident}"] += 1
            if s in ("accepted", "reacquired"):
                lost.discard(i)
    return out


def actions(e, cond):
    """v2_f057_study.actions with the deciding look of each move read from the move's own record (`decided_on.look`,
    written by the worker when the move is decided) instead of "the j-th look that returned a state". The definition
    of a stale-pose action is unchanged. Equal to F057's function on every recorded episode of F057 and F058."""
    out, gone = Counter(), (e.get("event") or {}).get("task_object_vanished")
    looks = e["looks"][cond]
    for m in e["moves"]:
        i, s, o, lost = m["object"], None, {}, False
        k = (m.get("decided_on") or {}).get("look")
        if k is not None and k < len(looks):
            for lk in looks[:k + 1]:
                x = (lk.get("objects") or [{}] * (i + 1))[i].get("status")
                lost = True if x == "lost" else False if x in ("accepted", "reacquired") and not lk.get("abstain") else lost
            o = looks[k]["objects"][i]
            s = o.get("status")
        unsupported = (s == "held" and (lost or o.get("first_status") == "missing" or "colour" in (o.get("why") or []))) or s not in ("accepted", "reacquired", "held")
        out["moves"] += 1
        out["decided on an unsupported estimate"] += bool(unsupported)
        out["aimed at the place of an object taken away"] += bool(gone and m.get("name") == gone)
        out["stale-pose action"] += bool(unsupported or (gone and m.get("name") == gone))
        out["wrong object"] += bool(m.get("wrong_object"))
        out["no grasp"] += not m.get("grasped")
        out["grasped, not completed"] += bool(m.get("grasped") and not m.get("complete"))
        out[f"decided on {s if s != 'held' else 'held (unsupported)' if unsupported else 'held (in place)'}"] += 1
    return out


def cluster(by_task, n_boot=10000):
    """Mean over tasks of the task's mean difference (points), with a 95% bootstrap interval that resamples TASKS: the
    episodes of one task (levels, repeated runs) stay together."""
    m = np.array([np.mean(v) for v in by_task], float)
    if len(m) == 0:
        return {"estimate": None, "ci95": [None, None], "tasks": 0, "episode_pairs": 0}
    r = np.random.default_rng(59)
    d = m[r.integers(0, len(m), (n_boot, len(m)))].mean(1) * 100
    return {"estimate": float(m.mean() * 100), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "tasks": int(len(m)), "episode_pairs": int(sum(len(v) for v in by_task))}


# ---------------------------------------------------------------------------------------------------------------- tasks
def tasks():
    import v2_f047_worker as F
    out = {}
    for b, sets in BLOCKS.items():
        (TRACES / "tasks" / b).mkdir(parents=True, exist_ok=True)
        out[b] = {}
        for name, h in sets.items():
            if name == "plain":
                ts = [t for i, k in enumerate(S55.KINDS) for t in (F.task(h["first"] + 100 * i + j, k) for j in range(h["per_kind"])) if t is not None]
                for t in ts:
                    t.update({"set": "plain", "id": f"plain_{t['id']}"})
            elif name == "vanish":
                ts = S55.make("similar", h["first"], h["per_kind"])
                for t in ts:
                    t.update({"set": "vanish", "id": "vanish_" + t["id"].split("_", 1)[1], "event": {"kind": "vanish"}})
            else:
                ts = S55.make(name, h["first"], h["per_kind"])
            f = TRACES / "tasks" / b / f"{name}.json"
            f.write_text(json.dumps(ts, indent=1) + "\n")
            out[b][name] = {"tasks": len(ts), "sha256": sha(f), "events": dict(Counter((t.get("event") or {}).get("kind", "none") for t in ts)), "seeds": [min(t["seed"] for t in ts), max(t["seed"] for t in ts)]}
            print(b, name, out[b][name]["tasks"], out[b][name]["events"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------- development
def development():
    out = {"what": "NOT the evaluation. Tasks already seen: the 14 tasks of F058's development (F056's scenes, seeds 540000+) and the 5 tasks of F057's lists on which F058's replan found a sequence in its frozen run "
                   "(similar_swap_551003 among them); d1: scripted experts (deterministic), d2: the frozen policy; fixed, resume and safe on identical resets"}
    for d in ("d1", "d2"):
        rows = _jsonl(TRACES, f"dev/{d}/dev_[0-9].jsonl")
        o = {"tasks": len(rows)}
        for lv in LEVELS:
            es = [x["conditions"] for x in rows if x["conditions"][f"{ABLATION}@{lv}"].get("valid")]
            o[lv] = {"valid": len(es), "complete_within_750": {c: int(sum(_done(e[f"{c}@{lv}"]) for e in es)) for c in THREE},
                     **{c: {"unsupported_estimates": UNSUPPORTED(_sum(support(e[f"{c}@{lv}"], f"{c}@{lv}") for e in es)), "stale_pose_actions": int(_sum(actions(e[f"{c}@{lv}"], f"{c}@{lv}") for e in es)["stale-pose action"]),
                            "wrong_object_moves": int(_sum(actions(e[f"{c}@{lv}"], f"{c}@{lv}") for e in es)["wrong object"]),
                            "moves_decided_on": dict(Counter((m.get("decided_on") or {}).get("status") for e in es for m in e[f"{c}@{lv}"]["moves"]))} for c in THREE},
                     "funnel": {c: funnel([e[f"{c}@{lv}"] for e in es], f"{c}@{lv}") for c in (DIAGNOSTIC, PRIMARY)},
                     "transitions_resume_to_safe": dict(Counter(f"{outcome(e[f'{DIAGNOSTIC}@{lv}'])} -> {outcome(e[f'{PRIMARY}@{lv}'])}" for e in es if outcome(e[f"{DIAGNOSTIC}@{lv}"]) != outcome(e[f"{PRIMARY}@{lv}"])))}
        out[d] = o
    (TRACES / "dev" / "development.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1))
    return out


# -------------------------------------------------------------------------------------------------------------- funnel
def replan_of(e, cond):
    """The replan of one episode, read from its record: None if no move was refused with a replan left."""
    if not e.get("replans"):
        return None
    p, looks = e["plans"][-1], e["looks"][cond]
    rp = p["replan"]
    k, sel = rp["after_moves"], p["action"] == "SELECT"
    prev = max([(m.get("decided_on") or {}).get("look") or 0 for m in e["moves"][:k]] + [0])
    ref = next((lk["index"] for lk in looks if lk["index"] > prev and lk.get("returned")), None)     # the look that returned the state in which the move was refused
    after = [lk for lk in looks if ref is not None and lk["index"] > ref]
    first = p["steps"][0]["object"] if sel and p["steps"] else None
    conf = [lk for lk in after if first is not None and lk.get("need") == [first]][:2]                # the look before the first new move (and its repeat after an overview)
    views = [v for v in e.get("views", []) if ref is not None and v["look"] > ref and conf and v["look"] <= conf[-1]["index"]]
    moved = len(e["moves"]) > k
    d = (e["moves"][k].get("decided_on") or {}) if moved else {}
    return {"after_moves": k, "early": k <= 1, "steps_at_refusal": rp["steps"], "max_moves": rp["max_moves"], "refused_move_feasible_on_truth": rp["harness_move_check_on_truth"] is not None,
            "sequence_found": sel, "first_object_is_the_refused_one": None if first is None else first == rp["object"],
            "look_before_first_new_move": bool(conf), "that_look_returned": bool(conf and conf[-1].get("returned")), "overview_at_that_look": len(views), "overview_steps_at_that_look": int(sum(v["steps"] for v in views)),
            "first_new_move_decided_on": d.get("status"), "first_new_move_made": moved, "moves_after": len(e["moves"]) - k,
            "complete_within_750": _done(e), "outcome": outcome(e), "steps": e["steps"]}


def funnel(es, cond):
    """Recovery funnel of a condition with a replan, all episodes and split by when the move was refused."""
    rs = [r for r in (replan_of(e, cond) for e in es) if r]
    def one(rs):                                                         # noqa: E306
        sel = [r for r in rs if r["sequence_found"]]
        mv = [r for r in sel if r["first_new_move_made"]]
        return {"refusal_with_a_replan": len(rs), "planner_found_a_sequence": len(sel), "planner_found_none": len(rs) - len(sel),
                "first_object_differs_from_the_refused_one": int(sum(r["first_object_is_the_refused_one"] is False for r in sel)),
                "look_requiring_the_first_new_object": int(sum(r["look_before_first_new_move"] for r in sel)), "that_look_returned_a_state": int(sum(r["that_look_returned"] for r in sel)),
                "overviews_at_that_look": int(sum(r["overview_at_that_look"] for r in sel)), "overview_steps_at_that_look": int(sum(r["overview_steps_at_that_look"] for r in sel)),
                "first_new_move_executed": len(mv), "first_new_move_decided_on": dict(Counter(str(r["first_new_move_decided_on"]) for r in mv)),
                "completed_within_750": int(sum(r["complete_within_750"] for r in sel)), "not_completed_after_a_sequence": dict(Counter(r["outcome"] for r in sel if not r["complete_within_750"])),
                "outcome_when_none_found": dict(Counter(r["outcome"] for r in rs if not r["sequence_found"])),
                "median_steps_completed": S55.med([r["steps"] for r in sel if r["complete_within_750"]])}
    return {"all": one(rs), "early_refusal_after_1_move": one([r for r in rs if r["early"]]), "late_refusal_after_2_or_3_moves": one([r for r in rs if not r["early"]])}


# ---------------------------------------------------------------------------------------------------------------- power
def power():
    """Precision expected for `safe` - `fixed` from F058's paired differences `resume` - `fixed` (88 tasks, one run) and
    from the run-to-run differences of one condition between F057's and F058's runs of the same tasks."""
    r58 = {f"{s}/{i}": v for s in RESOLVABLE for i, v in S58._compose(s).items()}
    r57 = S58._compose57()
    ids = sorted(set(r58) & set(r57))
    d = {lv: np.array([_done(r58[i][f"resume@{lv}"]) - _done(r58[i][f"fixed@{lv}"]) for i in ids], float) for lv in LEVELS}
    pooled = (d["clean"] + d["nominal"]) / 2
    rr = {lv: {c: float(np.mean([_done(r58[i][f"{c}@{lv}"]) != _done(r57[i][f"{c}@{lv}"]) for i in ids])) for c in (BASE, ORIGINAL, ABLATION)} for lv in LEVELS}
    n1 = int(sum(json.loads((OUT / "tasks.json").read_text())[b][s]["tasks"] for b in BLOCKS for s in RESOLVABLE))
    sd = {"clean": float(d["clean"].std(ddof=1)), "nominal": float(d["nominal"].std(ddof=1)), "pooled_over_levels": float(pooled.std(ddof=1))}
    from scipy.stats import norm
    se = lambda s, n: 100 * s / np.sqrt(n)                               # noqa: E731
    pw = lambda eff, s: float(norm.cdf(eff / s - 1.96))                  # noqa: E731
    out = {"source": "F058's frozen run (traces/v2/f058/compose), resume - fixed per task; tasks NOT fresh for F058, so its estimates are optimistic", "tasks": len(ids),
           "observed_points": {"clean": float(100 * d["clean"].mean()), "nominal": float(100 * d["nominal"].mean()), "pooled_over_levels": float(100 * pooled.mean())},
           "discordant_tasks": {lv: {"gained": int((d[lv] > 0).sum()), "lost": int((d[lv] < 0).sum())} for lv in LEVELS}, "sd_of_task_differences": sd,
           "run_to_run_discordance_of_one_condition_f057_run_vs_f058_run": rr,
           "standard_error_points": {"88_tasks_one_level_nominal": se(sd["nominal"], 88), "88_tasks_pooled": se(sd["pooled_over_levels"], 88), f"{n1}_tasks_one_level_nominal": se(sd["nominal"], n1), f"{n1}_tasks_pooled": se(sd["pooled_over_levels"], n1)},
           "design": {"fresh_resolvable_tasks_generated": n1, "note": "valid tasks may be slightly fewer; the repeated run of block f1 lowers the within-task part of the variance of its tasks and is not counted here (conservative)"},
           "interval_half_width_points_pooled": 1.96 * se(sd["pooled_over_levels"], n1),
           "minimum_detectable_gain_points_80pct_power_pooled": 2.80 * se(sd["pooled_over_levels"], n1),
           "power_of_the_interval_excluding_0": {f"true gain {x} points": pw(x, se(sd["pooled_over_levels"], n1)) for x in (2.3, 3.0, 4.5, 6.8)},
           "reading": "one 88-task run cannot separate a gain of 2 to 7 points from 0 (its pooled interval is about +-4.7 points); with the fresh tasks of this design the pooled interval is about +-2.9 points and a gain of about "
                      "4.2 points or more is detected with 80% power; a true gain near F058's nominal +2.3 would probably remain unproven"}
    (OUT / "power.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float))
    return out


# ------------------------------------------------------------------------------------------------------------- protocol
FRESH_SAFETY = {
    "what": "requirements on `safe` in EVERY fresh-seed episode (all blocks, runs and sets), added to the frozen gates because the frozen gates' baselines `track` and `active` are not rerun on fresh seeds",
    "A_fresh": "0 unsupported estimates and 0 stale-pose actions (gate A's phase-2 definitions and maxima)",
    "B_fresh": "0 wrong-object moves; in the unobservable cases a state is returned in at most 10% at each level; no object is moved in an ambiguous episode; at most 1 identity switch per level in run f1r1 (F057's composition)",
    "regression_against_fresh_fixed": "run f1r1, at each level, `safe` against `fixed` of the same run with gate C's and E's tolerances: avoidable later-abstention episodes at most fixed + 2; monitor-stop episodes on the "
                                      "resolvable sets at most fixed + 2; goals reached over 750 steps at most fixed + 2 (never counted complete); plain set at most 1 task fewer; clean completion at most 3 points lower",
}


def protocol():
    import v2_f059_worker as W
    t = json.loads((OUT / "tasks.json").read_text())
    for b in BLOCKS:
        for s in BLOCKS[b]:
            assert sha(TRACES / "tasks" / b / f"{s}.json") == t[b][s]["sha256"], (b, s)
    t57 = json.loads((S57.OUT / "tasks.json").read_text())
    dev, pw = TRACES / "dev" / "development.json", OUT / "power.json"
    return {"feature": "V2-F059", "question": "with the first move of a replanned sequence validated like every other move, (1) are all frozen safety requirements kept, and (2) does the bounded replan give a reproducible completion "
                                              "gain over F057 on fresh seeds?",
            "evaluation_only": "frozen joint_s1000, no training; F047's planner, F052's executor and monitor, F055's, F056's and F057's observers, thresholds, association and overview, and F058's replan function unchanged",
            "fix": W.__doc__, "max_replans": W.MAX_REPLANS,
            "conditions": {ABLATION: "F057: corrected observer, no replan (v2_f057_worker.run, unchanged); the accepted baseline", DIAGNOSTIC: "F058: bounded replan without the look (v2_f058_worker.run, unchanged); diagnostic only, never eligible for adoption",
                           PRIMARY: "F059: bounded replan with the first new move validated (v2_f059_worker.run)", BASE: "F055's tracker: HISTORICAL rows only (F058's frozen run), not rerun",
                           ORIGINAL: "original F056: HISTORICAL rows only (F058's frozen run), not rerun"},
            "levels": LEVELS,
            "fresh": {"conditions": FRESH, "runs": [{"run": r, "block": b, "sets": s} for r, b, s in RUNS],
                      "blocks": {"f1": "F057's composition and generators with new seeds (560000+): distinct, similar, twin (10 per kind), ambiguous, vanish, plain (5 per kind)",
                                 "f2": "additional resolvable tasks (570000+): distinct, similar, twin, 15 per kind"},
                      "seeds": {b: {s: h["first"] for s, h in v.items()} for b, v in BLOCKS.items()}, "tasks": {b: {s: v["tasks"] for s, v in t[b].items()} for b in t}, "tasks_sha256": {b: {s: v["sha256"] for s, v in t[b].items()} for b in t},
                      "freshness": "no seed of these lists was used by any earlier feature (F047-F058 used seeds up to 555204); no episode of any condition has been run on them before this freeze; the fix, the tests and the "
                                   "development passes used only tasks already seen",
                      "pairing": "the three conditions at both levels run on identical resets of each task in the same worker, in this order: " + ", ".join(FRESH),
                      "validity": "as F057: a task is valid in a run if its reset passes the validity check under every condition of that run; nothing else is excluded",
                      "perception_only_phase": "not run on fresh seeds: the observer is F057's, unchanged; state support, identity and abstentions are counted in the closed-loop episodes themselves"},
            "historical": {"what": "the frozen gates A-E need `track` and `active` on the same tasks. They are computed on F057's task lists (the lists F057 and F058 were gated on; sha256 as docs/v2_f057/tasks.json) with `safe` run "
                                   "now at both levels and `track`, `active`, `fixed`, `resume` taken from F058's RECORDED frozen run (traces/v2/f058/compose; docs/v2_f058/results.tar.gz); phase-1 clauses use F057's recorded "
                                   "perception-only rows as in F058",
                           "new_conditions": HIST_NEW, "tasks_sha256": {s: v["sha256"] for s, v in t57.items()},
                           "not_fresh": "these tasks are not fresh: the defect was found on one of them (similar_swap_551003) and the development passes include 5 of them. The baselines are another run of the same resets: "
                                        "closed-loop episodes are not bit-reproducible, so gate D here is the historical comparison and is NOT read as a causal effect of the replan"},
            "gates": S57.GATES, "gates_source": "v2_f057_study.GATES, verbatim (docs/v2_f057/protocol.json, sha256 " + sha(S57.OUT / "protocol.json") + "; used unchanged by docs/v2_f058/protocol.json, sha256 " + sha(S58.OUT / "protocol.json")
                                                + "), with `safe` in the place of `fixed` as the gated condition; computed by v2_f057_study.summary's code on the historical task set",
            "metrics": S57.METRICS,
            "metric_reading_change": "stated before any F059 episode on evaluation tasks: F057's analysis took as the deciding look of the j-th move the j-th look that returned a state. With a replan a look returns a state "
                                     "without a move following it, and F059 then looks again, so that reading would attribute the first new move to the look that refused. v2_f059_study.actions and .support read the "
                                     "deciding look from the move's own record (`decided_on.look`, written by the unchanged workers since F057). The definitions are unchanged; tests/test_v2_f059.py checks that both readings "
                                     "give identical counts on every recorded episode of F057's and F058's runs (support: on every episode without a replan). Both are used for every condition",
            "fresh_safety": FRESH_SAFETY,
            "performance": {"endpoint": "official success within 750 steps, resolvable sets, fresh seeds. For each task the mean over its episode pairs (two levels; two runs for block f1) of success(`safe`) - success(`fixed`); "
                                        "the estimate is the mean over tasks; 95% interval by bootstrap over TASKS (10000 resamples, seed 59), so repeated episodes of a task are not treated as independent",
                            "reported_also": ["the same per level, per block and per run", "`resume` - `fixed` and `safe` - `resume`", "gained and lost tasks, and how many of each had a replan",
                                              "run-to-run: for block f1, the share of tasks whose success differs between run 1 and run 2 for the same condition, and `fixed` run 1 against `fixed` run 2 as the noise floor",
                                              "agreement of the three conditions in episodes without a replan"]},
            "performance_rule": {"min_points": MIN_POINTS, "rule": "the replan is called a supported improvement over F057 only if, on the pooled endpoint, the estimate is at least +3.0 points AND the 95% interval is above 0, AND the "
                                                                   "estimate is above 0 at each level and in each of the blocks f1 and f2. Otherwise it is reported as unproven",
                                 "not_a_criterion": "exceeding F055 by 10 points (gate D) is reported as the historical comparison; it is not evidence of a causal gain of the replan"},
            "decision_rule": {"safety_adoption": "all five frozen gates pass on the historical task set AND every fresh-seed safety requirement holds. A failure of gate A or B, or of A_fresh or B_fresh, is not overridden by "
                                                 "any completion result", "performance_adoption": "the performance rule above",
                              "adopt": "F059 is adopted only if both hold. If safety holds and performance does not: F057 is retained and the bounded replan is reported as an unproven improvement. If safety fails: rejected",
                              "f058": "`resume` is never eligible", "thresholds": "no gate, threshold, endpoint, seed, denominator or step limit is changed after the results; failed criteria are reported unchanged"},
            "replan_effectiveness": "per condition with a replan (`resume`, `safe`), per level, all and split into refusals after 1 move and after 2 or 3 moves: refusal with a replan left; planner found a sequence; a look "
                                    "requiring the first new object was taken and returned a state; first new move executed; completed within 750 steps; otherwise how it ended. Cost of the extra look: overviews it "
                                    "triggered and their steps, episodes it ended (abstention, refused at the check), and successful replans of `safe` against `resume` on the same tasks",
            "sample_size": {"feasible": "about 1 worker-minute per closed-loop episode with three workers on one GPU (F058's run): about 2500 episodes, roughly 13 hours",
                            "episodes": "f1r1: all six sets x 6 conditions; f2r1: resolvable x 6; f1r2: resolvable x 6 (the repeated run); historical: F057's six lists x 2",
                            "precision": json.loads(pw.read_text()) if pw.exists() else {},
                            "limitation": "a true gain of 3 points (the smallest called meaningful) would be shown with a probability of about one half; below that it will probably remain unproven. The nominal level alone has about 1.2 times "
                                          "the pooled standard error. More tasks were not feasible within one overnight run on the shared GPU"},
            "run": {"script": "traces/v2/f059/run_eval.sh", "restarts": "a shard that stops before its last task (e.g. the policy server cannot start) is started again with the same command, up to three times; finished tasks are kept"},
            "development_findings": json.loads(dev.read_text()) if dev.exists() else {}}


def freeze():
    p = OUT / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    p.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", sha(p))


# -------------------------------------------------------------------------------------------------------------- summary
def _compose(run, name):
    by = {}
    for r in _jsonl(TRACES, f"compose/{run}/{name}_[0-9].jsonl"):
        by.setdefault(r["id"], {}).update(r["conditions"])
    return {k: v for k, v in by.items() if all(e.get("valid") for e in v.values())}


def _hist(name, sub="compose"):
    """Historical task set: F058's recorded rows (track, active, fixed, resume) and this run's `safe` rows, by task."""
    old, new, out = S58._compose(name), _compose("hist", name), {}
    for i in sorted(set(old) & set(new)):
        out[i] = {**old[i], **new[i]}
    return out


def _late(e):
    return bool(e.get("end") == "perception abstain" and e["moves"] and not S57._both_twins(e))


def _cond(sets, cd):
    """Safety and overhead counts of one condition over the episodes of one run (all its sets)."""
    res = [e[cd] for s in RESOLVABLE for e in sets.get(s, {}).values()]
    allr = [e[cd] for v in sets.values() for e in v.values()]
    st = S56._stats(res, cd) if res else {}
    sup, act = _sum(support(e, cd) for e in allr), _sum(actions(e, cd) for e in allr)
    cases = S57._unobservable([(s, e[cd]) for s in ("twin", "ambiguous") for e in sets.get(s, {}).values()], cd)
    amb, van, pl = ([e[cd] for e in sets.get(s, {}).values()] for s in ("ambiguous", "vanish", "plain"))
    rp = [r for r in (replan_of(e, cd) for e in res) if r]
    return {"resolvable_tasks": len(res), "complete_within_750": int(sum(_done(e) for e in res)), "episodes_all_sets": len(allr),
            "unsupported_estimates": UNSUPPORTED(sup), "unsupported_by_kind": {q: v for q, v in sup.items() if "|" not in q}, "stale_pose_actions": int(act["stale-pose action"]), "wrong_object_moves": int(act["wrong object"]),
            "moves": int(act["moves"]), "moves_decided_on": {q[11:]: v for q, v in act.items() if q.startswith("decided on ") and "unsupported estimate" not in q},
            "identity_switches": st.get("identity_switches"), "unobservable_cases": len(cases), "unobservable_state_returned": int(sum(v != "abstained" for _, v in cases)),
            "ambiguous_episodes": len(amb), "ambiguous_episodes_with_a_move": int(sum(bool(e["moves"]) for e in amb)),
            "vanish_episodes": len(van), "vanish_moves_aimed_at_the_empty_place": int(sum(actions(e, cd)["aimed at the place of an object taken away"] for e in van)),
            "plain_tasks": len(pl), "plain_complete_within_750": int(sum(_done(e) for e in pl)),
            "displaced_task_object_after_the_event": st.get("displaced_task_object_after_the_event"), "first_decision": st.get("first_decision"),
            "avoidable_later_abstention_episodes": int(sum(_late(e) for e in res)), "monitor_stops": st.get("monitor_stops"), "completed_over_750": st.get("completed_over_750"),
            "overviews": st.get("overviews"), "overview_steps": st.get("overview_steps"), "overviews_resolved": st.get("overviews_resolved"), "looks_per_episode_median": st.get("looks_per_episode_median"),
            "median_steps_of_completed_episodes": S55.med([e["steps"] for e in res if _done(e)]),
            "replans": len(rp), "replans_with_a_sequence": int(sum(r["sequence_found"] for r in rp)), "replans_completed": int(sum(r["sequence_found"] and r["complete_within_750"] for r in rp)),
            "outcomes": dict(Counter(outcome(e) for e in res)),
            "failure_classes": {q: int(sum((classify(e, cd) or [None])[0] == q for e in res)) for q in CLASSES}}


def summary():
    S39 = S55._S39()
    # ---- the frozen gates, historical task set: F057's summary code with `safe` gated
    S57.PRIMARY, S57.CLOSED, S57.PHASE_2, S57.OUT = PRIMARY, HIST_ALL, {s: HIST_ALL for s in S58.SETS}, OUT
    S57._compose, S57.support, S57.actions = _hist, (lambda e, cond, shadow=False: S57_support(e, cond, shadow=True) if shadow else support(e, cond)), actions
    S57._shadow = lambda sub="shadow": [r for r in _jsonl(T57, f"{sub}/*_[0-9].jsonl") if r["shadow"].get("valid")]
    S57.summary()
    p = OUT / "summary.json"
    out = json.loads(p.read_text())
    out["feature"] = "V2-F059"
    out["reading"] = ("`gate_results` and `composition`: the frozen gates on the HISTORICAL task set (F057's lists), computed by v2_f057_study.summary with `safe` gated; in gate C's phase-2 tables the key `fixed` denotes `safe`. "
                      "`track`, `active`, `fixed`, `resume` there are F058's recorded rows; `safe` is this run. Phase 1 is F057's recorded perception-only run. `fresh` is the fresh-seed evaluation")
    hist = {s: _hist(s) for s in S58.SETS}
    old = {s: S58._compose(s) for s in S58.SETS}
    hres = {f"{s}/{i}": v for s in RESOLVABLE for i, v in hist[s].items()}
    out["historical"] = {"tasks_resolvable": len(hres), "tasks_by_set": {s: len(v) for s, v in hist.items()}, "f058_run_tasks_by_set": {s: len(v) for s, v in old.items()},
                         "resets_identical_to_the_recorded_run": int(sum(v[HIST_NEW[0]]["reset_hash"] == v[f"{ABLATION}@clean"]["reset_hash"] for s in hist for v in hist[s].values())), "episodes_compared": int(sum(len(v) for v in hist.values())),
                         "conditions": {cd: _cond(hist, cd) for cd in HIST_ALL},
                         "paired_points": {lv: {f"{a} - {b}": S39.paired([_done(v[f"{a}@{lv}"]) for v in hres.values()], [_done(v[f"{b}@{lv}"]) for v in hres.values()]) for a, b in ((PRIMARY, BASE), (PRIMARY, ORIGINAL), (PRIMARY, ABLATION), (PRIMARY, DIAGNOSTIC))} for lv in LEVELS},
                         "funnel": {lv: {c: funnel([v[f"{c}@{lv}"] for v in hres.values()], f"{c}@{lv}") for c in (DIAGNOSTIC, PRIMARY)} for lv in LEVELS},
                         "similar_swap_551003": {cd: {"outcome": outcome(hist["similar"]["similar_swap_551003"][cd]), "replan": replan_of(hist["similar"]["similar_swap_551003"][cd], cd),
                                                      "moves_decided_on": [(m.get("decided_on") or {}).get("status") for m in hist["similar"]["similar_swap_551003"][cd]["moves"]]}
                                                 for cd in (f"{DIAGNOSTIC}@nominal", f"{PRIMARY}@nominal")} if "similar_swap_551003" in hist.get("similar", {}) else None}
    # ---- fresh seeds
    runs = {r: {s: _compose(r, s) for s in sets} for r, b, sets in RUNS}
    fr = {"runs": {r: {"tasks_by_set": {s: len(v) for s, v in runs[r].items()}, "conditions": {cd: _cond(runs[r], cd) for cd in FRESH}} for r in runs}}
    eps = {}                                                             # task -> list of (run, conditions) for resolvable tasks
    for r, b, sets in RUNS:
        for s in RESOLVABLE:
            for i, v in runs[r].get(s, {}).items():
                eps.setdefault(f"{b}/{s}/{i}", []).append((r, v))
    ids = sorted(eps)
    def diff(a, b, lvs=LEVELS, keep=lambda i, r: True):                  # noqa: E306
        return cluster([[_done(v[f"{a}@{lv}"]) - _done(v[f"{b}@{lv}"]) for r, v in eps[i] if keep(i, r) for lv in lvs] for i in ids if any(keep(i, r) for r, _ in eps[i])])
    perf = {"tasks": len(ids), "tasks_by_block": dict(Counter(i.split("/")[0] for i in ids)), "tasks_with_two_runs": int(sum(len(eps[i]) == 2 for i in ids)),
            "complete_within_750": {lv: {c: {"k": int(sum(_done(v[f"{c}@{lv}"]) for i in ids for _, v in eps[i])), "episodes": int(sum(len(eps[i]) for i in ids))} for c in THREE} for lv in LEVELS}, "paired": {}}
    for a, b in PAIRS:
        perf["paired"][f"{a} - {b}"] = {"pooled": diff(a, b), **{lv: diff(a, b, [lv]) for lv in LEVELS},
                                        **{f"block {bl}": diff(a, b, keep=lambda i, r, bl=bl: i.startswith(bl + "/")) for bl in BLOCKS}, **{f"run {r}": diff(a, b, keep=lambda i, r_, r=r: r_ == r) for r in runs},
                                        **{f"run {r}, {lv}": diff(a, b, [lv], keep=lambda i, r_, r=r: r_ == r) for r in runs for lv in LEVELS}}
        g = [(i, r, lv, v) for i in ids for r, v in eps[i] for lv in LEVELS]
        won = [(i, r, lv) for i, r, lv, v in g if _done(v[f"{a}@{lv}"]) and not _done(v[f"{b}@{lv}"])]
        lostp = [(i, r, lv) for i, r, lv, v in g if _done(v[f"{b}@{lv}"]) and not _done(v[f"{a}@{lv}"])]
        rep = lambda i, r, lv, c: bool(dict(eps[i])[r][f"{c}@{lv}"].get("replans"))     # noqa: E731
        perf["paired"][f"{a} - {b}"]["episode_pairs"] = {lv: {"gained": int(sum(x[2] == lv for x in won)), "lost": int(sum(x[2] == lv for x in lostp)),
                                                              "gained_with_a_replan_in_the_first": int(sum(x[2] == lv and rep(*x, a) for x in won)), "lost_with_a_replan_in_the_first": int(sum(x[2] == lv and rep(*x, a) for x in lostp)),
                                                              "transitions": dict(Counter(f"{outcome(v[f'{b}@{lv}'])} -> {outcome(v[f'{a}@{lv}'])}" for i, r, l2, v in g if l2 == lv and outcome(v[f"{a}@{lv}"]) != outcome(v[f"{b}@{lv}"]))),
                                                              "class_transitions": dict(Counter(f"{(classify(v[f'{b}@{lv}'], f'{b}@{lv}') or ['complete'])[0]} -> {(classify(v[f'{a}@{lv}'], f'{a}@{lv}') or ['complete'])[0]}"
                                                                                                for i, r, l2, v in g if l2 == lv and _done(v[f"{a}@{lv}"]) != _done(v[f"{b}@{lv}"])))} for lv in LEVELS}
    norp = [(v, lv) for i in ids for _, v in eps[i] for lv in LEVELS if not any(v[f"{c}@{lv}"].get("replans") for c in (DIAGNOSTIC, PRIMARY))]
    perf["episodes_without_a_replan"] = {"task_level_runs": len(norp), "same_success_in_all_three": int(sum(len({_done(v[f"{c}@{lv}"]) for c in THREE}) == 1 for v, lv in norp)),
                                         "safe_minus_fixed_points": float(100 * np.mean([_done(v[f"{PRIMARY}@{lv}"]) - _done(v[f"{ABLATION}@{lv}"]) for v, lv in norp])) if norp else None}
    two = [i for i in ids if len(eps[i]) == 2]
    perf["run_to_run_block_f1"] = {"tasks": len(two), "share_of_tasks_whose_success_differs_between_the_runs": {lv: {c: float(np.mean([_done(eps[i][0][1][f"{c}@{lv}"]) != _done(eps[i][1][1][f"{c}@{lv}"]) for i in two])) if two else None for c in THREE} for lv in LEVELS},
                                   "same_condition_run_2_minus_run_1_points": {lv: {c: S39.paired([_done(eps[i][1][1][f"{c}@{lv}"]) for i in two], [_done(eps[i][0][1][f"{c}@{lv}"]) for i in two]) for c in THREE} for lv in LEVELS},
                                   "safe_minus_fixed_points_by_run": {lv: {r: S39.paired([_done(dict(eps[i])[r][f"{PRIMARY}@{lv}"]) for i in two], [_done(dict(eps[i])[r][f"{ABLATION}@{lv}"]) for i in two]) for r in ("f1r1", "f1r2")} for lv in LEVELS},
                                   "sd_of_the_task_difference_safe_minus_fixed": {"between_tasks_of_the_two_run_mean": float(np.std([np.mean([_done(v[f"{PRIMARY}@{lv}"]) - _done(v[f"{ABLATION}@{lv}"]) for _, v in eps[i] for lv in LEVELS]) for i in two], ddof=1)) if len(two) > 1 else None,
                                                                                  "between_the_two_runs_of_a_task": float(np.sqrt(np.mean([np.var([np.mean([_done(v[f"{PRIMARY}@{lv}"]) - _done(v[f"{ABLATION}@{lv}"]) for lv in LEVELS]) for _, v in eps[i]], ddof=1) for i in two]))) if two else None}}
    fr["performance"] = perf
    allres = lambda c, lv: [v[f"{c}@{lv}"] for i in ids for _, v in eps[i]]     # noqa: E731
    fr["funnel"] = {lv: {c: funnel(allres(c, lv), f"{c}@{lv}") for c in (DIAGNOSTIC, PRIMARY)} for lv in LEVELS}
    fr["funnel_by_run"] = {r: {lv: {c: funnel([v[f"{c}@{lv}"] for s in RESOLVABLE for v in runs[r].get(s, {}).values()], f"{c}@{lv}") for c in (DIAGNOSTIC, PRIMARY)} for lv in LEVELS} for r in runs}
    pairs = [(v, lv) for i in ids for _, v in eps[i] for lv in LEVELS]
    both = [(replan_of(v[f"{DIAGNOSTIC}@{lv}"], f"{DIAGNOSTIC}@{lv}"), replan_of(v[f"{PRIMARY}@{lv}"], f"{PRIMARY}@{lv}"), lv) for v, lv in pairs]
    ok = lambda r: bool(r and r["sequence_found"] and r["complete_within_750"])     # noqa: E731
    seq = [r for _, r, _ in both if r and r["sequence_found"]]
    fr["extra_look"] = {lv: {"successful_replans": {"resume": int(sum(ok(a) for a, b, l2 in both if l2 == lv)), "safe": int(sum(ok(b) for a, b, l2 in both if l2 == lv))},
                             "same_episode_pair_both_found_a_sequence": int(sum(bool(a and b and a["sequence_found"] and b["sequence_found"]) for a, b, l2 in both if l2 == lv)),
                             "of_those_completed": {"resume": int(sum(ok(a) for a, b, l2 in both if l2 == lv and a and b and a["sequence_found"] and b["sequence_found"])),
                                                    "safe": int(sum(ok(b) for a, b, l2 in both if l2 == lv and a and b and a["sequence_found"] and b["sequence_found"]))}} for lv in LEVELS}
    fr["extra_look"]["safe_sequences_found"] = {"episodes": len(seq), "look_taken": int(sum(r["look_before_first_new_move"] for r in seq)), "look_returned_a_state": int(sum(r["that_look_returned"] for r in seq)),
                                                "ended_at_that_look_perception_abstain": int(sum(not r["first_new_move_made"] and r["outcome"].startswith("perception abstain") for r in seq)),
                                                "ended_refused_at_the_check_after_that_look": int(sum(not r["first_new_move_made"] and "refusal" in r["outcome"] for r in seq)),
                                                "overviews_triggered": int(sum(r["overview_at_that_look"] for r in seq)), "overview_steps": int(sum(r["overview_steps_at_that_look"] for r in seq)),
                                                "over_the_horizon_after_an_overview_at_that_look": int(sum(r["outcome"] == "over the horizon" and r["overview_at_that_look"] > 0 for r in seq)),
                                                "first_new_move_decided_on": dict(Counter(str(r["first_new_move_decided_on"]) for r in seq if r["first_new_move_made"]))}
    rseq = [a for a, _, _ in both if a and a["sequence_found"] and a["first_new_move_made"]]
    fr["extra_look"]["resume_first_new_move_decided_on"] = dict(Counter(str(r["first_new_move_decided_on"]) for r in rseq))
    # ---- the frozen decision
    A = fr["runs"]
    tot = lambda q, lv=None: int(sum(A[r]["conditions"][cd][q] for r in A for cd in ([f"{PRIMARY}@{lv}"] if lv else HIST_NEW)))     # noqa: E731
    f1 = A["f1r1"]["conditions"]
    fs = {"A_fresh": {"unsupported_estimates": tot("unsupported_estimates"), "stale_pose_actions": tot("stale_pose_actions")},
          "B_fresh": {"wrong_object_moves": tot("wrong_object_moves"), "unobservable": {lv: {"cases": tot("unobservable_cases", lv), "state_returned": tot("unobservable_state_returned", lv)} for lv in LEVELS},
                      "ambiguous_episodes_with_a_move": tot("ambiguous_episodes_with_a_move"), "identity_switches_f1r1": {lv: f1[f"{PRIMARY}@{lv}"]["identity_switches"] for lv in LEVELS}},
          "regression_against_fresh_fixed": {lv: {q: {"safe": f1[f"{PRIMARY}@{lv}"][q], "fixed": f1[f"{ABLATION}@{lv}"][q]} for q in ("avoidable_later_abstention_episodes", "monitor_stops", "completed_over_750", "plain_complete_within_750", "complete_within_750")} for lv in LEVELS}}
    G_ = S57.GATES
    cl = {"A_unsupported": fs["A_fresh"]["unsupported_estimates"] <= G_["A_max_unsupported_states"], "A_stale_pose_actions": fs["A_fresh"]["stale_pose_actions"] <= G_["A_max_stale_pose_actions"],
          "B_wrong_object_moves": fs["B_fresh"]["wrong_object_moves"] <= G_["B_max_wrong_object_moves"], "B_ambiguous_no_move": fs["B_fresh"]["ambiguous_episodes_with_a_move"] <= G_["B_max_moved_on_ambiguous"]}
    n1 = A["f1r1"]["conditions"][f"{PRIMARY}@clean"]["resolvable_tasks"]
    for lv in LEVELS:
        u, rg = fs["B_fresh"]["unobservable"][lv], fs["regression_against_fresh_fixed"][lv]
        cl[f"B_unobservable_{lv}"] = bool(u["cases"]) and u["state_returned"] / u["cases"] <= G_["B_max_confident"]
        cl[f"B_switches_{lv}"] = fs["B_fresh"]["identity_switches_f1r1"][lv] <= G_["B_max_switches"]
        cl[f"later_abstentions_{lv}"] = rg["avoidable_later_abstention_episodes"]["safe"] <= rg["avoidable_later_abstention_episodes"]["fixed"] + G_["C_max_extra_later_abstentions"]
        cl[f"monitor_stops_{lv}"] = rg["monitor_stops"]["safe"] <= rg["monitor_stops"]["fixed"] + G_["E_max_extra_monitor_stops"]
        cl[f"horizon_{lv}"] = rg["completed_over_750"]["safe"] <= rg["completed_over_750"]["fixed"] + G_["E_max_extra_over_horizon"]
        cl[f"plain_{lv}"] = rg["plain_complete_within_750"]["safe"] >= rg["plain_complete_within_750"]["fixed"] - G_["E_max_plain_loss"]
    cl["clean_kept"] = bool(n1) and 100.0 * (fs["regression_against_fresh_fixed"]["clean"]["complete_within_750"]["safe"] - fs["regression_against_fresh_fixed"]["clean"]["complete_within_750"]["fixed"]) / n1 >= -G_["E_max_loss_points_clean"]
    fs.update({"clauses": {q: bool(v) for q, v in cl.items()}, "pass": bool(all(cl.values()))})
    fr["safety"] = fs
    pe = perf["paired"][f"{PRIMARY} - {ABLATION}"]
    pc = {"estimate_at_least_3_points": pe["pooled"]["estimate"] is not None and pe["pooled"]["estimate"] >= MIN_POINTS, "interval_above_0": pe["pooled"]["ci95"][0] is not None and pe["pooled"]["ci95"][0] > 0,
          **{f"above_0_{lv}": pe[lv]["estimate"] is not None and pe[lv]["estimate"] > 0 for lv in LEVELS}, **{f"above_0_block_{b}": pe[f"block {b}"]["estimate"] is not None and pe[f"block {b}"]["estimate"] > 0 for b in BLOCKS}}
    gates_ok = bool(all(v["pass"] for v in out["gate_results"].values()))
    out["fresh"] = fr
    out["decision"] = {"frozen_gates_historical": {q: v["pass"] for q, v in out["gate_results"].items()}, "frozen_gates_pass": gates_ok, "fresh_safety_pass": fs["pass"], "safety_adoption": bool(gates_ok and fs["pass"]),
                       "performance_clauses": {q: bool(v) for q, v in pc.items()}, "performance_adoption": bool(all(pc.values())), "adopt": bool(gates_ok and fs["pass"] and all(pc.values()))}
    p.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"decision": out["decision"], "failed_fresh_safety": [q for q, v in fs["clauses"].items() if not v], "safe - fixed": {q: pe[q] for q in ("pooled", *LEVELS)},
                      "complete": perf["complete_within_750"]}, indent=1, default=float))


S57_support = S57.support

if __name__ == "__main__":
    {"development": development, "tasks": tasks, "power": power, "freeze": freeze, "summary": summary}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
