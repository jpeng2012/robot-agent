#!/usr/bin/env python3
"""V2-F058: recover nominal completion without giving up state correctness. (V1 has unrelated files named f058*; this
milestone is v2_f058_*.) Failure attribution of F057's rows, protocol, summary. The gates, their thresholds, the task
lists, the denominators and the analysis functions are F057's (v2_f057_study), used unchanged with `resume` as the
primary condition.

  python v2_f058_study.py attribution   # phase 1: docs/v2_f058/attribution.json from F057's recorded rows (no run)
  python v2_f058_study.py development   # the development passes on F056's scenes (before the freeze)
  python v2_f058_study.py freeze        # write docs/v2_f058/protocol.json (refuses to overwrite)
  python v2_f058_study.py summary       # docs/v2_f058/summary.json and the gates
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f057_study as S57  # noqa: E402

S56, S55 = S57.S56, S57.S55
OUT = ROOT / "docs" / "v2_f058"
TRACES = ROOT / "traces" / "v2" / "f058"
T57 = ROOT / "traces" / "v2" / "f057"
_jsonl, sha, _done, outcome = S57._jsonl, S57.sha, S57._done, S57.outcome
RESOLVABLE, LEVELS = S57.RESOLVABLE, S57.LEVELS
BASE, ORIGINAL, ABLATION, PRIMARY = "track", "active", "fixed", "resume"   # F055; original F056; F057 (= F058 with the replan disabled); F058
OBSERVERS = (BASE, ORIGINAL, ABLATION, PRIMARY)
CLOSED = [f"{o}@{lv}" for lv in LEVELS for o in OBSERVERS]
SETS = list(S57.HELD)
CLASSES = ["correct safety abstention", "recoverable loss of visibility with inadequate search", "excessive active-view or search cost", "reacquisition succeeded but the task did not resume",
           "incorrect controller recovery or termination", "manipulation or planning failure unrelated to object tracking", "other"]
ACTIONABLE = CLASSES[3:5]


# ---------------------------------------------------------------------------------------------------------- attribution
def classify(e, cond):
    """Primary cause (one of CLASSES) and secondary notes of an episode that did not complete within 750 steps; None if
    it did. From the episode's own record: its end, its looks (the observer's statuses), its overview and its moves."""
    lab = outcome(e)
    if lab == "complete":
        return None
    looks = e["looks"].get(cond, [])
    sec = [lab]
    if lab == "over the horizon":
        return (CLASSES[2] if e.get("views") else CLASSES[5]), sec
    if lab.startswith("perception abstain"):
        last = [o.get("status") for o in (looks[-1].get("objects") or [])] if looks else []
        if S57._both_twins(e):
            return CLASSES[0], sec + ["both identical cubes displaced: identity unobservable"]
        return CLASSES[1], sec + [f"last look: {last}", "overview taken at this abstention, not resolved" if looks and looks[-1].get("after_overview") else "no overview at this abstention (not marked uncertain, the view limit, or the step-budget rule)"]
    if lab in ("false refusal (perception)", "genuine refusal (planning)"):
        re = any(o.get("status") == "reacquired" for lk in looks for o in (lk.get("objects") or []))
        sec.append(f"refused after {len(e['moves'])} moves and {e['steps']} steps; event: {(e.get('event') or {}).get('kind')}")
        if e.get("replans"):
            sec.append("after one replan")
        return (CLASSES[3] if re else CLASSES[4]), sec
    return CLASSES[5], sec


def detail(e, cond):
    """The eight questions of the brief for one episode, from its record."""
    looks, ev = e["looks"].get(cond, []), e.get("event") or {}
    ret = [lk for lk in looks if lk.get("returned")]
    last = looks[-1] if looks else {}
    st = [o.get("status") for o in (last.get("objects") or [])]
    need = (last.get("need") or [None])[0]
    re = [lk["index"] for lk in looks for o in (lk.get("objects") or []) if o.get("status") == "reacquired" and lk.get("returned")]
    return {"end": e.get("end"), "outcome": outcome(e), "steps": e["steps"], "moves": len(e["moves"]),
            "1_last_supported_state": None if not ret else {"look": ret[-1].get("index"), "statuses": [o.get("status") for o in ret[-1]["objects"]], "support": ret[-1].get("support")},
            "2_target_at_the_end": None if need is None or need >= len(st) else st[need], "2_statuses_at_the_last_look": st, "2_event": ev.get("kind"), "2_task_object_displaced": ev.get("task_object_displaced"),
            "3_overview_attempted": bool(e.get("views")), "4_looks": len(looks), "4_overviews": len(e.get("views") or []), "4_overview_steps": int(sum(v["steps"] for v in e.get("views") or [])),
            "5_reacquired_at_looks": re, "6_ended_at_a_refused_move_after_reacquisition": bool(re) and e.get("end") == S55.S52.REFUSED,
            "7_abstained_for_a_valid_safety_reason": bool(e.get("end") == "perception abstain" and S57._both_twins(e)),
            "8_how": e.get("end"), "refusal": None if not e.get("refusals") else {"after_moves": e["refusals"][0]["after_moves"], "checks": e["refusals"][0]["checks"], "feasible_on_truth": e["refusals"][0].get("harness_move_check_on_truth") is not None},
            "replans": e.get("replans")}


def _compose57():
    sets = {s: {} for s in RESOLVABLE}
    for s in RESOLVABLE:
        for r in _jsonl(T57, f"compose/{s}_[0-9].jsonl"):
            if all(v.get("valid") for v in r["conditions"].values()):
                sets[s][r["id"]] = r["conditions"]
    return {f"{s}/{i}": v for s in RESOLVABLE for i, v in sets[s].items()}


def _classes(res, cond):
    c, by = Counter(), {}
    for i, v in sorted(res.items()):
        k = classify(v[cond], cond)
        if k:
            c[k[0]] += 1
            by[i] = {"primary": k[0], "secondary": k[1]}
    return {"not_completed": int(sum(c.values())), "by_class": {q: int(c[q]) for q in CLASSES}, "tasks": by}


def attribution():
    """Phase 1, from F057's recorded held-out rows (docs/v2_f057/results.tar.gz, traces/v2/f057/compose). Nothing is run."""
    res = _compose57()
    n = len(res)
    out = {"source": "traces/v2/f057/compose (F057's frozen held-out run, commit 0dfe2e1)", "tasks": n, "classes": CLASSES, "by_condition": {}}
    for lv in LEVELS:
        for o in (BASE, ORIGINAL, ABLATION):
            cd = f"{o}@{lv}"
            out["by_condition"][cd] = {q: v for q, v in _classes(res, cd).items() if q != "tasks" or o == ABLATION}
    f = f"{ABLATION}@nominal"
    cl = out["by_condition"][f]
    k = {o: int(sum(_done(v[f"{o}@nominal"]) for v in res.values())) for o in (BASE, ORIGINAL, ABLATION)}
    need = next(x for x in range(n + 1) if 100.0 * (x - k[BASE]) / n >= S57.GATES["D_min_gain_points_nominal"])
    out["nominal"] = {"complete": k, "of": n, "gate_D_needs_at_least": need, "short_by": need - k[ABLATION],
                      "maximum_gain_if_the_class_were_resolved": {q: {"tasks": cl["by_class"][q], "points": round(100.0 * cl["by_class"][q] / n, 1)} for q in CLASSES},
                      "actionable_without_new_evidence": {"classes": ACTIONABLE, "tasks": int(sum(cl["by_class"][q] for q in ACTIONABLE))}}
    paired = {}
    for i, v in sorted(res.items()):
        if not _done(v[f]) and (_done(v[f"{BASE}@nominal"]) or _done(v[f"{ORIGINAL}@nominal"])):
            paired[i] = {"track": outcome(v[f"{BASE}@nominal"]), "active": outcome(v[f"{ORIGINAL}@nominal"]), "class": cl["tasks"][i], **detail(v[f], f)}
    out["fixed_fails_where_track_or_active_completes_nominal"] = paired
    out["refusals_nominal_fixed"] = {i: detail(v[f], f) for i, v in sorted(res.items()) if v[f].get("end") == S55.S52.REFUSED}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "attribution.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"nominal": out["nominal"], "paired": {i: (p["outcome"], p["track"], p["active"], p["class"]["primary"]) for i, p in paired.items()}}, indent=1))


# ---------------------------------------------------------------------------------------------------------- development
def development():
    out = {"what": "NOT the frozen evaluation. The 14 tasks of F056's held-out scenes (seeds 540000+) on which F057's corrected observer ended at a refused move in F057's development pass c1; "
                   "d1: scripted experts (deterministic), d2: the frozen policy; `fixed` (F057) against `resume` on identical resets"}
    for d in ("d1", "d2"):
        rows = _jsonl(TRACES, f"dev/{d}/refusal_[0-9].jsonl")
        o = {"tasks": len(rows)}
        for lv in LEVELS:
            f, r = f"{ABLATION}@{lv}", f"{PRIMARY}@{lv}"
            es = [x["conditions"] for x in rows if x["conditions"][f].get("valid")]
            rp = [e[r] for e in es if e[r].get("replans")]
            o[lv] = {"valid": len(es), "complete_within_750": {"fixed": int(sum(_done(e[f]) for e in es)), "resume": int(sum(_done(e[r]) for e in es))},
                     "fixed_refused": int(sum(e[f].get("end") == S55.S52.REFUSED for e in es)), "resume_replans": len(rp),
                     "replan_result": dict(Counter(e["plans"][-1]["action"] if len(e["plans"]) > 1 else "none" for e in rp)), "after_a_replan": dict(Counter(outcome(e) for e in rp)),
                     "transitions": dict(Counter(f"{outcome(e[f])} -> {outcome(e[r])}" for e in es if outcome(e[f]) != outcome(e[r]))),
                     "identical_records_without_a_replan": int(sum(e[f]["steps"] == e[r]["steps"] and e[f]["end"] == e[r]["end"] for e in es if not e[r].get("replans"))),
                     "episodes_without_a_replan": int(sum(not e[r].get("replans") for e in es)),
                     "unsupported_estimates_resume": S57.UNSUPPORTED(S57._sum(S57.support(e[r], r) for e in es)), "stale_pose_actions_resume": int(S57._sum(S57.actions(e[r], r) for e in es)["stale-pose action"]),
                     "wrong_object_moves_resume": int(S57._sum(S57.actions(e[r], r) for e in es)["wrong object"])}
        out[d] = o
    (TRACES / "dev" / "development.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------------------------------------------------- protocol
def protocol():
    import v2_f058_worker as W
    t57 = json.loads((S57.OUT / "tasks.json").read_text())
    for s in SETS:
        assert sha(T57 / "tasks" / f"{s}.json") == t57[s]["sha256"], s
    dev, att = TRACES / "dev" / "development.json", OUT / "attribution.json"
    return {"feature": "V2-F058", "question": "does one bounded replan at a refused move recover nominal completion while keeping F057's state correctness, identity safety and tracking reliability?",
            "evaluation_only": "frozen joint_s1000, no training; F047's planner, F052's executor and monitor, F055's, F056's and F057's observers, thresholds, association and overview unchanged",
            "intervention": W.__doc__, "max_replans": W.MAX_REPLANS,
            "conditions": {BASE: "F055's tracker (v2_f057_worker.run, unchanged)", ORIGINAL: "original F056 combined observer (v2_f057_worker.run, unchanged; diagnostic)",
                           ABLATION: "F057's corrected observer (v2_f057_worker.run, unchanged): F058 with the replan disabled, the ablation of phase 5", PRIMARY: "F057's corrected observer with one bounded replan (v2_f058_worker.run)"},
            "levels": LEVELS, "tasks": {"what": "F057's held-out task lists, the same files (traces/v2/f057/tasks; sha256 as in docs/v2_f057/tasks.json)", "sha256": {s: t57[s]["sha256"] for s in SETS},
                                        "validity": "as F057: a task is valid if its reset passes the validity check under every condition; denominators follow from that rule and are not otherwise chosen"},
            "not_fresh": "these tasks are NOT fresh for F058: F057 was evaluated on them and phase 1 of F058 (the attribution, attribution.json) read their recorded episodes; the intervention was chosen from that reading. "
                         "It was developed and first run on other scenes (F056's, seeds 540000+). No F058 episode was run on these tasks before this freeze",
            "phase_1_perception": "not rerun: the observer of `resume` is F057's corrected observer, unchanged, and perception-only runs are deterministic; F057's phase-1 rows (traces/v2/f057/shadow) are used for the phase-1 clauses of gates A, B and C",
            "phase_2": {"sets": SETS, "conditions": CLOSED, "runs": "all four observers at both levels on identical resets in the same run (as F057's protocol); one run per condition"},
            "gates": S57.GATES, "gates_source": "v2_f057_study.GATES, verbatim (docs/v2_f057/protocol.json, sha256 " + sha(S57.OUT / "protocol.json") + "), with `resume` in the place of `fixed` as the gated condition in phase 2; "
                                                "`track` and `active` are the baselines as there. Every clause, threshold, denominator and interval is computed by v2_f057_study.summary's code",
            "gate_D_reading": "gate D is computed on this run's own `track`, `active` and `resume` rows (paired, identical resets), as F057's protocol computes it. The same differences against F057's RECORDED `track` and `active` rows "
                              "are reported next to it and do not decide the gate (closed-loop episodes are not bit-reproducible, so the recorded rows are a different draw)",
            "metrics": S57.METRICS, "added_reports": ["replans: episodes with one, the planner's answer, the outcome after", "paired transitions `fixed` -> `resume` (successes gained and lost, by outcome)",
                                                       "agreement of `fixed` and `resume` in the episodes without a replan (run-to-run noise of the same code path)", "failure classes of phase 1 for every condition",
                                                       "completions against F057's recorded rows"],
            "ablation": "`fixed` in the same run is F058 with the mechanism disabled: v2_f058_worker.run is v2_f057_worker.run plus the lines marked `# F058` (tests/test_v2_f058.py compares the sources)",
            "decision_rule": "adopt only if all five gates pass; a completion gain does not override a failure of gate A or B; a failed gate is reported unchanged",
            "attribution": json.loads(att.read_text())["nominal"] if att.exists() else {}, "development_findings": json.loads(dev.read_text()) if dev.exists() else {}}


def freeze():
    p = OUT / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", sha(p))


# -------------------------------------------------------------------------------------------------------------- summary
def _compose(name, sub="compose"):
    by = {}
    for r in _jsonl(TRACES, f"{sub}/{name}_[0-9].jsonl"):
        by.setdefault(r["id"], {}).update(r["conditions"])
    return {k: v for k, v in by.items() if all(e.get("valid") for e in v.values())}


def summary():
    S39 = S55._S39()
    S57.PRIMARY, S57.CLOSED, S57.PHASE_2, S57.OUT = PRIMARY, CLOSED, {s: CLOSED for s in SETS}, OUT        # F057's summary code, with `resume` gated
    S57._compose = _compose                                              # phase 2: this run's rows
    S57._shadow = lambda sub="shadow": [r for r in _jsonl(T57, f"{sub}/*_[0-9].jsonl") if r["shadow"].get("valid")]     # phase 1: F057's rows (protocol)
    S57.summary()
    p = OUT / "summary.json"
    out = json.loads(p.read_text())
    out["feature"] = "V2-F058"
    out["reading"] = "computed by v2_f057_study.summary with `resume` as the gated condition. In gate C's phase-2 tables the key `fixed` therefore denotes `resume`; phase 1 is F057's corrected observer (F057's rows)"
    sets = {s: _compose(s) for s in SETS}
    res = {f"{s}/{i}": v for s in RESOLVABLE for i, v in sets[s].items()}
    ids = sorted(res)
    r57 = _compose57()
    pair = lambda a, b: S39.paired([_done(x) for x in a], [_done(x) for x in b])     # noqa: E731
    ext = {"tasks": len(ids), "same_tasks_as_f057": ids == sorted(r57)}
    for lv in LEVELS:
        f, r, t, o = (f"{x}@{lv}" for x in (ABLATION, PRIMARY, BASE, ORIGINAL))
        allr = [v for s in SETS for v in sets[s].values()]
        rp = [(i, res[i][r]) for i in ids if res[i][r].get("replans")]
        gained = sorted(i for i in ids if _done(res[i][r]) and not _done(res[i][f]))
        lost = sorted(i for i in ids if _done(res[i][f]) and not _done(res[i][r]))
        norp = [i for i in ids if not res[i][r].get("replans")]
        ext[lv] = {
            "complete_within_750": {x: int(sum(_done(res[i][f"{x}@{lv}"]) for i in ids)) for x in OBSERVERS},
            "paired_points": {f"{a} - {b}": pair([res[i][f"{a}@{lv}"] for i in ids], [res[i][f"{b}@{lv}"] for i in ids]) for a, b in ((PRIMARY, BASE), (PRIMARY, ORIGINAL), (PRIMARY, ABLATION), (ABLATION, BASE), (ORIGINAL, BASE))},
            "replans": {"episodes": len(rp), "planner_answer": dict(Counter(e["plans"][-1]["action"] for _, e in rp)), "outcome_after": dict(Counter(outcome(e) for _, e in rp)),
                        "moves_after_the_replan": S55.med([len(e["moves"]) - e["plans"][-1]["replan"]["after_moves"] for _, e in rp if e["plans"][-1]["action"] == "SELECT"]),
                        "tasks": {i: {"fixed": outcome(res[i][f]), "resume": outcome(e), "replan_after_moves": e["plans"][-1]["replan"]["after_moves"], "answer": e["plans"][-1]["action"], "steps": e["steps"],
                                      "refused_move_feasible_on_truth": e["plans"][-1]["replan"]["harness_move_check_on_truth"] is not None} for i, e in rp},
                        "all_sets_episodes": int(sum(bool(v[r].get("replans")) for v in allr))},
            "ablation_fixed_to_resume": {"gained": gained, "lost": lost, "gained_with_a_replan": [i for i in gained if res[i][r].get("replans")], "lost_with_a_replan": [i for i in lost if res[i][r].get("replans")],
                                         "transitions": dict(Counter(f"{outcome(res[i][f])} -> {outcome(res[i][r])}" for i in ids if outcome(res[i][f]) != outcome(res[i][r]))),
                                         "class_transitions": dict(Counter(f"{(classify(res[i][f], f) or ['complete'])[0]} -> {(classify(res[i][r], r) or ['complete'])[0]}" for i in ids if _done(res[i][f]) != _done(res[i][r]))),
                                         "without_a_replan": {"episodes": len(norp), "same_outcome": int(sum(outcome(res[i][f]) == outcome(res[i][r]) for i in norp)), "resume_only_complete": int(sum(_done(res[i][r]) and not _done(res[i][f]) for i in norp)),
                                                              "fixed_only_complete": int(sum(_done(res[i][f]) and not _done(res[i][r]) for i in norp))},
                                         "fixed_ended_at_a_refused_move": int(sum(res[i][f].get("end") == S55.S52.REFUSED for i in ids))},
            "failure_classes": {x: {q: v for q, v in _classes(res, f"{x}@{lv}").items() if q != "tasks"} for x in OBSERVERS},
            "failure_classes_resume_tasks": _classes(res, r)["tasks"],
            "recovery_steps": {"median_steps_of_completed_episodes": {x: S55.med([res[i][f"{x}@{lv}"]["steps"] for i in ids if _done(res[i][f"{x}@{lv}"])]) for x in OBSERVERS},
                               "median_steps_of_episodes_completed_after_a_replan": S55.med([e["steps"] for _, e in rp if _done(e)])},
            "against_f057s_recorded_rows": {"recorded_complete": {x: int(sum(_done(r57[i][f"{x}@{lv}"]) for i in ids)) for x in (BASE, ORIGINAL, ABLATION)},
                                            "resume_minus_recorded_track": pair([res[i][r] for i in ids], [r57[i][t] for i in ids]), "resume_minus_recorded_active": pair([res[i][r] for i in ids], [r57[i][o] for i in ids]),
                                            "resume_minus_recorded_fixed": pair([res[i][r] for i in ids], [r57[i][f] for i in ids]),
                                            "same_condition_this_run_minus_recorded": {x: pair([res[i][f"{x}@{lv}"] for i in ids], [r57[i][f"{x}@{lv}"] for i in ids]) for x in (BASE, ORIGINAL, ABLATION)}}}
    out["f058"] = ext
    p.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({lv: {q: ext[lv][q] for q in ("complete_within_750", "paired_points")} for lv in LEVELS}, indent=1))


if __name__ == "__main__":
    {"attribution": attribution, "development": development, "freeze": freeze, "summary": summary}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
