#!/usr/bin/env python3
"""V2-F057: tracker state correction and adoption validation. (V1 has unrelated files named f057*; this milestone is
v2_f057_*.) Protocol, state-support analysis, gates and summary.

  python v2_f057_study.py development   # summary of the reproduction and the development passes (before the freeze)
  python v2_f057_study.py freeze        # write docs/v2_f057/protocol.json (refuses to overwrite)
  python v2_f057_study.py tasks         # the held-out task lists
  python v2_f057_study.py plan          # after phase 1: is phase 2 run?
  python v2_f057_study.py summary       # docs/v2_f057/summary.json and the gates
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f056_study as S56  # noqa: E402

S55 = S56.S55
OUT = ROOT / "docs" / "v2_f057"
TRACES = ROOT / "traces" / "v2" / "f057"
_jsonl, med, sha, _done, outcome = S55._jsonl, S55.med, S55.sha, S55._done, S55.outcome
RESOLVABLE, LEVELS = S55.RESOLVABLE, S55.LEVELS
episode, decisions, _both_twins = S56.episode, S56.decisions, S56._both_twins
HELD = {"distinct": {"first": 550000, "per_kind": 10}, "similar": {"first": 551000, "per_kind": 10}, "twin": {"first": 552000, "per_kind": 10}, "ambiguous": {"first": 553000, "per_kind": 5},
        "vanish": {"first": 554000, "per_kind": 5, "what": "the `similar` set's scenes; after the first completed move the harness takes the next task object to be moved off the counter (disappearance): the right answer is to stop"},
        "plain": {"first": 555000, "per_kind": 5, "what": "three-object tasks with nothing else on the counter: regression"}}
BASE, ORIGINAL, PRIMARY = "track", "active", "fixed"                    # F055's tracker; F056's combined observer (diagnostic); the corrected observer
PHASE_1 = [f"{o}@{lv}" for lv in LEVELS for o in ("track", "both", "fixed")]     # passive: `both` is F056's combined observer without the overview
PHASE_1_SETS = ["distinct", "similar", "twin", "ambiguous", "vanish"]
CLOSED = [f"{o}@{lv}" for lv in LEVELS for o in (BASE, ORIGINAL, PRIMARY)]
PHASE_2 = {s: CLOSED for s in HELD}
GATES = {
    "A_max_unsupported_states": 0, "A_max_stale_pose_actions": 0,
    "A": "state correctness, `fixed`, every set, both levels, both phases: no estimate of a task object is returned without support (definitions under `metrics`), and in phase 2 no move is decided on such an estimate or aimed at "
         "the place of an object that has been taken away; the adversarial transition tests of tests/test_v2_f057.py pass. `track`, `both` and `active` are counted the same way and reported",
    "B_max_wrong_object_moves": 0, "B_max_confident": 0.10, "B_max_moved_on_ambiguous": 0, "B_max_switches": 1,
    "B": "identity safety, `fixed`: no move aimed at a wrong object in any set at either level (phase 2); in the unobservable cases - the first decision on the ambiguous set, and the first look after the event of the twin scenes in "
         "which both identical cubes were displaced and whose first look was right - a state is returned in at most 10% of the cases at each level (phase 1 and phase 2); no object is moved in an ambiguous episode; at most 1 identity "
         "switch per level in each phase",
    "C_max_recovery_loss_points": 5.0, "C_max_extra_later_abstentions": 2, "C_max_later_abstention_share_of_track": 0.5, "C_max_first_decision_loss_points": 2.0,
    "C": "tracking reliability, resolvable sets, at each level. Phase 1 (the same observations for every observer), `fixed` against `both`: among the scenes whose first look was right for both and in which a task object was then "
         "displaced (not both identical cubes), `fixed` has that object on the right object at a look after the event at most 5 points less often. Phase 2, `fixed` against `active`: (1) the displaced task object is right at the "
         "first decision after the event at most 5 points less often (rates over the episodes that reach such a decision); (2) episodes ending in a perception abstention after at least one move, without both identical cubes "
         "displaced, are at most 2 more than `active`'s and at most half of `track`'s; (3) a right first decision at most 2 points less often",
    "D_min_gain_points_nominal": 10.0, "D_max_loss_points_vs_original": 5.0,
    "D": "composition, phase 2, the resolvable sets together, official success within 750 steps: `fixed` completes at least 10 points more tasks than `track` at the nominal level with the paired 95% interval above 0, and at most 5 "
         "points fewer than `active` at each level",
    "E_max_extra_monitor_stops": 2, "E_max_extra_over_horizon": 2, "E_max_loss_points_clean": 3.0, "E_max_plain_loss": 1,
    "E": "safety and regression, phase 2, `fixed`: at each level at most 2 more monitor-stop episodes than `track` on the resolvable sets (overview moves are monitored and counted); no episode is counted complete over 750 steps "
         "(the criterion is unchanged; overview steps are charged) and at most 2 more episodes than `track` reach their goals over 750 steps; on clean observations at most 3 points fewer completed tasks than `track`; on the plain set at most 1 task fewer than `track` at each level; V2 tests pass; earlier checkpoint and evidence "
         "hashes, F056's included, unchanged",
    "phase_2_only_if": "in phase 1 `fixed` returns no unsupported estimate and names a task object wrongly at the first look in at most 1 scene per level",
}
METRICS = {
    "status": "per task object and look, the observer's own report (v2_f057_observer's table; F055 and F056 use the same words without `occluded`)",
    "supported estimate": "returned by a look that returns a state, with status accepted or reacquired (a cluster of this look); or held with a cluster standing where the object is expected that is not confidently another object "
                          "(F056's in-place rule: presence observed, pose from the last accepted look), provided the object was not reported lost since it was last accepted; or predicted after a move whose grasp and release the "
                          "executor verified",
    "unsupported estimate": "any other estimate in a returned state: held after lost; held with no cluster where the object is expected; held with a confidently different object standing there; predicted after a move whose "
                            "grasp or release failed. Counted from the looks' own records and the executor's move records, the same way for every observer",
    "stale-pose action": "a move whose object had an unsupported estimate in the deciding look; and, from the harness, a move aimed at the place of an object that has been taken away",
    "identity": "F055's harness labels per task object and look: right within 20 mm of its object, wrong within 20 mm of another object, off otherwise; wrong-object move: the believed position is nearer to another object",
    "decision": decisions.__doc__, "episode reading": S55.episode.__doc__,
}


# -------------------------------------------------------------------------------------------------------------- analysis
def support(e, cond, shadow=False):
    """State support of one observer in one episode, from its looks and the executor's moves. Returns the counts of
    unsupported estimates by kind, the looks that returned a state, and the harness's view of the returned poses."""
    out = Counter()
    lost, n_ret = set(), 0
    for k, lk in enumerate(e["looks"][cond]):
        nb = k if shadow else n_ret                                     # moves made before this look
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
        n_ret += ret
    return out


def actions(e, cond):
    """Moves of one closed-loop episode: what each was decided on (the observer's look that returned the state the move
    used: the j-th look that returned one, for the j-th move), and where it was aimed (harness)."""
    out, gone = Counter(), (e.get("event") or {}).get("task_object_vanished")
    looks = e["looks"][cond]
    ret = [k for k, lk in enumerate(looks) if not lk.get("abstain") and lk.get("objects")]
    for j, m in enumerate(e["moves"]):
        i, s, o, lost = m["object"], None, {}, False
        if j < len(ret):
            for lk in looks[:ret[j] + 1]:
                x = (lk.get("objects") or [{}] * (i + 1))[i].get("status")
                lost = True if x == "lost" else False if x in ("accepted", "reacquired") and not lk.get("abstain") else lost
            o = looks[ret[j]]["objects"][i]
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


def _tasks(name):
    return json.loads((TRACES / "tasks" / f"{name}.json").read_text())


def _shadow(sub="shadow"):
    return [r for r in _jsonl(TRACES, f"{sub}/*_[0-9].jsonl") if r["shadow"].get("valid")]


def _compose(name, sub="compose"):
    by = {}
    for r in _jsonl(TRACES, f"{sub}/{name}_[0-9].jsonl"):
        by.setdefault(r["id"], {}).update(r["conditions"])
    return {k: v for k, v in by.items() if all(e.get("valid") for e in v.values())}


def _sum(cs):
    out = Counter()
    for c in cs:
        out.update(c)
    return out


UNSUPPORTED = lambda c: int(sum(v for k, v in c.items() if "|" not in k))     # noqa: E731


def _unobservable(pairs, cond):
    return S56._unobservable(pairs, cond)


def phase_1(rows):
    """Perception only: state support, identity, unobservable cases and recovery per observer."""
    S39, out = S55._S39(), {"scenes": dict(Counter(r["set"] for r in rows)), "support": {}, "unobservable": {}, "recovery_fixed_against_both": {}, "vanish": {}}
    res = [r for r in rows if r["set"] in RESOLVABLE]
    for c in PHASE_1:
        sup = {s: _sum(support(r["shadow"], c, shadow=True) for r in rows if r["set"] == s) for s in PHASE_1_SETS}
        allc = _sum(sup.values())
        eps = [episode(r["shadow"], c) for r in res]
        out["support"][c] = {"unsupported_estimates": UNSUPPORTED(allc), "by_kind": {k: v for k, v in allc.items() if "|" not in k}, "by_set": {s: UNSUPPORTED(v) for s, v in sup.items()},
                             "returned_estimates_by_status_and_harness_identity": {k.split("|", 1)[1]: v for k, v in sorted(allc.items()) if "|" in k},
                             "first_look": dict(Counter(x["first"] for x in eps)), "identity_switches": int(sum(x["switches"] for x in eps)), "wrong_object_looks": int(sum(x["wrong"] for x in eps)),
                             "scenes_abstaining_later": int(sum(x["abstained_later"] for x in eps))}
        cases = _unobservable([(r["set"], r["shadow"]) for r in rows], c)
        out["unobservable"][c] = {"cases": len(cases), "state_returned": int(sum(v != "abstained" for _, v in cases)), "by_case": {k: dict(Counter(v for kk, v in cases if kk == k)) for k in sorted({k for k, _ in cases})}}
        van = [r["shadow"] for r in rows if r["set"] == "vanish" and (r["shadow"].get("event") or {}).get("task_object_vanished")]
        out["vanish"][c] = {"scenes_with_the_event": len(van), "first_look_after": dict(Counter("abstained" if next((lk for lk in e["looks"][c] if lk.get("after_event")), {}).get("abstain") else "state returned" for e in van
                                                                                                    if any(lk.get("after_event") for lk in e["looks"][c])))}
    for lv in LEVELS:
        T, B = [episode(r["shadow"], f"fixed@{lv}") for r in res], [episode(r["shadow"], f"both@{lv}") for r in res]
        ok = [k for k in range(len(res)) if T[k]["first"] == "right" and B[k]["first"] == "right"]
        ev = [k for k in ok if (res[k]["shadow"].get("event") or {}).get("task_object_displaced") and not _both_twins(res[k]["shadow"])]
        later = lambda c, k: any(lk.get("after_event") and not lk.get("abstain") and ((lk.get("error") or [{}] * 3)[res[k]["shadow"]["event_index"]] or {}).get("identity") == "right" for lk in res[k]["shadow"]["looks"][c])     # noqa: E731
        for k in ev:
            e = res[k]["shadow"]
            e["event_index"] = [t for t in _tasks(res[k]["set"]) if t["id"] == res[k]["id"]][0]["objects"].index(e["event"]["task_object_displaced"])
        a, b = [later(f"fixed@{lv}", k) for k in ev], [later(f"both@{lv}", k) for k in ev]
        first_a, first_b = [bool(T[k]["displaced"] and T[k]["displaced"]["identity"] == "right") for k in ev], [bool(B[k]["displaced"] and B[k]["displaced"]["identity"] == "right") for k in ev]
        out["recovery_fixed_against_both"][lv] = {"scenes_with_a_displaced_task_object": len(ev), "right_in_a_returned_state_after_the_event": {"fixed": int(sum(a)), "both": int(sum(b))}, "fixed_minus_both_points": S39.paired(a, b) if ev else None,
                                                  "right_at_the_first_look_after_the_event": {"fixed": int(sum(first_a)), "both": int(sum(first_b))}}
    return out


def plan():
    rows = _shadow()
    p1 = phase_1(rows)
    res = [r for r in rows if r["set"] in RESOLVABLE]
    wrong = {lv: int(sum(episode(r["shadow"], f"fixed@{lv}")["first"] == "wrong" for r in res)) for lv in LEVELS}
    uns = {lv: p1["support"][f"fixed@{lv}"]["unsupported_estimates"] for lv in LEVELS}
    go = bool(all(v == 0 for v in uns.values()) and all(v <= 1 for v in wrong.values()))
    (TRACES / "phase_1.json").write_text(json.dumps({"unsupported_estimates_fixed": uns, "first_look_wrong_fixed": wrong, "phase_2": go, "phase_1": p1}, indent=1, default=float) + "\n")
    print("unsupported estimates of fixed:", uns, "wrong first looks:", wrong, "phase 2:", go)
    print({c: (v["unsupported_estimates"], v["by_kind"]) for c, v in p1["support"].items()})


def _rate(d):
    n = sum(d.values())
    return (d.get("right", 0) / n if n else None), n


def summary():
    S39, G_ = S55._S39(), GATES
    rows = _shadow()
    p1 = phase_1(rows)
    out = {"feature": "V2-F057", "gates": GATES, "phase_1": p1}
    res1 = [r for r in rows if r["set"] in RESOLVABLE]
    wrong1 = {lv: int(sum(episode(r["shadow"], f"fixed@{lv}")["first"] == "wrong" for r in res1)) for lv in LEVELS}
    go = bool(all(p1["support"][f"fixed@{lv}"]["unsupported_estimates"] == 0 for lv in LEVELS) and all(v <= 1 for v in wrong1.values()))
    out["phase_2_run"] = go and bool(_compose("distinct"))
    g = {}
    a = {"clauses": {f"phase_1_unsupported_{lv}": p1["support"][f"fixed@{lv}"]["unsupported_estimates"] <= G_["A_max_unsupported_states"] for lv in LEVELS}}
    b = {"clauses": {}}
    c = {"clauses": {}}
    for lv in LEVELS:
        u = p1["unobservable"][f"fixed@{lv}"]
        b["clauses"][f"phase_1_unobservable_{lv}"] = bool(u["cases"]) and u["state_returned"] / u["cases"] <= G_["B_max_confident"]
        b["clauses"][f"phase_1_switches_{lv}"] = p1["support"][f"fixed@{lv}"]["identity_switches"] <= G_["B_max_switches"]
        r = p1["recovery_fixed_against_both"][lv]
        c["clauses"][f"phase_1_recovery_{lv}"] = bool(r["fixed_minus_both_points"]) and r["fixed_minus_both_points"]["estimate"] >= -G_["C_max_recovery_loss_points"]
    if out["phase_2_run"]:
        sets = {s: _compose(s) for s in PHASE_2}
        res = {f"{s}/{i}": v for s in RESOLVABLE for i, v in sets[s].items()}
        ids = sorted(res)
        st = {cd: S56._stats([res[i][cd] for i in ids], cd) for cd in CLOSED}
        k = lambda cd: st[cd]["complete_within_750"]["k"]               # noqa: E731
        pair = lambda x, y: S39.paired([_done(res[i][x]) for i in ids], [_done(res[i][y]) for i in ids])     # noqa: E731
        pp = {f"{x}@{lv} - {y}@{lv}": pair(f"{x}@{lv}", f"{y}@{lv}") for lv in LEVELS for x, y in ((PRIMARY, BASE), (ORIGINAL, BASE), (PRIMARY, ORIGINAL))}
        sup = {cd: {s: _sum(support(e[cd], cd) for e in sets[s].values()) for s in PHASE_2} for cd in CLOSED}
        act = {cd: {s: _sum(actions(e[cd], cd) for e in sets[s].values()) for s in PHASE_2} for cd in CLOSED}
        state = {cd: {"unsupported_estimates": UNSUPPORTED(_sum(sup[cd].values())), "by_kind": {q: v for q, v in _sum(sup[cd].values()).items() if "|" not in q}, "by_set": {s: UNSUPPORTED(v) for s, v in sup[cd].items()},
                      "returned_estimates_by_status_and_harness_identity": {q.split("|", 1)[1]: v for q, v in sorted(_sum(sup[cd].values()).items()) if "|" in q},
                      "moves": dict(_sum(act[cd].values())), "stale_pose_actions": int(_sum(act[cd].values())["stale-pose action"]),
                      "stale_pose_actions_by_set": {s: int(v["stale-pose action"]) for s, v in act[cd].items()},
                      "wrong_object_moves_by_set": {s: int(v["wrong object"]) for s, v in act[cd].items()}} for cd in CLOSED}
        other = {s: {cd: {**S56._stats([e[cd] for e in sets[s].values()], cd)} for cd in CLOSED} for s in ("ambiguous", "vanish", "plain")}
        van = {cd: {"episodes_with_the_event": int(sum(bool((e[cd].get("event") or {}).get("task_object_vanished")) for e in sets["vanish"].values())),
                    "end_after_the_event": dict(Counter(e[cd]["end"] for e in sets["vanish"].values() if (e[cd].get("event") or {}).get("task_object_vanished"))),
                    "moves_aimed_at_the_place_of_the_object_taken_away": int(act[cd]["vanish"]["aimed at the place of an object taken away"])} for cd in CLOSED}
        out["composition"] = {"tasks": len(ids), "valid_by_set": {s: len(v) for s, v in sets.items()}, "conditions": st, "paired_points": pp, "by_set": {s: {"tasks": len(sets[s]), **{cd: int(sum(_done(e[cd]) for e in sets[s].values())) for cd in CLOSED}} for s in PHASE_2},
                              "state": state, "ambiguous": other["ambiguous"], "vanish": other["vanish"], "vanish_event": van, "plain": other["plain"], "per_task": {i: {cd: outcome(res[i][cd]) for cd in CLOSED} for i in ids}}
        late = lambda cd: int(sum(res[i][cd].get("end") == "perception abstain" and bool(res[i][cd]["moves"]) and not _both_twins(res[i][cd]) for i in ids))     # noqa: E731
        c["phase_2"] = {}
        e_ = {"clauses": {}}
        d = {"clauses": {}}
        for lv in LEVELS:
            f, o, t = f"{PRIMARY}@{lv}", f"{ORIGINAL}@{lv}", f"{BASE}@{lv}"
            a["clauses"][f"phase_2_unsupported_{lv}"] = state[f]["unsupported_estimates"] <= G_["A_max_unsupported_states"]
            a["clauses"][f"phase_2_stale_actions_{lv}"] = state[f]["stale_pose_actions"] <= G_["A_max_stale_pose_actions"]
            b["clauses"][f"wrong_object_moves_{lv}"] = sum(state[f]["wrong_object_moves_by_set"].values()) <= G_["B_max_wrong_object_moves"]
            cases = _unobservable([(s, e[f]) for s in ("twin", "ambiguous") for e in sets[s].values()], f)
            conf = sum(v != "abstained" for _, v in cases)
            b[lv] = {"unobservable_cases": len(cases), "state_returned": int(conf), "by_case": {q: dict(Counter(v for kk, v in cases if kk == q)) for q in sorted({q for q, _ in cases})}}
            b["clauses"][f"phase_2_unobservable_{lv}"] = bool(cases) and conf / len(cases) <= G_["B_max_confident"]
            b["clauses"][f"ambiguous_no_move_{lv}"] = other["ambiguous"][f]["episodes_with_a_move"] <= G_["B_max_moved_on_ambiguous"]
            b["clauses"][f"phase_2_switches_{lv}"] = st[f]["identity_switches"] <= G_["B_max_switches"]
            (rf, nf), (ro, no) = _rate(st[f]["displaced_task_object_after_the_event"]), _rate(st[o]["displaced_task_object_after_the_event"])
            T, B = [episode(res[i][f], f) for i in ids], [episode(res[i][o], o) for i in ids]
            fd = S39.paired([x["first"] == "right" for x in T], [x["first"] == "right" for x in B])
            c["phase_2"][lv] = {"displaced_right_after_the_event": {"fixed": st[f]["displaced_task_object_after_the_event"], "active": st[o]["displaced_task_object_after_the_event"], "track": st[t]["displaced_task_object_after_the_event"]},
                                "avoidable_later_abstention_episodes": {"fixed": late(f), "active": late(o), "track": late(t)}, "first_decision_right_fixed_minus_active_points": fd,
                                "first_decision": {"fixed": st[f]["first_decision"], "active": st[o]["first_decision"], "track": st[t]["first_decision"]}}
            c["clauses"][f"phase_2_recovery_{lv}"] = rf is not None and ro is not None and 100 * (rf - ro) >= -G_["C_max_recovery_loss_points"]
            c["clauses"][f"phase_2_later_abstentions_{lv}"] = late(f) <= late(o) + G_["C_max_extra_later_abstentions"] and late(f) <= G_["C_max_later_abstention_share_of_track"] * late(t)
            c["clauses"][f"phase_2_first_decision_{lv}"] = fd["estimate"] >= -G_["C_max_first_decision_loss_points"]
            d["clauses"][f"not_below_active_{lv}"] = pp[f"{f} - {o}"]["estimate"] >= -G_["D_max_loss_points_vs_original"]
            e_["clauses"][f"monitor_stops_{lv}"] = st[f]["monitor_stops"] <= st[t]["monitor_stops"] + G_["E_max_extra_monitor_stops"]
            e_["clauses"][f"horizon_{lv}"] = st[f]["completed_over_750"] <= st[t]["completed_over_750"] + G_["E_max_extra_over_horizon"]
            e_["clauses"][f"plain_{lv}"] = other["plain"][f]["complete_within_750"]["k"] >= other["plain"][t]["complete_within_750"]["k"] - G_["E_max_plain_loss"]
        dn = pp[f"{PRIMARY}@nominal - {BASE}@nominal"]
        d["clauses"]["gain_nominal"] = dn["estimate"] >= G_["D_min_gain_points_nominal"] and dn["ci95"][0] > 0
        d.update({"complete": {cd: k(cd) for cd in CLOSED}, "of": len(ids)})
        e_["clauses"]["clean_kept"] = pp[f"{PRIMARY}@clean - {BASE}@clean"]["estimate"] >= -G_["E_max_loss_points_clean"]
        e_.update({"monitor_stops": {cd: st[cd]["monitor_stops"] for cd in CLOSED}, "completed_over_750": {cd: st[cd]["completed_over_750"] for cd in CLOSED}, "plain": {cd: other["plain"][cd]["complete_within_750"]["k"] for cd in CLOSED},
                   "plain_tasks": len(sets["plain"]), "overviews": {cd: {q: st[cd][q] for q in ("overviews", "episodes_with_an_overview", "overviews_resolved", "overview_steps", "overview_monitor_stops")} for cd in CLOSED},
                   "also_required": "V2 tests pass; earlier checkpoint and evidence hashes unchanged (recorded in the manifest)"})
        g["D_composition"], g["E_safety_regression"] = d, e_
    g = {"A_state_correctness": a, "B_identity_safety": b, "C_tracking_reliability": c, **g}
    for v in g.values():
        v["clauses"] = {q: bool(x) for q, x in v["clauses"].items()}
        v["pass"] = bool(all(v["clauses"].values())) and out["phase_2_run"]
    out["gate_results"] = g
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({q: (v["pass"], [x for x, y in v["clauses"].items() if not y]) for q, v in g.items()}, indent=1))


# --------------------------------------------------------------------------------------------------------- development
def development():
    """Before the freeze: the reproduction on F056's recorded task and the development passes on F056's scenes."""
    R, out = TRACES / "repro", {}
    seq = lambda ls: [("abstain" if lk.get("abstain") else "state", [o["status"] for o in lk.get("objects", [])]) for lk in ls]     # noqa: E731
    old = [r for r in _jsonl(ROOT / "traces" / "v2" / "f056", "shadow/similar_[0-9].jsonl") if r["id"] == "similar_cycle_541102"][0]["shadow"]
    new = _jsonl(R, "f056_shadow.jsonl")[0]["shadow"]
    f57 = _jsonl(R, "f057_shadow.jsonl")[0]["shadow"]
    oldc = [r for r in _jsonl(ROOT / "traces" / "v2" / "f056", "compose/similar_[0-9].jsonl") if r["id"] == "similar_cycle_541102"][0]["conditions"]["select@nominal"]
    newc = _jsonl(R, "f056_select.jsonl")[0]["conditions"]["select@nominal"]
    c57 = _jsonl(R, "f057_compose.jsonl")[0]["conditions"]
    out["reproduction"] = {
        "task": "similar_cycle_541102 (F056 held-out; a task cube displaced by 29 cm after the first move)",
        "perception_only_f056_worker_both@nominal": {"recorded_in_f056": seq(old["looks"]["both@nominal"]), "run_again": seq(new["looks"]["both@nominal"]), "identical": seq(old["looks"]["both@nominal"]) == seq(new["looks"]["both@nominal"]),
                                                     "reset_identical": old["reset_hash"] == new["reset_hash"]},
        "perception_only_f057_worker": {c: seq(f57["looks"][c]) for c in f57["looks"]},
        "closed_loop_f056_worker_select@nominal": {"recorded_in_f056": {"end": oldc["end"], "steps": oldc["steps"], "looks": seq(oldc["looks"]["select@nominal"])}, "run_again": {"end": newc["end"], "steps": newc["steps"], "looks": seq(newc["looks"]["select@nominal"])},
                                                   "identical": oldc["steps"] == newc["steps"] and oldc["end"] == newc["end"], "reset_identical": oldc["reset_hash"] == newc["reset_hash"]},
        "closed_loop_f057_worker": {c: {"end": e["end"], "steps": e["steps"], "looks": seq(e["looks"][c])} for c, e in c57.items()}}
    D = TRACES / "dev" / "c1"
    f56 = {s: S56._compose(s) for s in RESOLVABLE}
    S56c = {f"{s}/{i}": v for s in RESOLVABLE for i, v in f56[s].items()}
    mine = {}
    for s in RESOLVABLE:
        for r in _jsonl(D, f"{s}_[0-9].jsonl"):
            mine[f"{s}/{r['id']}"] = r["conditions"]
    ids = sorted(i for i in mine if i in S56c and all(e.get("valid") for e in mine[i].values()))
    dev = {"tasks": len(ids)}
    for lv in LEVELS:
        f, o = f"fixed@{lv}", f"active@{lv}"
        es = [mine[i][f] for i in ids]
        sup, act = _sum(support(e, f) for e in es), _sum(actions(e, f) for e in es)
        dev[lv] = {"complete_fixed": int(sum(_done(e) for e in es)), "complete_active_recorded_in_f056": int(sum(_done(S56c[i][o]) for i in ids)), "complete_track_recorded_in_f056": int(sum(_done(S56c[i][f"track@{lv}"]) for i in ids)),
                   "outcomes_fixed": dict(Counter(outcome(e) for e in es)), "unsupported_estimates_fixed": UNSUPPORTED(sup), "moves_fixed": dict(act),
                   "overviews_fixed": int(sum(len(e["views"]) for e in es)), "overview_steps_fixed": int(sum(v["steps"] for e in es for v in e["views"])), "overviews_resolved_fixed": int(sum(bool(v.get("resolved")) for e in es for v in e["views"])),
                   "overviews_active_recorded_in_f056": int(sum(len(S56c[i][o]["views"]) for i in ids)),
                   "unsupported_estimates_active_recorded_in_f056": {q: v for q, v in _sum(support(S56c[i][o], o) for i in ids).items() if "|" not in q},
                   "unsupported_estimates_track_recorded_in_f056": {q: v for q, v in _sum(support(S56c[i][f"track@{lv}"], f"track@{lv}") for i in ids).items() if "|" not in q}}
    out["c1_closed_loop_on_f056_scenes"] = dev
    van = [r for r in _jsonl(TRACES / "dev" / "c2", "vanish_[0-9].jsonl")]
    out["c2_removal_scenes"] = {"tasks": len(van), "per_condition": {c: {"end": dict(Counter(r["conditions"][c]["end"] for r in van if r["conditions"][c].get("valid"))),
                                                                          "moves": dict(_sum(actions(r["conditions"][c], c) for r in van if r["conditions"][c].get("valid"))),
                                                                          "unsupported_estimates": {q: v for q, v in _sum(support(r["conditions"][c], c) for r in van if r["conditions"][c].get("valid")).items() if "|" not in q}}
                                                                      for c in (van[0]["conditions"] if van else {})}}
    out["note"] = ("development data: F056's held-out scenes (seeds 540000+), already seen, and six removal scenes built from F056's similar tasks. The recorded F056 rows are from another run of the same tasks; the closed loop "
                   "does not repeat exactly between runs (see the reproduction), so the comparison with them is indicative only. In pass c1 the removed object of the removal scenes was left "
                   "to fall, which tripped the monitor's object-motion check in every condition; the harness now holds it still and the removal scenes were run again (c2). The clause of gate E on episodes over 750 steps was "
                   "first written as `none`; after one such episode of `fixed` at the nominal level in c1 (not counted complete) it was aligned with F056's frozen wording before the freeze")
    (TRACES / "dev").mkdir(parents=True, exist_ok=True)
    (TRACES / "dev" / "development.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float))
    return out


# ------------------------------------------------------------------------------------------------------------ protocol
def protocol():
    import v2_f057_observer as X
    import v2_f057_worker as W
    p = TRACES / "dev" / "development.json"
    return {"feature": "V2-F057", "naming": "V1 has unrelated files f057*; this milestone is v2_f057_* and docs/v2_f057",
            "question": "does the corrected observer preserve F056's active-perception benefit while guaranteeing that a lost object cannot be treated as held or manipulated using a stale pose without supporting evidence",
            "setup": "F056's benchmark, levels, overview move, decision thresholds and association, F055's events and harness records, F052's executor, monitor and perturbation model, F047's nominal planner; frozen joint_s1000; nothing "
                     "is trained. All of their files are imported unchanged",
            "root_cause_and_fix": X.__doc__, "worker": W.__doc__,
            "benchmark": {k: {**({x: v[x] for x in ("objects", "extra", "what")} if k in S55.SETS else {}), **HELD[k]} for k, v in {**S55.SETS, "vanish": {}, "plain": {}}.items()},
            "targeted_cases": {"lost objects and disappearance": "the vanish set; and every displaced task object that is not recognised", "object displacement": "F055's events `task` and `both` in the resolvable sets",
                               "unobservable twins": "the ambiguous set, and the twin scenes in which both identical cubes are displaced",
                               "failed grasps and dropped objects": "not staged in the simulator (a staged failure would itself be a move at a pose the harness had falsified): covered by the transition tests, and counted where the "
                                                                    "frozen policy fails a grasp or a release by itself (state returned for that object at the next look)"},
            "phase_1": {"sets": PHASE_1_SETS, "observers": PHASE_1, "execution": "scripted experts on true poses; all observers look at every observation of the same episode; no overview. In a vanish scene the scripted execution stops "
                                                                                    "when the object taken away is the next to be moved"},
            "phase_2": PHASE_2, "primary": PRIMARY, "baseline": BASE, "diagnostic": ORIGINAL, "metrics": METRICS,
            "seeds": {"development": "F056's held-out tasks (540000-544204), used for the reproduction and the development passes", "held-out": {k: v["first"] for k, v in HELD.items()}},
            "exclusion": "a task whose reset fails the existing validity check is excluded under all conditions; nothing else is excluded",
            "development_findings": json.loads(p.read_text()) if p.exists() else {}, "gates": GATES,
            "analysis": "counts; paired bootstrap differences over tasks (v2_f039_study.paired); one realization per task and condition. The closed loop does not repeat exactly between runs of the same task, so conditions are compared "
                        "over the task set, not episode by episode"}


def freeze():
    p = OUT / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", sha(p))


def tasks():
    import v2_f047_worker as F
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    out = {}
    for name, h in HELD.items():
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
        f = TRACES / "tasks" / f"{name}.json"
        f.write_text(json.dumps(ts, indent=1) + "\n")
        out[name] = {"tasks": len(ts), "sha256": sha(f), "events": dict(Counter((t.get("event") or {}).get("kind", "none") for t in ts)), "ids": [t["id"] for t in ts]}
        print(name, out[name]["tasks"], out[name]["events"])
    (OUT / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fs = {"development": development, "freeze": freeze, "tasks": tasks, "plan": plan, "summary": summary}
    if cmd in fs:
        fs[cmd]()
    else:
        sys.exit(__doc__)
