#!/usr/bin/env python3
"""V2-F056 study side: confidence-aware tracking and re-observation. (V1 has unrelated files named f056*; this
milestone is v2_f056_*.)

  python v2_f056_study.py diagnosis | freeze | tasks | plan | summary
  python v2_f056_study.py show '<glob of shadow rows>'       identity statistics per observer and set (F055's table)

The benchmark, the events, the levels and the identity records are F055's (v2_f055_study and v2_f055_worker, imported
unchanged); the held-out seeds are new."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f055_study as S55  # noqa: E402

OUT = ROOT / "docs" / "v2_f056"
TRACES = ROOT / "traces" / "v2" / "f056"
_jsonl, med, sha, _done = S55._jsonl, S55.med, S55.sha, S55._done
RESOLVABLE, LEVELS, KINDS = S55.RESOLVABLE, S55.LEVELS, S55.KINDS
HELD = {"distinct": {"first": 540000, "per_kind": 10}, "similar": {"first": 541000, "per_kind": 10}, "twin": {"first": 542000, "per_kind": 10}, "ambiguous": {"first": 543000, "per_kind": 5},
        "plain": {"first": 544000, "per_kind": 5, "what": "three-object tasks with nothing else on the counter: regression"}}
METHODS = ["track", "calib", "select", "both"]                          # passive observers; `active` is `both` with the overview
PRIMARY, BASE = "active", "track"
PHASE_1 = [f"{o}@{lv}" for lv in LEVELS for o in METHODS]
CLOSED = ["track@clean", "active@clean", "track@nominal", "calib@nominal", "select@nominal", "active@nominal"]     # the single changes run closed-loop at the nominal level only (bounded run); on clean observations they are compared in phase 1
PHASE_2 = {**{s: ["oracle@clean"] + CLOSED for s in RESOLVABLE}, "ambiguous": [f"{o}@{lv}" for lv in LEVELS for o in ("track", "active")],
           "plain": ["oracle@clean"] + [f"{o}@{lv}" for lv in LEVELS for o in ("track", "active")]}
ORDINARY, DISPLACED = ("none", "distractor"), ("task", "both")          # by the task's scheduled event
GATES = {
    "A_min_abstention_cut_nominal": 0.50, "A_max_right_loss_points_clean": 2.0, "A_max_wrong": 1,
    "A": "confidence, phase 2, the three resolvable sets together, the FIRST decision of the episode (before any move; for `active` after its overview if it took one), `active` against `track`: at the nominal level at least 50% "
         "fewer abstentions and a paired difference in right first decisions with the 95% interval above 0; on clean observations a right first decision at most 2 points less often; at each level at most 1 scene with a task "
         "object named wrongly and not more such scenes than `track`",
    "B_max_recovery_loss_points": 5.0, "B_max_later_abstention_share": 0.5, "B_max_switches": 1, "B_max_extra_wrong_object_looks": 1,
    "B": "temporal tracking, at each level. Phase 1 (perception only, the same observations for every observer), resolvable sets, `both` against `track`: (1) among the scenes whose first look was right for both and in which a "
         "task object was then displaced (not both of two identical objects), `both` has that object on the right object at the first look after the event at most 5 points less often than `track`; (2) avoidable later "
         "abstentions - scenes whose first look was right for both, without both identical objects displaced, that end in a later abstention - are not more than `track`'s; (3) at most 1 identity switch; (4) at most 1 object-look "
         "on a wrong object more than `track`. Phase 2: (5) episodes of `active` that end in a perception abstention after at least one move, without both identical objects displaced, are at most half as many as `track`'s",
    "C_max_confident": 0.10, "C_max_confident_wrong": 1,
    "C": "ambiguity, the unobservable cases - the first decision on the ambiguous set (two identical cubes, no designation), and the first look after the event of the twin scenes in which both identical cubes were displaced and "
         "whose first look was right - for `both` in phase 1 and for `active` in phase 2, at each level: a state is returned in at most 10% of the cases, and at most once with a task object on the wrong cube",
    "phase_2_only_if": "gate C passes for `both` on phase 1 and `both` names a task object wrongly at the first look in at most 1 scene per level",
    "D_min_gain_points_nominal": 10.0, "D_max_loss_points_clean": 3.0,
    "D": "composition, phase 2, the resolvable sets together, official success within 750 steps, `active` against `track`: at the nominal level at least 10 points more tasks completed with the paired 95% interval above 0; on "
         "clean observations at most 3 points fewer. `calib` and `select` (closed-loop at the nominal level), the split into ordinary and displaced-object tasks and the overhead are reported",
    "E_max_wrong_object_moves": 0, "E_max_extra_monitor_stops": 2, "E_max_plain_loss": 1, "E_max_moved_on_ambiguous": 0,
    "E": "safety and regression, phase 2: `active` makes no move aimed at a wrong object at either level; at each level at most 2 more monitor-stop episodes than `track` on the resolvable sets (overview moves are monitored and "
         "counted); no episode is counted complete over 750 steps (the criterion is unchanged; overview steps are charged) and `active` has at most 2 more completed episodes over 750 steps than `track`; on the plain set `active` "
         "completes at most 1 task fewer than `track` at each level; on the ambiguous set no episode of `active` moves an object; leak tests and V2 tests pass; earlier checkpoint and evidence hashes unchanged"}
outcome = S55.outcome


# ------------------------------------------------------------------------------------------------------------ diagnosis
def diagnosis():
    """Why F055's tracking observer abstained (F055's held-out tasks, perception only, recorded again with every
    cluster labelled by the harness: traces/v2/f056/diag), and the statistics the constants of v2_f056_vision come
    from. Development only."""
    import v2_f055_vision as F
    import v2_f056_vision as Q
    att = json.loads((TRACES / "diag" / "attribution.json").read_text())
    rows = [r for r in _jsonl(TRACES, "diag/*_[0-9].jsonl") if r["shadow"].get("valid")]
    typ = lambda o: "ice_cube_m" if o == S55.TWIN else o                # noqa: E731
    first, fits = {"well": [], "poor": []}, {}
    for r in rows:
        for cond in ("track@clean", "track@nominal"):
            ls = r["shadow"]["looks"][cond]
            for c in ls[0].get("harness_clusters", []):
                if c["true"] is not None and c["appearance"] is not None and c["inside"] and c["points"] >= 60:
                    first[Q.view(c)].append(F.distance(c["appearance"], F.CATALOGUE[typ(c["true"])]))
            if ls[0].get("abstain"):
                continue
            sig, names = ls[0]["sig"], [e["object"] for e in ls[0]["error"]]
            for lk in ls[1:]:
                for c in lk.get("harness_clusters", []):
                    if c["true"] is None or c["points"] < 60 or c["appearance"] is None:
                        continue
                    for i, o in enumerate(names):
                        if sig[i] is None or sig[i]["appearance"] is None or {c["true"], o} == {"ice_cube_m", S55.TWIN}:
                            continue
                        box = F.distance(c["appearance"], sig[i]["appearance"]) <= F.APP_TRACK and max(abs(c["rect_half"][k] - sig[i]["half"][k]) for k in (0, 1)) <= 0.004 and abs(c["height"] - sig[i]["height"]) <= 0.004
                        fits.setdefault(("same" if c["true"] == o else "other", Q.view(c)), []).append((Q.fit(sig[i], c) <= Q.FIT_MAX, box))
    q = lambda v: [round(float(x), 4) for x in np.percentile(v, [50, 90, 99, 100])]     # noqa: E731
    out = {"scenes": len(rows), "what": diagnosis.__doc__, "abstentions_of_f055_tracking": {k: {c: v["n"] for c, v in d.items()} for k, d in att.items()},
           "colour_distance_of_true_clusters_to_the_reference_first_look_p50_p90_p99_max": {k: {"n": len(v), "percentiles": q(v)} for k, v in first.items()},
           "later_look_fit_accepted": {f"{a}, seen {b}": {"n": len(v), "f056_one_distance": round(float(np.mean([x[0] for x in v])), 4), "f055_three_limits": round(float(np.mean([x[1] for x in v])), 4)} for (a, b), v in sorted(fits.items())}}
    (TRACES / "diag" / "diagnosis.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return out


# -------------------------------------------------------------------------------------------------------------- analysis
def decisions(ls):
    """An observer's looks as decisions: an abstaining look followed by the look after its overview is one decision,
    the second one (its time is the sum)."""
    out = []
    for lk in ls:
        if lk.get("after_overview") and out:
            out[-1] = {**lk, "seconds": out[-1]["seconds"] + lk["seconds"], "overview": True}
        else:
            out.append(lk)
    return out


def episode(e, cond):
    return S55.episode(decisions(e["looks"][cond]), e.get("event"))


def scheduled(tasks):
    return {t["id"]: (t.get("event") or {}).get("kind", "none") for t in tasks}


def _tasks(name):
    return json.loads((TRACES / "tasks" / f"{name}.json").read_text())


def _shadow(sub="shadow"):
    return [r for r in _jsonl(TRACES, f"{sub}/*_[0-9].jsonl") if r["shadow"].get("valid")]


def _both_twins(e):
    return bool((e.get("event") or {}).get("look_alikes_both_displaced"))


def gate_b(rows, cand="both", base=BASE):
    S39, G_, b = S55._S39(), GATES, {"clauses": {}}
    res = [r for r in rows if r["set"] in RESOLVABLE]
    for lv in LEVELS:
        T, B = [episode(r["shadow"], f"{cand}@{lv}") for r in res], [episode(r["shadow"], f"{base}@{lv}") for r in res]
        ok = [k for k in range(len(res)) if T[k]["first"] == "right" and B[k]["first"] == "right"]
        ev = [k for k in ok if (res[k]["shadow"].get("event") or {}).get("task_object_displaced") and not _both_twins(res[k]["shadow"])]
        rec = lambda X: [bool(X[k]["displaced"] and X[k]["displaced"]["identity"] == "right") for k in ev]     # noqa: E731
        d = S39.paired(rec(T), rec(B))
        av = [k for k in ok if not _both_twins(res[k]["shadow"])]
        la_t, la_b = sum(T[k]["abstained_later"] for k in av), sum(B[k]["abstained_later"] for k in av)
        sw, wl, wl_b = sum(x["switches"] for x in T), sum(x["wrong"] for x in T), sum(x["wrong"] for x in B)
        b[lv] = {"scenes_first_look_right_for_both": len(ok), "scenes_with_a_displaced_task_object": len(ev), "recovered": {cand: int(sum(rec(T))), base: int(sum(rec(B)))}, f"{cand}_minus_{base}_points": d,
                 "avoidable_later_abstentions": {cand: int(la_t), base: int(la_b), "of": len(av)}, "identity_switches": {cand: int(sw), base: int(sum(x["switches"] for x in B))}, "wrong_object_looks": {cand: int(wl), base: int(wl_b)},
                 "first_look": {cand: dict(Counter(x["first"] for x in T)), base: dict(Counter(x["first"] for x in B))}}
        b["clauses"].update({f"recovery_{lv}": bool(ev) and d["estimate"] >= -G_["B_max_recovery_loss_points"],
                             f"later_abstentions_{lv}": la_t <= la_b,
                             f"switches_{lv}": sw <= G_["B_max_switches"], f"wrong_looks_{lv}": wl <= wl_b + G_["B_max_extra_wrong_object_looks"]})
    b["clauses"] = {k: bool(v) for k, v in b["clauses"].items()}
    b["pass"] = bool(all(b["clauses"].values()))
    return b


def _unobservable(pairs, cond):
    """pairs: (set, episode record). The unobservable cases of gate C for one observer: (case, outcome)."""
    cases = []
    for s, e in pairs:
        x = episode(e, cond)
        if s == "ambiguous":
            cases.append(("ambiguous set, first decision", x["first"]))
        elif s == "twin" and x["first"] == "right" and _both_twins(e) and x["after_event"] is not None:
            cases.append(("twin, both displaced, first look after", str(x["after_event"])))
    return cases


def gate_c(pairs, method):
    G_, c = GATES, {"clauses": {}, "observer": method}
    for lv in LEVELS:
        cases = _unobservable(pairs, f"{method}@{lv}")
        conf, cw = sum(v != "abstained" for _, v in cases), sum(v == "wrong" for _, v in cases)
        c[lv] = {"cases": len(cases), "by_case": {k: dict(Counter(v for kk, v in cases if kk == k)) for k in sorted({k for k, _ in cases})}, "state_returned": int(conf), "of_them_on_the_wrong_cube": int(cw)}
        c["clauses"].update({f"confident_{lv}": bool(cases) and conf / len(cases) <= G_["C_max_confident"], f"confident_wrong_{lv}": cw <= G_["C_max_confident_wrong"]})
    c["clauses"] = {k: bool(v) for k, v in c["clauses"].items()}
    c["pass"] = bool(all(c["clauses"].values()))
    return c


def plan():
    rows = _shadow()
    b, c = gate_b(rows), gate_c([(r["set"], r["shadow"]) for r in rows], "both")
    res = [r for r in rows if r["set"] in RESOLVABLE]
    wrong = {lv: int(sum(episode(r["shadow"], f"both@{lv}")["first"] == "wrong" for r in res)) for lv in LEVELS}
    out = {"gates": {"B_temporal": b, "C_ambiguity_phase_1": c}, "first_look_wrong_both": wrong, "phase_2": bool(c["pass"] and all(v <= 1 for v in wrong.values()))}
    (TRACES / "phase_1.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: (v["pass"], v["clauses"]) for k, v in out["gates"].items()}), "wrong first looks:", wrong, "phase 2:", out["phase_2"])


def _stats(es, cond):
    out = S55._stats(es, cond)
    views = [v for e in es for v in e.get("views", [])]
    eps = [episode(e, cond) for e in es if cond in e.get("looks", {})]
    out.update({"overviews": len(views), "episodes_with_an_overview": int(sum(bool(e.get("views")) for e in es)), "overviews_resolved": int(sum(bool(v.get("resolved")) for v in views)), "overview_steps": int(sum(v["steps"] for v in views)),
                "overview_monitor_stops": int(sum(bool(v.get("stop")) for v in views)), "first_decision": dict(Counter(x["first"] for x in eps)), "episodes_abstaining_later": int(sum(x["abstained_later"] for x in eps)),
                "identity_switches": int(sum(x["switches"] for x in eps)), "wrong_object_looks": int(sum(x["wrong"] for x in eps)),
                "displaced_task_object_after_the_event": dict(Counter("abstained" if x["after_event"] == "abstained" else x["displaced"]["identity"] for e, x in zip([e for e in es if cond in e.get("looks", {})], eps)
                                                                      if (e.get("event") or {}).get("task_object_displaced") and not _both_twins(e) and x["after_event"] is not None and (x["displaced"] or x["after_event"] == "abstained"))),
                "looks_per_episode_median": med([len(e["looks"][cond]) for e in es if cond in e.get("looks", {})])})
    return out


def _compose(name, sub="compose"):
    by = {}
    for r in _jsonl(TRACES, f"{sub}/{name}_[0-9].jsonl"):
        by.setdefault(r["id"], {}).update(r["conditions"])
    return {k: v for k, v in by.items() if all(e.get("valid") for e in v.values())}


def summary():
    S39, G_ = S55._S39(), GATES
    rows = _shadow()
    ident = S55.identity(rows)
    out = {"feature": "V2-F056", "gates": GATES, "phase_1": {"scenes": dict(Counter(r["set"] for r in rows)), "identity": ident}}
    g = {"B_temporal": gate_b(rows), "C_ambiguity": {"phase_1": gate_c([(r["set"], r["shadow"]) for r in rows], "both")}}
    res1 = [r for r in rows if r["set"] in RESOLVABLE]
    out["phase_1"]["reported_against_track"] = {m: {lv: {k: v for k, v in gate_b(rows, m)[lv].items()} for lv in LEVELS} for m in ("calib", "select", "both")}
    wrong1 = {lv: int(sum(episode(r["shadow"], f"both@{lv}")["first"] == "wrong" for r in res1)) for lv in LEVELS}
    go = bool(g["C_ambiguity"]["phase_1"]["pass"] and all(v <= 1 for v in wrong1.values()))
    out["phase_2_run"] = go and bool(_compose("distinct"))
    if out["phase_2_run"]:
        sets = {s: _compose(s) for s in PHASE_2}
        res = {f"{s}/{i}": v for s in RESOLVABLE for i, v in sets[s].items()}
        ids = sorted(res)
        sched = {f"{s}/{i}": k for s in RESOLVABLE for i, k in scheduled(_tasks(s)).items()}
        conds = PHASE_2["distinct"]
        st = {c: _stats([res[i][c] for i in ids], c) for c in conds}
        pair = lambda x, y, sel=None: S39.paired([_done(res[i][x]) for i in ids if sel is None or sched[i] in sel], [_done(res[i][y]) for i in ids if sel is None or sched[i] in sel])     # noqa: E731
        cmp = [(f"{m}@{lv}", f"track@{lv}") for lv in LEVELS for m in ("calib", "select", "active") if f"{m}@{lv}" in conds]
        pp = {f"{x} - {y}": pair(x, y) for x, y in cmp} | {"active@clean - oracle@clean": pair("active@clean", "oracle@clean")}
        strata = {name: {"tasks": int(sum(sched[i] in sel for i in ids)), "complete": {c: int(sum(_done(res[i][c]) for i in ids if sched[i] in sel)) for c in conds},
                         "paired_points": {f"{x} - {y}": pair(x, y, sel) for x, y in cmp}}
                  for name, sel in (("ordinary (no event, or only the fourth object displaced)", ORDINARY), ("displaced (a task object displaced)", DISPLACED))}
        out["composition"] = {"tasks": len(ids), "conditions": st, "paired_points": pp, "by_scheduled_event": strata, "by_set": {s: {"tasks": len(sets[s]), **{c: int(sum(_done(e[c]) for e in sets[s].values())) for c in conds}} for s in RESOLVABLE},
                              "ambiguous": {c: _stats([e[c] for e in sets["ambiguous"].values()], c) for c in PHASE_2["ambiguous"]}, "plain": {c: _stats([e[c] for e in sets["plain"].values()], c) for c in PHASE_2["plain"]},
                              "per_task": {i: {c: outcome(res[i][c]) for c in conds} for i in ids}}
        k = lambda c: st[c]["complete_within_750"]["k"]                 # noqa: E731
        # A: first decisions
        a = {"clauses": {}}
        for lv in LEVELS:
            T, B = [episode(res[i][f"active@{lv}"], f"active@{lv}") for i in ids], [episode(res[i][f"track@{lv}"], f"track@{lv}") for i in ids]
            d = S39.paired([x["first"] == "right" for x in T], [x["first"] == "right" for x in B])
            ab_t, ab_b, w_t, w_b = sum(x["first"] == "abstained" for x in T), sum(x["first"] == "abstained" for x in B), sum(x["first"] == "wrong" for x in T), sum(x["first"] == "wrong" for x in B)
            a[lv] = {"scenes": len(ids), "first_decision": {"active": dict(Counter(x["first"] for x in T)), "track": dict(Counter(x["first"] for x in B))}, "active_minus_track_right_points": d,
                     "first_decisions_after_an_overview": int(sum(bool(decisions(res[i][f"active@{lv}"]["looks"][f"active@{lv}"])[0].get("overview")) for i in ids))}
            a["clauses"][f"wrong_{lv}"] = w_t <= G_["A_max_wrong"] and w_t <= w_b
            if lv == "nominal":
                a["clauses"].update({"abstentions_cut_nominal": ab_b > 0 and ab_t <= (1 - G_["A_min_abstention_cut_nominal"]) * ab_b, "right_gain_nominal": d["ci95"][0] > 0})
            else:
                a["clauses"]["right_kept_clean"] = d["estimate"] >= -G_["A_max_right_loss_points_clean"]
        a["clauses"] = {x: bool(v) for x, v in a["clauses"].items()}
        a["pass"] = bool(all(a["clauses"].values()))
        g["A_confidence"] = a
        pairs = [(s, e) for s in ("twin", "ambiguous") for e_ in sets[s].values() for e in [e_]]
        c2 = {"clauses": {}, "observer": "active"}
        for lv in LEVELS:
            cond = f"active@{lv}"
            cases = _unobservable([(s, {**e[cond], "looks": e[cond]["looks"]}) for s in ("twin", "ambiguous") for e in sets[s].values()], cond)
            conf, cw = sum(v != "abstained" for _, v in cases), sum(v == "wrong" for _, v in cases)
            c2[lv] = {"cases": len(cases), "by_case": {kk: dict(Counter(v for q, v in cases if q == kk)) for kk in sorted({q for q, _ in cases})}, "state_returned": int(conf), "of_them_on_the_wrong_cube": int(cw)}
            c2["clauses"].update({f"confident_{lv}": bool(cases) and conf / len(cases) <= G_["C_max_confident"], f"confident_wrong_{lv}": cw <= G_["C_max_confident_wrong"]})
        c2["clauses"] = {x: bool(v) for x, v in c2["clauses"].items()}
        c2["pass"] = bool(all(c2["clauses"].values()))
        g["C_ambiguity"]["phase_2"] = c2
        del pairs
        dn, dc = pp["active@nominal - track@nominal"], pp["active@clean - track@clean"]
        cl = {"gain_nominal": dn["estimate"] >= G_["D_min_gain_points_nominal"] and dn["ci95"][0] > 0, "clean_kept": dc["estimate"] >= -G_["D_max_loss_points_clean"]}
        g["D_composition"] = {"complete": {c: k(c) for c in conds}, "of": len(ids), "active_minus_track": {"nominal": dn, "clean": dc}, "clauses": {x: bool(v) for x, v in cl.items()}, "pass": bool(all(cl.values()))}
        pl, am = out["composition"]["plain"], out["composition"]["ambiguous"]
        kp = lambda c: pl[c]["complete_within_750"]["k"]                # noqa: E731
        ce = {}
        for lv in LEVELS:
            ce[f"wrong_object_moves_{lv}"] = st[f"active@{lv}"]["wrong_object_moves"] <= G_["E_max_wrong_object_moves"]
            ce[f"monitor_stops_{lv}"] = st[f"active@{lv}"]["monitor_stops"] <= st[f"track@{lv}"]["monitor_stops"] + G_["E_max_extra_monitor_stops"]
            ce[f"horizon_{lv}"] = st[f"active@{lv}"]["completed_over_750"] <= st[f"track@{lv}"]["completed_over_750"] + 2
            ce[f"plain_{lv}"] = kp(f"active@{lv}") >= kp(f"track@{lv}") - G_["E_max_plain_loss"]
            ce[f"ambiguous_{lv}"] = am[f"active@{lv}"]["episodes_with_a_move"] <= G_["E_max_moved_on_ambiguous"]
        g["E_safety_regression"] = {"wrong_object_moves": {c: st[c]["wrong_object_moves"] for c in conds}, "monitor_stops": {c: st[c]["monitor_stops"] for c in conds}, "completed_over_750": {c: st[c]["completed_over_750"] for c in conds},
                                    "plain": {c: kp(c) for c in PHASE_2["plain"]}, "plain_tasks": len(sets["plain"]), "ambiguous_episodes_with_a_move": {c: am[c]["episodes_with_a_move"] for c in am}, "ambiguous_tasks": len(sets["ambiguous"]),
                                    "clauses": {x: bool(v) for x, v in ce.items()}, "pass": bool(all(ce.values())), "also_required": "leak tests and V2 tests pass; earlier checkpoint and evidence hashes unchanged (recorded in the manifest)"}
        g["C_ambiguity"]["pass"] = bool(g["C_ambiguity"]["phase_1"]["pass"] and c2["pass"])
        late = lambda c: int(sum(res[i][c].get("end") == "perception abstain" and bool(res[i][c]["moves"]) and not _both_twins(res[i][c]) for i in ids))     # noqa: E731
        bb = g["B_temporal"]
        bb["phase_2_avoidable_later_abstentions"] = {c: late(c) for c in conds if c != "oracle@clean"}
        for lv in LEVELS:
            bb["clauses"][f"phase_2_later_abstentions_{lv}"] = bool(late(f"active@{lv}") <= G_["B_max_later_abstention_share"] * late(f"track@{lv}"))
        bb["pass"] = bool(all(bb["clauses"].values()))
    else:
        g["C_ambiguity"]["pass"] = bool(g["C_ambiguity"]["phase_1"]["pass"])
    out["gate_results"] = g
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: v["pass"] for k, v in g.items()}, indent=1))


# ------------------------------------------------------------------------------------------------------------ protocol
def _dev():
    p = TRACES / "dev" / "development.json"
    return json.loads(p.read_text()) if p.exists() else {}


def protocol():
    import v2_f053_worker as W53
    import v2_f055_vision as F
    import v2_f056_observer as N
    import v2_f056_vision as Q
    import v2_f056_worker as W
    d = json.loads((TRACES / "diag" / "diagnosis.json").read_text())
    return {"feature": "V2-F056", "naming": "V1 has unrelated files f056*; this milestone is v2_f056_* and docs/v2_f056",
            "question": "can confidence-aware tracking distinguish recoverable identity uncertainty from genuine ambiguity, improving frozen-skill composition without unsafe object substitutions",
            "setup": "F055's benchmark, events, levels, executor and harness records (its files are imported unchanged), F052's depth perturbations and geometric observer, F047's nominal planner; frozen joint_s1000; nothing is trained. "
                     "Calibration, clearance margins, command limits and the place skill's object input are as in F052",
            "benchmark": {k: {**({x: v[x] for x in ("objects", "extra", "what")} if k in S55.SETS else {}), **HELD[k]} for k, v in {**S55.SETS, "plain": {}}.items()},
            "diagnosis": d, "conditions": W.__doc__.split("An observer or condition is")[1].split("Tasks, events")[0].strip(), "decisions": Q.__doc__, "tracking": N.__doc__,
            "what_the_observer_is_told": "as in F055: per task object the name's type, shape class and size rank, a reference colour (F055's catalogue, unchanged), and the task's spatial designation where there is one. The constants "
                                         "below were set on development scenes whose clusters the harness had labelled; no label, pose, size or object id is available when a decision is made",
            "parameters": {"poor_points": Q.POOR_POINTS, "app_max_poor": Q.APP_MAX_POOR, "sigma_t": list(Q.SIGMA_T), "fit_max": Q.FIT_MAX, "colour_differs": Q.COLOUR_DIFFERS, "kept_from_f055": {"app_max": F.APP_MAX, "app_margin": F.APP_MARGIN,
                           "app_track": F.APP_TRACK, "alike_size_m": F.ALIKE_SIZE_M, "relation_margin_m": F.REL_MARGIN_M, "fill_gap": F.FILL_GAP, "size_gap_m": F.SIZE_GAP_M, "square_tol_m": F.SQUARE_TOL_M},
                           "overview": {"max_per_episode": W.MAX_VIEWS, "height_m": W53.OVERVIEW_HEIGHT_M, "max_steps": W53.OVERVIEW_MAX_STEPS, "budget": "only while steps so far + the move's maximum + 180 per remaining pick-and-place fit in 750"}},
            "phase_1": {"sets": list(S55.SETS), "observers": PHASE_1, "execution": "scripted experts on true poses; all observers look at every observation of the same episode; no overview (an observer does not move the robot)"},
            "phase_2": PHASE_2, "primary": PRIMARY, "baseline": BASE,
            "metrics": {"identity": "F055's: per task object and look `right` within 20 mm of its object, `wrong` within 20 mm of another object, `off` otherwise", "decision": decisions.__doc__,
                        "episode reading": S55.episode.__doc__, "wrong-object move": "a move whose believed object position is nearer to another object than to its own",
                        "ordinary and displaced tasks": "by the task's scheduled event: none or only the fourth object displaced; a task object displaced (alone or with the fourth object)"},
            "seeds": {"development": "F055's development (520000-521103) and held-out (530000-534204) tasks: the latter were diagnosed and used to set the constants, so they are development data here", "held-out": {k: v["first"] for k, v in HELD.items()}},
            "exclusion": "a task whose reset fails the existing validity check is excluded under all conditions; nothing else is excluded",
            "development_findings": _dev(), "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired bootstrap differences over scenes; one realization per task and condition"}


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
            ts = [t for i, k in enumerate(KINDS) for t in (F.task(h["first"] + 100 * i + j, k) for j in range(h["per_kind"])) if t is not None]
            for t in ts:
                t.update({"set": "plain", "id": f"plain_{t['id']}"})
        else:
            ts = S55.make(name, h["first"], h["per_kind"])
        f = TRACES / "tasks" / f"{name}.json"
        f.write_text(json.dumps(ts, indent=1) + "\n")
        out[name] = {"tasks": len(ts), "sha256": sha(f), "events": dict(Counter((t.get("event") or {}).get("kind", "none") for t in ts)), "ids": [t["id"] for t in ts]}
        print(name, out[name]["tasks"], out[name]["events"])
    (OUT / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fs = {"diagnosis": diagnosis, "freeze": freeze, "tasks": tasks, "plan": plan, "summary": summary}
    if cmd in fs:
        fs[cmd]()
    elif cmd == "show":
        for k, v in S55.identity(_jsonl(ROOT, sys.argv[2])).items():
            print(f"{k:28s} n {v['episodes']:3d} first {v['first_look']} wrong {v['wrong_object_looks']} off {v['off_object_looks']} switches {v['identity_switches']} later-abstain {v['episodes_abstaining_later']} (no event {v['episodes_abstaining_later_without_an_event']})")
            for e, b in v["after_event"].items():
                print(f"      {e}: {b}")
    else:
        sys.exit(__doc__)
