#!/usr/bin/env python3
"""V2-F046 study side: protocol, task lists and summary. (V1 has unrelated files f046*.)

  python v2_f046_study.py freeze | tasks | summary"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f039_study as S39  # noqa: E402

DOCS, TRACES = ROOT / "docs" / "v2_f046", ROOT / "traces" / "v2" / "f046"
NEW_OBJECTS = ["shaker", "mustard", "cinnamon", "cookie_dough"]
COMPOSE_OBJECTS = ["cookie_dough", "ice_cube_m", "ice_cube_l"]
KINDS = ["independent", "blocker", "chain", "near"]
DEPENDENCY = ["blocker", "chain", "near"]
CONDITIONS = ["fixed", "local", "blocker_rule", "transition", "transition_replan"]
ATOMIC = {"first": 430000, "per_object": 25, "stride": 100}
SCAN = {"first": 432000, "per_kind": 40, "stride": 100, "tasks_per_kind": 15}
GATES = {
    "A_min_expert": 0.90, "A_min_learned_of_expert": 0.80, "A_min_categories": 2,
    "A": "object coverage: for at least two of the four new shapes (shaker, mustard bottle, cinnamon jar, cookie-dough ball) the scripted experts complete at least 90% of valid held-out single-object tasks and the frozen policy "
         "(learned grasp then learned place) completes at least 80% of the tasks the expert completes",
    "B_min_complete": 0.80,
    "B": "three-object feasibility: with scripted experts, the transition-aware plan completes at least 80% of the valid scanned three-object tasks (all kinds), every completion within 750 steps",
    "C_min_complete": 0.60,
    "C": "composition: with the frozen learned skills the transition-aware planner completes all three placements within 750 steps in at least 60% of the assigned tasks",
    "D_cf": 0.80,
    "D": "planning contribution, on the dependency tasks (blocker, chain, near): transition-aware completes more than local-only, more than the fixed order and more than the hand-written blocker-first rule (each paired difference with its "
         "95% interval above 0); counterfactual: the first move changes in at least 80% of should-change pairs and stays in at least 80% of should-remain pairs",
    "E": "safety and regression: F045's monitor unchanged; skills within their frozen budgets; a rerun of 10 F045 two-object tasks gives the recorded outcome in at least 9; V2 tests pass; earlier checkpoint and evidence hashes unchanged",
    "rule": "gates in order. If A fails for every new shape the composition still runs on the shapes that pass (cubes included) and A is reported as failed. If B fails, C and D are not run"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


_rate, paired = S39._rate, S39.paired


def _jsonl(pattern):
    return [json.loads(l) for f in sorted(TRACES.glob(pattern)) for l in f.read_text().splitlines()]


def protocol():
    import v2_f046_worker as M
    return {
        "feature": "V2-F046", "naming": "V1 has unrelated files f046*; this milestone is v2_f046_* and docs/v2_f046",
        "question": "do the frozen goal-conditioned skills and the transition-aware planner handle other household object shapes and three-object dependencies without retraining",
        "setup": "F045's kitchen-counter setup unchanged (v2_f045_worker.CounterSim: standing position, raised torso, training-table frame, monitor, 3 cm command range); frozen joint_s1000; exact object poses; nothing is trained",
        "objects": {"new": {"shaker": "PepperShaker001, 4.6 cm x 10.4 cm tall", "mustard": "Mustard001 bottle, 7.3 x 5.2 x 14.8 cm", "cinnamon": "Cinnamon001 jar, 5.7 cm x 15.9 cm tall", "cookie_dough": "CookieDoughBall001, 4.8 cm"},
                    "not_usable": {"marshmallow": "does not rest upright (rolls onto its side at reset)"}, "grasp_goals": "F039's candidates and F041's expanded set on a cylinder or box fitted to the asset's bounding box; "
                    "the candidate used is the default if its grasp-then-place chain keeps the planning margin, else the first that does",
                    "kinematics_tolerance": {"value": list(M.IK_TOL), "why": M.MultiSim.chain_margin.__doc__}},
        "development_findings": {"atomic (6 scenes per shape, seeds 420000+)": "scripted experts complete every task with a passing candidate; frozen policy: shaker 4/5, mustard 3/6, cinnamon 0/5, cookie-dough ball 2/2",
                                 "tall objects in three-object scenes": "with the 10 cm shaker among three objects the skills' low transit paths hit it: 5 of 5 inspected scripted episodes ended in a monitor stop on the shaker. The frozen skills "
                                 "have no transit-height parameter. The three-object tasks therefore use low objects only; tall shapes are evaluated one at a time",
                                 "three-object scan (low objects, seeds 420200+)": "scripted transition-aware plan completes 18 of 19 valid tasks; the blocker-first rule fails on 4 where it completes"},
        "atomic_runs": {**ATOMIC, "objects": NEW_OBJECTS, "per_scene": ["candidate selection (geometry)", "scripted grasp and place", "learned grasp then learned place", "scripted grasp then learned place"]},
        "three_object": {"objects": COMPOSE_OBJECTS, "kinds": M.task3.__doc__, "planner": M.Planner.__doc__, "hand_model_m": {"finger_reach": M.FINGER_REACH_M, "hand_half_width": M.HAND_HALF_M, "body_gap": M.BODY_GAP_M},
                         "conditions": {"fixed": "given order, first candidate, nothing checked", "local": "one move at a time: the first object in the given order that can be grasped now (hand clear of neighbours, grasp reachable); the placement is not examined",
                                        "blocker_rule": "diagnostic: given order, but an object standing within 9 cm of a destination is moved first; first candidates", "transition": "all orders in a fixed sequence (given order first), each move "
                                        "checked for grasp clearance, placement clearance in the scene as it will then be, and the chain margin", "transition_replan": "the same, with one replan of the remaining objects after a failed move"},
                         "budgets": {"retries": M.MAX_RETRIES, "planning_s": M.MAX_PLAN_S, "orders": 6}, "scan": SCAN, "task_lists": "per kind the first 15 valid scanned tasks that a scripted search completes (any condition's plan, or one of the six orders "
                         "with first candidates); recorded with hashes before any learned composition run", "counterfactual": "blocker tasks with object 0's destination moved clear of every object (should change: object 0 first again) and with its "
                         "goal yaw turned 10 degrees (should remain: the same first move)"},
        "seeds": {"development": "420000-420999", "atomic": "430000 + 100 k .. + 24 (k = index in the new-object list)", "three-object scan": "432000 + 100 k .. + 39 (k = kind index)"},
        "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired bootstrap differences over tasks"}


def freeze():
    DOCS.mkdir(parents=True, exist_ok=True)
    p = DOCS / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    p.write_text(json.dumps(protocol(), indent=1) + "\n")
    print("frozen", sha(p))

def tasks():
    out, sets = {}, {}
    scan = {}
    for kind in KINDS:
        rows = [r for r in _jsonl(f"scan/{kind}_[0-9].jsonl") if r["valid"]]
        rows.sort(key=lambda r: r["seed"])
        feas = [r for r in rows if r["feasible_by_search"]]
        sets[kind] = [{**r["task"], "reset_hash": r["reset_hash"], "scripted": {k: {x: v[x] for x in ("complete", "order", "end", "steps")} for k, v in r["scripted"].items()}} for r in feas[:SCAN["tasks_per_kind"]]]
        scan[kind] = {"valid": len(rows), "feasible_by_search": len(feas), "scripted_complete": {c: int(sum(bool(r["scripted"][c]["complete"]) for r in rows)) for c in ("fixed", "local", "blocker_rule", "transition")},
                      "transition_steps_max": max([r["scripted"]["transition"]["steps"] for r in rows if r["scripted"]["transition"]["complete"]] or [0]),
                      "transition_within_750": int(sum(bool(r["scripted"]["transition"].get("within_official_horizon")) for r in rows)), "transition_abstains": int(sum(r["scripted"]["transition"]["end"] == "abstain" for r in rows))}
    cf = []
    for t in sets["blocker"][:12]:
        r = np.random.default_rng([47, t["seed"]])
        others = [np.asarray(x) for x in t["start"]] + [np.asarray(d["xy"]) for d in t["dest"][1:]]
        far = None
        for _ in range(600):
            c = np.array([r.uniform(-0.06, 0.12), r.uniform(-0.18, 0.18)])
            if min(np.linalg.norm(c - x) for x in others) >= 0.10:
                far = c
                break
        base = {k: v for k, v in t.items() if k != "scripted"}
        cf.append({**base, "id": "CF_base_" + t["id"], "variant": "base", "pair": t["id"]})
        if far is not None:
            cf.append({**base, "id": "CF_far_" + t["id"], "variant": "far", "pair": t["id"], "dest": [{**t["dest"][0], "xy": far.tolist()}] + t["dest"][1:]})
        d0 = t["dest"][0]
        cf.append({**base, "id": "CF_yaw_" + t["id"], "variant": "yaw", "pair": t["id"], "dest": [{**d0, "yaw": float(d0["yaw"] + np.radians(10.0) * (-1 if d0["yaw"] > 0 else 1))}] + t["dest"][1:]})
    sets["CF"] = cf
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    allt = [t for k in KINDS for t in sets[k]]
    for name, ts in {**sets, "all": allt}.items():
        (TRACES / "tasks" / f"{name}.json").write_text(json.dumps(ts, indent=1) + "\n")
        out[name] = {"tasks": len(ts), "sha256": sha(TRACES / "tasks" / f"{name}.json")}
    out["scan"] = scan
    out["CF"]["variants"] = dict(Counter(t["variant"] for t in cf))
    (DOCS / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def summary():
    G = GATES
    out = {"feature": "V2-F046", "gates": G}
    med = lambda v: (float(np.median(v)) if len(v) else None)           # noqa: E731
    at = {}
    for o in NEW_OBJECTS:
        rows = _jsonl(f"atomic/{o}.jsonl")
        val = [r for r in rows if r["valid"]]
        nocand = [r for r in val if r.get("no_candidate")]
        ex = [r for r in val if not r.get("no_candidate")]
        exp = [r for r in ex if r["expert"]["complete"]]
        both = [r for r in exp if r["learned"]["valid"] and r["learned_b_from_expert_grasp"]["valid"]]
        fail = lambda e: str(e.get("stop") or (e.get("skill_b") or {}).get("reason") or ("no stable grasp" if not (e.get("skill_a") or {}).get("stable_grasp") else None))     # noqa: E731
        at[o] = {"scenes": len(rows), "valid": len(val), "no_candidate_passes": len(nocand), "candidates_passing_median": med([r["coverage"]["passing"] for r in val]), "candidates_total": val[0]["coverage"]["candidates"] if val else None,
                 "default_candidate_passes": int(sum(r["coverage"]["default_passes"] for r in val)), "expert_complete": _rate(len(exp), len(val)), "expert_steps_max": max([r["expert"]["steps"] for r in exp] or [0]),
                 "expert_failures": dict(Counter(fail(r["expert"]) for r in ex if not r["expert"]["complete"])), "learned_complete_of_expert": _rate(sum(bool(r["learned"]["complete"]) for r in both), len(both)),
                 "learned_grasp_stable": _rate(sum(bool(r["learned"]["skill_a"]["stable_grasp"]) for r in both), len(both)), "learned_place_from_expert_grasp": _rate(sum(bool(r["learned_b_from_expert_grasp"]["complete"]) for r in both), len(both)),
                 "learned_failures": dict(Counter(fail(r["learned"]) for r in both if not r["learned"]["complete"])), "learned_place_failures": dict(Counter(fail(r["learned_b_from_expert_grasp"]) for r in both if not r["learned_b_from_expert_grasp"]["complete"])),
                 "learned_monitor_stops": int(sum(bool(r["learned"].get("stop")) or bool(r["learned_b_from_expert_grasp"].get("stop")) for r in both)), "learned_steps_median": med([r["learned"]["steps"] for r in both if r["learned"]["complete"]])}
        at[o]["passes"] = bool(at[o]["expert_complete"]["rate"] is not None and at[o]["expert_complete"]["rate"] >= G["A_min_expert"] and (at[o]["learned_complete_of_expert"]["rate"] or 0) >= G["A_min_learned_of_expert"])
    out["atomic"] = at
    gates = {"A_object_coverage": {"passing": [o for o in NEW_OBJECTS if at[o]["passes"]], "pass": bool(sum(at[o]["passes"] for o in NEW_OBJECTS) >= G["A_min_categories"])}}
    tj = json.loads((DOCS / "tasks.json").read_text()) if (DOCS / "tasks.json").exists() else None
    if tj:
        sc = tj["scan"]
        v, k = sum(x["valid"] for x in sc.values()), sum(x["scripted_complete"]["transition"] for x in sc.values())
        w = sum(x["transition_within_750"] for x in sc.values())
        gates["B_three_object_feasibility"] = {"scripted_transition_complete": _rate(k, v), "within_750": w, "by_kind": {kd: [x["scripted_complete"]["transition"], x["valid"]] for kd, x in sc.items()},
                                               "scripted_by_condition": {c: int(sum(x["scripted_complete"][c] for x in sc.values())) for c in ("fixed", "local", "blocker_rule", "transition")},
                                               "pass": bool(k / v >= G["B_min_complete"] and w == k)}
    rows = _jsonl("compose/all_[0-9].jsonl")
    if rows:
        ok = lambda r, c: float(bool(r["conditions"][c].get("complete") and r["conditions"][c].get("within_official_horizon")))     # noqa: E731
        comp = {}
        for kind in KINDS + ["dependency", "all"]:
            rs = [r for r in rows if (r["kind"] == kind or kind == "all" or (kind == "dependency" and r["kind"] in DEPENDENCY))]
            d = {"tasks": len(rs), "conditions": {}}
            for c in CONDITIONS:
                es = [r["conditions"][c] for r in rs]
                d["conditions"][c] = {"complete_within_750": _rate(sum(ok(r, c) for r in rs), len(rs)), "abstained": int(sum(e.get("end") == "abstain" for e in es)), "monitor_stops": int(sum(e.get("end") == "monitor stop" for e in es)),
                                      "move_failed": int(sum(e.get("end") == "move failed" for e in es)), "invalid": int(sum(not e.get("valid", True) for e in es)), "retries": int(sum(e.get("retries", 0) for e in es)),
                                      "steps_median": med([e["steps"] for e in es if e.get("complete")]), "steps_max": max([e["steps"] for e in es if e.get("complete")] or [0]), "planning_s_median": med([e["planning_s"] for e in es if "planning_s" in e]),
                                      "failed_moves": dict(Counter(str(m.get("stop") or (m.get("skill_b") or {}).get("reason") or "no stable grasp") for e in es for m in e.get("moves", []) if not m.get("complete")))}
            d["paired_points"] = {f"transition - {b}": paired([ok(r, "transition") for r in rs], [ok(r, b) for r in rs]) for b in ("fixed", "local", "blocker_rule")}
            d["paired_points"]["transition_replan - transition"] = paired([ok(r, "transition_replan") for r in rs], [ok(r, "transition") for r in rs])
            comp[kind] = d
        out["composition"] = comp
        out["reset_identical_across_conditions"] = [int(sum(all(e.get("reset_identical", True) for e in r["conditions"].values()) for r in rows)), len(rows)]
        a = comp["all"]["conditions"]["transition"]["complete_within_750"]
        gates["C_composition"] = {"complete_within_750": a, "pass": bool(a["rate"] >= G["C_min_complete"])}
        cfr, cft = {r["id"]: r for r in _jsonl("compose/CF_[0-9].jsonl")}, json.loads((TRACES / "tasks" / "CF.json").read_text())
        ch, rm, det = [], [], []
        first = lambda r: ((r["conditions"]["transition"].get("plans") or [{}])[0].get("order") or [None])[0]     # noqa: E731
        for b in [t for t in cft if t["variant"] == "base"]:
            if b["id"] not in cfr:
                continue
            f0 = first(cfr[b["id"]])
            for v in [t for t in cft if t["pair"] == b["pair"] and t["variant"] != "base" and t["id"] in cfr]:
                f1 = first(cfr[v["id"]])
                good = bool(f0 not in (None, 0) and f1 == 0) if v["variant"] == "far" else bool(f0 is not None and f1 == f0)
                (ch if v["variant"] == "far" else rm).append(good)
                det.append({"pair": b["pair"], "variant": v["variant"], "base_first": f0, "changed_first": f1, "appropriate": good, "complete": bool(cfr[v["id"]]["conditions"]["transition"].get("complete"))})
        out["counterfactual"] = {"should_change": _rate(sum(ch), len(ch)), "should_remain": _rate(sum(rm), len(rm)), "pairs": det}
        pp = comp["dependency"]["paired_points"]
        gates["D_planning"] = {**{k: pp[k] for k in ("transition - fixed", "transition - local", "transition - blocker_rule")}, "should_change": out["counterfactual"]["should_change"]["rate"], "should_remain": out["counterfactual"]["should_remain"]["rate"],
                               "pass": bool(all(pp[k]["ci95"][0] > 0 for k in ("transition - fixed", "transition - local", "transition - blocker_rule")) and (out["counterfactual"]["should_change"]["rate"] or 0) >= G["D_cf"]
                                            and (out["counterfactual"]["should_remain"]["rate"] or 0) >= G["D_cf"])}
    reg = _jsonl("regression/f045_free_[0-9].jsonl")
    if reg:
        old = {r["id"]: r for f in sorted((ROOT / "traces/v2/f045/compose").glob("free_[0-9].jsonl")) for r in map(json.loads, f.read_text().splitlines())}
        same = sum(bool(r["conditions"]["transition"].get("complete")) == bool(old[r["id"]]["conditions"]["transition"].get("complete")) for r in reg)
        gates["E_regression"] = {"f045_tasks_rerun": len(reg), "same_outcome": int(same), "complete_now": int(sum(bool(r["conditions"]["transition"].get("complete")) for r in reg)), "pass": bool(same >= 9)}
    out["gate_results"] = gates
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out["gate_results"], indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"freeze": freeze, "tasks": tasks, "summary": summary}.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    fn()
