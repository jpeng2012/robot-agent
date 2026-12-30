#!/usr/bin/env python3
"""V2-F047 study side: protocol, task lists and summary. (V1 has unrelated files f047*.)

  python v2_f047_study.py freeze | tasks | summary"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f039_study as S39  # noqa: E402

DOCS, TRACES, F046 = ROOT / "docs" / "v2_f047", ROOT / "traces" / "v2" / "f047", ROOT / "traces" / "v2" / "f046"
BUFFER_KINDS, INFEASIBLE_KINDS, REGRESSION_KINDS = ["swap", "cycle", "crowded"], ["overlap", "stay_conflict", "no_area"], ["independent", "blocker"]
KINDS = BUFFER_KINDS + INFEASIBLE_KINDS
CONDITIONS = ["fixed", "blocker_rule", "buffer_rule", "multistep", "multistep_replan"]
SCAN = {"first": 442000, "stride": 100, "per_kind": {"swap": 30, "cycle": 30, "crowded": 30, "overlap": 20, "stay_conflict": 20, "no_area": 20}, "tasks_per_buffer_kind": 15, "tasks_per_infeasible_kind": 10, "counterfactual_swaps": 12}
F046_TRANSITION_ON_REGRESSION = 25                                       # F046: transition-aware completed 13 of 15 independent and 12 of 15 blocker tasks
GATES = {
    "A_min_complete": 0.70, "A_min_four_move": 0.60,
    "A": "expert feasibility: with scripted experts the multi-step plan completes, within 750 steps, at least 70% of the valid scanned tasks that need a temporary placement (swap, cycle, crowded), and at least 60% of those whose plan has four moves",
    "B_min_plan": 0.85, "B_max_contact_stops": 0.05, "B_min_abstain": 0.95,
    "B": "planning correctness: the planner returns a sequence for at least 85% of the valid scanned swap, cycle and crowded tasks; at most 5% of its scripted executions end in a monitor stop for contact with or displacement of "
         "another object or contact with the kitchen; it abstains before any move on at least 95% of the valid scanned infeasible tasks; every planning call ends within the 60 s budget",
    "C_min_complete": 0.60,
    "C": "learned composition: with the frozen joint_s1000 the multi-step planner completes, within 750 steps and with every goal met in the observed final scene, at least 60% of the 45 assigned swap, cycle and crowded tasks",
    "D_cf": 0.80,
    "D": "planning contribution: on the 45 assigned swap, cycle and crowded tasks, multi-step completes more than the buffer-aware hand-written rule (paired difference with its 95% interval above 0); counterfactual: the decision "
         "changes in at least 80% of should-change pairs and stays in at least 80% of should-remain pairs. Differences from the fixed order and the blocker-first rule are reported, not gated",
    "E_min_regression": 22,
    "E": "safety and regression: F045's monitor and command range unchanged; on F046's 15 independent and 15 blocker tasks the multi-step planner with the learned skills completes at least 22 (F046's transition-aware planner: 25); "
         "V2 tests pass; earlier checkpoint and evidence hashes unchanged",
    "rule": "gates in order. If A or B fails, no learned-policy run is made and C and D are reported as not evaluated"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


_rate, paired = S39._rate, S39.paired
med = lambda v: (float(np.median(v)) if len(v) else None)               # noqa: E731


def _jsonl(pattern, root=TRACES):
    return [json.loads(l) for f in sorted(root.glob(pattern)) for l in f.read_text().splitlines()]


def protocol(dev):
    import v2_f047_worker as F
    return {
        "feature": "V2-F047", "naming": "V1 has unrelated files f047*; this milestone is v2_f047_* and docs/v2_f047",
        "question": "can a planner compose the frozen goal-conditioned skills to solve tasks that need temporary placements and multi-step dependencies, and does it do better than a strong hand-written rule",
        "setup": "F046's simulator on F045's kitchen-counter setup, unchanged (monitor, 3 cm command range, exact object poses); frozen joint_s1000; objects " + ", ".join(F.OBJECTS) + "; nothing is trained",
        "tasks": {"kinds": F.task.__doc__, "regression": "F046's 15 independent and 15 blocker tasks (traces/v2/f046/tasks, hashes in docs/v2_f046/tasks.json), unchanged",
                  "selection": "per kind the first valid resets in seed order (15 per swap, cycle and crowded; 10 per infeasible kind). No task is dropped for being hard or unsolved"},
        "prediction_model": F.Model.__doc__,
        "conditions": {"fixed": "given order, direct destinations, default grasp, nothing checked", "blocker_rule": F.plan_direct.__doc__, "buffer_rule": F.plan_buffer_rule.__doc__, "multistep": F.plan_multistep.__doc__,
                       "multistep_replan": "multistep; one replan from the observed scene after a failed (not stopped) move or a failed verification of the next move, with the moves the horizon still allows",
                       "execution": F.run.__doc__, "information": "all conditions read the same observed poses; buffer_rule and multistep use the same move check, candidates and temporary-placement grid"},
        "budgets": {"predicted_steps_per_move": F.PRED_STEPS_PER_MOVE, "max_moves": F.MAX_MOVES, "official_horizon": F.OFFICIAL_HORIZON, "planning_s": F.MAX_PLAN_S, "planning_nodes": F.MAX_NODES, "replans": F.MAX_RETRIES,
                    "temporary_placement_grid_m": {"x": F.BUFFER_X.tolist(), "y": F.BUFFER_Y.tolist()}, "hand_model_m": {"finger_reach": F.M.FINGER_REACH_M, "hand_half_width": F.M.HAND_HALF_M, "body_gap": F.M.BODY_GAP_M},
                    "occupied_m": F.M.OCCUPIED_M, "chain_margin_rad": F.S37.CHAIN_MARGIN_RAD, "kinematics_tolerance": list(F.M.IK_TOL)},
        "scan": {**SCAN, "what": "scripted experts only: every condition's plan and its outcome; dead-end count of first temporary placements; the naive rule's plan (never executed)"},
        "counterfactual": "from the first 12 assigned swap tasks, start scene unchanged: `direct` object 0's destination moved clear of everything (should change: no temporary placement); `blocked` object 2's destination moved onto the "
                          "base plan's temporary placement (should change: another temporary placement, at least 9 cm from the new destination); `area` temporary placements allowed only in the half of the workspace that does not "
                          "contain the base one (should change: a temporary placement inside that half); `yaw` object 0's goal yaw turned 10 degrees (should remain: same first move). Judged on the multi-step plan; each is also executed",
        "seeds": {"development": "440000-440999", "scan": "442000 + 100 k + i (k = kind index in " + str(KINDS) + ")"},
        "development_findings": dev, "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired bootstrap differences over tasks; one realization per task and condition"}


def _dev():
    out = {}
    for k in KINDS:
        rows = [r for r in _jsonl(f"dev/{k}_b.jsonl") if r["valid"]]
        out[k] = {"valid": len(rows), **{c: {"plans": int(sum(r["scripted"][c]["plan"]["action"] == "SELECT" for r in rows)), "scripted_complete": int(sum(bool(r["scripted"][c]["complete"]) for r in rows))} for c in ("buffer_rule", "multistep")},
                  "multistep_steps_max": max([r["scripted"]["multistep"]["steps"] or 0 for r in rows] or [0])}
    lr = _jsonl("dev/learned.jsonl")
    return {"scripted scan with the final rule and planner, seeds 440200+ (overlap and stay_conflict: plans only)": out,
            "first scan, seeds 440100+": "the hand-written rule was strengthened twice after it: its temporary placement keeps 9 cm from goal positions still to be filled (it had put the same object down twice), and an object already at its goal no "
                                         "longer makes it abstain (it had abstained on 3 of 12 crowded tasks). The planner gained the goal-configuration check (exhausting the search on infeasible tasks took up to 30 s)",
            "learned check (4 development tasks, frozen joint_s1000)": {r["id"]: {c: [e.get("end"), e.get("steps")] for c, e in r["conditions"].items()} for r in lr},
            "after the learned check": "the executor takes the first grasp candidate that passes on the observed pose instead of insisting on the planned one"}


def freeze():
    DOCS.mkdir(parents=True, exist_ok=True)
    p = DOCS / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    p.write_text(json.dumps(protocol(_dev()), indent=1) + "\n")
    print("frozen", sha(p))


def _strip(r):
    return {**r["task"], "reset_hash": r["reset_hash"]}


def tasks():
    sets, scan = {}, {}
    for kind in KINDS:
        rows = sorted([r for r in _jsonl(f"scan/{kind}.jsonl") if r["valid"]], key=lambda r: r["seed"])
        n = SCAN["tasks_per_buffer_kind"] if kind in BUFFER_KINDS else SCAN["tasks_per_infeasible_kind"]
        sets[kind] = [_strip(r) for r in rows[:n]]
    for kind in REGRESSION_KINDS:
        sets["f046_" + kind] = [{k: v for k, v in t.items() if k != "scripted"} for t in json.loads((F046 / "tasks" / f"{kind}.json").read_text())]
    cf = []
    rows = {r["task"]["id"]: r for r in _jsonl("scan/swap.jsonl") if r["valid"]}
    for t in sets["swap"][:SCAN["counterfactual_swaps"]]:
        plan = rows[t["id"]]["scripted"]["multistep"]["plan"]
        buf = next((s["target"][:2] for s in plan["steps"] or [] if s["buffer"]), None)
        r = np.random.default_rng([48, t["seed"]])
        pts = [np.asarray(x) for x in t["start"]] + [np.asarray(d["xy"]) for d in t["dest"][1:]]
        far = next((c for c in (np.array([r.uniform(-0.06, 0.12), r.uniform(-0.18, 0.18)]) for _ in range(2000)) if min(np.linalg.norm(c - x) for x in pts) >= 0.10), None)
        mk = lambda v, **kw: cf.append({**t, "id": f"CF_{v}_{t['id']}", "variant": v, "pair": t["id"], "base_buffer": buf, **kw})     # noqa: E731
        d0 = t["dest"][0]
        if far is not None:
            mk("direct", dest=[{**d0, "xy": far.tolist()}] + t["dest"][1:])
        mk("yaw", dest=[{**d0, "yaw": float(d0["yaw"] + np.radians(10.0) * (-1 if d0["yaw"] > 0 else 1))}] + t["dest"][1:])
        if buf is not None:
            if np.linalg.norm(np.asarray(buf) - np.asarray(t["start"][2])) >= 0.08:
                mk("blocked", dest=t["dest"][:2] + [{"xy": list(buf), "yaw": float(r.uniform(-np.pi / 6, np.pi / 6)), "radius_m": t["dest"][2]["radius_m"]}], stay=[False, False, False])
            mk("area", area=[[-0.06, 0.12], [0.0, 0.18] if buf[1] < 0 else [-0.18, 0.0]])
    sets["CF"] = cf
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    sets["main"] = [t for k in BUFFER_KINDS + INFEASIBLE_KINDS for t in sets[k]] + [t for k in REGRESSION_KINDS for t in sets["f046_" + k]]
    out = {}
    for name, ts in sets.items():
        (TRACES / "tasks" / f"{name}.json").write_text(json.dumps(ts, indent=1) + "\n")
        out[name] = {"tasks": len(ts), "sha256": sha(TRACES / "tasks" / f"{name}.json")}
    out["CF"]["variants"] = dict(Counter(t["variant"] for t in cf))
    out["f046_task_files_sha256"] = {k: sha(F046 / "tasks" / f"{k}.json") for k in REGRESSION_KINDS}
    (DOCS / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


CONTACT = ("contact with another object", "another object displaced", "robot contact with the kitchen")


def _why(mv):
    return str(mv.get("stop") or mv.get("reason") or (mv.get("skill_b") or {}).get("reason") or "no stable grasp")


def scan_summary():
    out = {}
    for kind in KINDS:
        rows = [r for r in _jsonl(f"scan/{kind}.jsonl") if r["valid"]]
        d = {"scenes": len(_jsonl(f"scan/{kind}.jsonl")), "valid": len(rows), "conditions": {}}
        for c in ("fixed", "blocker_rule", "buffer_rule", "multistep"):
            es = [r["scripted"][c] for r in rows]
            ex = [e for e in es if e["plan"]["action"] == "SELECT"]
            d["conditions"][c] = {"plans": len(ex), "abstain_reasons": dict(Counter(e["plan"].get("reason") for e in es if e["plan"]["action"] != "SELECT")), "complete_within_750": int(sum(bool(e.get("within_official_horizon")) for e in es)),
                                  "complete": int(sum(bool(e.get("complete")) for e in es)), "monitor_stops": int(sum(e.get("end") == "monitor stop" for e in es)),
                                  "contact_stops": int(sum(any(str(m.get("stop") or "").startswith(CONTACT) for m in e.get("moves", [])) for e in es)),
                                  "ends": dict(Counter(str(e.get("end")) for e in ex)), "failed_moves": dict(Counter(_why(m) for e in ex for m in e["moves"] if not m["complete"])),
                                  "moves_planned": dict(Counter(len(e["plan"]["steps"]) for e in ex)), "steps_median": med([e["steps"] for e in ex if e.get("complete")]), "steps_max": max([e["steps"] for e in ex if e.get("complete")] or [0]),
                                  "four_move": [int(sum(bool(e.get("within_official_horizon")) for e in ex if len(e["plan"]["steps"]) == 4)), int(sum(len(e["plan"]["steps"]) == 4 for e in ex))],
                                  "planning_s_max": max([e["plan"]["planning_s"] for e in es] or [0]), "planning_s_median": med([e["plan"]["planning_s"] for e in es]), "nodes_median": med([e["plan"]["nodes"] for e in es]),
                                  "nodes_max": max([e["plan"]["nodes"] for e in es] or [0])}
        if kind in BUFFER_KINDS:
            de = [r["dead_ends"] for r in rows]
            d["first_temporary_placements"] = {"valid_now_median": med([x["valid_now"] for x in de]), "dead_end_fraction_median": med([x["dead"] / x["valid_now"] for x in de if x["valid_now"]]),
                                               "naive_rule_plans": int(sum(r["naive_buffer_plan"]["action"] == "SELECT" for r in rows)), "naive_rule_abstain_reasons": dict(Counter(r["naive_buffer_plan"].get("reason") for r in rows if r["naive_buffer_plan"]["action"] != "SELECT"))}
            d["same_plan_rule_and_multistep"] = int(sum(json.dumps(r["scripted"]["buffer_rule"]["plan"]["steps"]) == json.dumps(r["scripted"]["multistep"]["plan"]["steps"]) for r in rows))
        out[kind] = d
    return out


def summary():
    G = GATES
    out = {"feature": "V2-F047", "gates": G}
    sc = out["scan"] = scan_summary()
    gates = {}
    bv = sum(sc[k]["valid"] for k in BUFFER_KINDS)
    ms = lambda k, f: sc[k]["conditions"]["multistep"][f]               # noqa: E731
    ok, plans = sum(ms(k, "complete_within_750") for k in BUFFER_KINDS), sum(ms(k, "plans") for k in BUFFER_KINDS)
    four = [sum(ms(k, "four_move")[i] for k in BUFFER_KINDS) for i in (0, 1)]
    gates["A_expert_feasibility"] = {"multistep_scripted_within_750": _rate(ok, bv), "four_move_plans_within_750": _rate(*four), "steps_max": max(ms(k, "steps_max") for k in BUFFER_KINDS),
                                     "by_condition": {c: int(sum(sc[k]["conditions"][c]["complete_within_750"] for k in BUFFER_KINDS)) for c in ("fixed", "blocker_rule", "buffer_rule", "multistep")},
                                     "pass": bool(bv and ok / bv >= G["A_min_complete"] and four[1] and four[0] / four[1] >= G["A_min_four_move"])}
    iv = sum(sc[k]["valid"] for k in INFEASIBLE_KINDS)
    ab = sum(sc[k]["valid"] - ms(k, "plans") for k in INFEASIBLE_KINDS)
    cs, tmax = sum(ms(k, "contact_stops") for k in BUFFER_KINDS), max(sc[k]["conditions"][c]["planning_s_max"] for k in KINDS for c in ("buffer_rule", "multistep"))
    gates["B_planning_correctness"] = {"plans_on_buffer_tasks": _rate(plans, bv), "contact_stops_of_scripted_executions": _rate(cs, plans), "abstains_on_infeasible": _rate(ab, iv),
                                       "rule_abstains_on_infeasible": _rate(sum(sc[k]["valid"] - sc[k]["conditions"]["buffer_rule"]["plans"] for k in INFEASIBLE_KINDS), iv), "planning_s_max": tmax,
                                       "pass": bool(bv and iv and plans / bv >= G["B_min_plan"] and plans and cs / plans <= G["B_max_contact_stops"] and ab / iv >= G["B_min_abstain"] and tmax <= 60.0)}
    rows = _jsonl("compose/main_[0-9].jsonl")
    if rows:
        done = lambda r, c: float(bool(r["conditions"][c].get("complete") and r["conditions"][c].get("within_official_horizon")))     # noqa: E731
        groups = {**{k: [k] for k in BUFFER_KINDS + INFEASIBLE_KINDS + REGRESSION_KINDS}, "buffer_required": BUFFER_KINDS, "infeasible": INFEASIBLE_KINDS, "regression": REGRESSION_KINDS}
        comp = {}
        for name, kinds in groups.items():
            rs = [r for r in rows if r["kind"] in kinds]
            d = {"tasks": len(rs), "conditions": {}}
            for c in CONDITIONS:
                es = [r["conditions"][c] for r in rs]
                mv = [m for e in es for m in e.get("moves", [])]
                bufs = [(e, i) for e in es for i, m in enumerate(e.get("moves", [])) if m.get("buffer")]
                d["conditions"][c] = {"complete_within_750": _rate(sum(done(r, c) for r in rs), len(rs)), "complete_any_length": int(sum(bool(e.get("complete")) for e in es)), "ends": dict(Counter(str(e.get("end")) for e in es)),
                                      "abstained_before_moving": int(sum(e.get("end") == "abstain" for e in es)), "monitor_stops": int(sum(e.get("end") == "monitor stop" for e in es)), "invalid_resets": int(sum(not e.get("valid", True) for e in es)),
                                      "retries": int(sum(e.get("retries", 0) for e in es)), "moves_executed_median": med([len(e["moves"]) for e in es if e.get("complete")]), "steps_median": med([e["steps"] for e in es if e.get("complete")]),
                                      "steps_max": max([e["steps"] for e in es if e.get("complete")] or [0]), "over_750": int(sum(bool(e.get("complete")) and not e.get("within_official_horizon") for e in es)),
                                      "planning_s_median": med([e["plans"][0]["planning_s"] for e in es if e.get("plans")]), "planning_s_max": max([p["planning_s"] for e in es for p in e.get("plans", [])] or [0]),
                                      "nodes_median": med([e["plans"][0]["nodes"] for e in es if e.get("plans")]), "failed_moves": dict(Counter(_why(m) for m in mv if not m.get("complete"))),
                                      "move_success": _rate(sum(bool(m.get("complete")) for m in mv), len(mv)),
                                      "temporary_placements": {"made": len(bufs), "placed": int(sum(bool(e["moves"][i].get("complete")) for e, i in bufs)),
                                                               "picked_up_again_and_placed": int(sum(any(m["object"] == e["moves"][i]["object"] and m.get("complete") for m in e["moves"][i + 1:]) for e, i in bufs))}}
            for a, b in (("multistep", "buffer_rule"), ("multistep", "blocker_rule"), ("multistep", "fixed"), ("multistep_replan", "multistep"), ("buffer_rule", "blocker_rule")):
                d.setdefault("paired_points", {})[f"{a} - {b}"] = paired([done(r, a) for r in rs], [done(r, b) for r in rs])
            d["same_first_plan_rule_and_multistep"] = int(sum(json.dumps((r["conditions"]["buffer_rule"].get("plans") or [{}])[0].get("steps")) == json.dumps((r["conditions"]["multistep"].get("plans") or [{}])[0].get("steps")) for r in rs))
            comp[name] = d
        out["composition"] = comp
        out["reset_identical_across_conditions"] = [int(sum(all(e.get("reset_identical", True) for e in r["conditions"].values()) for r in rows)), len(rows)]
        a = comp["buffer_required"]["conditions"]["multistep"]["complete_within_750"]
        gates["C_learned_composition"] = {"complete_within_750": a, "pass": bool(a["rate"] is not None and a["rate"] >= G["C_min_complete"])}
        cfr, cft = {r["id"]: r for r in _jsonl("compose/CF_[0-9].jsonl")}, json.loads((TRACES / "tasks" / "CF.json").read_text())
        base = {r["id"]: r for r in rows}
        steps = lambda r: ((r["conditions"]["multistep"].get("plans") or [{}])[0].get("steps") or [])     # noqa: E731
        det, cls = [], {"direct": [], "blocked": [], "area": [], "yaw": []}
        for t in cft:
            if t["id"] not in cfr or t["pair"] not in base:
                continue
            s0, s1 = steps(base[t["pair"]]), steps(cfr[t["id"]])
            b1 = next((s["target"][:2] for s in s1 if s["buffer"]), None)
            v = t["variant"]
            if v == "direct":
                good = bool(s1 and b1 is None)
            elif v == "yaw":
                good = bool(s0 and s1 and s0[0]["object"] == s1[0]["object"] and np.allclose(s0[0]["target"][:2], s1[0]["target"][:2], atol=1e-6))
            elif v == "blocked":
                good = bool(b1 is not None and np.linalg.norm(np.asarray(b1) - np.asarray(t["dest"][2]["xy"])) >= 0.09)
            else:
                good = bool(b1 is not None and t["area"][1][0] <= b1[1] <= t["area"][1][1])
            cls[v].append(good)
            e = cfr[t["id"]]["conditions"]["multistep"]
            det.append({"id": t["id"], "variant": v, "appropriate": good, "plan": [(s["object"], bool(s["buffer"])) for s in s1], "abstained": not s1, "complete_within_750": bool(e.get("within_official_horizon")), "end": e.get("end")})
        ch = cls["direct"] + cls["blocked"] + cls["area"]
        out["counterfactual"] = {"should_change": _rate(sum(ch), len(ch)), "should_remain": _rate(sum(cls["yaw"]), len(cls["yaw"])), "by_variant": {k: _rate(sum(v), len(v)) for k, v in cls.items()},
                                 "executed_complete_within_750": {k: _rate(sum(x["complete_within_750"] for x in det if x["variant"] == k), sum(x["variant"] == k for x in det)) for k in cls}, "pairs": det}
        pp = comp["buffer_required"]["paired_points"]
        cf = out["counterfactual"]
        gates["D_planning_contribution"] = {"multistep - buffer_rule": pp["multistep - buffer_rule"], "multistep - blocker_rule": pp["multistep - blocker_rule"], "multistep - fixed": pp["multistep - fixed"],
                                            "should_change": cf["should_change"]["rate"], "should_remain": cf["should_remain"]["rate"],
                                            "pass": bool(pp["multistep - buffer_rule"]["ci95"][0] > 0 and (cf["should_change"]["rate"] or 0) >= G["D_cf"] and (cf["should_remain"]["rate"] or 0) >= G["D_cf"])}
        reg = comp["regression"]["conditions"]["multistep"]["complete_within_750"]
        gates["E_regression"] = {"multistep_on_f046_tasks": reg, "f046_transition": F046_TRANSITION_ON_REGRESSION, "pass": bool(reg["k"] >= G["E_min_regression"])}
    else:
        for g in ("C_learned_composition", "D_planning_contribution"):
            gates[g] = {"pass": None, "note": "not evaluated"}
    out["gate_results"] = gates
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out["gate_results"], indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"freeze": freeze, "tasks": tasks, "summary": summary}.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    fn()
