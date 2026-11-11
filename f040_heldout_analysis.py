#!/usr/bin/env python3
"""F040 v4 held-out-run analysis (read-only; written after the run; uncommitted). Adapted from f040_dev_analysis.py.

  python f040_heldout_analysis.py traces/f040_bench_v4

Reads the 96 frozen-protocol records in <dir>/heldout/results (84 heldout F1-F7 + 12 f8, reported separately), the
request ledger and the batch manifests; writes <dir>/heldout_analysis.json. Does not modify any record. Checker-repair
statistics are descriptive (no ablation was run).
"""
import json
import statistics as st
import sys
from pathlib import Path

import f040_bench as b

D = Path(sys.argv[1]) if len(sys.argv) > 1 else b.ROOT / "traces" / "f040_bench_v4"
d = json.loads((D / "instances.json").read_bytes())
inst = {x["id"]: x for s in b.HELDOUT_SPLITS for x in d["splits"][s]}
R = [json.loads(f.read_text()) for f in sorted((D / "heldout" / "results").glob("*.json"))]
assert len(R) == 96 and {r["id"] for r in R} == set(inst)
pf = {k: json.loads((D / "preflight" / f"{k}.json").read_text()) for k in inst}


def staging_space(x):
    """Free staging lattice points (PB lattice, generator clearance rule) in the initial layout, excluding the first moved cube."""
    cubes = {k: v[1:] for k, v in x["layout"].items() if v[0] == "cube"}
    first = x["private"]["reference"][0]["object_id"]
    pbl = [(round(i / 100, 2), round(j / 100, 2)) for i in range(-13, 14) for j in range(-10, 29)]
    return sum(1 for q in pbl if b.clear_of(q, [p for k, p in cubes.items() if k != first]) and b.clear_of(q, list(x["slots"].values()))
               and not any(b.in_box(q, s) for s in x["slots"].values()))


def row(r):
    x = inst[r["id"]]
    cyc0 = r["cycles"][0] if r["cycles"] else {"attempts": []}
    a0 = cyc0["attempts"][0] if cyc0["attempts"] else None
    sig = x["signature"]
    return {"id": r["id"], "split": x["split"], "family": r["family"], "template": sig.get("template"), "k": sig.get("k"), "n_cubes": sig["n_cubes"], "ref_actions": 2 * x["private"]["lower_bound_moves"],
            "lb_moves": x["private"]["lower_bound_moves"], "depth": sig.get("depth"), "cycle_type": sig.get("cycle_type"),
            "blockers": sig.get("blockers"), "relation": sig.get("relation"), "staging_space": staging_space(x),
            "instruction": x["instruction"], "category": r["category"], "full_success": r["score"]["full_success"],
            "goal_fraction": r["score"]["goal_fraction"], "milestone_fraction": r["score"]["milestone_fraction"],
            "undone_goals": r["score"]["undone_goals"], "first_strict": bool(a0 and a0["strict"]), "first_fallback": bool(a0 and a0["fallback"]),
            "first_parsed": bool(a0 and a0["parsed"]), "first_feasible": bool(a0 and a0["valid_projected"]),
            "first_goal_correct": a0 and a0["plan_goal_correct"], "first_failure": a0 and a0["failure"] and a0["failure"]["code"],
            "revisions": max(len(cyc0["attempts"]) - 1, 0),
            "revision_failures": [a["failure"]["code"] if a["failure"] else ("format" if not a["parsed"] else None) for a in cyc0["attempts"][:-1]],
            "accepted": any(c["verified"] for c in r["cycles"]), "accepted_goal_correct": next((a["plan_goal_correct"] for c in r["cycles"]
                                                                                              for a in c["attempts"] if a["valid_authoritative"]), None),
            "physical_attempts": r["physical_attempts"], "rejections": r["physical_rejections"],
            "verified_successes": sum(1 for p in r["physical"] if p["ok"] and p["verify_ok"]), "deviations": len(r["deviations"]),
            "replans": r["replans"], "efficiency": r["efficiency"], "moves_executed": r["moves_executed"],
            "calls": r["llm"]["calls"], "prompt_tokens": r["llm"]["prompt_tokens"], "completion_tokens": r["llm"]["completion_tokens"],
            "latency_s": r["llm"]["latency_s"], "wall_s": r["wall_s"], "zone": r.get("zone_diagnostics"),
            "physical_preflight_pass": pf[r["id"]]["pass"]}


rows = [row(r) for r in R]


def agg(rs):
    n = len(rs)
    s = [r for r in rs if r["full_success"]]
    f = [r for r in rs if r["first_feasible"]]
    inf = [r for r in rs if r["first_parsed"] and not r["first_feasible"]]
    return {"n": n, "success": len(s), "goal_fraction_mean": round(st.mean(r["goal_fraction"] for r in rs), 3),
            "first_strict": sum(r["first_strict"] for r in rs), "first_fallback": sum(r["first_fallback"] for r in rs),
            "first_feasible": len(f), "first_feasible_goal_correct": sum(bool(r["first_goal_correct"]) for r in f),
            "first_infeasible": len(inf), "first_infeasible_repaired": sum(r["accepted"] for r in inf),
            "accepted": sum(r["accepted"] for r in rs), "accepted_goal_correct": sum(bool(r["accepted_goal_correct"]) for r in rs),
            "revisions": sum(r["revisions"] for r in rs), "physical_attempts": sum(r["physical_attempts"] for r in rs),
            "rejections": sum(r["rejections"] for r in rs), "deviations": sum(r["deviations"] for r in rs), "replans": sum(r["replans"] for r in rs),
            "efficiency_mean": round(st.mean(r["efficiency"] for r in s), 3) if s else None,
            "calls": sum(r["calls"] for r in rs), "prompt_tokens": sum(r["prompt_tokens"] for r in rs),
            "completion_tokens": sum(r["completion_tokens"] for r in rs), "latency_s": round(sum(r["latency_s"] for r in rs), 1),
            "categories": {c: sum(r["category"] == c for r in rs) for c in b.CATEGORIES if any(r["category"] == c for r in rs)}}


def strat(key):
    groups = {}
    for r in rows:
        k = json.dumps(r[key]) if r[key] is not None else None
        if k is not None:
            groups.setdefault(k, []).append(r)
    return {k: {"n": len(v), "success": sum(r["full_success"] for r in v), "first_feasible": sum(r["first_feasible"] for r in v),
                "ids_failed": [r["id"] for r in v if not r["full_success"]]} for k, v in sorted(groups.items())}


def staging_bucket(r):
    s = r["staging_space"]
    return "<150" if s < 150 else "150-250" if s < 250 else ">=250"


for r in rows:
    r["staging_bucket"] = staging_bucket(r)
repair = {}
for r in rows:
    if r["first_parsed"] and not r["first_feasible"]:
        e = repair.setdefault(r["first_failure"], {"n": 0, "repaired": 0, "ids": []})
        e["n"] += 1
        e["repaired"] += r["accepted"]
        e["ids"].append(r["id"])
led = [json.loads(line) for line in (D / "heldout" / "attempts.jsonl").read_text().splitlines()]
B = [json.loads(f.read_text()) for f in sorted((D / "heldout" / "batches").glob("batch_*.json"))]
failures = []
for r in R:
    if r["category"] == "success":
        continue
    x = inst[r["id"]]
    failures.append({"id": r["id"], "category": r["category"], "instruction": x["instruction"], "signature": x["signature"],
                     "attempts": [{"cycle": c["cycle"], "attempt": a["attempt"], "parsed": a["parsed"], "strict": a["strict"],
                                   "valid": a["valid_projected"], "goal_correct": a["plan_goal_correct"],
                                   "failure": a["failure"], "content_head": (a["content"] or "")[:400]} for c in r["cycles"] for a in c["attempts"]],
                     "executed": r["executed"] and [e["ops"] for e in r["executed"]],
                     "score_goals": [(g["pred"], g["final"]) for g in r["score"]["goals"]]})
HO = [r for r in rows if r["split"] == "heldout"]
F8 = [r for r in rows if r["split"] == "f8"]


def strat_sets(rs):
    global rows
    keep, rows = rows, rs
    try:
        return {"n_cubes": strat("n_cubes"), "ref_actions": strat("ref_actions"), "k_F1": strat("k"), "depth_F3": strat("depth"),
                "cycle_type_F4": strat("cycle_type"), "blockers_F2": strat("blockers"), "relation_F6_F8": strat("relation"),
                "template_F8": strat("template"), "staging_space": strat("staging_bucket")}
    finally:
        rows = keep


out = {"aggregate_heldout_F1_F7": agg(HO), "aggregate_f8": agg(F8), "aggregate_combined": agg(rows),
       "by_family": {f: agg([r for r in rows if r["family"] == f]) for f in b.FAMILIES},
       "stratified_heldout_F1_F7": strat_sets(HO), "stratified_f8": strat_sets(F8),
       "repair_by_first_failure_code_descriptive": repair, "episodes": rows, "failures": failures,
       "accounting": {"ledger_requests": sum(e["event"] == "request_start" for e in led),
                      "ledger_request_errors": sum(e["event"] == "request_end" and e.get("status") != "ok" for e in led),
                      "replies_in_records": sum(len(r["rows"]) for r in R), "call_budget": json.loads((D / "heldout_inputs.json").read_bytes())["call_budget"],
                      "journal_requests_by_batch": [bb["journal_chat_requests"] for bb in B],
                      "ledger_requests_by_batch": [bb["requests_started_this_batch_ledger"] for bb in B],
                      "batch_wall_s": [bb["wall_s"] for bb in B], "infrastructure_failures": sum(r["category"] == "infrastructure" for r in R)}}
(D / "heldout_analysis.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps({k: out[k] for k in ("aggregate_heldout_F1_F7", "aggregate_f8", "aggregate_combined", "accounting", "repair_by_first_failure_code_descriptive")}, indent=1))
for f, v in out["by_family"].items():
    print(f, {k: v[k] for k in ("n", "success", "goal_fraction_mean", "first_strict", "first_fallback", "first_feasible",
                                "first_feasible_goal_correct", "first_infeasible", "first_infeasible_repaired", "accepted_goal_correct",
                                "revisions", "physical_attempts", "rejections", "replans", "efficiency_mean", "calls", "prompt_tokens",
                                "completion_tokens", "latency_s", "categories")})
for grp in ("stratified_heldout_F1_F7", "stratified_f8"):
    for k, v in out[grp].items():
        print(grp, k, {kk: (vv["success"], vv["n"]) for kk, vv in v.items()})
for fl in failures:
    print("FAIL", fl["id"], fl["category"], fl["instruction"][:140])
    for a in fl["attempts"]:
        print("    att", a["cycle"], a["attempt"], "parsed", a["parsed"], "valid", a["valid"], "goal", a["goal_correct"], a["failure"] and (a["failure"]["code"], a["failure"]["failed_step"], a["failure"]["detail"][:110]))
    if fl["executed"]:
        print("    executed", fl["executed"], "goals", fl["score_goals"])
