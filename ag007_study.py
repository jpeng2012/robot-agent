#!/usr/bin/env python3
"""AG007: tables from the six independent acquisitions (three of AG006, three of AG007) and the three AG007 streams.

  uv run python ag007_study.py      writes docs/agent_ag007/summary.json"""
import glob
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T = ROOT / "traces"
RUNS = [("AG006 fresh", "fresh", "standalone", T / "ag006/synth_fresh", "ag006/heldout/fresh_7*.jsonl", None),
        ("AG007 fresh_a", "fresh", "on demand", T / "ag007/stream_fresh_a/synthesis_1", "ag007/heldout/fresh_a_7*.jsonl", "fresh_a"),
        ("AG007 fresh_b", "fresh", "on demand", T / "ag007/stream_fresh_b/synthesis_1", "ag007/heldout/fresh_b_7*.jsonl", "fresh_b"),
        ("AG006 memory", "memory", "standalone", T / "ag006/synth_memory", "ag006/heldout/memory_7*.jsonl", None),
        ("AG006 memory on demand", "memory", "on demand", T / "ag006/stream/synthesis_1", "ag006/heldout/acquired_7*.jsonl", None),
        ("AG007 memory_c", "memory", "on demand", T / "ag007/stream_memory_c/synthesis_1", "ag007/heldout/memory_c_7*.jsonl", "memory_c")]
THRESHOLD = 33
rows = lambda pat: {(r["size"], r["seed"]): r for f in glob.glob(str(T / pat)) for r in map(json.loads, open(f)) if "seed" in r}  # noqa: E731


def acquisition(name, cond, mode, d, held, _):
    s, a = json.loads((d / "synthesis.json").read_text()), json.loads((d / "archive.json").read_text())
    c = a["candidates"]
    sel = next(x for x in c if x["version"] == a["selected"])
    first_ok = next((x for x in c if x["validation"]["completed"] >= THRESHOLD), None)
    h = rows(held)
    return {"run": name, "condition": cond, "mode": mode, "told_budget_usd": s["limits"]["max_cost_usd"], "registrable": bool(s.get("registrable")), "end": s["end"], "turns": s["turns"], "estimated_cost_usd": s["estimated_cost_usd"], "wall_s": s["wall_s"],
            "simulator_requests_total": s["simulator_calls"], "simulator_requests_before_first_program": c[0]["simulator_requests_at_save"], "cost_before_first_program_usd": c[0]["cost_usd_at_save"],
            "versions": len(c), "validation_by_version": [x["validation"]["completed"] for x in c], "initial_candidate_validation": c[0]["validation"]["completed"], "best_candidate_validation": max(x["validation"]["completed"] for x in c),
            "improvement_after_first_candidate": max(x["validation"]["completed"] for x in c) - c[0]["validation"]["completed"], "selected_version": a["selected"], "selected_validation": sel["validation"]["completed"], "selection_changed_the_outcome": a["selected"] != c[-1]["version"],
            "to_threshold_33_of_44": None if first_ok is None else {"version": first_ok["version"], "simulator_requests": first_ok["simulator_requests_at_save"], "cost_usd": first_ok["cost_usd_at_save"]},
            "heldout": {str(n): sum(r["success"] for k, r in h.items() if k[0] == n) for n in (1, 3, 7)}, "heldout_skills_mean": {str(n): round(sum(r["skills"] for k, r in h.items() if k[0] == n) / 100, 1) for n in (1, 3, 7)},
            "selected_lines": sel["lines"]}


def stream(tag):
    S = [json.loads(x) for x in open(T / f"ag007/stream_{tag}/results.jsonl")]
    alone = rows(f"ag007/counterfactual/{tag}_8000.jsonl")
    blocks = [r for r in S if r["family"] == "clutter"]
    acq = next(r for r in S if r["acquired"])
    fails = [{"task": f"clutter:{r['size']}:{r['seed']}", "end": r["end_class"], "program_alone_completes": bool(alone[(r["size"], r["seed"])]["success"]), "program_alone_skills": alone[(r["size"], r["seed"])]["skills"],
              "class": "integration (the program completes the scene alone)" if alone[(r["size"], r["seed"])]["success"] else "capability (the program fails the scene alone)"} for r in blocks if not r["success"]]
    return {"completed": [sum(r["success"] for r in S), len(S)], "buttons": [sum(r["success"] for r in S if r["family"] == "stickbutton"), sum(r["family"] == "stickbutton" for r in S)],
            "buttons_through_the_AG005_capability": sum(r["artifacts_used"] == ["cap_f147ca737910"] for r in S if r["family"] == "stickbutton"), "blocks": [sum(r["success"] for r in blocks), len(blocks)],
            "blocks_by_size": {str(n): [sum(r["success"] for r in blocks if r["size"] == n), sum(r["size"] == n for r in blocks)] for n in (1, 3, 7)}, "acquired_on_stream_index": acq["stream_index"], "acquired": acq["acquired"], "syntheses": sum(bool(r["acquired"]) for r in S),
            "later_block_tasks_using_it": [sum(acq["acquired"] in r["artifacts_used"] for r in blocks if r["stream_index"] > acq["stream_index"]), sum(r["stream_index"] > acq["stream_index"] for r in blocks)],
            "requests_after_acquisition": sum(r["request_attempts"] for r in S if r["stream_index"] > acq["stream_index"]), "wrong_family_invocations": sum(r["wrong_family_invocations"] for r in S), "executed_by_proposal": sum(r["executed_by_proposal"] for r in S),
            "executed_directly": sum(r["executed_directly"] for r in S), "proposal_violations": sum(1 for r in S for p in r["proposal_log"] if p.get("violation")), "qwen_turns": sum(r["turns"] for r in S), "qwen_latency_s": round(sum(r["llm_latency_s"] for r in S), 1),
            "skill_executions": sum(r["skill_executions"] for r in S), "simulator_steps": sum(r["simulator_steps"] for r in S), "wall_s": round(sum(r["wall_s"] for r in S)), "block_failures": fails}


def main():
    acq = [acquisition(*r) for r in RUNS]
    med = lambda rs, n: statistics.median(a["heldout"][n] for a in rs)  # noqa: E731
    out = {"acquisitions": acq, "streams": {r[5]: stream(r[5]) for r in RUNS if r[5]}}
    comp = {}
    for label, pick in (("all six runs", lambda a: True), ("on demand only (told $5, with the agent's request)", lambda a: a["mode"] == "on demand"), ("standalone only (told $6, no request)", lambda a: a["mode"] == "standalone")):
        f, m = [a for a in acq if a["condition"] == "fresh" and pick(a)], [a for a in acq if a["condition"] == "memory" and pick(a)]
        comp[label] = {c: {"runs": len(rs), "heldout_3": sorted(a["heldout"]["3"] for a in rs), "heldout_7": sorted(a["heldout"]["7"] for a in rs), "median_3": med(rs, "3"), "median_7": med(rs, "7"),
                           "requests_before_first_program": sorted(a["simulator_requests_before_first_program"] for a in rs), "initial_candidate_validation": sorted(a["initial_candidate_validation"] for a in rs),
                           "selected_validation": sorted(a["selected_validation"] for a in rs), "cost_usd": sorted(a["estimated_cost_usd"] for a in rs)} for c, rs in (("fresh", f), ("memory", m))}
    out["comparison"] = comp
    a = comp["all six runs"]
    out["frozen_rules"] = {"acquisition_success": f"{sum(x['registrable'] for x in acq)} of {len(acq)}",
                           "negative_transfer_rule": {"fires": bool(a["memory"]["median_3"] < a["fresh"]["median_3"] - 5 or a["memory"]["median_7"] < a["fresh"]["median_7"] - 5), "medians": {"fresh": [a["fresh"]["median_3"], a["fresh"]["median_7"]], "memory": [a["memory"]["median_3"], a["memory"]["median_7"]]}},
                           "beneficial_transfer_rule": {"supported": bool(all(x["registrable"] for x in acq if x["condition"] == "memory") and a["memory"]["median_3"] > a["fresh"]["median_3"] + 5 and a["memory"]["median_7"] > a["fresh"]["median_7"] + 5
                                                                           and min(a["memory"]["heldout_3"]) >= max(a["fresh"]["heldout_3"]) - 5 and min(a["memory"]["heldout_7"]) >= max(a["fresh"]["heldout_7"]) - 5)}}
    ledger = json.loads((T / "campaign/ledger.json").read_text())["entries"]
    out["ag007_estimated_spend_usd"] = round(sum(e["estimated_cost_usd"] for e in ledger if e["what"].startswith("AG007 ")), 4)
    (ROOT / "docs/agent_ag007/summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for x in acq:
        print(x["run"], x["mode"], "$", x["estimated_cost_usd"], "req", x["simulator_requests_total"], "before first", x["simulator_requests_before_first_program"], "val", x["validation_by_version"], "sel", x["selected_version"], "held", list(x["heldout"].values()), "thr", x["to_threshold_33_of_44"])
    print(json.dumps(out["frozen_rules"]), out["ag007_estimated_spend_usd"])
    for k, v in out["streams"].items():
        print(k, {a: b for a, b in v.items() if a != "block_failures"}, [(f["task"], f["class"][:11]) for f in v["block_failures"]])
    print(json.dumps(comp, indent=0)[:1800])


if __name__ == "__main__":
    main()
