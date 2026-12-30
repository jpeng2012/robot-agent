#!/usr/bin/env python3
"""AG008: tables from the traces (no model call, no simulator).

  uv run python ag008_study.py      writes docs/agent_ag008/summary.json"""
import glob
import json
import statistics
from collections import Counter
from pathlib import Path

import ag006_study as S6

ROOT = Path(__file__).resolve().parent
T, OUT = ROOT / "traces/ag008", ROOT / "docs/agent_ag008"
SIZES = (0, 1, 5)
ld = lambda pat: [r for f in sorted(glob.glob(str(T / pat))) for r in map(json.loads, open(f)) if "seed" in r]  # noqa: E731


def program(pat):
    R = ld(pat)
    out = {}
    for n in SIZES:
        rs = [r for r in R if r["size"] == n]
        ok = [r for r in rs if r["success"]]
        out[str(n)] = {"success": len(ok), "of": len(rs), "ci95": S6.wilson(len(ok), len(rs)) if hasattr(S6, "wilson") else None, "skills_median_when_completed": statistics.median(r["skills"] for r in ok) if ok else None,
                       "skills_p90_when_completed": sorted(r["skills"] for r in ok)[int(0.9 * len(ok))] if ok else None, "simulator_steps_mean": round(sum(r["simulator_steps"] for r in rs) / len(rs)), "failed_skill_share": round(sum(r.get("failed_skills", 0) for r in rs) / max(1, sum(r["skills"] for r in rs)), 3),
                       "invalid_actions": sum(r.get("invalid_actions", 0) for r in rs), "program_errors": sum(bool(r.get("program_error")) for r in rs), "ends_when_failed": dict(Counter(r["end"] for r in rs if not r["success"])),
                       "program_decision_s_per_episode": round(sum(r["act_s_total"] for r in rs) / len(rs), 4), "wall_s_mean": round(sum(r["wall_s"] for r in rs) / len(rs), 1)}
    return out, {(r["size"], r["seed"]): r["success"] for r in R}


def synthesis(d):
    s, a = json.loads((d / "synthesis.json").read_text()), json.loads((d / "archive.json").read_text())
    return {"condition": s["condition"], "end": s["end"], "turns": s["turns"], "estimated_cost_usd": s["estimated_cost_usd"], "wall_s": s["wall_s"], "simulator_requests": s["simulator_calls"], "tool_calls": s["tool_calls"], "usage": s["usage"],
            "experience_given": s["experience_given"], "selected": a["selected"], "registrable": s["registrable"],
            "candidates": [{k: c[k] for k in ("version", "parent", "hypothesis", "lines", "turn", "simulator_requests_at_save", "cost_usd_at_save", "status")} | {"validation": c["validation"]["completed"], "by_size": c["validation"]["by_size"], "skills_mean": c["validation"]["skills_mean"]} for c in a["candidates"]]}


def main():
    out = {"protocol": "docs/agent_ag008/protocol.json", "heldout_seeds": "9500-9599, 100 per obstruction count"}
    planner = {str(n): json.loads((T / f"heldout/planner_o{n}.json").read_text()) for n in SIZES}
    tab, succ = {"shipped planner": {n: {"success": p["success"], "of": p["of"], "statuses": p["statuses"], "planning_s_mean": p["planning_s_mean"]} for n, p in planner.items()}}, {}
    for name, pat in (("retry baseline (source-informed)", "heldout/retry_95*.jsonl"), ("Claude fresh, standalone (v4)", "heldout/fresh_95*.jsonl"), ("Claude on demand in the stream, memory (v6)", "heldout/ondemand_95*.jsonl")):
        tab[name], succ[name] = program(pat)
    out["heldout"] = tab
    names = list(succ)
    out["heldout_paired"] = {f"{a} vs {b}": {str(n): {"both": sum(succ[a][k] and succ[b][k] for k in succ[a] if k[0] == n), "only_first": sum(succ[a][k] and not succ[b][k] for k in succ[a] if k[0] == n), "only_second": sum(succ[b][k] and not succ[a][k] for k in succ[a] if k[0] == n),
                                                        "neither": sum(not succ[a][k] and not succ[b][k] for k in succ[a] if k[0] == n)} for n in SIZES} for i, a in enumerate(names) for b in names[i + 1:]}
    out["synthesis"] = {"fresh standalone": synthesis(T / "synth_fresh"), "on demand in the stream": synthesis(T / "stream/synthesis_1")}
    S = [json.loads(x) for x in open(T / "stream/results.jsonl")]
    alone = {**{("hook", r["size"], r["seed"]): r for r in ld("counterfactual/ondemand_9300.jsonl")}, **{("stickbutton", r["size"], r["seed"]): r for r in ld("counterfactual/button_9300.jsonl")}}
    acq = next(r for r in S if r["acquired"])
    fam = lambda f: [r for r in S if r["family"] == f]  # noqa: E731
    fails = []
    for r in S:
        if not r["success"]:
            a = alone.get((r["family"], r["size"], r["seed"]))
            fails.append({"task": f"{r['family']}:{r['size']}:{r['seed']}", "end": r["end"], "turns": r["turns"], "skills_executed": r["skill_executions"], "program_alone_completes": None if a is None else bool(a["success"]), "program_alone_skills": None if a is None else a["skills"],
                          "class": "not checked" if a is None else "integration (the program completes the scene alone)" if a["success"] else "capability (the program fails the scene alone)"})
    aud = S6.audit(T / "stream")
    out["stream"] = {"tasks": len(S), "completed": sum(r["success"] for r in S), "by_family": {f: [sum(r["success"] for r in fam(f)), len(fam(f))] for f in ("stickbutton", "clutter", "hook")},
                     "hook_by_obstructions": {str(n): [sum(r["success"] for r in fam("hook") if r["size"] == n), sum(r["size"] == n for r in fam("hook"))] for n in SIZES},
                     "acquisition": {"stream_index": acq["stream_index"], "task": f"hook:{acq['size']}:{acq['seed']}", "completed": acq["success"], "request_turn": acq["first_request_turn"], "artifact": acq["acquired"], "api_cost_usd": acq["api_cost_usd"], "wall_s": acq["wall_s"],
                                     "request": acq["capability_requests"][0]["request"], "harness_evidence": acq["capability_requests"][0]["harness_evidence"]},
                     "syntheses": sum(bool(r["acquired"]) for r in S), "later_hook_tasks_using_it": [sum(acq["acquired"] in r["artifacts_used"] for r in fam("hook") if r["stream_index"] > acq["stream_index"]), sum(r["stream_index"] > acq["stream_index"] for r in fam("hook"))],
                     "earlier_capabilities": {"buttons_through_cap_f147ca737910": sum(r["artifacts_used"] == ["cap_f147ca737910"] for r in fam("stickbutton")), "blocks_through_cap_a38b92b4eba5": sum(r["artifacts_used"] == ["cap_a38b92b4eba5"] for r in fam("clutter"))},
                     "request_attempts_after_acquisition": sum(r["request_attempts"] for r in S if r["stream_index"] > acq["stream_index"]), "wrong_family_invocations": sum(r["wrong_family_invocations"] for r in S), "executed_by_proposal": sum(r["executed_by_proposal"] for r in S),
                     "executed_directly": sum(r["executed_directly"] for r in S), "qwen_turns": sum(r["turns"] for r in S), "qwen_latency_s": round(sum(r["llm_latency_s"] for r in S), 1), "skill_executions": sum(r["skill_executions"] for r in S),
                     "simulator_steps": sum(r["simulator_steps"] for r in S), "wall_s": round(sum(r["wall_s"] for r in S)), "planner_calls": sum(r["planner_calls"] for r in S), "failures": fails, "audit": aud if isinstance(aud, dict) else {"result": aud},
                     "registry_at_end": S[-1]["registry_at_end"]}
    out["development"] = {"planner_9000_9029": {str(n): json.loads((T / f"planner/dev_o{n}.json").read_text())["success"] for n in SIZES}, "retry_9000_9029": {str(n): sum(r["success"] for r in ld(f"retry/dev_o{n}.jsonl")) for n in SIZES}}
    ledger = json.loads((ROOT / "traces/campaign/ledger.json").read_text())["entries"]
    out["ag008_estimated_spend_usd"] = round(sum(e["estimated_cost_usd"] for e in ledger if e["what"].startswith("AG008 ")), 4)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({k: {n: (v[n]["success"]) for n in v} for k, v in tab.items()}))
    print(json.dumps({k: v for k, v in out["stream"].items() if k not in ("acquisition", "failures")})[:1500])
    for f in fails:
        print(f)
    print(out["ag008_estimated_spend_usd"])


if __name__ == "__main__":
    main()
