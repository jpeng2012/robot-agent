#!/usr/bin/env python3
"""F024 aggregation (no model calls): python f024_compare.py traces/f024_harness_v1"""
import json
import sys
from collections import Counter
from pathlib import Path

out = Path(sys.argv[1])
arms = {a: json.loads((out / f"run_{a}.json").read_text()) for a in ("baseline", "candidate") if (out / f"run_{a}.json").exists()}


def kn(rows, f, pred=lambda r: True):
    sel = [r for r in rows if pred(r)]
    return f"{sum(1 for r in sel if f(r))}/{len(sel)}"


table = {}
for a, d in arms.items():
    R = d["rows"]
    ok = [r for r in R if r.get("success")]
    table[a] = {
        "model": d["model"], "episodes": len(R), "stop": d["stop"], "checks": d["checks"],
        "first_action_correct": kn(R, lambda r: r.get("first_action_appropriate")),
        "first_action_correct_closed": kn(R, lambda r: r.get("first_action_appropriate"), lambda r: r["category"] == "closed"),
        "first_action_correct_open": kn(R, lambda r: r.get("first_action_appropriate"), lambda r: r["category"] == "open"),
        "first_action_correct_recovery": kn(R, lambda r: r.get("first_action_appropriate"), lambda r: r["category"] == "recovery"),
        "blind_closed_picks": sum(r.get("blind_closed_picks") or 0 for r in R),
        "episodes_with_invalid_actions": kn(R, lambda r: r.get("invalid_actions_attempted")),
        "invalid_actions_total": sum(r.get("planning_errors") or 0 for r in R),
        "malformed_calls_total": sum(r["malformed_calls"] for r in R),
        "task_success": kn(R, lambda r: r.get("success")),
        "rejection_free_success": kn(R, lambda r: r.get("rejection_free_success")),
        "recovery_success": kn(R, lambda r: r.get("recovery_success"), lambda r: r["category"] == "recovery"),
        "unnecessary_opens": sum(r.get("unnecessary_opens") or 0 for r in R),
        "primary_outcomes": dict(Counter(r["primary"] for r in R)),
        "terminations": dict(Counter(r["termination"] for r in R)),
        "tool_calls": sum(r["tool_calls"] or 0 for r in R), "llm_calls": sum(r["llm_calls"] for r in R),
        "prompt_tokens": sum(r["prompt_tokens"] for r in R), "completion_tokens": sum(r["completion_tokens"] for r in R),
        "model_latency_s": round(sum(r["model_latency_s"] for r in R), 1),
        "unload_s": round(sum(r["unload_s"] for r in R), 1),
        "episode_wall_s": round(sum(r["episode_wall_s"] for r in R), 1),
        "max_call_s": max(r["max_call_s"] for r in R),
        "latency_per_success_s": round(sum(r["model_latency_s"] for r in R) / len(ok), 1) if ok else None,
        "wall_per_success_s": round(sum(r["episode_wall_s"] for r in R) / len(ok), 1) if ok else None,
        "excess_skills_on_success": sum(r.get("excess_successful_skills") or 0 for r in ok),
    }
per = []
for a, d in arms.items():
    for r in d["rows"]:
        fa = r.get("first_action") or {}
        per.append({k: r.get(k) for k in ("arm", "episode", "category", "kind", "layout_id", "primary", "termination",
                                          "success", "first_action_appropriate", "planning_errors", "induced_failures",
                                          "rejections", "recovery_success", "tool_calls", "llm_calls", "prompt_tokens",
                                          "completion_tokens", "model_latency_s", "episode_wall_s", "trace")}
                   | {"first_call": fa.get("call"), "trajectory": r.get("trajectory")})
paired = {}
if len(arms) == 2:
    b = {r["episode"]: r for r in arms["baseline"]["rows"]}
    c = {r["episode"]: r for r in arms["candidate"]["rows"]}
    for e in sorted(set(b) & set(c)):
        paired[e] = {"success": (b[e].get("success"), c[e].get("success")),
                     "first_ok": (b[e].get("first_action_appropriate"), c[e].get("first_action_appropriate")),
                     "invalid": (b[e].get("planning_errors"), c[e].get("planning_errors")),
                     "llm_calls": (b[e]["llm_calls"], c[e]["llm_calls"]),
                     "latency_s": (b[e]["model_latency_s"], c[e]["model_latency_s"])}
(out / "comparison.json").write_text(json.dumps({"aggregate": table, "paired": paired, "per_episode": per}, indent=1, default=str))
print(json.dumps(table, indent=1, default=str))
for e, p in paired.items():
    print(e, p)
