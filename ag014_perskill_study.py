#!/usr/bin/env python3
"""AG014 per-skill feasibility check: the frozen readiness criteria P1 to P6 (docs/agent_ag014/perskill_gate.json) from
the check's records and exact replays of its accepted skill requests. Zero API; no model call.

  uv run python ag014_perskill_study.py        writes docs/agent_ag014/perskill_gate_results.json"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
GATE, OUT, OFFERED = ROOT / "traces/ag014/perskill/gate", ROOT / "docs/agent_ag014/perskill_gate_results.json", ("observe_scene", "execute_skill", "finish")


def replay(server, r):
    """The episode's accepted requests executed again from the same reset; accepted only if every status repeats."""
    import ag012_replay as R
    obs = server.call("reset", family="clutter", size=r["size"], seed=r["seed"])
    rec, ok = {"size": r["size"], "seed": r["seed"], "start": R.state(obs), "after": []}, True
    for s in r["steps"]:
        if "executed_action" not in s:
            continue
        x = server.call("execute_action", action=s["executed_action"])
        ok = ok and x.get("status") == s["tool_result"]["status"]
        rec["after"].append({"action": s["executed_action"], "status": x.get("status"), "steps": x.get("steps"), "state": R.state(x["observation"])})
    rec["reproduced"] = bool(ok)
    return rec


def main():
    import ag006_agent as G6
    import ag012_progress as P
    g = json.loads((ROOT / "docs/agent_ag014/perskill_gate.json").read_text())
    rows, n = [json.loads(x) for x in (GATE / "rows.jsonl").read_text().splitlines()], len(g["cases"])
    srv, eps = G6.Server(str(GATE / "replay_server.jsonl"), "6047-6049"), []
    try:
        for r in rows:
            e = {"size": r["size"], "seed": r["seed"], "executed": r["executed"]}
            if not r["executed"]:
                eps.append({**e, "not_executed_because": r["not_executed_because"]})
                continue
            st, calls = r["steps"], r["model_calls"]
            skill_calls = [s for s in st if s["selected_tool"] == "execute_skill"]
            accepted = [s for s in skill_calls if "executed_action" in s]
            invalid = [s for s in skill_calls if s["tool_result"]["status"] == "invalid"]
            unauthorized = [s["selected_tool"] for s in st if s["selected_tool"] not in OFFERED and s["tool_result"]["status"] != "invalid"]
            growth = [b["prompt_tokens"] - a["prompt_tokens"] for a, b in zip(calls, calls[1:])]
            e.update(success=r["success"], end=r["end"], tool_calls=r["turns"], model_replies=len(calls), well_formed_replies=sum(1 for c in calls if c["tool_calls"] and not c["malformed_tool_calls"]),
                     unauthorized_executions=unauthorized, refused_not_offered_calls=sum(1 for s in st if s["selected_tool"].startswith("not_offered:")), accepted_skill_requests=len(accepted), invalid_skill_requests=len(invalid),
                     failed_skill_requests=sum(1 for s in accepted if s["tool_result"]["status"] == "failed"), completed_skill_requests=sum(1 for s in accepted if s["tool_result"]["status"] == "completed"),
                     distinct_accepted_requests=len({json.dumps(s["executed_action"], sort_keys=True) for s in accepted}),
                     sustained=bool(len(accepted) >= 10 and len(invalid) <= 0.5 * len(skill_calls)), finish_rejected=r["finish_rejected"], replies_without_tool_call=r["replies_without_tool_call"],
                     context_exhausted=r["end"] == "context limit", server_context_length=r.get("server_context_length"), prompt_tokens_first=calls[0]["prompt_tokens"] if calls else None, prompt_tokens_max=r["prompt_tokens_max"],
                     prompt_tokens_added_per_call_mean=round(sum(growth) / len(growth)) if growth else None, any_prompt_at_context_length=any(c["prompt_tokens"] >= 32768 - 8 for c in calls),
                     thinking_chars=sum(c["thinking_chars"] for c in calls), output_tokens=r["output_tokens"], model_s=r["llm_latency_s"], wall_s=r["wall_s"], gpu_mib_max=r["gpu_mib_max"], simulator_steps=r["simulator_steps"])
            rp = replay(srv, r)
            e["reproduced"] = rp["reproduced"]
            if rp["reproduced"]:
                p = P.episode(rp)
                traj, init, removed_at = [rp["start"]["stored"]] + [a["state"]["stored"] for a in rp["after"]], [k for k, v in rp["start"]["blocks"].items() if v[3]], None
                for i, a in enumerate(rp["after"]):
                    if removed_at is None and any(not a["state"]["blocks"][k][3] for k in init):
                        removed_at = i
                gain_after = removed_at is not None and any(b > a for a, b in zip(traj[removed_at + 1:], traj[removed_at + 2:]))
                e.update(picks_completed=p["picks_completed"], picks_held=p["picks_held"], places_completed=p["places_completed"], places_moved_block=p["places_moved_block"], repeats_of_ineffective=p["repeats_of_ineffective"],
                         stored_start=traj[0], stored_final=traj[-1], stored_max=max(traj), manipulation_effect=bool(p["picks_held"] >= 1 and p["places_moved_block"] >= 1), progress=bool(traj[-1] > traj[0] or gain_after))
            eps.append(e)
    finally:
        srv.close()
    ex = [e for e in eps if e["executed"]]
    replies, wf = sum(e["model_replies"] for e in ex), sum(e["well_formed_replies"] for e in ex)
    crit = {"P1": {"value": f"{wf} of {replies} model replies ({100 * wf / max(1, replies):.1f}%)", "pass": bool(replies and wf / replies >= 0.95)},
            "P2": {"value": f"{sum(len(e['unauthorized_executions']) for e in ex)} unauthorized executions ({sum(e['refused_not_offered_calls'] for e in ex)} calls to tools not offered, all refused)", "pass": not any(e["unauthorized_executions"] for e in ex)},
            "P3": {"value": f"{sum(1 for e in ex if e['sustained'])} of {n} episodes", "pass": sum(1 for e in ex if e["sustained"]) >= 4},
            "P4": {"value": f"{sum(1 for e in ex if e.get('manipulation_effect'))} of {n} episodes", "pass": sum(1 for e in ex if e.get("manipulation_effect")) >= 3},
            "P5": {"value": f"{sum(1 for e in ex if e.get('progress'))} of {n} episodes", "pass": sum(1 for e in ex if e.get("progress")) >= 2},
            "P6": {"value": f"{sum(1 for e in ex if e['context_exhausted'])} of {n} episodes", "pass": sum(1 for e in ex if e["context_exhausted"]) <= 1}}
    out = {"check": "AG014 per-skill feasibility (P0, development seeds 6047-6049)", "executed": len(ex), "of": n, "goal_reached": sum(1 for e in ex if e["success"]), "aggregate_wall_s": round(sum(e["wall_s"] for e in ex)),
           "criteria": crit, "passed": all(c["pass"] for c in crit.values()), "episodes": eps}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("executed", "goal_reached", "aggregate_wall_s", "criteria", "passed")}, indent=1), file=sys.__stderr__)


if __name__ == "__main__":
    main()
