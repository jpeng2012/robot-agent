#!/usr/bin/env python3
"""F027: action feasibility query, one Swift nominal episode (evaluation only; uncommitted).

  python f027_eval.py freeze traces/f027_v1   manifest (tool schema, instruction, hashes; no model calls)
  python f027_eval.py run    traces/f027_v1   F027_ALLOW=1; exactly one nominal episode

Frozen F025 nominal layout, F021 instruction (nothing appended), unchanged SYSTEM_PROMPT, skills, mock env (plain
observations: structured_obs off, so F025 reactive is the baseline), budgets and Swift settings (temperature 0,
reasoning_effort none, P-call isolation). The only change: AgentLoop(feasibility_tool=True), which offers the read-only
check_feasibility tool; its purpose is given by the tool description only. No staging guidance, order, or blocker.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f025_eval as f25
from f024_harness import unload_all
from f026_schema import staging_report
from robot_agent import feasibility
from robot_agent.env import MockTabletopEnv
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop
from robot_agent.skills import tool_schemas

ROOT = h.ROOT
F25 = ROOT / "traces" / "f025_v1"


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def query_metrics(ev):
    calls = [e for e in ev if e["event"] == "tool_call"]
    fq = [e for e in ev if e["event"] == "feasibility_query"]
    first_delivery = next((i for i, c in enumerate(calls) if c["name"] == "place" and f25.in_delivery(c["args"])), None)
    first_query = next((i for i, c in enumerate(calls) if c["name"] == feasibility.NAME), None)
    blue_reported = [i for i, e in enumerate(fq) if "cube_blue" in e["result"]["blockers"]]
    # the first physical call after the first query that reported blue as a blocker
    seq = [(e["event"], e) for e in ev if e["event"] in ("tool_call", "feasibility_query")]
    next_phys = None
    if blue_reported:
        seen = False
        for kind, e in seq:
            if kind == "feasibility_query" and "cube_blue" in e["result"]["blockers"]:
                seen = True
            elif seen and kind == "tool_call" and e["name"] in ("open", "pick", "place"):
                next_phys = {"call": e["name"], "args": e["args"]}
                break
    return {"feasibility_queries": len(fq), "queries": [{"query": e["query"], "result": e["result"]} for e in fq],
            "queried_before_delivery_attempt": first_query is not None and (first_delivery is None or first_query < first_delivery),
            "blue_reported_as_blocker": bool(blue_reported), "next_physical_after_blue_report": next_phys}


def main():
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    raw25 = (F25 / "matrix.json").read_bytes()
    assert sha(raw25) == (F25 / "matrix.sha256").read_text().strip(), "F025 matrix changed"
    task = f25.task()
    assert task.instruction == "Put the red cube in the delivery region."
    tools = tool_schemas(task) + [feasibility.TOOL_SCHEMA]
    if mode == "freeze":
        out.mkdir(parents=True, exist_ok=False)
        man = {"f025_matrix_sha256": sha(raw25), "instruction": task.instruction, "structured_obs": False,
               "feasibility_tool": feasibility.TOOL_SCHEMA, "tools_sha256": sha(json.dumps(tools, sort_keys=True)),
               "system_prompt_sha256": sha(SYSTEM_PROMPT), "model": f25.MODEL,
               "request": {"temperature": 0.0, "reasoning_effort": "none"}, "budgets": h.BUDGETS,
               "feasibility_module_sha256": sha((ROOT / "src/robot_agent/feasibility.py").read_bytes()),
               "script_sha256": sha(Path(__file__).read_bytes())}
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
        os.chmod(out / "manifest.json", 0o444)
        print(man["tools_sha256"])
        return
    if mode != "run" or os.environ.get("F027_ALLOW") != "1":
        sys.exit("run requires F027_ALLOW=1")
    man = json.loads((out / "manifest.json").read_text())
    assert man["tools_sha256"] == sha(json.dumps(tools, sort_keys=True)) and man["system_prompt_sha256"] == sha(SYSTEM_PROMPT)
    assert man["feasibility_module_sha256"] == sha((ROOT / "src/robot_agent/feasibility.py").read_bytes())
    if (out / "results.json").exists():
        sys.exit("results.json exists (exactly one episode)")
    h.MODEL = f25.MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f027:start")
    d = out / "run" / "N1"
    client = h.PCallOllama(d)
    env = MockTabletopEnv()
    loop = AgentLoop(env, client, trace_dir=d, feasibility_tool=True, **h.BUDGETS)
    t0, r, error = time.time(), None, None
    try:
        r = loop.run(task, seed=0)
    except Exception as e:  # environment/harness error, not a model error
        error = repr(e)
    wall = time.time() - t0
    (d / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in client.rows))
    ev = loop.tracer.events
    row = {"episode": "N1_feasibility", "error": error,
           "assistant_texts": [e.get("text") for e in ev if e["event"] == "llm_turn" and (e.get("text") or "").strip()],
           "blue_placements": staging_report(ev), **query_metrics(ev),
           "llm_calls": len(client.rows), "tool_calls": r.tool_calls if r else None,
           "prompt_tokens": sum(x["prompt_tokens"] or 0 for x in client.rows),
           "completion_tokens": sum(x["completion_tokens"] or 0 for x in client.rows),
           "reasoning_chars": sum(len(x.get("reasoning") or "") for x in client.rows),
           "model_latency_s": round(sum(x["request_s"] for x in client.rows), 2), "episode_wall_s": round(wall, 2),
           "isolation_violations": h.check_pcall_rows(client.rows) + ([client.isolation_failure] if client.isolation_failure else []),
           "trace": str(r.trace_path) if r else None, **(f25.score(ev, env) if r else {})}
    unload_all()
    end = h.provenance("f027:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc = h.journal_counts(journal)
    checks = {"journal_chat_requests_match": jc["chat"] == len(client.rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0, "thinking_off_verified": row["reasoning_chars"] == 0,
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest"),
              "env_executions_match_physical_results": env.execute_calls == sum(1 for e in ev if e["event"] == "env_outcome")}
    (out / "results.json").write_text(json.dumps({"checks": checks, "row": row, "provenance": {"start": start, "end": end}},
                                                 indent=1, default=str))
    print(json.dumps({k: row.get(k) for k in ("success", "termination", "first_physical_action", "dependency_order_violations",
                                               "invalid_actions", "physical_calls", "feasibility_queries",
                                               "queried_before_delivery_attempt", "blue_reported_as_blocker",
                                               "next_physical_after_blue_report", "blue_placements", "llm_calls",
                                               "model_latency_s", "episode_wall_s", "assistant_texts", "error")}, default=str))
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
