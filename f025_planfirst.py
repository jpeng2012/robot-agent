#!/usr/bin/env python3
"""F025 plan-first ablation: one nominal episode (evaluation only; uncommitted).

  python f025_planfirst.py freeze traces/f025_planfirst_v1   planning prompt template + hashes (no model calls)
  python f025_planfirst.py run    traces/f025_planfirst_v1   F025_ALLOW=1; 1 planning call + 1 nominal episode

Planning call: unchanged SYSTEM_PROMPT, the F021 instruction, the initial observation (env reset state, identical to
what `observe` returns), the agent's tool names/descriptions as text, and a request for preconditions, objects to move
and an ordered action sequence; no tools in the request (a text answer). Execution: the frozen F025 nominal scenario
through the unchanged AgentLoop; the model's own plan is appended verbatim to this episode's task instruction only.
Same model, temperature 0, reasoning_effort none, budgets and P-call isolation as F025. No plan correction, no rules.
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
from robot_agent.goals import TaskSpec
from robot_agent.loop import SYSTEM_PROMPT
from robot_agent.loop import AgentLoop
from robot_agent.skills import tool_schemas

ROOT = h.ROOT
F25 = ROOT / "traces" / "f025_v1"
PLAN_REQUEST = ("Before taking any action, write a concise high-level plan for this task, based only on the observation "
                "above and the task goal. State:\n1. Required preconditions.\n2. Objects that must be moved.\n"
                "3. An ordered sequence of actions (tool name and target for each step).\nDo not call any tools; reply "
                "with the plan only.")
PLAN_HEADER = "Your plan, written before acting (follow it, adapting if the observed state requires):"


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def planning_user(task, obs_json):
    tools = "\n".join(f"- {t['name']}: {t['description']}" for t in tool_schemas(task))
    return (f"Task: {task.instruction}\n\nAvailable actions:\n{tools}\n\nInitial observation:\n```json\n{obs_json}\n```\n\n"
            f"{PLAN_REQUEST}")


def main():
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    raw25 = (F25 / "matrix.json").read_bytes()
    assert sha(raw25) == (F25 / "matrix.sha256").read_text().strip(), "F025 matrix changed"
    nominal = next(e for e in f25.EPISODES if e["id"] == "N1")
    task = f25.task()
    obs = f25.env_of(nominal).reset(task, seed=0).model_dump_json(indent=1)
    user = planning_user(task, obs)
    if mode == "freeze":
        out.mkdir(parents=True, exist_ok=False)
        man = {"f025_matrix_sha256": sha(raw25), "plan_request": PLAN_REQUEST, "plan_header": PLAN_HEADER,
               "planning_user_message": user, "planning_user_sha256": sha(user), "system_prompt_sha256": sha(SYSTEM_PROMPT),
               "model": f25.MODEL, "request": {"temperature": 0.0, "reasoning_effort": "none", "tools": None},
               "budgets": h.BUDGETS, "script_sha256": sha(Path(__file__).read_bytes())}
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
        os.chmod(out / "manifest.json", 0o444)
        print(man["planning_user_sha256"])
        return
    if mode != "run":
        sys.exit("freeze | run")
    if os.environ.get("F025_ALLOW") != "1":
        sys.exit("set F025_ALLOW=1")
    man = json.loads((out / "manifest.json").read_text())
    assert man["planning_user_sha256"] == sha(user) and man["system_prompt_sha256"] == sha(SYSTEM_PROMPT)
    if (out / "results.json").exists():
        sys.exit("results.json exists (exactly one episode)")
    h.MODEL = f25.MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f025pf:start")
    # 1. planning call (P-call isolated, no tools)
    t0 = time.time()
    pc = h.PCallOllama(out / "plan")
    resp = pc._post("/chat/completions", {"model": f25.MODEL, "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                                                          {"role": "user", "content": user}],
                                          "temperature": 0.0, "reasoning_effort": "none"})
    msg = resp["choices"][0]["message"]
    plan = (msg.get("content") or "").strip()
    (out / "plan.txt").write_text(plan + "\n")  # recorded before execution
    plan_tool_calls = msg.get("tool_calls")
    # 2. execution with the model's own plan appended to this episode's instruction
    ptask = TaskSpec(**{**task.model_dump(), "instruction": f"{task.instruction}\n\n{PLAN_HEADER}\n{plan}"})
    d = out / "run" / "N1"
    client = h.PCallOllama(d)
    env = f25.env_of(nominal)
    loop = AgentLoop(env, client, trace_dir=d, **h.BUDGETS)
    r, error = None, None
    try:
        r = loop.run(ptask, seed=0)
    except Exception as e:
        error = repr(e)
    wall = time.time() - t0
    (d / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in client.rows))
    (out / "plan" / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in pc.rows))
    rows = pc.rows + client.rows
    row = {"episode": "N1_planfirst", "plan": plan, "plan_tool_calls": plan_tool_calls, "error": error,
           "llm_calls": len(rows), "planning_call_s": round(pc.rows[0]["request_s"], 2),
           "prompt_tokens": sum(x["prompt_tokens"] or 0 for x in rows), "completion_tokens": sum(x["completion_tokens"] or 0 for x in rows),
           "reasoning_chars": sum(len(x.get("reasoning") or "") for x in rows),
           "model_latency_s": round(sum(x["request_s"] for x in rows), 2), "episode_wall_s": round(wall, 2),
           "isolation_violations": h.check_pcall_rows(rows) + [x for x in (pc.isolation_failure, client.isolation_failure) if x],
           "trace": str(r.trace_path) if r else None, **(f25.score(loop.tracer.events, env) if r else {})}
    unload_all()
    end = h.provenance("f025pf:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc = h.journal_counts(journal)
    checks = {"journal_chat_requests_match": jc["chat"] == len(rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0, "thinking_off_verified": row["reasoning_chars"] == 0,
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest")}
    (out / "results.json").write_text(json.dumps({"checks": checks, "row": row, "provenance": {"start": start, "end": end}},
                                                 indent=1, default=str))
    print("PLAN:\n" + plan)
    print(json.dumps({k: row.get(k) for k in ("success", "termination", "first_physical_action", "dependency_order_violations",
                                               "invalid_actions", "physical_calls", "llm_calls", "planning_call_s",
                                               "model_latency_s", "episode_wall_s", "plan_tool_calls")}, default=str))
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
