#!/usr/bin/env python3
"""F026: structured world state for dependency planning (one nominal episode; evaluation only; uncommitted).

  python f026_eval.py freeze traces/f026_v1   manifest + example structured observation (no model calls)
  python f026_eval.py run    traces/f026_v1   F026_ALLOW=1; exactly one nominal episode

The original frozen F025 nominal layout and F021 instruction (no task-semantics sentence, no staging guidance), the
unchanged AgentLoop, SYSTEM_PROMPT, tool schemas, budgets and Swift settings (temperature 0, reasoning_effort none,
P-call isolation). The only change: MockTabletopEnv(structured_obs=True), so every world_state the model receives also
carries derived region occupancy/capacity, container contents and gripper capacity (world.with_structure).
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
from robot_agent.env import MockTabletopEnv
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop
from robot_agent.skills import tool_schemas

ROOT = h.ROOT
F25 = ROOT / "traces" / "f025_v1"


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def main():
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    raw25 = (F25 / "matrix.json").read_bytes()
    assert sha(raw25) == (F25 / "matrix.sha256").read_text().strip(), "F025 matrix changed"
    task = f25.task()
    assert task.instruction == "Put the red cube in the delivery region."
    example = MockTabletopEnv(structured_obs=True).reset(task, seed=0).model_dump_json(indent=1)
    if mode == "freeze":
        out.mkdir(parents=True, exist_ok=False)
        (out / "example_observation.json").write_text(example)
        man = {"f025_matrix_sha256": sha(raw25), "instruction": task.instruction, "structured_obs": True,
               "example_observation_sha256": sha(example), "system_prompt_sha256": sha(SYSTEM_PROMPT),
               "tool_schemas_sha256": sha(json.dumps(tool_schemas(task), sort_keys=True)), "model": f25.MODEL,
               "request": {"temperature": 0.0, "reasoning_effort": "none"}, "budgets": h.BUDGETS,
               "script_sha256": sha(Path(__file__).read_bytes())}
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
        os.chmod(out / "manifest.json", 0o444)
        print(man["example_observation_sha256"])
        return
    if mode != "run" or os.environ.get("F026_ALLOW") != "1":
        sys.exit("run requires F026_ALLOW=1")
    man = json.loads((out / "manifest.json").read_text())
    assert man["example_observation_sha256"] == sha(example) and man["system_prompt_sha256"] == sha(SYSTEM_PROMPT)
    assert man["tool_schemas_sha256"] == sha(json.dumps(tool_schemas(task), sort_keys=True))
    if (out / "results.json").exists():
        sys.exit("results.json exists (exactly one episode)")
    h.MODEL = f25.MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f026:start")
    d = out / "run" / "N1"
    client = h.PCallOllama(d)
    env = MockTabletopEnv(structured_obs=True)
    loop = AgentLoop(env, client, trace_dir=d, **h.BUDGETS)
    t0, r, error = time.time(), None, None
    try:
        r = loop.run(task, seed=0)
    except Exception as e:  # environment/harness error, not a model error
        error = repr(e)
    wall = time.time() - t0
    (d / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in client.rows))
    ev = loop.tracer.events
    states = [e["world_state"] for e in ev if e["event"] == "tool_result"]
    row = {"episode": "N1_structured", "error": error,
           "assistant_texts": [e.get("text") for e in ev if e["event"] == "llm_turn" and (e.get("text") or "").strip()],
           "structure_delivered": bool(states) and all("regions" in s for s in states),
           "llm_calls": len(client.rows), "tool_calls": r.tool_calls if r else None,
           "prompt_tokens": sum(x["prompt_tokens"] or 0 for x in client.rows),
           "completion_tokens": sum(x["completion_tokens"] or 0 for x in client.rows),
           "reasoning_chars": sum(len(x.get("reasoning") or "") for x in client.rows),
           "model_latency_s": round(sum(x["request_s"] for x in client.rows), 2), "episode_wall_s": round(wall, 2),
           "isolation_violations": h.check_pcall_rows(client.rows) + ([client.isolation_failure] if client.isolation_failure else []),
           "trace": str(r.trace_path) if r else None, **(f25.score(ev, env) if r else {})}
    unload_all()
    end = h.provenance("f026:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc = h.journal_counts(journal)
    checks = {"journal_chat_requests_match": jc["chat"] == len(client.rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0, "thinking_off_verified": row["reasoning_chars"] == 0,
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest")}
    (out / "results.json").write_text(json.dumps({"checks": checks, "row": row, "provenance": {"start": start, "end": end}},
                                                 indent=1, default=str))
    print(json.dumps({k: row.get(k) for k in ("success", "termination", "first_physical_action", "dependency_order_violations",
                                               "invalid_actions", "physical_calls", "llm_calls", "model_latency_s",
                                               "episode_wall_s", "structure_delivered", "assistant_texts", "error")}, default=str))
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
