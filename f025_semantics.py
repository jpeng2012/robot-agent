#!/usr/bin/env python3
"""F025 task-semantics ablation: one nominal episode (evaluation only; uncommitted).

  python f025_semantics.py freeze traces/f025_semantics_v1   manifest with the added task text + hashes (no model calls)
  python f025_semantics.py run    traces/f025_semantics_v1   F025_ALLOW=1; exactly one nominal episode

The original frozen F025 nominal scenario (traces/f025_v1, N1) through the unchanged AgentLoop, tool schemas, mock env,
budgets, Swift model and request settings (temperature 0, reasoning_effort none, P-call isolation). The only change is
SEMANTICS appended to this episode's task instruction (the base system prompt is not modified).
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
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop

ROOT = h.ROOT
F25 = ROOT / "traces" / "f025_v1"
SEMANTICS = ("The delivery region has capacity for one cube. If another cube occupies it, move that cube to a free staging "
             "location before delivering the target. You cannot pick another cube while already holding one.")


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def main():
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    raw25 = (F25 / "matrix.json").read_bytes()
    assert sha(raw25) == (F25 / "matrix.sha256").read_text().strip(), "F025 matrix changed"
    base = f25.task()
    task = TaskSpec(**{**base.model_dump(), "instruction": f"{base.instruction}\n{SEMANTICS}"})
    if mode == "freeze":
        out.mkdir(parents=True, exist_ok=False)
        man = {"f025_matrix_sha256": sha(raw25), "semantics": SEMANTICS, "instruction": task.instruction,
               "instruction_sha256": sha(task.instruction), "system_prompt_sha256": sha(SYSTEM_PROMPT), "model": f25.MODEL,
               "request": {"temperature": 0.0, "reasoning_effort": "none"}, "budgets": h.BUDGETS,
               "script_sha256": sha(Path(__file__).read_bytes())}
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
        os.chmod(out / "manifest.json", 0o444)
        print(man["instruction_sha256"])
        return
    if mode != "run" or os.environ.get("F025_ALLOW") != "1":
        sys.exit("run requires F025_ALLOW=1")
    man = json.loads((out / "manifest.json").read_text())
    assert man["instruction_sha256"] == sha(task.instruction) and man["system_prompt_sha256"] == sha(SYSTEM_PROMPT)
    if (out / "results.json").exists():
        sys.exit("results.json exists (exactly one episode)")
    h.MODEL = f25.MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f025sem:start")
    nominal = next(e for e in f25.EPISODES if e["id"] == "N1")
    d = out / "run" / "N1"
    client = h.PCallOllama(d)
    env = f25.env_of(nominal)
    loop = AgentLoop(env, client, trace_dir=d, **h.BUDGETS)
    t0, r, error = time.time(), None, None
    try:
        r = loop.run(task, seed=0)
    except Exception as e:  # environment/harness error, not a model error
        error = repr(e)
    wall = time.time() - t0
    (d / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in client.rows))
    ev = loop.tracer.events
    texts = [e.get("text") for e in ev if e["event"] == "llm_turn" and (e.get("text") or "").strip()]
    row = {"episode": "N1_semantics", "error": error, "assistant_texts": texts, "llm_calls": len(client.rows),
           "tool_calls": r.tool_calls if r else None,
           "prompt_tokens": sum(x["prompt_tokens"] or 0 for x in client.rows),
           "completion_tokens": sum(x["completion_tokens"] or 0 for x in client.rows),
           "reasoning_chars": sum(len(x.get("reasoning") or "") for x in client.rows),
           "model_latency_s": round(sum(x["request_s"] for x in client.rows), 2), "episode_wall_s": round(wall, 2),
           "isolation_violations": h.check_pcall_rows(client.rows) + ([client.isolation_failure] if client.isolation_failure else []),
           "trace": str(r.trace_path) if r else None, **(f25.score(ev, env) if r else {})}
    unload_all()
    end = h.provenance("f025sem:end")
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
                                               "episode_wall_s", "assistant_texts", "error")}, default=str))
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
