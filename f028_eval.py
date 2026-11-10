#!/usr/bin/env python3
"""F028: LLM plan -> shadow-env check -> at most one revision -> independent re-check (evaluation only; uncommitted).

  python f028_eval.py freeze traces/f028_v1   manifest + hand-written checker validation (no model calls)
  python f028_eval.py run    traces/f028_v1   F028_ALLOW=1; one planning call, at most one revision call

Frozen F025 nominal task (layout, F021 instruction, no added text), unchanged SYSTEM_PROMPT, Swift 27B, temperature 0,
thinking off, P-call isolation, no tools in the request. The planning message gives the task, the tool descriptions,
the initial observation and the plan JSON format only: no rules, staging guidance, order, or blocker. Each plan is
checked by robot_agent.plan_check in its own fresh shadow env. The plan is NOT executed in a live AgentLoop.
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
from robot_agent import plan_check as pc
from robot_agent.loop import SYSTEM_PROMPT
from robot_agent.skills import tool_schemas

ROOT = h.ROOT
F25 = ROOT / "traces" / "f025_v1"
PLAN_REQUEST = ("Before any action is executed, write the complete plan for this task. The plan is checked before "
                "anything is executed. Do not call any tools. Reply with one JSON object and nothing else:\n"
                f"{pc.PLAN_FORMAT}\n"
                "pick and place are the actions above; pick coordinates are taken from the current observation. "
                "List the operations in execution order and end with finish.")
REQUEST = {"temperature": 0.0, "reasoning_effort": "none"}  # as production OllamaLLMClient; no tools key
SRC = ["src/robot_agent/plan_check.py", "src/robot_agent/feasibility.py", "src/robot_agent/skills.py",
       "src/robot_agent/env.py", "src/robot_agent/world.py", "src/robot_agent/goals.py"]


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def planning_user(task, obs_json):
    tools = "\n".join(f"- {t['name']}: {t['description']}" for t in tool_schemas(task))
    return (f"Task: {task.instruction}\n\nAvailable actions:\n{tools}\n\nInitial observation:\n```json\n{obs_json}\n```\n\n"
            f"{PLAN_REQUEST}")


def setup():
    raw25 = (F25 / "matrix.json").read_bytes()
    assert sha(raw25) == (F25 / "matrix.sha256").read_text().strip(), "F025 matrix changed"
    task = f25.task()
    assert task.instruction == "Put the red cube in the delivery region."
    nominal = next(e for e in f25.EPISODES if e["id"] == "N1")
    live = f25.env_of(nominal)  # only used to produce the initial observation; never executes anything
    state = live.reset(task, seed=0)
    return raw25, task, live, state, planning_user(task, state.model_dump_json(indent=1))


def diagnostics(ops):
    """Order facts about a parsed plan (descriptive; validity comes only from check_plan)."""
    seq = [(o.op, getattr(o, "object_id", None) or getattr(o, "container_id", None)) for o in ops]
    idx = lambda k: next((i for i, s in enumerate(seq) if s == k), None)  # noqa: E731
    pick_red, pick_blue = idx(("pick", "cube_red")), idx(("pick", "cube_blue"))
    blue_places = [o.destination.model_dump() for o in ops if o.op == "place" and o.object_id == "cube_blue"]
    return {"sequence": seq, "blue_moved": pick_blue is not None,
            "blue_picked_before_red": pick_blue is not None and (pick_red is None or pick_blue < pick_red),
            "blue_destinations": blue_places}


def evaluate(content, task, state):
    ops, err = pc.parse_plan(content)
    if err is not None:
        return {"parse": err, "check": None, "diagnostics": None}, None, err
    chk = pc.check_plan(ops, task, state)
    return ({"parse": {"status": "ok"}, "ops": [o.model_dump() for o in ops], "check": chk,
             "diagnostics": diagnostics(ops)}, chk, None)


def validation(task, state):
    """Hand-written checker validation on the frozen task, recorded in the manifest before any model call."""
    O = {"op": "open", "container_id": "box"}
    naive = [O, {"op": "pick", "object_id": "cube_red"},
             {"op": "place", "object_id": "cube_red", "destination": {"region": "delivery"}}, {"op": "finish"}]
    staged = [O, {"op": "pick", "object_id": "cube_blue"},
              {"op": "place", "object_id": "cube_blue", "destination": {"x": 0.3, "y": 0.3}},
              {"op": "pick", "object_id": "cube_red"}, *naive[2:]]
    out = {}
    for name, plan in (("naive", naive), ("staged", staged)):
        rec, chk, _ = evaluate(json.dumps({"plan": plan}), task, state)
        out[name] = {"valid": chk["valid"], "failure": chk["failure"] and {k: chk["failure"][k] for k in
                     ("failed_step", "code", "reasons", "blockers")}}
    assert out["naive"]["failure"] == {"failed_step": 2, "code": "DESTINATION_OCCUPIED",
                                       "reasons": ["destination_occupied"], "blockers": ["cube_blue"]}
    assert out["staged"]["valid"] is True
    rec, chk, _ = evaluate(json.dumps({"plan": naive}), task, state)
    out["example_feedback_naive"] = pc.feedback(chk)  # what a naive plan would be told (not sent to the model)
    return out


def main():
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    raw25, task, live, state, user = setup()
    hashes = {p: sha((ROOT / p).read_bytes()) for p in SRC}
    if mode == "freeze":
        out.mkdir(parents=True, exist_ok=False)
        man = {"f025_matrix_sha256": sha(raw25), "instruction": task.instruction, "plan_request": PLAN_REQUEST,
               "planning_user_message": user, "planning_user_sha256": sha(user),
               "system_prompt_sha256": sha(SYSTEM_PROMPT), "model": f25.MODEL, "request": REQUEST, "tools": None,
               "max_revisions": 1, "feedback_templates": {k: getattr(pc, k) for k in
                                                          ("HEAD_INVALID", "HEAD_GOALS", "HEAD_FORMAT", "TAIL", "TAIL_ACCEPTED")},
               "source_sha256": hashes, "script_sha256": sha(Path(__file__).read_bytes()),
               "checker_validation": validation(task, state), "live_execution": False}
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
        os.chmod(out / "manifest.json", 0o444)
        print(man["planning_user_sha256"])
        return
    if mode != "run" or os.environ.get("F028_ALLOW") != "1":
        sys.exit("run requires F028_ALLOW=1")
    man = json.loads((out / "manifest.json").read_text())
    assert man["planning_user_sha256"] == sha(user) and man["system_prompt_sha256"] == sha(SYSTEM_PROMPT)
    assert man["source_sha256"] == hashes and man["script_sha256"] == sha(Path(__file__).read_bytes()), "frozen code changed"
    if (out / "results.json").exists():
        sys.exit("results.json exists (exactly one experiment)")
    h.MODEL = f25.MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f028:start")
    client = h.PCallOllama(out / "calls")
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    attempts, t0, error = [], time.time(), None
    try:
        for k in range(1 + man["max_revisions"]):
            resp = client._post("/chat/completions", {"model": f25.MODEL, "messages": messages, **REQUEST})
            msg = resp["choices"][0]["message"]
            content = msg.get("content") or ""
            rec, chk, perr = evaluate(content, task, state)
            row = client.rows[-1]
            attempts.append({"attempt": k, "content": content, "tool_calls": msg.get("tool_calls"), **rec,
                             "prompt_tokens": row["prompt_tokens"], "completion_tokens": row["completion_tokens"],
                             "request_s": row["request_s"], "finish_reason": row["finish_reason"]})
            if chk is not None and chk["valid"]:
                break
            if k == man["max_revisions"]:
                break
            fb = pc.feedback(chk, perr)
            attempts[-1]["feedback"] = fb
            messages += [{"role": "assistant", "content": content}, {"role": "user", "content": fb}]
    except Exception as e:  # harness / transport error, not a model error
        error = repr(e)
    wall = time.time() - t0
    (out / "calls" / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in client.rows))
    unload_all()
    end = h.provenance("f028:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc = h.journal_counts(journal)
    rows = client.rows
    summary = {"error": error, "llm_calls": len(rows), "revisions": max(0, len(attempts) - 1),
               "initial_valid": bool(attempts and attempts[0]["check"] and attempts[0]["check"]["valid"]),
               "final_valid": bool(attempts and attempts[-1]["check"] and attempts[-1]["check"]["valid"]),
               "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rows),
               "completion_tokens": sum(r["completion_tokens"] or 0 for r in rows),
               "reasoning_chars": sum(len(r.get("reasoning") or "") for r in rows),
               "model_latency_s": round(sum(r["request_s"] for r in rows), 2), "wall_s": round(wall, 2)}
    checks = {"journal_chat_requests_match": jc["chat"] == len(rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0, "thinking_off_verified": summary["reasoning_chars"] == 0,
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest"),
              "isolation_violations": h.check_pcall_rows(rows) + ([client.isolation_failure] if client.isolation_failure else []),
              "live_env_untouched": live.execute_calls == 0 and live.observe().model_dump() == state.model_dump(),
              "no_tool_calls_returned": all(not a["tool_calls"] for a in attempts),
              "finish_reason_stop": all(a["finish_reason"] == "stop" for a in attempts)}
    (out / "results.json").write_text(json.dumps({"checks": checks, "summary": summary, "attempts": attempts,
                                                  "provenance": {"start": start, "end": end}}, indent=1, default=str))
    for a in attempts:
        f = a["check"]["failure"] if a["check"] else None
        print(f"--- attempt {a['attempt']}\n{a['content']}")
        print(json.dumps({"parse": a["parse"], "valid": a["check"] and a["check"]["valid"],
                          "physical_actions": a["check"] and a["check"]["physical_actions"],
                          "failure": f and {k: f[k] for k in ("failed_step", "operation", "code", "detail", "reasons", "blockers")},
                          "diagnostics": a["diagnostics"], "prompt_tokens": a["prompt_tokens"],
                          "completion_tokens": a["completion_tokens"], "request_s": a["request_s"]}, default=str))
    print(json.dumps(summary))
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
