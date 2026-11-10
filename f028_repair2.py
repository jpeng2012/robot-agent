#!/usr/bin/env python3
"""F028 continuation: exactly one additional revision (v2) of the frozen F028 conversation (evaluation only; uncommitted).

  F028_ALLOW=1 python f028_repair2.py traces/f028_v1

Reads the frozen F028 manifest and the recorded v1 request/response bytes; nothing under traces/f028_v1 is modified
except the new subdirectory repair2/. The conversation is the recorded v1 request's messages, then Swift's exact v1
reply, then plan_check.feedback for v1's first failure (recomputed and required to equal the recorded v1 check).
Same model, request options and P-call isolation as f028_eval.py; v2 is checked by the same shadow checker.
"""
import json
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f025_eval as f25
import f028_eval as e
from f024_harness import unload_all
from robot_agent import plan_check as pc
from robot_agent.loop import SYSTEM_PROMPT


def main():
    out = e.ROOT / "traces" / Path(sys.argv[1]).name
    if os.environ.get("F028_ALLOW") != "1":
        sys.exit("requires F028_ALLOW=1")
    man = json.loads((out / "manifest.json").read_text())
    raw25, task, live, state, user = e.setup()
    hashes = {p: e.sha((e.ROOT / p).read_bytes()) for p in e.SRC}
    assert man["planning_user_sha256"] == e.sha(user) and man["system_prompt_sha256"] == e.sha(SYSTEM_PROMPT)
    assert man["source_sha256"] == hashes and man["script_sha256"] == e.sha((e.ROOT / "f028_eval.py").read_bytes()), \
        "frozen F028 code changed"
    res = json.loads((out / "results.json").read_text())
    v1 = res["attempts"][1]
    req1 = json.loads((out / "calls" / "requests" / "t01.json").read_bytes())
    resp1 = json.loads((out / "calls" / "responses" / "t01.json").read_bytes())
    assert resp1["choices"][0]["message"]["content"] == v1["content"], "v1 content differs from the raw response"
    assert {k: v for k, v in req1.items() if k != "messages"} == {"model": f25.MODEL, **e.REQUEST}
    rec, chk, perr = e.evaluate(v1["content"], task, state)
    assert perr is None and chk == v1["check"], "v1 check is not reproduced by the frozen checker"
    assert (chk["failure"]["code"], chk["failure"]["reasons"]) == ("ALREADY_HOLDING", ["gripper_full"])
    fb = pc.feedback(chk)
    d = out / "repair2"
    if d.exists():
        sys.exit("repair2/ exists (exactly one additional revision)")
    messages = req1["messages"] + [{"role": "assistant", "content": v1["content"]}, {"role": "user", "content": fb}]
    h.MODEL = f25.MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f028r2:start")
    client = h.PCallOllama(d)
    t0, error, attempt = time.time(), None, None
    try:
        resp = client._post("/chat/completions", {"model": f25.MODEL, "messages": messages, **e.REQUEST})
        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        rec, chk2, _ = e.evaluate(content, task, state)
        row = client.rows[-1]
        attempt = {"attempt": 2, "content": content, "tool_calls": msg.get("tool_calls"), **rec,
                   "prompt_tokens": row["prompt_tokens"], "completion_tokens": row["completion_tokens"],
                   "request_s": row["request_s"], "finish_reason": row["finish_reason"]}
    except Exception as ex:  # harness / transport error, not a model error
        error = repr(ex)
    wall = time.time() - t0
    (d / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in client.rows))
    unload_all()
    end = h.provenance("f028r2:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (d / "ollama_journal_window.log").write_text(journal)
    jc = h.journal_counts(journal)
    rows = client.rows
    checks = {"journal_chat_requests_match": jc["chat"] == len(rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0,
              "thinking_off_verified": sum(len(r.get("reasoning") or "") for r in rows) == 0,
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest")
              and start.get("model_digest") == res["provenance"]["start"].get("model_digest"),
              "isolation_violations": h.check_pcall_rows(rows) + ([client.isolation_failure] if client.isolation_failure else []),
              "live_env_untouched": live.execute_calls == 0 and live.observe().model_dump() == state.model_dump(),
              "request_prefix_is_v1_request": messages[:len(req1["messages"])] == req1["messages"],
              "no_tool_calls_returned": bool(attempt) and not attempt["tool_calls"],
              "finish_reason_stop": bool(attempt) and attempt["finish_reason"] == "stop"}
    (d / "results.json").write_text(json.dumps({"checks": checks, "error": error, "feedback_v1": fb, "attempt": attempt,
                                                "wall_s": round(wall, 2), "provenance": {"start": start, "end": end}},
                                               indent=1, default=str))
    if attempt:
        c = attempt["check"]
        f = c["failure"] if c else None
        print(attempt["content"])
        print(json.dumps({"parse": attempt["parse"], "valid": c and c["valid"], "physical_actions": c and c["physical_actions"],
                          "failure": f and {k: f[k] for k in ("failed_step", "operation", "code", "detail", "reasons", "blockers")},
                          "diagnostics": attempt["diagnostics"], "prompt_tokens": attempt["prompt_tokens"],
                          "completion_tokens": attempt["completion_tokens"], "request_s": attempt["request_s"]}, default=str))
    print(json.dumps({"error": error, "wall_s": round(wall, 2)}))
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
