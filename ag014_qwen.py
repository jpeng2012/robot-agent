#!/usr/bin/env python3
"""AG014: Claude-to-Qwen operational memory transfer (exploratory; zero frontier API). Local Qwen runs AG012's direct
execution loop (ag012_direct.run_direct, imported unchanged): one conversation and one sandboxed interpreter per
episode, the same checked skills, observation, step budget and decision limit.

  Q0  AG012's briefing plus a short generic interface reminder (object names, printing the refusal reason), no notes
  Q1  the same plus the frozen AG013 notes (ag013_memory's evaluation block, hash verified)
  QP  the same plus a placebo of the notes' length that restates the briefing and holds no experience

No budget guard is involved: nothing here can make a paid call (the model is served by the local Ollama).

  uv run python ag014_qwen.py briefing                               the three briefings (needs the skill server once)
  uv run python ag014_qwen.py dryrun <name>                          scripted model through the whole path, development seeds
  uv run python ag014_qwen.py feasibility <name> [think=1] [doc=1] [arms=Q0,Q1] [cases=3:6040,7:6041]     local Qwen on DEVELOPMENT seeds only
  uv run python ag014_qwen.py gate                                   the development gate, once; refuses unless the gate is frozen
  uv run python ag014_qwen.py evaluate                               the protected evaluation; refuses unless the protocol is frozen
"""
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_coder as C1  # noqa: E402
import ag012_direct as D  # noqa: E402
import ag013_memory as M  # noqa: E402

EXPERIMENT, PROTOCOL, OUT = "AG014", ROOT / "docs/agent_ag014/protocol.json", ROOT / "traces/ag014"
NOTES_DIR = ROOT / "docs/agent_ag013/memory"                              # the frozen AG013 notes and their freeze record
DEV_RANGE, DEV_CASES = "6040-6049", [(3, 6040), (7, 6041)]                # development seeds outside AG013's practice scenes (6000-6003)
QWEN = {"model": "qwen3:8b", "url": "http://localhost:11434/api/chat", "num_ctx": 32768, "num_predict": 4096, "temperature": 0.0, "seed": 0, "think": True, "keep_alive": "10m", "interface_doc": True}
# AG012-B's limits with the local model: the cost fields stay in the briefing text unchanged and never bind (cost is 0)
LIMITS = {**D.LIMITS, "model": QWEN["model"], "max_turns": 36, "max_tokens": QWEN["num_predict"], "conversation_s": 1800.0, "request_timeout_s": 600.0}
# AG013's evaluation block with one change: the notes are another agent's, which is the truth for Qwen
NOTES_BLOCK = """

NOTES. Before this scene another agent practised this task on other scenes, with the same skills and the same
interpreter, and wrote the notes below. They are all that is carried over from that practice. They cannot be changed
now, and they may be incomplete or wrong.

{notes}"""
# Generic interface documentation, the same for every arm when enabled (QWEN["interface_doc"]). No strategy, no parameters.
INTERFACE_DOC = """

INTERFACE REMINDERS. In `objects` give object NAMES: the keys of observation["objects"], such as "robot", "block0" and
"shelf". Type names such as "crv_robot" are not object names. A request that is not accepted returns
{{"status": "invalid", "reason": ...}}: print the reason. Print only the values you need; long output is cut and uses up
the conversation."""
PLACEBO_BLOCK = "\n\nREMINDER OF THE DOCUMENTATION ABOVE (it adds nothing new)\n{text}"


def placebo(base, n):
    """`n` characters that restate the briefing itself: the same added length as the notes block, no experience."""
    head = PLACEBO_BLOCK.format(text="")
    return head + (base * (n // len(base) + 1))[:n - len(head)]


def set_arm(arm):
    """Point AG012's briefing at this arm's text, for this process. Returns the notes hash (Q1) or None."""
    D.LIMITS = LIMITS
    D.EXPERIMENT = EXPERIMENT
    doc = INTERFACE_DOC.format() if QWEN.get("interface_doc") else ""
    base = lambda actions: M._BASE_BRIEFING(actions) + doc  # noqa: E731
    if arm == "Q0":
        D.briefing = base
        return None
    notes, info = M.frozen_notes(NOTES_DIR)                               # refuses if the notes do not match their frozen hash
    block = NOTES_BLOCK.format(notes=notes)
    if arm == "Q1":
        D.briefing = lambda actions: base(actions) + block
        return info["sha256"]
    if arm == "QP":
        D.briefing = lambda actions: base(actions) + placebo(M._BASE_BRIEFING(actions), len(block))
        return None
    sys.exit(f"unknown arm {arm}")


def gpu_mib():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.split()[0])
    except Exception:
        return None


def _wire(system, messages, tools):
    """The loop's Anthropic-shaped conversation as Ollama chat messages."""
    out = [{"role": "system", "content": system}]
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
        elif m["role"] == "assistant":
            out.append({"role": "assistant", "content": "".join(b.text for b in c if b.type == "text"),
                        "tool_calls": [{"function": {"name": b.name, "arguments": b.input}} for b in c if b.type == "tool_use"]})
        else:
            out += [{"role": "tool", "content": str(b["content"])} for b in c]
    return out, [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in tools]


def qwen_step(cfg=QWEN, post=None):
    """model_step for run_direct. Keeps per-call measurements in `.calls`. A call that would not fit the context window
    is NOT made (Ollama would silently drop the oldest text): the episode ends and `.context_limit` is set."""
    calls, state = [], {"context_limit": False, "prompt_tokens": 0, "chars": 0}

    def http(body):
        req = urllib.request.Request(cfg["url"], data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=LIMITS["request_timeout_s"]) as r:
            return json.load(r)
    post = post or http

    def step(system, messages, tools):
        wire, wtools = _wire(system, messages, tools)
        chars = len(json.dumps(wire)) + len(json.dumps(wtools))
        # tokens of this prompt: the last measured prompt plus its reply, plus the new text at 2.5 characters per token (pessimistic)
        expect = state["prompt_tokens"] + (calls[-1]["output_tokens"] if calls else 0) + (chars - state["chars"]) / 2.5 if calls else chars / 2.5
        if expect + cfg["num_predict"] > cfg["num_ctx"]:
            state["context_limit"] = True
            return C1.fake_response(("text", ""), usage=(0, 0), stop_reason="context_limit")
        t = time.monotonic()
        r = post({"model": cfg["model"], "messages": wire, "tools": wtools, "stream": False, "think": cfg["think"], "keep_alive": cfg["keep_alive"],
                  "options": {"num_ctx": cfg["num_ctx"], "num_predict": cfg["num_predict"], "temperature": cfg["temperature"], "seed": cfg["seed"]}})
        msg = r.get("message", {})
        blocks, malformed = [], 0
        if msg.get("content"):
            blocks.append(("text", msg["content"]))
        for c in msg.get("tool_calls") or []:
            f = c.get("function", {})
            args = f.get("arguments")
            malformed += not isinstance(args, dict)
            blocks.append(("tool", str(f.get("name")), args if isinstance(args, dict) else {}))
        state.update(prompt_tokens=int(r.get("prompt_eval_count") or 0), chars=chars)
        calls.append({"prompt_tokens": state["prompt_tokens"], "output_tokens": int(r.get("eval_count") or 0), "thinking_chars": len(msg.get("thinking") or ""), "wall_s": round(time.monotonic() - t, 2),
                      "load_s": round((r.get("load_duration") or 0) / 1e9, 2), "done_reason": r.get("done_reason"), "tool_calls": len(msg.get("tool_calls") or []), "malformed_tool_calls": malformed,
                      "code_in_text": bool(not msg.get("tool_calls") and ("```" in (msg.get("content") or "") or "sim." in (msg.get("content") or ""))), "gpu_mib": gpu_mib()})
        if state["prompt_tokens"] >= cfg["num_ctx"] - 8:                 # the server truncated the prompt after all: the reply is not used
            state["context_limit"] = True
            return C1.fake_response(("text", ""), usage=(0, 0), stop_reason="context_limit")
        return C1.fake_response(*(blocks or [("text", "")]), usage=(state["prompt_tokens"], calls[-1]["output_tokens"]), stop_reason="max_tokens" if r.get("done_reason") == "length" else None)
    step.calls, step.state = calls, state
    return step


def run_episode(server, arm, size, seed, out_dir, make_step=qwen_step):
    """One episode of one arm: fresh conversation, fresh interpreter, fresh measurement record."""
    sha = set_arm(arm)
    step = make_step()
    r = D.run_direct(server, size, seed, step, Path(out_dir) / arm, LIMITS)
    calls = getattr(step, "calls", [])
    if getattr(step, "state", {}).get("context_limit"):
        r["end"], r["turns"] = "context limit", r["turns"] - 1          # the refused call was not a reply
    r.update(arm=arm, notes_sha256=sha, estimated_cost_usd=0.0, prompt_tokens_max=max((c["prompt_tokens"] for c in calls), default=0), thinking_chars=sum(c["thinking_chars"] for c in calls),
             replies_without_tool_call=sum(1 for c in calls if not c["tool_calls"]), malformed_tool_calls=sum(c["malformed_tool_calls"] for c in calls),
             code_in_text_replies=sum(c["code_in_text"] for c in calls), gpu_mib_max=max((c["gpu_mib"] or 0 for c in calls), default=None), model_calls=calls)
    return r


def run_cases(arms, cases, name, ranges, make_step=qwen_step):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    rows, srv = [], D.Server(d / "server.jsonl", ranges)
    try:
        with open(d / "rows.jsonl", "a") as f:
            for size, seed in cases:                                      # arms adjacent within a configuration
                for arm in arms:
                    r = run_episode(srv, arm, size, seed, d, make_step)
                    rows.append(r)
                    f.write(json.dumps(r, default=str) + "\n")
                    f.flush()
                    print(arm, size, seed, r["success"], r["end"], "replies", r["turns"], "skills", r["skills"], "invalid", r["invalid_actions"], "cell errors", r["cell_errors"],
                          "model_s", r["model_s"], "ctx", r["prompt_tokens_max"], "gpu", r["gpu_mib_max"], flush=True)
    finally:
        srv.close()
    return rows


GATE = {"arm": "Q0", "ranges": "6043-6046", "cases": [(n, s) for s in range(6043, 6047) for n in (3, 7)], "max_gpu_s": 7200.0, "protocol": ROOT / "docs/agent_ag014/gate.json"}


def gate():
    """The development gate, once: Q0 on eight development configurations under the frozen gate settings. An episode is
    started only if a full episode (the conversation deadline) still fits the two-hour limit; otherwise it is listed as
    not executed."""
    g = json.loads(GATE["protocol"].read_text()) if GATE["protocol"].exists() else {}
    if g.get("status") != "FROZEN":
        sys.exit("the AG014 gate is not frozen: it is not run")
    bad = [f for f, h in g["frozen_files"].items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if bad:
        sys.exit(f"changed since the freeze: {bad}")
    d = OUT / "gate"
    if (d / "rows.jsonl").exists():
        sys.exit("the AG014 gate has been run: it is not repeated")
    QWEN.update(g["qwen"])
    d.mkdir(parents=True, exist_ok=True)
    t0, srv = time.monotonic(), D.Server(d / "server.jsonl", GATE["ranges"])
    try:
        with open(d / "rows.jsonl", "a") as f:
            for size, seed in GATE["cases"]:
                used = time.monotonic() - t0
                if used + LIMITS["conversation_s"] > GATE["max_gpu_s"]:
                    r = {"arm": GATE["arm"], "size": size, "seed": seed, "executed": False, "not_executed_because": f"{used:.0f} s used; a full episode no longer fits the {GATE['max_gpu_s']:.0f} s limit"}
                else:
                    r = {**run_episode(srv, GATE["arm"], size, seed, d), "executed": True}
                f.write(json.dumps(r, default=str) + "\n")
                f.flush()
                print(size, seed, r.get("success"), r.get("end") or r.get("not_executed_because"), "replies", r.get("turns"), "skills", r.get("skills"), "invalid", r.get("invalid_actions"), "elapsed", round(time.monotonic() - t0), flush=True)
    finally:
        srv.close()


def dryrun(name):
    """Scripted model: a malformed call, a cell, a reply with code in its text, through all three arms; then a context stop."""
    def scripted():
        n = {"i": 0}

        def post(body):
            n["i"] += 1
            sys_text = body["messages"][0]["content"]
            if n["i"] == 1:
                return {"message": {"content": "", "tool_calls": [{"function": {"name": "run_python", "arguments": "not json"}}]}, "prompt_eval_count": len(sys_text) // 3, "eval_count": 40}
            if n["i"] == 2:
                return {"message": {"content": "", "thinking": "look first", "tool_calls": [{"function": {"name": "run_python", "arguments": {"code": "print(sim.observe()['steps_used'])"}}}]}, "prompt_eval_count": len(sys_text) // 3 + 200, "eval_count": 60}
            return {"message": {"content": "```python\nsim.observe()\n```"}, "prompt_eval_count": len(sys_text) // 3 + 400, "eval_count": 30}
        return qwen_step(post=post)
    rows = run_cases(["Q0", "Q1", "QP"], [(3, 6040)], name, DEV_RANGE, scripted)
    small = run_cases(["Q1"], [(3, 6040)], name + "_ctx", DEV_RANGE, lambda: qwen_step({**QWEN, "num_ctx": 5000}, post=lambda body: {}))
    print(json.dumps({"rows": [{k: r[k] for k in ("arm", "end", "turns", "cells", "cell_errors", "malformed_tool_calls", "code_in_text_replies", "notes_sha256", "prompt_tokens_max")} for r in rows],
                      "context_stop": [{k: r[k] for k in ("arm", "end", "turns")} for r in small]}))


def frozen_protocol():
    if not PROTOCOL.exists() or json.loads(PROTOCOL.read_text()).get("status") != "FROZEN":
        sys.exit("the AG014 protocol is not frozen: the protected evaluation is not run")
    p = json.loads(PROTOCOL.read_text())
    bad = [f for f, h in p["frozen_files"].items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if bad:
        sys.exit(f"changed since the freeze: {bad}")
    return p


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "briefing":
        srv = D.Server(OUT / "briefing_server.jsonl", DEV_RANGE)
        try:
            srv.call("reset", family=D.FAMILY, size=3, seed=6040)
            actions = srv.call("available_actions")["actions"]
        finally:
            srv.close()
        for arm in ("Q0", "Q1", "QP"):
            set_arm(arm)
            print(f"===== {arm} =====\n{D.briefing(actions)}\n")
    elif cmd == "dryrun" and a:
        dryrun(a[0])
    elif cmd == "feasibility" and a:
        QWEN["think"] = kw.get("think", "1") == "1"
        QWEN["num_ctx"] = int(kw.get("num_ctx", QWEN["num_ctx"]))
        QWEN["interface_doc"] = kw.get("doc", "1") == "1"
        cases = [tuple(int(v) for v in c.split(":")) for c in kw["cases"].split(",")] if "cases" in kw else DEV_CASES
        if any(not 6040 <= s <= 6049 for _, s in cases):
            sys.exit("feasibility checks use development seeds 6040-6049 only")
        run_cases(kw.get("arms", "Q0").split(","), cases, a[0], DEV_RANGE)
    elif cmd == "gate":
        gate()
    elif cmd == "evaluate":
        p = frozen_protocol()
        QWEN.update(p["qwen"])
        if (OUT / "evaluation" / "rows.jsonl").exists():
            sys.exit("AG014 has been run: it is not repeated")
        for part in p["evaluation"]:
            run_cases(part["arms"], [tuple(c) for c in part["cases"]], "evaluation", part["ranges"])
    else:
        sys.exit(__doc__)
