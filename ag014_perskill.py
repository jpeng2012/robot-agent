#!/usr/bin/env python3
"""AG014, per-skill alternative (prepared after the interpreter gate failed; NOT run with a model): the same operational
memory conditions through the local agent's existing per-skill loop (ag006_agent.episode, imported unchanged). Qwen
calls one typed tool per step: observe_scene, execute_skill or finish. No interpreter, no planner, no registry, no
capability request: those tools are not offered.

  P0  generic task and skill documentation plus the generic interface reminder; no notes
  P1  the same plus the frozen AG013 notes (hash verified)
  PP  the same plus the frozen placebo (docs/agent_ag014/placebo.txt): the notes' token length and bullet formatting,
      restating only what the documentation above it already says

  uv run python ag014_perskill.py briefing                 the three system texts (needs the skill server once)
  uv run python ag014_perskill.py placebo                  build the placebo to the notes' token length (uses the local tokenizer; refuses if it exists)
  uv run python ag014_perskill.py dryrun <name>            scripted model through the whole path on development seeds
  uv run python ag014_perskill.py feasibility              the one bounded feasibility check (P0, development seeds); refuses unless frozen
There is no command for P1, PP or a protected evaluation."""
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag006_agent as G6  # noqa: E402
import ag006_coder as C6  # noqa: E402
import ag012_direct as D  # noqa: E402
from robot_agent.llm import AssistantTurn, ToolCall  # noqa: E402

OUT, NOTES_DIR, PLACEBO = ROOT / "traces/ag014/perskill", ROOT / "docs/agent_ag013/memory", ROOT / "docs/agent_ag014/placebo.txt"
FAMILY, DEV_RANGE, TOOLS_OFFERED = "clutter", "6047-6049", ("observe_scene", "execute_skill", "finish")
QWEN = {"model": "qwen3:8b", "url": "http://localhost:11434/api/chat", "num_ctx": 32768, "num_predict": 2048, "temperature": 0.0, "seed": 0, "think": False, "keep_alive": "10m", "request_timeout_s": 300.0}
DECISIONS_FACTOR = 12                                                     # the physical decision limit of AG012: 12 x (blocks + 2) skill requests; here it bounds all tool calls
SYSTEM = """\
You control a robot directly, in one scene, by calling tools. The robot works in a 2D room, 5 wide and 3 high. A shelf
is at the top of the room. Thin rectangular blocks lie on the floor, and some lie inside the shelf. The robot has a
circular base and a retractable arm with a vacuum gripper. The task: every block completely inside the shelf.

The robot acts only through four parameterized SKILLS, one execute_skill call each. Each skill runs to its end. Its
status is "completed" whether or not it achieved anything, or "failed" when the skill could not find a way to move (then
nothing happened). The only evidence of what happened is the scene returned with the result.

{skills}

`params` must lie in the declared ranges; values outside are rejected as invalid (nothing moves; it still counts as a
call). The declared ranges are the skill library's own; not every declared value need be useful.

The scene lists, for each object, its x, y, theta, width and height; for a block also in_shelf (true when completely
inside the shelf); for the shelf also x1, y1, width1, height1 (the rectangle of the shelf's opening: lower-left corner
and size). observe_scene returns the current scene. Call finish when every block is stored; it is checked.

The episode ends when all blocks are stored, after {steps} simulator steps, or after {calls} tool calls.

INTERFACE REMINDERS. In `objects` give object NAMES: the names in the scene, such as "robot", "block0" and "shelf".
Type names such as "crv_robot" are not object names. A call that is not accepted returns a status and an error: read
the error before calling again."""
NOTES_BLOCK = """

NOTES. Before this scene another agent practised this task on other scenes with the same skills, acting through a
Python interpreter instead of single tool calls, and wrote the notes below. They are all that is carried over from
that practice. They cannot be changed now, and they may be incomplete or wrong.

{notes}"""
PLACEBO_BLOCK = """

REMINDERS. The text below repeats the documentation above in other words. It adds nothing new, comes from no practice
on this task and says nothing about which parameters work.

{text}"""


def frozen_notes():
    """The frozen AG013 notes and their hash; refuses if the text does not match its freeze record. (Not imported from
    ag013_memory: importing that module changes AG012's limits for the whole process.)"""
    notes, info = (NOTES_DIR / "notes_frozen.txt").read_text(), json.loads((NOTES_DIR / "notes_freeze.json").read_text())
    if hashlib.sha256(notes.encode()).hexdigest() != info["sha256"]:
        sys.exit("the notes do not match their frozen hash")
    return notes, info


def system_text(arm, actions, size):
    skills = "\n".join(f"  {a['skill']:<26} objects of types {a['object_types']}   params: {len(a['params']['low'])} number(s) in {a['params']['low']} .. {a['params']['high']}\n      {C6.SKILL_NOTES.get(a['skill'], '')}" for a in actions)
    base = SYSTEM.replace("{skills}", skills).replace("{steps}", str(D.LIMITS["max_episode_steps"])).replace("{calls}", str(DECISIONS_FACTOR * (size + 2)))
    if arm == "P0":
        return base, None
    if arm == "P1":
        notes, info = frozen_notes()                           # refuses if the notes do not match their frozen hash
        return base + NOTES_BLOCK.format(notes=notes), info["sha256"]
    if arm == "PP":
        if not PLACEBO.exists():
            sys.exit("the placebo has not been built")
        return base + PLACEBO_BLOCK.format(text=PLACEBO.read_text()), hashlib.sha256(PLACEBO.read_bytes()).hexdigest()
    sys.exit(f"unknown arm {arm}")


def placebo_lines(actions):
    """Bulleted restatements of the documentation only: sections and bullets like the notes, no experience."""
    out = ["DOCUMENTATION, RESTATED"]
    for a in actions:
        lo, hi = a["params"]["low"], a["params"]["high"]
        out += [f"- The skill {a['skill']} takes objects of types {', '.join(a['object_types'])}.", f"  - It has {len(lo)} parameters.",
                *[f"  - Parameter {i + 1} is declared from {l} to {h}." for i, (l, h) in enumerate(zip(lo, hi))], f"  - In the documentation's words: {C6.SKILL_NOTES.get(a['skill'], '')}."]
    out += ["", "STATUS VALUES, RESTATED", "- A skill reports completed whether or not it achieved anything.", "- A skill reports failed when it could not find a way to move; then nothing happened.",
            "- A value outside the declared range is rejected as invalid; nothing moves; it still counts as a call.", "- The scene returned with a result is the only evidence of what happened.",
            "", "SCENE FIELDS, RESTATED", "- Every object has x, y, theta, width and height.", "- A block also has in_shelf, true when the block is completely inside the shelf.",
            "- The shelf also has x1, y1, width1 and height1: the lower-left corner and the size of its opening.", "- The room is 5 wide and 3 high; the shelf is at the top.",
            "", "TASK, RESTATED", "- Every block has to end completely inside the shelf.", "- Call finish when every block is stored; it is checked.", "- Object names are the names in the scene."]
    return out


def count_tokens(text, post=None):
    """Prompt tokens of `text` as the local model's tokenizer counts them (one-token generation; no task content is produced)."""
    body = {"model": QWEN["model"], "messages": [{"role": "user", "content": text}], "stream": False, "think": False, "options": {"num_ctx": QWEN["num_ctx"], "num_predict": 1, "temperature": 0.0}}
    if post:
        return post(body)["prompt_eval_count"]
    req = urllib.request.Request(QWEN["url"], data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)["prompt_eval_count"]


def build_placebo(actions, count=count_tokens):
    """Repeat the restated documentation, with a running section number, until it has the notes' token count (within 1%)."""
    notes = frozen_notes()[0]
    target, base, lines, k = count(notes), placebo_lines(actions), [], 0
    while True:
        k += 1
        block = [f"{x} (copy {k})" if x and not x.startswith(("-", " ")) else x for x in base]
        for line in block + [""]:
            if count("\n".join(lines + [line])) > target:
                text = "\n".join(lines).rstrip() + "\n"
                return text, {"notes_tokens": target, "placebo_tokens": count(text), "notes_chars": len(notes), "placebo_chars": len(text), "copies_started": k}
            lines.append(line)


def gpu_mib():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.split()[0])
    except Exception:
        return None


def offered(name):
    """ag006_agent.episode dispatches on the tool's name whether or not the tool was offered. A call to a tool that
    was not offered (the planner, the registry, a capability request) is renamed, so the loop answers `unknown tool`."""
    return name if name in TOOLS_OFFERED else f"not_offered:{name}"


class NativeQwen:
    """ag006_agent's LLM interface over Ollama's native chat endpoint, with the context length set explicitly. The
    OpenAI-compatible endpoint the November runs used cannot set it, and a prompt longer than the server's default
    would be cut silently, which could remove the notes. A call that would not fit is not made."""

    def __init__(self, cfg=QWEN, post=None, deadline=None):
        self.cfg, self.calls, self.context_limit, self._post, self._last = cfg, [], False, post, (0, 0, 0)
        self.deadline, self.time_limit = deadline, False                  # absolute time.monotonic() after which no call is made

    def _http(self, body):
        req = urllib.request.Request(self.cfg["url"], data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.cfg["request_timeout_s"]) as r:
            return json.load(r)

    def step(self, system, messages, tools):
        wire = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "assistant":
                wire.append({"role": "assistant", "content": m["text"], "tool_calls": [{"function": {"name": tc.name, "arguments": tc.args if isinstance(tc.args, dict) else {}}} for tc in m["tool_calls"]]})
            elif m["role"] == "tool":
                wire.append({"role": "tool", "content": json.dumps(m["content"], separators=(",", ":"))})
            else:
                wire.append({"role": "user", "content": m["content"]})
        wtools = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in tools]
        chars = len(json.dumps(wire)) + len(json.dumps(wtools))
        prompt, out, seen = self._last
        expect = prompt + out + (chars - seen) / 2.5 if self.calls else chars / 2.5          # pessimistic: 2.5 characters per token for new text
        if self.time_limit or (self.deadline is not None and time.monotonic() > self.deadline):
            self.time_limit = True
            return AssistantTurn(text="", tool_calls=[], meta={"time_limit": True})
        if self.context_limit or expect + self.cfg["num_predict"] > self.cfg["num_ctx"]:
            self.context_limit = True
            return AssistantTurn(text="", tool_calls=[], meta={"context_limit": True})
        t = time.monotonic()
        r = (self._post or self._http)({"model": self.cfg["model"], "messages": wire, "tools": wtools, "stream": False, "think": self.cfg["think"], "keep_alive": self.cfg["keep_alive"],
                                        "options": {k: self.cfg[k] for k in ("num_ctx", "num_predict", "temperature", "seed")}})
        msg = r.get("message", {})
        raw = msg.get("tool_calls") or []
        self._last = (int(r.get("prompt_eval_count") or 0), int(r.get("eval_count") or 0), chars)
        self.calls.append({"prompt_tokens": self._last[0], "output_tokens": self._last[1], "thinking_chars": len(msg.get("thinking") or ""), "wall_s": round(time.monotonic() - t, 2), "done_reason": r.get("done_reason"),
                           "tool_calls": len(raw), "malformed_tool_calls": sum(not isinstance(c.get("function", {}).get("arguments"), dict) for c in raw), "gpu_mib": gpu_mib()})
        if self._last[0] >= self.cfg["num_ctx"] - 8:                     # the server cut the prompt after all: the reply is not used
            self.context_limit = True
            return AssistantTurn(text="", tool_calls=[], meta={"context_limit": True})
        return AssistantTurn(text=msg.get("content") or "", tool_calls=[ToolCall(id=f"call_{len(self.calls)}_{i}", name=offered(str(c.get("function", {}).get("name"))), args=c.get("function", {}).get("arguments")) for i, c in enumerate(raw)],
                             meta={"done_reason": r.get("done_reason")})


def run_episode(server, arm, size, seed, llm):
    """One episode through ag006_agent.episode with this arm's system text and only the three direct tools offered.
    The module's SYSTEM and tools_for are replaced for the call and restored after it; ag006_agent.py is not edited."""
    actions_probe = server.call("reset", family=FAMILY, size=size, seed=seed)
    if "error" in actions_probe:
        return {"arm": arm, "size": size, "seed": seed, "valid": False, "error": actions_probe["error"]}
    text, sha = system_text(arm, server.call("available_actions")["actions"], size)
    old = (G6.SYSTEM, G6.tools_for)
    G6.SYSTEM, G6.tools_for = text, lambda reg, actions, coding, request="v1": [t for t in old[1](reg, actions, coding, request) if t["name"] in TOOLS_OFFERED]
    try:
        r = G6.episode(server, llm, None, FAMILY, size, seed, coding=None, max_turns=DECISIONS_FACTOR * (size + 2))
    finally:
        G6.SYSTEM, G6.tools_for = old
    calls = getattr(llm, "calls", [])
    if getattr(llm, "context_limit", False):
        r["end"], r["end_class"] = "context limit", "limit"
    if getattr(llm, "time_limit", False):
        r["end"], r["end_class"] = "aggregate time limit", "limit"
    r.update(arm=arm, memory_sha256=sha, system_chars=len(text), prompt_tokens_max=max((c["prompt_tokens"] for c in calls), default=0), output_tokens=sum(c["output_tokens"] for c in calls),
             replies_without_tool_call=sum(1 for c in calls if not c["tool_calls"]), malformed_tool_calls=sum(c["malformed_tool_calls"] for c in calls), gpu_mib_max=max((c["gpu_mib"] or 0 for c in calls), default=None), model_calls=calls)
    return r


GATE = {"protocol": ROOT / "docs/agent_ag014/perskill_gate.json", "arm": "P0", "ranges": "6047-6049", "cases": [(n, s) for s in (6047, 6048, 6049) for n in (3, 7)], "max_s": 1800.0}


def loaded_context():
    """The context length the server reports for the loaded model (None if it does not say)."""
    try:
        with urllib.request.urlopen(QWEN["url"].replace("/api/chat", "/api/ps"), timeout=10) as r:
            return next((m.get("context_length") for m in json.load(r).get("models", []) if m.get("name") == QWEN["model"]), None)
    except Exception:
        return None


def feasibility():
    """The one bounded feasibility check: P0 on six development configurations, at most 30 minutes in all. An episode
    starts only while time is left; a model call after the limit is not made and ends the episode."""
    g = json.loads(GATE["protocol"].read_text()) if GATE["protocol"].exists() else {}
    if g.get("status") != "FROZEN":
        sys.exit("the per-skill feasibility check is not frozen: it is not run")
    bad = [f for f, h in g["frozen_files"].items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if bad:
        sys.exit(f"changed since the freeze: {bad}")
    d = OUT / "gate"
    if (d / "rows.jsonl").exists():
        sys.exit("the per-skill feasibility check has been run: it is not repeated")
    d.mkdir(parents=True, exist_ok=True)
    t0, srv = time.monotonic(), G6.Server(str(d / "server.jsonl"), GATE["ranges"])
    try:
        with open(d / "rows.jsonl", "a") as f:
            for size, seed in GATE["cases"]:
                used = time.monotonic() - t0
                if used >= GATE["max_s"]:
                    r = {"arm": GATE["arm"], "size": size, "seed": seed, "executed": False, "not_executed_because": f"{used:.0f} s used of {GATE['max_s']:.0f}"}
                else:
                    r = {**run_episode(srv, GATE["arm"], size, seed, NativeQwen(deadline=t0 + GATE["max_s"])), "executed": True, "server_context_length": loaded_context()}
                f.write(json.dumps(r, default=str) + "\n")
                f.flush()
                print(size, seed, r.get("success"), r.get("end") or r.get("not_executed_because"), "turns", r.get("turns"), "skills", r.get("skill_executions"), "invalid", r.get("invalid_calls"), "ctx", r.get("prompt_tokens_max"),
                      r.get("server_context_length"), "elapsed", round(time.monotonic() - t0), file=sys.__stderr__, flush=True)
    finally:
        srv.close()


def dryrun(name):
    """Scripted model on development seeds with the real skill server: observe, an invalid request, valid requests, a
    reply without a tool call, a refused finish; then a context stop. All three arms."""
    def scripted():
        n = {"i": 0}

        def post(body):
            n["i"] += 1
            call = lambda name, **a: {"message": {"content": "", "tool_calls": [{"function": {"name": name, "arguments": a}}]}, "prompt_eval_count": 800 + 300 * n["i"] + len(body["messages"][0]["content"]) // 3, "eval_count": 40}  # noqa: E731
            seq = [call("observe_scene"), call("execute_skill", skill="pick_block_not_on_shelf", objects=["crv_robot", "block1", "shelf"], params=[0.5, 0.5]),
                   call("execute_skill", skill="pick_block_not_on_shelf", objects=["robot", "block1", "shelf"], params=[0.5, 0.5]), {"message": {"content": "thinking aloud"}, "prompt_eval_count": 2000, "eval_count": 10},
                   call("run_planner"), call("finish", summary="done")]
            return seq[min(n["i"] - 1, len(seq) - 1)]
        return NativeQwen(post=post)
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    srv, rows = G6.Server(str(d / "server.jsonl"), DEV_RANGE), []
    try:
        for arm in ("P0", "P1", "PP"):
            rows.append(run_episode(srv, arm, 3, 6047, scripted()))
        rows.append(run_episode(srv, "P1", 3, 6048, NativeQwen({**QWEN, "num_ctx": 4000}, post=lambda b: {})))
    finally:
        srv.close()
    (d / "rows.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in rows))
    print(json.dumps([{k: r.get(k) for k in ("arm", "end", "turns", "skill_executions", "invalid_calls", "finish_rejected", "replies_without_tool_call", "prompt_tokens_max", "system_chars", "planner_calls")} |
                      {"tools": sorted({t for s in r.get("steps", []) for t in s["available_tools"]}), "selected": [s["selected_tool"] for s in r.get("steps", [])][:8]} for r in rows]), file=sys.__stderr__)


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd in ("briefing", "placebo"):
        OUT.mkdir(parents=True, exist_ok=True)
        srv = G6.Server(str(OUT / "briefing_server.jsonl"), DEV_RANGE)
        try:
            srv.call("reset", family=FAMILY, size=3, seed=6047)
            actions = srv.call("available_actions")["actions"]
        finally:
            srv.close()
        if cmd == "placebo":
            if PLACEBO.exists():
                sys.exit("the placebo exists: it is not rebuilt")
            text, info = build_placebo(actions)
            PLACEBO.write_text(text)
            (PLACEBO.parent / "placebo.json").write_text(json.dumps({**info, "sha256": hashlib.sha256(text.encode()).hexdigest(), "tokenizer": QWEN["model"], "built": time.strftime("%Y-%m-%d")}, indent=1) + "\n")
            print(json.dumps(info), file=sys.__stderr__)
        else:
            for arm in ("P0", "P1", "PP"):
                print(f"===== {arm} =====\n{system_text(arm, actions, 3)[0]}\n", file=sys.__stdout__)
    elif cmd == "feasibility":
        feasibility()
    elif cmd == "dryrun" and a:
        dryrun(a[0])
    else:
        sys.exit(__doc__)
