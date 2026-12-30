#!/usr/bin/env python3
"""AG001 autonomous coding agent: Claude develops a generalized rearrangement program against the black-box simulator.

  uv run python ag001_coder.py synthesize <run_dir> [mode=autonomous|oneshot] [policy=b2|scripted] [max_cost_usd=5]

There is no fixed generate / test / repair sequence. Claude is given the public task description, the documented
simulator client and a budget, and decides for itself what to look at, what to probe, which tests to write, when to
revise and when to stop. Its tools:

  run_python(code)                 a persistent Python session in the sandbox, with `sim` attached to the DEVELOPMENT server
  save_program(code)               store a version of the program (checked statically, never executed on the host)
  test_program(scenarios)          score the saved program on development scenarios exactly as a frozen program is scored
  finish(summary)                  stop

mode=oneshot (baseline): the same description, no tools, one reply containing the program.

Boundaries enforced by the harness, not by the prompt: generated code and experiments run only in the bubblewrap
sandbox (no network, no host files, no credentials); the only way out is the simulator client; the simulator server
holds only development scenarios (the held-out list is never loaded into it); limits on estimated cost, turns,
simulator skill executions and wall time end the run with whatever program was last saved. The Anthropic SDK reads
credentials from the environment; this file never touches them."""
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_blackbox as B  # noqa: E402
from robot_agent.coding_agent import PRICES, estimate_cost  # noqa: E402

DEFAULTS = {"model": "claude-opus-5-5", "effort": "high", "max_tokens": 64000, "max_cost_usd": 5.0, "max_turns": 80, "max_skill_executions": 400, "max_wall_s": 3 * 3600,
            "max_test_scenarios_per_call": 6, "request_timeout_s": 600.0, "max_cell_s": 900.0}

TASK = """\
You are developing a reusable planning program for a tabletop robot. A fixed robot arm rearranges 4 or 5 small objects
on a counter: every object has a goal pose, and goals are often occupied by other objects (swaps, cycles, chains,
crowding), so objects must sometimes be put down somewhere temporary first. The robot has ONE skill:

    pick_place(object, target)      target is "goal" or {"x": float, "y": float} (optionally "yaw")

The skill is a learned policy with safety monitors. It can be REFUSED before it starts (the system's own feasibility
check: the gripper or the object would come too close to another object, the carry is too short, or the arm cannot
reach), it can FAIL (the object ends somewhere else than intended, or is not grasped), and a safety monitor can STOP the
episode. Placements land a few millimetres from where they were commanded. Each episode has a budget of moves and steps.

Deliverable: Python source defining

    class RearrangementApproach:
        def reset(self, task): ...                  # called once per episode with the first observation
        def act(self, observation, last_result):    # called before every action
            return {"object": name, "target": "goal" or {"x": .., "y": ..}}     # or {"stop": True, "reason": "..."}

`last_result` is None at first, then {"status", "reason", "steps", "action"} of your previous action, with status one of
completed | failed | refused | invalid. The program must work for scenes it has never seen: other object counts, names,
sizes, layouts and goal patterns. It is scored with NO simulator access and no further help: it only sees observations
and results, and every action it returns is checked and executed by the system. It may import only: {imports}.

An observation is a dict:
  objects    {name: {"x", "y", "yaw", "radius", "quarter_turn_symmetric"}}      metres and radians, counter frame
  goals      {name: {"x", "y", "yaw", "xy_tolerance", "yaw_tolerance"}}
  satisfied  {name: bool}        done / success     workspace {"x": [lo, hi], "y": [lo, hi], "min_carry_distance"}
  moves_left, steps_left

During development you have a black-box simulator client `sim` inside run_python (development scenarios only):
  sim.scenarios()                      -> {"scenarios": [ids], ...}
  sim.reset(scenario)                  -> observation
  sim.observe()                        -> observation
  sim.check_skill(object, target)      -> {"feasible": bool, "reason": str or None}   the system's check, current scene only
  sim.execute_skill(object, target)    -> {"status", "reason", "steps", "observation"}  (really runs the robot skill: about 8 s)
  sim.feedback()                       -> the last execute_skill result
You cannot see how the simulator or the feasibility check is implemented. Find out what you need by experiment: what
makes a move refused, how much room the gripper needs, which temporary spots work, what happens after a failure.
`check_skill` is free; `execute_skill` is slow and counted against a budget of {max_skill_executions} executions. A reset
takes several seconds too. One run_python call may run for up to {max_cell_s} seconds; if it runs longer the session is
ended and its variables are lost.

Work however you judge best. Save versions of your program with save_program as you go (you may be stopped at any time;
the last saved version is what is kept), score them with test_program, write whatever probing or regression tests you
find useful, and call finish when further work is unlikely to help. Budget: about ${max_cost_usd:.2f} of model usage."""

TOOLS = [
    {"name": "run_python", "description": "Run Python in your persistent sandbox session (state is kept between calls). `sim` is the black-box simulator client. Returns stdout and any error.",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"], "additionalProperties": False}},
    {"name": "save_program", "description": "Save a version of the program (complete source defining RearrangementApproach). Returns the version number or the reasons it was rejected.",
     "input_schema": {"type": "object", "properties": {"code": {"type": "string"}, "note": {"type": "string"}}, "required": ["code"], "additionalProperties": False}},
    {"name": "test_program", "description": "Score the last saved program on development scenarios, exactly as a frozen program is scored (no simulator access for the program). Slow: each scenario runs real robot skills.",
     "input_schema": {"type": "object", "properties": {"scenarios": {"type": "array", "items": {"type": "string"}}}, "required": ["scenarios"], "additionalProperties": False}},
    {"name": "finish", "description": "Stop. The last saved program is the result.", "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"], "additionalProperties": False}},
]


def claude_step(cfg):
    """model_step(system, messages, tools) -> response, on the Messages API. Prompt caching on the growing prefix."""
    import anthropic
    client = anthropic.Anthropic(timeout=cfg["request_timeout_s"], max_retries=2)

    def step(system, messages, tools):
        kw = {"tools": tools} if tools else {}
        with client.messages.stream(model=cfg["model"], max_tokens=cfg["max_tokens"], system=system, messages=messages, thinking={"type": "adaptive"},
                                    output_config={"effort": cfg["effort"]}, cache_control={"type": "ephemeral"}, **kw) as stream:       # streamed: long replies would time out otherwise
            return stream.get_final_message()
    return step


def _usage(r):
    return {k: int(getattr(r.usage, k, 0) or 0) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}


def _extract_program(text):
    """One-shot mode: the program is the last fenced python block of the reply (or the whole reply)."""
    parts = text.split("```")
    blocks = [p[6:] if p.startswith("python") else p for p in parts[1::2]]
    return (blocks[-1] if blocks else text).strip() + "\n"


class Synthesis:
    def __init__(self, run_dir, server, model_step=None, **cfg):
        self.cfg = {**DEFAULTS, **cfg}
        self.dir = Path(run_dir)
        (self.dir / "programs").mkdir(parents=True, exist_ok=True)
        self.server, self.step = server, model_step or claude_step(self.cfg)
        self.session = None
        self.versions, self.cost, self.turns, self.t0 = [], 0.0, 0, time.time()
        self.usage_total = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        self.log = open(self.dir / "transcript.jsonl", "a")
        self.tests = open(self.dir / "dev_tests.jsonl", "a")
        self.counts = {"run_python": 0, "save_program": 0, "test_program": 0, "saved_rejected": 0}

    def _record(self, **kw):
        self.log.write(json.dumps({"t": round(time.time() - self.t0, 1), **kw}, default=str) + "\n")
        self.log.flush()

    def system(self):
        return (TASK.replace("{imports}", ", ".join(B.ALLOWED_IMPORTS)).replace("{max_skill_executions}", str(self.cfg["max_skill_executions"]))
                .replace("{max_cost_usd:.2f}", f"{self.cfg['max_cost_usd']:.2f}").replace("{max_cell_s}", str(int(self.cfg["max_cell_s"]))))

    def over_budget(self):
        if self.cost >= self.cfg["max_cost_usd"]:
            return "cost limit"
        if self.turns >= self.cfg["max_turns"]:
            return "turn limit"
        if self.server.skill_executions >= self.cfg["max_skill_executions"]:
            return "simulator execution limit"
        if time.time() - self.t0 >= self.cfg["max_wall_s"]:
            return "wall-time limit"
        return None

    # ---- tools
    def tool(self, name, args):
        self.counts[name] = self.counts.get(name, 0) + 1
        if name == "run_python":
            if self.session is None:
                left = self.cfg["max_skill_executions"] * 50
                self.session = B.ProgramSession(sim=self.server, max_sim_calls=left, limits={"cell_timeout_s": self.cfg["max_cell_s"], "cpu_s": 3600})   # experiments run real skills: seconds each
            if self.server.skill_executions >= self.cfg["max_skill_executions"]:
                return "The simulator execution budget is used up. check_skill and observe still work; execute_skill will not be forwarded.", True
            try:
                r = self.session.run(str(args.get("code", "")))
            except B.SandboxError as e:
                self.session = None
                return f"The sandbox session ended ({e}); a new one starts on the next call and earlier variables are gone.", True
            out = (r["stdout"] or "") + (("\n" + r["error"]) if r["error"] else "")
            return out[-8000:] or "(no output)", bool(r["error"])
        if name == "save_program":
            code = str(args.get("code", ""))
            bad = B.static_check(code)
            if bad:
                self.counts["saved_rejected"] += 1
                return "Not saved:\n" + "\n".join(bad[:10]), True
            v = len(self.versions) + 1
            (self.dir / "programs" / f"v{v}.py").write_text(code)
            self.versions.append({"version": v, "sha256": hashlib.sha256(code.encode()).hexdigest(), "note": str(args.get("note", ""))[:200], "at_s": round(time.time() - self.t0, 1), "turn": self.turns, "tests": []})
            return f"Saved as version {v}.", False
        if name == "test_program":
            if not self.versions:
                return "No program has been saved yet.", True
            known = self.server.call("scenarios")["scenarios"]
            ids = [s for s in args.get("scenarios") or [] if s in known][: self.cfg["max_test_scenarios_per_call"]]
            if not ids:
                return f"Give development scenario ids (at most {self.cfg['max_test_scenarios_per_call']} per call): {known}", True
            ver = self.versions[-1]
            code = (self.dir / "programs" / f"v{ver['version']}.py").read_text()
            rows = []
            for s in ids:
                if self.server.skill_executions >= self.cfg["max_skill_executions"]:
                    rows.append({"scenario": s, "skipped": "simulator execution budget used up"})
                    continue
                r = B.run_episode(self.server, code, s)
                row = {"scenario": s, "success": r["success"], "end": r["end"], "moves": r.get("moves"), "refusals": r.get("refusals"), "failed_skills": r.get("failed_skills"), "program_error": r.get("program_error") and r["program_error"][-500:],
                       "last_decisions": [{"action": d["action"], "status": d["status"], "reason": d["reason"]} for d in r["decisions"][-4:]]}
                rows.append(row)
                rec = {"origin": "agent test_program", "scenario": s, "program_version": ver["version"], "success": r["success"], "failure_class": None if r["success"] else r["end"], "moves": r.get("moves"), "refusals": r.get("refusals")}
                ver["tests"].append(rec)
                self.tests.write(json.dumps(rec) + "\n")
                self.tests.flush()
            return json.dumps(rows), False
        return f"unknown tool {name}", True

    # ---- runs
    def autonomous(self):
        messages = [{"role": "user", "content": "Begin. The development scenario ids are available from sim.scenarios()."}]
        end = None
        while end is None:
            end = self.over_budget()
            if end:
                break
            r = self.step(self.system(), messages, TOOLS)
            self.turns += 1
            u = _usage(r)
            for k in u:
                self.usage_total[k] += u[k]
            c = estimate_cost(self.cfg["model"], u)
            self.cost += c or 0.0
            calls = [b for b in r.content if b.type == "tool_use"]
            self._record(kind="assistant", turn=self.turns, stop_reason=r.stop_reason, usage=u, cost_usd=c, text=[b.text for b in r.content if b.type == "text"], tool_calls=[{"name": b.name, "input": b.input} for b in calls])
            if r.stop_reason in ("refusal", "max_tokens") and not calls:
                end = f"model stopped: {r.stop_reason}"
                break
            messages.append({"role": "assistant", "content": r.content})
            if not calls:
                end = "the model ended its turn without finishing"
                break
            results = []
            for b in calls:
                if b.name == "finish":
                    end = "finished by the agent"
                    self._record(kind="finish", summary=str((b.input or {}).get("summary", ""))[:2000])
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": "Stopped."})
                    continue
                t0 = time.time()
                try:
                    text, is_err = self.tool(b.name, b.input if isinstance(b.input, dict) else {})
                except Exception as e:  # a harness fault is reported to the agent as a failed tool call, never swallowed silently
                    text, is_err = f"tool failed: {type(e).__name__}: {e}"[:400], True
                self._record(kind="tool", name=b.name, seconds=round(time.time() - t0, 2), is_error=is_err, result=text[:3000], skill_executions=self.server.skill_executions)
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": text, **({"is_error": True} if is_err else {})})
            messages.append({"role": "user", "content": results})
        return self._close("autonomous", end)

    def oneshot(self):
        r = self.step(self.system() + "\n\nYou have no tools and no simulator in this run. Reply with the complete program in one ```python block.", [{"role": "user", "content": "Write the program."}], None)
        self.turns = 1
        u = _usage(r)
        self.usage_total = u
        self.cost = estimate_cost(self.cfg["model"], u) or 0.0
        text = "".join(b.text for b in r.content if b.type == "text")
        self._record(kind="assistant", turn=1, stop_reason=r.stop_reason, usage=u, cost_usd=self.cost, text=[text])
        if r.stop_reason in ("max_tokens", "refusal"):
            return self._close("oneshot", f"no program: the reply stopped with {r.stop_reason}")
        msg, bad = self.tool("save_program", {"code": _extract_program(text), "note": "one-shot"})
        return self._close("oneshot", "one reply" if not bad else "one reply, rejected by the static check: " + msg[:300])

    def _close(self, mode, end):
        if self.session is not None:
            self.session.close()
        final = self.versions[-1] if self.versions else None
        out = {"mode": mode, "end": end, "model": self.cfg["model"], "effort": self.cfg["effort"], "turns": self.turns, "usage": self.usage_total,
               "estimated_cost_usd": round(self.cost, 4), "cost_is": "estimate from token usage and list prices; not a billed amount", "price_table": PRICES.get(self.cfg["model"]),
               "wall_s": round(time.time() - self.t0, 1), "skill_executions": self.server.skill_executions, "simulator_calls": self.server.calls, "tool_calls": self.counts,
               "versions": self.versions, "final_program": None if final is None else f"programs/v{final['version']}.py", "final_sha256": None if final is None else final["sha256"], "limits": self.cfg}
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        self.log.close()
        self.tests.close()
        return out


def fake_response(*blocks, usage=(2000, 500), stop_reason=None):
    """A response-shaped object for tests and dry runs. blocks: ("text", str) or ("tool", name, input)."""
    content = [SimpleNamespace(type="text", text=b[1]) if b[0] == "text" else SimpleNamespace(type="tool_use", name=b[1], input=b[2], id=f"toolu_{i}") for i, b in enumerate(blocks)]
    return SimpleNamespace(content=content, stop_reason=stop_reason or ("tool_use" if any(b[0] == "tool" for b in blocks) else "end_turn"), usage=SimpleNamespace(input_tokens=usage[0], output_tokens=usage[1]))


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd != "synthesize":
        sys.exit(__doc__)
    try:
        import anthropic
        anthropic.Anthropic()
    except Exception as e:
        sys.exit(f"Claude is not available on this machine ({type(e).__name__}). Install the SDK (uv sync --extra claude) and configure credentials "
                 "(ANTHROPIC_API_KEY or `ant auth login`); nothing was run.")
    mode, policy = kw.pop("mode", "autonomous"), kw.pop("policy", "b2")
    cfg = {k: (float(v) if k.startswith("max_cost") else int(v) if v.isdigit() else v) for k, v in kw.items()}
    server = B.SimServer(B.V2 / "dev.json", str(Path(a[0]) / "server.jsonl"), policy)
    try:
        s = Synthesis(a[0], server, **cfg)
        print(json.dumps({k: v for k, v in (s.autonomous() if mode == "autonomous" else s.oneshot()).items() if k not in ("versions", "limits")}, indent=1))
    finally:
        server.close()
