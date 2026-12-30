#!/usr/bin/env python3
"""AG012, arm D1: AMP-inspired direct frontier-model execution on block storage (exploratory; NOT a reproduction of AMP1).

One conversation and one sandboxed Python interpreter per episode; both are discarded at its end. Inside the
interpreter the model has `sim.observe()` and `sim.execute_skill(skill, {"objects": [...], "params": [...]})` for the
ONE scene of the episode. It may loop, define helpers and run many skills in one call. Every skill request goes through
the same shape check as an acquired program's action and counts as a decision; the physical observation, skills, step
budget and decision limit are those of the frozen programs (ag006_coder.TASK: 3000 steps, 12 x (blocks + 2) decisions).
Success is the benchmark's `goal_met`, which is part of the observation the programs also receive.

  uv run python ag012_direct.py briefing                    the frozen briefing text (needs the skill server once)
  uv run python ag012_direct.py provider <name>             zero API: the frozen provider on the pilot configurations under this runtime
  uv run python ag012_direct.py dryrun <name>               zero API: scripted model on DEVELOPMENT seeds through the whole path
  uv run python ag012_direct.py pilot                       PAID: the ten pilot episodes in the frozen order; refuses unless the protocol is frozen
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_blackbox as B  # noqa: E402
import ag001_coder as C1  # noqa: E402
import ag004_agent as G4  # noqa: E402
import ag005_coder as C5  # noqa: E402
import ag006_agent as G6  # noqa: E402
import ag006_budget  # noqa: E402
import ag006_coder as C6  # noqa: E402
import ag012_runtime as RT  # noqa: E402
from robot_agent.coding_agent import PRICES, estimate_cost, worst_case_cost  # noqa: E402
from robot_agent.deadlines import Deadline  # noqa: E402

EXPERIMENT, FAMILY, PROTOCOL, OUT = "AG012", "clutter", ROOT / "docs/agent_ag012/protocol.json", ROOT / "traces/ag012"
PILOT_RANGE, DEV_RANGE = "7300-7304", "6000-6003"                        # reserve seeds fixed in the protocol; development seeds for the dry run
ORDER = [(n, s) for s in range(7300, 7305) for n in (3, 7)]               # frozen episode order: sizes alternate, so a budget stop leaves both sizes represented
PROVIDER = {"name": "cap_e0d024e6917c", "path": "traces/ag011q/stream/registry/cap_e0d024e6917c.py", "sha256": "e0d024e6917c456e515867bc484ab0c7b274ac035c993bce778f7a47f523efc8"}
LIMITS = {"model": "claude-opus-5-5", "effort": "medium", "max_tokens": 8000, "request_timeout_s": 300.0, "max_turns": 12, "episode_cap_usd": 0.60, "aggregate_cap_usd": 6.0,
          "conversation_s": 900.0, "cell_s": 120.0, "op_timeout_s": RT.OP_TIMEOUT_S, "max_episode_steps": RT.MAX_EPISODE_STEPS, "decisions": "12 x (blocks + 2)", "result_chars": 6000}
TASK = """\
You control a robot directly, in one scene, now. The robot works in a 2D room, 5 wide and 3 high. A shelf is at the top
of the room. Thin rectangular blocks lie on the floor, and some lie inside the shelf. The robot has a circular base and
a retractable arm with a vacuum gripper. The task: every block completely inside the shelf.

The robot acts only through four parameterized SKILLS. Each skill runs to its end. Its status is "completed" whether or
not it achieved anything, or "failed" when the skill could not find a way to move (then nothing happened). The only
evidence of what happened is the next observation.

{skills}

`objects` are object names from the observation. `params` must lie in the declared ranges; values outside are rejected
as invalid (status "invalid"; nothing moves; it still counts as a decision). The declared ranges are the skill
library's own; not every declared value need be useful.

An observation is a dict:
  objects    {name: {feature: value}}    "robot": x, y, theta, base_radius, arm_joint, arm_length, vacuum, gripper_height,
             gripper_width;  "blockN": x, y, theta, width, height, in_shelf (true when completely inside the shelf);
             "shelf": x1, y1, width1, height1 (the rectangle of the shelf's opening: lower-left corner and size)
  goal_met, steps_used, steps_left, done

How you act: the tool run_python runs Python in an interpreter that lives for this episode (variables, functions and
imports are kept between your calls). In it:
  sim.observe()                                                   -> observation
  sim.execute_skill(skill, {"objects": [...], "params": [...]})   -> {"status", "steps", "observation"}
One run_python call may contain loops, helper functions, conditions, several observations and several skills, and may
run for up to {cell_s} seconds. Printed output is returned to you (the last {result_chars} characters). You may import
only: {imports}. You cannot see how the simulator or the skills are implemented, there is no feasibility check, and
there is no other scene to practise on: every skill you execute acts on the real scene.

The episode ends when all blocks are stored, after {max_episode_steps} simulator steps, or after {decisions} skill
requests (invalid ones count). You also have at most {max_turns} replies and about ${episode_cap_usd:.2f} of model usage for this episode. Every tool result ends with what has been used. Call finish when the task is done or you
cannot make further progress."""
TOOLS = [{"name": "run_python", "description": "Run Python in this episode's interpreter (state is kept between calls). `sim` is the robot of this scene. Returns printed output and any error.",
          "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"], "additionalProperties": False}},
         {"name": "finish", "description": "End the episode.", "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"], "additionalProperties": False}}]


class Server(G6.Server):
    """The deadline-aware multi-family skill server, serving one range of seeds."""

    def __init__(self, log, ranges, op_timeout_s=LIMITS["op_timeout_s"]):
        import os
        import subprocess
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        self.err = open(str(log) + ".stderr", "a")
        self.proc = subprocess.Popen([G4.KINDER_PY, str(ROOT / "ag012_runtime.py"), "serve", str(log), ranges, f"op_timeout_s={op_timeout_s}"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env, cwd=str(ROOT))
        self.ready, self.calls, self.skill_executions = json.loads(self.proc.stdout.readline()), 0, 0


def briefing(actions):
    skills = "\n".join(f"  {a['skill']:<26} objects of types {a['object_types']}   params: {len(a['params']['low'])} number(s) in {a['params']['low']} .. {a['params']['high']}\n      {C6.SKILL_NOTES.get(a['skill'], '')}" for a in actions)
    t = TASK.replace("{skills}", skills).replace("{imports}", ", ".join(B.ALLOWED_IMPORTS)).replace("{episode_cap_usd:.2f}", f"{LIMITS['episode_cap_usd']:.2f}")
    for k in ("cell_s", "result_chars", "max_episode_steps", "decisions", "max_turns"):
        t = t.replace("{" + k + "}", str(int(LIMITS[k]) if isinstance(LIMITS[k], float) else LIMITS[k]))
    return t


class Episode:
    """What the interpreter's `sim` reaches: ONE scene. Skill requests are checked, counted and timed here; nothing else is forwarded."""

    def __init__(self, server, size, seed, deadline):
        self.server, self.size, self.seed, self.deadline = server, size, seed, deadline
        self.limit = RT.MAX_DECISIONS_FACTOR * (size + 2)
        self.obs = server.call("reset", family=FAMILY, size=size, seed=seed)
        self.error = self.obs.get("error")
        self.actions = [] if self.error else server.call("available_actions")["actions"]
        self.decisions = self.skills = self.invalid = self.failed = self.op_timeouts = 0
        self.operation_s, self.log, self.end, self.last = [], [], None, {"status": None}
        self._check()

    calls = property(lambda self: self.server.calls)

    def _check(self):
        if self.end is None and not self.error and self.obs.get("done"):
            self.end = "goal" if self.obs.get("goal_met") else "step budget"

    @property
    def over(self):
        return self.end is not None or bool(self.error)

    def used(self):
        return f"[skill requests {self.decisions} of {self.limit}; simulator steps {self.obs.get('steps_used')} of {LIMITS['max_episode_steps']}" + (f"; the episode has ended: {self.end}" if self.end else "") + "]"

    def call(self, cmd, **kw):
        if cmd == "observe":
            return self.obs if self.over else self.server.call("observe")
        if cmd == "feedback":
            return self.last
        if cmd != "execute_skill":
            return {"error": f"not available: you act in one scene ({cmd})"}
        if self.over:
            return {"status": "episode_over", "steps": 0, "reason": self.end, "observation": self.obs}
        if self.decisions >= self.limit:
            self.end = "decision limit"
            return {"status": "episode_over", "steps": 0, "reason": self.end, "observation": self.obs}
        t = kw.get("target") if isinstance(kw.get("target"), dict) else {}
        action = {"skill": kw.get("object"), "objects": t.get("objects"), "params": t.get("params")}
        self.decisions += 1
        bad = G6.check_skill_action(action, self.obs, self.actions)
        if bad:
            self.invalid += 1
            self.last = {"status": "invalid", "reason": bad, "steps": 0, "observation": self.obs}
            self.log.append({"action": action, "status": "invalid", "steps": 0})
            return self.last
        t0 = time.monotonic()
        r = self.server.call("execute_action", action=action, time_left_s=round(max(1.0, self.deadline.left()), 2))
        dt = round(time.monotonic() - t0, 3)
        if "error" in r:
            self.error = str(r["error"])[:200]
            return {"status": "episode_over", "steps": 0, "reason": "infrastructure error", "observation": self.obs}
        self.skills += 1
        self.failed += r.get("status") == "failed"
        self.op_timeouts += r.get("status") == "operation_timeout"
        self.operation_s.append(dt)
        self.obs = r["observation"]
        self.log.append({"action": action, "status": r.get("status"), "steps": r.get("steps"), "wall_s": dt})
        self._check()
        if self.end is None and self.decisions >= self.limit:
            self.end = "decision limit"
        self.last = {"status": r.get("status"), "steps": r.get("steps"), "observation": self.obs}
        return self.last


def run_direct(server, size, seed, model_step, out_dir, limits=LIMITS):
    """One D1 episode: a fresh conversation and a fresh interpreter. Returns its record; the transcript goes to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0, dl = time.monotonic(), Deadline(limits["conversation_s"])
    ep = Episode(server, size, seed, dl)
    rec = {"arm": "D1", "family": FAMILY, "size": size, "seed": seed, "success": False, "turns": 0, "estimated_cost_usd": 0.0, "model_s": 0.0, "tool_s": 0.0,
           "usage": {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}, "cells": 0, "cell_errors": 0}
    log = open(out_dir / f"transcript_{size}_{seed}.jsonl", "a")

    def note(**kw):
        log.write(json.dumps({"t": round(time.monotonic() - t0, 2), **kw}, default=str) + "\n")
        log.flush()
    if ep.error:
        end = "infrastructure error: " + ep.error
        session = None
    else:
        system, end = briefing(ep.actions), None
        session = B.ProgramSession(sim=ep, max_sim_calls=20 * ep.limit + 200, limits={"cell_timeout_s": limits["cell_s"], "cpu_s": 3600})
        messages = [{"role": "user", "content": f"Begin. This scene has {size} block(s) to store."}]
    while end is None:
        if ep.over:
            end = ep.end or "infrastructure error: " + str(ep.error)
            break
        if rec["turns"] >= limits["max_turns"]:
            end = "turn limit"
            break
        if dl.expired():
            end = "conversation deadline"
            break
        worst = worst_case_cost(limits["model"], len(system) + len(json.dumps(messages, default=str)), limits["max_tokens"]) or 0.0
        if rec["estimated_cost_usd"] + worst > limits["episode_cap_usd"]:           # checked BEFORE the call, with a pessimistic bound: the cap cannot be passed
            end = "cost cap"
            break
        t = time.monotonic()
        r = model_step(system, messages, TOOLS)
        dt = time.monotonic() - t
        rec["turns"] += 1
        rec["model_s"] += dt
        u = C1._usage(r)
        for k in u:
            rec["usage"][k] += u[k]
        c = estimate_cost(limits["model"], u) or 0.0
        rec["estimated_cost_usd"] += c
        calls = [b for b in r.content if b.type == "tool_use"]
        note(kind="assistant", turn=rec["turns"], stop_reason=r.stop_reason, usage=u, cost_usd=round(c, 5), model_s=round(dt, 2), text=[b.text for b in r.content if b.type == "text"], tool_calls=[{"name": b.name, "input": b.input} for b in calls])
        if not calls:
            end = f"model stopped: {r.stop_reason}" if r.stop_reason in ("refusal", "max_tokens") else "the model ended its turn without finishing"
            break
        messages.append({"role": "assistant", "content": r.content})
        results = []
        for b in calls:
            if b.name == "finish":
                end = end or "finished by the model"
                note(kind="finish", summary=str((b.input or {}).get("summary", ""))[:1500])
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": "Ended."})
                continue
            t = time.monotonic()
            is_err = False
            if b.name != "run_python":
                text, is_err = f"unknown tool {b.name}", True
            else:
                rec["cells"] += 1
                try:
                    out = session.run(str((b.input or {}).get("code", "")))
                    text, is_err = ((out["stdout"] or "") + (("\n" + out["error"]) if out["error"] else ""))[-limits["result_chars"]:] or "(no output)", bool(out["error"])
                except B.SandboxError as e:                                      # e.g. the cell ran past its time limit: the interpreter is gone, the scene is not
                    session = B.ProgramSession(sim=ep, max_sim_calls=20 * ep.limit + 200, limits={"cell_timeout_s": limits["cell_s"], "cpu_s": 3600})
                    text, is_err = f"The interpreter ended ({e}); a new one was started and earlier variables are gone. The scene is as you left it.", True
                rec["cell_errors"] += is_err
            text += f"\n{ep.used()[:-1]}; replies {rec['turns']} of {limits['max_turns']}; about ${rec['estimated_cost_usd']:.2f} of ${limits['episode_cap_usd']:.2f}]"
            dt = time.monotonic() - t
            rec["tool_s"] += dt
            note(kind="tool", name=b.name, seconds=round(dt, 2), is_error=is_err, result=text[-3000:], skills=ep.skills, decisions=ep.decisions)
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": text, **({"is_error": True} if is_err else {})})
        messages.append({"role": "user", "content": results})
    if session is not None:
        session.close()
    # an episode the model left unfinished is settled by the benchmark's own flag, read from the last observation
    rec.update(success=bool(not ep.error and ep.obs.get("goal_met")), end=end, decisions=ep.decisions, decision_limit=ep.limit, skills=ep.skills, invalid_actions=ep.invalid, failed_skills=ep.failed,
               operation_timeouts=ep.op_timeouts, simulator_steps=None if ep.error else ep.obs.get("steps_used"), physical_s=round(sum(ep.operation_s), 2), operation_s_max=max(ep.operation_s, default=0.0),
               blocks_in_shelf=None if ep.error else sum(1 for v in ep.obs["objects"].values() if v.get("in_shelf")), wall_s=round(time.monotonic() - t0, 2), skill_log=ep.log,
               estimated_cost_usd=round(rec["estimated_cost_usd"], 5), model_s=round(rec["model_s"], 2), tool_s=round(rec["tool_s"], 2))
    note(kind="end", **{k: v for k, v in rec.items() if k != "skill_log"})
    log.close()
    return rec


def run_series(server, cases, model_step, out_dir, ledger, limits=LIMITS, budget=None):
    """Episodes in the given order, each authorized against the experiment's ceiling BEFORE it starts and booked after
    it. Episodes the budget refuses are listed as not executed; they are not failures of the arm."""
    rows, out_dir = [], Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "rows.jsonl", "a") as f:
        for size, seed in cases:
            try:
                ag006_budget.authorize(EXPERIMENT, limits["episode_cap_usd"], ledger=ledger, **({"budget": budget} if budget else {}))
            except SystemExit as e:
                r = {"arm": "D1", "family": FAMILY, "size": size, "seed": seed, "executed": False, "not_executed_because": str(e)}
            else:
                r = {**run_direct(server, size, seed, model_step, out_dir, limits), "executed": True}
                C5.record_cost(ledger, f"{EXPERIMENT} direct execution ({FAMILY} {size}, seed {seed})", r["estimated_cost_usd"], out_dir, {"usage": r["usage"], "turns": r["turns"], "end": r["end"]})
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(size, seed, r.get("success"), r.get("end") or r.get("not_executed_because"), "turns", r.get("turns"), "skills", r.get("skills"), "cost", r.get("estimated_cost_usd"), flush=True)
    return rows


def provider_rows(name):
    """Zero API: the frozen provider on the pilot configurations under THIS runtime (deadline-aware server and runner)."""
    import vabar002_coder as VC
    code = (ROOT / PROVIDER["path"]).read_text()
    if hashlib.sha256(code.encode()).hexdigest() != PROVIDER["sha256"]:
        sys.exit("the provider file does not match its frozen hash")
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    srv = Server(d / "server.jsonl", PILOT_RANGE)
    try:
        rows = RT.run_suite(srv, lambda: VC.Loaded(code), G6.check_skill_action, FAMILY, ORDER, Deadline(3600), 3600, RT.EPISODE_S)
    finally:
        srv.close()
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in rows:
        print(r["size"], r["seed"], r["success"], r["end"], "skills", r.get("skills"), "wall", r.get("wall_s"))


DRY_CELLS = ["""o = sim.observe()
blocks = [k for k, v in o["objects"].items() if k.startswith("block") and not v["in_shelf"]]
print(sorted(o["objects"]), len(blocks), o["steps_used"], o["goal_met"])
def attempt(b, pick, place):
    a = sim.execute_skill("pick_block_not_on_shelf", {"objects": ["robot", b, "shelf"], "params": pick})
    c = sim.execute_skill("place_block_on_shelf", {"objects": ["robot", b, "shelf"], "params": place})
    return a["status"], c["status"], c["observation"]["objects"][b]["in_shelf"]
log = [attempt(b, [0.5, 0.25], [0.1 + 0.2 * i, 0.5]) for i, b in enumerate(blocks[:2])]
print(log)""",
             """bad = sim.execute_skill("pick_block_not_on_shelf", {"objects": ["robot", blocks[0], "shelf"], "params": [7.0, 0.25]})
print(len(log), bad["status"], sim.observe()["steps_used"])
try:
    print(sim.reset("clutter3_7300"))
except Exception as e:
    print("reset refused:", type(e).__name__, e)"""]


def dryrun(name):
    """Zero API: a scripted model through the whole paid path (real server, real sandbox, guard, ledger) on DEVELOPMENT seeds,
    with a private ledger and budget so the campaign's are not touched."""
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    ledger, budget = d / "ledger.json", d / "budget.json"
    budget.write_text(json.dumps({"campaign_cap_usd": 75.0, "ceilings_usd": {EXPERIMENT: 0.70}}))

    def model():
        i = {"n": 0}

        def step(system, messages, tools):
            i["n"] += 1
            k = (i["n"] - 1) % 3
            return C1.fake_response(("tool", "finish", {"summary": "dry run"}) if k == 2 else ("tool", "run_python", {"code": DRY_CELLS[k]}), usage=(3000, 800))
        return step
    srv = Server(d / "server.jsonl", DEV_RANGE)
    try:
        rows = run_series(srv, [(3, 6000), (7, 6001), (3, 6002)], model(), d, str(ledger), budget=str(budget))     # the third is refused by the private ceiling
    finally:
        srv.close()
    print(json.dumps({"executed": [r["executed"] for r in rows], "ledger_total": json.loads(ledger.read_text())["total_estimated_usd"]}))


def frozen_protocol():
    p = json.loads(PROTOCOL.read_text()) if PROTOCOL.exists() else {}
    if not str(p.get("status", "")).startswith("FROZEN"):
        sys.exit("the AG012 protocol is not frozen")
    bad = [f for f, h in p["files_sha256"].items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    if bad:
        sys.exit(f"changed since the freeze: {bad}")
    if p["limits"] != LIMITS or p["episode_order"] != [list(x) for x in ORDER] or p["provider"] != PROVIDER:
        sys.exit("the code does not match the frozen protocol")
    return p


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["briefing"]:
        s = Server(OUT / "briefing_server.jsonl", DEV_RANGE)
        try:
            s.call("reset", family=FAMILY, size=3, seed=6000)
            print(briefing(s.call("available_actions")["actions"]))
        finally:
            s.close()
    elif len(a) == 2 and a[0] == "provider":
        provider_rows(a[1])
    elif len(a) == 2 and a[0] == "dryrun":
        dryrun(a[1])
    elif a == ["pilot"]:
        frozen_protocol()
        if (OUT / "pilot" / "rows.jsonl").exists():
            sys.exit("the pilot has been run: it is not repeated")
        srv = Server(OUT / "pilot" / "server.jsonl", PILOT_RANGE)
        try:
            run_series(srv, ORDER, C1.claude_step(LIMITS), OUT / "pilot", str(ROOT / "traces/campaign/ledger.json"))
        finally:
            srv.close()
    else:
        sys.exit(__doc__)
