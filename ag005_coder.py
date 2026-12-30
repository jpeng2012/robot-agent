#!/usr/bin/env python3
"""AG005: Claude as a coding agent that writes a skill-level program for StickButton2D against a BLACK-BOX simulator.
Built on AG001's loop and sandbox (ag001_coder, ag001_blackbox) and AG002's corrections (ag002_coder): no new sandbox,
no new credential path. Nothing here knows how to solve the task; the hand-written reference of AG004 is never read.

  uv run --extra claude python ag005_coder.py synthesize <run_dir> [mode=autonomous|oneshot] [max_cost_usd=4] [request=<file.json>]
  uv run python ag005_coder.py validate <program.py> <out.jsonl>          a program on the fixed development validation suite

Access: the task description below, the skill signatures as the baseline declares them, and (autonomous mode only) the
simulator on DEVELOPMENT tasks through `sim`. No source, no hidden state, no held-out seed: the development server is
started with the development seed range only.

Selection (frozen in docs/agent_ag005/protocol.json): every saved version is scored by the frozen runner on the same
validation suite; a version with a program error or an invalid action on the suite is set behind every version without;
then most episodes completed; then fewer skill executions per episode; then the earlier version."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_blackbox as B  # noqa: E402
import ag001_coder as C1  # noqa: E402
import ag002_coder as C2  # noqa: E402
import ag004_agent as G4  # noqa: E402
import ag005_agent as G5  # noqa: E402

DEV_RANGE = "2000-2099"
DEV_COUNTS = (1, 3, 5, 10)
VALIDATION = [(b, s) for b in (3, 5, 10) for s in range(2070, 2100)]            # fixed development validation suite: 90 episodes
MIN_VALIDATION_SHARE = 0.6                                                      # below this a selected version is not registered
DEFAULTS = {"max_cost_usd": 4.0, "max_turns": 60, "max_skill_executions": 40000, "max_wall_s": 2 * 3600, "max_test_scenarios_per_call": 40, "max_cell_s": 300.0}

TASK = """\
You are writing a reusable program tool for a robot agent. The robot works in a 2D room, 3.5 wide and 2.5 high.
The lower half is floor; the upper half is a table that the robot's circular base cannot drive onto. The robot has a
retractable arm with a vacuum gripper. Buttons lie on the floor and on the table; a long stick lies in the room.
A button is pressed when the robot or a stick the robot holds touches it. The task: press every button.

The robot acts only through four parameterized SKILLS. Each skill runs to its end and reports "completed" whether or
not it achieved anything; the only evidence of what happened is the next observation.

{skills}

`objects` are object names from the observation. `params` must lie in the declared ranges; values outside are
rejected as invalid. The declared ranges are the skill library's own; not every declared value need be useful.

Deliverable: Python source defining

    class SkillApproach:
        def reset(self, task): ...                  # called once per episode with the first observation
        def act(self, observation, last_result):    # called before every skill
            return {"skill": name, "objects": [...], "params": [...]}        # or {"stop": True, "reason": "..."}

`last_result` is None at first, then {"status", "steps", "action"} of your previous skill ("status" is "completed",
"step_limit" or "invalid"). The program must work for scenes it has never seen: other numbers of buttons (1 to 10),
other layouts. It is scored with NO simulator access: it sees observations and results only, and every action it returns
is checked against the skill signatures and executed by the system. It may import only: {imports}. An episode ends when
all buttons are pressed, after 3000 simulator steps, or after 12 x (buttons + 2) decisions.

An observation is a dict:
  objects    {name: {feature: value}}      "robot": x, y, theta, base_radius, arm_joint, arm_length, vacuum, gripper_height,
                                           gripper_width; "stick": x, y, theta, width, height; "buttonN": x, y, radius, pressed
  goal_met, steps_used, steps_left, done
{access}"""

ACCESS_AUTO = """
During development you have a black-box simulator client `sim` inside run_python (development tasks only):
  sim.scenarios()                         -> {"scenarios": [task ids such as "b3_2000"], "skills": [...]}   bN = N buttons
  sim.reset(task_id)                      -> observation
  sim.observe()                           -> observation
  sim.execute_skill(skill, {"objects": [...], "params": [...]})   -> {"status", "steps", "observation"}
  sim.check_skill(...)                    -> not available: this system has no feasibility check
You cannot see how the simulator or the skills are implemented. Find out what you need by experiment.
Costs: a reset takes a few milliseconds and a skill about 0.1 to 0.5 s, so hundreds of trials per run_python call are
affordable; one call may run for up to {max_cell_s} seconds. Every tool result ends with the budgets used.

Save versions with save_program as you go (you may be stopped at any time). test_program scores a saved version on
development tasks exactly as a frozen program is scored. The final program is chosen by the harness from ALL saved
versions on a fixed set of development tasks: most episodes completed, then fewer skills per episode, then the earlier
version; a version that raises an error or returns an invalid action there is ranked behind every version that does
not. Call finish when further work is unlikely to help. Budget: about ${max_cost_usd:.2f} of model usage."""
ACCESS_ONESHOT = "\nYou have no tools and no simulator in this run. Reply with the complete program in one ```python block."
SKILL_NOTES = {"robot_press_button": "the robot drives to the button to press it with its body", "pick_stick": "the robot goes to the stick and takes hold of it; params: (where along the stick to take hold, desired arm extension)",
               "stick_press_button": "the robot, holding the stick, moves to press the button with the stick", "place_stick": "the robot lets go of the stick where it is"}
TOOLS = [({**t, "input_schema": {**t["input_schema"], "properties": {**t["input_schema"]["properties"], "version": {"type": "integer"}}},
           "description": "Score a saved program version (`version`; default the last saved) on development task ids, exactly as a frozen program is scored (no simulator access for the program)."} if t["name"] == "test_program" else
          {**t, "description": "Stop. The final program is selected by the harness from all saved versions."} if t["name"] == "finish" else t) for t in C1.TOOLS]


class SimAdapter:
    """What the sandbox's `sim` proxy reaches: development tasks of the skill server, under the proxy's existing method
    names. `execute_skill(skill, {"objects", "params"})`; there is no feasibility check to forward."""

    def __init__(self, server):
        self.server, self.last = server, {"status": None}
        self.ids = [f"b{b}_{s}" for b in DEV_COUNTS for s in G5.parse_seeds(DEV_RANGE)]

    calls = property(lambda self: self.server.calls)
    skill_executions = property(lambda self: self.server.skill_executions)

    def call(self, cmd, **kw):
        if cmd == "scenarios":
            return {"scenarios": self.ids, "skills": self.server.call("available_actions").get("actions") if self.started else "reset a task first"}
        if cmd == "reset":
            tid = str(kw.get("scenario"))
            if tid not in self.ids:
                return {"error": "KeyError: unknown task id"}
            b, s = tid[1:].split("_")
            return self.server.call("reset", buttons=int(b), seed=int(s))
        if cmd == "observe":
            return self.server.call("observe")
        if cmd == "check_skill":
            return {"available": False, "reason": "this system has no feasibility check; outcomes are known only by executing"}
        if cmd == "execute_skill":
            t = kw.get("target") if isinstance(kw.get("target"), dict) else {}
            self.last = self.server.call("execute_action", action={"skill": kw.get("object"), "objects": t.get("objects"), "params": t.get("params")})
            return self.last
        if cmd == "feedback":
            return self.last
        return {"error": f"ValueError: unknown command {cmd!r}"}

    @property
    def started(self):
        return "error" not in self.server.call("observe")


def score(server, code, cases):
    return [G5.run_program_episode(server, code, b, s) for b, s in cases]


def select(scored: dict) -> dict:
    """scored: {version: rows on the same cases}. See the module docstring for the rule."""
    table = {}
    for v, rows in scored.items():
        table[v] = {"completed": sum(bool(r["success"]) for r in rows), "of": len(rows), "program_errors": sum(bool(r.get("program_error")) for r in rows), "invalid_actions": sum(r.get("invalid_actions", 0) for r in rows),
                    "skills_mean": round(sum(r.get("skills", 0) for r in rows) / max(1, len(rows)), 2), "by_buttons": {str(b): sum(bool(r["success"]) for r in rows if r["buttons"] == b) for b in sorted({r["buttons"] for r in rows})},
                    "failed": [f"b{r['buttons']}_{r['seed']}" for r in rows if not r["success"]][:30]}
    best = min(table, key=lambda v: (table[v]["program_errors"] + table[v]["invalid_actions"] > 0, -table[v]["completed"], table[v]["skills_mean"], v))
    return {"selected": best, "last_saved": max(table), "changed_the_outcome": best != max(table), "table": table,
            "rule": "no program error or invalid action first; then most completed; then fewer skills per episode; then the earlier version"}


class Synthesis(C2.Synthesis):
    """AG001's coding-agent loop for a skill program. `server` is a G5.Server restricted to development seeds."""

    def __init__(self, run_dir, server, model_step=None, request=None, **cfg):
        super().__init__(run_dir, SimAdapter(server), model_step, **{**DEFAULTS, **cfg})
        self.raw, self.request, self.mode = server, request, "autonomous"

    def system(self):
        acts = self.raw.call("available_actions").get("actions")
        if acts is None:
            self.raw.call("reset", buttons=3, seed=G5.parse_seeds(DEV_RANGE)[0])
            acts = self.raw.call("available_actions")["actions"]
        ex = {"crv_robot": "robot", "rectangle": "stick", "circle": "<a button name>"}
        skills = "\n".join(f"  {a['skill']:<20} objects {[ex.get(t, t) for t in a['object_types']]}   params: {len(a['params']['low'])} number(s) in {a['params']['low']} .. {a['params']['high']}   {SKILL_NOTES.get(a['skill'], '')}" for a in acts)
        access = ACCESS_ONESHOT if self.mode == "oneshot" else ACCESS_AUTO.replace("{max_cell_s}", str(int(self.cfg["max_cell_s"]))).replace("{max_cost_usd:.2f}", f"{self.cfg['max_cost_usd']:.2f}")
        text = TASK.replace("{skills}", skills).replace("{imports}", ", ".join(B.ALLOWED_IMPORTS)).replace("{access}", access)
        if self.request:
            text += "\n\nThe robot agent that will use the tool asked for it in these words (its own description; it may be imprecise):\n" + json.dumps(self.request, indent=1)
        return text

    def tool(self, name, args):
        if name == "run_python":
            text, bad = C1.Synthesis.tool(self, name, args)
        elif name == "save_program":
            self.counts[name] = self.counts.get(name, 0) + 1
            code = str(args.get("code", ""))
            problems = G4.static_check(code) or (["source longer than 60000 characters"] if len(code) > 60000 else [])
            if problems:
                self.counts["saved_rejected"] += 1
                text, bad = "Not saved:\n" + "\n".join(problems[:10]), True
            else:
                v = len(self.versions) + 1
                (self.dir / "programs" / f"v{v}.py").write_text(code)
                self.versions.append({"version": v, "sha256": hashlib.sha256(code.encode()).hexdigest(), "note": str(args.get("note", ""))[:200], "at_s": round(time.time() - self.t0, 1), "turn": self.turns, "lines": code.count("\n") + 1, "tests": []})
                text, bad = f"Saved as version {v}.", False
        elif name == "test_program":
            self.counts[name] = self.counts.get(name, 0) + 1
            v = args.get("version", len(self.versions))
            ids = [s for s in args.get("scenarios") or [] if s in self.server.ids][: self.cfg["max_test_scenarios_per_call"]]
            if not self.versions:
                text, bad = "No program has been saved yet.", True
            elif not (isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= len(self.versions)):
                text, bad = f"No version {v!r}; saved versions: {[x['version'] for x in self.versions]}", True
            elif not ids:
                text, bad = f"Give development task ids such as b3_2000 (at most {self.cfg['max_test_scenarios_per_call']} per call).", True
            else:
                ver, code = self.versions[v - 1], (self.dir / "programs" / f"v{v}.py").read_text()
                rows = score(self.raw, code, [(int(t[1:].split("_")[0]), int(t.split("_")[1])) for t in ids])
                out = []
                for t, r in zip(ids, rows):
                    out.append({"task": t, "success": r["success"], "end": r["end"], "pressed": r.get("pressed"), "skills": r.get("skills"), "invalid_actions": r.get("invalid_actions"), "program_error": r.get("program_error"),
                                "last_decisions": [{k: d.get(k) for k in ("action", "status", "newly_pressed")} for d in r["decisions"][-3:]] if not r["success"] else None})
                    rec = {"origin": "agent test_program", "scenario": t, "program_version": v, "success": r["success"], "failure_class": None if r["success"] else r["end"], "skills": r.get("skills")}
                    ver["tests"].append(rec)
                    self.tests.write(json.dumps(rec) + "\n")
                self.tests.flush()
                text, bad = json.dumps({"version": v, "completed": sum(r["success"] for r in rows), "of": len(rows), "rows": out}), False
        else:
            text, bad = f"unknown tool {name}", True
        return text + (f"\n[used: ${self.cost:.2f} of ${self.cfg['max_cost_usd']:.2f}; {self.server.calls} simulator requests; {int(time.time() - self.t0)} s of {int(self.cfg['max_wall_s'])} s]"), bad

    def _with_tools(self, step):
        self._wrapped = True
        return lambda system, messages, tools: step(system, messages, TOOLS if tools is C1.TOOLS else tools)

    def autonomous(self, regression=()):
        self.mode = "autonomous"
        self.step = self.step if getattr(self, "_wrapped", False) else self._with_tools(self.step)
        return self.finalize(C1.Synthesis.autonomous(self))

    def oneshot(self):
        self.mode = "oneshot"
        return self.finalize(C1.Synthesis.oneshot(self))

    def finalize(self, out, regression=None):
        """Score every saved version on the fixed validation suite with the frozen runner, select, and say whether the
        selected version may be registered. No model call."""
        out["mode"], out["complete"] = self.mode, out["end"] in ("finished by the agent", "one reply")
        out["incomplete_reason"] = None if out["complete"] else out["end"]
        out["last_saved_program"], out["request"] = out["final_program"], self.request
        out["simulator_requests"], out["skill_executions"] = self.raw.calls, self.raw.skill_executions
        if self.versions:
            scored = {}
            for ver in self.versions:
                code = (self.dir / "programs" / f"v{ver['version']}.py").read_text()
                scored[ver["version"]] = score(self.raw, code, VALIDATION)
                with open(self.dir / f"validation_v{ver['version']}.jsonl", "w") as f:
                    f.writelines(json.dumps(r) + "\n" for r in scored[ver["version"]])
            sel = select(scored)
            best, t = next(x for x in self.versions if x["version"] == sel["selected"]), sel["table"][sel["selected"]]
            ok = t["program_errors"] == 0 and t["invalid_actions"] == 0 and t["completed"] >= MIN_VALIDATION_SHARE * t["of"]
            out.update(selection={**sel, "suite": "development seeds 2070..2099 at 3, 5 and 10 buttons (90 episodes)"}, final_program=f"programs/v{best['version']}.py", final_sha256=best["sha256"], final_lines=best["lines"],
                       registrable=bool(ok), not_registrable_because=None if ok else "program errors or invalid actions on the validation suite" if t["program_errors"] + t["invalid_actions"] else f"completes {t['completed']} of {t['of']} validation episodes, below {MIN_VALIDATION_SHARE:.0%}")
        else:
            out.update(selection=None, registrable=False, not_registrable_because="no program was saved")
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out


def acquire(reg_dir, run_dir, ledger, mode="autonomous", model_step=None, **cfg):
    """A coding-agent callable for ag005_agent.episode: synthesize, validate, select and register. Returns the structured
    result the agent sees. Its own development server; the agent's episode server is not touched."""
    def run(request, context):
        t0 = time.time()
        dev = G5.Server(str(Path(run_dir) / "server.jsonl"), DEV_RANGE)
        try:
            syn = Synthesis(run_dir, dev, model_step=model_step, request=request, **cfg)
            out = syn.autonomous() if mode == "autonomous" else syn.oneshot()
        finally:
            dev.close()
        cost = float(out.get("estimated_cost_usd") or 0.0)
        record_cost(ledger, f"on-demand {mode} synthesis", cost, run_dir, out)
        if not out.get("registrable"):
            return {"status": "failed", "detail": out.get("not_registrable_because"), "cost_usd": cost, "wall_s": round(time.time() - t0, 1)}
        t = out["selection"]["table"][out["selection"]["selected"]]
        code = (Path(run_dir) / out["final_program"]).read_text()
        e = G5.register(reg_dir, code, "proposes the next skill for pressing all buttons, one decision at a time, from the current scene (written by a coding agent on request)",
                        f"Claude {mode} synthesis ({out['model']}), {run_dir}, version {out['selection']['selected']}", f"development validation: {t['completed']} of {t['of']} episodes at 3, 5 and 10 buttons ({t['by_buttons']})",
                        known_failures=t["failed"][:10], request=request, cost_usd=cost)
        return {"status": "registered", "artifact_id": e["artifact_id"], "detail": e["validation"], "cost_usd": cost, "wall_s": round(time.time() - t0, 1)}
    return run


def record_cost(ledger, what, cost, run_dir, out):
    f = Path(ledger)
    d = json.loads(f.read_text()) if f.exists() else {"entries": []}
    d["entries"].append({"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "what": what, "run_dir": str(run_dir), "estimated_cost_usd": round(cost, 4), "usage": out.get("usage"), "turns": out.get("turns"), "end": out.get("end"),
                         "cost_is": "estimate from token usage and list prices; not a billed amount"})
    d["total_estimated_usd"] = round(sum(e["estimated_cost_usd"] for e in d["entries"]), 4)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d, indent=1) + "\n")
    return d["total_estimated_usd"]


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "validate":
        srv = G5.Server(a[1] + ".server.jsonl", DEV_RANGE)
        try:
            rows = score(srv, Path(a[0]).read_text(), VALIDATION)
        finally:
            srv.close()
        Path(a[1]).write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(json.dumps(select({1: rows})["table"][1], indent=1))
    elif cmd == "synthesize":
        try:
            import anthropic
            anthropic.Anthropic()
        except Exception as e:
            sys.exit(f"Claude is not available on this machine ({type(e).__name__}); nothing was run.")
        mode, ledger = kw.pop("mode", "autonomous"), kw.pop("ledger", str(ROOT / "traces/ag005/ledger.json"))
        request = json.loads(Path(kw.pop("request")).read_text()) if "request" in kw else None
        cfg = {k: (float(v) if k.startswith("max_cost") else int(v) if v.isdigit() else v) for k, v in kw.items()}
        srv = G5.Server(str(Path(a[0]) / "server.jsonl"), DEV_RANGE)
        try:
            syn = Synthesis(a[0], srv, request=request, **cfg)
            out = syn.autonomous() if mode == "autonomous" else syn.oneshot()
        finally:
            srv.close()
        total = record_cost(ledger, f"standalone {mode} synthesis", float(out.get("estimated_cost_usd") or 0.0), a[0], out)
        print(json.dumps({**{k: out.get(k) for k in ("mode", "end", "complete", "turns", "estimated_cost_usd", "final_program", "final_lines", "registrable", "not_registrable_because")},
                          "selection": out["selection"] and {k: out["selection"][k] for k in ("selected", "last_saved", "table")}, "ledger_total_usd": total}, indent=1, default=str))
    else:
        sys.exit(__doc__)
