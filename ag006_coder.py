#!/usr/bin/env python3
"""AG006: Claude as a coding agent for a SECOND task family (ClutteredStorage2D at skill level), black box, in two
conditions that differ only in access to earlier acquired experience:

  fresh    the task, the skills as declared, the program contract, the development simulator
  memory   the same, plus (a) lessons retrieved from the research memory (robot_agent.research_memory; evidence-backed,
           from OTHER task families) and (b) the capability registry: the source of the program acquired earlier for a
           different task, as an example of a working tool

Neither condition sees the source-informed reference (ag006_reference_program.py), the probe results, the environment
source or any held-out seed. The loop, sandbox and credential path are AG001's; AG002's and AG005's corrections apply.

  uv run --extra claude python ag006_coder.py synthesize <run_dir> condition=fresh|memory [mode=autonomous|oneshot] [max_cost_usd=6]
  uv run python ag006_coder.py validate <program.py> <out.jsonl>

Candidate archive (RHO-inspired, minimal): every saved version is kept with its parent, the hypothesis it tests, the
simulator requests and cost at the time, its per-instance scores on the fixed validation suite and a paired comparison
with its parent. The final program is selected by the frozen rule; a later version never replaces an earlier one by
recency, and versions that solve cases the selected one does not are listed."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_blackbox as B  # noqa: E402
import ag001_coder as C1  # noqa: E402
import ag005_coder as C5  # noqa: E402
import ag004_agent as G4  # noqa: E402
import ag006_agent as G6  # noqa: E402
from robot_agent.research_memory import ResearchMemory, render  # noqa: E402

FAMILY, DEV_RANGE, DEV_SIZES = "clutter", "6000-6099", (1, 3, 7)
VALIDATION = [(1, s) for s in range(6070, 6076)] + [(3, s) for s in range(6070, 6100)] + [(7, s) for s in range(6070, 6078)]      # 44 episodes, fixed
MIN_VALIDATION_SHARE = 0.5
DEFAULTS = {"max_cost_usd": 6.0, "max_turns": 70, "max_skill_executions": 60000, "max_wall_s": 3 * 3600, "max_test_scenarios_per_call": 24, "max_cell_s": 300.0}
MEMORY_PATH, REGISTRY_EXAMPLE = ROOT / "docs/agent_ag006/research_memory.json", ROOT / "docs/agent_ag005/programs/claude_on_demand_v2.py"
MEMORY_TAGS = ["parameterized-skills", "black-box", "synthesis", "parameters", "strategy", "diagnosis", "versions", "budget"]

TASK = """\
You are writing a reusable program tool for a robot agent. The robot works in a 2D room, 5 wide and 3 high. A shelf is
at the top of the room. Thin rectangular blocks lie on the floor, and some lie inside the shelf. The robot has a
circular base and a retractable arm with a vacuum gripper. The task: every block completely inside the shelf.

The robot acts only through four parameterized SKILLS. Each skill runs to its end. Its status is "completed" whether or
not it achieved anything, or "failed" when the skill could not find a way to move (then nothing happened). The only
evidence of what happened is the next observation.

{skills}

`objects` are object names from the observation. `params` must lie in the declared ranges; values outside are rejected
as invalid. The declared ranges are the skill library's own; not every declared value need be useful.

Deliverable: Python source defining

    class SkillApproach:
        def reset(self, task): ...                  # called once per episode with the first observation
        def act(self, observation, last_result):    # called before every skill
            return {"skill": name, "objects": [...], "params": [...]}        # or {"stop": True, "reason": "..."}

`last_result` is None at first, then {"status", "steps", "action"} of your previous skill ("status" is "completed",
"failed", "step_limit" or "invalid"). The program must work for scenes it has never seen: other numbers of blocks (1, 3
or 7), other layouts. It is scored with NO simulator access: it sees observations and results only, and every action
it returns is checked against the skill signatures and executed by the system. It may import only: {imports}. An
episode ends when all blocks are stored, after 3000 simulator steps, or after 12 x (blocks + 2) decisions.

An observation is a dict:
  objects    {name: {feature: value}}    "robot": x, y, theta, base_radius, arm_joint, arm_length, vacuum, gripper_height,
             gripper_width;  "blockN": x, y, theta, width, height, in_shelf (true when completely inside the shelf);
             "shelf": x1, y1, width1, height1 (the rectangle of the shelf's opening: lower-left corner and size)
  goal_met, steps_used, steps_left, done
{access}"""
ACCESS = """
During development you have a black-box simulator client `sim` inside run_python (development tasks only):
  sim.scenarios()                         -> {"scenarios": [task ids such as "clutter3_6000"], ...}      clutterN = N blocks
  sim.reset(task_id)                      -> observation
  sim.observe()                           -> observation
  sim.execute_skill(skill, {"objects": [...], "params": [...]})   -> {"status", "steps", "observation"}
  sim.check_skill(...)                    -> not available: this system has no feasibility check
You cannot see how the simulator or the skills are implemented. Find out what you need by experiment.
Costs: a reset takes a few milliseconds; a skill takes about 0.05 to 1 s; a whole seven-block episode can take a minute.
One run_python call may run for up to {max_cell_s} seconds. Every tool result ends with the budgets used.

Save versions with save_program as you go (you may be stopped at any time); give `parent` (the version it was derived
from) and `hypothesis` (what this version is meant to fix or test). test_program scores a saved version on development
tasks exactly as a frozen program is scored. The final program is chosen by the harness from ALL saved versions on a
fixed set of development tasks: most episodes completed, then fewer skills per episode, then the earlier version; a
version that raises an error or returns an invalid action there is ranked behind every version that does not. Call
finish when further work is unlikely to help. Budget: about ${max_cost_usd:.2f} of model usage."""
SKILL_NOTES = {"pick_block_not_on_shelf": "go to a block lying outside the shelf and take hold of it; params: (side and offset of the grasp, arm extension)",
               "pick_block_on_shelf": "take hold of a block lying in the shelf; params: (side and offset of the grasp, arm extension)",
               "place_block_on_shelf": "put the held block into the shelf; params: (position along the shelf, depth)",
               "place_block_not_on_shelf": "put the held block down outside the shelf; params: (x, y and heading, each as a share of the room)"}
TOOLS = []
for _t in C5.TOOLS:
    if _t["name"] == "save_program":
        _t = {**_t, "input_schema": {**_t["input_schema"], "properties": {**_t["input_schema"]["properties"], "parent": {"type": "integer", "description": "version this one was derived from, if any"}, "hypothesis": {"type": "string", "description": "what this version is meant to fix or test"}}}}
    TOOLS.append(_t)


def experience(condition):
    """The text a condition adds to the prompt, and a record of exactly what was given."""
    if condition == "fresh":
        return "", {"condition": "fresh", "memory_entries": [], "registry_example": None}
    mem = ResearchMemory(MEMORY_PATH, ROOT).retrieve(MEMORY_TAGS, FAMILY)
    example = REGISTRY_EXAMPLE.read_text()
    text = ("\n\nEARLIER EXPERIENCE (from other tasks; it may or may not apply here, and it does not describe this task).\n"
            "Lessons kept in the research memory, each with the evidence status it has:\n" + render(mem) +
            "\n\nThe capability registry holds one program tool, written earlier for a DIFFERENT task (pressing buttons with a stick, other skills, another room). "
            "Its source is shown only as an example of a program in this format that passed validation; its constants and method belong to that task:\n```python\n" + example + "```")
    return text, {"condition": "memory", "memory_entries": [e["id"] for e in mem], "registry_example": str(REGISTRY_EXAMPLE.relative_to(ROOT)), "added_characters": len(text)}


class SimAdapter:
    """What the sandbox's `sim` proxy reaches: development tasks of one family on the multi-family server."""

    def __init__(self, server):
        self.server, self.last, self.started = server, {"status": None}, False
        self.ids = [f"{FAMILY}{n}_{s}" for n in DEV_SIZES for s in G6.parse_seeds(DEV_RANGE)]

    calls = property(lambda self: self.server.calls)
    skill_executions = property(lambda self: self.server.skill_executions)

    def call(self, cmd, **kw):
        if cmd == "scenarios":
            return {"scenarios": self.ids, "skills": self.server.call("available_actions").get("actions") if self.started else "reset a task first"}
        if cmd == "reset":
            tid = str(kw.get("scenario"))
            if tid not in self.ids:
                return {"error": "KeyError: unknown task id"}
            n, s = tid[len(FAMILY):].split("_")
            self.started = True
            return self.server.call("reset", family=FAMILY, size=int(n), seed=int(s))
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


def score(server, code, cases):
    return [G6.run_program_episode(server, code, FAMILY, n, s) for n, s in cases]


def select(scored):
    table = {}
    for v, rows in scored.items():
        table[v] = {"completed": sum(bool(r["success"]) for r in rows), "of": len(rows), "program_errors": sum(bool(r.get("program_error")) for r in rows), "invalid_actions": sum(r.get("invalid_actions", 0) for r in rows),
                    "skills_mean": round(sum(r.get("skills", 0) for r in rows) / max(1, len(rows)), 2), "by_size": {str(n): sum(bool(r["success"]) for r in rows if r["size"] == n) for n in sorted({r["size"] for r in rows})},
                    "items_done": sum(r.get("done_items", 0) for r in rows), "solved": sorted(f"{r['size']}_{r['seed']}" for r in rows if r["success"])}
    best = min(table, key=lambda v: (table[v]["program_errors"] + table[v]["invalid_actions"] > 0, -table[v]["completed"], table[v]["skills_mean"], v))
    return {"selected": best, "last_saved": max(table), "changed_the_outcome": best != max(table), "table": table,
            "rule": "no program error or invalid action first; then most completed; then fewer skills per episode; then the earlier version"}


class Synthesis(C5.Synthesis):
    def __init__(self, run_dir, server, model_step=None, request=None, condition="fresh", **cfg):
        C1.Synthesis.__init__(self, run_dir, SimAdapter(server), model_step, **{**DEFAULTS, **cfg})
        self.raw, self.request, self.mode, self.condition = server, request, "autonomous", condition
        self.extra, self.given = experience(condition)

    def system(self):
        acts = self.raw.call("available_actions").get("actions")
        if acts is None:
            self.raw.call("reset", family=FAMILY, size=3, seed=G6.parse_seeds(DEV_RANGE)[0])
            acts = self.raw.call("available_actions")["actions"]
        skills = "\n".join(f"  {a['skill']:<26} objects of types {a['object_types']}   params: {len(a['params']['low'])} number(s) in {a['params']['low']} .. {a['params']['high']}\n      {SKILL_NOTES.get(a['skill'], '')}" for a in acts)
        access = C5.ACCESS_ONESHOT if self.mode == "oneshot" else ACCESS.replace("{max_cell_s}", str(int(self.cfg["max_cell_s"]))).replace("{max_cost_usd:.2f}", f"{self.cfg['max_cost_usd']:.2f}")
        text = TASK.replace("{skills}", skills).replace("{imports}", ", ".join(B.ALLOWED_IMPORTS)).replace("{access}", access) + self.extra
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
                v, parent = len(self.versions) + 1, args.get("parent")
                (self.dir / "programs" / f"v{v}.py").write_text(code)
                self.versions.append({"version": v, "parent": parent if isinstance(parent, int) and not isinstance(parent, bool) and 1 <= parent < v else None, "hypothesis": str(args.get("hypothesis", ""))[:400], "sha256": hashlib.sha256(code.encode()).hexdigest(),
                                      "note": str(args.get("note", ""))[:200], "at_s": round(time.time() - self.t0, 1), "turn": self.turns, "lines": code.count("\n") + 1, "simulator_requests_at_save": self.raw.calls, "cost_usd_at_save": round(self.cost, 4), "tests": []})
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
                text, bad = f"Give development task ids such as {FAMILY}3_6000 (at most {self.cfg['max_test_scenarios_per_call']} per call).", True
            else:
                ver, code = self.versions[v - 1], (self.dir / "programs" / f"v{v}.py").read_text()
                rows = score(self.raw, code, [(int(t[len(FAMILY):].split("_")[0]), int(t.split("_")[1])) for t in ids])
                out = []
                for t, r in zip(ids, rows):
                    out.append({"task": t, "success": r["success"], "end": r["end"], "stored": r.get("done_items"), "skills": r.get("skills"), "failed_skills": r.get("failed_skills"), "invalid_actions": r.get("invalid_actions"), "program_error": r.get("program_error"),
                                "last_decisions": [{k: d.get(k) for k in ("action", "status", "progress")} for d in r["decisions"][-3:]] if not r["success"] else None})
                    rec = {"origin": "agent test_program", "scenario": t, "program_version": v, "success": r["success"], "failure_class": None if r["success"] else r["end"], "skills": r.get("skills")}
                    ver["tests"].append(rec)
                    self.tests.write(json.dumps(rec) + "\n")
                self.tests.flush()
                text, bad = json.dumps({"version": v, "completed": sum(r["success"] for r in rows), "of": len(rows), "rows": out}), False
        else:
            text, bad = f"unknown tool {name}", True
        return text + (f"\n[used: ${self.cost:.2f} of ${self.cfg['max_cost_usd']:.2f}; {self.raw.calls} simulator requests; {int(time.time() - self.t0)} s of {int(self.cfg['max_wall_s'])} s]"), bad

    def _with_tools(self, step):
        self._wrapped = True
        return lambda system, messages, tools: step(system, messages, TOOLS if tools is C1.TOOLS else tools)

    def finalize(self, out, regression=None):
        out["mode"], out["condition"], out["experience_given"] = self.mode, self.condition, self.given
        out["complete"] = out["end"] in ("finished by the agent", "one reply")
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
            archive = []
            for ver in self.versions:                                  # lineage, hypothesis, per-instance scores, paired comparison with the parent
                tv = sel["table"][ver["version"]]
                pair = None
                if ver["parent"]:
                    ps = set(sel["table"][ver["parent"]]["solved"])
                    pair = {"parent": ver["parent"], "solved_by_both": len(ps & set(tv["solved"])), "gained": sorted(set(tv["solved"]) - ps), "lost": sorted(ps - set(tv["solved"]))}
                archive.append({"version": ver["version"], "parent": ver["parent"], "hypothesis": ver["hypothesis"], "note": ver["note"], "lines": ver["lines"], "turn": ver["turn"], "simulator_requests_at_save": ver["simulator_requests_at_save"],
                                "cost_usd_at_save": ver["cost_usd_at_save"], "validation": {k: tv[k] for k in ("completed", "of", "by_size", "items_done", "program_errors", "invalid_actions", "skills_mean")}, "solved_instances": tv["solved"],
                                "paired_with_parent": pair, "solves_what_the_selected_version_does_not": sorted(set(tv["solved"]) - set(t["solved"])),
                                "status": ("selected" if ver["version"] == sel["selected"] else "retained: superseded on the selection rule") + ("" if tv["program_errors"] + tv["invalid_actions"] == 0 else "; contract violation on the suite")})
            (self.dir / "archive.json").write_text(json.dumps({"selection_rule": sel["rule"], "selected": sel["selected"], "candidates": archive}, indent=1) + "\n")
            out.update(selection={**{k: v for k, v in sel.items()}, "suite": "development seeds: 6 one-block, 30 three-block, 8 seven-block (44 episodes)"}, final_program=f"programs/v{best['version']}.py", final_sha256=best["sha256"], final_lines=best["lines"],
                       registrable=bool(ok), not_registrable_because=None if ok else "program errors or invalid actions on the validation suite" if t["program_errors"] + t["invalid_actions"] else f"completes {t['completed']} of {t['of']} validation episodes, below {MIN_VALIDATION_SHARE:.0%}")
        else:
            out.update(selection=None, registrable=False, not_registrable_because="no program was saved")
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out


def acquire(reg_dir, run_dir, ledger, condition="fresh", mode="autonomous", model_step=None, **cfg):
    """A coding-agent callable for ag006_agent.episode: synthesize, validate, select and register for the task's family."""
    def run(request, context):
        t0 = time.time()
        if context.get("family") != FAMILY:
            return {"status": "failed", "detail": f"no synthesis harness for tasks of the kind {context.get('family')!r}", "cost_usd": 0.0}
        dev = G6.Server(str(Path(run_dir) / "server.jsonl"), DEV_RANGE)
        try:
            syn = Synthesis(run_dir, dev, model_step=model_step, request=request, condition=condition, **cfg)
            out = syn.autonomous() if mode == "autonomous" else syn.oneshot()
        finally:
            dev.close()
        cost = float(out.get("estimated_cost_usd") or 0.0)
        C5.record_cost(ledger, f"AG006 on-demand {mode} synthesis ({condition})", cost, run_dir, out)
        if not out.get("registrable"):
            return {"status": "failed", "detail": out.get("not_registrable_because"), "cost_usd": cost, "wall_s": round(time.time() - t0, 1)}
        t = out["selection"]["table"][out["selection"]["selected"]]
        e = G6.register(reg_dir, (Path(run_dir) / out["final_program"]).read_text(), FAMILY, "proposes the next skill for storing all blocks inside the shelf, one decision at a time, from the current scene (written by a coding agent on request)",
                        f"Claude {mode} synthesis ({out['model']}, condition {condition}), {run_dir}, version {out['selection']['selected']}", f"development validation: {t['completed']} of {t['of']} episodes ({t['by_size']})",
                        request=request, cost_usd=cost, lineage=str(Path(run_dir) / "archive.json"))
        return {"status": "registered", "artifact_id": e["artifact_id"], "detail": e["validation"], "cost_usd": cost, "wall_s": round(time.time() - t0, 1)}
    return run


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "validate":
        srv = G6.Server(a[1] + ".server.jsonl", DEV_RANGE)
        try:
            rows = score(srv, Path(a[0]).read_text(), VALIDATION)
        finally:
            srv.close()
        Path(a[1]).write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(json.dumps({k: v for k, v in select({1: rows})["table"][1].items() if k != "solved"}, indent=1))
    elif cmd == "synthesize":
        try:
            import anthropic
            anthropic.Anthropic()
        except Exception as e:
            sys.exit(f"Claude is not available on this machine ({type(e).__name__}); nothing was run.")
        mode, ledger, condition = kw.pop("mode", "autonomous"), kw.pop("ledger", str(ROOT / "traces/campaign/ledger.json")), kw.pop("condition", "fresh")
        cfg = {k: (float(v) if k.startswith("max_cost") else int(v) if v.isdigit() else v) for k, v in kw.items()}
        import ag006_budget
        EXPERIMENT = str(cfg.pop("experiment", "AG006"))
        ag006_budget.authorize(EXPERIMENT, float(cfg.get("max_cost_usd", DEFAULTS["max_cost_usd"])) if mode == "autonomous" else 1.5)
        srv = G6.Server(str(Path(a[0]) / "server.jsonl"), DEV_RANGE)
        try:
            syn = Synthesis(a[0], srv, condition=condition, **cfg)
            out = syn.autonomous() if mode == "autonomous" else syn.oneshot()
        finally:
            srv.close()
        total = C5.record_cost(ledger, f"{EXPERIMENT} standalone {mode} synthesis ({condition})", float(out.get("estimated_cost_usd") or 0.0), a[0], out)
        print(json.dumps({**{k: out.get(k) for k in ("mode", "condition", "end", "complete", "turns", "estimated_cost_usd", "wall_s", "simulator_requests", "final_program", "final_lines", "registrable", "not_registrable_because")},
                          "selection": out["selection"] and {"selected": out["selection"]["selected"], "last_saved": out["selection"]["last_saved"], "table": {v: {k: t[k] for k in ("completed", "of", "by_size", "skills_mean", "program_errors", "invalid_actions")} for v, t in out["selection"]["table"].items()}},
                          "ledger_total_usd": total}, indent=1, default=str))
    else:
        sys.exit(__doc__)
