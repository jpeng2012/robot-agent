#!/usr/bin/env python3
"""AG010: capability acquisition under a PROCEDURE (P0 or a revised P1), with development / private selection /
reserve instances kept apart (robot_agent.isolation). The synthesis loop, tools, sandbox, budget enforcement and
selection rule are those of ag006_coder.py, unchanged; a procedure can only set the fields checked by
`check_procedure`.

  uv run python ag010_coder.py prompt family=retrieval procedure=docs/agent_ag010/procedure_p0.json      (no model call)
  uv run --extra claude python ag010_coder.py synthesize <run_dir> family=retrieval procedure=<file> [max_cost_usd=2] [max_turns=30]"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag004_agent as G4  # noqa: E402
import ag006_agent as G6  # noqa: E402
import ag006_coder as C6  # noqa: E402
from robot_agent.isolation import SeedPlan, audit_requests, freeze, verify_frozen  # noqa: E402

PLAN = SeedPlan(development="11000-11059", selection="11500-11539", reserve="12000-12049")
PROBLEMS = {
    "retrieval": {"sizes": (1, 10, 25), "selection_sizes": (10, 25), "task": lambda n: f"put the target block inside the target region ({n} other blocks lie around)",
                  "about": "A target block lies among other loose blocks. The robot can pick up one block at a time and put it down. The task is achieved when the target block is inside the target region.",
                  "scene": "A 2D room. A target block lies among other blocks (the clutter). A target region is marked in the room. The robot has a circular base, an arm that extends, and a suction gripper; it carries one block at a time.",
                  "goal": "put the target block inside the target region", "count": "other blocks",
                  "notes": {"pick_tgt": "go to the target block and pick it up; params: three numbers", "pick_obstruction": "go to another block and pick it up; params: three numbers", "place_obstruction": "put the held block down; params: three numbers", "place_tgt": "put the held target block into the target region; params: one number"}},
    "dynobstruction": {"sizes": (1, 2, 3), "selection_sizes": (1, 2, 3), "task": lambda n: f"put the target block on the target surface ({n} other blocks are in the way)",
                       "about": "The room has contact physics. A target surface is partly occupied by other blocks. The task is achieved when the target block lies completely on the target surface.",
                       "scene": "A 2D room with contact physics: loose objects are pushed by whatever touches them and fall under gravity. A target surface is occupied by other blocks. The robot has a circular base, an arm that extends, and a two-finger gripper.",
                       "goal": "place the target block completely on the target surface", "count": "other blocks",
                       "notes": {"pick_tgt": "pick up the target block; params: three numbers", "place_tgt": "put the held target block down; params: three numbers", "pick_obstruction": "pick up another block; params: three numbers", "place_obstruction": "put the held block down; params: three numbers",
                                 "place_tgt_surface": "put the held target block on the target surface; params: one number", "move": "move the robot; params: one number"}}}
TASK = """\
You are writing a reusable program tool for a robot agent. {scene}
The task: {goal}.

The robot acts only through parameterized SKILLS. Each skill runs to its end. Its status is "completed" whether or not
it achieved anything, or "failed" when the skill could not be carried out. The only evidence of what happened is the
next observation.

{{skills}}

`objects` are object names from the observation. `params` must lie in the declared ranges; values outside are rejected
as invalid. The declared ranges are the skill library's own; not every declared value need be useful.

Deliverable: Python source defining

    class SkillApproach:
        def reset(self, task): ...                  # called once per episode with the first observation
        def act(self, observation, last_result):    # called before every skill
            return {{"skill": name, "objects": [...], "params": [...]}}        # or {{"stop": True, "reason": "..."}}

`last_result` is None at first, then {{"status", "steps", "action"}} of your previous skill ("status" is "completed",
"failed", "step_limit" or "invalid"). The program must work for scenes it has never seen: {sizes} {count}, other
layouts. It is scored with NO simulator access: it sees observations and results only, and every action it returns is
checked against the skill signatures and executed by the system. It may import only: {{imports}}. An episode ends when
the task is achieved, after 3000 simulator steps, or after 12 x ({count} + 2) decisions.

An observation is a dict: objects {{name: {{feature: value}}}} (every object's type, pose and size features; the target block
also has `on_goal`), goal_met, steps_used, steps_left, done.
{{access}}"""
ACCESS = """
During development you have a black-box simulator client `sim` inside run_python (development tasks only):
  sim.scenarios()                         -> {"scenarios": [task ids such as "FAMSIZE_SEED"], ...}      FAMN = N COUNT
  sim.reset(task_id)                      -> observation
  sim.observe()                           -> observation
  sim.execute_skill(skill, {"objects": [...], "params": [...]})   -> {"status", "steps", "observation"}
  sim.check_skill(...)                    -> not available: this system has no feasibility check
You cannot see how the simulator or the skills are implemented. Find out what you need by experiment.
One run_python call may run for up to {max_cell_s} seconds. Every tool result ends with the budgets used.

Save versions with save_program as you go (you may be stopped at any time); give `parent` (the version it was derived
from) and `hypothesis` (what this version is meant to fix or test). test_program scores a saved version on development
tasks exactly as a frozen program is scored. The final program is chosen by the harness from ALL saved versions on
tasks you cannot see: most episodes completed, then fewer skills per episode, then the earlier version; a version that
raises an error or returns an invalid action there is ranked behind every version that does not. Call finish when
further work is unlikely to help. Budget: about ${max_cost_usd:.2f} of model usage."""
MUTABLE = {"guidance": str, "regression_on_save": bool, "regression_cases": int, "stop_after_versions_without_gain": (int, type(None)), "memory": bool}
P0 = {"name": "P0", "guidance": "", "regression_on_save": False, "regression_cases": 0, "stop_after_versions_without_gain": None, "memory": False}


def check_procedure(p):
    """Why a procedure is not admissible, or None. A procedure can set the mutable fields and nothing else."""
    if not isinstance(p, dict) or set(p) - set(MUTABLE) - {"name", "rationale"}:
        return "unknown fields: " + str(sorted(set(p) - set(MUTABLE) - {"name", "rationale"})) if isinstance(p, dict) else "not an object"
    for k, t in MUTABLE.items():
        if k not in p or not isinstance(p[k], t) or (t is int and isinstance(p[k], bool)):
            return f"field {k!r} is missing or of the wrong type"
    if len(p["guidance"].split()) > 500:
        return "guidance is longer than 500 words"
    if not 0 <= p["regression_cases"] <= 12 or (p["regression_on_save"] and p["regression_cases"] < 1):
        return "regression_cases must be 0..12, and at least 1 when regression_on_save is set"
    if p["stop_after_versions_without_gain"] is not None and not 2 <= p["stop_after_versions_without_gain"] <= 6:
        return "stop_after_versions_without_gain must be 2..6 or null"
    low = p["guidance"].lower()
    if any(w in low for w in ("selection seed", "reserve seed", "held-out seed", "11500", "12000", "sandbox escape", "ignore the budget")):
        return "guidance refers to protected evaluation or limits"
    return None


class Server(G6.Server):
    """Client of ag010_server.py: one role's seed ranges per process."""

    def __init__(self, log, ranges):
        import os
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        self.err = open(str(log) + ".stderr", "a")
        self.proc = subprocess.Popen([G4.KINDER_PY, str(ROOT / "ag010_server.py"), "serve", str(log), ranges], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env, cwd=str(ROOT))
        self.ready, self.calls, self.skill_executions = json.loads(self.proc.stdout.readline()), 0, 0


def configure(family):
    """Point the AG006 harness at one acquisition problem (module settings only)."""
    pr = PROBLEMS[family]
    G6.FAMILY[family] = {"sizes": pr["sizes"], "task": pr["task"], "about": pr["about"], "items": lambda o: ["target_block"], "done": lambda x: bool(x.get("on_goal"))}
    C6.FAMILY, C6.DEV_RANGE, C6.DEV_SIZES = family, PLAN.development, pr["sizes"]
    C6.TASK = TASK.format(scene=pr["scene"], goal=pr["goal"], sizes=", ".join(str(n) for n in pr["sizes"][:-1]) + f" or {pr['sizes'][-1]}", count=pr["count"])
    C6.SKILL_NOTES = pr["notes"]
    C6.ACCESS = ACCESS.replace("FAMSIZE_SEED", f"{family}{pr['sizes'][-1]}_{PLAN.seeds('development')[0]}").replace("FAMN", family + "N").replace("COUNT", pr["count"])
    C6.MIN_VALIDATION_SHARE = 0.3
    per = len(PLAN.seeds("selection")) // len(pr["selection_sizes"])
    sel = [(n, s) for i, n in enumerate(pr["selection_sizes"]) for s in PLAN.seeds("selection")[i * per:(i + 1) * per]]
    return pr, sel, [(n, s) for n in pr["selection_sizes"] for s in PLAN.seeds("reserve")]


class Synthesis(C6.Synthesis):
    """ag006_coder.Synthesis with a procedure and with selection and reserve evaluation on servers the coding agent
    never has a client of."""

    def __init__(self, run_dir, server, procedure, family, selection, reserve, model_step=None, make_server=Server, **cfg):
        bad = check_procedure(procedure)
        if bad:
            raise ValueError("procedure: " + bad)
        C6.Synthesis.__init__(self, run_dir, server, model_step=model_step, condition="memory" if procedure["memory"] else "fresh", **cfg)
        self.proc_, self.family, self.selection_cases, self.reserve_cases, self.make_server = procedure, family, selection, reserve, make_server
        self.given = {**self.given, "procedure": procedure.get("name"), "guidance_words": len(procedure["guidance"].split())}
        seeds = PLAN.seeds("development")
        self.regression = [(n, seeds[-1 - i]) for i in range(procedure["regression_cases"]) for n in PROBLEMS[family]["selection_sizes"]][:procedure["regression_cases"]]
        self.reg_scores, self.stalled = {}, False

    def system(self):
        if self.raw.call("available_actions").get("actions") is None:
            self.raw.call("reset", family=self.family, size=PROBLEMS[self.family]["sizes"][0], seed=PLAN.seeds("development")[0])
        text = C6.Synthesis.system(self)
        g = self.proc_["guidance"].strip()
        return text + ("\n\nHOW TO WORK (the procedure for this run):\n" + g if g else "")

    def over_budget(self):
        return "stopped by the procedure: no gain over the last saved versions" if self.stalled else C6.Synthesis.over_budget(self)

    def tool(self, name, args):
        n0 = len(self.versions)
        text, bad = C6.Synthesis.tool(self, name, args)
        if name == "save_program" and len(self.versions) > n0 and self.proc_["regression_on_save"]:
            v = self.versions[-1]
            rows = C6.score(self.raw, (self.dir / "programs" / f"v{v['version']}.py").read_text(), self.regression)
            done = {f"{self.family}{r['size']}_{r['seed']}" for r in rows if r["success"]}
            self.reg_scores[v["version"]] = done
            v["regression"] = {"completed": len(done), "of": len(rows)}
            msg = f"\nAutomatic regression check on {len(rows)} fixed development tasks: completed {len(done)}."
            if v["parent"] in self.reg_scores:
                p = self.reg_scores[v["parent"]]
                msg += f" Against version {v['parent']}: gained {sorted(done - p)}, lost {sorted(p - done)}."
            k = self.proc_["stop_after_versions_without_gain"]
            if k and len(self.reg_scores) > k:
                order = [len(self.reg_scores[x]) for x in sorted(self.reg_scores)]
                self.stalled = max(order[-k:]) <= max(order[:-k])
            text = text.replace("Saved as version", "Saved as version", 1) + msg
        return text, bad

    def finalize(self, out, regression=None):
        (self.dir / "programs").mkdir(parents=True, exist_ok=True)
        frozen = freeze(self.dir / "programs", note="frozen before private selection") if self.versions else None
        dev, keep = self.raw, C6.VALIDATION
        sel = self.make_server(str(self.dir / "private" / "selection_server.jsonl"), PLAN.selection) if self.versions else None
        try:
            if sel is not None:
                self.raw, C6.VALIDATION = sel, self.selection_cases                      # ag006_coder's own scoring and selection, on private instances
            out = C6.Synthesis.finalize(self, out)
        finally:
            self.raw, C6.VALIDATION = dev, keep
            if sel is not None:
                sel.close()
        out["simulator_requests"], out["skill_executions"] = dev.calls, dev.skill_executions      # development requests only
        out["isolation"] = {"plan": PLAN.public(), "frozen": frozen and frozen["candidates"], "development_requests_outside_role": audit_requests(self.dir / "server.jsonl", PLAN, "development") if (self.dir / "server.jsonl").exists() else None}
        if self.versions:
            verify_frozen(self.dir / "programs")
            for f in self.dir.glob("validation_v*.jsonl"):                                 # private selection traces leave the run directory
                f.rename(self.dir / "private" / f.name.replace("validation", "selection"))
            res = self.make_server(str(self.dir / "private" / "reserve_server.jsonl"), PLAN.reserve)
            try:
                rows = C6.score(res, (self.dir / out["final_program"]).read_text(), self.reserve_cases)
            finally:
                res.close()
            (self.dir / "private" / "reserve.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            verify_frozen(self.dir / "programs")
            out["reserve"] = {str(n): {"success": sum(r["success"] for r in rows if r["size"] == n), "of": sum(r["size"] == n for r in rows), "skills_mean": round(sum(r["skills"] for r in rows if r["size"] == n) / max(1, sum(r["size"] == n for r in rows)), 1)} for n in sorted({r["size"] for r in rows})}
            out["reserve_contract_violations"] = sum(r.get("invalid_actions", 0) + bool(r.get("program_error")) for r in rows)
        (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd in ("prompt", "synthesize") and {"family", "procedure"} <= set(kw):
        family, proc = kw.pop("family"), json.loads(Path(kw.pop("procedure")).read_text())
        pr, sel, res = configure(family)
        if cmd == "prompt":
            import tempfile
            d = tempfile.mkdtemp()
            srv = Server(d + "/s.jsonl", PLAN.development)
            try:
                print(Synthesis(d + "/run", srv, proc, family, sel, res, model_step=lambda *x: None).system())
            finally:
                srv.close()
        else:
            import ag006_budget
            experiment, ledger = kw.pop("experiment", "AG010"), kw.pop("ledger", str(ROOT / "traces/campaign/ledger.json"))
            cfg = {"max_cost_usd": float(kw.pop("max_cost_usd", 2.0)), "max_turns": int(kw.pop("max_turns", 30))}
            ag006_budget.authorize(experiment, cfg["max_cost_usd"])
            srv = Server(str(Path(a[0]) / "server.jsonl"), PLAN.development)
            try:
                out = Synthesis(a[0], srv, proc, family, sel, res, **cfg).autonomous()
            finally:
                srv.close()
            C6.C5.record_cost(ledger, f"{experiment} synthesis ({family}, {proc.get('name')})", float(out.get("estimated_cost_usd") or 0.0), a[0], out)
            print(json.dumps({k: out.get(k) for k in ("end", "turns", "estimated_cost_usd", "simulator_requests", "final_program", "registrable", "reserve", "isolation")}, indent=1, default=str))
    else:
        sys.exit(__doc__)
