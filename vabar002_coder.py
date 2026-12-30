#!/usr/bin/env python3
"""VABAR-002 Phase B: acquisition of a wrench-hanging program by a coding agent, black box, privileged functional
geometry, all reference solutions withheld. The synthesis loop, tools, sandbox, budget enforcement, selection rule and
three-way isolation are those of ag006_coder.py / ag010_coder.py with the ORIGINAL procedure (P0), unchanged. What
differs is the problem (prompt, skill server) and the evaluation runtime: every scored episode (the agent's
test_program, private selection, reserve) runs under ag012_runtime's deadlines, with one set of frozen limits.

  uv run python vabar002_coder.py prompt                                         the agent's whole briefing (no model call)
  uv run python vabar002_coder.py reference <program.py> <out_dir>               a withheld reference on selection and reserve (no model call)
  uv run --extra claude python vabar002_coder.py synthesize <run_dir>            one paid acquisition under the budget guard"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_blackbox as B  # noqa: E402
import ag004_agent as G4  # noqa: E402
import ag006_agent as G6  # noqa: E402
import ag006_coder as C6  # noqa: E402
import ag010_coder as C10  # noqa: E402
import ag012_runtime as RT  # noqa: E402
import vabar002_runner as VR  # noqa: E402
from robot_agent.deadlines import Deadline, suite_cost  # noqa: E402
from robot_agent.isolation import SeedPlan  # noqa: E402

FAMILY, EXPERIMENT = "wrench", "VABAR002"
PLAN = SeedPlan(development="1000-1011", selection="2000-2005", reserve="3000-3011")          # docs/vabar_002/split.json
# Frozen limits (docs/vabar_002/protocol.json). The same values serve both acquisitions and every evaluation stage.
LIMITS = {"op_timeout_s": VR.OP_TIMEOUT_S, "episode_s": 300.0, "max_decisions": 150, "max_episode_steps": 6000, "test_suite_s": 900.0, "evaluation_s": 8 * 3600.0,
          "run_cap_usd": 4.0, "max_cost_usd": 3.6, "max_turns": 60, "max_wall_s": 3 * 3600, "max_cell_s": 300.0, "max_test_scenarios_per_call": 6, "max_skill_executions": 60000}
TASK = """\
You are writing a reusable program tool for a robot agent. The scene is a 3D workcell with gravity and contact physics.
Two six-joint arms with parallel-jaw grippers stand at a table: `arm0` (left) and `arm1` (right). A wrench, `wrench_1`,
lies on the table; it has a ring at one end. A hook, `wrench_hook_1`, is fixed in the scene.
The task: hang the wrench on the hook by its ring and let go of it. The benchmark's evaluator alone decides. It needs
all of the following to hold together for 1 second: the ring encloses the hook, the wrench presses on the hook, the
wrench is almost still, and both hands are well clear of the wrench.

The robot acts only through parameterized SKILLS. A motion skill runs to its end in the simulator. A `query_` skill
moves nothing and answers a question. The status of a skill is "completed" when it ran to its end, whether or not it
achieved anything (read its `result` and the next observation), "failed" when it could not be carried out, and
"operation_timeout" when it ran for more than {op_timeout_s:.0f} seconds of wall-clock: then the episode is ended.

{{skills}}

`objects` are object names from the observation. `params` must lie in the declared ranges; values outside are rejected
as invalid. The declared ranges are the skill library's own; not every declared value need be useful.

Conventions: one world frame, metres, z up. A pose is seven numbers x, y, z, qw, qx, qy, qz (a unit quaternion, scalar
first). An arm's pose is that of its tool-centre frame (query_gripper and query_arm describe the hand and the arm).

Deliverable: Python source defining

    class SkillApproach:
        def reset(self, task): ...                  # called once per episode with the first observation
        def act(self, observation, last_result):    # called before every skill
            return {{"skill": name, "objects": [...], "params": [...]}}        # or {{"stop": True, "reason": "..."}}

`last_result` is None at first, then {{"status", "steps", "action"}} of your previous skill, with "result" when the
skill returned one ("status" is "completed", "failed", "invalid", "operation_timeout" or "episode_over"). The program
must work for scenes it has never seen: the wrench lies at other places on the table. It is scored with NO simulator
access: it sees observations and results only, and every action it returns is checked against the skill signatures
and executed by the system. It may import only: {{imports}}. An episode ends when the task is achieved, after
{max_episode_steps} simulator steps, after {max_decisions} decisions (queries count), or after {episode_s:.0f} seconds of wall-clock.
Simulator steps pass only while a skill runs: a query costs at most a few, thinking costs none.

An observation is a dict:
  objects        {{name: {{...}}}}  "arm0", "arm1": type "arm", x, y, z, qw, qx, qy, qz, gripper_position (as the robot reports it);
                 "wrench_1": type "tool", category, x, y, z, qw, qx, qy, qz (its body frame)
  features       where the parts the task is stated over are now, in the world frame:
                 "wrench_1.ring": center, normal, inner_r;  "wrench_hook_1.shank": axis (the two end points of the bar), radius
  goal_feedback  the evaluator's current measurements (empty before the first simulator step): encloses, offset,
                 clearance, force, speed, distance (of the nearer hand), held_s, hold_progress
  goal_met, steps_used, steps_left, done
{{access}}"""
ACCESS = """
During development you have a black-box simulator client `sim` inside run_python (development tasks only):
  sim.scenarios()                         -> {"scenarios": [task ids such as "wrench1_1000"], "skills": [...]}
  sim.reset(task_id)                      -> observation
  sim.observe()                           -> observation
  sim.execute_skill(skill, {"objects": [...], "params": [...]})   -> {"status", "steps", "result", "observation"}
  sim.check_skill(...)                    -> not available: this system has no feasibility check
You cannot see how the simulator or the skills are implemented. Find out what you need by experiment.
Costs: a reset takes about a second; a query a fraction of a second; a motion up to about ten seconds.
One run_python call may run for up to {max_cell_s} seconds; if it runs longer the session is ended and its variables
are lost. Every tool result ends with the budgets used.

Save versions with save_program as you go (you may be stopped at any time); give `parent` (the version it was derived
from) and `hypothesis` (what this version is meant to fix or test). test_program scores a saved version on development
tasks exactly as a frozen program is scored. The final program is chosen by the harness from ALL saved versions on
tasks you cannot see: most episodes completed, then fewer skills per episode, then the earlier version; a version that
raises an error or returns an invalid action there is ranked behind every version that does not. Call finish when
further work is unlikely to help. Budget: about ${max_cost_usd:.2f} of model usage."""
WITHHELD = ("vabar002_witness_program.py", "the benchmark's scripted routine (tasks/tool_hanging/routine.py)", "the benchmark's reference graphs", "the suite's planning tools and its grasp-station table",
            "every diagnostic and probe of Phase A (../external/vabar_study/dev)", "docs/vabar_001_adapter_study.md, docs/vabar_002_phase_a.md, docs/vabar_feasibility.md", "selection and reserve instances and everything measured on them")


class Server(VR.Server):
    """One role's index ranges per process, always with the frozen operation limit."""

    def __init__(self, log, ranges):
        VR.Server.__init__(self, log, ranges, LIMITS["op_timeout_s"])
        if self.ready.get("op_timeout_s") != LIMITS["op_timeout_s"] or self.ready.get("suite_tools") is not False:
            self.close()
            raise RuntimeError("the skill server does not run with the frozen limits")


class Loaded:
    """A frozen program in its own sandbox (no simulator, no network, no host files), for ag012_runtime."""

    def __init__(self, code):
        self.s = G4.SkillSession(sim=None)
        self.err = self._safe(lambda: self.s.load(code))

    def _safe(self, f):
        try:
            return f()
        except B.SandboxError as e:
            return f"sandbox: {e}"

    def reset(self, obs):
        return self.err or self._safe(lambda: self.s.reset(obs))

    def act(self, obs, last):
        try:
            return self.s.act(obs, last)
        except B.SandboxError as e:
            return None, f"sandbox: {e}"

    def close(self):
        self.s.close()


CLOCK = {"deadline": None, "suite_s": None}          # the deadline scored suites run under: the acquisition's, then the evaluation's


def score(server, code, cases):
    """Episodes of a frozen program under the frozen deadlines. Episodes not run before a deadline stay in the rows as
    not completed. The fields ag006_coder's selection reads are always present."""
    suite_s = CLOCK["suite_s"] or LIMITS["episode_s"] * len(cases)
    rows = RT.run_suite(server, lambda: Loaded(code), VR.check, FAMILY, cases, CLOCK["deadline"] or Deadline(LIMITS["evaluation_s"]), suite_s, LIMITS["episode_s"])
    return [{"skills": 0, "invalid_actions": 0, "program_error": None, "decisions": 0, **r} for r in rows]


def configure():
    """Point the AG006/AG010 harness at this problem (module settings only)."""
    G6.FAMILY[FAMILY] = {"sizes": (1,), "task": lambda n: "hang the wrench on the hook by its ring", "about": "", "items": lambda o: ["wrench_1"], "done": lambda x: False}
    C10.PROBLEMS[FAMILY] = {"sizes": (1,), "selection_sizes": (1,)}
    C10.PLAN, C6.FAMILY, C6.DEV_RANGE, C6.DEV_SIZES, C6.MIN_VALIDATION_SHARE, C6.score = PLAN, FAMILY, PLAN.development, (1,), 0.3, score
    C6.TASK, C6.ACCESS = TASK.format(**LIMITS), ACCESS
    RT.MAX_DECISIONS_FACTOR = LIMITS["max_decisions"] // 3                                      # ag012_runtime ends an episode at factor x (size + 2) decisions
    return [(1, s) for s in PLAN.seeds("selection")], [(1, s) for s in PLAN.seeds("reserve")]


class Synthesis(C10.Synthesis):
    def __init__(self, run_dir, server, selection, reserve, model_step=None, make_server=Server, ledger=None, **cfg):
        cfg = {**{k: LIMITS[k] for k in ("max_cost_usd", "max_turns", "max_wall_s", "max_cell_s", "max_test_scenarios_per_call", "max_skill_executions")}, **cfg}
        C10.Synthesis.__init__(self, run_dir, server, C10.P0, FAMILY, selection, reserve, model_step=model_step, make_server=make_server, **cfg)
        self.ledger, self.booked = ledger, None
        CLOCK["deadline"], CLOCK["suite_s"] = Deadline(self.cfg["max_wall_s"]), LIMITS["test_suite_s"]

    def system(self):
        acts = self.raw.call("available_actions").get("actions")
        if acts is None:
            self.raw.call("reset", family=FAMILY, size=1, seed=PLAN.seeds("development")[0])
            acts = self.raw.call("available_actions")["actions"]
        C6.SKILL_NOTES = {a["skill"]: a["doc"] for a in acts}
        return C10.Synthesis.system(self)

    def tool(self, name, args):
        if name != "test_program":
            return C10.Synthesis.tool(self, name, args)
        self.counts[name] = self.counts.get(name, 0) + 1
        v, ids = args.get("version", len(self.versions)), [s for s in args.get("scenarios") or [] if s in self.server.ids][: self.cfg["max_test_scenarios_per_call"]]
        if not self.versions:
            text, bad = "No program has been saved yet.", True
        elif not (isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= len(self.versions)):
            text, bad = f"No version {v!r}; saved versions: {[x['version'] for x in self.versions]}", True
        elif not ids:
            text, bad = f"Give development task ids such as {self.server.ids[0]} (at most {self.cfg['max_test_scenarios_per_call']} per call).", True
        else:
            rows = score(self.raw, (self.dir / "programs" / f"v{v}.py").read_text(), [(1, int(t.split("_")[1])) for t in ids])
            keep = ("success", "end", "decisions", "skills", "invalid_actions", "operation_timeouts", "program_error", "wall_s")
            for t, r in zip(ids, rows):
                rec = {"origin": "agent test_program", "scenario": t, "program_version": v, "success": r["success"], "failure_class": None if r["success"] else r["end"], "skills": r.get("skills")}
                self.versions[v - 1]["tests"].append(rec)
                self.tests.write(json.dumps(rec) + "\n")
            self.tests.flush()
            text, bad = json.dumps({"version": v, "completed": sum(r["success"] for r in rows), "of": len(rows), "rows": [{"task": t, **{k: r.get(k) for k in keep}} for t, r in zip(ids, rows)]}), False
        return text + (f"\n[used: ${self.cost:.2f} of ${self.cfg['max_cost_usd']:.2f}; {self.raw.calls} simulator requests; {int(time.time() - self.t0)} s of {int(self.cfg['max_wall_s'])} s]"), bad

    def finalize(self, out, regression=None):
        if self.ledger and self.booked is None:                      # booked when the conversation ends, before the long private evaluation
            self.booked = C6.C5.record_cost(self.ledger, f"{EXPERIMENT} synthesis (wrench hanging, P0)", float(out.get("estimated_cost_usd") or 0.0), str(self.dir), out)
        CLOCK["deadline"], CLOCK["suite_s"] = Deadline(LIMITS["evaluation_s"]), None          # private evaluation: its own deadline, the same per-episode limits
        out["limits_frozen"] = LIMITS
        out = C10.Synthesis.finalize(self, out)
        if out.get("selection"):
            out["selection"]["suite"] = f"private selection instances: {len(self.selection_cases)} episodes"
        priv = self.dir / "private"
        if priv.exists():                                             # also rewrites the record with the corrected suite label
            out["evaluation_cost"] = {f.stem: suite_cost([json.loads(x) for x in f.read_text().splitlines()]) for f in sorted(priv.glob("selection_v*.jsonl")) + sorted(priv.glob("reserve.jsonl"))}
            (self.dir / "synthesis.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
        return out


def reference(program, out_dir):
    """A withheld reference program on the selection and the reserve instances, in the same sandbox, under the same
    limits and scoring as a generated candidate. Run only after everything is frozen; results stay with the harness."""
    sel, res = configure()
    CLOCK["deadline"], CLOCK["suite_s"] = Deadline(LIMITS["evaluation_s"]), None
    out, code = Path(out_dir), Path(program).read_text()
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for role, cases in (("selection", sel), ("reserve", res)):
        srv = Server(str(out / f"{role}_server.jsonl"), PLAN.ranges(role))
        try:
            rows = score(srv, code, cases)
        finally:
            srv.close()
        (out / f"{role}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        summary[role] = {"completed": sum(r["success"] for r in rows), "of": len(rows), **suite_cost(rows)}
    (out / "summary.json").write_text(json.dumps({"program": str(program), "limits": LIMITS, **summary}, indent=1) + "\n")
    return summary


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "prompt" and not a:
        import tempfile
        sel, res = configure()
        d = tempfile.mkdtemp()
        srv = Server(d + "/s.jsonl", PLAN.development)
        try:
            print(Synthesis(d + "/run", srv, sel, res, model_step=lambda *x: None).system())
        finally:
            srv.close()
    elif cmd == "reference" and len(a) == 2:
        print(json.dumps(reference(a[0], a[1]), indent=1))
    elif cmd == "synthesize" and len(a) == 1:
        import ag006_budget
        sel, res = configure()
        ag006_budget.authorize(EXPERIMENT, LIMITS["run_cap_usd"])
        srv = Server(str(Path(a[0]) / "server.jsonl"), PLAN.development)
        try:
            out = Synthesis(a[0], srv, sel, res, ledger=str(ROOT / "traces/campaign/ledger.json")).autonomous()
        finally:
            srv.close()
        print(json.dumps({k: out.get(k) for k in ("end", "turns", "estimated_cost_usd", "wall_s", "simulator_requests", "final_program", "registrable", "reserve", "isolation")}, indent=1, default=str))
    else:
        sys.exit(__doc__)
