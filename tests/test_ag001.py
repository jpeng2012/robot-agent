"""AG001: the common tool contract, the planner as a tool, the coding-agent tool with a MOCKED generator (no API call),
sandboxed validation, the bounded repair loop, budgets, the registry, and the trajectory export."""
import json
import shutil
from pathlib import Path

import pytest

from robot_agent import agent_tools as T, coding_agent as C, helper_sandbox as H, helper_validation as V
from robot_agent.env import MockTabletopEnv
from robot_agent.goals import InRegion, TaskSpec
from robot_agent.llm import ScriptedLLM, call
from robot_agent.loop import AgentLoop
from robot_agent.plan_check import PlanFollower
from robot_agent.world import REGION_HALF

bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
REFERENCE = (Path(__file__).resolve().parents[1] / "ag001_reference_helper.py").read_text()
BAD = "def plan(problem):\n    return {'status': 'ok', 'plan': [{'op': 'finish'}]}\n"
G = [{"object_id": "cube_a", "region": "r2"}, {"object_id": "cube_b", "region": "r1"}]


def task(container=True):
    layout = {"r1": ("target_region", -0.30, 0.20), "r2": ("target_region", 0.00, 0.20), "cube_b": ("cube", 0.00, 0.20),
              "cube_a": ("cube", 0.30, -0.25) if container else ("cube", -0.30, 0.20)}
    cont = {}
    if container:
        layout["box"] = ("container", 0.30, -0.25)
        cont = {"box": {"open": False, "contents": ["cube_a"]}}
    return TaskSpec(name="t", instruction="Put cube_a in r2 and cube_b in r1.", layout=layout, containers=cont,
                    goal=[InRegion(obj=g["object_id"], region=g["region"], half_x=REGION_HALF, half_y=REGION_HALF) for g in G])


def ctx(t, episode=None):
    return T.ToolContext(task=t, state=MockTabletopEnv().reset(t, 0), episode={} if episode is None else episode)


class Gen:
    """A stand-in generator: returns the given sources in turn, with a fixed token usage."""

    def __init__(self, *sources, usage=(3000, 1500)):
        self.sources, self.calls, self.histories, self.usage = list(sources), 0, [], usage

    def prompt_chars(self, request, history):
        return 8000

    def __call__(self, request, history):
        self.histories.append([h["feedback"] for h in history])
        code = self.sources[min(self.calls, len(self.sources) - 1)]
        self.calls += 1
        return {"code": code, "tool_name": "plan", "purpose": "test helper", "limitations": "", "model": "claude-opus-5-5", "request_id": f"req_{self.calls}",
                "usage": {"input_tokens": self.usage[0], "output_tokens": self.usage[1]}, "stop_reason": "end_turn"}


def agent(tmp_path, gen, **cfg):
    return C.CodingAgent(C.CodingConfig(registry_dir=str(tmp_path / "registry"), ledger_path=str(tmp_path / "ledger.json"), **cfg), generate=gen)


def failed_plan(c):
    return T.plan_rearrangement_tool().run({"goals": G}, c)


# ------------------------------------------------------------------ the contract and the planner tool
def test_the_planner_tool_plans_a_swap_and_reports_the_container_gap_as_a_structured_failure():
    ok = T.plan_rearrangement_tool().run({"goals": G}, ctx(task(container=False)))
    assert ok["status"] == "ok" and ok["output"]["plan"][-1] == {"op": "finish"} and ok["output"]["staging_moves"] == 1 and ok["error"] is None
    assert set(ok) == {"tool", "status", "output", "error", "latency_ms", "cost_usd", "artifacts"}
    c = ctx(task())
    bad = failed_plan(c)
    assert bad["status"] == "failed" and bad["error"]["code"] == "UNSUPPORTED_GEOMETRY" and c.episode["planning_failures"][0]["state_key"] == T.state_key(c.state)
    assert T.plan_rearrangement_tool().run({"goals": "cube_a"}, c)["error"]["code"] == "INVALID_ARGS"      # malformed arguments never raise


def test_the_reserved_world_model_and_rl_interfaces_are_specified_and_not_registered(tmp_path):
    assert T.WORLD_MODEL_PREDICT["input_schema"]["required"] == ["scene_belief", "candidate_actions", "horizon"] and "not implemented" in T.RL_POLICY_SUGGEST["status"]
    loop = AgentLoop(MockTabletopEnv(), ScriptedLLM([]), trace_dir=tmp_path, extra_tools=[T.plan_rearrangement_tool()])
    assert list(loop.extra_tools) == ["plan_rearrangement"]


def test_the_loop_dispatches_an_extra_tool_without_touching_the_environment(tmp_path):
    env = MockTabletopEnv()
    loop = AgentLoop(env, ScriptedLLM([[call("plan_rearrangement", goals=G)]]), trace_dir=tmp_path, extra_tools=[T.plan_rearrangement_tool()])
    loop.run(task(container=False), 0)
    ev = loop.tracer.events
    res = next(e for e in ev if e["event"] == "agent_tool")
    assert res["result"]["status"] == "ok" and env.execute_calls == 0 and next(e for e in ev if e["event"] == "tool_result")["ok"] is True
    assert "plan_rearrangement" in ev[0]["available_tools"] and not AgentLoop(env, ScriptedLLM([]), trace_dir=tmp_path).extra_tools      # default: unchanged


# ------------------------------------------------------------------ sandbox and validation
@bwrap
def test_the_reference_helper_passes_every_unit_problem_and_hostile_sources_never_run_or_pass():
    c = ctx(task())
    rep = V.validate(REFERENCE, c.task, G, c.state)
    assert rep["approved"] and len(rep["unit"]) == 13 and all(u["ok"] for u in rep["unit"])
    assert {"op": "open", "container_id": "box"} in rep["candidate_plan"] and rep["candidate_plan"][-1] == {"op": "finish"}
    for src in ("import os\ndef plan(problem):\n    return {'status': 'ok'}", "def plan(problem):\n    return open('/etc/passwd').read()",
                "def plan(problem):\n    return problem.__class__", "class A:\n    pass\ndef plan(problem):\n    return {}", "def plan(a, b):\n    return {}",
                "def plan(problem):\n    return {'status': move_ee([0, 0, 0])}"):
        r = V.validate(src, c.task, G, c.state)
        assert not r["approved"] and r["level_failed"] == 1 and r["unit"] == [], src
    assert H.run_helper("def plan(p):\n    return {'s': observe_scene()}", [{}])[0]["robot_api_attempts"] == 1          # denied by the host even past the static gate
    slow = H.run_helper("def plan(p):\n    while True:\n        pass", [{}, {}], {"cell_timeout_s": 0.5})
    assert "wall time" in slow[0]["error"] and slow[1]["output"] is None
    assert not V.validate(BAD, c.task, G, c.state)["approved"] and V.validate(BAD, c.task, G, c.state)["level_failed"] == 2


def test_the_problem_holds_only_what_the_agent_observed_and_stated():
    c = ctx(task())
    p = V.problem_from(G, c.state)
    assert set(p) == {"cubes", "regions", "containers", "holding", "goals", "constraints"} and p["cubes"]["cube_a"]["inside"] == "box" and p["containers"]["box"]["open"] is False
    assert p["goals"] == G and "goal" not in json.dumps(p["constraints"]) and all(abs(x - (-0.30)) >= 0.065 or abs(y - 0.20) >= 0.065 for x, y in p["constraints"]["staging_candidates"])


# ------------------------------------------------------------------ the coding-agent tool
@bwrap
def test_a_call_needs_a_planner_failure_then_returns_a_validated_plan_that_the_skills_execute(tmp_path):
    gen = Gen(REFERENCE)
    a = agent(tmp_path, gen)
    t = task()
    c = ctx(t)
    refused = a.tool().run({"objective": "x", "goals": G}, c)
    assert refused["status"] == "refused" and refused["error"]["code"] == "PREREQUISITE" and gen.calls == 0
    failed_plan(c)
    r = a.tool().run({"objective": "plan with the closed box", "goals": G}, c)
    out = r["output"]
    assert r["status"] == "ok" and out["status"] == "validated" and out["artifact_id"].startswith("helper_") and gen.calls == 1 and r["artifacts"] == [out["artifact_id"]]
    assert r["cost_usd"] == pytest.approx((3000 * 4 + 1500 * 20) / 1e6) and out["validation"]["unit_passed"] == 13
    env = MockTabletopEnv()
    res = AgentLoop(env, PlanFollower(plan=out["candidate_plan"]), trace_dir=tmp_path).run(t, 0)          # the proposal, through the ordinary skills
    assert res.success and res.reason == "goal_met"
    again = a.tool().run({"objective": "x", "goals": G}, c)
    assert again["status"] == "refused" and again["error"]["code"] == "REPEATED_REQUEST" and gen.calls == 1


@bwrap
def test_a_rejected_helper_is_repaired_with_the_validators_feedback_within_the_limit(tmp_path):
    gen = Gen(BAD, REFERENCE)
    a = agent(tmp_path, gen)
    c = ctx(task())
    failed_plan(c)
    r = a.tool().run({"objective": "x", "goals": G}, c)
    assert r["output"]["status"] == "validated" and gen.calls == 2 and gen.histories[0] == [] and "Unit problems failed" in gen.histories[1][0]
    g = a.calls[-1]["generations"]
    assert [x["approved"] for x in g] == [False, True] and g[0]["level_failed"] == 2 and a.calls[-1]["api_cost_usd"] == pytest.approx(2 * 0.042)
    never = Gen(BAD)
    b = agent(tmp_path / "b", never, max_repair_attempts=1)
    c2 = ctx(task())
    failed_plan(c2)
    r2 = b.tool().run({"objective": "x", "goals": G}, c2)
    assert r2["status"] == "failed" and r2["output"]["status"] == "rejected" and never.calls == 2 and r2["output"]["candidate_plan"] is None and not (tmp_path / "b" / "registry").exists()


@bwrap
def test_a_validated_helper_is_reused_on_a_related_task_without_another_generation(tmp_path):
    gen = Gen(REFERENCE)
    a = agent(tmp_path, gen)
    c = ctx(task())
    failed_plan(c)
    first = a.tool().run({"objective": "x", "goals": G}, c)["output"]
    t2 = task()
    t2.layout["cube_c"] = ("cube", -0.30, 0.20)                                     # a related task: one more cube, in r1
    c2 = ctx(t2)
    failed_plan(c2)
    second = a.tool().run({"objective": "x", "goals": G}, c2)
    assert second["output"]["reused"] and second["output"]["artifact_id"] == first["artifact_id"] and gen.calls == 1 and second["cost_usd"] == 0.0
    idx = json.loads((tmp_path / "registry" / "index.json").read_text())[first["artifact_id"]]
    assert idx["stats"]["reuse_count"] == 1 and idx["content_sha256"] == V.source_hash(REFERENCE) and idx["status"] == "validated" and idx["generation"]["model"] == "claude-opus-5-5"
    (tmp_path / "registry" / f"{first['artifact_id']}.py").write_text(BAD)          # a changed file is not the validated artifact
    assert a.registry.source(idx) is None


@bwrap
def test_budgets_return_structured_results_and_never_overrun(tmp_path):
    def call_with(a):
        c = ctx(task())
        failed_plan(c)
        return a.tool().run({"objective": "x", "goals": G}, c), c
    r, _ = call_with(agent(tmp_path / "1", Gen(REFERENCE), max_cost_per_request_usd=0.01))
    assert r["status"] == "refused" and r["output"]["status"] == "budget_exhausted" and r["error"]["code"] == "REQUEST_COST_LIMIT" and r["cost_usd"] == 0.0
    a = agent(tmp_path / "2", Gen(REFERENCE), max_monthly_budget_usd=1.0)
    a.ledger.add(0.99)
    assert call_with(a)[0]["error"]["code"] == "MONTHLY_BUDGET"
    assert call_with(agent(tmp_path / "3", Gen(REFERENCE), model="some-unpriced-model"))[0]["error"]["code"] == "UNKNOWN_PRICE"
    ok, _ = call_with(agent(tmp_path / "4", Gen(REFERENCE), max_cost_per_request_usd=0.01, allow_over_limit=True))      # explicit approval only
    assert ok["output"]["status"] == "validated"
    b = agent(tmp_path / "5", Gen(BAD), max_calls_per_episode=1, max_repair_attempts=0)
    r1, c = call_with(b)
    c.state.objects["cube_b"].pose.x += 0.001                                       # new evidence: the situation changed
    failed_plan(c)
    assert r1["output"]["status"] == "rejected" and b.tool().run({"objective": "x", "goals": G}, c)["error"]["code"] == "EPISODE_CALL_LIMIT"
    assert C.estimate_cost("claude-opus-5-5", {"input_tokens": 1_000_000, "output_tokens": 0}) == 4.0 and C.estimate_cost("unknown", {}) is None


def test_without_isolation_or_credentials_the_tool_reports_unavailable_and_runs_nothing(tmp_path, monkeypatch):
    c = ctx(task())
    failed_plan(c)
    monkeypatch.setattr(H, "run_helper", lambda *a, **k: (_ for _ in ()).throw(H.SandboxUnavailable("no bwrap")))
    r = agent(tmp_path, Gen(REFERENCE)).tool().run({"objective": "x", "goals": G}, c)
    assert r["status"] == "unavailable" and r["error"]["code"] == "SANDBOX_UNAVAILABLE" and r["output"]["candidate_plan"] is None
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(C.ClaudeGenerator, "available", lambda self: "no Claude API credentials")
    c2 = ctx(task())
    failed_plan(c2)
    r2 = C.CodingAgent(C.CodingConfig(registry_dir=str(tmp_path / "r"), ledger_path=str(tmp_path / "l.json"))).tool().run({"objective": "x", "goals": G}, c2)
    assert r2["status"] == "unavailable" and r2["error"]["code"] == "CODING_AGENT_UNAVAILABLE" and not (tmp_path / "l.json").exists()


@bwrap
def test_an_episode_exports_rl_compatible_steps_with_tools_costs_and_the_final_reward(tmp_path):
    a = agent(tmp_path, Gen(REFERENCE))
    turns = [[call("plan_rearrangement", goals=G)], [call("coding_agent", objective="x", goals=G)]]
    env = MockTabletopEnv()
    loop = AgentLoop(env, ScriptedLLM(turns), trace_dir=tmp_path, extra_tools=[T.plan_rearrangement_tool(), a.tool()])
    loop.run(task(), 0)
    steps = T.trajectory_steps(loop.tracer.events)
    assert [s["selected_tool"] for s in steps] == ["plan_rearrangement", "coding_agent"] and set(steps[0]) == {"observation", "available_tools", "selected_tool", "tool_arguments", "tool_result", "cost", "reward", "done"}
    assert steps[1]["cost"]["api_cost_usd"] == pytest.approx(0.042) and steps[1]["tool_result"]["tool"]["output"]["status"] == "validated" and steps[0]["observation"]["objects"]["cube_a"]["inside"] == "box"
    assert steps[-1]["done"] and steps[-1]["reward"] == 0.0 and "coding_agent" in steps[0]["available_tools"]          # the scripted episode stops before acting
