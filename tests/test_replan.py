"""F029: shadow env from an arbitrary actual state, checker/execution parity mid-episode, closed-loop PlanFollower."""

import json

import pytest

from robot_agent.env import Faults, MockTabletopEnv
from robot_agent.loop import AgentLoop
from robot_agent.plan_check import PlanFollower, check_plan, mismatch, parse_plan, shadow_env, _scene
from robot_agent.skills import validate_call, verify
from test_plan_check import DELIVERY, FIN, OPEN, PK, PR, PX, STAGED, ops, task

D1 = Faults(perturb_while_holding=("cube_red", "cube_blue", *DELIVERY))  # the frozen F025 D1 disturbance
RECOVER = [PX("cube_red", 0.0, 0.0), PK("cube_blue"), PX("cube_blue", 0.3, 0.3), PK("cube_red"),
           PR("cube_red", "delivery"), FIN]


def live_prefix(n, faults=None):
    """A live env after executing the first n ops of STAGED through validate_call/execute/verify."""
    env = MockTabletopEnv(faults)
    s = env.reset(task(), seed=0)
    from robot_agent.plan_check import _tool_call
    for op in STAGED[:n]:
        tc = _tool_call(op, s)
        args = validate_call(tc.name, tc.args, s)
        out = env.execute(tc.name, args)
        after = env.observe()
        assert verify(tc.name, args, s, out, after) is None
        s = after
    return env, s


@pytest.mark.parametrize("n", range(6))
def test_shadow_reproduces_every_intermediate_state(n):
    env, s = live_prefix(n)
    sh = shadow_env(task(), s)
    assert _scene(sh.observe()) == _scene(s) and sh.observe().model_dump() == s.model_dump()
    assert sh is not env and sh.holding == env.holding and sh.open == env.open and sh.inside == env.inside


def test_holding_and_containment_are_preserved():
    _, s = live_prefix(4)  # open, pick blue, stage blue, pick red: red held, taken out of the box
    sh = shadow_env(task(), s).observe()
    assert sh.gripper.holding == "cube_red" and sh.objects["cube_red"].inside is None
    assert sh.objects["box"].open is True and sh.objects["cube_red"].pose.z == s.objects["cube_red"].pose.z
    _, s0 = live_prefix(0)
    assert shadow_env(task(), s0).observe().objects["cube_red"].inside == "box"


@pytest.mark.parametrize("n", range(6))
def test_mid_episode_check_matches_continuing_the_live_env(n):
    env, s = live_prefix(n)
    rest = STAGED[n:]
    chk = check_plan(ops(rest), task(), s)
    assert chk["valid"]
    from robot_agent.plan_check import _tool_call
    for k, op in enumerate(rest[:-1]):  # continue the actual env with the same ops
        tc = _tool_call(op, s)
        args = validate_call(tc.name, tc.args, s)
        env.execute(tc.name, args)
        s = env.observe()
        assert mismatch(chk["predicted_states"][k], s) is None
    assert _scene(s) == {k: chk["final_state"][k] for k in ("objects", "gripper")}


def test_mid_episode_check_does_not_touch_the_live_env():
    env, s = live_prefix(4)
    before, calls = env.observe().model_dump(), env.execute_calls
    check_plan(ops([PR("cube_red", "delivery"), FIN]), task(), s)
    check_plan(ops([PK("cube_blue"), FIN]), task(), s)
    assert env.observe().model_dump() == before and env.execute_calls == calls


def test_mid_episode_failure_reports_blockers_from_the_actual_state():
    _, s = live_prefix(4)
    s = s.model_copy(deep=True)
    s.objects["cube_blue"].pose.x, s.objects["cube_blue"].pose.y = DELIVERY  # as after the D1 disturbance
    r = check_plan(ops([PR("cube_red", "delivery"), FIN]), task(), s)
    assert (r["failure"]["code"], r["failure"]["blockers"]) == ("DESTINATION_OCCUPIED", ["cube_blue"])


def test_static_predictions_match_agentloop_states(tmp_path):
    chk = check_plan(ops(STAGED), task(), MockTabletopEnv().reset(task(), seed=0))
    f = PlanFollower([o.model_dump() for o in ops(STAGED)])
    loop = AgentLoop(MockTabletopEnv(), f, trace_dir=tmp_path)
    assert loop.run(task(), seed=0).success
    from robot_agent.world import WorldState
    for e in loop.tracer.events:
        if e["event"] == "tool_result" and e["call_id"] in f.issued and STAGED[f.issued[e["call_id"]]]["op"] != "finish":
            assert mismatch(chk["predicted_states"][f.issued[e["call_id"]]], WorldState.model_validate(e["world_state"])) is None


# ------------------------------------------------------------------ closed loop

class Source:
    """Hand-written plans, each verified by check_plan from the state the follower passes in."""

    def __init__(self, *plans):
        self.plans, self.calls = list(plans), []

    def __call__(self, state, reason):
        plan = self.plans.pop(0)
        chk = check_plan(ops(plan), task(), state)
        self.calls.append({"state": state, "reason": reason, "valid": chk["valid"]})
        return {"ops": [o.model_dump() for o in ops(plan)], "check": chk} if chk["valid"] else None


def run(tmp_path, follower, faults=None):
    env = MockTabletopEnv(faults)
    loop = AgentLoop(env, follower, trace_dir=tmp_path, max_turns=20)
    r = loop.run(task(), seed=0)
    return r, env, loop.tracer.events


def physical(ev):
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    return [(calls[e["call_id"]]["name"], e["ok"]) for e in ev if e["event"] == "tool_result"
            and calls[e["call_id"]]["name"] in ("open", "pick", "place")]


def test_d1_failure_triggers_one_replan_from_the_actual_state(tmp_path):
    src = Source(STAGED, RECOVER)
    f = PlanFollower(source=src, max_replans=1)
    r, env, ev = run(tmp_path, f, D1)
    assert r.success and env.perturbations and f.replans == 1
    first, second = src.calls
    assert first["reason"] is None and second["reason"]["trigger"] == "EXECUTION_FAILURE"
    assert (second["reason"]["step"], second["reason"]["code"]) == (4, "DESTINATION_OCCUPIED")
    st = second["state"]  # the fresh observation after the refusal: red still held, blue back in delivery
    assert st.gripper.holding == "cube_red" and st.objects["box"].open and st.objects["cube_red"].inside is None
    assert (st.objects["cube_blue"].pose.x, st.objects["cube_blue"].pose.y) == DELIVERY
    names = [c for c in [e for e in ev if e["event"] == "tool_call"]]
    assert [c["name"] for c in names].count("observe") == 2  # initial + the replan observation
    assert physical(ev) == [("open", True), ("pick", True), ("place", True), ("pick", True), ("place", False),
                            ("place", True), ("pick", True), ("place", True), ("pick", True), ("place", True)]


def test_unexpected_state_change_after_an_ok_step_triggers_replan(tmp_path):
    moved = Faults(perturb_at={3: ("cube_blue", 0.25, -0.1)})  # blue moved just before the pick of red executes
    src = Source(STAGED, [PR("cube_red", "delivery"), FIN])
    f = PlanFollower(source=src, max_replans=1)
    r, env, ev = run(tmp_path, f, moved)
    assert r.success and src.calls[1]["reason"]["trigger"] == "STATE_DEVIATION"
    assert src.calls[1]["reason"]["step"] == 3 and src.calls[1]["state"].gripper.holding == "cube_red"


def test_verification_failure_stops_without_fallback(tmp_path):
    f = PlanFollower(source=Source([OPEN, PK("cube_red"), PR("cube_red", "delivery"), FIN]), max_replans=1)
    r, env, ev = run(tmp_path, f)
    assert not r.success and r.reason == "llm_stopped" and env.execute_calls == 0
    assert f.stopped["why"] == "VERIFICATION_FAILED"


def test_replan_budget_is_enforced(tmp_path):
    f = PlanFollower(source=Source(STAGED, RECOVER), max_replans=0)
    r, env, ev = run(tmp_path, f, D1)
    assert not r.success and f.stopped["why"] == "REPLAN_BUDGET_EXHAUSTED" and f.replans == 0
    assert env.execute_calls == 5  # stopped at the refusal; nothing executed afterwards


def test_failed_replan_verification_stops_mid_episode(tmp_path):
    bad = [PR("cube_red", "delivery"), FIN]  # blue is back in delivery: rejected by the checker
    f = PlanFollower(source=Source(STAGED, bad), max_replans=1)
    r, env, ev = run(tmp_path, f, D1)
    assert not r.success and f.stopped["why"] == "VERIFICATION_FAILED" and env.execute_calls == 5
