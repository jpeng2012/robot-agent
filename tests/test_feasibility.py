"""F027: read-only feasibility query (feasibility.check and the opt-in check_feasibility tool)."""

import itertools

import pytest

from robot_agent import feasibility
from robot_agent.env import MockTabletopEnv
from robot_agent.feasibility import FeasibilityArgs, check
from robot_agent.goals import InRegion, TaskSpec
from robot_agent.llm import ScriptedLLM, call
from robot_agent.loop import AgentLoop
from robot_agent.skills import OpenArgs, PickArgs, PlaceArgs, tool_schemas, validate_call
from robot_agent.world import REGION_HALF, Failure

BOX, DELIVERY, STAGE = (0.10, -0.20), (-0.20, 0.20), (0.20, 0.20)


def task():
    return TaskSpec(name="f027", instruction="Put the red cube in the delivery region.",
                    layout={"box": ("container", *BOX), "cube_red": ("cube", *BOX), "cube_blue": ("cube", *DELIVERY),
                            "delivery": ("target_region", *DELIVERY)},
                    goal=[InRegion(obj="cube_red", region="delivery", half_x=REGION_HALF, half_y=REGION_HALF)],
                    containers={"box": {"open": False, "contents": ["cube_red"]}})


def q(**kw):
    return FeasibilityArgs.model_validate(kw)


def fresh():
    env = MockTabletopEnv()
    env.reset(task(), seed=0)
    return env


def test_occupied_destination_reports_the_blocker_before_red_is_held():
    r = check(fresh().observe(), q(action="place", object_id="cube_red", target="delivery"))
    assert (r["feasible"], r["executable_now"], r["blockers"]) == (False, False, ["cube_blue"])
    assert r["reasons"] == ["destination_occupied", "not_holding_object"]


def test_closed_container_blocks_pick_and_open_is_executable():
    s = fresh().observe()
    r = check(s, q(action="pick", object_id="cube_red"))
    assert (r["feasible"], r["executable_now"], r["reasons"], r["blockers"]) == (False, False, ["container_closed"], ["box"])
    r = check(s, q(action="open", object_id="box"))
    assert (r["feasible"], r["executable_now"], r["reasons"], r["blockers"]) == (True, True, [], [])


def test_answers_change_after_objects_move():
    env = fresh()
    env.execute("open", OpenArgs(container_id="box"))
    assert check(env.observe(), q(action="pick", object_id="cube_red"))["executable_now"] is True
    env.execute("pick", PickArgs(object_id="cube_blue", x=-0.2, y=0.2))
    r = check(env.observe(), q(action="pick", object_id="cube_red"))  # world allows it; the gripper is full
    assert (r["feasible"], r["executable_now"], r["reasons"], r["robot_holding"]) == (True, False, ["gripper_full"], "cube_blue")
    r = check(env.observe(), q(action="place", object_id="cube_red", target="delivery"))
    assert (r["feasible"], r["blockers"]) == (True, [])  # blue is held, so the region is free
    env.execute("place", PlaceArgs(x=STAGE[0], y=STAGE[1]))
    r = check(env.observe(), q(action="place", object_id="cube_red", target="delivery"))
    assert (r["feasible"], r["executable_now"], r["reasons"]) == (True, False, ["not_holding_object"])
    env.execute("pick", PickArgs(object_id="cube_red", x=0.1, y=-0.2))
    r = check(env.observe(), q(action="place", object_id="cube_red", target="delivery"))
    assert (r["feasible"], r["executable_now"], r["reasons"], r["blockers"]) == (True, True, [], [])


def test_free_and_overlapping_coordinates():
    env = fresh()
    s = env.observe()
    assert check(s, q(action="place", object_id="cube_blue", x=0.3, y=0.3))["feasible"] is True
    r = check(s, q(action="place", object_id="cube_blue", x=0.11, y=-0.19))  # on top of red (resting in the box)
    assert (r["feasible"], r["reasons"][0], r["blockers"]) == (False, "destination_overlap", ["cube_red"])
    assert check(s, q(action="place", object_id="cube_blue", x=0.9, y=0.0))["reasons"] == ["out_of_workspace"]
    assert check(s, q(action="place", object_id="cube_blue", target="box"))["reasons"] == ["unknown_target"]
    assert check(s, q(action="pick", object_id="nope"))["reasons"] == ["unknown_object"]


def test_query_never_changes_the_world():
    env = fresh()
    before, calls = env.observe().model_dump(), env.execute_calls
    for a in [q(action="place", object_id="cube_red", target="delivery"), q(action="pick", object_id="cube_red"),
              q(action="open", object_id="box"), q(action="place", object_id="cube_blue", x=0.3, y=0.3)]:
        check(env.observe(), a)
    assert env.observe().model_dump() == before and env.execute_calls == calls


@pytest.mark.parametrize("dest, holding", list(itertools.product(
    [(-0.2, 0.2), (-0.17, 0.22), (0.3, 0.3), (0.12, -0.21), (0.0, 0.0)], ["cube_red", "cube_blue"])))
def test_executable_now_agrees_with_the_place_precondition(dest, holding):
    env = fresh()
    env.execute("open", OpenArgs(container_id="box"))
    p = env.observe().objects[holding].pose
    env.execute("pick", PickArgs(object_id=holding, x=p.x, y=p.y))
    s = env.observe()
    r = check(s, q(action="place", object_id=holding, x=dest[0], y=dest[1]))
    assert r["executable_now"] == (not isinstance(validate_call("place", {"x": dest[0], "y": dest[1]}, s), Failure))


def run(tmp_path, turns, enabled):
    env = MockTabletopEnv()
    loop = AgentLoop(env, ScriptedLLM(turns), trace_dir=tmp_path, max_turns=10, feasibility_tool=enabled)
    r = loop.run(task(), seed=0)
    return r, env, loop.tracer.events


QUERY = [call("check_feasibility", action="place", object_id="cube_red", target="delivery")]


def test_tool_is_opt_in(tmp_path):
    assert all(t["name"] != feasibility.NAME for t in tool_schemas(task()))
    _, env, ev = run(tmp_path, [[call("observe")], QUERY], enabled=False)
    res = [e for e in ev if e["event"] == "tool_result"]
    assert res[-1]["ok"] is False and res[-1]["error"]["code"] == "UNKNOWN_TOOL" and env.execute_calls == 0


def test_tool_through_the_loop_is_read_only(tmp_path):
    r, env, ev = run(tmp_path, [[call("observe")], QUERY, [call("check_feasibility", action="fly", object_id="x")]],
                     enabled=True)
    res = [e for e in ev if e["event"] == "tool_result"]
    fq = [e for e in ev if e["event"] == "feasibility_query"]
    assert res[1]["ok"] is True and fq[0]["result"]["blockers"] == ["cube_blue"]
    assert res[2]["ok"] is False and res[2]["error"]["code"] == "INVALID_ARGS"
    assert env.execute_calls == 0
