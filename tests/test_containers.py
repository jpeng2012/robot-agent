"""F021: containers and the `open` skill on the mock backend, through AgentLoop."""

import pytest

from robot_agent.env import Faults, InvalidFault, MockTabletopEnv
from robot_agent.goals import InRegion, TaskSpec, clear_target_task
from robot_agent.llm import ScriptedLLM, call
from robot_agent.loop import AgentLoop
from robot_agent.skills import OpenArgs, PickArgs, PlaceArgs, tool_schemas
from robot_agent.world import REGION_HALF

BOX, DELIVERY = (0.10, -0.20), (-0.20, 0.20)


def task(open_=False, contents=("cube_red",), extra_box=False):
    lay = {"box": ("container", *BOX), "cube_red": ("cube", *BOX), "delivery": ("target_region", *DELIVERY)}
    cont = {"box": {"open": open_, "contents": list(contents)}}
    if extra_box:
        lay["crate"] = ("container", -0.20, -0.20)
        cont["crate"] = {"open": False, "contents": []}
    return TaskSpec(name="fetch", instruction="Put the red cube in the delivery region.", layout=lay,
                    goal=[InRegion(obj="cube_red", region="delivery", half_x=REGION_HALF, half_y=REGION_HALF)],
                    containers=cont)


def run(tmp_path, turns, t=None, faults=None):
    env = MockTabletopEnv(faults)
    loop = AgentLoop(env, ScriptedLLM(turns), trace_dir=tmp_path, max_turns=20)
    r = loop.run(t or task(), seed=0)
    return r, env, loop.tracer.events


def codes(ev):
    return [e["error"]["code"] for e in ev if e["event"] == "tool_result" and not e["ok"]]


OBS, OPEN = [call("observe")], [call("open", container_id="box")]
PICK, PLACE, FIN = [call("pick", object_id="cube_red", x=BOX[0], y=BOX[1])], [call("place", x=DELIVERY[0], y=DELIVERY[1])], \
    [call("finish", summary="done")]


def test_observation_exposes_container_state_and_containment():
    s = MockTabletopEnv().reset(task())
    assert s.objects["box"].open is False and s.objects["cube_red"].inside == "box"
    d = s.model_dump(mode="json")
    assert d["objects"]["box"]["open"] is False and d["objects"]["cube_red"]["inside"] == "box"
    assert "open" not in d["objects"]["delivery"] and "inside" not in d["objects"]["delivery"]


def test_rearrangement_serialization_and_tools_unchanged():
    d = MockTabletopEnv().reset(clear_target_task()).model_dump(mode="json")
    assert all(set(o) == {"id", "kind", "pose", "visible", "confidence", "observed_at"} for o in d["objects"].values())
    assert "containers" not in clear_target_task().model_dump(mode="json")
    assert [t["name"] for t in tool_schemas()] == [t["name"] for t in tool_schemas(clear_target_task())] == \
        ["observe", "pick", "place", "finish"]
    assert [t["name"] for t in tool_schemas(task())] == ["observe", "pick", "place", "finish", "open"]


def test_minimal_solution_open_pick_place_finish(tmp_path):
    r, env, ev = run(tmp_path, [OBS, OPEN, PICK, PLACE, FIN])
    assert r.success and r.reason == "goal_met" and codes(ev) == [] and env.execute_calls == 3
    states = [e["world_state"] for e in ev if e["event"] == "tool_result"]
    assert states[1]["objects"]["box"]["open"] is True          # opening changes observable state
    assert "inside" not in states[2]["objects"]["cube_red"]       # picked out of the container
    assert states[2]["gripper"]["holding"] == "cube_red"


def test_pick_from_closed_container_is_rejected_without_execution(tmp_path):
    r, env, ev = run(tmp_path, [OBS, PICK, OPEN, PICK, PLACE, FIN])
    assert r.success and codes(ev) == ["CONTAINER_CLOSED"]
    assert [e["event"] for e in ev if e["event"] == "validation_error"] == ["validation_error"]
    assert env.execute_calls == 3  # the rejected pick never reached the env


def test_cannot_succeed_without_opening_or_delivering(tmp_path):
    r, _, ev = run(tmp_path, [OBS, FIN, FIN, FIN, FIN, FIN, FIN, FIN, FIN])
    assert not r.success and set(codes(ev)) == {"GOAL_NOT_MET"}
    r, _, ev = run(tmp_path / "b", [OBS, OPEN, FIN] + [FIN] * 8)
    assert not r.success and set(codes(ev)) == {"GOAL_NOT_MET"}


@pytest.mark.parametrize("prefix, call_, code", [
    ([OBS, OPEN], OPEN, "ALREADY_OPEN"),
    ([OBS], [call("open", container_id="delivery")], "UNKNOWN_OBJECT"),
    ([OBS, OPEN, PICK], OPEN, "ALREADY_HOLDING"),
])
def test_open_preconditions(tmp_path, prefix, call_, code):
    _, env, ev = run(tmp_path, prefix + [call_])
    assert codes(ev)[-1] == code


def test_failed_open_keeps_container_closed_and_can_be_retried(tmp_path):
    r, env, ev = run(tmp_path, [OBS, OPEN, OPEN, PICK, PLACE, FIN], faults=Faults(fail_once={"open": "POSTCONDITION_FAILED"}))
    assert r.success and codes(ev) == ["POSTCONDITION_FAILED"]
    failed = next(e for e in ev if e["event"] == "tool_result" and not e["ok"])
    assert failed["world_state"]["objects"]["box"]["open"] is False


def test_container_closing_after_validation_is_refused_by_the_env(tmp_path):
    # The box closes inside the pick's execute call (index 1), after validation saw it open.
    r, env, ev = run(tmp_path, [OBS, OPEN, PICK, OPEN, PICK, PLACE, FIN], faults=Faults(close_at={1: "box"}))
    assert r.success and codes(ev) == ["CONTAINER_CLOSED"]
    out = [e for e in ev if e["event"] == "env_outcome"][1]
    assert out["outcome"]["failure"]["code"] == "CONTAINER_CLOSED" and out["state_after"]["gripper"]["holding"] is None


def test_already_open_and_object_outside_need_no_open(tmp_path):
    r, env, _ = run(tmp_path, [OBS, PICK, PLACE, FIN], t=task(open_=True))
    assert r.success and env.execute_calls == 2
    r, env, _ = run(tmp_path / "b", [OBS, PICK, PLACE, FIN], t=task(contents=()))
    assert r.success and env.execute_calls == 2


def test_direct_env_open_semantics_and_invalid_fault():
    env = MockTabletopEnv(Faults(close_at={0: "nope"}))
    env.reset(task())
    with pytest.raises(InvalidFault):
        env.execute("open", OpenArgs(container_id="box"))
    env = MockTabletopEnv()
    env.reset(task(extra_box=True))
    assert env.execute("open", OpenArgs(container_id="crate")).ok  # opening an empty, irrelevant container is allowed
    assert env.observe().objects["box"].open is False
    assert not env.execute("pick", PickArgs(object_id="cube_red", x=BOX[0], y=BOX[1])).ok
    assert env.execute("open", OpenArgs(container_id="box")).ok
    assert env.execute("pick", PickArgs(object_id="cube_red", x=BOX[0], y=BOX[1])).ok
    assert env.execute("place", PlaceArgs(x=DELIVERY[0], y=DELIVERY[1])).ok


@pytest.mark.parametrize("containers, why", [
    ({"delivery": {"open": False, "contents": []}}, "exactly the layout containers"),
    ({}, "exactly the layout containers"),                                        # layout container without an entry
    ({"box": {"open": "false", "contents": ["cube_red"]}}, "spec must be"),
    ({"box": {"open": False, "contents": ["delivery"]}}, "not a cube"),
    ({"box": {"open": False, "contents": ["cube_green"]}}, "not a cube"),
])
def test_container_specs_are_validated_at_reset(containers, why):
    bad = task().model_copy(update={"containers": containers})
    with pytest.raises(ValueError, match=why):
        MockTabletopEnv().reset(bad)


def test_cube_in_two_containers_is_refused():
    bad = task(extra_box=True)
    bad = bad.model_copy(update={"containers": {"box": {"open": False, "contents": ["cube_red"]},
                                                "crate": {"open": False, "contents": ["cube_red"]}}})
    with pytest.raises(ValueError, match="more than one container"):
        MockTabletopEnv().reset(bad)


def test_open_is_unknown_on_rearrangement_tasks(tmp_path):
    env = MockTabletopEnv()
    loop = AgentLoop(env, ScriptedLLM([OBS, [call("open", container_id="target")], [call("teleport")]]), trace_dir=tmp_path)
    loop.run(clear_target_task(), seed=0)
    errs = [e["error"] for e in loop.tracer.events if e["event"] == "tool_result" and not e["ok"]]
    assert [e["code"] for e in errs] == ["UNKNOWN_TOOL", "UNKNOWN_TOOL"]
    assert all("valid: ['finish', 'observe', 'pick', 'place']" in e["detail"] for e in errs)  # original text


def test_env_level_open_refusals_and_closed_pick_code():
    env = MockTabletopEnv()
    env.reset(task(open_=True))
    assert env.execute("open", OpenArgs(container_id="box")).failure.code == "ALREADY_OPEN"
    assert env.execute("pick", PickArgs(object_id="cube_red", x=BOX[0], y=BOX[1])).ok
    assert env.execute("open", OpenArgs(container_id="box")).failure.code == "ALREADY_HOLDING"
    env.reset(task())
    assert env.execute("pick", PickArgs(object_id="cube_red", x=BOX[0], y=BOX[1])).failure.code == "CONTAINER_CLOSED"
