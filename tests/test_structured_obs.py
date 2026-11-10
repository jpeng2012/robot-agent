"""F026: opt-in structured observations (region occupancy, containers, gripper capacity) on the mock."""

import itertools

import pytest

from robot_agent.env import Faults, MockTabletopEnv
from robot_agent.goals import InRegion, TaskSpec, clear_target_task
from robot_agent.llm import ScriptedLLM, call
from robot_agent.loop import AgentLoop
from robot_agent.world import REGION_HALF, WorldState, placement_conflict, with_structure

BOX, DELIVERY, STAGE = (0.10, -0.20), (-0.20, 0.20), (0.20, 0.20)


def task():
    return TaskSpec(name="f026", instruction="Put the red cube in the delivery region.",
                    layout={"box": ("container", *BOX), "cube_red": ("cube", *BOX), "cube_blue": ("cube", *DELIVERY),
                            "delivery": ("target_region", *DELIVERY)},
                    goal=[InRegion(obj="cube_red", region="delivery", half_x=REGION_HALF, half_y=REGION_HALF)],
                    containers={"box": {"open": False, "contents": ["cube_red"]}})


NOMINAL = [[call("observe")], [call("open", container_id="box")], [call("pick", object_id="cube_blue", x=-0.2, y=0.2)],
           [call("place", x=0.2, y=0.2)], [call("pick", object_id="cube_red", x=0.1, y=-0.2)], [call("place", x=-0.2, y=0.2)],
           [call("finish", summary="done")]]


def results(tmp_path, turns, faults=None):
    env = MockTabletopEnv(faults, structured_obs=True)
    loop = AgentLoop(env, ScriptedLLM(turns), trace_dir=tmp_path, max_turns=30)
    r = loop.run(task(), seed=0)
    return r, [e["world_state"] for e in loop.tracer.events if e["event"] == "tool_result"]


def view(ws):
    return (ws["regions"]["delivery"]["occupants"], ws["containers"]["box"], ws["gripper"]["holding"], ws["gripper"]["capacity"])


def test_default_observations_are_unchanged():
    for t in (task(), clear_target_task()):
        d = MockTabletopEnv().reset(t, seed=0).model_dump(mode="json")
        assert set(d) == {"t", "step", "objects", "gripper"} and set(d["gripper"]) == {"pose", "holding"}


def test_initial_structure_matches_the_scene():
    d = MockTabletopEnv(structured_obs=True).reset(task(), seed=0).model_dump(mode="json")
    assert d["regions"] == {"delivery": {"center": [-0.2, 0.2], "half": [REGION_HALF, REGION_HALF], "capacity": 1,
                                         "occupants": ["cube_blue"]}}
    assert d["containers"] == {"box": {"open": False, "contents": ["cube_red"]}}
    assert d["gripper"]["capacity"] == 1 and d["gripper"]["holding"] is None
    assert set(d["objects"]) == {"box", "cube_red", "cube_blue", "delivery"}  # original fields kept


def test_structure_tracks_every_step(tmp_path):
    r, states = results(tmp_path, NOMINAL)
    assert r.success
    assert [view(s) for s in states[:-1]] == [
        (["cube_blue"], {"open": False, "contents": ["cube_red"]}, None, 1),       # observe
        (["cube_blue"], {"open": True, "contents": ["cube_red"]}, None, 1),        # open
        ([], {"open": True, "contents": ["cube_red"]}, "cube_blue", 1),             # holding blue: not an occupant
        ([], {"open": True, "contents": ["cube_red"]}, None, 1),                   # blue staged
        ([], {"open": True, "contents": []}, "cube_red", 1),                       # red taken out of the box
        (["cube_red"], {"open": True, "contents": []}, None, 1),                   # delivered
    ]


def test_structure_reflects_a_disturbance_and_failed_results(tmp_path):
    put_down = [[call("place", x=0.0, y=0.0)]]
    turns = NOMINAL[:-1] + put_down
    _, states = results(tmp_path, turns, Faults(perturb_while_holding=("cube_red", "cube_blue", *DELIVERY)))
    refused = states[5]  # the delivery refused on the live scene after blue was put back
    assert view(refused) == (["cube_blue"], {"open": True, "contents": []}, "cube_red", 1)


def test_round_trip_keeps_the_structure():
    s = MockTabletopEnv(structured_obs=True).reset(task(), seed=0)
    again = WorldState.model_validate(s.model_dump(mode="json"))
    assert again.regions == s.regions and again.containers == s.containers and again.gripper.capacity == 1


@pytest.mark.parametrize("blue, red_outside", list(itertools.product(
    [(-0.2, 0.2), (-0.17, 0.23), (-0.24, 0.16), (-0.2, 0.25), (0.0, 0.0)], [(0.3, -0.3), (-0.21, 0.19)])))
def test_occupancy_agrees_with_the_enforced_capacity_rule(blue, red_outside):
    """occupants non-empty <=> placement_conflict refuses a third cube at the region centre for capacity (R2)."""
    lay = {"cube_blue": ("cube", *blue), "cube_red": ("cube", *red_outside), "cube_green": ("cube", 0.4, 0.4),
           "delivery": ("target_region", *DELIVERY)}
    t = TaskSpec(name="occ", instruction="x", layout=lay,
                 goal=[InRegion(obj="cube_red", region="delivery", half_x=REGION_HALF, half_y=REGION_HALF)])
    if abs(blue[0] - red_outside[0]) < 0.04 and abs(blue[1] - red_outside[1]) < 0.04:
        pytest.skip("overlapping layout")
    s = MockTabletopEnv(structured_obs=True).reset(t, seed=0)
    why = placement_conflict(s, "cube_green", *DELIVERY)
    occupied = bool(s.regions["delivery"].occupants)
    assert occupied == (why is not None and why.startswith("region occupied"))


def test_derivation_uses_only_the_state():
    s = MockTabletopEnv().reset(task(), seed=0)
    assert s.regions is None
    v = with_structure(s)
    assert v.regions["delivery"].occupants == ["cube_blue"] and v.objects == s.objects
