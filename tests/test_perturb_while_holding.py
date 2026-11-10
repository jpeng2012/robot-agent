"""F025: state-triggered perturbation (Faults.perturb_while_holding) on the mock, through AgentLoop."""

from robot_agent.env import Faults, MockTabletopEnv
from robot_agent.goals import InRegion, TaskSpec
from robot_agent.llm import ScriptedLLM, call
from robot_agent.loop import AgentLoop
from robot_agent.world import REGION_HALF

BOX, DELIVERY, STAGE = (0.10, -0.20), (-0.20, 0.20), (0.20, 0.20)


def task():
    return TaskSpec(name="f025", instruction="Put the red cube in the delivery region.",
                    layout={"box": ("container", *BOX), "cube_red": ("cube", *BOX), "cube_blue": ("cube", *DELIVERY),
                            "delivery": ("target_region", *DELIVERY)},
                    goal=[InRegion(obj="cube_red", region="delivery", half_x=REGION_HALF, half_y=REGION_HALF)],
                    containers={"box": {"open": False, "contents": ["cube_red"]}})


def run(tmp_path, turns, faults=None):
    env = MockTabletopEnv(faults)
    loop = AgentLoop(env, ScriptedLLM(turns), trace_dir=tmp_path, max_turns=30)
    return loop.run(task(), seed=0), env, loop.tracer.events


def codes(ev):
    return [e["error"]["code"] for e in ev if e["event"] == "tool_result" and not e["ok"]]


OBS, OPEN, FIN = [call("observe")], [call("open", container_id="box")], [call("finish", summary="done")]
PICK_RED, PICK_BLUE = [call("pick", object_id="cube_red", x=BOX[0], y=BOX[1])], [call("pick", object_id="cube_blue", x=DELIVERY[0], y=DELIVERY[1])]
PLACE_D, PLACE_S = [call("place", x=DELIVERY[0], y=DELIVERY[1])], [call("place", x=STAGE[0], y=STAGE[1])]
NOMINAL = [OBS, OPEN, PICK_BLUE, PLACE_S, PICK_RED, PLACE_D, FIN]
BACK = Faults(perturb_while_holding=("cube_red", "cube_blue", *DELIVERY))


def test_obstructed_destination_needs_staging_first(tmp_path):
    r, env, ev = run(tmp_path, NOMINAL)
    assert r.success and codes(ev) == [] and env.perturbations == []
    r, _, ev = run(tmp_path / "b", [OBS, OPEN, PICK_RED, PLACE_D])
    assert codes(ev) == ["DESTINATION_OCCUPIED"]  # refused before execution: the region holds cube_blue


def test_perturbation_fires_once_while_holding_and_the_place_is_refused_live(tmp_path):
    put_down = [call("place", x=0.0, y=0.0)]
    recover = [put_down, PICK_BLUE, PLACE_S, [call("pick", object_id="cube_red", x=0.0, y=0.0)], PLACE_D, FIN]
    r, env, ev = run(tmp_path, NOMINAL[:-1] + recover, faults=BACK)
    assert env.perturbations == [{"execute_index": 4, "object_id": "cube_blue", "to": list(DELIVERY)}]
    assert codes(ev) == ["DESTINATION_OCCUPIED"]  # the live-scene check inside execute; the cube stays held
    failed = next(e for e in ev if e["event"] == "tool_result" and not e["ok"])
    assert failed["world_state"]["gripper"]["holding"] == "cube_red"
    assert failed["world_state"]["objects"]["cube_blue"]["pose"]["x"] == DELIVERY[0]
    assert r.success


def test_no_fire_while_the_obstruction_is_still_in_place(tmp_path):
    # red is picked while blue still sits at the target point: a no-op move would only consume the fault, so it waits
    seq = [OBS, OPEN, PICK_RED, [call("place", x=0.0, y=0.0)], PICK_BLUE, PLACE_S,
           [call("pick", object_id="cube_red", x=0.0, y=0.0)], PLACE_D]
    _, env, ev = run(tmp_path, seq, faults=BACK)
    assert env.perturbations == [{"execute_index": 6, "object_id": "cube_blue", "to": list(DELIVERY)}]
    assert codes(ev)[-1] == "DESTINATION_OCCUPIED"


def test_never_moves_a_cube_inside_a_container(tmp_path):
    inside = Faults(perturb_while_holding=("cube_blue", "cube_red", 0.0, 0.0))  # red is in the box while blue is held
    _, env, _ = run(tmp_path, [OBS, PICK_BLUE, PLACE_S, FIN], faults=inside)
    assert env.perturbations == [] and env.inside == {"cube_red": "box"}


def test_default_is_off(tmp_path):
    _, env, _ = run(tmp_path, NOMINAL)
    assert env.faults.perturb_while_holding is None and env.perturbations == []
