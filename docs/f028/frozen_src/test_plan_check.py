"""F028: plan_check on hand-written F025 plans, parity with real AgentLoop execution, and shadow isolation."""

import json

import pytest

from robot_agent.env import MockTabletopEnv
from robot_agent.goals import InRegion, TaskSpec
from robot_agent.llm import AssistantTurn, call, latest_state
from robot_agent.loop import AgentLoop
from robot_agent.plan_check import check_plan, feedback, parse_plan
from robot_agent.skills import OpenArgs, PickArgs
from robot_agent.world import REGION_HALF

BOX, DELIVERY = (0.10, -0.20), (-0.20, 0.20)  # the frozen F025 nominal layout


def task():
    return TaskSpec(name="f028", instruction="Put the red cube in the delivery region.",
                    layout={"box": ("container", *BOX), "cube_red": ("cube", *BOX), "cube_blue": ("cube", *DELIVERY),
                            "delivery": ("target_region", *DELIVERY)},
                    goal=[InRegion(obj="cube_red", region="delivery", half_x=REGION_HALF, half_y=REGION_HALF)],
                    containers={"box": {"open": False, "contents": ["cube_red"]}})


OPEN = {"op": "open", "container_id": "box"}
PK = lambda o: {"op": "pick", "object_id": o}  # noqa: E731
PR = lambda o, r: {"op": "place", "object_id": o, "destination": {"region": r}}  # noqa: E731
PX = lambda o, x, y: {"op": "place", "object_id": o, "destination": {"x": x, "y": y}}  # noqa: E731
FIN = {"op": "finish"}
STAGED = [OPEN, PK("cube_blue"), PX("cube_blue", 0.3, 0.3), PK("cube_red"), PR("cube_red", "delivery"), FIN]

# name -> (plan, valid, failed_step, code, reasons, blockers)
CASES = {
    "staged": (STAGED, True, None, None, None, None),
    "naive_delivery_occupied": ([OPEN, PK("cube_red"), PR("cube_red", "delivery"), FIN], False, 2,
                                "DESTINATION_OCCUPIED", ["destination_occupied"], ["cube_blue"]),
    "pick_before_open": ([PK("cube_red"), PR("cube_red", "delivery"), FIN], False, 0,
                         "CONTAINER_CLOSED", ["container_closed"], ["box"]),
    "pick_while_holding": ([OPEN, PK("cube_red"), PK("cube_blue"), FIN], False, 2,
                           "ALREADY_HOLDING", ["gripper_full"], []),
    "stage_on_red": ([OPEN, PK("cube_blue"), PX("cube_blue", 0.11, -0.19), FIN], False, 2,
                     "DESTINATION_OCCUPIED", ["destination_overlap"], ["cube_red"]),
    "open_twice": ([OPEN, OPEN, FIN], False, 1, "ALREADY_OPEN", ["already_open"], []),
    "place_empty_handed": ([OPEN, PR("cube_red", "delivery"), FIN], False, 1,
                           "NOT_HOLDING", ["destination_occupied", "not_holding_object"], ["cube_blue"]),
    "out_of_workspace": ([OPEN, PK("cube_blue"), PX("cube_blue", 0.9, 0.0), FIN], False, 2,
                         "OUT_OF_WORKSPACE", ["out_of_workspace"], []),
    "unknown_object": ([OPEN, PK("cube_green"), FIN], False, 1, "UNKNOWN_OBJECT", ["unknown_object"], []),
    "early_finish": ([OPEN, FIN], False, 1, "GOAL_NOT_MET", [], []),
}
PLAN_ONLY = {  # plan-level checks with no single-action counterpart in AgentLoop
    "place_names_wrong_cube": ([OPEN, PK("cube_red"), PX("cube_blue", 0.3, 0.3), FIN], 2, "PLACE_NOT_HELD"),
    "unknown_region": ([OPEN, PK("cube_red"), PR("cube_red", "box"), FIN], 2, "UNKNOWN_REGION"),
    "missing_finish": (STAGED[:-1], 5, "MISSING_FINISH"),
    "steps_after_finish": ([*STAGED, OPEN], 6, "STEPS_AFTER_FINISH"),
}


def ops(plan):
    parsed, err = parse_plan(json.dumps({"plan": plan}))
    assert err is None, err
    return parsed


def initial():
    return MockTabletopEnv().reset(task(), seed=0)


@pytest.mark.parametrize("name", CASES)
def test_hand_written_f025_plans(name):
    plan, valid, step, code, reasons, blockers = CASES[name]
    r = check_plan(ops(plan), task(), initial())
    assert r["valid"] is valid
    if valid:
        assert r["failure"] is None and r["goals_met"] and r["physical_actions"] == 5 and r["steps_accepted"] == 5
        return
    f = r["failure"]
    assert (f["failed_step"], f["code"], f["reasons"], f["blockers"]) == (step, code, reasons, blockers)
    assert r["steps_accepted"] == step
    assert f["operation"] == plan[step]


def test_failure_reports_the_state_before_the_failed_step():
    r = check_plan(ops(CASES["naive_delivery_occupied"][0]), task(), initial())
    s = r["failure"]["state_before_step"]
    assert s["gripper"]["holding"] == "cube_red" and s["objects"]["box"]["open"] is True
    assert s["objects"]["cube_blue"]["pose"]["x"] == DELIVERY[0]


@pytest.mark.parametrize("name", PLAN_ONLY)
def test_plan_level_failures(name):
    plan, step, code = PLAN_ONLY[name]
    r = check_plan(ops(plan), task(), initial())
    assert (r["valid"], r["failure"]["failed_step"], r["failure"]["code"]) == (False, step, code)
    if name == "missing_finish":
        assert r["goals_met"] is True  # goals hold, but the plan never declares completion


def test_parse_errors():
    assert parse_plan("not json")[1]["status"] == "json_invalid"
    assert parse_plan('{"plan": []}')[1]["status"] == "schema_invalid"
    assert parse_plan('{"plan": [{"op": "fly"}]}')[1]["status"] == "schema_invalid"
    assert parse_plan('{"plan": [{"op": "finish"}], "notes": "x"}')[1]["status"] == "schema_invalid"
    assert parse_plan('{"plan": [{"op": "pick", "object_id": "cube_red", "x": 0.1}]}')[1]["status"] == "schema_invalid"
    fenced, err = parse_plan("```json\n" + json.dumps({"plan": STAGED}) + "\n```")
    assert err is None and len(fenced) == 6
    ints, err = parse_plan(json.dumps({"plan": [PX("cube_red", 0, 1)]}))  # integer coordinates are numbers
    assert err is None and ints[0].destination.x == 0.0


def test_feedback_is_facts_only():
    r = check_plan(ops(CASES["naive_delivery_occupied"][0]), task(), initial())
    text = feedback(r)
    body = json.loads(text.splitlines()[1])
    assert body["failed_step"] == 2 and body["blockers"] == ["cube_blue"]
    assert body["error"]["code"] == "DESTINATION_OCCUPIED" and body["state_before_step"]["gripper"]["holding"] == "cube_red"
    assert set(body) == {"result", "failed_step", "operation", "error", "reasons", "blockers", "state_before_step"}
    goals = json.loads(feedback(check_plan(ops([OPEN, FIN]), task(), initial())).splitlines()[1])
    assert goals["result"] == "goals_not_met"
    fmt = feedback(None, parse_plan("nope")[1])
    assert "format_error" in fmt and "json_invalid" in fmt


# ------------------------------------------------------------------ shadow isolation

def test_shadow_never_touches_the_live_env_or_the_given_state():
    live = MockTabletopEnv()
    s0 = live.reset(task(), seed=0)
    live_before, given_before = live.observe().model_dump(), s0.model_dump()
    for plan, *_ in [*CASES.values(), *PLAN_ONLY.values()]:
        check_plan(ops(plan), task(), s0)
    assert live.execute_calls == 0 and live.observe().model_dump() == live_before and s0.model_dump() == given_before


def test_live_env_changes_do_not_leak_into_the_check():
    live = MockTabletopEnv()
    s0 = live.reset(task(), seed=0)
    r1 = check_plan(ops(STAGED), task(), s0)
    live.execute("open", OpenArgs(container_id="box"))
    live.execute("pick", PickArgs(object_id="cube_blue", x=DELIVERY[0], y=DELIVERY[1]))
    r2 = check_plan(ops(STAGED), task(), s0)  # same plan state, fresh shadow: same verdict
    assert r1 == r2 and r1["valid"]
    with pytest.raises(ValueError):  # a state the shadow cannot reproduce is refused, not silently replaced
        check_plan(ops(STAGED), task(), live.observe())


# ------------------------------------------------------------------ parity with real AgentLoop execution

class Follower:
    """Issues the plan's ops one per turn through AgentLoop (pick xy from the latest delivered state); stops at the
    first failed result."""

    def __init__(self, plan):
        self.plan, self.i, self.issued = plan, 0, {}

    def step(self, system, messages, tools):
        s = latest_state(messages)
        if s is None:
            return AssistantTurn(tool_calls=[call("observe")])
        last = next(m for m in reversed(messages) if m["role"] == "tool")
        if not last["content"]["ok"] or self.i >= len(self.plan):
            return AssistantTurn(text="stop")
        op = self.plan[self.i]
        if op["op"] == "open":
            tc = call("open", container_id=op["container_id"])
        elif op["op"] == "pick":
            p = s.objects[op["object_id"]].pose if op["object_id"] in s.objects else None
            tc = call("pick", object_id=op["object_id"], x=p.x if p else 0.0, y=p.y if p else 0.0)
        elif op["op"] == "place":
            d = op["destination"]
            x, y = (s.objects[d["region"]].pose.x, s.objects[d["region"]].pose.y) if "region" in d else (d["x"], d["y"])
            tc = call("place", x=x, y=y)
        else:
            tc = call("finish", summary="plan complete")
        self.issued[tc.id] = self.i
        self.i += 1
        return AssistantTurn(tool_calls=[tc])


@pytest.mark.parametrize("name", CASES)
def test_parity_with_agentloop_execution(name, tmp_path):
    plan = CASES[name][0]
    chk = check_plan(ops(plan), task(), initial())
    env, follower = MockTabletopEnv(), Follower(plan)
    loop = AgentLoop(env, follower, trace_dir=tmp_path, max_turns=20)
    r = loop.run(task(), seed=0)
    results = [e for e in loop.tracer.events if e["event"] == "tool_result"]
    bad = next((e for e in results if not e["ok"]), None)
    assert r.success is chk["valid"]
    if chk["valid"]:
        assert bad is None and env.execute_calls == chk["shadow_execute_calls"]
    else:
        assert follower.issued[bad["call_id"]] == chk["failure"]["failed_step"]
        assert bad["error"]["code"] == chk["failure"]["code"]
        assert bad["world_state"]["objects"] == chk["failure"]["state_before_step"]["objects"]  # refused: unchanged
    final = env.observe().model_dump(mode="json")
    assert (final["objects"], final["gripper"]) == (chk["final_state"]["objects"], chk["final_state"]["gripper"])
