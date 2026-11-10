"""F033: opt-in robosuite geometry in plan_check (reach bounds, finger clearance) and physical follower tolerances.

No simulator: recorded robosuite two_cube world states (tests/fixtures/f033_robosuite_states.json, copied from the
F018 replay traces) stand in for live observations.
"""

import json
from pathlib import Path

import pytest

from robot_agent.env import MockTabletopEnv
from robot_agent.executor import MOCK_TOLERANCES, PHYSICAL_TOLERANCES
from robot_agent.goals import InRegion, TaskSpec
from robot_agent.plan_check import _scene, check_plan, mismatch, parse_plan, physical_precheck, shadow_env
from robot_agent.world import REGION_HALF, WorldState
from test_plan_check import CASES, PLAN_ONLY, initial, task as f025_task

REACH = (-0.15, 0.15, -0.12, 0.36)  # robosuite_worker.REACH (checked against the worker source in f033_eval.py)
CLEARANCE = 0.09 + 0.02  # worker PLACE_CLEARANCE + skills.PLACE_TOL landing margin
TARGET, PARKING, RED0 = (0.07, 0.20), (-0.08, 0.20), (0.05, -0.05)  # F015 CLEAR (tests/test_robosuite_multi.py)
FIX = json.loads((Path(__file__).parent / "fixtures" / "f033_robosuite_states.json").read_text())


def G(o, r):
    return InRegion(obj=o, region=r, half_x=REGION_HALF, half_y=REGION_HALF)


def task(layout=None):
    layout = layout or {"target": ("target_region", *TARGET), "cube_blue": ("cube", *TARGET),
                        "parking": ("target_region", *PARKING), "cube_red": ("cube", *RED0)}
    return TaskSpec(name="f015_clear", instruction="", layout={k: tuple(v) for k, v in layout.items()},
                    goal=[G("cube_red", "target"), G("cube_blue", "parking")])


PK = lambda o: {"op": "pick", "object_id": o}  # noqa: E731
PR = lambda o, r: {"op": "place", "object_id": o, "destination": {"region": r}}  # noqa: E731
PX = lambda o, x, y: {"op": "place", "object_id": o, "destination": {"x": x, "y": y}}  # noqa: E731
FIN = {"op": "finish"}
CLEAR_PLAN = [PK("cube_blue"), PR("cube_blue", "parking"), PK("cube_red"), PR("cube_red", "target"), FIN]


def chk(plan, t=None, s=None, physical=True):
    t = t or task()
    s = s or MockTabletopEnv().reset(t, seed=0)
    kw = {"bounds": REACH, "clearance": CLEARANCE} if physical else {}
    return check_plan(parse_plan(json.dumps({"plan": plan}))[0], t, s, **kw)


# ------------------------------------------------------------------ defaults preserved

@pytest.mark.parametrize("name", [*CASES, *PLAN_ONLY])
def test_defaults_are_the_mock_checker(name):
    plan = {**CASES, **PLAN_ONLY}[name][0]
    ops = parse_plan(json.dumps({"plan": plan}))[0]
    assert check_plan(ops, f025_task(), initial()) == check_plan(ops, f025_task(), initial(), bounds=None, clearance=0.0)


def test_mock_checker_accepts_what_robosuite_geometry_refuses():
    near = [PK("cube_blue"), PX("cube_blue", 0.0, -0.05), PK("cube_red"), PR("cube_red", "target"),  # blue 0.05 m from red
            PK("cube_blue"), PR("cube_blue", "parking"), FIN]
    assert chk(near, physical=False)["valid"] is True
    f = chk(near)["failure"]
    assert (f["failed_step"], f["code"], f["reasons"], f["blockers"]) == (1, "DESTINATION_OCCUPIED", ["insufficient_clearance"], ["cube_red"])


# ------------------------------------------------------------------ reach bounds (inclusive, as the worker)

@pytest.mark.parametrize("xy, ok", [((-0.15, 0.0), True), ((-0.1501, 0.0), False), ((-0.10, 0.36), True),
                                    ((-0.10, 0.3601), False), ((-0.15, -0.12), True), ((-0.15, -0.1201), False)])
def test_place_reach_boundary(xy, ok):
    f = chk([PK("cube_blue"), PX("cube_blue", *xy), FIN])["failure"]  # ends GOAL_NOT_MET when step 1 is accepted
    assert (f["failed_step"], f["code"]) == ((2, "GOAL_NOT_MET") if ok else (1, "OUT_OF_WORKSPACE"))
    if not ok:
        assert f["reasons"] == ["out_of_reach"]


def test_pick_outside_reach_is_refused():
    t = task({"target": ("target_region", *TARGET), "cube_blue": ("cube", *TARGET),
              "parking": ("target_region", *PARKING), "cube_red": ("cube", 0.20, -0.05)})
    r = chk([PK("cube_red"), FIN], t)
    assert (r["failure"]["failed_step"], r["failure"]["code"]) == (0, "OUT_OF_WORKSPACE")


# ------------------------------------------------------------------ clearance (Euclidean, strict <, as the worker)

@pytest.mark.parametrize("xy, ok", [((0.05 - 0.1101, -0.05), True), ((0.05 - 0.1099, -0.05), False),
                                    ((0.05 - 0.0785, -0.05 + 0.0785), True),   # 0.1110 diagonal: Euclidean, not a box
                                    ((0.05 - 0.0770, -0.05 + 0.0770), False)])  # 0.1089
def test_clearance_boundary_against_the_resting_cube(xy, ok):
    r = chk([PK("cube_blue"), PX("cube_blue", *xy), FIN])
    assert (r["failure"] is None or r["failure"]["code"] != "DESTINATION_OCCUPIED") is ok
    if not ok:
        assert r["failure"]["blockers"] == ["cube_red"] and r["failure"]["failed_step"] == 1


def test_held_cube_is_excluded_from_clearance():
    assert chk([PK("cube_red"), PX("cube_red", *RED0), PK("cube_blue"), PR("cube_blue", "parking"),
                PK("cube_red"), PR("cube_red", "target"), FIN])["valid"] is True


def test_physical_precheck_order_and_scope():
    s = MockTabletopEnv().reset(task(), seed=0)
    assert physical_precheck("observe", {}, s, REACH, CLEARANCE) is None
    assert physical_precheck("place", {"x": 0.9, "y": 0.0}, s, None, 0.0) is None  # off by default
    # region capacity is still reported by the normal skill validation first (same order as the loop, then worker)
    f = chk([PK("cube_red"), PR("cube_red", "target"), FIN])["failure"]
    assert (f["code"], f["reasons"], f["blockers"]) == ("DESTINATION_OCCUPIED", ["destination_occupied"], ["cube_blue"])


def test_clear_plan_is_valid_under_robosuite_geometry():
    r = chk(CLEAR_PLAN)
    assert r["valid"] and r["physical_actions"] == 4


# ------------------------------------------------------------------ recorded robosuite states

def fixture_states(ep):
    e = FIX["episodes"][ep]
    return task(e["layout"]), [WorldState.model_validate(s) for s in e["states"]]


@pytest.mark.parametrize("ep", ["A1s0", "C3"])
def test_shadow_reproduces_recorded_robosuite_states(ep):
    t, states = fixture_states(ep)
    assert any(s.gripper.holding for s in states)  # includes held-object states
    for s in states:
        sh = shadow_env(t, s)
        assert sh.observe().model_dump(mode="json") == s.model_dump(mode="json")
        assert sh.holding == s.gripper.holding and _scene(sh.observe()) == _scene(s)


def test_predictions_match_the_recorded_robosuite_clear_trajectory():
    """A1s0 executed exactly CLEAR_PLAN on robosuite (F017/F018); its observed states are within the physical
    tolerances of the checker's predictions, and the mock profile would also accept them on this run."""
    t, states = fixture_states("A1s0")
    r = check_plan(parse_plan(json.dumps({"plan": CLEAR_PLAN}))[0], t, states[0], bounds=REACH, clearance=CLEARANCE)
    assert r["valid"]
    for k in range(4):
        assert mismatch(r["predicted_states"][k], states[k + 1], PHYSICAL_TOLERANCES) is None


def test_check_from_a_recorded_held_state():
    t, states = fixture_states("C3")
    s = states[1]  # red held (carried at z ~0.10), blue resting in target
    assert s.gripper.holding == "cube_red"
    plan = [PX("cube_red", -0.10, 0.08), PK("cube_blue"), PR("cube_blue", "parking"), PK("cube_red"),
            PR("cube_red", "target"), FIN]
    assert check_plan(parse_plan(json.dumps({"plan": plan}))[0], t, s, bounds=REACH, clearance=CLEARANCE)["valid"]
    bad = [PX("cube_red", 0.0, 0.2), FIN]  # 0.07 m from blue: finger clearance
    f = check_plan(parse_plan(json.dumps({"plan": bad}))[0], t, s, bounds=REACH, clearance=CLEARANCE)["failure"]
    assert (f["code"], f["blockers"]) == ("DESTINATION_OCCUPIED", ["cube_blue"])


def test_checks_never_modify_the_given_state():
    t, states = fixture_states("C3")
    before = [s.model_dump(mode="json") for s in states]
    for s in states:
        check_plan(parse_plan(json.dumps({"plan": CLEAR_PLAN}))[0], t, s, bounds=REACH, clearance=CLEARANCE)
    assert [s.model_dump(mode="json") for s in states] == before


# ------------------------------------------------------------------ normal variation vs divergence

def variant(base: dict, **changes):
    d = json.loads(json.dumps(base))
    for path, v in changes.items():
        obj, field = path.split("__")
        if obj == "holding":
            d["gripper"]["holding"] = v
        else:
            d["objects"][obj]["pose"][field] = v
    return WorldState.model_validate(d)


@pytest.mark.parametrize("change, physical_ok, mock_ok", [
    ({"cube_blue__z": 0.024}, True, False),     # resting height noise within REST_Z_TOL
    ({"cube_blue__z": 0.026}, False, False),
    ({"cube_blue__x": -0.08 + 0.019}, True, True),   # landing error within PLACE_TOL
    ({"cube_blue__x": -0.08 + 0.021}, False, False),
    ({"cube_red__x": 0.05 + 0.021}, False, False),   # an uninvolved cube nudged
])
def test_resting_variation_vs_divergence(change, physical_ok, mock_ok):
    r = chk(CLEAR_PLAN)
    after_place = r["predicted_states"][1]  # blue placed in parking, red resting
    actual = variant(after_place, **change)
    assert (mismatch(after_place, actual, PHYSICAL_TOLERANCES) is None) is physical_ok
    assert (mismatch(after_place, actual, MOCK_TOLERANCES) is None) is mock_ok


def test_carried_pose_offset_is_normal_but_identity_is_not():
    r = chk(CLEAR_PLAN)
    held = r["predicted_states"][0]  # blue held
    offset = variant(held, cube_blue__x=0.07 + 0.03, cube_blue__z=0.13)
    assert mismatch(held, offset, PHYSICAL_TOLERANCES) is None
    assert mismatch(held, offset, MOCK_TOLERANCES) is not None
    assert mismatch(held, variant(held, holding__=None), PHYSICAL_TOLERANCES) is not None
