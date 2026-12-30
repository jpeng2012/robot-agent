"""V2-F065: evaluator version 2 (yaw of the cubes judged modulo a quarter turn). Version 1 is untouched."""
import inspect
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f035_skill as K35  # noqa: E402
import v2_f047_worker as F47  # noqa: E402
import v2_f065_evaluator as E  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEG = np.pi / 180
GOAL = 0.4
PLACED = {"released": True, "lifted": True, "reached_region_grasped": True, "hand_clear": True, "release_height_m": 0.002, "release_xy_err_m": 0.003, "final_xy_err_m": 0.003, "final_yaw_err_rad": 0.01, "final_height_err_m": 0.0,
          "upright": True, "post_release_move_m": 0.0, "radius_m": 0.02}


def v1(yaw, **kw):
    """Version 1's verdict of a placement that ends at `yaw` against GOAL."""
    d = {**PLACED, "final_yaw_err_rad": abs(E.wrap(yaw - GOAL)), **kw}
    return {**d, **K35.place_outcome(d)}


def v2(obj, yaw, **kw):
    b = v1(yaw, **kw)
    return {**b, **E.rescore_place(obj, b, yaw, GOAL)}


# -------------------------------------------------------------------------------------------------------------- yaw error
def test_a_cube_at_0_90_180_and_270_degrees_from_its_goal_has_no_yaw_error():
    for o in sorted(E.FOURFOLD):
        for k in range(4):
            assert E.yaw_error(o, GOAL + k * np.pi / 2, GOAL) == pytest.approx(0.0, abs=1e-12)
            assert E.yaw_error(o, GOAL + k * np.pi / 2 + 7 * DEG, GOAL) == pytest.approx(7 * DEG)
            assert E.yaw_error(o, GOAL + k * np.pi / 2 - 7 * DEG + 4 * np.pi, GOAL) == pytest.approx(7 * DEG)      # and across the wrap
        assert E.yaw_error(o, GOAL + 45 * DEG, GOAL) == pytest.approx(45 * DEG)                                   # the largest error a cube can have
        assert E.yaw_error(o, GOAL + 30 * DEG, GOAL) == pytest.approx(30 * DEG)


def test_every_other_object_keeps_the_strict_yaw_error():
    for o in ("cookie_dough", "a_rectangular_block", "an_asymmetric_object", ""):
        assert E.order(o) == 1
        for turn in (90, 180, 270):
            assert E.yaw_error(o, GOAL + turn * DEG, GOAL) == pytest.approx(min(turn, 360 - turn) * DEG)
        assert E.yaw_error(o, GOAL + 7 * DEG, GOAL) == pytest.approx(7 * DEG)


def test_the_cubes_are_the_boxes_whose_outline_a_quarter_turn_leaves_within_the_benchmarks_side_tolerance():
    geo = json.loads((ROOT / "docs" / "v2_f064" / "geometry.json").read_text())
    measured = {o for o, g in geo.items() if g["shape_class"] != "cylinder" and g["collision"]["outline_change_under_quarter_turn_m"] < E.QUARTER_OUTLINE_TOL_M
                and g["visible"]["outline_change_under_quarter_turn_m"] < E.QUARTER_OUTLINE_TOL_M}
    assert measured == set(E.FOURFOLD) and E.QUARTER_OUTLINE_TOL_M == 0.005
    assert "cookie_dough" in geo and "cookie_dough" not in E.FOURFOLD     # the round object is not given the exemption: its yaw check is version 1's
    assert max(geo[o]["collision"]["outline_change_under_quarter_turn_m"] for o in E.FOURFOLD) < 0.0025


# ---------------------------------------------------------------------------------------------------------- Skill B verdict
def test_a_cube_placed_a_quarter_half_or_three_quarter_turn_off_is_accepted_and_nothing_else_about_it_is_changed():
    for turn in (90, 180, 270, 90 + 14, 270 - 14):
        a, b = v1(GOAL + turn * DEG), v2("ice_cube_l", GOAL + turn * DEG)
        assert not a["success"] and a["reason"] == "4 placement alignment error"
        assert b["success"] and b["stages"] == {"transport": True, "placement": True, "release": True, "stable": True}
        assert {k for k in b if b[k] != a[k]} == {"final_yaw_err_rad", "success", "reason", "failure_class", "stages"}
    assert E.rescore_place("ice_cube_l", v1(GOAL + 5 * DEG), GOAL + 5 * DEG, GOAL) == {}        # an accepted placement: nothing differs


def test_a_cube_between_the_quarter_turns_is_still_rejected():
    for turn in (16, 30, 45, 60, 74, 90 + 16, 180 - 20):
        b = v2("ice_cube_m", GOAL + turn * DEG)
        assert not b["success"] and b["reason"] == "4 placement alignment error", turn


def test_position_height_upright_release_and_stability_are_judged_as_before():
    q = GOAL + np.pi / 2
    for kw in ({"final_xy_err_m": 0.025}, {"final_height_err_m": 0.006}, {"upright": False}, {"released": False}, {"post_release_move_m": 0.003}):
        a, b = v1(GOAL, **kw), v2("ice_cube_l", q, **kw)                # the same defect with the yaw right (v1) and a quarter turn off (v2)
        assert not b["success"], kw
        assert (b["success"], b["reason"], b["stages"]) == (a["success"], a["reason"], a["stages"]), kw
    assert v2("ice_cube_l", q, post_release_move_m=0.003)["stages"]["stable"] is False


def test_an_object_without_the_symmetry_a_quarter_turn_off_is_rejected_as_before():
    for o in ("cookie_dough", "a_rectangular_block", "an_asymmetric_object"):
        for turn in (90, 180, 270):
            a = v1(GOAL + turn * DEG)
            assert E.rescore_place(o, a, GOAL + turn * DEG, GOAL) == {} and not a["success"]


# --------------------------------------------------------------------------------------------------------- episode goal
class Harness:
    """Stands in for the harness model on the true final scene: its goals and the true poses."""

    def __init__(self, goal, truth):
        self.goal, self._truth = goal, truth

    def truth(self):
        return self._truth


def test_the_episode_goal_takes_a_cube_modulo_a_quarter_turn_and_the_round_object_strictly():
    objs = ["cookie_dough", "ice_cube_m", "ice_cube_l"]
    goal = [(0.0, 0.0, 0.1), (0.1, 0.0, 0.2), (0.0, 0.1, -0.3)]
    at = lambda dyaw, dx=0.0: [(g[0] + dx, g[1], g[2] + d, 0) for g, d in zip(goal, dyaw)]     # noqa: E731
    assert E.goals_met(Harness(goal, at([0, np.pi / 2, -np.pi])), objs) == [True, True, True]
    assert E.goals_met(Harness(goal, at([np.pi / 2, 0.2, 0.3])), objs) == [False, True, False]   # the cookie a quarter turn off; a cube 17 degrees off
    assert E.goals_met(Harness(goal, at([0, np.pi / 2, 0], dx=0.021)), objs) == [False, False, False]      # position is not excused
    assert (F47.SATISFIED_M, F47.SATISFIED_YAW) == (K35.REGION_RADIUS_M, K35.PLACE_YAW_TOL_RAD)


# ---------------------------------------------------------------------------------------------------------- installation
class Sim:
    obj, yaw_goal = "ice_cube_l", GOAL

    def __init__(self, yaw):
        self.yaw = yaw

    def run_place(self, ctl):
        return v1(self.yaw), ["rows"]

    def true_pose(self, o):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.zeros(3), np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def test_installed_rescues_only_the_cube_and_leaves_the_simulator_as_it_was():
    sim = Sim(GOAL + np.pi / 2)
    assert not sim.run_place(None)[0]["success"]
    with E.installed(sim) as log:
        b, rows = sim.run_place(None)
        assert b["success"] and rows == ["rows"] and b["evaluator"] == E.VERSION and b["evaluator_v1"]["success"] is False and b["evaluator_v1"]["reason"] == "4 placement alignment error"
        sim.obj = "cookie_dough"
        assert not sim.run_place(None)[0]["success"]
    assert [x["changed"] != [] for x in log] == [True, False]
    assert "run_place" not in vars(sim) and not sim.run_place(None)[0]["success"] and "evaluator" not in sim.run_place(None)[0]


# -------------------------------------------------------------------------------------------------------------- hygiene
def test_version_1_is_not_edited_and_nothing_else_uses_version_2():
    for src in (inspect.getsource(K35.place_outcome), inspect.getsource(F47.Model.satisfied)):
        assert "symmetry" not in src and "FOURFOLD" not in src and "v2_f065" not in src
    assert K35.PLACE_YAW_TOL_RAD == pytest.approx(15 * DEG) and (K35.PLACE_HEIGHT_TOL_M, K35.UPRIGHT_MIN, K35.REGION_RADIUS_M, K35.STABLE_MOVE_M) == (0.005, 0.98, 0.02, 0.002)
    users = [p.name for p in ROOT.glob("v2_f0*.py") if "v2_f065_evaluator" in p.read_text() and int(p.name[4:7]) < 65]      # the features scored by version 1 (F066 on use version 2 by instruction)
    assert users == []
    src = (ROOT / "v2_f065_evaluator.py").read_text()
    assert "v2_f063_observer" not in src.split('"""', 2)[2] and "nearest_branch" not in src       # no observer, no yaw estimator
