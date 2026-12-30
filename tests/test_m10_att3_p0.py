"""ATT3-P0 offline analysis helpers (CPU only)."""
import importlib.util
from pathlib import Path

import pytest

P = Path(__file__).resolve().parents[1] / "docs/scale001/m10/ddce/att3/p0_analysis.py"


@pytest.fixture(scope="module")
def A():
    spec = importlib.util.spec_from_file_location("att3_p0", P)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_first_fail_follows_option_order(A):
    assert A.first_fail({"grasp_m": -0.001, "grasp_by": ["ice_cube_l", "hand"], "place_m": -1, "place_by": ["x", "y"], "joint_rad": -1}) == "grasp_clearance:ice_cube_l"
    assert A.first_fail({"grasp_m": 0.0, "grasp_by": ["a", "b"], "place_m": -0.002, "place_by": ["extra", "hand"], "joint_rad": -1}) == "place_clearance:extra"
    assert A.first_fail({"grasp_m": 0.01, "grasp_by": ["a", "b"], "place_m": 0.01, "place_by": ["a", "b"], "joint_rad": -0.01}) == "joint_margin"
    assert A.first_fail({"grasp_m": 0.01, "grasp_by": ["a", "b"], "place_m": 0.01, "place_by": ["a", "b"], "joint_rad": 0.0}) == "passes"


def test_unsat_uses_the_skill_radius(A):
    g = [[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]]
    xy = [[0.0, A.RADIUS * 0.9], [0.1 + A.RADIUS * 1.1, 0.1], [0.5, 0.5]]
    assert A.unsat(xy, g) == [1, 2]


def test_goals_come_from_the_pure_task_generator(A):
    g = A.goals("distinct_crowded_560204")
    assert len(g) == 3 and abs(g[0][0] - 0.0518028987025014) < 1e-12


def test_plan_vs_moves_aligns_replans_by_after_moves(A):
    ep = {"plans": [{"action": "SELECT", "steps": [{"object": 0, "candidate": "a"}, {"object": 1, "candidate": "b"}]},
                    {"action": "SELECT", "replan": {"after_moves": 1}, "steps": [{"object": 2, "candidate": "c"}]}],
          "moves": [{"object": 0, "candidate": "a", "complete": True, "stop": None}, {"object": 2, "candidate": "d", "complete": False, "stop": None}]}
    out = A.plan_vs_moves(ep)
    assert [(x["plan"], x["position"], x["same"]) for x in out] == [("initial", "first", True), ("replan", "first", False)]
