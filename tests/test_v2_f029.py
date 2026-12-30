"""F029 protocol: scene sampling, the reach / stable-grasp outcome rules, gates, and the frozen scene lists."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f028_skill as K  # noqa: E402
import v2_f029_transfer as T  # noqa: E402


def test_protocol_constants_and_gates():
    assert T.GATES == {"reach": 0.80, "stable_grasp": 0.70} and T.GATED_GROUPS == ("B2_stack_mid_task", "C_drawer_pre_grasp")
    assert set(T.CHECKPOINTS) == {"s1000", "s2000"} and all(v.endswith("checkpoints/012000/pretrained_model") for v in T.CHECKPOINTS.values())
    assert set(T.DRAWER_CAMERAS) == set(K.CAMERAS)                                          # every F028 image slot is filled
    assert K.split_of(T.STACK_SEEDS[0]) == "unassigned" and K.split_of(T.STACK_SEEDS[1]) == "unassigned"


def test_stack_scene_is_deterministic_and_keeps_the_f028_goal_distribution():
    a = T.stack_scene(200007)
    assert a == T.stack_scene(200007) and a != T.stack_scene(200008)
    ref = K.sample_scene(200007)
    assert a["cube_xy"] == ref["cube_xy"] and a["grasp"] == ref["grasp"] and a["cube_yaw"] == ref["cube_yaw"]
    for s in range(200000, 200050):
        sc = T.stack_scene(s)
        A, B, P = (np.asarray(v) for v in (sc["cube_xy"], sc["other"]["xy"], sc["other"]["place_xy"]))
        assert np.linalg.norm(A - B) >= T.MIN_CUBE_GAP_M and np.linalg.norm(A - P) >= T.MIN_CUBE_GAP_M and np.linalg.norm(B - P) >= T.MIN_CUBE_GAP_M
        assert K.CUBE_X[0] <= B[0] <= K.CUBE_X[1] and K.CUBE_Y[0] <= P[1] <= K.CUBE_Y[1]


OK = {"stop": None, "stable_grasp": True, "pos_err_m": 0.004, "rot_err_rad": 0.05, "retained": True, "rise_m": 0.06, "slip_m": 0.001, "min_pos_err_m": 0.003, "rot_err_at_min_pos_rad": 0.05}


def test_reach_and_stable_grasp_are_separate_outcomes():
    assert T.outcomes(OK) == {"reach": True, "stable_grasp": True, "ever_within_tolerance": True, "failure_class": None}
    off = T.outcomes({**OK, "pos_err_m": 0.012, "min_pos_err_m": 0.012})                    # grasped and retained, 12 mm from the goal
    assert (off["reach"], off["stable_grasp"]) == (False, True) and off["failure_class"].startswith("4")
    nograsp = T.outcomes({**OK, "stable_grasp": False, "retained": False, "rise_m": 0.0})   # at the goal, never closed on the object
    assert (nograsp["reach"], nograsp["stable_grasp"]) == (True, False) and nograsp["failure_class"].startswith("6")
    passed_by = T.outcomes({**OK, "pos_err_m": 0.03, "stable_grasp": False, "retained": False})   # was within tolerance, then left
    assert not passed_by["reach"] and passed_by["ever_within_tolerance"] and passed_by["failure_class"].startswith("6")
    stopped = T.outcomes({**OK, "stop": "joint margin (joint 7)"})
    assert (stopped["reach"], stopped["stable_grasp"]) == (False, False) and stopped["failure_class"].startswith("5")
    lift = T.outcomes({**OK, "retention_stop": "arm clearance 0.01"})                       # a monitor stop during the retention lift
    assert lift["reach"] and not lift["stable_grasp"] and lift["failure_class"].startswith("5")
    assert not T.outcomes({**OK, "slip_m": 0.011})["stable_grasp"] and not T.outcomes({**OK, "rot_err_rad": np.radians(10.5)})["reach"]


def test_score_reports_both_rates_with_intervals():
    rows = [OK] * 9 + [{**OK, "stable_grasp": False, "retained": False}] * 1
    s = T.score([{**r, "steps": 80, "success": r["stable_grasp"]} for r in rows])
    assert (s["scored"], s["reach"], s["stable_grasp"], s["f028_success"]) == (10, 10, 9, 9)
    assert s["reach_rate"] == 1.0 and abs(s["stable_grasp_rate"] - 0.9) < 1e-12 and s["stable_grasp_wilson_95"][0] < 0.9 < s["stable_grasp_wilson_95"][1]
    assert T.score([]) == {"scored": 0}


def test_probe_summary_direction_rules():
    p = {"translation": [{"change_along": 0.1}, {"change_along": -0.02}], "rotation": [{"yaw_rad": 0.7, "change_about_z": 0.3}, {"yaw_rad": -0.7, "change_about_z": -0.2}],
         "images": {"blank": {"translation_change_norm": 0.1}, "swap": {"translation_change_norm": 0.2}}, "noise_seed_only_translation_change_norm": 0.03, "base_cosine_to_goal": 0.9}
    s = T.probe_summary([p])
    assert s["translation_response_along_shift_positive"] == 0.5 and s["yaw_response_same_sign"] == 1.0 and s["entries"] == 1


def test_tilt_from_vertical():
    down = np.zeros(26)
    down[17:21] = [0, 1, 0, 0]                                                              # grip site pointing straight down
    g = np.zeros(24)
    assert T.tilt_deg(down, g) < 1e-6
    g[4:7] = [np.radians(20), 0, 0]
    assert abs(T.tilt_deg(down, g) - 20) < 1e-6


@pytest.mark.skipif(not (T.DOCS / "scenes.json").exists(), reason="scene lists not present")
def test_frozen_scene_lists():
    sc = json.loads((T.DOCS / "scenes.json").read_text())
    f28 = json.loads((ROOT / "docs/v2_f028/eval_sets.json").read_text())
    assert sc["A_reference"] == f28["sets"]["C_heldout_goal"][:T.REFERENCE_N] and sc["checkpoints"] == T.CHECKPOINTS and sc["gates"] == T.GATES
    assert [s["seed"] for s in sc["B_stack"]] == list(range(T.STACK_SEEDS[0], T.STACK_SEEDS[1] + 1))
    assert all({k: v for k, v in s.items() if k != "id"} == T.stack_scene(s["seed"]) for s in sc["B_stack"])
    d = sc["C_drawer"]
    assert len(d) == T.DRAWER_N and len({s["seed"] for s in d}) == T.DRAWER_N and all(s["t_entry"] < s["t_close"] < s["t_verified"] for s in d)
    assert all(s["split"] in ("val", "train") for s in d) and not set(s["seed"] for s in d) & set(f28["training_seeds"])
    assert sc["diagnostic_subset"] == {"B_stack": [s["id"] for s in sc["B_stack"][:T.DIAG_N]], "C_drawer": [s["id"] for s in d[:T.DIAG_N]]}


def test_drawer_hold_test_replaces_the_lift_requirement():
    hold = {**OK, "rise_m": 0.0, "retention_mode": "hold"}
    assert T.outcomes(hold)["stable_grasp"] and not T.outcomes({**OK, "rise_m": 0.0})["stable_grasp"]
    assert not T.outcomes({**hold, "retained": False})["stable_grasp"] and not T.outcomes({**hold, "slip_m": 0.02})["stable_grasp"]
