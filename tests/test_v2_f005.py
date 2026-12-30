"""F005 diagnostic helpers (v2_f005_diagnose.py): pure functions on synthetic arrays. Needs numpy."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f005_diagnose as F  # noqa: E402


def chunks(N=6, H=50, switch=None):
    rng = np.random.default_rng(0)
    G = np.zeros((N, H, 12))
    G[..., :6] = rng.normal(0, 0.1, (N, H, 6))
    G[..., 6], G[..., 11] = -1.0, -1.0
    if switch is not None:
        G[0, switch:, 6] = 1.0
    return G


def metrics(P, G, PAD=None, phases=None):
    PAD = np.zeros(G.shape[:2], bool) if PAD is None else PAD
    return F.openloop_metrics(P, G, PAD, np.full(12, 0.1), phases or ["approach"] * len(G), np.zeros_like(G), np.zeros_like(G))


def test_phase_groups_cover_the_planner_phases():
    assert [F.phase_group(n) for n in ("retreat_move", "transit", "descend", "close", "verify", "lift_off", "cp_lift", "withdraw_lift", "level", "cp_extraction", "carry")] == \
        ["retreat", "approach", "approach", "grasp", "grasp", "lift", "lift", "extraction", "extraction", "extraction", "other"]


def test_open_loop_metrics_are_zero_for_a_perfect_prediction_and_scale_with_the_error():
    G = chunks()
    m = metrics(G.copy(), G)
    assert m["policy"]["all_positions"]["arm_error_over_std"] == 0 and m["gripper"]["sign_accuracy"] == 1.0 and m["mode"]["accuracy"] == 1.0
    assert m["commanded_displacement_error"]["over_10_steps"]["translation_error_mm"]["mean"] == 0
    P = G.copy()
    P[..., :3] += 0.02                                                 # 1 mm per step on every translation channel
    m = metrics(P, G)
    assert abs(m["policy"]["all_positions"]["arm_translation_mm_per_step"] - 1.0) < 1e-6 and abs(m["policy"]["all_positions"]["arm_error_over_std"] - 0.1) < 1e-6
    assert abs(m["commanded_displacement_error"]["over_10_steps"]["translation_error_mm"]["mean"] - 10 * np.sqrt(3)) < 1e-6      # the bias accumulates over the executed steps
    assert m["baseline_mean_action"]["all_positions"]["arm_error_over_std"] > 0.5


def test_padding_and_phase_selection():
    G = chunks()
    P = G.copy()
    P[0, 40:, :6] += 5.0                                               # error only where the first chunk runs past its episode
    PAD = np.zeros(G.shape[:2], bool)
    PAD[0, 40:] = True
    assert metrics(P, G, PAD)["policy"]["all_positions"]["arm_error_over_std"] == 0
    P = G.copy()
    P[3:, :10, 0] += 0.1
    m = metrics(P, G, phases=["approach"] * 3 + ["extraction"] * 3)
    assert m["by_phase_executed_positions"]["approach"]["arm_error_over_std"] == 0 and m["by_phase_executed_positions"]["extraction"]["arm_error_over_std"] > 0


def test_gripper_switch_timing_and_false_base_activation():
    G = chunks(switch=20)
    P = G.copy()
    P[0, :, 6] = np.where(np.arange(50) >= 25, 0.9, -0.9)             # the predicted switch is 5 steps late
    P[1, 3, 11] = 0.4                                                  # one false base step inside the executed positions
    m = metrics(P, G)
    g = m["gripper"]
    assert g["chunks_with_an_expert_switch"] == 1 and g["predicted_switch_minus_expert_steps"]["median"] == 5 and g["switch_missed_or_wrong_start"] == 0
    assert abs(g["sign_accuracy_within_10_steps_of_an_expert_switch"] - (1 - 5 / 21)) < 1e-9
    assert m["mode"]["chunks_with_a_false_base_step_in_executed_positions"] == 1 and abs(m["mode"]["false_base_activation_rate_on_arm_steps"] - 1 / 300) < 1e-9
    P[0, :, 6] = -0.9                                                  # never switches
    assert metrics(P, G)["gripper"]["switch_missed_or_wrong_start"] == 1


def test_mechanism_labels_follow_the_recorded_measurements():
    ref = {"hand_to_cup_m_at_end_of_free_approach": {"p95": 0.18}}
    base = {"start_state_stop": False, "extraction_success": False, "ended_by": "monitor_stop", "stop_reason": "clearance 0.0171 m < 0.018", "min_hand_to_cup_m": 0.06, "reached_pregrasp_region": True}
    assert F.mechanism({**base, "start_state_stop": True}, ref).startswith("admission")
    assert F.mechanism({**base, "extraction_success": True}, ref) == "success"
    assert F.mechanism({**base, "deviation_from_expert_at_stop_m": 0.004}, ref).startswith("D margin")
    assert F.mechanism({**base, "deviation_from_expert_at_stop_m": 0.05}, ref).startswith("B drift")
    assert "no expert path" in F.mechanism(base, ref) and "inside the pre-grasp region" in F.mechanism(base, ref)
    assert F.mechanism({**base, "stop_reason": "base drift 0.0022 m"}, ref).startswith("C mode")
    assert F.mechanism({**base, "ended_by": "step_limit", "stop_reason": ""}, ref) == "no grasp by the step limit: reached the pre-grasp region"


def test_quaternion_helpers():
    assert abs(F.quat_angle([1, 0, 0, 0], [-1, 0, 0, 0])) < 1e-9          # the same rotation
    assert abs(F.quat_angle([1, 0, 0, 0], [0, 0, 0, 1]) - np.pi) < 1e-9
    Rz = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert np.allclose(np.abs(F.mat_quat(Rz)), [np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
    assert np.allclose(np.abs(F.mat_quat(np.diag([1.0, -1, -1]))), [0, 1, 0, 0])                 # half turn: the trace branch is not usable
