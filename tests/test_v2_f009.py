"""F009 oracle grasp-intent state (v2_f009_intent.py): SE(3) relative target, provenance and decision rule. Needs numpy."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_dataset as DS  # noqa: E402
import v2_f009_intent as F  # noqa: E402


def rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def rx(a):
    return np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])


def test_quaternion_matrix_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = F.quat_mat(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1) < 1e-12
        q2 = F.mat_quat(R)
        assert np.allclose(q2, q) or np.allclose(q2, -q)
    assert np.allclose(F.quat_mat([np.cos(0.3), 0, 0, np.sin(0.3)]), rz(0.6))


def test_relative_target_is_the_grasp_in_the_hand_frame():
    Re, pe = rz(0.8) @ rx(2.9), np.array([1.0, -0.5, 0.9])
    rel_R, rel_p = rx(0.4) @ rz(-0.2), np.array([0.03, -0.12, 0.25])
    Rg, pg = Re @ rel_R, pe + Re @ rel_p
    out = F.relative_target(pe, F.mat_quat(Re), pg, Rg)
    assert np.allclose(out[:3], rel_p)
    ang = np.linalg.norm(out[3:])
    axis = out[3:] / ang
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    assert np.allclose(np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K, rel_R)          # Rodrigues: the rotation vector reproduces the relative rotation
    assert np.allclose(F.relative_target(pg, F.mat_quat(Rg), pg, Rg), 0, atol=1e-9)               # zero when the hand is at the target
    W = rz(1.3)
    moved = F.relative_target(W @ pe + 2.0, F.mat_quat(W @ Re), W @ pg + 2.0, W @ Rg)             # invariant to moving hand and target together
    assert np.allclose(moved, out)


def test_intent_state_keeps_the_f004_channels_and_uses_only_the_current_hand():
    rng = np.random.default_rng(4)
    T = 10
    steps = {"obs.joint_pos": rng.normal(size=(T, 7)), "obs.joint_vel": rng.normal(size=(T, 7)), "obs.eef_pos": rng.normal(size=(T, 3)), "obs.eef_quat": np.tile([0.0, 0.0, 1.0, 0.0], (T, 1)),
             "obs.gripper_qpos": rng.normal(size=(T, 2)), "obs.base_pose": np.tile([1.0, 2.0, 0.3], (T, 1)), "action": np.zeros((T, 12))}
    gp, gR = np.array([1.2, 2.1, 0.8]), rz(0.4)
    X = F.intent_state(steps, gp, gR)
    assert X.shape == (T, 32) and F.STATE_NAMES[:26] == DS.BASE_STATE_NAMES and len(F.STATE_NAMES) == 32
    assert np.array_equal(X[:, :26], DS.policy_state(steps, "base"))
    assert np.allclose(X[3, 26:], F.relative_target(steps["obs.eef_pos"][3], steps["obs.eef_quat"][3], gp, gR))
    later = {k: v.copy() for k, v in steps.items()}
    later["obs.eef_pos"][6:] += 1.0                                                               # the future hand path does not change earlier rows
    assert np.array_equal(F.intent_state(later, gp, gR)[:6], X[:6])
    assert all(n.startswith("grasp_") and n.endswith("_eef") for n in F.INTENT_NAMES)


def test_selected_grasp_requires_a_unique_match(tmp_path):
    ep = tmp_path / "ep"
    (ep / "grasps").mkdir(parents=True)
    ch = {"cand": 1, "axis": "short", "depth_m": 0.005, "tilt_deg": 30, "azimuth_deg": 17.7, "roll": "roll_b", "kind": "joint"}
    other = {**ch, "roll": "roll_a"}
    grasp = lambda c, x: {**c, "grasp_site": [x, 0.0, 0.8], "Rg": np.eye(3).tolist()}
    (ep / "collection.json").write_text(json.dumps({"v1_result": {"seed": 7, "integration": {"phases": {"planning": {"chosen_grasp": ch, "chosen_plan": {"gi": 0}}}}}}))
    (ep / "grasps/seed_7.json").write_text(json.dumps({"grasps": [grasp(other, 0.1), grasp(ch, 0.2)]}))
    gp, gR, prov = F.selected_grasp(ep)
    assert np.allclose(gp, [0.2, 0.0, 0.8]) and prov["candidate_index"] == 1
    (ep / "grasps/seed_7.json").write_text(json.dumps({"grasps": [grasp(ch, 0.1), grasp(ch, 0.2)]}))
    with pytest.raises(ValueError):
        F.selected_grasp(ep)
    (ep / "grasps/seed_7.json").write_text(json.dumps({"grasps": [grasp(other, 0.1)]}))
    with pytest.raises(ValueError):
        F.selected_grasp(ep)


def test_decision_rule_is_the_predeclared_one():
    assert (F.STRONG_MAX, F.BAND) == (0.246, 0.10) and F.REF["held_out_approach"] == 0.352
    assert F.decide(0.24)["classification"] == "strong target-geometry effect" and F.decide(0.34)["classification"] == "little effect" and F.decide(0.29)["classification"] == "intermediate"
