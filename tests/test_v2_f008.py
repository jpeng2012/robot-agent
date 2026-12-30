"""F008 oracle target-pose state (v2_f008_oracle.py): frame transform, representation and decision rule. Needs numpy."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_dataset as DS  # noqa: E402
import v2_f008_oracle as F  # noqa: E402


def qz(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def test_rotation_vector_convention():
    assert np.allclose(F.rotvec([1, 0, 0, 0]), 0) and np.allclose(F.rotvec(qz(0.7)), [0, 0, 0.7])
    assert np.allclose(F.rotvec(-qz(0.7)), [0, 0, 0.7])                                          # q and -q are the same rotation
    assert np.allclose(F.rotvec(qz(-1.2)), [0, 0, -1.2]) and np.allclose(np.linalg.norm(F.rotvec(qz(3.5))), 2 * np.pi - 3.5)      # the angle stays in [0, pi]
    assert F.rotvec(np.stack([qz(0.1), qz(0.2)])).shape == (2, 3)


def test_cup_pose_is_expressed_in_the_current_base_frame():
    cup_b, yaw_c = np.array([0.30, -0.20, 0.78]), -1.1                                           # the cup as the robot sees it
    out = []
    for bx, by, yaw in ((0.9, -0.85, np.pi / 2), (3.6, -1.0, np.pi / 2), (-2.0, 5.0, 0.4)):      # three world placements of the same relative pose
        R = DS.base_to_world(yaw)
        p_w = R @ np.array([cup_b[0], cup_b[1], 0.0]) + np.array([bx, by, cup_b[2]])
        q_w = DS._quat_mul(qz(yaw), qz(yaw_c))
        out.append(F.cup_pose_base(p_w, q_w, np.array([bx, by, yaw])))
    assert all(np.allclose(o, out[0], atol=1e-9) for o in out)
    assert np.allclose(out[0][:3], cup_b) and np.allclose(out[0][3:], [0, 0, yaw_c])             # height stays the world height, yaw relative to the base


def episode(T=12):
    rng = np.random.default_rng(3)
    steps = {"obs.joint_pos": rng.normal(size=(T, 7)), "obs.joint_vel": rng.normal(size=(T, 7)), "obs.eef_pos": rng.normal(size=(T, 3)), "obs.eef_quat": np.tile([0.0, 0.0, 1.0, 0.0], (T, 1)),
             "obs.gripper_qpos": rng.normal(size=(T, 2)), "obs.base_pose": np.tile([1.0, 2.0, 0.3], (T, 1)) + rng.normal(scale=0.01, size=(T, 3))}
    priv = {"priv.obj_pos": rng.normal(size=(T, 3)), "priv.obj_quat": np.stack([qz(a) for a in rng.uniform(-2, 2, T)])}
    return steps, priv


def test_oracle_state_keeps_the_f004_channels_and_uses_only_the_same_step():
    steps, priv = episode()
    X = F.oracle_state(steps, priv)
    assert X.shape == (12, 32) and len(F.STATE_NAMES) == 32 and F.STATE_NAMES[:26] == DS.BASE_STATE_NAMES and F.STATE_NAMES[26:] == F.ORACLE_NAMES
    assert np.array_equal(X[:, :26], DS.policy_state(steps, "base"))                             # the 26 robot channels and their order are untouched
    assert np.allclose(X[5, 26:], F.cup_pose_base(priv["priv.obj_pos"][5], priv["priv.obj_quat"][5], steps["obs.base_pose"][5]))
    later = {k: v.copy() for k, v in priv.items()}
    later["priv.obj_pos"][6:] += 1.0                                                             # changing the future cup trajectory ...
    later["priv.obj_quat"][6:] = qz(1.0)
    assert np.array_equal(F.oracle_state(steps, later)[:6], X[:6])                               # ... does not change earlier rows
    assert not set(F.ORACLE_NAMES) & {"phase", "grasp", "waypoint", "success"} and all(n.startswith("cup_") for n in F.ORACLE_NAMES)


def test_decision_rule_and_references():
    c = lambda v: F.decide(v)["classification"]
    assert c(0.246) == "strong target-geometry effect" and c(0.20) == "strong target-geometry effect"
    assert c(0.34) == "little effect" and c(0.317) == "little effect" and c(0.38) == "little effect"
    assert c(0.30) == "intermediate" and c(0.25) == "intermediate" and c(0.40) == "intermediate"
    assert F.REF == {"held_out_approach": 0.352, "in_sample_approach": 0.181, "held_out_arm": 0.187, "displacement_mm": 17.5, "gripper_timing_steps": 5.2} and (F.STRONG_MAX, F.BAND) == (0.246, 0.10)
    assert abs(F.decide(0.246)["relative_change"] + 0.106 / 0.352) < 1e-9
