"""F028 shared contracts: subgoal vector, scene sampling and splits, the scripted expert, outcome rule, protocol."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f028_skill as K  # noqa: E402
import v2_f028_stage1 as S1  # noqa: E402

R_DOWN = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])                # grip site pointing down


def test_contract_constants():
    assert (K.FPS, K.CHUNK, K.EXEC_CHUNK, K.N_OBS_STEPS, K.GOAL_DIM) == (20, 50, 10, 1, 24)
    assert len(K.ACTION_LAYOUT) == 12 and len(K.GOAL_NAMES) == K.GOAL_DIM and K.SKILLS[0] == "reach_to_grasp"
    assert (K.GOAL_POS_TOL_M, K.STABLE_GRASP_STEPS, K.SLIP_M, K.MAX_STEPS) == (0.010, 10, 0.010, 200)
    assert abs(np.degrees(K.GOAL_ROT_TOL_RAD) - 10.0) < 1e-9
    assert S1.GATES == {"expert": 0.95, "A_seen": 0.90, "B_heldout_start": 0.85, "C_heldout_goal": 0.80, "E_perturbation": 0.75}


def test_rotation_vector_round_trip_and_left_multiplication():
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = rng.normal(size=3)
        r *= rng.uniform(0, np.pi - 1e-3) / np.linalg.norm(r)
        assert np.allclose(K.mat_to_rotvec(K.rotvec_to_mat(r)), r, atol=1e-8)
    R = K.rotvec_to_mat([0.3, -0.2, 0.5])
    Rg = K.rz(0.4) @ R                                                  # goal = rotation about the base z axis applied on the left
    assert np.allclose(K.mat_to_rotvec(Rg @ R.T), [0, 0, 0.4], atol=1e-9)


def test_goal_vector_is_relative_to_the_current_end_effector_and_masks_absent_parts():
    sg = K.make_subgoal("reach_to_grasp", ee_pos=[0.5, 0.1, 0.83], ee_R=K.rz(0.3) @ R_DOWN)
    g = K.goal_vector(sg, [0.4, 0.0, 1.0], R_DOWN)
    assert g.shape == (24,) and g.dtype == np.float32
    assert g[0] == 1 and np.allclose(g[1:4], [0.1, 0.1, -0.17], atol=1e-6) and np.allclose(g[4:7], [0, 0, 0.3], atol=1e-6)
    assert g[7] == 0 and g[11] == 0 and not g[8:11].any() and not g[12:16].any()            # object and region parts absent
    assert g[16] == 1 and g[16:].sum() == 1
    # moving the hand and the goal together leaves the vector unchanged; at the goal it is zero
    sg2 = K.make_subgoal("reach_to_grasp", ee_pos=[0.7, -0.2, 0.93], ee_R=K.rz(0.3) @ R_DOWN)
    assert np.allclose(K.goal_vector(sg2, [0.6, -0.3, 1.1], R_DOWN), g, atol=1e-6)
    assert np.allclose(K.goal_vector(sg, sg["ee_pos"], sg["ee_R"])[1:7], 0, atol=1e-7)
    full = K.goal_vector(K.make_subgoal("place", obj_pos=[0.5, 0, 0.9], region=[0.6, 0.1, 0.8, 0.05]), [0.4, 0, 1.0], R_DOWN)
    assert full[0] == 0 and full[7] == 1 and full[11] == 1 and abs(full[15] - 0.05) < 1e-7 and full[16 + K.SKILLS.index("place")] == 1


def test_scene_sampling_is_deterministic_split_by_seed_and_start_seed_changes_only_the_start():
    a, b = K.sample_scene(110007), K.sample_scene(110007)
    assert a == b and a != K.sample_scene(110008)
    c = K.sample_scene(110007, start_seed=130003)
    assert c["cube_xy"] == a["cube_xy"] and c["grasp"] == a["grasp"] and c["start"] != a["start"] and c["start"]["seed"] == 130003
    assert [K.split_of(s) for s in (100000, 110000, 120000, 130000, 5)] == ["expert_validation", "train", "heldout_goal", "heldout_start", "unassigned"]
    lo, hi = zip(*K.SPLITS.values())
    assert all(h < l for h, l in zip(sorted(hi)[:-1], sorted(lo)[1:]))                       # disjoint seed ranges
    for s in range(110000, 110200):
        sc = K.sample_scene(s)
        assert K.CUBE_X[0] <= sc["cube_xy"][0] <= K.CUBE_X[1] and abs(sc["grasp"]["tilt_rad"]) <= K.GRASP_TILT and abs(sc["grasp"]["offset_m"]) <= K.GRASP_OFFSET_M


def test_grasp_pose_aligns_the_closing_axis_with_a_cube_face_and_takes_the_nearer_hand_yaw():
    for yaw in (-2.5, -0.3, 0.9, 3.0):
        for face in (0, 1):
            p, R = K.grasp_pose([0.1, 0.2, 0.82], yaw, {"face": face, "offset_m": 0.0, "height_m": 0.005, "tilt_rad": 0.0}, R_DOWN, closing_axis_angle=np.pi / 2)
            d = np.arctan2(R[1, 0], R[0, 0])                            # hand yaw change from the reference
            assert -np.pi / 2 - 1e-9 <= d <= np.pi / 2 + 1e-9
            closing = np.pi / 2 + d
            assert abs(np.sin(closing - (yaw + face * np.pi / 2))) < 1e-9                    # parallel to a face normal
            assert np.allclose(p, [0.1, 0.2, 0.825]) and R[2, 2] < -0.999
    p0, R0 = K.grasp_pose([0, 0, 0.82], 0.0, {"face": 0, "offset_m": 0.0, "height_m": 0.0, "tilt_rad": 0.0}, R_DOWN, 0.0)
    p1, R1 = K.grasp_pose([0, 0, 0.82], 0.0, {"face": 0, "offset_m": 0.01, "height_m": 0.0, "tilt_rad": 0.2}, R_DOWN, 0.0)
    assert np.allclose(p1 - p0, [0, 0.01, 0]) and abs(np.linalg.norm(K.mat_to_rotvec(R1 @ R0.T)) - 0.2) < 1e-9   # offset is perpendicular to the closing axis


def _g(rel_p, rel_r=(0, 0, 0)):
    g = np.zeros(24, np.float32)
    g[0], g[1:4], g[4:7], g[16] = 1, rel_p, rel_r, 1
    return g


def test_expert_phases_follow_from_the_observation_and_the_subgoal_only():
    a, open_f, still = np.array([0, 0, -1.0]), np.array([0.04, -0.04]), np.zeros(7)
    act, lab = K.expert_action(_g([0.10, 0.05, -0.20]), a, open_f, still)
    assert lab == "align" and act[6] == -1 and act[11] == -1 and not act[7:11].any() and np.abs(act[:6]).max() <= K.MAX_CMD + 1e-9
    assert act[0] > 0 and act[1] > 0 and act[2] < 0                                         # toward the pre-grasp point above the goal
    act, lab = K.expert_action(_g([0.0, 0.0, -0.07]), a, open_f, still)                     # at the pre-grasp point, aligned
    assert lab == "descend" and act[2] < 0 and abs(act[2]) <= K.DESCEND_CMD + 1e-9
    assert K.expert_action(_g([0.006, 0.0, -0.07]), a, open_f, still)[1] == "align"         # tight tolerance at the pre-grasp height
    assert K.expert_action(_g([0.006, 0.0, -0.03]), a, open_f, still)[1] == "descend"       # looser once the descent is under way
    act, lab = K.expert_action(_g([0.001, 0.0, -0.001]), a, open_f, still)
    assert lab == "close" and act[6] == 1
    assert K.expert_action(_g([0.001, 0.0, -0.001]), a, open_f, np.full(7, 0.3))[1] != "close"      # not while the arm is still moving
    assert K.expert_action(_g([0.02, 0.0, 0.0]), a, np.array([0.03, -0.03]), still)[1] == "close"   # fingers already closing: keep closing
    assert K.servo_action(_g([0.10, 0.05, -0.20]), open_f, still)[1] == "servo"
    assert not K.DS.action_violations(act)


def test_outcome_rule_orders_the_failure_reasons():
    ok = {"stop": None, "stable_grasp": True, "pos_err_m": 0.004, "rot_err_rad": 0.05, "retained": True, "rise_m": 0.06, "slip_m": 0.001}
    assert K.skill_outcome(ok) == {"success": True, "reason": None}
    assert K.skill_outcome({**ok, "stop": "robot contact with the table"})["reason"].startswith("monitor")
    assert K.skill_outcome({**ok, "stable_grasp": False})["reason"].startswith("no stable grasp")
    assert K.skill_outcome({**ok, "pos_err_m": 0.0101})["reason"] == "grasped away from the subgoal pose"
    assert K.skill_outcome({**ok, "rot_err_rad": np.radians(10.1)})["reason"] == "grasped away from the subgoal pose"
    assert K.skill_outcome({**ok, "rise_m": 0.03})["reason"].startswith("grasp not retained")
    assert K.skill_outcome({**ok, "slip_m": 0.011})["reason"].startswith("object slipped")


def test_score_excludes_invalid_starts_and_reports_a_wilson_interval():
    row = {"valid": True, "success": True, "stop": None, "stable_grasp": True, "retained": True, "pos_err_m": 0.003, "rot_err_rad": 0.02, "steps": 80, "path_m": 0.3, "commanded_path_m": 0.5, "reason": None}
    s = S1.score([row] * 8 + [{**row, "success": False, "reason": "grasped away from the subgoal pose"}] * 2 + [{"valid": False}])
    assert (s["episodes"], s["invalid_starts"], s["scored"], s["successes"]) == (11, 1, 10, 8) and abs(s["success_rate"] - 0.8) < 1e-12
    lo, hi = s["wilson_95"]
    assert 0.49 < lo < 0.8 < hi < 0.95 and K.wilson(0, 0) == (None, None)


@pytest.mark.skipif(not (S1.DOCS / "eval_sets.json").exists(), reason="evaluation sets not present")
def test_frozen_evaluation_sets_keep_the_splits_apart():
    e = json.loads((S1.DOCS / "eval_sets.json").read_text())
    train, s = set(e["training_seeds"]), e["sets"]
    assert all(K.split_of(x) == "train" for x in train)
    assert all(r["seed"] in train for k in ("A_seen", "B_heldout_start", "D_goal_switch", "E_perturbation", "F_blank", "F_swap") for r in s[k])
    assert all(K.split_of(r["seed"]) == "heldout_goal" and r["seed"] not in train for r in s["C_heldout_goal"])
    assert all(K.split_of(r["start_seed"]) == "heldout_start" for r in s["B_heldout_start"])
    assert all(r["grasp"]["face"] == 1 - K.sample_scene(r["seed"])["grasp"]["face"] for r in s["D_goal_switch"])
    assert [len(s[k]) for k in ("A_seen", "B_heldout_start", "C_heldout_goal", "D_goal_switch", "E_perturbation", "F_blank", "F_swap")] == [50, 50, 50, 50, 50, 25, 25]
