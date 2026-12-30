"""F035: the two-skill interface (goal vector, goal-normalization floor), the Skill B expert and verdict, scene splits,
the frozen protocol and outcome rule, and the recorded manifests and checks."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
P = pytest.importorskip("v2_f035_multiskill")
K, K35 = P.K, P.K35

DOWN = np.diag([1.0, -1.0, -1.0])                                       # grip site pointing down
F028_GOAL_STD = np.array([0.0, 0.0306, 0.0629, 0.0589, 0.0235, 0.0369, 0.3861] + [0.0] * 17, np.float32)
F028_GOAL_MEAN = np.array([1.0, 0.0086, -0.0004, -0.0588, -0.0004, 0.0005, 0.0104] + [0.0] * 9 + [1.0] + [0.0] * 7, np.float32)


def _goal_a():
    return K.goal_vector(K.make_subgoal("reach_to_grasp", ee_pos=[0.1, 0.0, 0.85], ee_R=DOWN), [0.0, 0.05, 1.0], DOWN)


def _goal_b(eef=(0.0, 0.0, 0.85), dest=(0.2, 0.1, 0.85)):
    sg = K.make_subgoal("place", ee_pos=dest, ee_R=DOWN, obj_pos=[eef[0], eef[1], eef[2] - 0.01], region=[dest[0], dest[1], 0.82, 0.02])
    return K.goal_vector(sg, eef, DOWN)


def test_protocol_is_frozen_and_matches_the_code():
    f = P.DOCS / "protocol.json"
    if not f.exists():
        pytest.skip("protocol not present")
    p = json.loads(f.read_text())
    assert p == json.loads(json.dumps(P.protocol()))
    assert p["state_normalization"] == "state-norm-floor-v2" and p["goal_normalization"] == K35.GOAL_FLOORED and p["training"]["runs"] == 2
    assert p["interface"]["architecture_change"].startswith("none") and set(p["base_checkpoints"]) == {"base_s1000", "base_s2000"}
    assert p["gates"]["skill_b_heldout_scene"] == p["gates"]["skill_b_heldout_destination"] == 0.80 and p["gates"]["drawer_regression_points"] == p["gates"]["stack_regression_points"] == 5.0


def test_one_goal_vector_serves_both_skills():
    a, b = _goal_a(), _goal_b()
    assert a.shape == b.shape == (K.GOAL_DIM,)
    assert a[0] == 1 and not a[7:16].any() and a[16] == 1 and a[17:].sum() == 0                       # reach-to-grasp requests are F028's, unchanged
    assert b[[0, 7, 11]].tolist() == [1, 1, 1] and b[16 + K.SKILLS.index("place")] == 1 and b[16:].sum() == 1
    assert np.allclose(b[1:4], [0.2, 0.1, 0.0]) and np.allclose(b[12:15], [0.2, 0.1, -0.03]) and np.isclose(b[15], 0.02)
    assert not np.array_equal(_goal_b(dest=(0.2, 0.1, 0.85)), _goal_b(dest=(0.2, -0.1, 0.85)))         # different destinations from the same state differ
    assert K35.SKILL_IDS == {"reach_to_grasp": "reach_to_grasp", "transport_and_place": "place"}
    for g in (a, b):
        K35.validate_goal(g)
    bad = b.copy()
    bad[17] = 1.0
    with pytest.raises(ValueError):
        K35.validate_goal(bad)
    with pytest.raises(ValueError):
        K35.validate_goal(np.full(K.GOAL_DIM, np.nan))


def test_goal_floor_leaves_skill_a_inputs_unchanged_and_bounds_skill_b_inputs():
    legacy, floored = np.maximum(F028_GOAL_STD, np.float32(1e-6)), K35.goal_std(F028_GOAL_STD)
    assert np.array_equal(floored[1:7], legacy[1:7]) and (floored[[0, 7, 11]] == 1).all() and (floored[16:] == 1).all()        # end-effector statistics untouched
    a, b = _goal_a(), _goal_b()
    assert np.array_equal((a - F028_GOAL_MEAN) / legacy, (a - F028_GOAL_MEAN) / floored)
    assert np.abs((b - F028_GOAL_MEAN) / legacy).max() > 1e4 and np.abs((b - F028_GOAL_MEAN) / floored)[[0] + list(range(7, 24))].max() <= 3.0


def test_expert_law_phases():
    a, jv, f0 = DOWN[:, 2], np.zeros(7), 0.02
    lab = lambda g, f: K35.place_action(g, a, np.array([f, -f]), jv, f0)[1]  # noqa: E731
    assert lab(_goal_b(eef=(0, 0, 0.85)), 0.02) == "lift"                                              # holding, at the support height, far from the destination
    assert lab(_goal_b(eef=(0, 0, 0.92)), 0.02) == "transport"
    assert lab(_goal_b(eef=(0.2, 0.1, 0.92)), 0.02) == "descend"
    assert lab(_goal_b(eef=(0.2, 0.1, 0.851)), 0.02) == "release"
    assert lab(_goal_b(eef=(0.2, 0.1, 0.851)), 0.03) == "release"                                      # fingers already opening: keep opening
    assert lab(_goal_b(eef=(0.2, 0.1, 0.851)), 0.04) == "retreat"
    act, _ = K35.place_action(_goal_b(eef=(0, 0, 0.85)), a, np.array([0.02, -0.02]), jv, f0)
    assert act[6] == 1.0 and act[2] > 0 and act[0] == act[1] == 0 and act[11] == -1.0 and not act[7:11].any()      # straight up, gripper closed
    act, _ = K35.place_action(_goal_b(eef=(0.2, 0.1, 0.851)), a, np.array([0.04, -0.04]), jv, f0)
    assert act[6] == -1.0 and act[2] > 0


def _d(**kw):
    d = {"radius_m": 0.02, "lifted": True, "reached_region_grasped": True, "grasp_lost": False, "released": True, "release_height_m": 0.0, "release_xy_err_m": 0.002, "final_xy_err_m": 0.002,
         "final_yaw_err_rad": 0.01, "final_height_err_m": 0.0, "upright": True, "hand_clear": True, "post_release_move_m": 0.0, "stop": None}
    d.update(kw)
    return d


def test_outcome_stages_and_failure_classes():
    o = K35.place_outcome(_d())
    assert o["success"] and o["failure_class"] is None and all(o["stages"].values())
    cls = lambda **kw: K35.place_outcome(_d(**kw))["failure_class"]  # noqa: E731
    F = K35.FAILURES
    assert cls(stop="joint margin (joint 7)") == F[6] and cls(defect=True) == F[7]
    assert cls(grasp_lost=True, released=False, reached_region_grasped=False) == F[1]
    assert cls(released=False, reached_region_grasped=False) == F[0] and cls(released=False) == F[4]   # never arrived / arrived and never let go
    assert cls(release_height_m=0.05, final_xy_err_m=0.03) == F[4]                                     # dropped from height
    assert cls(release_xy_err_m=0.12, final_xy_err_m=0.12) == F[2] and cls(release_xy_err_m=0.03, final_xy_err_m=0.03) == F[3]
    assert cls(final_yaw_err_rad=0.5) == F[3] and cls(hand_clear=False) == F[4] and cls(post_release_move_m=0.01, final_xy_err_m=0.03) == F[5]
    o = K35.place_outcome(_d(final_xy_err_m=0.03, release_xy_err_m=0.03))
    assert not o["success"] and o["stages"]["transport"] and not o["stages"]["placement"]              # reaching the destination is not a successful placement


def test_scenes_and_splits():
    s = K35.sample_scene(210000)
    assert s == K35.sample_scene(210000) and s["cube_xy"] == K.sample_scene(210000)["cube_xy"]          # the grasp scene is F028's for the seed
    for seed in range(210000, 210200):
        sc = K35.sample_scene(seed)
        d = sc["destination"]
        assert not K35.in_zone(d["xy"]) and np.linalg.norm(np.asarray(d["xy"]) - np.asarray(sc["cube_xy"])) >= K35.MIN_TRANSPORT_M and abs(d["yaw"]) <= K35.DEST_YAW
    zone = [K35.sample_scene(seed)["destination"] for seed in range(230000, 230100)]
    assert all(d is None or K35.in_zone(d["xy"]) for d in zone) and sum(d is not None for d in zone) > 80
    assert K35.sample_scene(240000, zone=False, dest_seed=1)["destination"] != K35.sample_scene(240000, zone=False, dest_seed=2)["destination"]
    assert K35.sample_scene(240000, zone=False, dest_seed=1)["carry"] == K35.sample_scene(240000, zone=False, dest_seed=2)["carry"]      # same grasp state, another destination
    rng = sorted(K35.SPLITS.values()) + sorted(K.SPLITS.values())
    assert all(a[1] < b[0] or b[1] < a[0] for i, a in enumerate(rng) for b in rng[i + 1:])             # no overlap, also with F028's splits
    assert K35.split_of(210005) == "train" and K35.split_of(230001) == "heldout_destination" and K35.split_of(110000) == "train"


def test_outcome_rule_and_steps():
    g = lambda b1, r1, b2, r2: {"s1000": {"skill_b": b1, "retention": r1}, "s2000": {"skill_b": b2, "retention": r2}}  # noqa: E731
    assert P.outcome(g(True, True, True, True))["label"] == "A" and P.outcome(g(True, True, True, False))["label"] == "B"      # Skill B without Skill A is not a pass
    assert P.outcome(g(True, True, False, True))["label"] == "C" and P.outcome(g(False, True, True, False))["label"] == "D"
    assert P.steps_for(66939) == 6000 and P.steps_for(88000) == 7900
    d = P.paired([1, 1, 1, 0], [0, 1, 0, 0])
    assert d["only_first"] == 2 and d["only_second"] == 0 and d["difference_points"]["estimate"] == 50.0


def test_recorded_manifests():
    f = P.DOCS / "manifests.json"
    if not f.exists():
        pytest.skip("manifests not present")
    m = json.loads(f.read_text())
    v = m["expert_validation"]
    assert v["expert_success"] / v["valid_grasp_states"] >= 0.95 and all(m["disjoint"].values())
    assert len(m["training"]["ids"]) == P.N_TRAIN and m["training"]["destinations_outside_heldout_zone"] and all(K35.split_of(s) == "train" for s in m["training"]["ids"])
    assert len(m["B1_heldout_scene"]["episodes"]) == len(m["B2_heldout_destination"]["episodes"]) == P.N_EVAL
    assert m["B1_heldout_scene"]["destinations_in_heldout_zone"][0] == 0 and m["B2_heldout_destination"]["destinations_in_heldout_zone"] == [P.N_EVAL, P.N_EVAL]
    b3 = m["B3_responsiveness"]["episodes"]
    assert len(b3) == P.N_RESP_STATES * P.N_RESP_DEST
    for grp in {e["group"] for e in b3}:
        e = [x for x in b3 if x["group"] == grp]
        assert len({x["state_hash"] for x in e}) == 1 and len(e) == P.N_RESP_DEST                       # one grasp state, several destinations
        assert min(np.linalg.norm(np.asarray(p["destination"]["xy"]) - np.asarray(q["destination"]["xy"])) for i, p in enumerate(e) for q in e[i + 1:]) >= P.RESP_MIN_SEPARATION_M


def test_recorded_checks():
    for name in ("data_check.json", "contract_check.json"):
        f = P.DOCS / name
        if not f.exists():
            pytest.skip(f"{name} not present")
        assert json.loads(f.read_text())["ok"]
    c = json.loads((P.DOCS / "data_check.json").read_text())
    assert c["skill_a_goal_inputs_identical_under_both_goal_contracts"] and c["replay_rows_equal_f034_training_set"] and c["no_evaluation_seed_in_training"] and c["max_abs_goal_input_skill_b_legacy"] > 1e4
    f = P.DOCS / "training.json"
    if not f.exists():
        pytest.skip("training report not present")
    t = json.loads(f.read_text())
    assert set(P.MODELS) <= set(t["models"])
    for m in P.MODELS:
        v = t["models"][m]
        assert v["state_contract_declared_and_stored"] == ["state-norm-floor-v2"] * 2 and v["goal_contract_declared_and_stored"] == [K35.GOAL_FLOORED] * 2
        assert v["tensors_loaded_bit_exact"] == 506 and not v["missing_keys"] and not v["trainable_not_in_optimizer"] and not v["nonfinite_gradient_tensors"] and v["training_inputs"]["inputs_finite"]
        assert 0.99 < v["realised_over_intended_min_max"][0] and v["realised_over_intended_min_max"][1] < 1.01 and v["runtime"]["steps"] == t["merge"]["training_steps"]
        assert set(v["training_inputs"]["frames_by_skill"]) == {"reach_to_grasp", "place"}


def test_recorded_summary_follows_the_frozen_gates():
    f = P.DOCS / "summary.json"
    if not f.exists():
        pytest.skip("summary not present")
    s = json.loads(f.read_text())
    assert s["gates"] == P.GATES and s["outcome"] == P.outcome(s["gate_results"])
    assert s["inputs"]["rejected"] == 0 and s["inputs"]["pipeline_mismatch"] == 0 and s["inputs"]["rejected_goals"] == 0
    for seed in P.SEEDS:
        b, r, g = s["skill_b"][seed], s["retention"][seed], s["gate_results"][seed]
        sel = b["B3"]["destination_selection"]["f035"]["fraction"]
        ok_b = b["B1"]["f035"]["success_rate"] >= P.GATES["skill_b_heldout_scene"] and b["B2"]["f035"]["success_rate"] >= P.GATES["skill_b_heldout_destination"] and sel >= P.GATES["destination_selection"]
        assert g["skill_b"] == (ok_b and g["skill_b_detail"]["unhandled_violations"] == 0)
        assert all(b[k]["f035"]["scored"] == b[k]["episodes"] == b[k]["base"]["scored"] and b[k]["f035"]["restore_identical"] == b[k]["episodes"] for k in ("B1", "B2", "B3"))
        assert all((v["success_rate"] >= P.GATES["f028"][k]) == v["pass"] and v["scored"] == 50 for k, v in r["f028"].items())
        for grp, lim in (("stack", P.GATES["stack_regression_points"]), ("drawer", P.GATES["drawer_regression_points"])):
            for v in r[grp].values():
                assert v["pass"] == (v["f035_minus_initialization"]["stable_grasp"]["difference_points"]["estimate"] >= -lim)
