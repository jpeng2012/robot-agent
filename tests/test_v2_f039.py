"""F039: generalized skill-transition benchmark - candidates, transition evaluator, selection rules, study logic."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
K = pytest.importorskip("v2_f028_skill")
B = pytest.importorskip("v2_f039_bench")
S = pytest.importorskip("v2_f039_study")

R_DOWN = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
CLOSING = -np.pi / 2
GRASP = {"face": 1, "offset_m": 0.004, "height_m": 0.005, "tilt_rad": 0.05}


def _yaw(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def test_candidate_ids_are_stable_unique_and_default_first():
    for obj in B.OBJECTS:
        for d in (0, 1):
            cs = B.candidates(obj, d, GRASP if obj == "cube" else None)
            ids = [c["id"] for c in cs]
            assert ids == [c["id"] for c in B.candidates(obj, d, GRASP if obj == "cube" else None)] and len(set(ids)) == len(ids)
            assert cs[0]["family"] == "yaw" and cs[0]["flip"] == 0 and all(B.cand_id(c) == c["id"] for c in cs)
            assert 4 <= len(cs) <= 9


def test_control_cube_candidates_are_f037s_two_faces():
    cs = B.candidates("cube", cube_grasp=GRASP)
    for obj_yaw in (-2.5, -0.3, 0.9, 3.0):
        for c, face in ((cs[0], GRASP["face"]), (cs[1], 1 - GRASP["face"])):
            p, R = B.pose([0.03, -0.05, 0.821], obj_yaw, c, R_DOWN, CLOSING)
            p0, R0 = K.grasp_pose([0.03, -0.05, 0.821], obj_yaw, {**GRASP, "face": face}, R_DOWN, CLOSING)
            assert np.array_equal(p, p0) and np.array_equal(R, R0)


def test_flip_is_the_other_equivalent_hand_yaw_with_the_same_object_relative_offset():
    a, b = B._cand("offset", 0.0, 0, 0.02), B._cand("offset", 0.0, 1, 0.02)
    for obj_yaw in (-1.0, 0.2, 2.0):
        (pa, Ra), (pb, Rb) = B.pose([0, 0, 0.82], obj_yaw, a, R_DOWN, CLOSING), B.pose([0, 0, 0.82], obj_yaw, b, R_DOWN, CLOSING)
        assert np.allclose(pa, pb)                                      # same grasp point on the object
        assert abs(abs((_yaw(Ra) - _yaw(Rb) + np.pi) % (2 * np.pi) - np.pi) - np.pi) < 1e-9
        assert abs(_yaw(Ra @ R_DOWN.T)) <= np.pi / 2 + 1e-9 <= abs(_yaw(Rb @ R_DOWN.T)) + 1e-9      # flip 0 is the one nearer the reference


def test_candidate_geometry_follows_the_object():
    bar = B.candidates("bar")
    assert {round(np.degrees(c["axis"])) for c in bar} == {90}           # 90 mm long: only the narrow direction can be spanned
    assert sorted(round(c["offset_m"], 4) for c in bar if c["family"] == "offset") == [-0.0222, 0.0222]
    assert not [c for c in B.candidates("can") if c["family"] == "offset"] and len(B.axes("can")) == 3
    assert [c for c in B.candidates("post") if c["family"] == "height"] and not [c for c in B.candidates("slab") if c["family"] == "height"]
    assert B.grasp_width("bar", bar[0]) == pytest.approx(0.036) and B.grasp_width("puck", B.candidates("puck")[0]) == pytest.approx(0.056)
    for obj in B.OBJECTS:                                               # every generated candidate passes the object-geometry part of the local check
        for c in B.candidates(obj, 0, GRASP if obj == "cube" else None):
            assert B.local_check(obj, c, {"converged": True, "min_joint_margin_rad": 0.5}, 0.02)["feasible"], (obj, c["id"])


def test_local_check_rejects_unreachable_and_colliding_grasps():
    c = B.candidates("slab")[0]
    ok = {"converged": True, "min_joint_margin_rad": 0.5}
    assert not B.local_check("slab", c, {"converged": True, "min_joint_margin_rad": 0.05}, 0.02)["feasible"]
    assert not B.local_check("slab", c, {"converged": False, "min_joint_margin_rad": 0.5}, 0.02)["feasible"]
    assert not B.local_check("slab", c, ok, 0.001)["checks"]["table_clear"]
    assert not B.local_check("slab", {**c, "height_m": 0.0}, ok, 0.02)["checks"]["site_height"]
    assert not B.local_check("slab", {**c, "axis": 0.0}, ok, 0.02, cube_half=None)["checks"]["width"] or B.grasp_width("slab", {**c, "axis": 0.0}) <= B.MAX_GRASP_WIDTH_M


CHECKS = {"chain": {"converged": True, "min_joint_margin_rad": 0.5}, "release_pos": [0.0, 0.1, 0.83], "clearance_m": 0.02}
ACTUAL = {"source": "actual", "lever_m": 0.0, "pad_contact": [True, True], "joint_margin_rad": [0.5] * 7, "monitor": None, "joint_speed_max_rad_s": 0.01, "object_speed_m_s": 0.001, "in_hand_m": 0.002, "state_finite": True}


def test_evaluator_gives_one_verdict_per_mechanism():
    pred = {"source": "predicted", "lever_m": 0.0}
    v = B.evaluate(pred, CHECKS, "can")
    assert v["feasible"] and v["score"] > 0 and v["initiation_checks"] is None and set(v["verdicts"]) == set(B.MECHANISMS)
    v = B.evaluate(pred, {**CHECKS, "chain": {"converged": True, "min_joint_margin_rad": 0.07}}, "can")
    assert v["failed"] == ["kinematic"] and v["score"] < 0
    assert B.evaluate(pred, {**CHECKS, "chain": {"converged": False, "min_joint_margin_rad": 0.9}}, "can")["failed"] == ["kinematic"]
    assert B.evaluate(pred, {**CHECKS, "release_pos": [0.5, 0.0, 0.83]}, "can")["failed"] == ["kinematic"]
    assert B.evaluate(pred, {**CHECKS, "clearance_m": -0.01}, "can")["failed"] == ["clearance"]
    assert B.evaluate(ACTUAL, CHECKS, "can")["feasible"]
    for bad in ({"pad_contact": [True, False]}, {"monitor": "robot contact with the table"}, {"in_hand_m": 0.05}, {"object_speed_m_s": 0.2}, {"joint_margin_rad": [0.5] * 6 + [0.01]}):
        assert B.evaluate({**ACTUAL, **bad}, CHECKS, "can")["failed"] == ["initiation"], bad
    assert B.evaluate({**pred, "lever_m": 0.02}, CHECKS, "bar_heavy")["load_torque_nm"] == pytest.approx(B.mass("bar_heavy") * 9.81 * 0.02)   # recorded, not a verdict


def _info(cs, feasible, margins=None):
    local = {c["id"]: {"feasible": True, "grasp_margin_rad": 0.5} for c in cs}
    verdicts = {c["id"]: {"feasible": c["id"] in feasible, "score": 1.0 if c["id"] in feasible else -1.0} for c in cs}
    plan = {c["id"]: (margins or {}).get(c["id"], 0.5) for c in cs}
    return local, plan, verdicts


def test_selection_rules_differ_only_by_their_information():
    cs = B.candidates("slab")
    d, alt = cs[0]["id"], cs[1]["id"]
    local, plan, verdicts = _info(cs, {alt})
    blind = {c["id"]: 1.0 for c in cs}
    kw = {"plan_margin": plan, "verdicts": verdicts, "blind": blind}
    assert B.select("direct", cs, d, local, **kw)[0] == d
    assert B.select("local", cs, d, local, **kw)[0] == d                 # immediate feasibility cannot see the downstream problem
    assert B.select("f037", cs, d, local, **kw)[0] == d                  # nor can the joint-margin chain, here
    assert B.select("goal_blind", cs, d, local, **kw)[0] == d
    assert B.select("transition", cs, d, local, **kw) == (alt, "alternative accepted")
    assert B.select("oracle", cs, d, local, labels={c["id"]: c["id"] == cs[2]["id"] for c in cs}, **kw)[0] == cs[2]["id"]
    local2, plan2, verdicts2 = _info(cs, {d, alt})
    assert B.select("transition", cs, d, local2, plan_margin=plan2, verdicts=verdicts2, blind=blind) == (d, "default accepted")
    assert B.select("f037", cs, d, local, plan_margin={**plan, d: 0.01}, verdicts=verdicts, blind=blind)[0] != d


def test_locally_infeasible_candidates_are_not_selected():
    cs = B.candidates("slab")
    d = cs[0]["id"]
    local, plan, verdicts = _info(cs, {c["id"] for c in cs})
    local[d] = {"feasible": False, "grasp_margin_rad": 0.9}
    local[cs[1]["id"]]["grasp_margin_rad"] = 0.7
    for rule in ("local", "f037", "transition", "goal_blind", "oracle"):
        pick, _ = B.select(rule, cs, d, local, plan_margin=plan, verdicts=verdicts, blind={c["id"]: 1.0 for c in cs}, labels={c["id"]: True for c in cs})
        assert pick != d and local[pick]["feasible"], rule
    assert B.select("local", cs, d, local)[0] == cs[1]["id"]             # the largest grasp margin among the feasible


def test_goal_blind_selection_ignores_the_task_goal():
    cs = B.candidates("post")
    d = cs[0]["id"]
    blind = {c["id"]: 0.75 for c in cs}
    picks = set()
    for feasible in ({d}, {cs[1]["id"]}, set()):
        local, plan, verdicts = _info(cs, feasible)
        picks.add(B.select("goal_blind", cs, d, local, plan_margin=plan, verdicts=verdicts, blind=blind)[0])
    assert picks == {d}


def test_obstacle_stands_beside_the_placed_object_and_destinations_share_one_obstacle():
    dest, yaw = [0.05, 0.02], 0.4
    for obj in ("cube", "slab", "puck"):
        h = B.half_extents(obj)
        centres = []
        for side in range(4):
            xy, byaw = B.block_pose(dest, yaw, side, obj)
            n = K.rz(yaw + side * np.pi / 2)[:2, 0]
            assert byaw == yaw and (np.asarray(xy) - dest) @ n == pytest.approx((h[0] if side % 2 == 0 else h[1]) + B.BLOCK_GAP_M + B.BLOCK_HALF[0])
            centres.append(xy)
        # the destination beside another side of the SAME obstacle (the counterfactual construction of the worker)
        bxy = np.asarray(centres[0])
        n1 = K.rz(yaw + np.pi / 2)[:2, 0]
        other = bxy - n1 * (h[1] + B.BLOCK_GAP_M + B.BLOCK_HALF[0])
        assert np.allclose(B.block_pose(other, yaw, 1, obj)[0], bxy)


def test_scene_sampling_is_reproducible_and_splits_are_disjoint_from_earlier_features():
    a, b = B.sample_scene(285123, "tube", 2), B.sample_scene(285123, "tube", 2)
    assert a == b and a["object"] == "tube" and a["block_side"] == 2 and a["carry"] is None
    lo = min(v[0] for v in B.SPLITS.values())
    assert lo > 270299                                                  # above every seed range of F028-F038
    assert B.split_of(280000) == "development" and B.split_of(285000) == "evaluation" and B.split_of(290000) == "counterfactual"
    spans = sorted(B.SPLITS.values())
    assert all(spans[i][1] < spans[i + 1][0] for i in range(len(spans) - 1))


# ---------------------------------------------------------------------------------------------------------------- study
def _cand_row(i, ok_a=True, ok_b=True, reason=None, local=True, family="yaw"):
    return {"id": i, "family": family, "predicted": {"local": {"feasible": local}}, "skill_a": {"stable_grasp": ok_a}, "skill_b": {"success": ok_b, "reason": reason}}


def test_set_classification_uses_scripted_outcomes_only():
    dom = {"slab": {"families": ["yaw", "yaw/flip"], "obstacle": True}}
    scene = lambda blk: {"valid": True, "object": "slab", "scene": {"block_side": blk}, "default_repeat_identical": True}   # noqa: E731
    jl, ob = "monitor: joint margin (joint 7)", "monitor: robot contact with the obstacle"
    assert S.classify({**scene(None), "candidates": [_cand_row("a000_f0_x")]}, dom) == ("E_ord", None)
    assert S.classify({**scene(None), "candidates": [_cand_row("a000_f0_x", ok_b=False, reason=jl), _cand_row("a090_f0_x")]}, dom)[0] == "E_joint"
    assert S.classify({**scene(1), "candidates": [_cand_row("a000_f0_x", ok_b=False, reason=ob), _cand_row("a090_f0_x")]}, dom)[0] == "E_clear"
    assert S.classify({**scene(1), "candidates": [_cand_row("a000_f0_x", ok_b=False, reason=jl), _cand_row("a090_f0_x")]}, dom)[0] is None        # one mechanism per set
    assert S.classify({**scene(None), "candidates": [_cand_row("a000_f0_x", ok_b=False, reason=jl), _cand_row("a090_f0_x", ok_b=False, reason=jl)]}, dom)[0] is None
    assert S.classify({**scene(None), "candidates": [_cand_row("a000_f0_x", ok_b=False, reason=jl), _cand_row("a000_f0_t", family="tilt")]}, dom)[0] is None   # the only alternative is outside the supported families
    assert S.classify({**scene(None), "default_repeat_identical": False, "candidates": [_cand_row("a000_f0_x", ok_b=False, reason=jl), _cand_row("a090_f0_x")]}, dom)[0] is None
    assert S.classify({**scene(1), "candidates": [_cand_row("a000_f0_x")]}, {"slab": {"families": ["yaw"], "obstacle": False}})[0] is None


def test_mechanism_and_failure_classes():
    assert S.mechanism({"success": True, "reason": None}) is None
    assert S.mechanism({"success": False, "reason": "monitor: joint margin (joint 7)"}) == "joint_limit"
    assert S.mechanism({"success": False, "reason": "monitor: robot contact with the obstacle"}) == "clearance"
    act = {"state": ACTUAL, "checks": CHECKS}
    x = {"skill_a": {"stable_grasp": False, "stop": None}, "_object": "can"}
    assert S.failure_class(x) == S.CLASSES[0]                           # never a composition failure
    b = lambda reason: {"skill_a": {"stable_grasp": True}, "b": {"success": False, "reason": reason}, "actual": act, "_object": "can"}   # noqa: E731
    assert S.failure_class(b("monitor: joint margin (joint 7)")) == S.CLASSES[1]
    assert S.failure_class(b("monitor: robot contact with the obstacle")) == S.CLASSES[2]
    assert S.failure_class({**b("4 placement alignment error"), "oracle": {"success": True}}) == S.CLASSES[4]
    assert S.failure_class({**b("4 placement alignment error"), "oracle": {"success": False}}) == S.CLASSES[5]
    assert S.failure_class({**b("2 object slip or grasp loss"), "actual": {"state": {**ACTUAL, "pad_contact": [True, False]}, "checks": CHECKS}}) == S.CLASSES[3]
    assert S.failure_class({"skill_a": {"stable_grasp": True}, "b": {"success": True}, "_object": "can"}) is None


def test_confusion_and_paired_statistics():
    c = S.confusion([(True, True)] * 6 + [(True, False)] * 2 + [(False, True)] * 1 + [(False, False)] * 3)
    assert c["accuracy"] == pytest.approx(9 / 12) and c["false_acceptance_rate"] == pytest.approx(2 / 5) and c["false_rejection_rate"] == pytest.approx(1 / 7)
    assert c["balanced_accuracy"] == pytest.approx((6 / 7 + 3 / 5) / 2)
    assert S.confusion([(True, True)] * 3)["balanced_accuracy"] is None   # undefined without failures
    p = S.paired([1, 1, 1, 0.5], [0, 0, 1, 0.5])
    assert p["estimate"] == pytest.approx(50.0) and p["ci95"][0] >= 0 and p["n"] == 4


def test_frozen_protocol_matches_the_code():
    f = S.DOCS / "protocol.json"
    if not f.exists():
        pytest.skip("protocol not frozen in this checkout")
    p = json.loads(f.read_text())
    assert p["gates"] == json.loads(json.dumps(S.GATES)) and p["execution_checkpoint"]["name"] == S.MODEL
    assert p["transition_evaluator"]["mechanisms"] == B.MECHANISMS and p["transition_evaluator"]["clearance_min_m"] == B.CLEAR_MIN_M
    assert p["transition_evaluator"]["kinematic_margin_rad"] == 0.08    # F037's chain margin, unchanged
    assert p["objects"] == json.loads(json.dumps(B.OBJECTS)) and p["selection"]["blind_destinations"] == B.BLIND_DESTINATIONS
    assert K.MONITOR["joint_margin_rad"] == 0.05 and K.MAX_STEPS == 200  # no safety threshold or budget changed


def test_confusion_and_paired_difference():
    c = S.confusion([(True, True)] * 6 + [(True, False)] * 1 + [(False, True)] * 2 + [(False, False)] * 3)
    assert (c["accepted_success"], c["accepted_failure"], c["rejected_success"], c["rejected_failure"]) == (6, 1, 2, 3)
    assert c["false_acceptance_rate"] == pytest.approx(0.25) and c["false_rejection_rate"] == pytest.approx(0.25) and c["balanced_accuracy"] == pytest.approx(0.75)
    assert S.confusion([(True, True)])["balanced_accuracy"] is None      # one class only: undefined, not 1.0
    p = S.paired([1, 1, 0, 1], [0, 1, 0, 0])
    assert p["estimate"] == pytest.approx(50.0) and p["ci95"][0] <= 50.0 <= p["ci95"][1] and p["n"] == 4


def test_failure_classes_keep_skill_a_failures_out_of_composition():
    a = {"skill_a": {"stable_grasp": False}}
    assert S.failure_class(a) == S.CLASSES[0]
    b = {"skill_a": {"stable_grasp": True}, "b": {"success": True}}
    assert S.failure_class(b) is None and S.complete(b) and not S.complete({"skill_a": {"stable_grasp": False}, "b": {"success": True}})
    assert S.failure_class(b, valid=False) == S.CLASSES[6]
