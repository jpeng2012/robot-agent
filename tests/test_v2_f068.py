"""V2-F068: the frozen failure classification, the match rule and the clearance cutoff (synthetic records only)."""
import pytest

pytest.importorskip("numpy")

import v2_f068_study as S  # noqa: E402


def ep(end, moves=(), event=None, refusals=None, complete=False, steps=400):
    return {"valid": True, "end": end, "moves": list(moves), "event": event, "refusals": refusals or [], "complete": complete, "steps": steps, "looks": {"c": [{"why_abstain": "w"}]}}


def plan_pt(**k):
    base = {"kind": "plan", "terminal": True, "A": {"action": "ABSTAIN"}, "B1": {"action": "ABSTAIN"}, "B2": {"action": "ABSTAIN"}, "B3": {"action": "ABSTAIN"}, "C": {}, "completeness": {}}
    return {**base, **k}


def diag(e, *points):
    return {"episode": e, "points": list(points)}


def test_budget_execution_and_identity_come_from_the_record():
    assert S.classify(ep("complete", complete=True, steps=758), None)[0] == 9
    assert S.classify(ep("perception abstain", moves=[{"complete": False, "harness_aim_error_m": 0.002, "skill_b": {"reason": "slip"}}]), None)[0] == 7
    assert S.classify(ep("perception abstain", moves=[{"complete": False, "harness_aim_error_m": 0.02}]), None)[0] == 3
    assert S.classify(ep("perception abstain", event={"look_alikes_both_displaced": True}), None)[0] == 2
    assert S.classify(ep("perception abstain", event={"kind": "task"}), None)[0] == 1
    r = [{"object": 1, "after_moves": 1, "harness_move_check_on_truth": "a000"}]
    assert S.classify(ep("next move not feasible in the observed scene", refusals=r), None)[:2] == (3, "the planner accepts the refused move on the true scene (recorded test)")


def test_an_initial_abstention_is_search_before_state_and_state_before_completeness():
    e = ep("abstain")
    assert S.classify(e, None)[0] == 10                                  # needs the diagnostic episode
    assert S.classify(e, diag(e, plan_pt(C={"fine_grid": {"action": "SELECT"}}, B2={"action": "SELECT"})))[0] == 4
    assert S.classify(e, diag(e, plan_pt(B3={"action": "SELECT"}, B2={"action": "SELECT"})))[1].endswith("true sizes")
    assert S.classify(e, diag(e, plan_pt(completeness={"moves_4": {"action": "SELECT"}})))[0] == 9
    p = plan_pt(completeness={"joint_margin_0": {"action": "SELECT"}}, reference={"sequences": [{"found_with": "joint_margin_0", "complete": True}]})
    assert S.classify(e, diag(e, p))[0] == 5
    assert S.classify(e, diag(e, plan_pt()))[0] == 6


def test_a_refusal_uses_the_diagnostic_only_when_it_ends_the_same_way():
    r = [{"object": 2, "after_moves": 1, "harness_move_check_on_truth": None}]
    e = ep("next move not feasible in the observed scene", refusals=r)
    pt = {"kind": "refusal", "terminal": True, "replan": {"A": {"action": "SELECT"}}, "chain": {}}
    other = ep("next move not feasible in the observed scene", refusals=[{"object": 1, "after_moves": 1}])
    assert S.classify(e, diag(other, pt))[0] == 10
    assert S.classify(e, diag(e, pt))[0] == 4
    chain = {"as_planned": True, "true_initial_with_planned_placements": True, "true_initial_with_actual_placements": False}
    assert S.classify(e, diag(e, {**pt, "replan": {"A": {"action": "ABSTAIN"}, "B2": {"action": "SELECT"}}, "chain": chain}))[0] == 8
    assert S.classify(e, diag(e, {**pt, "replan": {"A": {"action": "ABSTAIN"}, "B2": {"action": "SELECT"}}}))[0] == 3


def test_the_categories_and_bounds_are_the_frozen_set():
    assert sorted(S.CATEGORIES) == list(range(1, 11)) and S.CATEGORIES[2].endswith("correct abstention")
    assert set(S.BOUNDS) == {"theoretical", "reference_planning", "scripted_execution", "learned_execution_of_counterfactual_plan"} and S.AIM_M == 0.010


def test_path_gap_is_the_largest_distance_to_the_reference_path():
    assert abs(S._path_gap([[0, 0, 0], [0, 0.03, 0]], [[0, 0, 0], [0, 0.01, 0]]) - 0.02) < 1e-12
    assert S._path_gap([], [[0, 0, 0]]) is None
