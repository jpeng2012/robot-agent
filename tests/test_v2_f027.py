"""F027 counterfactual analysis: per-scene definitions on synthetic worker results (v2_f027_counterfactual.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f027_counterfactual as F  # noqa: E402


def _c(ok, arm=0.030, cup=0.025, drift=0.02, rolled=True, steps=300):
    ro = {"min_arm_clear_m": arm, "min_cup_clear_m": cup, "max_drift_rad": drift, "max_drift_m": 0.002, "carried_steps": steps, "stop": None if ok else "clearance 0.0179 m < 0.018", "stop_phase": None, "skew_deg": 1.0} if rolled else None
    return {"rollout": ro, "accepted_by_frozen_rule": bool(ok and rolled)}


def test_predeclared_constants():
    assert (F.PLANNER_ROLLOUT_CAP, F.MARGIN_GAIN_MM, F.UTIL_TOL, F.HEADROOM_THRESHOLD) == (8, 2.0, 0.05, 0.10)
    assert (F.CLEAR_M, F.SLIP_RAD, F.SLIP_M) == (0.018, 0.15, 0.01)


def test_default_is_the_first_acceptance_within_the_planner_cap():
    a = F.scene_analysis({"candidates": [_c(False), _c(False), _c(True), _c(True)]})
    assert a["planner_default_index"] == 2 and a["planner_default_succeeds"] and not a["rescuable_vs_planner_default"]
    assert a["rescuable_vs_first_rank"] and a["mixed_outcomes"] and a["successes"] == 2
    a = F.scene_analysis({"candidates": [_c(False)] * 8 + [_c(True)]})                     # the 9th candidate is beyond the planner's 8-rollout cap
    assert not a["planner_default_succeeds"] and a["rescuable_vs_planner_default"]
    a = F.scene_analysis({"candidates": [_c(False)] * 3})
    assert not a["any_success"] and not a["rescuable_vs_planner_default"] and not a["rescuable_vs_first_rank"]


def test_preflight_rejected_candidates_are_not_counted_as_evaluated_or_failed():
    a = F.scene_analysis({"candidates": [_c(True, rolled=False), _c(True), _c(False)]})
    assert a["evaluated"] == 2 and a["preflight_rejected"] == 1 and a["planner_default_index"] == 0 and a["alternatives_that_fail"] == 1


def test_margin_improvement_needs_2mm_and_no_worse_slip():
    base = _c(True, arm=0.030, cup=0.021)                                                 # limiting margin 3 mm
    assert F.scene_analysis({"candidates": [base, _c(True, cup=0.0235)]})["margin_improving_alternative"]            # +2.5 mm
    assert not F.scene_analysis({"candidates": [base, _c(True, cup=0.0225)]})["margin_improving_alternative"]        # +1.5 mm
    assert not F.scene_analysis({"candidates": [base, _c(True, cup=0.026, drift=0.05)]})["margin_improving_alternative"]   # slip utilisation +0.2
    assert not F.scene_analysis({"candidates": [base, _c(False, cup=0.030)]})["margin_improving_alternative"]        # a failing alternative never counts


@pytest.mark.skipif(not F.SCENES.exists(), reason="scene list not present")
def test_frozen_scene_list_is_training_only():
    sc = json.loads(F.SCENES.read_text())
    assert len(sc["scenes"]) == 170 and all(1000 <= r["seed"] <= 1999 and r["recorded_plans"] >= 2 for r in sc["scenes"])
    assert sc["determinism_subset"] == [r["seed"] for r in sc["scenes"][:5]]
