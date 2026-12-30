"""F026 audit: helpers and recorded evidence (v2_f026_audit.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f026_audit as A  # noqa: E402

DOCS = ROOT / "docs/v2_f026"


def test_logistic_baseline_learns_a_separable_rule_and_not_noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] > 0).astype(int)
    r = A.logistic_cv(X[:150], y[:150], X[150:], y[150:])
    assert r["cv_accuracy_train"] > 0.9 and r["held_out_accuracy"] > 0.9
    r = A.logistic_cv(X[:150], rng.integers(0, 2, 150), X[150:], rng.integers(0, 2, 50))
    assert r["cv_accuracy_train"] < 0.65


def test_outcome_and_planning_accessors():
    c = {"outcome": {"label": "x"}, "v1_result": {"integration": {"phases": {"planning": {"plans": 3}}}}}
    assert A.label_of(c) == "x" and A.planning(c)["plans"] == 3 and A.planning({}) == {}


@pytest.mark.skipif(not (DOCS / "strategy.json").exists(), reason="evidence not present")
def test_recorded_evidence_is_consistent():
    s = json.loads((DOCS / "strategy.json").read_text())
    t = s["planner_plan_parameters_vs_observed_reposition"]["table_(rule, observed)"]
    assert set(t["train"]) == {"(True, True)", "(False, False)"} and set(t["held_out"]) == {"(True, True)", "(False, False)"}     # plan parameters = observed reposition
    inv = json.loads((DOCS / "inventory.json").read_text())
    assert inv["scenes"] == {"train": 391, "val": 50}
    assert all(v["per_candidate_rollout_outcomes"] == 0 for v in inv["coverage"].values())                                       # counterfactual outcomes are not stored
    p = json.loads((DOCS / "probe.json").read_text())
    assert all(v["same_chosen_grasp_as_recorded"] and not v["environment_stepped"] and len(v["rollouts"]) == v["rollouts_recorded"] for v in p["scenes"].values())
