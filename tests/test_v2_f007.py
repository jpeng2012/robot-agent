"""F007 classification against the thresholds predeclared in F006 (v2_f007_control.py). Standard library only."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import v2_f007_control as F  # noqa: E402


def test_thresholds_are_the_predeclared_ones():
    assert (F.IN_SAMPLE_MAX, F.HELD_OUT_BUDGET_MAX, F.REFERENCE, F.BAND) == (0.14, 0.317, 0.352, 0.10)
    text = (ROOT / "docs/robot_agent_v2_f006_findings.md").read_text()
    assert "0.14 or below" in text and "0.317 or below" in text and "within\n    10% of 0.352" in text


def test_classification_rule():
    c = lambda a, b: F.classify(a, b)["classification"]
    assert c(0.12, 0.30) == "budget-limited" and c(0.14, 0.317) == "budget-limited"            # both thresholds inclusive
    assert c(0.12, 0.35) == "generalization-limited" and c(0.12, 0.33) == "generalization-limited"      # fits, held-out within 10% of 0.352
    assert c(0.12, 0.3871) == "generalization-limited" and c(0.12, 0.39).startswith("mixed")    # more than 10% worse: not forced into a class
    assert c(0.141, 0.30) == "not fitting adequately" and c(0.18, 0.35) == "not fitting adequately"       # the fit condition comes first
    d = F.classify(0.10, 0.34)
    assert abs(d["generalization_gap"] - 0.24) < 1e-12 and abs(d["held_out_change_from_0.352"] + 0.012 / 0.352) < 1e-12 and d["in_sample_fits"]


def test_frozen_reference_values_match_the_recorded_f006_evaluation():
    import json
    p = ROOT / "docs/v2_f006/open_loop_108.json"
    R = json.loads(p.read_text())["sets"]
    assert round(R["held_out_val"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"], 3) == F.REFERENCE
    assert round(R["in_sample_27"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"], 3) == 0.181
