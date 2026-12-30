"""F021 sampling experiment: predeclared constants, matched budgets, gate logic (v2_f021_sampling.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("numpy")
import v2_f021_sampling as F  # noqa: E402

RES = ROOT / "docs/v2_f021/results.json"


def test_predeclared_design():
    assert (F.ONSET_STEPS, F.ONSET_RATIO) == (5, 8)
    assert F.GATE == {"in_sample_abs_max_mm": 2.0, "held_out_within_2mm_fraction": 0.75, "withdraw_degradation_max_mm": 0.3}
    assert F.ROLLOUT_PREFERENCE[0] == "dense"


@pytest.mark.skipif(not RES.exists(), reason="results not present")
def test_budgets_are_matched_and_reference_reproduces_f020():
    r = json.loads(RES.read_text())
    steps = {v: x["seeds"][0]["training"]["optimizer_steps"] for v, x in r["results"].items()}
    assert len(set(steps.values())) == 1 and steps["dense"] == r["budget"]["optimizer_steps"]
    f20 = json.loads((ROOT / "docs/v2_f020/learning.json").read_text())["results"]["phase_progress"]["first_lift_held_out"]
    assert abs(r["results"]["reference_stride4"]["mean_over_seeds"]["first_lift_held_out_abs_mm"] - sum(x["abs_mean_mm"] for x in f20) / 3) < 1e-6
    frac = {v: x["seeds"][0]["training"]["onset_window_presentation_fraction"] for v, x in r["results"].items()}
    assert frac["onset_balanced"] > 5 * frac["dense"]                                     # oversampling took effect


@pytest.mark.skipif(not RES.exists(), reason="results not present")
def test_gate_logic():
    r = json.loads(RES.read_text())
    for v, g in r["gate"].items():
        assert g["passed"] == all(x["passes"] for x in g.values() if isinstance(x, dict))
        s0 = r["results"][v]["seeds"][0]["first_lift"]
        assert g["2_held_out_within_2mm"]["passes"] == (s0["held_out"]["within_2mm"] >= 0.75 and r["results"][v]["mean_over_seeds"]["held_out_within_2mm"] >= 0.75)
    assert r["rollout_variant"] == next((v for v in F.ROLLOUT_PREFERENCE if r["gate"][v]["passed"]), None)
