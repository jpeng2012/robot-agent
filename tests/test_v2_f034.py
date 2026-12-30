"""F034: frozen protocol, recipe parity with F032, gates and outcome rule, normalization-version metadata, and the
recorded data and training checks (corrected contract in training and inference)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("numpy")
P = pytest.importorskip("v2_f034_retrain")
N = P.N


def _d(est, lo, hi):
    return {"estimate": est, "ci95": [lo, hi]}


def _g(e1_rate, e1, e2, retention=True, safety=True):
    return {s: {"e1": {"rate": e1_rate, "difference": e1}, "e2": {"difference": e2}, "retention": retention, "safety": safety} for s in P.SEEDS}


def test_protocol_is_frozen_and_matches_the_code():
    f = P.DOCS / "protocol.json"
    if not f.exists():
        pytest.skip("protocol not present")
    p = json.loads(f.read_text())
    assert p == json.loads(json.dumps(P.protocol()))
    assert p["normalization"]["training"] == p["normalization"]["inference"] == N.CORRECTED and p["training"]["runs"] == 2
    assert p["E1"]["scenes"] == json.loads((P.P32.DOCS / "manifests.json").read_text())["E3"]["eligible"] and len(p["E1"]["scenes"]) == 49


def test_recipe_is_f032s_except_the_normalization():
    same = {k for k in P.P32.TRAINING if P.TRAINING[k] == P.P32.TRAINING[k]}
    assert set(P.P32.TRAINING) - same == {"normalization"} and set(P.TRAINING) - set(P.P32.TRAINING) == {"dataset", "runs"}
    assert P.START == P.P32.START and set(P.MODELS) == {"f034_s1000", "f034_s2000"}
    assert P.GATES["drawer_stable_grasp"] == P.P32.GATES["drawer_stable_grasp"] == 0.80 and P.GATES["drawer_margin_points"] == P.P32.GATES["drawer_margin_points"] == 15.0
    assert P.GATES["f028"] == P.P32.GATES["f028"] and P.GATES["stack_regression_points"] == 5.0 and P.GATES["goal_direction"] == 0.95


def test_normalization_version_per_checkpoint():
    assert all(P.TRAINED_WITH[m] == N.CORRECTED for m in P.MODELS)
    assert all(v == N.LEGACY for m, v in P.TRAINED_WITH.items() if m not in P.MODELS) and set(P.TRAINED_WITH) == set(P.CKPT)
    assert all(t == (f"start_{s}", f"control_{s}", f"f034_{s}") for s, t in P.E2_TRIO.items())


def test_e2_seeds_are_new():
    seeds = set(P.E2_ATTEMPT_SEEDS)
    assert len(seeds) == 170 and all(1000 <= s <= 1999 for s in seeds)
    old = json.loads((P.P32.DOCS / "manifests.json").read_text())
    assert not seeds & {r["seed"] for r in old["E3"]["records"]} and not seeds & {c["seed"] for c in P.P32.pool()}
    assert not seeds & {s["seed"] for s in json.loads((P.P32.T.DOCS / "scenes.json").read_text())["C_drawer"]}


def test_e2_status_and_outcome_rule():
    assert P.e2_status(_d(20, 4, 36)) == "confirmed" and P.e2_status(_d(20, -2, 40)) == "inconclusive" and P.e2_status(_d(10, 2, 18)) == "inconclusive" and P.e2_status(_d(0, -10, 10)) == "negative"
    lab = lambda *a, **k: P.outcome(_g(*a, **k))["label"]  # noqa: E731
    assert lab(0.9, _d(30, 15, 45), _d(25, 10, 40)) == "A"
    assert lab(0.9, _d(30, 15, 45), _d(8, -6, 22)) == "A_pending_E2"            # E1 passes, independent confirmation inconclusive: not an automatic pass
    assert lab(0.9, _d(30, 15, 45), _d(25, 10, 40), retention=False) == "B"      # a retention failure cannot be outcome A
    assert lab(0.7, _d(20, 5, 35), _d(10, -4, 24)) == "B"                        # improves, misses the 80% level
    assert lab(0.9, _d(10, 1, 19), _d(12, -2, 26)) == "B"                        # improves, misses the 15-point margin
    assert lab(0.5, _d(5, -10, 20), _d(4, -10, 18)) == "C" and lab(0.6, _d(20, 5, 35), _d(-4, -18, 10)) == "C"
    g = _g(0.9, _d(30, 15, 45), _d(25, 10, 40))
    g["s2000"]["e1"]["rate"] = 0.78                                              # the seeds are judged separately: one failing seed is not A
    assert P.outcome(g)["label"] == "B" and P.outcome(g)["e1_gate"] == {"s1000": True, "s2000": False}


def test_recorded_data_check():
    f = P.DOCS / "data_check.json"
    if not f.exists():
        pytest.skip("data check not present")
    c = json.loads(f.read_text())
    assert c["ok"] and c["normalization"] == N.CORRECTED and c["raw_state_goal_action_equal_simulator_recordings"] and c["matches_f032_manifest"] and c["normalized_state_finite"]
    assert c["features_0_to_22_identical_to_legacy"] and c["replay_frames_identical_to_legacy"] and c["goal_and_action_statistics_identical_to_f028"]
    assert max(c["max_abs_normalized_base_corrected"]) < 0.1 and min(c["max_abs_normalized_base_legacy"]) > 1000      # the amplification is gone from the training inputs


def test_recorded_training_report():
    f = P.DOCS / "training.json"
    if not f.exists():
        pytest.skip("training report not present")
    t = json.loads(f.read_text())
    assert set(P.MODELS) <= set(t["models"])
    for m in P.MODELS:
        v = t["models"][m]
        assert v["normalization_declared_and_stored"] == [N.CORRECTED, N.CORRECTED] and v["saved_normalizer"]["state_std_equals_corrected_contract"] and v["saved_normalizer"]["action_unnormalizer_identical_to_start"] and v["saved_normalizer"]["tensors_differing_from_f032_treatment"] == [N.STATE_KEY + ".std"]
        assert v["tensors_loaded_bit_exact"] == 506 and not v["missing_keys"] and not v["trainable_not_in_optimizer"] and not v["nonfinite_gradient_tensors"] and all(v["matches_f032_treatment_run"].values())
        assert v["normalized_state_in_training"]["normalized_state_finite"] and max(v["normalized_state_in_training"]["max_abs_normalized_base"]) < 0.1
        assert 0.99 < v["realised_over_intended_min_max"][0] and v["realised_over_intended_min_max"][1] < 1.01 and v["runtime"]["steps"] == 6000
