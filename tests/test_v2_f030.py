"""F030 protocol: the frozen scene manifest, the factorial contrasts, the paired statistics and the decision rule."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f028_skill as K  # noqa: E402
import v2_f029_transfer as T  # noqa: E402
import v2_f030_factorial as F  # noqa: E402

A, B, C, D = F.CONDITIONS


def test_conditions_and_scenes_are_new_and_fully_crossed():
    assert [(v["hidden"], v["settled"]) for v in F.CONDITIONS.values()] == [(False, True), (False, False), (True, True), (True, False)]
    assert F.SEEDS[0] > T.STACK_SEEDS[1] and F.SEEDS[1] - F.SEEDS[0] + 1 == 50
    assert all(K.split_of(s) == "unassigned" for s in F.SEEDS)
    assert F.SETTLED_STATE_DIMS == tuple(range(7, 14)) and F.REACH_GATE == 0.80


def test_contrasts_recover_known_main_effects_and_interaction():
    n = 8
    y = {A: np.full(n, 0.9), B: np.full(n, 0.7), C: np.full(n, 0.9), D: np.full(n, 0.7)}             # motion only
    c = F.contrasts(y)
    assert np.allclose(c["visual"], 0) and np.allclose(c["motion"], -0.2) and np.allclose(c["interaction"], 0)
    y = {A: np.full(n, 0.5), B: np.full(n, 0.5), C: np.full(n, 0.9), D: np.full(n, 0.9)}             # visual only
    c = F.contrasts(y)
    assert np.allclose(c["visual"], -0.4) and np.allclose(c["motion"], 0) and np.allclose(c["interaction"], 0)
    y = {A: np.ones(n), B: np.zeros(n), C: np.ones(n), D: np.ones(n)}                                # the cube hurts only at a moving entry
    c = F.contrasts(y)
    assert np.allclose(c["interaction"], -1) and np.allclose(c["visual"], -0.5) and np.allclose(c["motion"], -0.5)


def test_bootstrap_interval_is_deterministic_and_over_scenes():
    v = np.array([1.0] * 30 + [0.0] * 20)
    a, b = F.boot_ci(v), F.boot_ci(v)
    assert a == b and abs(a["estimate"] - 0.6) < 1e-12 and a["ci95"][0] < 0.6 < a["ci95"][1] and 0.4 < a["ci95"][0] and a["ci95"][1] < 0.8
    assert F.boot_ci(np.zeros(10))["ci95"] == [0.0, 0.0] and F.boot_ci([])["estimate"] is None


def test_exact_mcnemar_and_simple_effect_counts():
    assert F.mcnemar_exact(0, 0) == 1.0 and abs(F.mcnemar_exact(0, 5) - 2 / 32) < 1e-12 and F.mcnemar_exact(3, 3) == 1.0
    assert abs(F.mcnemar_exact(1, 9) - 2 * (1 + 10) / 1024) < 1e-12
    s = F.simple_effect([1, 1, 0, 0, 1], [1, 0, 0, 1, 0])
    assert (s["first"], s["second"], s["only_first"], s["only_second"], s["both"], s["neither"]) == (3, 2, 2, 1, 1, 1)
    assert abs(s["difference_points"]["estimate"] - 20.0) < 1e-9


def _fx(v, m, i, w=3.0):
    return {"visual": {"estimate": v, "ci95": [v - w, v + w]}, "motion": {"estimate": m, "ci95": [m - w, m + w]}, "interaction": {"estimate": i, "ci95": [i - w, i + w]}}


def test_decision_rule():
    ok = {"s1000": 0.9, "s2000": 0.9}
    both = lambda e: {"s1000": e, "s2000": e}
    assert F.decide(both(_fx(-20, 0, 0)), _fx(-20, 0, 0), ok)["explanation"] == "A"
    assert F.decide(both(_fx(0, -20, 0)), _fx(0, -20, 0), ok)["explanation"] == "B"
    assert F.decide(both(_fx(-20, -20, 0)), _fx(-20, -20, 0), ok)["explanation"] == "C"
    assert F.decide(both(_fx(0, 0, -25)), _fx(0, 0, -25), ok)["explanation"] == "C"
    d = F.decide(both(_fx(-2, 1, 0)), _fx(-2, 1, 0), {"s1000": 0.9, "s2000": 0.7})
    assert d["explanation"] == "D" and d["residual_gap"]
    assert F.decide({"s1000": _fx(-20, 0, 0), "s2000": _fx(-2, 0, 0)}, _fx(-11, 0, 0), ok)["explanation"] == "D"      # one checkpoint only: not supported
    assert F.decide(both(_fx(-8, 0, 0, w=2.0)), _fx(-8, 0, 0), ok)["explanation"] == "D"                              # consistent but below the meaningful size


def test_joint_outcome_categories():
    assert [F.joint({"reach": r, "stable_grasp": g}) for r, g in ((1, 1), (1, 0), (0, 1), (0, 0))] == ["both", "reach_only", "grasp_only", "neither"]


@pytest.mark.skipif(not (F.DOCS / "protocol.json").exists(), reason="protocol not present")
def test_frozen_protocol_matches_the_code():
    p = json.loads((F.DOCS / "protocol.json").read_text())
    assert p == json.loads(json.dumps(F.protocol()))
    f29 = {s["seed"] for s in json.loads((T.DOCS / "scenes.json").read_text())["B_stack"]}
    assert len(p["scenes"]) == 50 and not {s["seed"] for s in p["scenes"]} & f29 and p["diagnostic_subset"] == [s["id"] for s in p["scenes"][:F.DIAG_N]]
    assert p["checkpoints"] == T.CHECKPOINTS and p["condition_order"] == list(F.CONDITIONS)
