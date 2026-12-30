"""F006 data-scaling helpers (v2_f006_scaling.py): subset construction and the decision rule. Needs numpy."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f006_scaling as F  # noqa: E402

STRATA = {"location A, no retreat": list(range(0, 54)), "location A, base retreat": list(range(54, 58)), "location B, no retreat": list(range(58, 86)), "location B, base retreat": list(range(86, 108))}


def test_allocation_is_proportional_and_exact():
    a = F.allocate({k: len(v) for k, v in STRATA.items()}, 54)
    assert sum(a.values()) == 54 and a == {"location A, no retreat": 27, "location A, base retreat": 2, "location B, no retreat": 14, "location B, base retreat": 11}
    b = F.allocate(a, 27)
    assert sum(b.values()) == 27 and all(b[k] <= a[k] for k in a) and all(v >= 1 for v in b.values())      # every stratum stays represented


def test_subsets_are_nested_deterministic_and_stratified():
    sub, order = F.nested_subsets(STRATA)
    assert len(sub[27]) == 27 and len(sub[54]) == 54 and set(sub[27]) < set(sub[54]) < set(range(108))
    assert F.nested_subsets(STRATA)[0] == sub                                                    # same seed, same subsets
    assert F.nested_subsets(STRATA, seed=7)[0] != sub
    for n in (27, 54):
        for k, v in STRATA.items():
            got = len(set(sub[n]) & set(v))
            assert abs(got - n * len(v) / 108) < 1.0 and got >= 1                                # proportional within one episode
    assert all(sorted(order[k]) == sorted(v) for k, v in STRATA.items())


def test_recorded_subsets_match_the_construction_and_the_frozen_dataset():
    p = ROOT / "docs/v2_f006/subsets.json"
    if not p.exists():
        pytest.skip("subsets not built")
    import json
    s = json.loads(p.read_text())
    e27, e54, e108 = (set(s["subsets"][n]["episodes"]) for n in ("27", "54", "108"))
    assert e27 < e54 < e108 and (len(e27), len(e54), len(e108)) == (27, 54, 108) and s["subsets"]["108"]["frames"] == 70549
    assert set(s["evaluation_episodes"]["in_sample_27"]["episodes"]) <= e27 and not set(s["evaluation_episodes"]["outside_54"]["episodes"]) & e54
    assert all(1000 <= x <= 1999 for x in s["subsets"]["108"]["seeds"])                          # training seeds only
    for n in ("27", "54"):
        assert all(v >= 1 for v in s["subsets"][n]["by_stratum"].values())


def test_decision_follows_the_predeclared_criterion():
    assert F.decision(0.60, 0.45, 0.35)["verdict"] == "additional data is justified"             # -22% and monotonic
    assert F.decision(0.40, 0.45, 0.35)["verdict"].startswith("intermediate")                    # a large drop, but 27 is not worse than 54
    assert F.decision(0.40, 0.37, 0.352)["verdict"].startswith("approximately flat")             # -4.9%
    assert F.decision(0.50, 0.40, 0.34)["verdict"].startswith("intermediate")                    # -15%: between the two thresholds
    assert F.decision(0.30, 0.33, 0.352)["verdict"].startswith("approximately flat") and not F.decision(0.30, 0.33, 0.352)["monotonic"]
    d = F.decision(0.60, 0.45, 0.35)
    assert abs(d["relative_decrease_54_to_108"] - 0.1 / 0.45) < 1e-9 and d["monotonic"]


def test_transition_flags_and_split():
    steps = {"label.phase": np.array([0] * 20 + [1] * 20 + [2] * 20), "action": np.zeros((60, 12))}
    steps["action"][:, 6] = np.where(np.arange(60) >= 30, 1.0, -1.0)
    near = F.near_transition({}, steps, 60, [0, 8, 16, 24, 32, 40, 48, 56])
    assert near.tolist() == [False, False, True, True, True, True, False, False]                 # changes at 20, 30 (gripper) and 40, window 5
    G = np.zeros((4, 50, 12))
    P, PREV = G.copy(), G.copy()
    P[:2, :10, 0] = 0.1
    PREV[2:, :10, 0] = 0.2
    r = F.transition_split(P, G, np.zeros((4, 50), bool), PREV, np.full(12, 0.1), np.array([True, True, False, False]))
    assert r["chunks_near"] == 2 and abs(r["policy_arm_error_over_std"]["near"] - 1 / 6) < 1e-9 and r["policy_arm_error_over_std"]["elsewhere"] == 0
    assert r["hold_previous_arm_error_over_std"]["near"] == 0 and abs(r["hold_previous_arm_error_over_std"]["elsewhere"] - 2 / 6) < 1e-9
