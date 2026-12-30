"""F023 withdrawal audit: sustained-onset rule, drawer-axis loading, recorded audit consistency (v2_f023_withdraw.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
import v2_f023_withdraw as W  # noqa: E402


def _path(hold=30, wiggle=0.0, rate=0.0012, n=120):
    """Hand at rest, then moving outward along -x at `rate` m/step; optional 1-step jitter during the hold."""
    p = np.zeros((n, 3))
    for t in range(1, n):
        p[t] = p[t - 1]
        if t > hold:
            p[t, 0] -= rate
    if wiggle:
        p[10, 0] -= wiggle                                                 # a single noisy sample
    return p


def test_onset_needs_sustained_outward_motion():
    u = np.array([-1.0, 0.0, 0.0])
    # forward-looking windows: the onset is the first step whose next 5 steps already hold >= 1 mm of outward progress,
    # so at 1.2 mm/step it lies up to 4 steps before the first moving step (31)
    assert W.onset_of(_path(), u, 0) == 26
    assert W.onset_of(_path(wiggle=0.005), u, 0) == 26                     # a single 5 mm jump does not count as sustained
    assert W.onset_of(_path(rate=0.0003), u, 0) is None                    # 0.3 mm/step never reaches 8 mm in 20 steps
    assert W.onset_of(_path(), -u, 0) is None                              # moving inward is not withdrawal


def test_predeclared_criteria():
    assert W.ONSET == {"k5": 1.0, "k10": 3.0, "k20": 8.0}
    assert (W.HOLD_MM, W.HOLD_RAD) == (1.0, 0.01) and (W.EARLY, W.LATE) == (2, 10)


@pytest.mark.skipif(not (ROOT / "docs/v2_f023/audit.json").exists(), reason="audit not present")
def test_audit_record():
    a = json.loads((ROOT / "docs/v2_f023/audit.json").read_text())
    s = a["summary"]
    assert s["train"]["episodes"] == 108 and s["held_out"]["episodes"] == 12
    for split in ("train", "held_out"):
        nr = s[split]["rules_not_reorienting_only"]["fixed_timer_median_train"]
        assert nr["early"] == 0 and nr["late"] == 0                         # the fixed hold reproduces every non-reorienting onset
        assert s[split]["rules_reorienting_only"]["fixed_timer_median_train"]["on_time"] == 0


@pytest.mark.skipif(not (W.DRAWER / "seed_2001.json").exists(), reason="drawer geometry not present")
def test_drawer_axis_is_horizontal_unit_and_matches_the_expert_withdrawal():
    u, r = W.drawer(2001)
    assert abs(np.linalg.norm(u) - 1) < 1e-12 and u[2] == 0.0
    a = json.loads((ROOT / "docs/v2_f023/audit.json").read_text())
    e = next(x for x in a["episodes"]["held_out"] if x["seed"] == 2001)
    A, ub = np.array(e["onset_next10"]["target"][:2]), np.array(e["onset_next10"]["drawer_axis_base_xy"])
    assert A @ ub / np.linalg.norm(A) > 0.7
