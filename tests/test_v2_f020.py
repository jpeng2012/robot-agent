"""F020 causal phase interface and gate (v2_f020_phase.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f020_phase as P  # noqa: E402


def _synthetic(n=200, close=50, rise_per_step=0.001, settle_at=None):
    """Gripper closes at `close`; the hand starts rising 45 steps later, optionally stops at `settle_at`."""
    A = np.zeros((n, 12))
    A[:, 6] = -1
    A[close:, 6] = 1
    p = np.zeros((n, 3))
    bl = close + P.CLOSE_HOLD_STEPS
    for t in range(bl + 1, n):
        moving = settle_at is None or t < settle_at
        p[t, 2] = p[t - 1, 2] + (rise_per_step if moving else 0.0)
    return {"action": A}, p, bl


def test_begin_lift_is_the_designed_hold_after_the_close_command():
    S, p, bl = _synthetic()
    ph, tau, ev = P.phases_of(S, p, len(p))
    assert ev["close"] == 50 and ev["begin_lift"] == bl == 95
    assert (ph[:50] == 0).all() and (ph[50:95] == 1).all() and ph[95] == 2
    assert tau[95] == 0 and tau[96] == 1 and tau[94] == 44


def test_withdraw_needs_rise_and_settling_and_stabilize_needs_height():
    S, p, bl = _synthetic(n=400, settle_at=95 + 30)            # rises 29 mm, then stops
    ph, _, ev = P.phases_of(S, p, len(p))
    assert ev["withdraw"] == 125                                # first step with rise >= 20 mm AND speed < 5 mm/s (the hand stops at 125)
    assert ph[124] == 2 and ph[125] == 3 and ev["stabilize"] == 400
    S, p, _ = _synthetic(n=400, rise_per_step=0.004)           # never settles: no withdraw, no stabilize
    ph, _, ev = P.phases_of(S, p, len(p))
    assert ev["withdraw"] == 400 and (ph[95:] == 2).all()


def test_phase_rules_use_no_planner_labels():
    import inspect
    src = inspect.getsource(P.phases_of)
    assert "label.phase" not in src and "phases" not in src.split('"""')[-1]


def test_gate_record_is_consistent():
    r = json.loads((ROOT / "docs/v2_f020/learning.json").read_text())
    g = r["gate"]
    assert g["passed"] == all(v["passes"] for v in g.values() if isinstance(v, dict))
    assert r["rollout_variant"] == P.ROLLOUT_VARIANT
    b = r["results"]["baseline"]["first_lift_held_out"][0]
    assert b["abs_mean_mm"] > 6.0                                # reproduces the F019 onset failure (about 7 mm)
