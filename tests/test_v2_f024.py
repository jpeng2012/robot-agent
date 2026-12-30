"""F024: SE(3) residual composition, revised phases, decision record (v2_f024_residual.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from scipy.spatial.transform import Rotation  # noqa: E402
import v2_f024_residual as F  # noqa: E402

RES = ROOT / "docs/v2_f024/results.json"


def test_residual_round_trip_is_exact_in_the_representation_A_convention():
    rng = np.random.default_rng(0)
    A = np.c_[rng.normal(size=(50, 3)) * 0.01, rng.normal(size=(50, 3)) * 0.05]
    c = np.r_[-0.0079, 0.0001, 0.0048, 0.001, 0.03, 0.0]
    C = np.repeat(c[None], 50, 0)
    r = F.residual_of(A, C[:, :3], C[:, 3:])
    assert np.allclose(F.compose(C[:, :3], C[:, 3:], r), A, atol=1e-12)
    assert np.allclose(F.compose(C[:, :3], C[:, 3:], np.zeros((50, 6))), C, atol=1e-15)        # zero residual = the constant
    # left composition in the base frame, as the targets: R_target = exp(r_w) R_const
    Rt = Rotation.from_rotvec(r[:, 3:]) * Rotation.from_rotvec(C[:, 3:])
    assert np.allclose(Rt.as_rotvec(), A[:, 3:], atol=1e-12)


def _episode(reorient, n=120, le=40, on=None):
    p = np.zeros((n, 3))
    R = np.repeat(np.eye(3)[None], n, 0)
    if reorient:
        for t in range(le + 5, on):                                  # sideways move starting 5 steps after lift-off end
            p[t:, 1] += 0.001
    e = {"t": np.arange(n), "phase": np.r_[[2] * le, [3] * (n - le)], "p": p, "R": R}
    row = {"lift_off_end": le, "onset": on if on is not None else le + 9, "expert_activity_descriptive": {"reorients": reorient}}
    return e, row


def test_revised_phases_non_reorienting_uses_the_designed_hold():
    e, row = _episode(False)
    ph, tau, b = F.revised_phases(e, row)
    assert b["begin_withdraw"] == 49 and (ph[40:49] == 3).all() and (ph[49:] == 4).all()
    assert tau[49] == 0 and tau[48] == 8


def test_revised_phases_reorienting_excludes_the_reposition():
    e, row = _episode(True, on=100)
    ph, _, b = F.revised_phases(e, row)
    assert b["reposition_start"] == 45 and b["begin_withdraw"] == 100
    assert (ph[40:45] == 3).all() and (ph[45:100] == -2).all() and (ph[100:] == 4).all()


@pytest.mark.skipif(not RES.exists(), reason="results not present")
def test_decision_record():
    r = json.loads(RES.read_text())
    assert r["criteria"] == F.CRIT
    a = r["predictors"]["A_constants"]["onset"]["endpoint_translation_error_mm"]
    for n in ("B_phase_mlp", "C_residual_mlp"):
        errs = [s["onset"]["endpoint_translation_error_mm"] for s in r["predictors"][n]["seeds"]]
        assert r["decision"][n]["5_endpoint_10pct_better_than_A_every_seed"] == all(x <= 0.9 * a for x in errs)
    assert r["constants_training_only"]["withdraw_hold"] == [0.0] * 6
