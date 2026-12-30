"""F019 closed-loop predictor: exported model, NumPy forward pass, reproduction record, run gating (v2_f019_policy.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
import v2_f019_policy as P  # noqa: E402


def test_gelu_is_the_exact_erf_form():
    x = np.array([-3.0, -1.0, 0.0, 0.5, 2.0])
    assert np.allclose(P.gelu(x), [-0.0040496, -0.1586553, 0.0, 0.3457312, 1.9544997], atol=1e-6)


def test_forward_pass_of_a_tiny_network():
    M = {"layers": 2, "xm": np.array([1.0, 0.0]), "xs": np.array([2.0, 1.0]), "ym": np.array([0.5]), "ys": np.array([3.0]),
         "W0": np.array([[1.0, -1.0], [0.5, 2.0]]), "b0": np.array([0.0, 0.1]), "W1": np.array([[1.0, 1.0]]), "b1": np.array([-0.2])}
    x = np.array([[3.0, 1.0]])
    h = P.gelu(((x - M["xm"]) / M["xs"]) @ M["W0"].T + M["b0"])
    assert np.allclose(P.forward(M, x), (h @ M["W1"].T + M["b1"]) * 3.0 + 0.5)


def test_reproduction_record_and_export():
    rec = json.loads((P.DOCS / "training.json").read_text())
    assert rec["reproduced_within_tolerance"]
    assert all(abs(v["relative_difference"]) <= P.REPRO_TOL for v in rec["reproduced_vs_f018_mean_over_seeds"].values())
    assert rec["exported"]["numpy_vs_torch_max_abs_difference"] < 1e-4
    if P.MODEL.exists():
        assert P.sha(P.MODEL) == rec["exported"]["sha256"]
        M = P.load_model()
        assert int(M["layers"]) == 3 and M["W0"].shape == (512, 32) and M["W2"].shape == (6, 512)          # 26-D state + 6-D history -> 6-D target


def test_rollout_refused_outside_the_preregistered_scenes():
    with pytest.raises(SystemExit, match="preregistered"):
        P.run(2003)
    with pytest.raises(SystemExit, match="preregistered"):
        P.run(1028)
