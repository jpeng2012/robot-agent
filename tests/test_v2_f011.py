"""F011 subgoal cascade helpers (v2_f011_subgoal.py): decision rule, rotation error and recorded feature metadata. Needs numpy."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f011_subgoal as F  # noqa: E402


def test_decision_rule():
    c = lambda v, s: F.decide(v, s)["classification"]
    assert (F.VS_MAX, F.NONE_MIN) == (0.246, 0.317)
    assert c(0.24, 0.30) == "vision-supported subgoal learning"                       # below 0.246 and 20% better
    assert c(0.24, 0.25) == "intermediate or mixed"                                  # below 0.246 but not clearly better than state only
    assert c(0.40, 0.37) == "poor frozen-feature representation" and c(0.32, 0.34) == "poor frozen-feature representation"
    assert c(0.33, 0.40) == "intermediate or mixed"                                  # at least 0.317 but clearly better than state only
    assert c(0.28, 0.30) == "intermediate or mixed"


def test_rotation_helpers():
    q = F.rv_quat([0.0, 0.0, 0.6])
    assert np.allclose(q, [np.cos(0.3), 0, 0, np.sin(0.3)]) and np.allclose(F.rv_quat([0, 0, 0]), [1, 0, 0, 0])
    a = np.array([[0.0, 0.0, 0.6], [0.2, -0.1, 0.0]])
    b = np.array([[0.0, 0.0, 0.1], [0.2, -0.1, 0.0]])
    assert np.allclose(F.rot_angle(a, b), [0.5, 0.0], atol=1e-7)
    assert abs(F.spearman(np.array([1, 2, 3, 4.0]), np.array([10, 20, 30, 40.0])) - 1) < 1e-12


def test_recorded_feature_metadata():
    p = F.FEAT_DIR / "features_meta.json"
    if not p.exists():
        pytest.skip("features not extracted")
    m = json.loads(p.read_text())
    assert m["tensor"]["dim"] == F.FEAT_DIM == 3840 and m["tensor"]["hidden_dim"] == 960 and m["tensor"]["image_tokens_per_camera"] == 64
    assert m["state_independence_max_abs_difference"] == 0.0 and m["episodes"] == 119 and m["every"] == F.EVERY == 4
    z = np.load(F.FEAT_DIR / f"{F.episode_key(F.episodes()[1][0])}.npz")
    assert z["features"].shape[1] == 3840 and (z["rows"] % 8 == 0).sum() == (z["rows"] % 4 == 0).sum() // 2 + (len(z["rows"]) % 2)   # every evaluation chunk start is a feature row
