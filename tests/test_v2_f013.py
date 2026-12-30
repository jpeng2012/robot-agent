"""F013 learnability inputs (v2_f013_geometry.py): decision rule, geometry transform, progress features. Needs numpy."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
import v2_f013_geometry as F  # noqa: E402


def test_decision_rule():
    c = lambda a, b: F.decide(a, b)["classification"]
    assert (F.A_MAX, F.NONE_MIN) == (0.246, 0.317)
    assert c(0.24, 0.40).startswith("scene geometry sufficient")
    assert c(0.36, 0.24).startswith("A fails, B succeeds")
    assert c(0.363, 0.325).startswith("both fail") and c(0.317, 0.317).startswith("both fail")
    assert c(0.30, 0.33) == "intermediate" and c(0.33, 0.30) == "intermediate"


def test_geometry_planes_are_distances_along_the_base_x_axis():
    S = {"obs.base_pose": np.array([[3.6, -1.0, np.pi / 2], [0.9, -0.85, np.pi / 2]])}
    opening = {"counter_lip_y": -0.65, "fixture_boundary_y": -0.6, "front_panel_inner_y": -0.87, "counter_lip_underside_z": 0.89, "front_panel_top_z": 0.8885, "opening_depth_m": 0.22}
    cup = {"length_m": 0.19, "width_m": 0.08, "height_m": 0.065}
    g = F.geometry(S, opening, cup, 2)
    assert g.shape == (2, 9) and len(F.GEOM_NAMES) == 9
    assert np.allclose(g[0, :3], [0.35, 0.40, 0.13]) and np.allclose(g[1, :3], [0.20, 0.25, -0.02])     # plane y minus base y, base facing +y
    assert np.allclose(g[:, 3:], [[0.89, 0.8885, 0.22, 0.19, 0.08, 0.065]] * 2)


def test_progress_features_carry_no_coordinates():
    meta = {"phases": ["transit", "pre_grasp", "descend"]}
    S = {"label.phase": np.array([0, 0, 0, 1, 1, 2])}
    rows = [{"segment": 0}, {"segment": 1}, {"segment": 1}, {"segment": 0}, {"segment": 0}, {"segment": 0}]
    P = F.progress(meta, S, 6, rows, 3, ["descend", "pre_grasp", "transit"])
    assert P.shape == (6, 6)
    assert P[:, :3].sum(1).tolist() == [1] * 6 and P[0, 2] == 1 and P[3, 1] == 1 and P[5, 0] == 1
    assert np.allclose(P[:, 3], [1 / 3, 2 / 3, 2 / 3, 1, 1, 1])                                   # route position: segment index, then 1 after the free route
    assert np.allclose(P[:, 4], 0.6) and np.allclose(P[:, 5], [0, 0.01, 0.02, 0, 0.01, 0])          # route length / 5; steps in phase / 100
    rows2 = [dict(r, waypoint=(np.ones(3) * 9, np.eye(3))) for r in rows]
    assert np.array_equal(F.progress(meta, S, 6, rows2, 3, ["descend", "pre_grasp", "transit"]), P)  # waypoint coordinates do not enter
