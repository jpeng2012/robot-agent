"""F018 geometric targets: frame conventions, error metrics, scratch conditions (v2_f018_geometry.py, v2_f018_scratch.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from scipy.spatial.transform import Rotation  # noqa: E402
import v2_f018_geometry as G  # noqa: E402
import v2_f018_scratch as SC  # noqa: E402


def _traj(yaw):
    """A hand moving +x and rotating about z in the robot base frame, with the base itself yawed in the world."""
    Rb = G.Rz(np.array(yaw))
    T = 12
    p_base = np.stack([np.linspace(0, 0.11, T), np.zeros(T), np.full(T, 0.8)], 1)
    R_base = Rotation.from_rotvec(np.stack([np.zeros(T), np.zeros(T), np.linspace(0, 0.22, T)], 1)).as_matrix()
    p = p_base @ Rb.T + np.array([2.0, -1.0, 0.0]) * np.array([1, 1, 0])
    R = np.einsum("ij,tjk->tik", Rb, R_base)
    return p, R, np.full(T, yaw)


@pytest.mark.parametrize("yaw", [0.0, 1.1, -2.5])
def test_relative_target_is_expressed_in_the_base_frame_and_independent_of_base_yaw(yaw):
    p, R, y = _traj(yaw)
    a = G.rel(p, R, y, 0, 10)
    assert np.allclose(a[:3], [0.1, 0.0, 0.0], atol=1e-12)
    assert np.allclose(a[3:], [0.0, 0.0, 0.2], atol=1e-12)                          # left-multiplied increment about base z
    assert np.allclose(G.rel(p, R, y, 3, 5), [0.05, 0, 0, 0, 0, 0.1], atol=1e-12)


def test_rotation_vector_matches_the_controller_increment_convention():
    """R_{t+k} = exp([w]) R_t with w in the base frame: the convention of the arm's axis-angle delta commands."""
    p = np.zeros((2, 3))
    R0 = Rotation.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    w = np.array([0.05, 0.02, -0.04])
    R = np.stack([R0, Rotation.from_rotvec(w).as_matrix() @ R0])
    assert np.allclose(G.rel(p, R, np.zeros(2), 0, 1)[3:], w, atol=1e-12)


def test_errors_in_physical_units():
    Y = np.zeros((2, 6))
    P = np.array([[0.003, 0, 0.004, 0, 0, 0.01], [0, 0, 0, 0, 0, 0]])
    e = G.errors("A", P, Y)
    assert np.allclose(e["endpoint_translation_mm"], [5.0, 0.0]) and np.allclose(e["endpoint_rotation_rad"], [0.01, 0.0])
    raw_p = np.zeros((1, 60))
    raw_p[0, 0::6] = 0.1                                                           # ten commands of +0.1 in x: 10 * 0.1 * 0.05 m
    assert np.allclose(G.errors("raw", raw_p, np.zeros((1, 60)))["commanded_10_step_translation_mm"], [50.0])
    B = np.zeros((1, 60))
    Bp = B.copy()
    Bp[0, 54] = 0.002                                                              # only the endpoint wrong by 2 mm
    eb = G.errors("B", Bp, B)
    assert np.allclose(eb["endpoint_translation_mm"], [2.0]) and np.allclose(eb["trajectory_mean_translation_mm"], [0.2]) and np.allclose(eb["trajectory_max_translation_mm"], [2.0])


def test_roughness_separates_smooth_from_noisy_targets():
    t = np.arange(200)
    smooth = np.stack([np.sin(t / 20.0), np.cos(t / 20.0)], 1)
    noisy = smooth + np.random.default_rng(0).normal(scale=0.3, size=smooth.shape)
    ep = np.zeros(200, int)
    a, b = G.roughness(smooth, t, ep), G.roughness(noisy, t, ep)
    assert a["consecutive_change_over_spread"] < b["consecutive_change_over_spread"] and a["high_frequency_variance_fraction"] < b["high_frequency_variance_fraction"]


def test_scratch_conditions_and_recorded_gain():
    c = SC.conditions()
    assert len(c) == 24 and len({x["name"] for x in c}) == 24
    assert {x.get("perturb_mm", 0) for x in c} == {0, 1, 2, 5, 10}
    assert sum(x.get("learned", False) for x in c) == 4
    g = json.loads(SC.GAIN.read_text())
    assert g["gain"] == 4.0 and all(v["stops"] == 0 for v in g["dev"].values())
    assert min(g["dev"], key=lambda k: g["dev"][k]["mean_tracking_error_mm"]) == "4"
    assert set(SC.DEV_SEEDS).isdisjoint(range(2000, 2100))                         # the gain was chosen on training scenes only
