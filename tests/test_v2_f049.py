"""V2-F049: the held-object estimate, the camera measurement along the pads and the observation boundary (no simulator)."""
import types

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("robosuite")

import v2_f049_worker as H  # noqa: E402

G, K = H.G, H.K


class FakeSim:
    """A closed hand at `hand` with closing axis along x; the true object at `true` (x, y, yaw)."""
    close_hand = np.array([1.0, 0.0, 0.0])

    def __init__(self, true, hand=(0.0, 0.0), points=None, shape="box"):
        self.true, self.hand, self.points = list(true), np.array([*hand, 0.9]), points
        self.half = {"obj": np.array([0.02, 0.02, 0.02])}

    def eef(self):
        return self.hand.copy(), np.eye(3)

    def true_pose(self, o):
        return np.array([self.true[0], self.true[1], 0.82]), K.rz(self.true[2])

    def object_points(self, o):
        return self.points


def _m(period=np.pi / 2):
    obs = types.SimpleNamespace(period=[period], in_hand=lambda *a: (_ for _ in ()).throw(AssertionError("not used")))
    return types.SimpleNamespace(objs=["obj"], rest_z=[0.82], obs=obs)


def _box_points(cy, lo=-0.02, hi=0.02, n=200):
    r = np.random.default_rng(0)
    return np.stack([r.uniform(-0.02, 0.02, n), cy + np.linspace(lo, hi, n), np.full(n, 0.82)], 1)


C = {"id": "c", "axis": 0.0}
EST = (0.004, 0.012, 0.10, 0)                                           # pre-grasp estimate: 4 mm off along the closing axis, 12 mm along the pads, 0.1 rad in yaw


def test_along_pads_uses_the_mid_range_of_a_fully_visible_object_and_one_end_otherwise():
    v = np.array([0.0, 1.0])
    c, info = H.along_pads(_box_points(0.003), (0.0, 0.0), v, 0.02, prior=0.012)
    assert abs(c - 0.003) < 5e-4 and info["full_extent"]
    c, info = H.along_pads(_box_points(0.003, lo=-0.02, hi=0.005), (0.0, 0.0), v, 0.02, prior=0.006)     # the far end is hidden: the centre is half a length inside the visible end
    assert not info["full_extent"] and abs(c - 0.003) < 5e-4
    assert H.along_pads(_box_points(0.0)[:10], (0.0, 0.0), v, 0.02, 0.0)[0] is None


def test_each_mode_uses_only_what_it_is_allowed_to():
    sim = FakeSim(true=(0.0, 0.0, 0.0), points=_box_points(0.0))
    pos, yaw, _, _ = H.held_pose(sim, _m(), 0, C, EST, "propagate", "L3")
    assert np.allclose(pos[:2], EST[:2]) and np.isclose(yaw, 0.10)       # the pre-grasp estimate, unchanged
    pos, yaw, _, _ = H.held_pose(sim, _m(), 0, C, EST, "grasp", "L3")
    assert np.isclose(pos[0], 0.0) and np.isclose(pos[1], 0.012) and np.isclose(yaw, 0.0)     # centred between the pads, squared to them; along the pads nothing is known
    pos, yaw, rec, _ = H.held_pose(sim, _m(), 0, C, EST, "reobs", "L3")
    assert np.allclose(pos[:2], [0.0, 0.0], atol=5e-4) and rec["camera"]["full_extent"]
    pos, yaw, _, _ = H.held_pose(sim, _m(), 0, C, EST, "oracle", "L3")
    assert np.allclose(pos[:2], [0.0, 0.0]) and np.isclose(yaw, 0.0)
    pos, yaw, _, _ = H.held_pose(sim, _m(period=None), 0, C, EST, "grasp", "L3")     # a cylinder: no yaw to square
    assert np.isclose(yaw, 0.10)
    pos, yaw, _, _ = H.held_pose(FakeSim(true=(0, 0, 0), points=_box_points(0.0)[:5]), _m(), 0, C, EST, "reobs", "L3")
    assert np.isclose(pos[1], 0.012)                                     # too few points: the grasp-constraint estimate is kept


def test_deployable_modes_do_not_read_the_true_pose():
    """Leak check: with the estimate, the hand pose and the camera points held fixed, the held-object pose does not
    change when the true object does; the oracle's does (negative control)."""
    pts = _box_points(0.002)
    for mode in ("propagate", "grasp", "reobs"):
        a = H.held_pose(FakeSim(true=(0.0, 0.002, 0.0), points=pts), _m(), 0, C, EST, mode, "L3")
        b = H.held_pose(FakeSim(true=(0.03, -0.04, 0.5), points=pts), _m(), 0, C, EST, mode, "L3")
        assert np.allclose(a[0], b[0]) and a[1] == b[1], mode
    a = H.held_pose(FakeSim(true=(0.0, 0.002, 0.0), points=pts), _m(), 0, C, EST, "oracle", "L3")
    b = H.held_pose(FakeSim(true=(0.03, -0.04, 0.5), points=pts), _m(), 0, C, EST, "oracle", "L3")
    assert not np.allclose(a[0], b[0])
    assert "oracle" not in H.DEPLOYABLE and "f048" not in H.DEPLOYABLE


def test_diagnosis_noise_sites_add_the_given_noise_to_the_true_pose():
    sim = FakeSim(true=(0.01, 0.02, 0.3))
    pos, yaw, _, _ = H.held_pose(sim, _m(), 0, C, EST, "noise_xy", "L3", noise=[0.005, -0.004, 0.0, 0.1])
    assert np.allclose(pos, [0.015, 0.016, 0.82]) and np.isclose(yaw, 0.4)
    pos, yaw, _, _ = H.held_pose(sim, _m(), 0, C, EST, "noise_z", "L3", noise=[0.0, 0.0, 0.004, 0.0])
    assert np.allclose(pos, [0.01, 0.02, 0.824]) and np.isclose(yaw, 0.3)


def test_budgets_and_thresholds():
    assert H.MAX_CORRECTIONS == 1 and H.OFFICIAL_HORIZON == 750 and H.VERIFY_XY_M == H.K35.REGION_RADIUS_M
    assert H.SITES == ["pre", "hand_xy", "hand_z", "target"] and set(H.DEPLOYABLE) <= set(H.HAND_MODES) | {"reobs_verify"}
    assert H.LEVELS["L3"] == (0.010, np.radians(10.0))
