"""V2-F050: the offline reconstruction, the camera update and the observation boundary (no simulator)."""
import json
import types

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("robosuite")

import v2_f050_study as S  # noqa: E402
import v2_f050_worker as W  # noqa: E402

G, H, K, M = S.G, S.H, S.K, S.M
T = {"id": "t", "seed": 7, "objects": ["cookie_dough", "ice_cube_m", "ice_cube_l"], "start": [[0.0, 0.0], [0.10, 0.0], [0.0, 0.12]], "yaw": [0.1, 0.2, -0.1],
     "dest": [{"xy": [0.10, 0.02], "yaw": 0.0}, {"xy": [0.0, 0.01], "yaw": 0.0}, {"xy": [0.0, 0.12], "yaw": 0.0}], "stay": [False, False, True]}


@pytest.fixture()
def clean_objects():
    keys = set(M.B.OBJECTS)
    yield
    for k in set(M.B.OBJECTS) - keys:
        del M.B.OBJECTS[k]


class FakeSim:
    """A scene whose true poses and camera points are set independently."""
    def __init__(self, true, points):
        self.true, self.points = true, points
        self.half = S.LogSim(T["objects"]).half

    def true_pose(self, o):
        x, y, yaw = self.true[T["objects"].index(o)]
        return np.array([x, y, 0.82]), K.rz(yaw)

    def object_points(self, o):
        return self.points[T["objects"].index(o)]

    def key(self, o):
        return "f046:" + o

    env = types.SimpleNamespace(sim=types.SimpleNamespace(data=types.SimpleNamespace(time=0.0)))


def _top(m, j, cx, cy, n=400):
    r = np.random.default_rng(j)
    h = m.sim.half[m.objs[j]]
    xy = np.stack([r.uniform(-h[0], h[0], n), r.uniform(-h[1], h[1], n)], 1)
    if m.obs.period[j] is None:
        xy = xy[np.hypot(xy[:, 0], xy[:, 1]) <= h[0]]
    return np.concatenate([xy + [cx, cy], np.full((len(xy), 1), m.rest_z[j] + h[2])], 1)


def test_the_recomputed_observation_equals_the_observer(clean_objects):
    """The offline estimate is the observer's own report: same noise stream, same symmetry resolution."""
    m = S.model(T)
    truth = [(0.01, 0.02, 0.3), (0.11, -0.01, 0.2), (0.0, 0.12, -0.1)]
    obs = G.Observer(FakeSim(truth, None), T, "L3")
    for k in range(3):
        got, want = S.estimate(m, T, tuple((*p, 0) for p in truth), "L3", k), obs()
        assert np.allclose([g[:3] for g in got], want)


def test_slack_is_the_move_checks_own_threshold(clean_objects):
    m = S.model(T)
    st = tuple((*T["start"][j], T["yaw"][j], 0) for j in range(3))
    for tgt in ((0.10, 0.02, 0.1), (0.05, 0.0, 0.1), (0.0, 0.2, 0.1)):
        c = S.check(m, 0, st, tgt)                                       # asserts slack >= 0 <=> UModel.clear for every candidate
        assert c["binned"] == m.diagnose(0, st, tgt) or c["binned"]["joint_margin"] > 0
    assert S.check(m, 0, st, (0.02, 0.0, 0.1))["binned"]["transport"] == 1


def test_true_scene_is_rebuilt_from_the_recorded_moves(clean_objects):
    m = S.model(T)
    u = S.F40.unit_noise(T["seed"] * 10 + 0, 0, 0)
    e = {"plans": [{"steps": [{"object": 0, "target": [0.05, 0.05, 0.3]}]}], "moves": [{"object": 0, "pre_grasp_error": [0.01 * u[0], 0.01 * u[1], 0.0], "achieved_minus_intended": [0.004, -0.003, 0.05]}]}
    truth, ideal, worst = S.scenes(m, T, e, 1, "L3")
    assert np.allclose(truth[0][:3], [0.054, 0.047, 0.35]) and np.allclose(ideal[0][:3], [0.05, 0.05, 0.3]) and worst < 1e-12
    assert truth[1][:2] == (0.10, 0.0)                                   # an object not yet moved stands at its start pose


def test_camera_update_does_not_read_the_true_pose(clean_objects):
    """Leak check: with the depth points and the prior fixed, the updated scene does not change when the true poses
    do; the oracle's observation does (negative control)."""
    m = S.model(T)
    pts = [_top(m, j, *xy) for j, xy in enumerate([(0.012, 0.003), (0.101, -0.004), (0.002, 0.118)])]
    prior = tuple((x + 0.01, y - 0.01, yaw, 0) for (x, y), yaw in zip(T["start"], T["yaw"]))
    a, used = W.camera_update(FakeSim([(0.0, 0.0, 0.0)] * 3, pts), m, prior, range(3))
    b, _ = W.camera_update(FakeSim([(0.3, -0.2, 1.0)] * 3, pts), m, prior, range(3))
    assert a == b and used == [0, 1, 2]
    assert np.allclose([p[:2] for p in a], [(0.012, 0.003), (0.101, -0.004), (0.002, 0.118)], atol=2.5e-3)
    assert a[0][2] == prior[0][2]                                        # the cylinder's yaw is not observable: the prior's is kept
    oa = G.Observer(FakeSim([(0.0, 0.0, 0.0)] * 3, pts), T, "L0")()
    ob = G.Observer(FakeSim([(0.3, -0.2, 1.0)] * 3, pts), T, "L0")()
    assert not np.allclose(oa, ob)
    assert "oracle" not in W.DEPLOYABLE and set(W.CAMERA_CONDS) <= set(W.DEPLOYABLE)


def test_camera_update_keeps_the_prior_without_enough_points_and_ignores_stray_high_points(clean_objects):
    m = S.model(T)
    good = _top(m, 1, 0.101, -0.004)
    stray = np.concatenate([good, good[:30] + [0.0, 0.03, 0.02]])       # silhouette pixels above the object
    prior = tuple((x, y, yaw, 0) for (x, y), yaw in zip(T["start"], T["yaw"]))
    st, used = W.camera_update(FakeSim([(0, 0, 0)] * 3, [good[:5], stray, good[:0]]), m, prior, range(3))
    assert used == [1] and st[0] == prior[0] and st[2] == prior[2]
    assert np.allclose(st[1][:2], (0.101, -0.004), atol=2.5e-3)


def test_budgets_and_conditions():
    assert W.MAX_REPLANS == 1 and W.OFFICIAL_HORIZON == 750 and W.MAX_MOVES == 4
    assert W.CONDS == ["propagate", "oracle", "reobs_scene", "reobs_targeted", "replan_control"]
    assert S.GATES["C_min_gain_points_L3"] == 15.0 and S.GATES["stop_oracle_points"] == 15.0 and S.GATES["B_max_error_ratio"] == 0.5


def test_frozen_protocol_matches_the_code():
    p = S.OUT / "protocol.json"
    if not p.exists():
        pytest.skip("protocol not frozen yet")
    d = json.loads(p.read_text())
    assert d["gates"] == S.GATES and d["composition"] == S.COMPOSE and d["replans"] == W.MAX_REPLANS


def test_offline_attribution_validates_against_the_log():
    p = S.OUT / "offline.json"
    if not p.exists():
        pytest.skip("offline attribution not present")
    d = json.loads(p.read_text())
    assert d["validation"]["replay_matches_log"] == d["validation"]["refusals"] and d["validation"]["largest_noise_reconstruction_error_m"] < 1e-9
    assert all(r["kinematic_replay"] is None or r["kinematic_replay"]["move_check_on_estimate"] is None for r in d["refusals"])     # the replay refuses on the estimate, as the episode did
