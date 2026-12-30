"""V2-F052: camera perturbations, the robust observer's corrections and its observation boundary (no simulator)."""
import json
import types

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f052_observer as O  # noqa: E402
import v2_f052_study as S  # noqa: E402
import v2_f052_vision as P  # noqa: E402
import v2_f052_worker as W  # noqa: E402

TZ, H, FOVY, CAM_Z = O.TABLE_Z, 240, 60.0, O.TABLE_Z + 0.6
F = 0.5 * H / np.tan(np.radians(FOVY) / 2)


def render(objects):
    """Depth image of a camera 0.6 m above the counter looking straight down. objects: ("box", (x, y), (hx, hy, hz), yaw)
    or ("ball", (x, y), r). Box sides are not drawn (a camera overhead does not see them)."""
    v, u = np.mgrid[0:H, 0:H]
    dx, dy = (u - (H - 1) / 2) / F, -(v - (H - 1) / 2) / F
    depth = np.full((H, H), 0.6)
    for o in objects:
        if o[0] == "box":
            (cx, cy), (hx, hy, hz), yaw = o[1], o[2], o[3]
            d = 0.6 - 2 * hz
            x, y = dx * d - cx, dy * d - cy
            a, b = x * np.cos(yaw) + y * np.sin(yaw), -x * np.sin(yaw) + y * np.cos(yaw)
            depth = np.where((np.abs(a) <= hx) & (np.abs(b) <= hy), np.minimum(depth, d), depth)
        else:
            (cx, cy), r = o[1], o[2]
            c = np.array([cx, cy, -(0.6 - r)])                          # the ball's centre in the camera frame
            A, B, C = dx ** 2 + dy ** 2 + 1, -2 * (dx * c[0] + dy * c[1] - c[2]), c @ c - r * r
            disc = B * B - 4 * A * C
            t = (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A)
            depth = np.where(disc > 0, np.minimum(depth, t), depth)
    return depth


SCENE = [("ball", (0.00, -0.10), 0.024), ("box", (0.08, 0.05), (0.017, 0.017, 0.0175), 0.3), ("box", (-0.04, 0.12), (0.024, 0.0245, 0.020), -0.5)]
TASK = {"objects": ["cookie_dough", "ice_cube_m", "ice_cube_l"], "yaw": [0.2, 0.3, -0.5], "dest": [{"yaw": 0.1, "xy": [0, 0]}, {"yaw": -0.2, "xy": [0, 0]}, {"yaw": 0.0, "xy": [0, 0]}]}


class FakeCamera:
    """Frames, the robot's own depth image (no robot in view) and the told pose. Anything else raises: the observer must
    not reach for it."""

    def __init__(self, objects, sigma=0.0, tilt=0.0):
        self.depth, self.sigma, self.n = render(objects), sigma, 0
        t = np.radians(tilt)
        self.R = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])

    def capture(self, k=1):
        out = []
        for _ in range(k):
            self.n += 1
            out.append(self.depth + np.random.default_rng(self.n).normal(size=self.depth.shape) * self.sigma)
        return [{"depth": out, "own": np.full(self.depth.shape, np.inf), "fovy": FOVY, "pos": np.array([0.0, 0.0, CAM_Z]), "R": self.R}]

    def __getattr__(self, name):
        raise AssertionError(f"the observer read camera.{name}")


def _near(st, scene, tol=0.003):
    return all(np.hypot(st[i][0] - s[1][0], st[i][1] - s[1][1]) < tol for i, s in enumerate(scene[:3]))


def test_perturbations_act_on_the_frame_and_are_reproducible():
    d = np.full((60, 60), 1.0)
    d[:, 30:] = 2.0
    s = P.setting(sigma_1m=0.002, dropout=0.2, patches=2)
    a, b = P.perturb(d, "x", s, 7, 0, 1, 0), P.perturb(d, "x", s, 7, 0, 1, 0)
    c = P.perturb(d, "x", s, 7, 0, 1, 1)
    assert np.array_equal(a, b, equal_nan=True) and not np.array_equal(a, c, equal_nan=True)     # the same frame again; another frame
    hole = np.isnan(a) & np.isnan(c)
    assert hole.sum() >= 2 * int(round(0.08 * 60)) ** 2 * 0.5           # the occlusion patches are the same in both frames
    near, far = a[:, :30][np.isfinite(a[:, :30])], a[:, 30:][np.isfinite(a[:, 30:])]
    assert 0.0015 < near.std() < 0.0025 and 0.006 < far.std() < 0.010   # sigma grows with the square of the range
    assert np.array_equal(P.perturb(d, "x", P.setting(), 7, 0, 1, 0), d)
    dR, dt = P.calibration_error("x", P.setting(rot_deg=0.5, trans_m=0.004), 7, 0)
    assert np.isclose(np.degrees(np.arccos((np.trace(dR) - 1) / 2)), 0.5) and np.isclose(np.linalg.norm(dt), 0.004)
    assert np.array_equal(P.calibration_error("x", P.setting(), 7, 0)[0], np.eye(3))


def test_fusion_reduces_noise_fills_missing_returns_and_keeps_edges():
    d = np.full((40, 40), 1.0)
    d[:, 20:] = 1.2
    frames = [d + np.random.default_rng(k).normal(size=d.shape) * 0.004 for k in range(5)]
    frames[0][5, 5] = np.nan
    f = O.fuse(frames)
    assert np.isfinite(f).all() and np.abs(f[:, :18] - 1.0).std() < 0.0015 and abs(f[10, 19] - 1.0) < 0.01 and abs(f[10, 20] - 1.2) < 0.01


def test_registration_finds_the_shift_of_the_robots_silhouette():
    depth = np.full((120, 120), 1.0)
    depth[40:70, 50:80] = 0.6                                           # the arm in the image
    own = np.full((120, 120), np.inf)
    own[34:64, 54:84] = 0.6                                             # where the told camera pose predicts it
    (dv, du), n = O.register(depth, own)
    assert (dv, du) == (6, -4) and n > 100
    assert O.register(depth, np.full((120, 120), np.inf))[0] == (0, 0)  # no robot in view: no shift


def test_the_counter_is_levelled_from_its_own_points():
    r = np.random.default_rng(0)
    xy = np.c_[r.uniform(O.AREA[0][0], O.AREA[0][1], 4000), r.uniform(O.AREA[1][0], O.AREA[1][1], 4000)]
    pts = np.c_[xy, TZ + 0.006 + 0.02 * xy[:, 0]]                       # a counter seen 6 mm high and tilted
    box = np.c_[r.uniform(0.0, 0.03, 300), r.uniform(0.0, 0.03, 300), np.full(300, TZ + 0.006 + 0.035)]
    out, coef = O.level(np.concatenate([pts, box]))
    assert np.abs(out[:4000, 2] - TZ).max() < 1e-6 and abs(out[4000:, 2].mean() - (TZ + 0.035 - 0.02 * 0.015)) < 0.001


def test_the_robust_observer_reads_only_the_camera():
    """Leak check: the camera stand-in has frames, the robot's own depth image and a told pose; anything else raises."""
    vo = O.RobustObserver(FakeCamera(SCENE), TASK)
    st, rec = vo.look()
    assert st is not None and _near(st, SCENE) and vo.geometry is not None and rec["candidates"] == 3
    st2, rec2 = vo.look(need=(1,))
    assert st2 is not None and [o["status"] for o in rec2["objects"]] == ["accepted"] * 3


def test_its_output_follows_the_frames():
    a = O.RobustObserver(FakeCamera(SCENE), TASK).look()[0]
    b = O.RobustObserver(FakeCamera(SCENE), TASK).look()[0]
    moved = [("ball", (0.01, -0.10), 0.024)] + SCENE[1:]
    c = O.RobustObserver(FakeCamera(moved), TASK).look()[0]
    assert a == b and abs(c[0][0] - a[0][0] - 0.01) < 0.002


def test_noise_and_a_tilted_camera_are_absorbed():
    st, _ = O.RobustObserver(FakeCamera(SCENE, sigma=0.002), TASK).look()
    assert st is not None and _near(st, SCENE)
    st, rec = O.RobustObserver(FakeCamera(SCENE, tilt=0.4), TASK).look()     # the told pose is 0.4 degrees off in tilt: the counter appears 3-4 mm off at the edge
    assert st is not None and rec["corrections"][0]["plane"] is not None


def test_an_object_outside_the_region_is_an_obstacle_not_a_task_object():
    extra = ("box", (0.17, 0.10), (0.015, 0.015, 0.0145), 0.0)          # behind the task's region
    vo = O.RobustObserver(FakeCamera(SCENE + [extra]), TASK)
    st, rec = vo.look()
    assert st is not None and _near(st, SCENE) and rec["outside_the_region"] == 1
    assert len(vo.obstacles) == 1 and np.hypot(vo.obstacles[0][0] - 0.17, vo.obstacles[0][1] - 0.10) < 0.003 and 0.015 < vo.obstacles[0][2] < 0.03
    st, rec = vo.look(need=(0,))                                        # later looks keep it apart
    assert st is not None and _near(st, SCENE) and rec["obstacles"] == 1


def test_unresolved_correspondence_is_an_explicit_abstention():
    inside = ("box", (0.02, 0.0), (0.015, 0.015, 0.0145), 0.0)          # a fourth object INSIDE the region: four candidates for three objects
    vo = O.RobustObserver(FakeCamera(SCENE + [inside]), TASK)
    st, rec = vo.look()
    assert st is None and rec["abstain"] and "4 clusters" in rec["why_abstain"]
    st, rec = vo.look()                                                 # and it stays abstained: nothing later can be attributed
    assert st is None and rec["why_abstain"]
    twins = [SCENE[0], ("box", (0.08, 0.05), (0.0170, 0.0170, 0.0175), 0.3), ("box", (-0.04, 0.12), (0.0174, 0.0174, 0.0175), -0.5)]
    st, rec = O.RobustObserver(FakeCamera(twins), TASK).look()
    assert st is None and "too close in size" in rec["why_abstain"]


def test_obstacles_enter_the_planners_clearance_only():
    m = types.SimpleNamespace(rad=[0.02, 0.02], clear=lambda i, c, u, st: True, body_clear=lambda i, xy, st: True)
    c = W._Clear(m, [(0.10, 0.0, 0.02)])
    u = np.array([1.0, 0.0])
    assert not c.clear(0, (0.06, 0.0), u, ()) and c.clear(0, (0.06, 0.10), u, ())     # the open hand would reach the obstacle; far enough to the side it would not
    assert not c.body_clear(0, (0.07, 0.0), ()) and c.body_clear(0, (0.0, 0.0), ())
    c.obstacles = []
    assert c.clear(0, (0.06, 0.0), u, ())


def test_usable_share_counts_abstention_against_the_observer():
    ok = {"error": [{"estimated": True, "xy_m": 0.001}] * 3}
    off = {"error": [{"estimated": True, "xy_m": 0.001}, {"estimated": True, "xy_m": 0.009}, {"estimated": True, "xy_m": 0.001}]}
    none = {"error": [{"estimated": False}] * 3}
    assert S._usable([ok, ok]) == 1.0 and np.isclose(S._usable([ok, off]), 5 / 6)
    assert S._usable([none, ok, ok]) == 0.0                             # no identity at the first look: nothing after it counts
    assert S.outcome({"end": "perception abstain", "moves": []}).endswith("(first look)") and S.outcome({"end": "complete", "steps": 751}) == "over the horizon"


def test_budgets_and_the_frozen_protocol():
    assert W.OFFICIAL_HORIZON == 750 and O.FRAMES == 5 and S.PRIMARY == "robust@nominal" and S.BASELINE == "f051@nominal"
    assert P.SETTINGS["clean"] == P.NONE and P.SETTINGS["nominal"]["sigma_1m"] == 0.002
    p = S.OUT / "protocol.json"
    if p.exists():
        frozen = json.loads(p.read_text())
        assert frozen["gates"] == json.loads(json.dumps(S.GATES)) and frozen["perturbations"]["levels"]["nominal"] == S.MIX["nominal"] and frozen["perturbations"]["levels"]["severe"] == S.MIX["severe"]
        assert frozen["phase_1"] == S.PHASE_1 and frozen["phase_2_if_gate_A_passes"] == S.PHASE_2 and frozen["task_sets"] == json.loads(json.dumps(S.SETS))
        assert frozen["robust_observer"]["parameters"]["frames"] == O.FRAMES and frozen["robust_observer"]["parameters"]["size_gap_m"] == O.SIZE_GAP_M
