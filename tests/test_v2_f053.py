"""V2-F053: calibration corrections, clearance margins and the overview look (no simulator)."""
import importlib.util
import json
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f052_observer as O  # noqa: E402
import v2_f053_observer as C  # noqa: E402
import v2_f053_study as S  # noqa: E402
import v2_f053_worker as W  # noqa: E402

_spec = importlib.util.spec_from_file_location("f052_fixtures", Path(__file__).with_name("test_v2_f052.py"))
T52 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T52)                                           # the synthetic overhead camera and scene of F052's tests
FakeCamera, SCENE, TASK = T52.FakeCamera, T52.SCENE, T52.TASK


def test_registration_is_sub_pixel_and_measures_the_range_error():
    v, u = np.mgrid[0:120, 0:120]
    blob = lambda cv, cu: np.exp(-(((v - cv) / 18.0) ** 2 + ((u - cu) / 18.0) ** 2)) > 0.5     # noqa: E731
    depth = np.full((120, 120), 1.0)
    depth[blob(55.0, 61.5)] = 0.604                                     # the arm in the image, 4 mm further than the model says
    own = np.full((120, 120), np.inf)
    own[blob(50.0, 65.0)] = 0.600                                       # where the told camera pose predicts it
    (dv, du), n, rng = C.register(depth, own)
    assert abs(dv - 5.0) < 0.5 and abs(du + 3.5) < 0.5 and n > 100 and abs(rng - 0.004) < 1e-6
    assert C.register(depth, np.full((120, 120), np.inf)) == ((0.0, 0.0), 0, 0.0)


def test_the_hand_cameras_translation_is_read_off_its_own_fingers():
    f, t = 300.0, (0.003, -0.002)
    own = np.full((200, 200), np.inf)
    own[120:180, 40:70], own[120:180, 130:160] = 0.05, 0.08             # two fingers at 5 and 8 cm
    depth = np.full((200, 200), 0.25)
    rv, ru = np.nonzero(np.isfinite(own))
    z = own[rv, ru]
    uu, vv = np.round(ru + f * t[0] / z).astype(int), np.round(rv - f * t[1] / z).astype(int)     # where a camera displaced by t sees them
    depth[vv, uu] = z
    (tx, ty), n = C.near_translation(depth, own, f)
    assert abs(tx - t[0]) < 0.0006 and abs(ty - t[1]) < 0.0006
    assert C.near_translation(np.where(np.isfinite(own), own, 0.25), own, f)[0] == (0.0, 0.0)     # nothing to correct: none applied


def test_the_f052_wrapper_leaves_f052s_estimates_unchanged():
    a = O.RobustObserver(FakeCamera(SCENE, sigma=0.001), TASK).look()[0]
    vo = C.F052Observer(FakeCamera(SCENE, sigma=0.001), TASK)
    b = vo.look()[0]
    assert a == b and vo.last_views is not None


def test_the_calibrated_observer_reads_only_the_camera():
    """Leak check: the camera stand-in has frames, the robot's own depth image and a told pose; anything else raises."""
    vo = C.CalibratedObserver(FakeCamera(SCENE), TASK)
    st, rec = vo.look()
    assert st is not None and T52._near(st, SCENE) and "near_translation_m" in rec["corrections"][0]
    st2, rec2 = vo.look(need=(1,))
    assert st2 is not None and [o["status"] for o in rec2["objects"]] == ["accepted"] * 3
    moved = [("ball", (0.01, -0.10), 0.024)] + SCENE[1:]
    c = C.CalibratedObserver(FakeCamera(moved), TASK).look()[0]
    assert abs(c[0][0] - st[0][0] - 0.01) < 0.002                       # the estimate follows the frames


def test_the_overview_takes_the_hand_cameras_estimates_for_what_it_shows_whole():
    cam = FakeCamera(SCENE)
    vo = C.F052Observer(cam, TASK)
    vo.look()
    cam.depth = T52.render([("ball", (0.004, -0.10), 0.024)] + SCENE[1:])     # the ball is 4 mm from where it was estimated
    st, rec = vo.overview()
    assert rec["overview"] and [o["status"] for o in rec["objects"]] == ["accepted"] * 3 and abs(st[0][0] - 0.004) < 0.002
    cam.depth = T52.render(SCENE[1:])                                   # the ball is not in the overview: its estimate stands
    st2, rec2 = vo.overview()
    assert rec2["objects"][0]["status"] == "not in the overview" and st2[0] == st[0]


def _model(rad=(0.02, 0.02)):
    return types.SimpleNamespace(n=len(rad), rad=list(rad), margin_m=0.0)


def test_the_margin_is_f048s_clearance_test_as_a_number():
    m, u = _model(), np.array([1.0, 0.0])
    r = np.random.default_rng(0)
    for _ in range(300):
        st = ((0.0, 0.0, 0.0, 0), (float(r.uniform(-0.15, 0.15)), float(r.uniform(-0.15, 0.15)), 0.0, 0))
        assert (W.margin(m, [], 0, st[0], u, st) >= 0) == W.G.UModel.clear(m, 0, st[0], u, st)
    st = ((0.0, 0.0, 0.0, 0), (0.0, 0.2, 0.0, 0))
    assert W.margin(m, [(0.045, 0.0, 0.02)], 0, st[0], u, st) < 0 < W.margin(m, [], 0, st[0], u, st)     # an obstacle counts like an object


def test_conservative_clearance_only_ever_refuses_more():
    m = _model()
    m.sim = types.SimpleNamespace(close_hand=np.array([1.0, 0.0, 0.0]))
    m.cands, m._hand, m.margin = [[{"id": "a"}], []], (lambda i, src, c: (None, np.eye(3))), (lambda i, src, tgt, c: 1.0)
    st = ((0.0, 0.0, 0.0, 0), (0.0, 0.0535, 0.0, 0))                    # the neighbour leaves 3.5 mm at the grasp
    cid, best, axes = W.choose(m, [], 0, st, (0.2, 0.0, 0.0))
    assert cid == "a" and abs(best - 0.0035) < 1e-9 and axes is not None
    assert W.choose(m, [], 0, st, (0.2, 0.0, 0.0), widen=0.004)[0] is None and W.choose(m, [], 0, st, (0.2, 0.0, 0.0), widen=0.003)[0] == "a"
    assert W.choose(m, [], 0, st, (0.05, 0.0, 0.0))[0] is None          # under the minimum carry distance: refused whatever the clearance


def test_budgets_and_the_frozen_protocol():
    assert W.OFFICIAL_HORIZON == 750 and W.MAX_OVERVIEWS == 2 and W.OVERVIEW_MAX_STEPS == 40 and S.PRIMARY == "combined"
    assert W.M.FINGER_REACH_M == 0.058 and W.M.HAND_HALF_M == 0.030 and W.M.BODY_GAP_M == 0.010     # the clearance constants are F046's
    assert set(W.VARIANTS) == {"f052", "calib", "margin", "reobs", "combined"} and W.VARIANTS["reobs"][0] == "f052" and W.VARIANTS["combined"] == ("calib", "reobs")
    p = S.OUT / "protocol.json"
    if p.exists():
        frozen = json.loads(p.read_text())
        assert frozen["gates"] == json.loads(json.dumps(S.GATES)) and frozen["phase_1"] == S.PHASE_1 and frozen["phase_2"] == S.PHASE_2 and frozen["tasks"] == S.NEW
        assert frozen["parameters"]["u_m"] == [W.U_MIN_M, W.U_DEFAULT_M, W.U_MAX_M] and frozen["parameters"]["overview"]["height_m"] == W.OVERVIEW_HEIGHT_M
