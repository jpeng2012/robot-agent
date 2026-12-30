"""V2-F061: the footprint size handed to the planner is corrected for the displacement between cameras, and nothing
else of F057 changes. The size estimate is tested on synthetic point clouds; the observer and the worker are tested
for what they do and do not override. (No simulator.)"""
import inspect
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f051_vision as V  # noqa: E402
import v2_f057_observer as X57  # noqa: E402
import v2_f061_observer as O  # noqa: E402
import v2_f061_study as S  # noqa: E402
import v2_f061_vision as X  # noqa: E402
import v2_f061_worker as W  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HALF, TOP, PX = (0.024, 0.017), 0.035, 0.001


def cloud(shifts, parts=None, n=1500, seed=0, yaw=0.3):
    """Points on the top face of a box of half sides HALF, seen by len(shifts) cameras; camera k's points are displaced
    by shifts[k] and cover the part parts[k] = (lo, hi) of the long side (fractions; default the whole side)."""
    r = np.random.default_rng(seed)
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    P, C = [], []
    for k, s in enumerate(shifts):
        lo, hi = (parts or [(0, 1)] * len(shifts))[k]
        q = np.c_[r.uniform(-HALF[0] + 2 * HALF[0] * lo, -HALF[0] + 2 * HALF[0] * hi, n), r.uniform(-HALF[1], HALF[1], n)]
        for a in (-1, 1):                                               # the corners of the visible part, so that the extents are exact
            for b in (-1, 1):
                q = np.r_[q, [[(-HALF[0] + 2 * HALF[0] * (lo if a < 0 else hi)), b * HALF[1]]]]
        P.append(np.c_[q @ R.T + np.asarray(s), np.full(len(q), TOP)])
        C.append(np.full(len(q), k))
    P, C = np.concatenate(P), np.concatenate(C)
    return P, C, np.full(len(P), PX), yaw


def test_union_is_f051s_rectangle_and_the_order_is_kept():
    for seed, shifts in enumerate([[(0, 0)], [(0, 0), (0.003, -0.002)], [(0.001, 0), (0, 0.002), (-0.002, 0.001)]]):
        P, C, Wd, yaw = cloud(shifts, seed=seed)
        d = V.describe(P, Wd, 0.0)
        e = X.extent(P, C, Wd, d["rect_yaw"])
        assert np.allclose(e["union"], d["rect_half"], atol=1e-6)        # the sides are measured along rect_yaw: F051's value to a micrometre
        for a, b, c in zip(e["largest_camera"], e["registered"], e["union"]):
            assert a - 1e-12 <= b <= c + 1e-12                          # never below the largest single camera, never above the union


def test_a_displacement_between_cameras_that_see_the_whole_side_is_removed():
    P, C, Wd, yaw = cloud([(0, 0), (0.004, 0.003), (-0.002, 0.001)])
    e = X.extent(P, C, Wd, yaw)
    true = [HALF[0] + PX / 2, HALF[1] + PX / 2]
    assert max(e["union"][0] - true[0], e["union"][1] - true[1]) > 0.0015      # F051's size is too large by the displacement
    assert np.allclose(e["registered"], true, atol=1e-6)
    assert np.allclose(e["largest_camera"], true, atol=1e-6)


def test_without_two_cameras_on_the_full_side_the_union_stands():
    P, C, Wd, yaw = cloud([(0, 0)])                                      # one camera: nothing to measure a displacement with
    e = X.extent(P, C, Wd, yaw)
    assert np.allclose(e["registered"], e["union"])
    P, C, Wd, yaw = cloud([(0, 0), (0, 0)], parts=[(0, 0.6), (0.4, 1)])  # two cameras, each sees a part of the long side: the union is the object
    e = X.extent(P, C, Wd, yaw)
    assert abs(e["registered"][0] - e["union"][0]) < 1e-9 and e["largest_camera"][0] < e["union"][0] - 0.005
    import v2_f051_worker as W51
    assert X.MAX_HALF_CORRECTION_M == W51.SIZE_TOL_M
    along = lambda d: (d * np.cos(0.3), d * np.sin(0.3))                 # noqa: E731  (a displacement along the long side)
    P, C, Wd, yaw = cloud([(0, 0), along(0.0079)])                       # the largest displacement that is removed: 4 mm per half side
    e = X.extent(P, C, Wd, yaw)
    assert e["union"][0] - e["registered"][0] == pytest.approx(0.00395, abs=1e-6)
    P, C, Wd, yaw = cloud([(0, 0), along(0.0081)])                       # more than that is not taken for a displacement
    e = X.extent(P, C, Wd, yaw)
    assert e["registered"][0] == pytest.approx(e["union"][0])
    P, C, Wd, yaw = cloud([(0, 0), (0.004, 0)], n=1500)                  # a camera with too few points does not count
    few = np.r_[np.nonzero(C == 0)[0], np.nonzero(C == 1)[0][:X.MIN_CAMERA_POINTS - 1]]
    e = X.extent(P[few], C[few], Wd[few], yaw)
    assert np.allclose(e["registered"], e["union"])


def test_no_constant_is_subtracted_and_no_truth_is_read():
    P, C, Wd, yaw = cloud([(0, 0), (0, 0), (0, 0)])                      # cameras that agree: the size is F051's, whatever the noise level is called
    e = X.extent(P, C, Wd, yaw)
    assert np.allclose(e["registered"], e["union"], atol=1e-9)
    for mod in (X, O):
        src = inspect.getsource(mod)
        for word in ("true_pose", "sim.half", ".half[", "truth", "ogeoms", "0.00195", "1.95"):
            assert word not in src, (mod.__name__, word)
    assert set(inspect.signature(X.extent).parameters) == {"P", "C", "W", "yaw", "tol_px"}


def _views(seed=3):
    r = np.random.default_rng(seed)
    out = []
    for k, s in enumerate([(0, 0), (0.003, 0.001)]):
        pts = []
        for cx, cy in ((0.0, 0.0), (0.12, 0.05)):
            q = np.c_[r.uniform(-0.02, 0.02, 900) + cx + s[0], r.uniform(-0.015, 0.015, 900) + cy + s[1], np.full(900, 0.03)]
            pts.append(q)
        P = np.concatenate(pts)
        out.append((P, np.c_[r.integers(10, 200, len(P)), r.integers(10, 200, len(P))], np.full(len(P), PX), (240, 320)))
    return out


def test_detect_is_f051s_detect_with_the_size_added():
    views, area = _views(), [[-0.2, 0.3], [-0.2, 0.3]]
    a, sa = V.detect(views, 0.0, area)
    b, sb = X.detect(views, 0.0, area)
    assert len(a) == len(b) == 2 and set(sa) == set(sb)
    for x, y in zip(a, b):
        assert {k: v for k, v in y.items() if k not in ("size_half", "size_parts")} == x
        assert y["size_half"] == y["size_parts"]["registered"] and all(p <= q + 1e-12 for p, q in zip(y["size_half"], x["rect_half"]))
    cut = [(P, np.zeros_like(px), pw, shape) for P, px, pw, shape in views]     # every pixel on the image border: partially seen
    for y in X.detect(cut, 0.0, area)[0]:
        assert y["size_half"] == [float(v) for v in y["rect_half"]]      # a cluster cut by an image keeps F051's size


def test_the_observer_overrides_only_the_size():
    own = {k for k, v in vars(O.Sized).items() if not k.startswith("__")}
    assert own == {"seen_geometry", "correct", "_detect", "_first", "_quality", "_obstacle"}
    assert O.Sized.__mro__[1] is X57.Corrected
    assert not ({"look", "note_move", "_associate", "_why", "_state", "_signature", "retry"} & own)
    assert O.SizedOff._obstacle is X57.Corrected._obstacle and O.SizedOff.correct is False

    class Fake(O.Sized):
        def __init__(self):
            self.meta, self.geometry, self.objs = [("round", 0), ("box", 0)], None, ["cookie_dough", "ice_cube_m"]
    base = {"cookie_dough": {"half": [0.024, 0.024, 0.02], "rest_z": 0.93}, "ice_cube_m": {"half": [0.020, 0.019, 0.017], "rest_z": 0.927}}
    rec = {"objects": [{"cluster": {"size_half": [9, 9]}}, {"cluster": {"size_half": [0.018, 0.0175]}}]}

    def first(self, dets, r):                                           # stands for F057's first look: it fixes the geometry
        self.geometry = json.loads(json.dumps(base))
        return True
    orig = X57.Corrected._first
    X57.Corrected._first = first
    try:
        vo = Fake()
        assert vo._first([], rec)
        off = O.SizedOff.__new__(O.SizedOff)
        off.meta, off.geometry, off.objs = vo.meta, None, vo.objs
        assert off._first([], rec) and off.geometry == base and off.seen_geometry == base
    finally:
        X57.Corrected._first = orig
    assert vo.seen_geometry == base                                      # what later looks are compared with: F057's
    assert vo.geometry["cookie_dough"] == base["cookie_dough"]           # a round object: unchanged
    assert vo.geometry["ice_cube_m"] == {"half": [0.018, 0.0175, 0.017], "rest_z": 0.927}     # the box: new sides, the height and resting height unchanged
    seen = []
    X57.Corrected._quality, q0 = (lambda self, i, d: seen.append(self.geometry) or []), X57.Corrected._quality
    try:
        vo._quality(1, {})
    finally:
        X57.Corrected._quality = q0
    assert seen == [base] and vo.geometry["ice_cube_m"]["half"][0] == 0.018     # the quality check sees F057's sizes; the planner's stay
    assert O.Sized._obstacle({"rect_centre": [0.1, 0.2], "rect_half": [0.03, 0.04], "size_half": [0.006, 0.008]}) == (0.1, 0.2, pytest.approx(0.01))
    assert O.Sized._obstacle({"rect_centre": [0.1, 0.2], "rect_half": [0.03, 0.04]}) == (0.1, 0.2, pytest.approx(0.05))     # a cluster without the new size (a split part) keeps F051's


def test_the_episode_is_f057s_and_the_patches_are_removed():
    import v2_f057_worker as W57
    src = inspect.getsource(W.run)
    assert 'W57.run(sim, t, f"fixed@{level}", ctl_a, ctl_b, switch)' in src and "replan" not in src and "W59" not in inspect.getsource(W)
    make0, calls = W57.make_observer, []
    run0, W57.run = W57.run, lambda sim, t, cond, a, b, sw=None: calls.append((cond, W57.make_observer is not make0)) or {"condition": cond, "looks": {cond: [1]}, "frames": {cond: 2}}
    try:
        r = W.run(None, {}, "sized@nominal", None, None, measure=False)
        f = W.run(None, {}, "fixed@clean", None, None, measure=False)
    finally:
        W57.run = run0
    assert calls == [("fixed@nominal", True), ("fixed@clean", True)] and W57.make_observer is make0
    assert r == {"condition": "sized@nominal", "looks": {"sized@nominal": [1]}, "frames": {"sized@nominal": 2}} and f["condition"] == "fixed@clean" and list(f["looks"]) == ["fixed@clean"]


def test_the_measurements_are_read_only_and_removed():
    G, H = W.G, W.W60.H

    class Sim:
        def step(self, a):
            self.n = getattr(self, "n", 0) + 1
    sim, option0, move0 = Sim(), G.UModel.option, H.move
    m = W.Measure(sim, {})
    with m.installed():
        assert G.UModel.option is not option0 and H.move is not move0
        sim.step(None)                                                  # outside a move nothing is measured
    assert G.UModel.option is option0 and H.move is move0 and "step" not in vars(sim) and sim.n == 1
    src = inspect.getsource(W.Measure)
    assert "return mv" in src and "mv[\"measured\"] = out" in src and "set_geometry" not in src and "qpos" not in src


def test_gates_and_frozen_protocol():
    g = S.GATES
    assert g["A"]["max_unsupported_estimates"] == g["A"]["max_stale_pose_actions"] == g["A"]["max_wrong_object_moves"] == 0
    assert g["D"]["minimum_gain_points"] == 3.0 and g["C"]["completion_noninferiority_margin_points"] == 4.0
    assert S.CONDS == ["fixed@clean", "sized@clean", "fixed@nominal", "sized@nominal"] and S.BASE == "fixed"
    assert all(v["first"] >= 580000 for v in S.BLOCK.values())
    p = ROOT / "docs/v2_f061/protocol.json"
    if not p.exists():
        pytest.skip("protocol not frozen yet")
    pr = json.loads(p.read_text())
    assert pr["gates"] == json.loads(json.dumps(g)) and pr["run"]["conditions"] == S.CONDS
    for f in ("v2_f061_worker.py", "v2_f061_observer.py", "v2_f061_vision.py", "v2_f057_worker.py", "v2_f057_observer.py"):
        assert pr["implementation_sha256"][f] == S.sha(ROOT / f), f
    assert "F059" in pr["baseline"] and "NOT" in pr["baseline"]


def test_summary_reads_the_size_the_planner_was_given():
    assert {o for o in ("cookie_dough", "ice_cube_s", "ice_cube_m", "ice_cube_l") if W.M.SHAPE[o] == "cylinder"} == set(S.SHAPE)
    look = {"first": True, "returned": True, "objects": [{"cluster": {"rect_half": [0.026, 0.025], "size_half": [0.0245, 0.024]}}, {"cluster": {"rect_half": [0.03, 0.03]}}],
            "error": [{"object": "ice_cube_l", "half_error_m": [0.0005, 0.0]}, {"object": "cookie_dough", "half_error_m": [-0.0004, -0.0004, 0.0]}]}
    new = S._radius_errors({"looks": {"sized@nominal": [look]}}, "sized@nominal")
    assert new[0][:2] == ("ice_cube_l", "box") and new[0][2] == pytest.approx(np.hypot(0.0245, 0.024) - np.hypot(0.024, 0.024)) and new[1] == ("cookie_dough", "round", pytest.approx(-0.0004))
    old = S._radius_errors({"looks": {"fixed@nominal": [look]}}, "fixed@nominal")
    assert old[0][2] == pytest.approx(np.hypot(0.026, 0.025) - np.hypot(0.0255, 0.025))


def test_bootstrap_helpers():
    d = S._boot(np.array([1, 0, 0, 1, 0, 0, 0, 0.0]))
    assert d["estimate"] == 25.0 and d["ci95"][0] <= 25.0 <= d["ci95"][1] and d["tasks"] == 8
    x = S._diff([(1, 4), (0, 4)], [(0, 4), (0, 4)])
    assert x["difference"] == 12.5 and x["events"] == {"sized": 1, "fixed": 0} and x["denominator"] == {"sized": 8, "fixed": 8}
    assert S._unclear({"measured": {"true_scene": {"planner_accepts_the_move": True, "clearance_m": -0.002}}}) and not S._unclear({"measured": {"true_scene": {"planner_accepts_the_move": True, "clearance_m": -0.0005}}})
    assert S._unclear({"measured": {"true_scene": {"planner_accepts_the_move": False, "clearance_m": 0.01}}})
    assert S._near({"measured": {"clearance": {"robot_to_other_objects_m": 0.0015, "moved_object_to_other_objects_m": 0.05}}}) and not S._near({"measured": {"clearance": {"robot_to_other_objects_m": 0.0025, "moved_object_to_other_objects_m": 0.05}}})
