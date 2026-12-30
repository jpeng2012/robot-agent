"""V2-F051: the nonprivileged visual estimator (geometry only) and the observation boundary (no simulator)."""
import json
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f051_study as S  # noqa: E402
import v2_f051_vision as V  # noqa: E402
import v2_f051_worker as W  # noqa: E402

TZ = W.TABLE_Z
PX = 0.002


def _box(c, half, yaw, step=PX):
    """Surface points of an upright box (top face and the four sides), as a camera above and around it would give."""
    hx, hy, hz = half
    a, b = np.arange(-hx, hx + 1e-9, step), np.arange(-hy, hy + 1e-9, step)
    z = np.arange(0.008, 2 * hz, step)
    top = np.array([[x, y, 2 * hz] for x in a for y in b])
    sides = np.array([[x, s * hy, h] for x in a for s in (-1, 1) for h in z] + [[s * hx, y, h] for y in b for s in (-1, 1) for h in z])
    P = np.concatenate([top, sides])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return np.c_[P[:, :2] @ R.T + np.asarray(c), P[:, 2] + TZ]


def _ball(c, r, half_only=False, step=PX):
    """Surface points of a ball resting on the counter; `half_only`: the half facing +x (what side cameras see)."""
    P = []
    for z in np.arange(0.008, 2 * r, step):
        rr = np.sqrt(max(r * r - (z - r) ** 2, 0.0))
        for t in np.arange(0, 2 * np.pi, step / max(rr, step)):
            if not half_only or np.cos(t) > 0:
                P.append([c[0] + rr * np.cos(t), c[1] + rr * np.sin(t), TZ + z])
    return np.array(P)


def _view(*clouds):
    P = np.concatenate(clouds)
    return [(P, np.full((len(P), 2), 100), np.full(len(P), PX), (480, 480))]


SCENE = [("ball", (0.00, -0.10), 0.024), ("box", (0.08, 0.05), (0.017, 0.017, 0.0175), 0.3), ("box", (-0.04, 0.12), (0.024, 0.0245, 0.020), -0.5)]


def _scene(shift=(0.0, 0.0), ball_half=False):
    out = []
    for s in SCENE:
        c = (s[1][0] + shift[0], s[1][1] + shift[1])
        out.append(_ball(c, s[2], ball_half) if s[0] == "ball" else _box(c, s[2], s[3]))
    return _view(*out)


class FakeSim:
    """Images only. Every accessor of simulator state raises: the visual observer must not call any of them."""

    def __init__(self, views):
        self._views = views

    def views(self):
        return self._views

    def __getattr__(self, name):
        raise AssertionError(f"the visual observer read sim.{name}")


TASK = {"objects": ["cookie_dough", "ice_cube_m", "ice_cube_l"], "yaw": [0.2, 0.3, -0.5], "dest": [{"yaw": 0.1, "xy": [0, 0]}, {"yaw": -0.2, "xy": [0, 0]}, {"yaw": 0.0, "xy": [0, 0]}]}


def test_a_box_and_a_ball_are_located_sized_and_told_apart():
    dets, _ = V.detect(_scene(), TZ, W.AREA)
    assert len(dets) == 3
    ident = V.identify(dets, [W.META[o] for o in TASK["objects"]])
    for i, s in enumerate(SCENE):
        x, y, yaw, hx, hy, hz = V.pose(dets[ident[i]], W.META[TASK["objects"][i]][0])
        assert np.hypot(x - s[1][0], y - s[1][1]) < 0.0015, (i, x, y)
        if s[0] == "ball":
            assert yaw is None and abs(hx - s[2]) < 0.002 and abs(hz - s[2]) < 0.0025     # the synthetic ball is sampled every 2 mm in height
        else:
            assert abs((yaw - s[3] + np.pi / 4) % (np.pi / 2) - np.pi / 4) < np.radians(2.0)
            assert abs(max(hx, hy) - max(s[2][:2])) < 0.002 and abs(hz - s[2][2]) < 0.0015


def test_a_ball_seen_from_one_side_is_still_centred():
    """The hull of a half-seen ball is half a disc; the circle through its side points at mid height is not fooled."""
    d = V.describe(_ball((0.0, 0.0), 0.024, half_only=True), np.full(10000, PX)[:len(_ball((0.0, 0.0), 0.024, half_only=True))], TZ)
    assert np.hypot(*d["ring_centre"]) < 0.001 and abs(d["ring_radius"] - 0.024) < 0.001
    assert abs(d["rect_centre"][0]) > 0.004                             # what the hull alone would have given


def test_flying_pixels_are_dropped_and_surfaces_kept():
    d = np.full((9, 9), 1.0)
    d[:, 5:] = 0.5                                                      # a near surface beside a far one
    d[4, 4] = 0.75                                                      # a blended silhouette pixel
    f = V.flying(d)
    assert f[4, 4] and f.sum() == 1


def test_backprojection_puts_the_image_centre_on_the_optical_axis():
    d = np.full((5, 5), 2.0)
    P, px, pw = V.backproject(d, 60.0, [1.0, 2.0, 3.0], np.eye(3))
    c = P[(px[:, 0] == 2) & (px[:, 1] == 2)][0]
    assert np.allclose(c, [1.0, 2.0, 1.0]) and np.isclose(pw[0], 2.0 / (2.5 / np.tan(np.radians(30))))


def test_objects_standing_together_are_divided_at_a_re_observation():
    a, b = _box((0.0, 0.0), (0.017, 0.017, 0.0175), 0.0), _box((0.040, 0.0), (0.017, 0.017, 0.0175), 0.0)     # 6 mm apart: one cluster
    dets, scene = V.detect(_view(a, b), TZ, W.AREA)
    assert len(dets) == 0 and len(scene["large"]) == 1
    parts = V.split(scene, [(0.0, 0.0), (0.040, 0.0)], range(2), W.MATCH_MAX_M)
    assert set(parts) == {0, 1} and abs(parts[1]["rect_centre"][0] - 0.040) < 0.002 and parts[0]["split"]


def test_the_visual_observer_never_reads_the_simulator_state():
    """Leak check: the observer is given a simulator whose every state accessor raises; only views() answers."""
    vo = W.VisualObserver(FakeSim(_scene()), TASK, checked=True)
    st, rec = vo.look()
    assert st is not None and rec["identified"] and vo.geometry is not None
    for i, s in enumerate(SCENE):
        assert np.hypot(st[i][0] - s[1][0], st[i][1] - s[1][1]) < 0.0015
    st2, rec2 = vo.look(need=(1,))
    assert st2 is not None and [o["status"] for o in rec2["objects"]] == ["accepted"] * 3


def test_its_output_follows_the_images_not_the_scene():
    """The same images give the same estimate whatever the scene is; shifted images shift it (negative control)."""
    a = W.VisualObserver(FakeSim(_scene()), TASK).look()[0]
    b = W.VisualObserver(FakeSim(_scene()), TASK).look()[0]
    c = W.VisualObserver(FakeSim(_scene(shift=(0.01, 0.0))), TASK).look()[0]
    assert a == b and all(abs(c[i][0] - a[i][0] - 0.01) < 0.001 for i in range(3))


def test_a_round_object_takes_its_yaw_from_the_task_not_from_an_observation():
    vo = W.VisualObserver(FakeSim(_scene()), TASK)
    st, _ = vo.look()
    assert np.isclose(st[0][2], TASK["yaw"][0])                         # the yaw goal minus the commanded rotation
    vo.note_move(0, (0.05, 0.0, 0.9))
    assert np.isclose(vo.yaw[0], 0.9) and vo.moved[0]
    assert abs((st[1][2] - 0.3 + np.pi / 4) % (np.pi / 2) - np.pi / 4) < np.radians(2.0)     # a box's yaw is measured, on the branch nearest its goal


def test_checked_statuses_held_predicted_and_abstain():
    sim = FakeSim(_scene())
    vo = W.VisualObserver(sim, TASK, checked=True)
    vo.look()
    sim._views = _view(*[_ball(SCENE[0][1], 0.024), _box(SCENE[2][1], SCENE[2][2], SCENE[2][3])])     # the medium cube is out of sight
    st, rec = vo.look(need=(0,))
    assert st is not None and rec["objects"][1]["status"] == "held" and np.hypot(st[1][0] - 0.08, st[1][1] - 0.05) < 0.0015     # not moved by the robot: its last accepted estimate stands
    vo.note_move(1, (0.02, 0.02, 0.1))                                  # the robot has carried it since: only the target is known
    st, rec = vo.look(need=(0,))
    assert st is not None and rec["objects"][1]["status"] == "predicted" and not rec["abstain"]
    st, rec = vo.look(need=(1,))                                        # the next move must grasp it: abstain
    assert st is None and rec["abstain"]
    un = W.VisualObserver(sim, TASK, checked=False)                     # a first look without the task's objects has nothing to stand on
    assert un.look()[0] is None


def test_checked_rejects_a_partial_view_that_unchecked_uses():
    sim = FakeSim(_scene())
    ch, un = W.VisualObserver(sim, TASK, checked=True), W.VisualObserver(sim, TASK, checked=False)
    ch.look(), un.look()
    c, half, yaw = SCENE[2][1], SCENE[2][2], SCENE[2][3]
    whole = _box(c, half, yaw)
    part = whole[(whole[:, :2] - np.asarray(c)) @ np.array([np.cos(yaw), np.sin(yaw)]) > 0.0]     # half of the large cube hidden
    sim._views = _view(_ball(SCENE[0][1], 0.024), _box(SCENE[1][1], SCENE[1][2], SCENE[1][3]), part)
    sc, rc = ch.look(need=(0,))
    su, ru = un.look(need=(0,))
    assert rc["objects"][2]["status"] == "held" and "footprint" in rc["objects"][2]["why"]
    assert np.hypot(sc[2][0] - c[0], sc[2][1] - c[1]) < 0.0015 and np.hypot(su[2][0] - c[0], su[2][1] - c[1]) > 0.008


def test_estimated_geometry_replaces_the_simulators_in_requests_only():
    fake = types.SimpleNamespace(geometry=None, half={"ice_cube_m": np.array([0.5, 0.5, 0.5])}, obj="ice_cube_m")
    W.VisSim.set_geometry(fake, {"ice_cube_m": {"half": [0.017, 0.016, 0.018], "rest_z": TZ + 0.018}, "cookie_dough": {"half": [0.024, 0.024, 0.024], "rest_z": TZ + 0.024}})
    assert W.VisSim.key(fake) == "f051:ice_cube_m" and np.isclose(W.VisSim.radius(fake, "ice_cube_m"), np.hypot(0.017, 0.016)) and np.isclose(W.VisSim.radius(fake, "cookie_dough"), 0.024)
    assert W.B.OBJECTS["f051:cookie_dough"]["shape"] == "cylinder" and W.B.OBJECTS["f051:ice_cube_m"]["half"] == [0.017, 0.016, 0.018]
    assert fake.half["ice_cube_m"][0] == 0.5                            # the simulator's sizes are untouched (harness, privileged reference)
    assert set(W.NONPRIVILEGED) == {"visual", "visual_checked"} and "reobs_scene" not in W.NONPRIVILEGED and "oracle" not in W.NONPRIVILEGED


def test_cylinder_mechanisms_and_episode_outcomes():
    b = {"final_xy_err_m": 0.004, "final_yaw_err_rad": np.radians(17), "upright": True, "reason": "4 placement alignment error", "stop": None}
    assert S.mechanism({"skill_b": b}).startswith("yaw only")
    assert S.mechanism({"skill_b": {**b, "final_xy_err_m": 0.03}}) == "position off by more than 2 cm"
    assert S.mechanism({"skill_b": {**b, "upright": False}}) == "not upright after release" and S.mechanism({}) == "no stable grasp"
    assert S.outcome({"end": "complete", "steps": 760}) == "over the horizon" and S.outcome({"end": "perception abstain"}) == "perception abstain"
    assert S.outcome({"end": S.REFUSED, "refusals": [{"harness_move_check_on_truth": "a0"}]}).startswith("false refusal")
    assert S.outcome({"end": S.REFUSED, "refusals": [{"harness_move_check_on_truth": None}]}).startswith("genuine refusal")


def test_budgets_and_the_frozen_protocol():
    assert W.OFFICIAL_HORIZON == 750 and W.MAX_MOVES == 4 and S.PRIMARY == "visual_checked" and S.LEVEL == "L3"
    p = S.OUT / "protocol.json"
    if p.exists():
        frozen = json.loads(p.read_text())
        assert frozen["gates"] == json.loads(json.dumps(S.GATES)) and frozen["composition"] == json.loads(json.dumps(S.COMPOSE))
        assert frozen["estimator"]["checks"] == {"min_quality_points": W.MIN_QUALITY_POINTS, "size_tol_m": W.SIZE_TOL_M, "height_tol_m": W.HEIGHT_TOL_M, "still_tol_m": W.STILL_TOL_M}
        assert frozen["estimator"]["parameters"]["flying_jump_m"] == V.FLYING_JUMP_M and frozen["estimator"]["parameters"]["match_max_m"] == W.MATCH_MAX_M
    assert Path(S.OUT / "cylinder.json").exists()
