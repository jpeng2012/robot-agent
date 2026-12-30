"""V2-F055: colour features, identity assignment and tracking on a synthetic overhead RGB-D camera (no simulator)."""
import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f052_observer as O  # noqa: E402
import v2_f055_observer as C  # noqa: E402
import v2_f055_vision as F  # noqa: E402

_spec = importlib.util.spec_from_file_location("f052_fixtures", Path(__file__).with_name("test_v2_f052.py"))
T52 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T52)                                           # the synthetic overhead camera of F052's tests
WHITE = np.array([0.80, 0.78, 0.74])                                    # the counter as this camera sees it
ICE_M, ICE_L, COOKIE = ("box", (0.017, 0.017, 0.0175)), ("box", (0.024, 0.0245, 0.020)), ("ball", 0.024)


def rgb_of(name):
    """A colour whose feature, relative to the counter, is the catalogue's for `name`."""
    o1, o2, l2 = F.CATALOGUE[name]
    m = l2 / F.LUMA_WEIGHT
    s = (3 * m + o2) / 1.5
    return np.array([(s + o1) / 2, (s - o1) / 2, s / 2 - o2]) * WHITE


def obj(kind, xy, name, yaw=0.0):
    return (("ball", xy, kind[1]) if kind[0] == "ball" else ("box", xy, kind[1], yaw)), name


class ColourCamera:
    """Depth and colour frames of a scene (a list of (shape, colour name)), and the told pose. Anything else raises."""

    def __init__(self, scene, gain=1.0):
        self.__dict__["scene"], self.__dict__["gain"] = list(scene), gain

    def capture(self, k=1):
        depth = T52.render([s for s, _ in self.scene])
        rgb = np.tile(WHITE, depth.shape + (1,))
        for s, name in self.scene:
            rgb[T52.render([s]) < 0.6 - 1e-9] = rgb_of(name)
        return [{"depth": [depth.copy() for _ in range(k)], "rgb": [np.clip(rgb * self.gain, 0, 1) for _ in range(k)], "own": np.full(depth.shape, np.inf), "fovy": T52.FOVY, "pos": np.array([0.0, 0.0, T52.CAM_Z]),
                 "R": np.eye(3)}]

    def __getattr__(self, name):
        raise AssertionError(f"the observer read camera.{name}")


BASE = [obj(COOKIE, (0.00, -0.10), "cookie_dough"), obj(ICE_M, (0.08, 0.05), "ice_cube_m", 0.3), obj(ICE_L, (-0.04, 0.12), "ice_cube_l", -0.5)]
TASK = T52.TASK


def _on(st, scene, tol=0.004):
    return all(np.hypot(st[i][0] - s[0][1][0], st[i][1] - s[0][1][1]) < tol for i, s in enumerate(scene[:3]))


def test_colour_perturbation_is_reproducible_and_fixed_per_task_and_camera():
    img = np.full((40, 40, 3), 0.5)
    assert np.array_equal(F.perturb_rgb(img, "clean", 7, 1, 0, 0), img)
    a, b, c = F.perturb_rgb(img, "nominal", 7, 1, 0, 0), F.perturb_rgb(img, "nominal", 7, 1, 0, 0), F.perturb_rgb(img, "nominal", 7, 1, 0, 1)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.allclose(a.mean((0, 1)), c.mean((0, 1)), atol=0.004) and 0.015 < (a - a.mean((0, 1))).std() < 0.025     # the same exposure error, new pixel noise
    assert not np.allclose(a.mean((0, 1)), F.perturb_rgb(img, "nominal", 8, 1, 0, 0).mean((0, 1)), atol=0.002)


def test_the_counter_reference_cancels_an_exposure_error():
    feats = []
    for gain in (1.0, 0.9):
        cap = ColourCamera(BASE, gain).capture(1)
        vs, _ = O.views(cap)
        dets, _ = O.V.detect(vs, O.TABLE_Z, O.AREA)
        refs = F.references(vs, [c["rgb"][0] for c in cap], O.TABLE_Z, O.AREA)
        feats.append(sorted(F.appearance(d, vs, [c["rgb"][0] for c in cap], O.TABLE_Z, refs) for d in dets))
    assert np.allclose(feats[0], feats[1], atol=1e-6)
    assert min(F.distance(f, F.CATALOGUE["cookie_dough"]) for f in feats[0]) < 0.01


def test_a_fourth_object_of_another_colour_inside_the_region_is_an_obstacle():
    scene = BASE + [obj(ICE_M, (0.02, 0.02), "sugar_cube")]
    assert O.RobustObserver(ColourCamera(scene), TASK).look()[0] is None      # F052: four clusters for three task objects
    vo = C.RGBDObserver(ColourCamera(scene), TASK)
    st, rec = vo.look()
    assert st is not None and _on(st, scene) and rec["identity"]["by"] == "appearance and shape" and len(vo.obstacles) == 1
    assert np.hypot(vo.obstacles[0][0] - 0.02, vo.obstacles[0][1] - 0.02) < 0.004


def test_identical_objects_need_the_tasks_designation():
    scene = BASE + [obj(ICE_M, (0.02, -0.02), "ice_cube_m")]             # a twin of object 1, to its right (smaller y)
    st, rec = C.RGBDObserver(ColourCamera(scene), TASK).look()
    assert st is None and "look-alike" in rec["why_abstain"]
    st, rec = C.RGBDObserver(ColourCamera(scene), {**TASK, "relations": {"1": "left"}}).look()
    assert st is not None and _on(st, scene) and rec["identity"]["look_alikes"] == [1]
    st, _ = C.RGBDObserver(ColourCamera(scene), {**TASK, "relations": {"1": "right"}}).look()
    assert st is not None and np.hypot(st[1][0] - 0.02, st[1][1] + 0.02) < 0.004     # the task meant the other one
    close = BASE + [obj(ICE_M, (0.02, 0.03), "ice_cube_m")]              # 2 cm to the right: less than the margin of 'left'
    assert C.RGBDObserver(ColourCamera(close), {**TASK, "relations": {"1": "left"}}).look()[0] is None


def test_a_cluster_of_the_wrong_colour_is_not_taken_for_a_task_object():
    scene = [BASE[0], obj(ICE_M, (0.08, 0.05), "ice_cube_s", 0.3), BASE[2]]     # where the medium cube should be stands something of another colour
    st, rec = C.RGBDObserver(ColourCamera(scene), TASK).look()
    assert st is None and rec["identity"]["hypotheses"] == 0


def test_a_displaced_object_is_found_again_and_the_other_observer_holds_a_stale_estimate():
    extra = obj(ICE_M, (0.02, 0.02), "sugar_cube")
    moved = [BASE[0], obj(ICE_M, (0.10, -0.05), "ice_cube_m", 0.3), BASE[2], extra]
    out = {}
    for cls in (C.RGBDObserver, C.TrackingObserver):
        cam = ColourCamera(BASE + [extra])
        vo = cls(cam, TASK)
        assert vo.look()[0] is not None
        cam.scene[:] = moved
        out[cls] = vo.look(need=(1,))
    st, rec = out[C.RGBDObserver]
    assert rec["objects"][1]["status"] == "held" and np.hypot(st[1][0] - 0.08, st[1][1] - 0.05) < 0.004      # F052's later look: where it was
    st, rec = out[C.TrackingObserver]
    assert rec["objects"][1]["status"] == "reacquired" and rec["reobserved"] and np.hypot(st[1][0] - 0.10, st[1][1] + 0.05) < 0.004


def test_of_two_identical_objects_the_one_that_moved_is_identified_and_two_that_moved_are_not():
    twin = obj(ICE_M, (0.02, -0.02), "ice_cube_m")
    task = {**TASK, "relations": {"1": "left"}}
    cam = ColourCamera(BASE + [twin])
    vo = C.TrackingObserver(cam, task)
    assert vo.look()[0] is not None
    cam.scene[:] = [BASE[0], obj(ICE_M, (0.10, -0.05), "ice_cube_m", 0.3), BASE[2], twin]     # the task's cube moved; its twin stayed
    st, rec = vo.look(need=(1,))
    assert rec["objects"][1]["status"] == "reacquired" and np.hypot(st[1][0] - 0.10, st[1][1] + 0.05) < 0.004
    cam = ColourCamera(BASE + [twin])
    vo = C.TrackingObserver(cam, task)
    assert vo.look()[0] is not None
    cam.scene[:] = [BASE[0], obj(ICE_M, (0.10, -0.05), "ice_cube_m", 0.3), BASE[2], obj(ICE_M, (-0.03, -0.01), "ice_cube_m")]     # both moved
    st, rec = vo.look(need=(0,))
    assert st is None and rec["objects"][1]["status"] == "ambiguous" and "identity" in rec["why_abstain"]


def test_the_tracker_follows_a_displaced_obstacle_and_keeps_an_unseen_one():
    extra = obj(ICE_M, (0.02, 0.02), "sugar_cube")
    cam = ColourCamera(BASE + [extra])
    vo = C.TrackingObserver(cam, TASK)
    vo.look()
    cam.scene[:] = BASE + [obj(ICE_M, (0.09, -0.06), "sugar_cube")]
    st, rec = vo.look()
    assert st is not None and len(vo.obstacles) == 1 and np.hypot(vo.obstacles[0][0] - 0.09, vo.obstacles[0][1] + 0.06) < 0.004
    cam.scene[:] = BASE                                                 # the obstacle is not in view any more
    vo.look()
    assert len(vo.obstacles) == 1 and np.hypot(vo.obstacles[0][0] - 0.09, vo.obstacles[0][1] + 0.06) < 0.004


def test_descriptions_come_from_names_and_carry_no_size():
    d = F.describe(["cookie_dough", "ice_cube_m", "ice_cube_l"], {"1": "left"})
    assert [x["class"] for x in d] == ["round", "cube", "cube"] and d[1]["rank"] < d[2]["rank"] and d[1]["relation"] == "left" and d[0]["relation"] is None
    assert all(set(x) == {"name", "type", "class", "rank", "relation"} for x in d)


def test_a_shadow_observers_looks_are_read_as_the_episode_it_would_control():
    import v2_f055_study as S
    ok = lambda ids, **kw: {"error": [{"identity": i, "xy_m": 0.001, "object": o} for i, o in zip(ids, "abc")], "objects": [{"status": "accepted"}] * 3, "seconds": 1.0, **kw}     # noqa: E731
    e = S.episode([ok(["right"] * 3), ok(["right", "wrong", "right"], after_event=True), {"abstain": True, "seconds": 1.0, "after_event": True}, ok(["wrong"] * 3, after_event=True)], {"task_object_displaced": "b"})
    assert (e["first"], e["right"], e["wrong"], e["switches"], e["abstained_later"], e["looks_used"]) == ("right", 5, 1, 1, True, 3)      # nothing after the abstention counts
    assert e["after_event"] == "wrong" and e["displaced"] == {"identity": "wrong", "status": "accepted"} and e["object_looks"] == 12
    assert S.episode([{"abstain": True, "seconds": 1.0}, ok(["right"] * 3)], None)["first"] == "abstained"


def test_the_benchmark_and_the_frozen_protocol_match_the_code():
    import json

    import v2_f055_study as S
    assert set(S.SETS) == {"distinct", "similar", "twin", "ambiguous"} and S.SETS["twin"]["extra"] == S.SETS["ambiguous"]["extra"] == "ice_cube_m_b" and not S.SETS["ambiguous"].get("relation")
    firsts = [h["first"] for h in S.HELD.values()]
    assert min(firsts) >= 530000 and all(not (520000 <= f + 100 * i + j <= 521200) for f in firsts for i in range(3) for j in range(10))      # held-out seeds are not the development seeds
    assert set(S.PHASE_2["ambiguous"]) == {"track@clean", "track@nominal"} and all(c.split("@")[0] in ("oracle", "f052", "rgbd", "track") for v in S.PHASE_2.values() for c in v)
    g = S.GATES
    assert g["A_min_first_right"] == {"clean": 0.85, "nominal": 0.70} and g["A_max_first_wrong"] == 0.02 and g["C_max_confident"] == {"clean": 0.10, "nominal": 0.20} and g["D_min_gain_points"] == 20.0
    p = S.OUT / "protocol.json"
    if not p.exists():
        pytest.skip("protocol not frozen yet")
    frozen = json.loads(p.read_text())
    assert frozen["gates"] == json.loads(json.dumps(g)) and frozen["phase_2"] == S.PHASE_2 and frozen["parameters"]["catalogue"] == F.CATALOGUE
    assert (frozen["parameters"]["app_max"], frozen["parameters"]["app_margin"], frozen["parameters"]["app_track"]) == (F.APP_MAX, F.APP_MARGIN, F.APP_TRACK)
