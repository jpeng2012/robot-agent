"""V2-F056: calibrated identity decisions, selective re-association and the `uncertain` mark, on F055's synthetic
overhead RGB-D camera and on hand-made clusters (no simulator)."""
import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f055_observer as C  # noqa: E402
import v2_f055_vision as F  # noqa: E402
import v2_f056_observer as N  # noqa: E402
import v2_f056_vision as Q  # noqa: E402

_spec = importlib.util.spec_from_file_location("f055_fixtures", Path(__file__).with_name("test_v2_f055.py"))
T55 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T55)                                           # the synthetic colour camera of F055's tests
BASE, TASK, ICE_M, obj, ColourCamera, _on = T55.BASE, T55.TASK, T55.ICE_M, T55.obj, T55.ColourCamera, T55._on
DESC = F.describe(["cookie_dough", "ice_cube_m", "ice_cube_l"])


def cl(xy, half, height, fill, cut=False, points=500):
    """A hand-made cluster with the fields the decisions read."""
    return {"rect_centre": list(xy), "rect_half": [half, half], "height": height, "fill": fill, "points": points, "per_camera": [points], "cut_by_image": [cut], "ring_radius": half, "circle_radius": half}


def test_with_both_switches_off_the_observer_decides_as_f055s():
    extra, twin = obj(ICE_M, (0.02, 0.02), "sugar_cube"), obj(ICE_M, (0.02, -0.02), "ice_cube_m")
    cases = [(TASK, BASE + [extra], [BASE[0], obj(ICE_M, (0.10, -0.05), "ice_cube_m", 0.3), BASE[2], extra], (1,)),
             ({**TASK, "relations": {"1": "left"}}, BASE + [twin], [BASE[0], obj(ICE_M, (0.10, -0.05), "ice_cube_m", 0.3), BASE[2], obj(ICE_M, (-0.03, -0.01), "ice_cube_m")], (0,)),
             (TASK, BASE + [twin], BASE + [twin], ())]
    for task, first, then, need in cases:
        out = []
        for cls in (C.TrackingObserver, N.ConfidentObserver):
            cam = ColourCamera(first)
            vo = cls(cam, task)
            a = vo.look()
            cam.scene[:] = then
            b = vo.look(need=need)
            out.append((a[0], b[0], a[1].get("why_abstain"), b[1].get("why_abstain"), [o["status"] for o in b[1].get("objects", [])], vo.obstacles))
        assert out[0] == out[1]


def test_the_round_box_margin_is_evidence_where_colour_separates_the_classes_and_a_veto_where_it_does_not():
    dets = [cl((0.0, -0.1), 0.024, 0.048, 0.90), cl((0.08, 0.05), 0.017, 0.035, 0.91), cl((-0.04, 0.12), 0.024, 0.038, 0.95), cl((0.02, 0.02), 0.015, 0.029, 0.93)]
    feats = [F.CATALOGUE["cookie_dough"], F.CATALOGUE["ice_cube_m"], F.CATALOGUE["ice_cube_l"], F.CATALOGUE["ice_cube_s"]]
    assert F.assign(DESC, dets, feats)[0] is None                       # F055: the cookie's cluster is not rounder than the boxes by the margin
    a, rec = Q.assign(DESC, dets, feats)
    assert a == [0, 1, 2] and rec["by"] == "appearance and shape" and rec["hypotheses"] == 1
    same = [{**DESC[2], "class": "round", "type": "ball"}, F.describe(["ice_cube_s"])[0]]      # a ROUND object of the large ice cube's colour, which is within the colour limit of a small cube's
    d2, f2 = [dets[2], dets[3]], [feats[2], feats[3]]
    assert F.distance(feats[2], feats[3]) < F.APP_MAX and Q.assign(same, d2, f2)[0] is None      # colour does not separate round from box here: the margin is still required
    d2[0] = {**d2[0], "fill": 0.80}
    assert Q.assign(same, d2, f2)[0] is not None


def test_a_poorly_seen_look_alike_is_not_ruled_out_by_its_colour():
    off = (np.array(F.CATALOGUE["ice_cube_m"]) + [0.025, 0.035, -0.075]).tolist()     # F055's one wrong naming: the task's cube cut by the hand camera's image, its colour 0.086 off
    assert F.APP_MAX < F.distance(off, F.CATALOGUE["ice_cube_m"]) < Q.APP_MAX_POOR
    dets = [cl((0.0, -0.1), 0.024, 0.048, 0.80), cl((0.08, 0.05), 0.017, 0.035, 0.96), cl((-0.04, 0.12), 0.024, 0.038, 0.95), cl((0.02, -0.02), 0.019, 0.0355, 0.85, cut=True)]
    feats = [F.CATALOGUE["cookie_dough"], F.CATALOGUE["ice_cube_m"], F.CATALOGUE["ice_cube_l"], off]
    assert Q.view(dets[3]) == "poor" and Q.view(dets[1]) == "well" and Q.view(cl((0, 0), 0.02, 0.03, 0.9, points=80)) == "poor"
    assert F.assign(DESC, dets, feats)[0] == [0, 1, 2]                   # F055 takes the well-seen twin without asking which one the task means
    a, rec = Q.assign(DESC, dets, feats)
    assert a is None and "look-alike" in rec["why"] and rec["uncertain"] is True
    for rel in ("left", "right"):                                       # even with a designation: the poorly seen cluster (height within 4 mm of the large cube's too) may be a second LARGE cube
        a, rec = Q.assign(F.describe(["cookie_dough", "ice_cube_m", "ice_cube_l"], {"1": rel}), dets, feats)
        assert a is None and rec["uncertain"] is True                    # nothing is named, and a better view may resolve it
    seen = dets[:3] + [{**dets[3], "cut_by_image": [False]}]             # the same scene with every cluster seen well and the colours as they are then
    a, rec = Q.assign(F.describe(["cookie_dough", "ice_cube_m", "ice_cube_l"], {"1": "left"}), seen, feats[:3] + [F.CATALOGUE["ice_cube_m"]])
    assert a == [0, 1, 2] and rec["look_alikes"] == [1]                  # x = 0.08 against 0.02 is not 'left' (y); cluster 1 at y = 0.05 is left of the twin at y = -0.02


def test_an_abstention_on_well_seen_look_alikes_is_not_one_a_view_would_resolve():
    twin = obj(ICE_M, (0.02, -0.02), "ice_cube_m")
    vo = N.Both(ColourCamera(BASE + [twin]), TASK)
    st, rec = vo.look()
    assert st is None and rec["uncertain"] is False and vo.gave_up
    st, rec = N.Both(ColourCamera(BASE + [twin]), {**TASK, "relations": {"1": "left"}}).look()
    assert st is not None and _on(st, BASE) and "uncertain" not in rec
    vo = N.Both(ColourCamera(BASE[:2]), TASK)                            # a task object is not in view at all
    st, rec = vo.look()
    assert st is None and rec["uncertain"] is True
    vo.cam.scene[:] = BASE                                               # ... a new view shows it
    assert vo.look()[0] is None                                          # not asked again without one
    vo.retry()
    assert _on(vo.look()[0], BASE)


def test_the_fit_is_one_distance_not_three_limits():
    sig = {"appearance": F.CATALOGUE["ice_cube_m"], "half": [0.0235, 0.0173], "height": 0.0365}     # a noisy first look (development, distinct_swap_530002)
    seen = {**cl((0, 0), 0.018, 0.0373, 0.9), "rect_half": [0.0187, 0.0171], "appearance": F.CATALOGUE["ice_cube_m"]}
    assert abs(seen["rect_half"][0] - sig["half"][0]) > C.W.SIZE_TOL_M and Q.fit(sig, seen) < Q.FIT_MAX      # F055: a footprint side 4.8 mm off is no fit
    assert Q.fit(sig, {**seen, "appearance": F.CATALOGUE["ice_cube_l"]}) > Q.FIT_MAX      # another cube's colour
    assert Q.fit(sig, {**seen, "height": 0.029}) > Q.FIT_MAX             # another cube's height
    assert Q.fit({**sig, "appearance": None}, seen) < Q.FIT_MAX
    assert not Q.colour_differs(sig, {**seen, "appearance": F.CATALOGUE["ice_cube_l"], "cut_by_image": [True]}) and Q.colour_differs(sig, {**seen, "appearance": F.CATALOGUE["ice_cube_l"]})


def _badly_seen_in_place(cls, monkeypatch):
    """Object 1 stays where it is but is seen as a smaller cluster of another colour, cut by the image; the obstacle
    has been moved. Returns the second look."""
    extra = obj(ICE_M, (0.02, 0.02), "sugar_cube")
    cam = ColourCamera(BASE + [extra])
    vo = cls(cam, TASK)
    assert vo.look()[0] is not None
    monkeypatch.setattr(Q, "view", lambda d: "poor" if np.hypot(d["rect_centre"][0] - 0.08, d["rect_centre"][1] - 0.05) < 0.02 else "well")
    cam.scene[:] = [BASE[0], obj(("box", (0.011, 0.011, 0.0175)), (0.08, 0.05), "ice_cube_l", 0.3), BASE[2], obj(ICE_M, (0.09, -0.06), "sugar_cube")]
    return vo, vo.look(need=(1,))


def test_selective_tracking_keeps_an_object_that_stands_where_it_was_and_is_seen_badly(monkeypatch):
    vo, (st, rec) = _badly_seen_in_place(C.TrackingObserver, monkeypatch)
    assert st is None and rec["objects"][1]["status"] == "lost"          # F055: another colour where it stood and something unaccounted for
    for cls in (N.Selective, N.Both):
        vo, (st, rec) = _badly_seen_in_place(cls, monkeypatch)
        o = rec["objects"][1]
        assert st is not None and o["status"] == "held" and o["kept"] and np.hypot(st[1][0] - 0.08, st[1][1] - 0.05) < 0.004
        assert len(vo.obstacles) == 1 and np.hypot(vo.obstacles[0][0] - 0.09, vo.obstacles[0][1] + 0.06) < 0.004     # the moved obstacle is still followed


def test_selective_tracking_still_reopens_a_track_whose_object_is_gone_or_replaced():
    extra = obj(ICE_M, (0.02, 0.02), "sugar_cube")
    for cls in (N.Selective, N.Both):
        cam = ColourCamera(BASE + [extra])
        vo = cls(cam, TASK)
        vo.look()
        cam.scene[:] = [BASE[0], obj(ICE_M, (0.10, -0.05), "ice_cube_m", 0.3), BASE[2], extra]
        st, rec = vo.look(need=(1,))
        assert rec["objects"][1]["status"] == "reacquired" and rec["reobserved"] and np.hypot(st[1][0] - 0.10, st[1][1] + 0.05) < 0.004
        cam.scene[:] = [BASE[0], obj(ICE_M, (0.10, -0.05), "sugar_cube", 0.3), BASE[2], extra]     # a well-seen cluster of another colour where it stood, and it is nowhere else
        st, rec = vo.look(need=(1,))
        assert st is None and rec["objects"][1]["status"] == "lost" and rec["uncertain"] is True
        cam.scene[:] = [BASE[0], obj(ICE_M, (0.10, -0.05), "ice_cube_m", 0.3), BASE[2], extra]
        cam2 = ColourCamera(BASE + [extra])
        quiet = cls(cam2, TASK)
        quiet.look()
        cam2.scene[:] = BASE + [obj(ICE_M, (0.09, -0.06), "sugar_cube")]  # only the obstacle moved: no new frames are needed
        st, rec = quiet.look(need=(1,))
        assert st is not None and "reobserved" not in rec and np.hypot(quiet.obstacles[0][0] - 0.09, quiet.obstacles[0][1] + 0.06) < 0.004


def test_two_identical_objects_that_both_moved_stay_unresolved_for_every_variant():
    twin = obj(ICE_M, (0.02, -0.02), "ice_cube_m")
    task = {**TASK, "relations": {"1": "left"}}
    for cls in (N.Calibrated, N.Selective, N.Both):
        cam = ColourCamera(BASE + [twin])
        vo = cls(cam, task)
        assert vo.look()[0] is not None
        cam.scene[:] = [BASE[0], obj(ICE_M, (0.10, -0.05), "ice_cube_m", 0.3), BASE[2], twin]     # the task's cube moved; its twin stayed: identified by elimination
        st, rec = vo.look(need=(1,))
        assert rec["objects"][1]["status"] == "reacquired" and np.hypot(st[1][0] - 0.10, st[1][1] + 0.05) < 0.004
        cam = ColourCamera(BASE + [twin])
        vo = cls(cam, task)
        vo.look()
        cam.scene[:] = [BASE[0], obj(ICE_M, (0.10, -0.05), "ice_cube_m", 0.3), BASE[2], obj(ICE_M, (-0.03, -0.01), "ice_cube_m")]
        for _ in range(2):                                              # ... and a second look at the same scene does not resolve it either
            st, rec = vo.look(need=(0,))
            assert st is None and rec["objects"][1]["status"] == "ambiguous"


def test_the_frozen_protocol_matches_the_code():
    import json

    import v2_f056_study as S
    assert S.METHODS == ["track", "calib", "select", "both"] and S.PRIMARY == "active" and min(h["first"] for h in S.HELD.values()) >= 540000
    assert all(c.split("@")[0] in ("oracle", "track", "calib", "select", "both", "active") for v in S.PHASE_2.values() for c in v)
    p = S.OUT / "protocol.json"
    if not p.exists():
        pytest.skip("protocol not frozen yet")
    frozen = json.loads(p.read_text())
    assert frozen["gates"] == json.loads(json.dumps(S.GATES)) and frozen["phase_2"] == S.PHASE_2
    par = frozen["parameters"]
    assert (par["app_max_poor"], par["fit_max"], par["sigma_t"], par["colour_differs"], par["poor_points"]) == (Q.APP_MAX_POOR, Q.FIT_MAX, list(Q.SIGMA_T), Q.COLOUR_DIFFERS, Q.POOR_POINTS)
