"""V2-F063: identity containment (v2_f063_observer.Contained) next to F057's unchanged observer on the same synthetic
observations (F055's overhead RGB-D camera; no simulator), and on the recorded association traces of the three F062
identity defects (docs/v2_f063/trace.json)."""
import importlib.util
import inspect
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f055_vision as F  # noqa: E402
import v2_f056_vision as Q  # noqa: E402
import v2_f057_observer as X  # noqa: E402
import v2_f063_observer as C  # noqa: E402

_spec = importlib.util.spec_from_file_location("f055_fixtures", Path(__file__).with_name("test_v2_f055.py"))
T55 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T55)
BASE, TASK, ICE_M, ICE_L, obj, ColourCamera = T55.BASE, T55.TASK, T55.ICE_M, T55.ICE_L, T55.obj, T55.ColourCamera
ROOT = Path(__file__).resolve().parent.parent
LEFT = {**TASK, "relations": {"1": "left"}}                              # the task means the LEFT one of two medium ice cubes
M_AT, L_AT, NEW = (0.08, 0.05), (-0.04, 0.12), (0.10, -0.05)              # where objects 1 and 2 stand; where object 1 is set down
TWIN = obj(ICE_M, (0.02, -0.02), "ice_cube_m")                           # the other medium ice cube, to the right of object 1
EXTRA = obj(ICE_M, (0.02, 0.02), "sugar_cube")
MOVED = obj(ICE_M, NEW, "ice_cube_m", 0.3)


def at(st, i, xy, tol=0.004):
    return np.hypot(st[i][0] - xy[0], st[i][1] - xy[1]) < tol


def status(rec, i=1):
    return rec["objects"][i]["status"]


def start(cls, scene, task=TASK):
    cam = ColourCamera(scene)
    vo = cls(cam, task)
    st, rec = vo.look()
    assert st is not None
    return cam, vo


@pytest.fixture
def badly_seen_large_cube(monkeypatch):
    """The large ice cube standing where it stood, seen badly: 5 mm short on each side and of a colour between its own
    and the medium cube's (what the nominal noise did in twin_crowded_582218). It fails the large cube's footprint
    check, is not confidently another object, and FITS the medium cube's first look."""
    mid = [(a + b) / 2 for a, b in zip(F.CATALOGUE["ice_cube_m"], F.CATALOGUE["ice_cube_l"])]
    monkeypatch.setitem(F.CATALOGUE, "between_m_and_l", mid)
    return obj(("box", (0.019, 0.019, 0.0185)), L_AT, "between_m_and_l", -0.5)


# ------------------------------------------------------------------------------------------------- rule A: first look
def test_first_look_with_both_twins_seen_is_decided_by_the_designation_as_before():
    for cls in (X.Corrected, C.Contained):
        st, rec = cls(ColourCamera(BASE + [TWIN]), LEFT).look()
        assert st is not None and at(st, 1, M_AT) and rec["identity"]["by"] == "the task's spatial designation of a look-alike" and rec["identity"]["look_alikes"] == [1]
    st, rec = C.Contained(ColourCamera(BASE + [TWIN]), TASK).look()      # two look-alikes and no designation: F055's abstention, unchanged
    assert st is None and "look-alike" in rec["why_abstain"]


def test_a_single_visible_twin_is_not_given_the_designated_identity():
    only_the_other = [BASE[0], TWIN, BASE[2]]                           # the task's cube is not seen; its twin is
    st, rec = X.Corrected(ColourCamera(only_the_other), LEFT).look()
    assert st is not None and at(st, 1, TWIN[0][1]) and rec["identity"]["by"] == "appearance and shape"     # the defect: the twin is taken for the task's cube
    cam = ColourCamera(only_the_other)
    vo = C.Contained(cam, LEFT)
    st, rec = vo.look()
    assert st is None and rec["why_abstain"] == C.UNCHECKED and rec["uncertain"] is True and rec["identity"]["designation_unchecked"] == [1]
    assert vo.geometry is None and vo.est == [None] * 3 and vo.sig == [None] * 3 and vo.obstacles == []     # nothing entered the state
    assert vo.look()[0] is None                                         # and nothing does without a new view
    cam.scene[:] = BASE + [TWIN]                                        # the overview shows both
    vo.retry()
    st, rec = vo.look()
    assert st is not None and at(st, 1, M_AT) and rec["identity"]["look_alikes"] == [1] and len(vo.obstacles) == 1
    for scene in ([BASE[0], TWIN, BASE[2]], BASE):                      # whichever twin is the one seen: the designation was not checked
        assert C.Contained(ColourCamera(scene), LEFT).look()[0] is None


def test_a_unique_candidate_without_a_designation_is_accepted_on_one_hypothesis():
    for scene in (BASE, BASE + [EXTRA]):
        a, b = X.Corrected(ColourCamera(scene), TASK).look(), C.Contained(ColourCamera(scene), TASK).look()
        assert a[0] is not None and np.allclose(a[0], b[0]) and b[1]["identity"]["by"] == "appearance and shape" and b[1]["identity"]["hypotheses"] == 1
    desc = F.describe(TASK["objects"], LEFT["relations"])
    assert C.unchecked(desc, {"look_alikes": []}) == [1] and C.unchecked(desc, {"look_alikes": [1]}) == [] and C.unchecked(F.describe(TASK["objects"]), {"look_alikes": []}) == []


def test_a_poorly_seen_twin_still_counts_as_a_look_alike_to_check_against():
    """Partial occlusion: F056's rule that a look-alike is never ruled out by a poor measurement is what rule A relies on."""
    desc = F.describe(TASK["objects"], LEFT["relations"])
    st, rec = X.Corrected(ColourCamera(BASE + [TWIN]), LEFT).look()
    dets = [o["cluster"] for o in rec["objects"]]
    poor = {**dets[1], "rect_centre": [0.02, -0.02], "points": 70, "rect_half": [0.012, 0.017], "per_camera": [70], "cut_by_image": [True]}
    assert Q.view(poor) == "poor"
    a, idn = Q.assign(desc, dets + [poor], [d["appearance"] for d in dets] + [[0.02, -0.02, 0.36]])
    assert a == [0, 1, 2] and idn["look_alikes"] == [1] and C.unchecked(desc, idn) == []


# ------------------------------------------------------------------------------------------------ rule B: later looks
def test_a_missing_object_is_not_reacquired_onto_the_cluster_kept_for_another_object(badly_seen_large_cube):
    hidden = [BASE[0], badly_seen_large_cube, EXTRA]                    # object 1 is hidden; object 2 stands where it stood, seen badly
    cam, vo = start(X.Corrected, BASE + [EXTRA])
    cam.scene[:] = hidden
    st, rec = vo.look(need=(0,))
    assert st is not None and status(rec) == "reacquired" and status(rec, 2) == "held"      # the defect: objects 1 and 2 are both put on the large cube
    assert at(st, 1, L_AT, 0.006) and at(st, 2, L_AT, 0.006)
    cam, vo = start(C.Contained, BASE + [EXTRA])
    before = [tuple(e) for e in vo.est]
    cam.scene[:] = hidden
    for need in ((0,), (1,), ()):
        st, rec = vo.look(need=need)
        assert st is None and status(rec) == "occluded" and status(rec, 2) == "held" and rec["support"][1] is None and rec["uncertain"] is True
    assert [tuple(e) for e in vo.est] == before and not vo.moved[1]     # an abstaining look commits nothing
    cam.scene[:] = BASE + [EXTRA]                                       # the occlusion ends
    st, rec = vo.look(need=(1,))
    assert status(rec) == "accepted" and at(st, 1, M_AT)


def test_reacquisition_outside_other_objects_footprints_is_kept(badly_seen_large_cube):
    for cls in (X.Corrected, C.Contained):                              # F057's own case: one cluster elsewhere fits
        cam, vo = start(cls, BASE + [EXTRA])
        cam.scene[:] = [BASE[0], MOVED, BASE[2], EXTRA]
        st, rec = vo.look(need=(1,))
        assert status(rec) == "reacquired" and at(st, 1, NEW) and rec["support"][1] == "cluster"
    seen_badly = [BASE[0], MOVED, badly_seen_large_cube, EXTRA]         # the same, with the large cube seen badly
    cam, vo = start(X.Corrected, BASE + [EXTRA])
    cam.scene[:] = seen_badly
    st, rec = vo.look(need=(1,))
    assert st is None and status(rec) == "ambiguous"                    # F057 counts the large cube's own cluster as a second candidate
    cam, vo = start(C.Contained, BASE + [EXTRA])
    cam.scene[:] = seen_badly
    st, rec = vo.look(need=(1,))
    assert status(rec) == "reacquired" and at(st, 1, NEW) and status(rec, 2) == "held" and at(st, 2, L_AT)


def test_close_spacing_a_displaced_object_set_down_next_to_a_held_one_is_reacquired_on_its_own_cluster(badly_seen_large_cube):
    near = (L_AT[0] + 0.065, L_AT[1])                                    # 65 mm from the large cube's centre: beyond the association distance
    cam, vo = start(C.Contained, BASE + [EXTRA])
    cam.scene[:] = [BASE[0], obj(ICE_M, near, "ice_cube_m", 0.3), badly_seen_large_cube, EXTRA]
    st, rec = vo.look(need=(1,))
    assert status(rec) == "reacquired" and at(st, 1, near) and at(st, 2, L_AT)


def test_two_displaced_twins_stay_ambiguous():
    cam, vo = start(C.Contained, BASE + [TWIN], LEFT)
    cam.scene[:] = [BASE[0], MOVED, BASE[2], obj(ICE_M, (-0.03, -0.01), "ice_cube_m")]
    st, rec = vo.look(need=(0,))
    assert st is None and status(rec) == "ambiguous"
    cam, vo = start(C.Contained, BASE + [TWIN], LEFT)                   # the task's cube moved, its twin stayed: identified by elimination, as in F055
    cam.scene[:] = [BASE[0], MOVED, BASE[2], TWIN]
    st, rec = vo.look(need=(1,))
    assert status(rec) == "reacquired" and at(st, 1, NEW)


# ------------------------------------------------------------------------------------- state transitions (F057's rules)
def test_no_lost_object_becomes_held_or_predicted(badly_seen_large_cube):
    tgt = (-0.08, -0.02, 0.0)
    cam, vo = start(C.Contained, BASE + [EXTRA])
    vo.note_move(1, tgt, grasped=True, released=False)                  # the release was not verified
    cam.scene[:] = [BASE[0], badly_seen_large_cube, EXTRA]              # it is not seen; the large cube is seen badly
    for need in ((0,), (1,), ()):
        st, rec = vo.look(need=need)
        assert st is None and status(rec) == "lost" and vo.unverified[1]
    assert [s for _, s in vo.history[1]][-3:] == ["lost"] * 3
    cam.scene[:] = [BASE[0], MOVED, BASE[2], EXTRA]
    st, rec = vo.look(need=(1,))
    assert status(rec) == "reacquired" and at(st, 1, NEW) and not vo.unverified[1]


def test_a_commanded_placement_is_not_a_state_to_grasp_by_until_it_is_seen(badly_seen_large_cube):
    tgt = (-0.08, -0.02, 0.0)
    cam, vo = start(C.Contained, BASE + [EXTRA])
    vo.note_move(1, tgt, grasped=True, released=True)
    cam.scene[:] = [BASE[0], badly_seen_large_cube, EXTRA]              # the hand still hides it; the large cube's cluster fits it
    st, rec = vo.look(need=(0,))
    assert status(rec) == "predicted" and at(st, 1, tgt) and rec["support"][1] == "verified grasp and release"     # not put on the large cube
    st, rec = vo.look(need=(1,))
    assert st is None and status(rec) == "predicted"
    cam.scene[:] = [BASE[0], obj(ICE_M, tgt[:2], "ice_cube_m"), BASE[2], EXTRA]
    st, rec = vo.look(need=(1,))
    assert status(rec) == "accepted" and at(st, 1, tgt) and not vo.moved[1]


# --------------------------------------------------------------------------------------- unchanged where no rule applies
SCENARIOS = [(TASK, BASE + [EXTRA], [[BASE[0], MOVED, BASE[2], EXTRA], BASE + [EXTRA], [BASE[0], BASE[2], EXTRA], BASE + [EXTRA]]),
             (LEFT, BASE + [TWIN], [[BASE[0], MOVED, BASE[2], TWIN], [BASE[0], MOVED, BASE[2], obj(ICE_M, (-0.03, -0.01), "ice_cube_m")], BASE + [TWIN]]),
             (TASK, BASE, [[BASE[0], obj(ICE_M, M_AT, "sugar_cube", 0.3), BASE[2]], BASE, [BASE[0], BASE[1]], BASE])]


def _replay(cls, task, first, later, moves=()):
    cam = ColourCamera(first)
    vo = cls(cam, task)
    out = [vo.look()]
    for k, scene in enumerate(later):
        if k in moves:
            vo.note_move(*moves[k])
        cam.scene[:] = scene
        out.append(vo.look(need=(1,) if k % 2 else ()))
    return [(None if st is None else np.round(np.array(st, float), 9).tolist(), [o["status"] for o in rec.get("objects", [])], rec.get("why_abstain")) for st, rec in out]


def test_f057s_tracking_scenarios_are_decided_identically():
    for task, first, later in SCENARIOS:
        assert _replay(C.Contained, task, first, later) == _replay(X.Corrected, task, first, later)
    moves = {1: (1, (-0.08, -0.02, 0.0), True, True)}
    assert _replay(C.Contained, *SCENARIOS[0], moves=moves) == _replay(X.Corrected, *SCENARIOS[0], moves=moves)


def test_the_ablation_is_f057(badly_seen_large_cube):
    defects = [(LEFT, [BASE[0], TWIN, BASE[2]], [BASE + [TWIN]]), (TASK, BASE + [EXTRA], [[BASE[0], badly_seen_large_cube, EXTRA], [BASE[0], MOVED, badly_seen_large_cube, EXTRA]])]
    for task, first, later in SCENARIOS + defects:
        assert _replay(C.ContainedOff, task, first, later) == _replay(X.Corrected, task, first, later)
    assert any(_replay(C.Contained, *d) != _replay(X.Corrected, *d) for d in defects)


# ------------------------------------------------------------------------------------ the three recorded F062 defects
def _trace():
    return json.loads((ROOT / "docs" / "v2_f063" / "trace.json").read_text())


def test_recorded_first_look_defects_are_stopped_by_rule_a():
    tr = _trace()
    for tid in ("twin_swap_582031", "twin_cycle_582116"):
        first = [x for x in tr["f057"][tid]["trace"] if x["kind"] == "first"][-1]
        desc = [{"relation": r} for r in first["designations"]]
        wrong = first["clusters"][first["assigned_cluster"][1]]["true"]
        assert first["accepted"] and wrong == "ice_cube_m_b" and first["identity"]["by"] == "appearance and shape"      # F057 accepted the other twin
        assert C.unchecked(desc, first["identity"]) == [1]              # rule A on the recorded decision
        looks = list(tr["f063"][tid]["episode"]["looks"].values())[0]
        assert looks[0]["returned"] is False and looks[0]["why_abstain"] == C.UNCHECKED
        assert all(x["identity"] == "right" for x in looks[1]["error"]) and looks[1]["identity"]["look_alikes"] == [1]
        assert not any(m["wrong_object"] for m in tr["f063"][tid]["episode"]["moves"])
        assert not any(x.get("identity") == "wrong" for l in looks for x in l.get("error", []))


def test_recorded_reacquisition_defect_is_stopped_by_rule_b():
    tr = _trace()
    a = [x for x in tr["f057"]["twin_crowded_582218"]["trace"] if x["kind"] == "associate"][-1]
    kept = [k for k in a["free"] if any(t["cluster_index"] == k and t["kept"] for t in a["task"])]
    f = a["fit_of_each_free_cluster_to_each_open_object"]["1"]
    assert kept == [2] and a["clusters"][2]["true"] == "ice_cube_l" and f["2"]["fits"] and f["2"]["is_the_cluster_kept_for_object"] == [2]     # the one fit of the missing twin was the large cube's own cluster
    looks57 = list(tr["f057"]["twin_crowded_582218"]["episode"]["looks"].values())[0]
    assert looks57[-1]["error"][1]["identity"] == "wrong" and looks57[-1]["objects"][1]["status"] == "reacquired"
    b = [x for x in tr["f063"]["twin_crowded_582218"]["trace"] if x["kind"] == "associate"][-1]
    assert b["free"] == [] and b["fit_of_each_free_cluster_to_each_open_object"]["1"] == {}
    looks63 = list(tr["f063"]["twin_crowded_582218"]["episode"]["looks"].values())[0]
    assert looks63[-1]["returned"] is False and looks63[-1]["objects"][1]["status"] == "occluded"
    assert not any(x.get("identity") == "wrong" for l in looks63 for x in l.get("error", []))


# ------------------------------------------------------------------------------------------------------------ hygiene
def test_the_observer_reads_no_simulator_state_and_names_no_object_or_task():
    src = inspect.getsource(C)
    code = src.split('"""', 2)[2]
    for word in ("true_pose", "sim.", "segmentation", "ice_cube", "cookie", "twin_", "582"):
        assert word not in code, word
    assert C.Contained.__mro__[1] is X.Corrected and set(vars(C.Contained)) - {"__module__", "__doc__"} == {"containment", "_first", "_associate"}
    assert set(vars(C.ContainedOff)) - {"__module__", "__doc__"} == {"containment"}


def test_the_first_look_is_f056s_with_one_inserted_rule():
    import v2_f056_observer as N
    a = inspect.getsource(N.ConfidentObserver._first).split("cand = ", 1)[1].splitlines()
    b = inspect.getsource(C.Contained._first).split("cand = ", 1)[1].splitlines()
    extra = [x for x in b if x not in a]
    assert [x for x in a if x not in b] == [] and len(extra) == 3 and "rule A" in extra[0]
