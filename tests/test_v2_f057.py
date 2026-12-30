"""V2-F057: state transitions of the corrected observer (disappearance, occlusion, failed grasp, dropped object,
successful grasp, release, reacquisition), next to F056's unchanged observer on the same synthetic observations
(F055's overhead RGB-D camera; no simulator)."""
import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f056_observer as N  # noqa: E402
import v2_f057_observer as X  # noqa: E402

_spec = importlib.util.spec_from_file_location("f055_fixtures", Path(__file__).with_name("test_v2_f055.py"))
T55 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T55)
BASE, TASK, ICE_M, obj, ColourCamera = T55.BASE, T55.TASK, T55.ICE_M, T55.obj, T55.ColourCamera
EXTRA = obj(ICE_M, (0.02, 0.02), "sugar_cube")
OLD, NEW = (0.08, 0.05), (0.10, -0.05)                                   # where task object 1 stands, and where it is set down
TALL = obj(("box", (0.017, 0.017, 0.0245)), NEW, "ice_cube_m", 0.3)     # object 1 at NEW, seen 14 mm too tall: no fit to its first look
MOVED = obj(ICE_M, NEW, "ice_cube_m", 0.3)
SUPPORTED = {"accepted", "reacquired", "held", "predicted"}


def start(cls, scene=None):
    cam = ColourCamera(scene or BASE + [EXTRA])
    vo = cls(cam, TASK)
    assert vo.look()[0] is not None
    return cam, vo


def at(st, i, xy, tol=0.004):
    return np.hypot(st[i][0] - xy[0], st[i][1] - xy[1]) < tol


def status(rec, i=1):
    return rec["objects"][i]["status"]


def test_f056s_observer_reports_a_lost_object_as_held_at_the_next_look_and_the_corrected_one_never_does():
    cam, vo = start(N.Both)                                             # the defect, on F056's unchanged observer
    cam.scene[:] = [BASE[0], TALL, BASE[2], EXTRA]
    st, rec = vo.look(need=(0,))
    assert status(rec) == "lost" and st is not None and at(st, 1, OLD)   # lost, and still returned where it stood
    st, rec = vo.look(need=(1,))
    assert status(rec) == "held" and st is not None and at(st, 1, OLD)   # its cluster has become an obstacle: nothing is unaccounted for, and it is the object to grasp
    cam, vo = start(X.Corrected)
    cam.scene[:] = [BASE[0], TALL, BASE[2], EXTRA]
    for need in ((0,), (1,), (), (1,)):
        st, rec = vo.look(need=need)
        assert st is None and status(rec) == "lost" and rec["uncertain"] is True and rec["support"][1] is None and vo.unverified[1]
    assert len(vo.obstacles) == 1                                       # an abstaining look commits nothing: the cluster is not adopted as an obstacle
    sig = dict(vo.sig[1])
    cam.scene[:] = [BASE[0], MOVED, BASE[2], EXTRA]                     # seen as it is: found again by its first look's signature
    st, rec = vo.look(need=(1,))
    assert status(rec) == "reacquired" and at(st, 1, NEW) and not vo.unverified[1] and vo.sig[1] == sig
    assert [s for _, s in vo.history[1]] == ["accepted", "lost", "lost", "lost", "lost", "reacquired"]


def test_lost_stays_lost_when_its_cluster_goes_out_of_view():
    cam, vo = start(X.Corrected)
    cam.scene[:] = [BASE[0], TALL, BASE[2], EXTRA]
    assert vo.look()[0] is None
    cam.scene[:] = [BASE[0], BASE[2], EXTRA]                            # now nothing is unaccounted for: F055's rule would hold the estimate
    for need in ((), (1,)):
        st, rec = vo.look(need=need)
        assert st is None and status(rec) == "lost"
    cam.scene[:] = BASE + [EXTRA]                                       # it is back where it stood and seen well: accepted on what is seen
    st, rec = vo.look(need=(1,))
    assert status(rec) == "accepted" and at(st, 1, OLD) and not vo.unverified[1]


def test_disappearance_and_occlusion_return_no_state():
    cam, vo = start(N.Both)
    cam.scene[:] = [BASE[0], BASE[2], EXTRA]
    st, rec = vo.look(need=(1,))
    assert st is not None and status(rec) == "held" and at(st, 1, OLD)   # F056: an object that is not seen at all is returned where it stood, also as the object to grasp
    cam, vo = start(X.Corrected)
    cam.scene[:] = [BASE[0], BASE[2], EXTRA]
    for need in ((0,), (1,)):
        st, rec = vo.look(need=need)
        assert st is None and status(rec) == "occluded" and rec["uncertain"] is True and not vo.unverified[1]
    cam.scene[:] = BASE + [EXTRA]                                       # the occlusion ends
    st, rec = vo.look(need=(1,))
    assert status(rec) == "accepted" and at(st, 1, OLD)
    cam.scene[:] = [BASE[0], obj(ICE_M, OLD, "sugar_cube", 0.3), BASE[2], EXTRA]     # another object stands where it stood, and it is nowhere else
    st, rec = vo.look()
    assert st is None and status(rec) == "lost"


def test_a_failed_grasp_leaves_the_object_without_a_state_until_it_is_seen():
    tgt = (-0.08, -0.02, 0.0)
    cam, vo = start(X.Corrected)
    vo.note_move(1, tgt, grasped=False, released=False)
    assert at(vo.est, 1, OLD) and vo.unverified[1] and not vo.moved[1]   # not carried: it is not expected at the target
    cam.scene[:] = [BASE[0], BASE[2], EXTRA]                            # knocked out of view
    st, rec = vo.look()
    assert st is None and status(rec) == "lost"
    cam.scene[:] = [BASE[0], MOVED, BASE[2], EXTRA]                     # knocked to another place
    st, rec = vo.look(need=(1,))
    assert status(rec) == "reacquired" and at(st, 1, NEW) and not vo.unverified[1]
    cam, vo = start(X.Corrected)
    vo.note_move(1, tgt, grasped=False, released=False)                 # the grasp failed and the object did not move
    st, rec = vo.look(need=(1,))
    assert status(rec) == "accepted" and at(st, 1, OLD) and not vo.unverified[1]


def test_a_dropped_object_is_never_predicted_at_the_target():
    tgt = (-0.08, -0.02, 0.0)
    cam, vo = start(N.Both)
    vo.note_move(1, tgt)
    cam.scene[:] = [BASE[0], BASE[2], EXTRA]
    st, rec = vo.look(need=(0,))
    assert status(rec) == "predicted" and at(st, 1, tgt)                 # F056 is not told how the move ended
    cam, vo = start(X.Corrected)
    vo.note_move(1, tgt, grasped=True, released=False)
    assert vo.unverified[1] and vo.moved[1]
    cam.scene[:] = [BASE[0], BASE[2], EXTRA]                            # not seen anywhere
    st, rec = vo.look(need=(0,))
    assert st is None and status(rec) == "lost"
    cam.scene[:] = [BASE[0], MOVED, BASE[2], EXTRA]                     # it lies where it fell
    st, rec = vo.look(need=(0,))
    assert status(rec) == "reacquired" and at(st, 1, NEW) and not vo.unverified[1]


def test_a_verified_grasp_and_release_predict_the_target_until_the_object_is_seen():
    tgt = (-0.08, -0.02, 0.0)
    cam, vo = start(X.Corrected)
    vo.note_move(1, tgt, grasped=True, released=True)
    assert not vo.unverified[1] and vo.moved[1]
    cam.scene[:] = [BASE[0], BASE[2], EXTRA]                            # the hand still hides it
    st, rec = vo.look(need=(0,))
    assert status(rec) == "predicted" and at(st, 1, tgt) and rec["support"][1] == "verified grasp and release"
    st, rec = vo.look(need=(1,))
    assert st is None and status(rec) == "predicted"                    # not a state to grasp it by (as F051-F056)
    cam.scene[:] = [BASE[0], obj(ICE_M, tgt[:2], "ice_cube_m"), BASE[2], EXTRA]
    st, rec = vo.look(need=(1,))
    assert status(rec) == "accepted" and at(st, 1, tgt) and rec["support"][1] == "cluster" and not vo.moved[1]


def test_where_nothing_is_lost_or_hidden_the_corrected_observer_decides_as_f056s():
    quiet = BASE + [obj(ICE_M, (0.09, -0.06), "sugar_cube")]             # only the obstacle moved
    for then, need in ((BASE + [EXTRA], (1,)), (quiet, (1,)), ([BASE[0], MOVED, BASE[2], EXTRA], (1,)), ([BASE[0], MOVED, BASE[2], EXTRA], (0,))):
        out = []
        for cls in (N.Both, X.Corrected):
            cam, vo = start(cls)
            cam.scene[:] = then
            st, rec = vo.look(need=need)
            out.append((st, [o["status"] for o in rec["objects"]], rec.get("reobserved"), vo.obstacles))
        assert out[0] == out[1] and out[0][0] is not None


def test_no_sequence_of_events_returns_an_estimate_without_support():
    """Adversarial: random removals, displacements, replacements, returns and move outcomes. Every state the
    corrected observer returns has, for each object, a cluster in this look or a verified grasp and release; an
    object lost or with a failed grasp or release is not returned until a cluster is accepted for it; and every
    pose returned as observed is where that object is."""
    r = np.random.default_rng(57)
    spots = [(0.10, -0.05), (-0.09, -0.03), (0.11, 0.13), (-0.10, 0.02)]
    returned = 0
    for _ in range(40):
        cam, vo = start(X.Corrected)
        place, shape, carried = {i: BASE[i][0][1] for i in range(3)}, {i: None for i in range(3)}, {}
        for _ in range(6):
            i = int(r.integers(3))
            act = r.choice(["remove", "displace", "replace", "restore", "grasp ok", "grasp failed", "dropped", "nothing"])
            if act == "remove":
                place[i] = None
            elif act == "displace":
                place[i], shape[i] = spots[int(r.integers(len(spots)))], None
            elif act == "replace":                                      # another object where it stood, the object itself elsewhere and seen badly
                place[i], shape[i] = spots[int(r.integers(len(spots)))], "tall"
            elif act == "restore":
                place[i], shape[i] = BASE[i][0][1], None
            elif act in ("grasp ok", "grasp failed", "dropped"):
                tgt = (float(r.uniform(-0.1, 0.1)), float(r.uniform(-0.12, 0.14)), 0.0)
                vo.note_move(i, tgt, grasped=act != "grasp failed", released=act == "grasp ok")
                carried[i] = act
                if act == "grasp ok":
                    place[i] = tgt[:2] if r.random() < 0.5 else None    # at the target, seen or hidden
                elif act == "dropped":
                    place[i] = spots[int(r.integers(len(spots)))] if r.random() < 0.5 else None
            scene = []
            for j in range(3):
                if place[j] is None:
                    continue
                kind, name = BASE[j][0], BASE[j][1]
                if kind[0] == "ball":
                    scene.append((("ball", place[j], kind[2]), name))
                else:
                    half = (kind[2][0], kind[2][1], kind[2][2] + 0.007) if shape[j] == "tall" else kind[2]
                    scene.append((("box", place[j], half, kind[3]), name))
            if len({p for p in place.values() if p is not None}) < sum(p is not None for p in place.values()):
                continue                                                # two objects at one spot: not a scene
            cam.scene[:] = scene + [EXTRA]
            lost_before = list(vo.unverified)
            st, rec = vo.look(need=(int(r.integers(3)),) if r.random() < 0.7 else ())
            for j, o in enumerate(rec["objects"]):
                if lost_before[j]:
                    assert o["status"] in ("accepted", "reacquired", "lost", "ambiguous")
            if st is None:
                continue
            returned += 1
            for j, o in enumerate(rec["objects"]):
                assert o["status"] in SUPPORTED and o["support"] is not None and not vo.unverified[j]
                if o["status"] in ("accepted", "reacquired"):
                    assert place[j] is not None and at(st, j, place[j], 0.006)
                    carried.pop(j, None)
                elif o["status"] == "predicted":
                    assert carried.get(j) == "grasp ok"
                else:
                    assert o["kept"] and place[j] is not None
    assert returned > 40


def test_the_worker_tells_only_the_corrected_observer_how_a_move_ended_and_the_frozen_protocol_matches_the_code():
    import json

    import v2_f057_study as S
    import v2_f057_worker as W
    src = Path(W.__file__).read_text()
    assert 'vo.note_move(i, tgt, grasped=bool(mv["grasped"]), released=bool(mv["complete"]))' in src and W.MAX_VIEWS == 2 and W.OFFICIAL_HORIZON == 750
    assert S.PRIMARY == "fixed" and S.BASE == "track" and S.ORIGINAL == "active" and min(h["first"] for h in S.HELD.values()) >= 550000
    p = S.OUT / "protocol.json"
    if not p.exists():
        pytest.skip("protocol not frozen yet")
    frozen = json.loads(p.read_text())
    assert frozen["gates"] == json.loads(json.dumps(S.GATES)) and frozen["phase_2"] == S.PHASE_2 and frozen["phase_1"]["observers"] == S.PHASE_1
