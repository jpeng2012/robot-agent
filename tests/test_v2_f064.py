"""V2-F064: quarter-turn yaw diagnosis. Rotation measures, the mechanism on a synthetic overhead camera (no simulator),
the placement predicates as they are, and that the diagnostic conditions leave the baseline alone."""
import importlib.util
import inspect
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f035_skill as K35  # noqa: E402
import v2_f041_bench as R41  # noqa: E402
import v2_f063_observer as C  # noqa: E402
import v2_f064_study as S  # noqa: E402
import v2_f064_worker as W  # noqa: E402

_spec = importlib.util.spec_from_file_location("f055_fixtures", Path(__file__).with_name("test_v2_f055.py"))
T55 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T55)
BASE, TASK, obj, ColourCamera = T55.BASE, T55.TASK, T55.obj, T55.ColourCamera
ROOT = Path(__file__).resolve().parent.parent
L_AT, L_YAW = (-0.04, 0.12), -0.5
# the large ice cube as the nominal noise shows it: 6 mm longer along its body y axis than along x (true: 23.85 x 24.6 mm)
STRETCHED = [BASE[0], BASE[1], obj(("box", (0.0238, 0.0300, 0.020)), L_AT, "ice_cube_l", L_YAW)]


class Truth:
    """Stands in for the simulator's true poses in the diagnostic observer (harness side)."""

    def __init__(self, scene):
        self.scene, self.half = scene, {n: np.array([0.02, 0.02, 0.02]) for _, n in scene}

    def true_pose(self, o):
        s = next(s for s, n in self.scene if n == o)
        return np.array([s[1][0], s[1][1], 0.82]), S.rz(s[3] if s[0] == "box" else 0.0)


def look(mode, scene=STRETCHED):
    vo = W.Diagnostic(ColourCamera(scene), TASK)
    vo.mode, vo.sim = W.MODES[mode], Truth(scene)
    st, rec = vo.look()
    assert st is not None
    return vo, st, rec


# ------------------------------------------------------------------------------------------------------------ rotations
def test_geodesic_angle_is_the_angle_of_the_relative_rotation_and_not_a_yaw_subtraction():
    assert S.geodesic(S.rz(0.2), S.rz(0.5)) == pytest.approx(0.3)
    assert S.geodesic(S.rz(3.0), S.rz(-3.0)) == pytest.approx(2 * np.pi - 6.0)       # across the wrap: 16 degrees, not 344
    tip = np.array([[1.0, 0, 0], [0, np.cos(0.4), -np.sin(0.4)], [0, np.sin(0.4), np.cos(0.4)]])
    assert S.geodesic(np.eye(3), tip) == pytest.approx(0.4) and S.tilt(tip) == pytest.approx(0.4)      # a tilt is an orientation error with no yaw in it
    assert S.geodesic(S.rz(0.7) @ tip, S.rz(0.7) @ tip) == pytest.approx(0.0, abs=1e-7)


def test_symmetry_aware_error_uses_only_the_groups_rotations():
    a, b = S.rz(0.1), S.rz(0.1 + np.pi / 2 + 0.05)
    assert S.geodesic(a, b) == pytest.approx(np.pi / 2 + 0.05)
    assert S.geodesic_mod(a, b, 4) == pytest.approx(0.05)
    assert S.geodesic_mod(a, b, 2) == pytest.approx(np.pi / 2 - 0.05)                # a half-turn group does not excuse a quarter turn
    assert S.geodesic_mod(a, b, 1) == pytest.approx(S.geodesic(a, b))


# ------------------------------------------------------------------------------------------------------------ mechanism
def test_a_square_box_seen_longer_on_one_side_is_reported_a_quarter_turn_off_by_the_baseline():
    vo, st, rec = look("contained")
    assert vo.period[2] == pytest.approx(np.pi)                                      # the observer took it for a rectangle: fitted sides 6 mm apart
    Rt, Re = S.rz(L_YAW), S.rz(st[2][2])
    assert S.geodesic(Rt, Re) > np.radians(80) and S.geodesic_mod(Rt, Re, 4) < np.radians(5)
    fit = rec["objects"][2]["cluster"]["rect_yaw"]
    assert S.geodesic_mod(S.rz(L_YAW), S.rz(fit), 4) < np.radians(5)                 # the fitted rectangle itself is aligned with the box's edges
    assert abs(S.wrap(vo.goal_yaw[2] - st[2][2])) > K35.DEST_YAW + R41.TURN_TOL_RAD      # the turn it implies is larger than any turn a task asks for
    assert vo.period[1] == pytest.approx(np.pi / 2) and S.geodesic(S.rz(0.3), S.rz(st[1][2])) < np.radians(5)     # the medium cube next to it is fine


def test_the_same_box_at_true_proportions_is_reported_correctly_by_the_baseline():
    vo, st, _ = look("contained", BASE)
    assert vo.period[2] == pytest.approx(np.pi / 2) and S.geodesic(S.rz(L_YAW), S.rz(st[2][2])) < np.radians(5)


def test_the_quarter_turn_fold_and_the_oracle_yaw_both_remove_it_and_only_the_oracle_reads_truth():
    for mode in ("quarter", "oracle_yaw", "oracle_xy_yaw"):
        _, st, _ = look(mode)
        assert S.geodesic(S.rz(L_YAW), S.rz(st[2][2])) < np.radians(5), mode
    _, st, _ = look("oracle_xy")                                                     # position alone does not
    assert S.geodesic(S.rz(L_YAW), S.rz(st[2][2])) > np.radians(80)
    assert np.hypot(st[2][0] - L_AT[0], st[2][1] - L_AT[1]) < 1e-9
    assert W.MODES["quarter"] == (False, False, True) and W.MODES["contained"] == (False, False, False)


def test_the_baseline_condition_is_the_baseline_observer():
    for scene in (BASE, STRETCHED):
        vo = C.Contained(ColourCamera(scene), TASK)
        st0, rec0 = vo.look()
        _, st1, rec1 = look("contained", scene)
        assert st0 == st1 and [o["status"] for o in rec0["objects"]] == [o["status"] for o in rec1["objects"]]
        assert "f064" in rec1 and "f064" not in rec0
    own = {k for k, v in vars(W.Diagnostic).items() if not k.startswith("__")}
    assert own == {"mode", "sim", "_state", "look"}


def test_the_fold_changes_nothing_where_the_observer_already_folds_by_a_quarter_turn():
    _, st0, _ = look("contained", BASE)
    _, st1, _ = look("quarter", BASE)
    assert st0 == st1


# ----------------------------------------------------------------------------------------------- evaluator, as it is
def _placed(**kw):
    d = {"released": True, "lifted": True, "reached_region_grasped": True, "hand_clear": True, "release_height_m": 0.002, "release_xy_err_m": 0.003, "final_xy_err_m": 0.003, "final_yaw_err_rad": 0.01, "final_height_err_m": 0.0,
         "upright": True, "post_release_move_m": 0.0, "radius_m": 0.02}
    return K35.place_outcome({**d, **kw})


def test_the_placement_predicates_are_unchanged_and_have_no_symmetry():
    assert (K35.PLACE_YAW_TOL_RAD, K35.PLACE_HEIGHT_TOL_M, K35.UPRIGHT_MIN, K35.REGION_RADIUS_M, K35.STABLE_MOVE_M) == (pytest.approx(np.radians(15)), 0.005, 0.98, 0.02, 0.002)
    assert (S.YAW_TOL_RAD, S.HEIGHT_TOL_M, S.UPRIGHT_MIN, S.RADIUS_M, S.STABLE_MOVE_M) == (K35.PLACE_YAW_TOL_RAD, K35.PLACE_HEIGHT_TOL_M, K35.UPRIGHT_MIN, K35.REGION_RADIUS_M, K35.STABLE_MOVE_M)
    assert _placed()["success"]
    q = _placed(final_yaw_err_rad=np.pi / 2)                                         # a quarter turn off, everything else right
    assert not q["success"] and q["failure_class"] == "4 placement alignment error" and q["stages"] == {"transport": True, "placement": False, "release": True, "stable": False}
    t = _placed(upright=False)                                                       # tilted past the limit, everything else right: the catch-all class
    assert not t["success"] and t["failure_class"] == "6 unstable final placement"
    src = inspect.getsource(K35.place_outcome)
    assert "period" not in src and "symmetry" not in src


def test_episode_goal_predicate_checks_true_yaw_for_every_object_without_symmetry():
    import v2_f047_worker as F47
    src = inspect.getsource(F47.UModel.satisfied) if hasattr(F47, "UModel") else inspect.getsource(F47.Model.satisfied)
    assert "SATISFIED_YAW" in src and "period" not in src and "SHAPE" not in src
    assert (F47.SATISFIED_M, F47.SATISFIED_YAW) == (K35.REGION_RADIUS_M, K35.PLACE_YAW_TOL_RAD)
    assert R41.SYM_SIDE_TOL_M == S.SIDE_TOL_M == 0.005 and R41.symmetry_order("box", [0.0238, 0.0300, 0.02]) == 2 and R41.symmetry_order("box", [0.02385, 0.0246, 0.02]) == 4


# -------------------------------------------------------------------------------------------------------------- hygiene
def test_diagnostic_truth_stays_in_the_diagnostic_worker_and_nothing_frozen_is_edited():
    src = (ROOT / "v2_f064_worker.py").read_text()
    assert "true_pose" in src
    assert "true_pose" not in (ROOT / "v2_f063_observer.py").read_text() and "f064" not in (ROOT / "v2_f063_observer.py").read_text()
    p = ROOT / "docs" / "v2_f064" / "protocol.json"
    if p.exists():
        pr = json.loads(p.read_text())
        assert set(pr["conditions"]) == set(W.MODES) | {"F"} and pr["classification"]["classes"] == S.CLASSES
        for f, h in pr["implementation_sha256"].items():
            assert S.sha(ROOT / f) == h, f
