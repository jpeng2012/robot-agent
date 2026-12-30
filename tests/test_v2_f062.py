"""V2-F062: the diagnostic's own pieces. No simulator episode and no policy is run here."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("robosuite")

import v2_f062_study as S  # noqa: E402
import v2_f062_worker as W  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
XML = """<mujoco><worldbody>
 <camera name="cam" pos="0 -1 0.3" xyaxes="1 0 0 0 0.29 0.96" fovy="45"/>
 <camera name="away" pos="0 -1 0.3" xyaxes="-1 0 0 0 0.29 -0.96" fovy="45"/>
 <geom name="table" type="plane" size="2 2 0.1" group="1"/>
 <body name="obj_a" pos="0 0 0.03"><freejoint/><geom name="a" type="box" size="0.03 0.03 0.03" group="1"/></body>
 <body name="obj_b" pos="0.3 0 0.03"><freejoint/><geom name="b" type="box" size="0.03 0.03 0.03" group="1"/></body>
 <body name="robot0_link" pos="{x} -0.2 0.1"><geom name="r" type="box" size="0.1 0.01 0.2" group="1"/></body>
 <body name="hidden" pos="0.3 -0.2 0.1"><geom name="h" type="box" size="0.1 0.01 0.2" group="3"/></body>
</worldbody></mujoco>"""


def _sim(x):
    m = mujoco.MjModel.from_xml_string(XML.format(x=x))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(_model=m), data=SimpleNamespace(_data=d))), bids={"obj_a": m.body("obj_a").id, "obj_b": m.body("obj_b").id})


def test_visibility_sees_a_free_object_and_reports_the_robot_in_the_way():
    v = W.visibility(_sim(5.0), ["obj_a", "obj_b"], cameras=["cam"])
    for o in ("obj_a", "obj_b"):
        n = v[o]["cam"]
        assert n["samples"] > 20 and n["seen"] == n["samples"] and n["in_image"] == n["samples"], n
    v = W.visibility(_sim(0.0), ["obj_a", "obj_b"], cameras=["cam"])
    assert v["obj_a"]["cam"]["seen"] == 0 and set(v["obj_a"]["cam"]["blocked_by"]) == {"robot"}
    assert v["obj_b"]["cam"]["seen"] == v["obj_b"]["cam"]["samples"]      # a geom of a group the cameras do not draw blocks nothing


def test_visibility_separates_out_of_view_from_blocked():
    n = W.visibility(_sim(5.0), ["obj_a"], cameras=["away"])["obj_a"]["away"]
    assert n["samples"] > 20 and n["in_image"] == 0 and n["seen_in_image"] == 0


def test_visibility_reads_only():
    sim = _sim(0.0)
    d = sim.env.sim.data._data
    q, t = d.qpos.copy(), d.time
    W.visibility(sim, ["obj_a", "obj_b"], cameras=["cam", "away"])
    assert np.array_equal(q, d.qpos) and d.time == t


def _move(**kw):
    m = {"name": "ice_cube_l", "candidate": "c", "grasped": True, "complete": True, "stop": None, "steps": 150, "harness_aim_error_m": 0.002, "decided_on": {"look": 0, "status": "accepted"},
         "held": {"error_yaw_rad": 0.0, "object_moved_in_grasp_m": 0.001}, "skill_b": {"reason": None, "final_xy_err_m": 0.004, "final_yaw_err_rad": 0.01, "upright": True}}
    m.update(kw)
    return m


def _episode(yaw, **kw):
    return {"looks": {"fixed@nominal": [{"error": [{"object": "ice_cube_l", "xy_m": 0.002, "yaw_rad_modulo_symmetry": yaw}]}]}, "moves": [_move(**kw)]}


def test_move_reading_flags_a_quarter_turn_of_the_estimate():
    e = _episode(1.55, complete=False)
    r = S.move_reading(e, "fixed@nominal", e["moves"][0])
    assert r["yaw_flip"] and r["look_yaw_error_rad"] == 1.55 and S.failed_move(e["moves"][0])
    e = _episode(0.04)
    assert not S.move_reading(e, "fixed@nominal", e["moves"][0])["yaw_flip"] and not S.failed_move(e["moves"][0])
    assert S.failed_move(_move(stop="joint margin (joint 7)")) and S.failed_move(_move(grasped=False))


def test_look_class_from_the_row():
    base = {"both_look_alikes_displaced": False}
    o = {"status": "predicted", "why": ["footprint"], "needed": True, "cluster_under_the_true_object": True}
    assert S.look_class_recorded({**base, "objects": [o]}) == "pose estimation failure"
    assert S.look_class_recorded({**base, "objects": [{**o, "status": "ambiguous"}]}) == "identity ambiguity"
    assert S.look_class_recorded({"both_look_alikes_displaced": True, "objects": [o]}) == "identity ambiguity"
    assert S.look_class_recorded({**base, "objects": [{**o, "cluster_under_the_true_object": False}]}).startswith("no cluster")
    other = {"status": "lost", "why": ["missing"], "needed": False, "cluster_under_the_true_object": False}
    assert S.look_class_recorded({**base, "objects": [other, o]}) == "pose estimation failure"     # the needed object decides


def test_strata_and_classes_are_the_protocol_s():
    assert sum(S.STRATA.values()) == 60 and S.REPS == 3
    assert list(S.PLACEMENT_CLASSES) == list("ABCDEF") and len(S.LOOK_CLASSES) == 8
    assert set(S.IDENTITY_CASES) == {"twin_swap_582031", "twin_cycle_582116", "twin_crowded_582218"}
    p = ROOT / "docs" / "v2_f062" / "protocol.json"
    if p.exists():
        P = json.loads(p.read_text())
        c = P["definitions"]["constants"]
        assert c["YAW_FLIP_RAD"] == S.YAW_FLIP_RAD and c["AIM_M"] == S.AIM_M and c["SEEN_MIN"] == S.SEEN_MIN and c["PLACED_M"] == S.PLACED_M
        assert P["runs"]["policy_repetitions"]["repetitions"] == S.REPS and "at most three policy servers" in P["runs"]["concurrency"]


def test_the_run_script_never_starts_more_than_three_policy_servers():
    phases = S.RUN_SH.split("wait $pids")
    assert len(phases) == 3
    for ph in phases[:2]:
        policy = sum(("scripted=1" not in ln) * (3 if ln.strip().startswith("for k in 0 1 2") else 1) for ln in ph.splitlines() if "job " in ln and "&" in ln and not ln.strip().startswith(("#", "job()")))
        assert 1 <= policy <= 3, ph
    assert "PYTHONFAULTHANDLER=1" in S.RUN_SH and "kill -ABRT" in S.RUN_SH


def test_the_subset_is_the_recorded_one():
    p = ROOT / "docs" / "v2_f062" / "tasks.json"
    if not p.exists():
        pytest.skip("no task selection recorded")
    T = json.loads(p.read_text())
    ids = [i for v in T["subset"].values() for i in v]
    assert len(ids) == len(set(ids)) == T["subset_tasks"] == 60
    assert {k: len(v) for k, v in T["subset"].items()} == S.STRATA
    assert set(S.IDENTITY_CASES) <= set(T["subset"]["identity"]) and len(T["inner_tasks"]) == 12


def test_the_worker_only_runs_the_baseline():
    with pytest.raises(AssertionError):
        W.run(None, {"objects": []}, "sized@nominal", None, None)
