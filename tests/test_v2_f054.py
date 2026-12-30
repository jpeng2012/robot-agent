"""V2-F054: the confirmation's frozen protocol and its analysis (no simulator)."""
import hashlib
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f053_study as S53  # noqa: E402
import v2_f053_worker as W  # noqa: E402
import v2_f054_study as S  # noqa: E402


def test_only_the_two_observers_are_compared_with_the_nominal_clearance_check():
    conds = set(S.PHASE_1) | set(S.RUN_1) | set(S.RUN_2)
    assert {c.split("@")[0] for c in conds} == {"oracle", "f052", "calib"}
    assert W.VARIANTS["f052"] == ("f052", "nominal") and W.VARIANTS["calib"] == ("calib", "nominal")     # no overview look, no clearance margin
    assert S.RUN_2 == ["f052@nominal", "calib@nominal"]


def test_the_tasks_are_fresh():
    used = [(500000, 500999), (S53.NEW["first"], S53.NEW["first"] + 299)]
    seeds = [S.NEW["first"] + 100 * i + j for i in range(len(S.KINDS)) for j in range(S.NEW["per_kind"])]
    assert len(set(seeds)) == 60 and not any(a <= s <= b for s in seeds for a, b in used)


def test_matched_errors_use_only_object_looks_both_observers_estimated():
    la = [{"error": [{"xy_m": 0.001}, {"xy_m": 0.300}, {}]}, {"error": [{"xy_m": 0.003}, {}, {"xy_m": 0.002}]}]
    lb = [{"error": [{"xy_m": 0.002}, {}, {"xy_m": 0.001}]}, {"error": [{"xy_m": 0.004}, {"xy_m": 0.001}, {"xy_m": 0.006}]}]
    a, b, n = S.matched(la, lb)
    assert n == 3 and a == pytest.approx(0.002) and b == pytest.approx(0.004)      # the 300 mm estimate has no partner and is left out
    assert S.matched([{"error": [{}]}], [{"error": [{"xy_m": 0.001}]}]) is None


def test_the_first_look_of_an_episode_is_classed_from_its_own_record():
    ok = {"estimated": True, "xy_m": 0.002}
    assert S.first_look({"looks": {"c": [{"error": [ok, ok]}]}}, "c") == "named"
    assert S.first_look({"looks": {"c": [{"error": [ok, {"estimated": True, "xy_m": 0.150}]}]}}, "c") == "wrong"
    assert S.first_look({"looks": {"c": [{"error": [ok, {"estimated": False}]}]}}, "c") == "abstained"
    assert S.first_look({"looks": {}}, "c") == "abstained"


def test_repeatability_counts_task_conditions_whose_two_runs_differ():
    e = lambda done, slack=0.01: {"complete": done, "steps": 600, "end": "complete" if done else "monitor stop", "decisions": [{"slack_m": slack}]}     # noqa: E731
    r1 = {"a": {"x": e(True), "y": e(True)}, "b": {"x": e(False), "y": e(True)}}
    r2 = {"a": {"x": e(True), "y": e(False)}, "b": {"x": e(True), "y": e(True, 0.02)}}
    r = S.repeatability(r1, r2, ["a", "b"], ["x", "y"])
    assert r["x"] == {"tasks": 2, "run_1": 1, "run_2": 2, "differ": 1, "run_1_only": 0, "run_2_only": 1, "first_decision_identical": 2, "end_differs": 1}
    assert r["y"]["differ"] == 1 and r["y"]["first_decision_identical"] == 1 and r["all"] == {"task_conditions": 4, "differ": 2, "share": 0.5}


def test_the_frozen_protocol_matches_the_code():
    g = S.GATES
    assert (g["A_min_error_reduction"], g["A_min_residual_reduction_hand"], g["A_min_residual_reduction_fixed"], g["A_max_usable_loss"]) == (0.10, 0.25, 0.15, 0.03)
    assert (g["B_min_gain_points"], g["B_min_gain_points_each_run"], g["B_max_loss_points_severe"]) == (10.0, 5.0, 5.0)
    assert (g["C_max_extra_abstentions"], g["C_max_coverage_loss"], g["C_max_time_ratio"], g["C_max_frames_ratio"]) == (3, 0.03, 1.5, 1.2)
    assert (g["D_max_extra_monitor_stops"], g["D_max_extra_unsafe_accepts"], g["E_max_clean_loss_tasks"], g["E_max_clean_usable_loss"]) == (2, 2, 2, 0.02)
    p = S.OUT / "protocol.json"
    if not p.exists():
        pytest.skip("protocol not frozen yet")
    frozen = json.loads(p.read_text())
    assert frozen["gates"] == json.loads(json.dumps(g)) and frozen["tasks"] == S.NEW and frozen["run_1"] == S.RUN_1 and frozen["run_2"] == S.RUN_2 and frozen["phase_1"] == S.PHASE_1
    t = json.loads((S.OUT / "tasks.json").read_text())["new"]
    f = S.TRACES / "tasks" / "new.json"
    if f.exists():
        assert hashlib.sha256(f.read_bytes()).hexdigest() == t["sha256"]
    assert not any(Path(S.ROOT / x).read_text().count("v2_f054") for x in ("v2_f053_worker.py", "v2_f053_observer.py"))     # F053's files are used as they are
