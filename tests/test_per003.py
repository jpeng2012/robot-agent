"""PER003: truth-free shank validity checks, feature-specific camera selection, and the separation of development
data, protected sets and scoring truth. numpy lives in the simulator's interpreter, so the numeric part runs there."""
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VP = ROOT.parent / "external/vabar_study/VABAR/.venv/bin/python"
CODE = r"""
import json, per003_reliable as R, per003_render as P, per002_eval_render as E2, per002_render as D
good = {"width_px": 6.0, "rod_points": 200, "occupied_fraction": 0.95, "radius_over_halfwidth": 0.9, "sin_view": 0.8, "tip_farther_from_support": True, "far_gap_ratio": 0.05,
        "tip_blocked": False, "occluded_fraction": 0.0, "open_fraction": 0.02, "outside_fraction": 0.02, "cos_axis_support_normal": 1.0}
out = {"good": R.shank_validity(good, False), "known_ignores_radius_ratio": R.shank_validity({**good, "radius_over_halfwidth": 9.0}, True)[0]}
bad = {"coarse": {"width_px": 1.5}, "degenerate": {"radius_over_halfwidth": float("inf"), "rod_points": 0}, "wrong_end": {"tip_farther_from_support": False}, "fragment": {"far_gap_ratio": 0.7}, "hidden_tip": {"tip_blocked": True},
       "occluded": {"occluded_fraction": 0.5}, "end_on": {"sin_view": 0.1}, "gaps": {"occupied_fraction": 0.4}, "nan": {"width_px": float("nan")}}
out["bad"] = {k: R.shank_validity({**good, **v}, False)[0] for k, v in bad.items()}
nosup = {k: v for k, v in good.items() if k not in ("tip_farther_from_support", "far_gap_ratio", "cos_axis_support_normal")}
out["no_support"] = R.shank_validity(nosup, False)
def cam(mm, ring_ok, hook_avail, hook_valid, hole=50):
    return {"rings": {"w": {"cheap": {"px": 100, "m_per_px": mm, "hole_px": hole}, "unknown": {"available": ring_ok}}}, "hooks": {"h": {"cheap": {"px": 100, "m_per_px": mm}, "unknown": {"available": hook_avail, "valid": hook_valid}}}}
cams = {"fine_bad": cam(0.0003, False, True, False), "mid_ok": cam(0.0005, True, True, True), "coarse_ok": cam(0.001, True, True, True), "nohole": cam(0.0001, True, False, False, hole=0)}
out["select"] = R.select_unit(cams, "w", "h", "unknown")
out["select_unchecked"] = R.select_unit(cams, "w", "h", "unknown", checked=False)
key = lambda p: json.dumps(p, default=float)
old = {key(p) for _, p in D.SETS["development"]["scenes"] if p} | {key(p) for s in E2.STRATA.values() for _, ps in s["scenes"] for p in ps.values()}
new = {n: [key(p) for _, ps in P.SETS[n]["scenes"] for p in ps.values() if p is not None] for n in ("D1", "D2", "E1", "E2")}
out["reuses_per002_pose"] = any(k in old for v in new.values() for k in v)
out["sets_share_a_pose"] = any(set(new[a]) & set(new[b]) for a in new for b in new if a < b)
eyes = lambda n: {tuple(c["eye"]) for c in P.SETS[n]["cameras"].values()}
old_eyes = {tuple(c["eye"]) for c in list(D.EXTRA_CAMERAS.values()) + list(E2.FIXED.values())}
out["camera_reuse"] = bool((eyes("D1") | eyes("D2") | eyes("E1") | eyes("E2")) & old_eyes) or any(eyes(a) & eyes(b) for a in ("D1", "D2", "E1", "E2") for b in ("D1", "D2", "E1", "E2") if a < b)
out["counts"] = {n: [len(P.SETS[n]["scenes"]), len(P.SETS[n]["cameras"])] for n in ("D1", "D2", "E1", "E2")}
out["thresholds"] = {k: v for k, v in R.THRESHOLDS.items() if v is not None}
print("RESULT" + json.dumps(out))
"""


@pytest.fixture(scope="module")
def o():
    if not VP.exists():
        pytest.skip("simulator interpreter not installed")
    r = subprocess.run([str(VP), "-c", CODE], cwd=str(ROOT), capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
    assert lines, (r.stderr + r.stdout)[-2000:]
    return json.loads(lines[0][6:])


def test_a_well_observed_rod_is_valid_and_every_failure_class_is_refused_with_a_reason(o):
    assert o["good"] == [True, []]
    assert not any(o["bad"].values()), o["bad"]                      # coarse, degenerate, wrong end, fragment, hidden tip, occluded, end-on, gaps, NaN
    assert o["no_support"][0] is False and "support plane" in o["no_support"][1][0]


def test_the_radius_cross_check_belongs_to_the_unknown_dimension_condition_only(o):
    assert o["known_ignores_radius_ratio"] is True


def test_selection_takes_the_finest_usable_camera_per_feature_and_counts_expensive_calls(o):
    s = o["select"]
    assert (s["ring_camera"], s["hook_camera"]) == ("mid_ok", "mid_ok")       # the finest shank view is invalid and is skipped; a view with no enclosed hole is never tried for the ring
    assert (s["ring_calls"], s["hook_calls"], s["ring_candidates"]) == (2, 3, 3)
    assert o["select_unchecked"]["hook_camera"] == "fine_bad"                # without the checks the finest available estimate is taken, valid or not


def test_development_and_protected_sets_are_new_and_disjoint(o):
    assert not o["reuses_per002_pose"] and not o["sets_share_a_pose"] and not o["camera_reuse"]
    assert o["counts"] == {"D1": [10, 31], "D2": [10, 31], "E1": [12, 31], "E2": [8, 28]}      # scenes, declared cameras (the task's own cameras come on top)


def test_the_thresholds_are_the_ones_selected_on_d1(o):
    assert o["thresholds"] == {"min_width_px": 2.5, "min_rod_points": 25, "min_occupied_fraction": 0.7, "radius_over_halfwidth": [0.5, 1.4], "min_sin_view": 0.4, "require_support_plane": True, "require_tip_farther_from_support": True,
                               "max_far_gap_ratio": 0.4, "forbid_tip_blocked": True, "max_occluded_fraction": 0.15, "max_open_fraction": 0.1, "max_outside_fraction": 0.1}


def test_estimation_side_never_reads_the_truth_and_protected_sets_are_guarded():
    for f in ("per003_reliable.py", "per003_estimate.py"):
        code = (ROOT / f).read_text().split('"""', 2)[2]
        assert "truth.json" not in code and "per003_score" not in code and "per002_score" not in code and "robosimstudio" not in code, f
    assert "truth.json" in (ROOT / "per003_score.py").read_text()
    src = (ROOT / "per003_render.py").read_text()
    assert 'if name in PROTECTED and not (PROTOCOL.exists() and json.loads(PROTOCOL.read_text()).get("status") == "FROZEN")' in src
    assert not (ROOT / "docs/per003/evaluation_protocol.json").exists() or json.loads((ROOT / "docs/per003/evaluation_protocol.json").read_text())["status"] == "FROZEN"
    assert not (ROOT / "traces/per003/E1").exists() or (ROOT / "docs/per003/evaluation_protocol.json").exists()


# ---- protected evaluation: criteria, intervals and bounded selection (definitions frozen with the protocol)
EVAL_CODE = r"""
import json, per003_eval_score as X
def cam(mm, avail, valid, s=0.1, why=("width_px below 2.5",)):
    return {"hooks": {"h": {"cheap": {"px": 50, "m_per_px": mm}, "seconds": {"unknown": s}, "unknown": {"available": avail, "valid": valid, "invalid_because": list(why)}}}}
cams = {f"c{i}": cam(0.0001 * (i + 1), True, i == 3) for i in range(6)}
out = {"cp": [X.cp(0, 18), X.cp(7, 10), X.cp(0, 0)], "budgets": list(X.BUDGETS)}
out["sel"] = {str(b): {k: X.select_shank(cams, "h", "unknown", b)[k] for k in ("camera", "rank", "calls", "termination")} for b in X.BUDGETS}
out["latency"] = round(X.select_shank(cams, "h", "unknown", None)["latency_s"], 3)
out["none"] = X.select_shank({}, "h", "unknown", 3)["termination"]
out["allbad"] = X.select_shank({k: cam(0.001, True, False) for k in "ab"}, "h", "unknown", None)["termination"]
rows = [{"available": True, "valid": v, "catastrophic": c, "inaccurate": i, "hook": "h", "camera": f"c{n}", "scene": "u1"} for n, (v, c, i) in enumerate([(True, False, False)] * 19 + [(True, False, True)] + [(False, True, True)] * 5 + [(False, False, False)] * 60)]
est = {"u1": {"c0": cam(0.001, True, True)}, "p1": {"c0": cam(0.001, True, False)}}
bud = {"all": {"relative_declared_mm": None, "units_with_a_pair": None, "pairs_above_10mm": 0, "relative_median_interval_95_scene_bootstrap": None, "relative_p95_interval_95_scene_bootstrap": None, "scenes_contributing_pairs": 0}}
c = X.criteria(rows, bud, {"pair": {}, "hooks": ["h"]}, est, "unknown")
out["crit"] = {"applicable": c["applicable"], "failed": c["failed"], "r1": [c["R1"]["inaccurate"]["count"], c["R1"]["inaccurate"]["of"], c["R1"]["met"]], "r5": [c["R5"]["accurate_S0_estimates_kept"]["count"], c["R5"]["accurate_S0_estimates_kept"]["of"]],
               "r3": [c["R3"]["unoccluded_scene_hook_targets"]["count"], c["R3"]["unoccluded_scene_hook_targets"]["of"]]}
print("RESULT" + json.dumps(out))
"""


@pytest.fixture(scope="module")
def ev():
    if not VP.exists():
        pytest.skip("simulator interpreter not installed")
    r = subprocess.run([str(VP), "-c", EVAL_CODE], cwd=str(ROOT), capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
    assert lines, (r.stderr + r.stdout)[-2000:]
    return json.loads(lines[0][6:])


def test_bounded_selection_is_a_prefix_of_the_exhaustive_ranking(ev):
    assert ev["budgets"] == [1, 3, 5, 10, None]
    assert ev["sel"]["1"] == {"camera": None, "rank": None, "calls": 1, "termination": "budget exhausted, none valid"} and ev["sel"]["3"]["calls"] == 3 and ev["sel"]["3"]["camera"] is None
    assert ev["sel"]["5"] == ev["sel"]["10"] == ev["sel"]["None"] == {"camera": "c3", "rank": 4, "calls": 4, "termination": "valid estimate found"}      # the same camera once the budget reaches its rank
    assert ev["latency"] == 0.4 and ev["none"] == "no camera sees the hook" and ev["allbad"] == "every ranked camera tried, none valid"


def test_criteria_use_the_frozen_denominators_and_exact_intervals(ev):
    assert ev["cp"][0] == [0.0, 0.1853] and ev["cp"][1] == [0.3475, 0.9333] and ev["cp"][2] is None                   # zero of 18 still allows a rate of 18.5%
    c = ev["crit"]
    assert c["applicable"] == ["R1", "R3", "R5"]                        # a shank-only set has no ring-to-tip criteria
    assert c["r1"] == [1, 20, True]                                     # 1 inaccurate of 20 valid is exactly 5%
    assert c["r5"] == [19, 79] and c["r3"] == [1, 1] and c["failed"] == ["R5"]      # 19 of 79 accurate kept: below 25%
