"""PER003-C cache: visibility is not validity; only evidence or a notified event invalidates."""
import pytest

import per003c_cache as C


def est(tip, direction=(-1.0, 0.0, 0.0)):
    return {"axis_point": [tip[0] + 0.03, tip[1], tip[2]], "axis_direction": list(direction), "tip": list(tip), "far_end": [tip[0] + 0.06, tip[1], tip[2]], "radius": 0.0025,
            "diagnostics": {"m_per_px": 0.0004, "width_px": 12.0, "rod_points": 400, "occupied_fraction": 0.95, "sin_view": 0.8}, "radius_source": "estimated"}


A, B = (0.82, 0.0, 1.13), (0.82, 0.008, 1.135)


def test_an_entry_carries_everything_needed_to_judge_it_later():
    c = C.FeatureCache()
    e = c.offer("hook_1", "shank", 3, est(A), camera="cam_a", calibration_id="cal_1")
    assert {"identity", "feature_type", "geometry", "frame", "observed_time", "last_verified_time", "quality", "motion_model", "source", "state", "invalidation_reason", "currently_visible", "unverifiable_steps"} <= set(e)
    assert e["state"] == "valid" and e["frame"] == "world" and e["source"] == {"camera": "cam_a", "calibration_id": "cal_1", "radius_source": "estimated"} and e["observed_time"] == 3


def test_a_failed_observation_changes_visibility_and_not_validity():
    c = C.FeatureCache()
    c.offer("hook_1", "shank", 0, est(A))
    for t in (1, 2, 3):
        c.offer("hook_1", "shank", t, None)                               # occluded or refused: nothing is replaced
    e = c.get("hook_1")
    assert e is not None and e["state"] == "valid" and e["currently_visible"] is False and e["observed_time"] == 0 and e["geometry"]["tip"] == list(A)


def test_an_agreeing_observation_verifies_and_a_disagreeing_one_replaces_with_a_reason():
    c = C.FeatureCache()
    c.offer("hook_1", "shank", 0, est(A))
    c.offer("hook_1", "shank", 5, est((A[0], A[1] + 0.001, A[2])))
    assert c.get("hook_1")["last_verified_time"] == 5 and c.get("hook_1")["observed_time"] == 0
    c.offer("hook_1", "shank", 9, est(B))
    e = c.get("hook_1")
    assert e["observed_time"] == 9 and e["geometry"]["tip"] == list(B) and "contradicted by a valid observation" in e["replaced"]["invalidation_reason"]
    assert [x["event"] for x in c.log] == ["established", "verified by a valid observation", "invalidated", "re-established"]


def test_image_evidence_supports_contradicts_or_is_reported_as_unverifiable():
    v = lambda hook, occ, opn, n=40: {"hook": hook, "occluder": occ, "open": opn, "samples": n}   # noqa: E731
    c = C.FeatureCache()
    c.offer("hook_1", "shank", 0, est(A))
    assert c.evidence("hook_1", "shank", 1, {"a": v(0.9, 0.1, 0.0)}) == "supported" and c.get("hook_1")["last_verified_time"] == 1
    assert c.evidence("hook_1", "shank", 2, {"a": v(0.1, 0.9, 0.0), "b": v(0.0, 1.0, 0.0)}) == "unverifiable"       # everything is occluded
    assert c.evidence("hook_1", "shank", 3, {"a": v(0.0, 1.0, 0.0), "b": v(0.9, 0.0, 0.1, n=5)}) == "unverifiable"  # too few samples to count
    assert c.get("hook_1")["unverifiable_steps"] == 2 and c.get("hook_1")["state"] == "valid"
    assert c.evidence("hook_1", "shank", 4, {"a": v(0.2, 0.2, 0.6)}) == "contradicted"
    assert c.get("hook_1") is None and c.peek("hook_1")["state"] == "needs_revalidation" and "not where the cache puts it" in c.peek("hook_1")["invalidation_reason"]
    c.offer("hook_1", "shank", 6, est(B))
    assert c.get("hook_1")["geometry"]["tip"] == list(B) and c.log[-1]["event"] == "re-established"


def test_cameras_that_disagree_stop_the_cache_from_serving():
    c = C.FeatureCache()
    c.offer("hook_1", "shank", 0, est(A))
    assert c.evidence("hook_1", "shank", 1, {"a": {"hook": 0.9, "occluder": 0.0, "open": 0.1, "samples": 40}, "b": {"hook": 0.1, "occluder": 0.0, "open": 0.9, "samples": 40}}) == "contradicted"


def test_notified_events_require_revalidation_only_where_they_apply():
    c = C.FeatureCache()
    c.offer("hook_1", "shank", 0, est(A), camera="cam_a", calibration_id="cal_1")
    c.offer("hook_2", "shank", 0, est(B), camera="cam_b", calibration_id="cal_1")
    assert c.notify("calibration_changed", 1, camera="cam_a") == [("hook_1", "shank")] and c.get("hook_1") is None and c.get("hook_2") is not None
    assert c.notify("physical_disturbance", 2, identity="hook_2") == [("hook_2", "shank")] and c.peek("hook_2")["invalidation_reason"] == "physical disturbance"
    c.offer("hook_1", "shank", 3, est(A))
    assert c.notify("identity_changed", 4, identity="hook_1") == [("hook_1", "shank")]
    with pytest.raises(ValueError):
        c.notify("simulator_says_it_moved", 5)


def test_the_cache_never_reads_simulator_state_or_truth():
    src = open(C.__file__).read().split('"""', 2)[2]
    assert all(w not in src for w in ("truth", "robosimstudio", "vabar", "body_q", "shape_transform", "numpy"))


# ---- runner pieces, ring wrapper and guards (numpy lives in the simulator's interpreter)
import json  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VP = ROOT.parent / "external/vabar_study/VABAR/.venv/bin/python"
CODE = r"""
import json, numpy as np
import per003c_run as X, per003r_ring as G, per003r_render as RR, per003c_render as Q, per003_render as P, per002_eval_render as E2, per002_render as D
# a rod along -x at depth 0.5 m in front of a camera looking down +z; label 7 on a horizontal band of pixels
K = np.array([[800.0, 0, 320], [0, 800.0, 180], [0, 0, 1]]); T = np.eye(4)
depth = np.full((360, 640), 0.9); seg = np.zeros((360, 640), int)
seg[178:183, 240:336] = 7; depth[178:183, 240:336] = 0.4975
geom = {"far_end": [0.01, 0.0, 0.5], "tip": [-0.05, 0.0, 0.5]}
out = {"on": X.axis_view(geom, depth, seg, 7, K, T)}
moved = {"far_end": [0.01, 0.02, 0.5], "tip": [-0.05, 0.02, 0.5]}
out["moved"] = X.axis_view(moved, depth, seg, 7, K, T)
occ = depth.copy(); occ[150:210, 200:400] = 0.3; seg2 = seg.copy(); seg2[150:210, 200:400] = 9
out["occluded"] = X.axis_view(geom, occ, seg2, 7, K, T)
out["relabelled"] = X.axis_view(geom, depth, seg, 8, K, T)
fr = lambda mm, ok: {"h": {"cheap": {"px": 9, "m_per_px": mm}, "seconds": {"unknown": 0.1}, "unknown": {"available": True, "valid": ok}}}
e, cam, calls, secs = X.search({"a": fr(0.001, True), "b": fr(0.0002, False), "c": fr(0.0005, True)}, "h", "unknown")
out["search"] = [cam, calls, round(secs, 2)]
good = {"hole_area_ratio": 0.6, "centroid_offset_ratio": 0.3, "largest_hole_share": 1.0, "stable_rerun_available": True, "stability_deg": 0.1, "stability_mm": 0.05, "stability_face_mm": 0.05, "wall_width_px": 2.0, "wall_points": 80, "visible_wall_m": 0.012, "wall_to_limit": 0.4}
out["ring_good"] = G.ring_validity(good, False)
flat = {**good, "wall_width_px": 0.1, "wall_points": 1, "visible_wall_m": 0.0}
out["ring_no_wall_unknown"] = G.ring_validity(flat, False)
out["ring_no_wall_known"] = G.ring_validity(flat, True)[0]
out["ring_bad"] = {k: G.ring_validity({**good, **v}, True)[0] for k, v in {"two_regions": {"largest_hole_share": 0.5}, "unstable": {"stability_deg": 4.0}, "no_rerun": {"stable_rerun_available": False}, "area": {"hole_area_ratio": 0.04}, "centroid": {"centroid_offset_ratio": 1.02}}.items()}
key = lambda p: json.dumps(p, default=float)
old = {key(p) for _, p in D.SETS["development"]["scenes"] if p} | {key(p) for s in E2.STRATA.values() for _, ps in s["scenes"] for p in ps.values()} | {key(p) for s in P.SETS.values() for _, ps in s["scenes"] for p in ps.values() if p is not None}
ring = {n: [key(p) for _, ps in s["scenes"] for p in ps.values()] for n, s in RR.SETS.items()}
out["ring_reuses_old_pose"] = any(k in old for v in ring.values() for k in v)
out["ring_sets_share_pose"] = any(set(ring[a]) & set(ring[b]) for a in ring for b in ring if a < b)
eyes = lambda cs: {tuple(c["eye"]) for c in cs.values()}
old_eyes = eyes(D.EXTRA_CAMERAS) | eyes(E2.FIXED) | set().union(*[eyes(s["cameras"]) for s in P.SETS.values()])
new = {**{n: eyes(s["cameras"]) for n, s in RR.SETS.items()}, **{n: eyes(s["cameras"]) for n, s in Q.SEQUENCES.items()}}
out["camera_reuse"] = any(v & old_eyes for v in new.values()) or any(new[a] & new[b] for a in new for b in new if a < b)
out["counts"] = {"ring": {n: len(s["scenes"]) for n, s in RR.SETS.items()}, "seq": {n: len(s["steps"]) for n, s in Q.SEQUENCES.items()}, "protected": [list(RR.PROTECTED), list(Q.PROTECTED)]}
out["ring_thresholds"] = {k: v for k, v in G.THRESHOLDS.items() if v is not None}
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


def test_image_evidence_separates_present_absent_hidden_and_relabelled(o):
    assert o["on"]["hook"] > 0.9 and o["moved"]["open"] > 0.9 and o["occluded"]["occluder"] > 0.9
    assert o["relabelled"]["open"] > 0.9                                # the rod is there but no longer answers to the label: evidence against, not for
    assert o["search"] == ["c", 2, 0.2]                                 # finest view invalid, next finest valid: two calls


def test_ring_without_a_visible_wall_gets_no_centre_unless_the_thickness_is_declared(o):
    assert o["ring_good"] == [True, [], True]
    ok, why, thick = o["ring_no_wall_unknown"]
    assert ok is False and thick is False and why[0].startswith("thickness not observable")
    assert o["ring_no_wall_known"] is True and not any(o["ring_bad"].values())


def test_new_sets_and_sequences_are_disjoint_from_everything_before_and_protected_ones_are_guarded(o):
    assert not o["ring_reuses_old_pose"] and not o["ring_sets_share_pose"] and not o["camera_reuse"]
    assert o["counts"]["protected"] == [["RE1", "RE2"], ["QE1", "QE2"]] and o["counts"]["seq"] == {"Q1": 30, "Q2": 30, "QE1": 30, "QE2": 30}
    for f, proto, dirs in (("per003r_render.py", "docs/per003r/evaluation_protocol.json", ("traces/per003r/RE1", "traces/per003r/RE2")), ("per003c_render.py", "docs/per003c/evaluation_protocol.json", ("traces/per003c/QE1", "traces/per003c/QE2"))):
        assert "PROTECTED and not (PROTOCOL.exists()" in (ROOT / f).read_text()
        frozen = (ROOT / proto).exists() and json.loads((ROOT / proto).read_text()).get("status") == "FROZEN"
        assert not (ROOT / proto).exists() or frozen                     # a protocol file is either absent or frozen
        assert frozen or not any((ROOT / d).exists() for d in dirs)      # protected data exists only after its freeze


def test_ring_thresholds_are_the_ones_selected_on_the_selection_sets(o):
    assert o["ring_thresholds"] == {"hole_area_ratio": [0.1, 1.3], "max_centroid_offset_ratio": 0.9, "min_largest_hole_share": 0.9, "require_stable_rerun": True, "max_stability_deg": 1.5, "max_stability_mm": 0.5, "min_wall_width_px": 0.5}


def test_estimation_sides_never_read_the_truth():
    for f in ("per003r_ring.py", "per003r_estimate.py", "per003c_run.py"):
        code = (ROOT / f).read_text().split('"""', 2)[2]
        assert "truth" not in code and "per002_score" not in code and "robosimstudio" not in code and "shape_transform" not in code, f


def test_development_datasets_on_this_machine_are_complete_and_no_protected_one_exists():
    if not VP.exists() or not (ROOT / "traces/per003r/RA1").exists():
        pytest.skip("simulator interpreter or development renders not on this machine (traces/ is not committed)")
    r = subprocess.run([str(VP), "per003_dataset_check.py"], cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0 and "INCOMPLETE" not in r.stdout and "RENDERED BEFORE A FREEZE" not in r.stdout, r.stdout[-1500:]


RING_EVAL = r"""
import json, per003r_eval_score as X
row = lambda scene, w, cam, avail, valid, ctr=0.2, nrm=0.1, along=0.1: {"scene": scene, "wrench": w, "camera": cam, "available": avail, "valid": valid, "ctr": ctr, "nrm": nrm, "along": along,
                                                                         "inaccurate": bool(ctr > 2 or nrm > 5), "catastrophic": bool(ctr > 5 or nrm > 15)}
rows = [row("t1", "w", f"c{i}", True, True) for i in range(19)] + [row("t1", "w", "c19", True, True, ctr=2.5)] + [row("t2", "w", f"c{i}", True, False) for i in range(6)] + [row("t2", "w", "c9", True, False, ctr=9.0, along=9.0)] + [row("t3", "w", "c0", False, False)]
c = X.criteria(rows, False)
print("RESULT" + json.dumps({"applicable": c["applicable"], "failed": c["failed"], "q1": [c["Q1"]["inaccurate"]["count"], c["Q1"]["inaccurate"]["of"]], "q2": [c["Q2"]["accurate_estimates_kept"]["count"], c["Q2"]["accurate_estimates_kept"]["of"]],
                             "q3": [c["Q3"]["units_with_any_estimate_that_keep_a_valid_one"]["count"], c["Q3"]["units_with_any_estimate_that_keep_a_valid_one"]["of"], c["Q3"]["of_all_units"]["of"]], "known": X.criteria(rows, True)["applicable"]}))
"""


def test_ring_evaluation_criteria_use_the_frozen_denominators():
    if not VP.exists():
        pytest.skip("simulator interpreter not installed")
    r = subprocess.run([str(VP), "-c", RING_EVAL], cwd=str(ROOT), capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
    assert lines, (r.stderr + r.stdout)[-1500:]
    c = json.loads(lines[0][6:])
    assert c["applicable"] == ["Q1", "Q2", "Q3", "Q4", "Q5"] and c["known"] == ["Q1", "Q2", "Q3", "Q4"]      # the along-axis criterion belongs to unknown thickness
    assert c["q1"] == [1, 20] and c["q2"] == [19, 25]                   # 1 inaccurate of 20 valid is exactly 5%; 19 of 25 accurate kept is 76%
    assert c["q3"] == [1, 2, 3] and c["failed"] == ["Q3"]               # units with any estimate: 2, of which 1 keeps a valid one; a third unit has none
