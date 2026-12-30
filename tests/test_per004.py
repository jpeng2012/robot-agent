"""PER004 observation adapter: what a program is shown per condition, explicit unavailability, matched withholding,
the cache condition's control flow, and the integrity of the frozen files the adapter builds on. No simulator."""
import hashlib
import io
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import per004_adapter as AD  # noqa: E402

RING, SHANK = "wrench_1.ring", "wrench_hook_1.shank"
SECRET_RING, SECRET_AXIS = [0.111111, 0.222222, 0.333333], [[0.8189, 0.0, 1.132716], [0.88, 0.0, 1.132716]]


def priv(mode="off", sensor=None):
    o = {"objects": {"arm0": {"type": "arm", "x": 0.0, "y": 0.0, "z": 1.0}, "wrench_1": {"type": "tool", "x": 0.7, "y": 0.0, "z": 0.73}},
         "features": {RING: {"center": list(SECRET_RING), "normal": [0.0, 0.0, 1.0], "inner_r": 0.0141}, SHANK: {"axis": [list(p) for p in SECRET_AXIS], "radius": 0.00249}},
         "goal_met": False, "done": False, "goal_feedback": {"goal.0.encloses": True, "goal.0.offset": 0.01, "goal.0.clearance": 0.002, "goal.3.distance": 0.2, "goal.1.force": 3.0, "goal.2.speed": 0.001, "held_s": 0.4},
         "per004": {"mode": mode, **(sensor or {})}}
    return o


def sensed(ring=True, shank=True, basis="current valid estimate", age=0):
    f = {}
    f[RING] = {"valid": True, "basis": "current valid estimate", "source": {"camera": "c1"}, "age": 0, "geometry": {"center": [0.7, 0.01, 0.74], "normal": [0, 0, 1], "inner_r": 0.014}} if ring else {"valid": False, "available": False, "unavailable_because": "no camera gave a valid estimate"}
    f[SHANK] = {"valid": True, "basis": basis, "source": {"camera": "c2"}, "age": age, "geometry": {"axis": [[0.819, 0.0, 1.1315], [0.879, 0.0, 1.1312]], "radius": 0.0026}} if shank else {"valid": False, "available": False, "unavailable_because": "no camera gave a valid estimate"}
    return {"features": f}


def test_g0_shows_the_privileged_geometry_with_status_and_does_not_change_the_input():
    o = priv()
    before = json.dumps(o, sort_keys=True)
    seen, missing, fault = AD.view(o, "G0")
    assert json.dumps(o, sort_keys=True) == before and missing == [] and fault is None
    assert seen["features"][RING]["center"] == SECRET_RING and seen["features"][SHANK]["axis"] == SECRET_AXIS
    assert all(k in seen["features"][r] for r in (RING, SHANK) for k in AD.STATUS_KEYS)
    assert "per004" not in seen


def test_g0v_translates_both_axis_points_by_the_declared_constant_and_nothing_else():
    seen, _, _ = AD.view(priv(), "G0v")
    for p, q in zip(seen["features"][SHANK]["axis"], SECRET_AXIS):
        assert [round(a - b, 6) for a, b in zip(p, q)] == [round(v, 6) for v in AD.VISIBLE_MINUS_DECLARED_M]
    assert seen["features"][RING]["center"] == SECRET_RING and seen["features"][SHANK]["radius"] == 0.00249
    assert AD.VISIBLE_MINUS_DECLARED_M == (0.000008, -0.000003, -0.001721)
    inv = json.loads((ROOT / "docs/per002/shank_axis_investigation.json").read_text())["frames"]["declared_minus_visible_world_mm"]
    assert [round(-v / 1000.0, 6) for v in inv] == list(AD.VISIBLE_MINUS_DECLARED_M)


@pytest.mark.parametrize("cond,mode", [("G1", "G1"), ("G2", "G2"), ("G1k", "G1"), ("G2k", "G2")])
def test_sensor_conditions_show_only_sensor_geometry(cond, mode):
    seen, missing, fault = AD.view(priv(mode, sensed(basis="cache, images supported", age=3)), cond)
    assert missing == [] and fault is None
    text = json.dumps(seen["features"])
    assert "0.111111" not in text and "1.132716" not in text                 # no privileged feature value reaches the program
    assert seen["features"][RING]["center"] == [0.7, 0.01, 0.74]
    f = seen["features"][SHANK]
    assert f["axis"][0] == [0.819, 0.0, 1.1315] and f["identity"] == SHANK and f["valid"] is True and f["basis"] == "cache, images supported" and f["age"] == 3 and f["source"] == {"camera": "c2"}


def test_unavailable_feature_has_no_geometry_and_no_substitute():
    seen, missing, fault = AD.view(priv("G1", sensed(shank=False)), "G1")
    f = seen["features"][SHANK]
    assert missing == [SHANK] and fault is None
    assert f["valid"] is False and f["available"] is False and not ({"axis", "radius", "center", "normal", "inner_r"} & set(f))
    assert "1.132716" not in json.dumps(seen["features"])
    with pytest.raises(KeyError):                                             # a program that needs it cannot compute an action from it
        f["axis"]


def test_a_feature_the_sensor_does_not_cover_is_unavailable_not_privileged():
    o = priv("G1", sensed())
    del o["per004"]["features"][RING]
    seen, missing, _ = AD.view(o, "G1")
    assert missing == [RING] and "center" not in seen["features"][RING]


def test_perception_fault_and_mode_mismatch_are_reported_not_hidden():
    assert AD.view(priv("G1", {"error": "RuntimeError: x"}), "G1")[2] == "RuntimeError: x"
    assert "not 'G2'" in AD.view(priv("G1", sensed()), "G2")[2]
    assert AD.view(priv("off"), "G1")[2]


def test_evaluator_geometry_is_withheld_identically_in_every_condition():
    shown = []
    for cond, (mode, _) in AD.CONDITIONS.items():
        seen, _, _ = AD.view(priv(mode, sensed() if mode != "off" else None), cond)
        shown.append(seen["goal_feedback"])
        assert seen["goal_met"] is False and seen["objects"]["wrench_1"]["x"] == 0.7        # retained oracle, the same in every arm
    assert all(g == {"goal.1.force": 3.0, "goal.2.speed": 0.001, "held_s": 0.4} for g in shown)


def test_feature_errors_are_measured_against_declared_and_visible_axes():
    e = AD.feature_errors(priv()["features"], AD.view(priv(), "G0v")[0]["features"])
    assert e[RING]["center_mm"] == 0.0 and e[SHANK]["tip_to_visible_mm"] == 0.0 and e[SHANK]["tip_to_declared_mm"] == pytest.approx(1.721, abs=1e-3) and e[SHANK]["axis_angle_deg"] == 0.0
    e = AD.feature_errors(priv()["features"], AD.view(priv("G1", sensed(shank=False)), "G1")[0]["features"])
    assert SHANK not in e and RING in e


class FakeServer:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def call(self, cmd, **kw):
        self.calls += 1
        return self.replies.pop(0)


def test_adapter_traces_truth_apart_from_what_is_shown_and_ends_the_episode_on_a_fault():
    trace = io.StringIO()
    srv = FakeServer([priv("G1", sensed()), {"status": "completed", "steps": 5, "observation": priv("G1", sensed(shank=False))}, {"status": "completed", "steps": 5, "observation": priv("G1", {"error": "boom"})}])
    a = AD.Adapter(srv, trace, "G1")
    first = a.call("reset", family="wrench", size=1, seed=5000)
    assert first["features"][RING]["center"] == [0.7, 0.01, 0.74] and a.missing == []
    r = a.call("execute_action", action={"skill": "wait", "objects": [], "params": [1]})
    assert a.missing == [SHANK] and a.first_missing == {"k": 1, "features": [SHANK]} and "axis" not in r["observation"]["features"][SHANK]
    assert "perception fault" in a.call("execute_action", action={})["error"] and a.fault == "boom"
    rows = [json.loads(x) for x in trace.getvalue().splitlines()]
    assert len(rows) == 3 and rows[1]["true"]["features"][SHANK]["axis"] == SECRET_AXIS and rows[1]["unavailable"] == [SHANK] and rows[0]["errors"][RING]["center_mm"] > 0


def test_classification():
    assert AD.classify({"success": True}, [], None, None) == "success"
    assert AD.classify({"success": False, "end": "program error"}, [SHANK], {"k": 9}, None) == "perception unavailable"
    assert AD.classify({"success": False, "end": "program error"}, [], {"k": 3}, None) == "program error"
    assert AD.classify({"success": False, "end": "infrastructure error: perception fault: x"}, [], None, "x") == "infrastructure or perception fault"
    assert AD.classify({"success": False, "end": "step budget"}, [], None, None) == "step budget"
    assert AD.classify({"success": False, "end": "program stopped: gave up"}, [], {"k": 2}, None).startswith("provider stopped without the goal (a feature")


def test_server_reuses_the_frozen_file_by_three_exact_substitutions():
    import per004_server as S
    src = S.FROZEN.read_text()
    assert hashlib.sha256(src.encode()).hexdigest() == S.FROZEN_SHA256
    assert len(S.SUBSTITUTIONS) == 3 and all(src.count(old) == 1 for old, _ in S.SUBSTITUTIONS)
    text = (ROOT / "per004_server.py").read_text()
    assert "op_timeout" not in text.split("class Glue")[1].split("def load")[0] and "MAX_STEPS" not in text       # limits are the frozen file's


def test_runner_serves_only_development_layouts_and_the_frozen_programs():
    import per004_run as RN
    assert RN.DEV == (5000, 5003)
    for p, f in RN.POLICIES.items():
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == RN.POLICY_SHA256[p]
    with pytest.raises(SystemExit):
        RN.run("A", "G0", first=6000, last=6000)
    with pytest.raises(SystemExit):
        RN.run("A", "G0", first=0, last=4)


def test_perception_code_reads_frames_only():
    text = (ROOT / "per004_sense.py").read_text().split('"""', 2)[2]
    for word in ("env", "reg.", "sim.", "get_object_pose", "query(", "goal", "truth"):
        assert word not in text, word


@pytest.fixture
def sense(monkeypatch):
    """per004_sense with the numeric estimators replaced by scripted ones; the cache is the real per003c_cache."""
    script = {"shank": {}, "ring": {}, "evidence": {}}
    good = {"available": True, "valid": True, "axis_point": [0.85, 0.0, 1.131], "axis_direction": [1.0, 0.0, 0.0], "tip": [0.819, 0.0, 1.131], "far_end": [0.88, 0.0, 1.131], "radius": 0.0025, "radius_source": "estimated"}
    R = types.ModuleType("per003_reliable")
    R.RING_MIN_HOLE_PX = 0
    R.cheap_view = lambda d, s, i, K: {"px": 10, "m_per_px": d}
    R.ring_cheap_view = lambda d, s, i, K: {"px": 10, "m_per_px": d, "hole_px": 5}
    R.rank = lambda views, key="m_per_px", require=lambda v: v["px"] > 0: [c for _, c in sorted((v[key], c) for c, v in views.items() if require(v))]
    calls = []

    def checked_shank(d, s, hid, bid, K, T, declared_radius=None):
        calls.append(("shank", s, declared_radius))
        return dict(good) if script["shank"].get(s) else {"available": True, "valid": False, "invalid_because": ["occluded_fraction above 0.15"]}
    R.checked_shank = checked_shank
    G = types.ModuleType("per003r_ring")

    def checked_ring(d, s, wid, K, T, known_thickness=None):
        calls.append(("ring", s, known_thickness))
        return {"available": True, "valid": True, "center": [0.7, 0.0, 0.74], "normal": [0, 0, 1], "inner_r": 0.014, "thickness_source": "x"} if script["ring"].get(s) else {"available": False, "rejected": "no circle", "valid": False, "invalid_because": ["no circle"]}
    G.checked_ring = checked_ring
    T2 = types.ModuleType("per003c_run")
    T2.axis_view = lambda geom, d, s, hid, K, T: script["evidence"].get(s, {"samples": 60, "hook": 0.0, "occluder": 1.0, "open": 0.0})
    for name, m in (("per003_reliable", R), ("per003r_ring", G), ("per003c_run", T2)):
        monkeypatch.setitem(sys.modules, name, m)
    monkeypatch.delitem(sys.modules, "per004_sense", raising=False)
    import per004_sense as PS
    yield PS, script, calls
    sys.modules.pop("per004_sense", None)


FRAMES = {"near": (1.0, "near", None, None), "far": (2.0, "far", None, None)}          # (sampling used for ranking, camera tag, K, T)
IDS = {"wrench": 1, "hook": 2, "board": 3}


def test_g1_tries_ranked_cameras_once_each_and_returns_unavailable_without_geometry(sense):
    PS, script, calls = sense
    p = PS.Perception("G1")
    script["shank"], script["ring"] = {"far": True}, {"near": True}
    f = p.sense(FRAMES, IDS, RING, SHANK)["features"]
    assert f[SHANK]["valid"] and f[SHANK]["source"]["camera"] == "far" and f[SHANK]["estimator_calls"] == 2 and f[SHANK]["geometry"]["axis"][0] == [0.819, 0.0, 1.131]
    assert f[RING]["valid"] and f[RING]["estimator_calls"] == 1 and f[RING]["age"] == 0
    script["shank"], script["ring"] = {}, {}
    del calls[:]
    f = p.sense(FRAMES, IDS, RING, SHANK)["features"]
    assert [c[:2] for c in calls] == [("ring", "near"), ("ring", "far"), ("shank", "near"), ("shank", "far")]          # each camera once, no retry
    for ref in (RING, SHANK):
        assert f[ref]["valid"] is False and f[ref]["available"] is False and "geometry" not in f[ref] and f[ref]["unavailable_because"]
    assert all(c[2] is None for c in calls)                                                                              # unknown dimensions: nothing declared


def test_known_condition_passes_the_declared_dimensions_and_says_so(sense):
    PS, script, calls = sense
    script["shank"], script["ring"] = {"near": True}, {"near": True}
    f = PS.Perception("G1", known=True).sense(FRAMES, IDS, RING, SHANK)["features"]
    assert ("ring", "near", 0.0182) in calls and ("shank", "near", 0.00249) in calls and f[SHANK]["source"]["dimension"] == "declared"


def test_g2_serves_the_cache_with_its_age_and_searches_again_only_when_images_contradict(sense):
    PS, script, calls = sense
    p = PS.Perception("G2")
    script["shank"], script["ring"] = {"near": True}, {"near": True}
    assert p.sense(FRAMES, IDS, RING, SHANK)["features"][SHANK]["basis"] == "current valid estimate"
    script["shank"] = {}                                                       # the estimator would now fail (occluded)
    del calls[:]
    f = p.sense(FRAMES, IDS, RING, SHANK)["features"][SHANK]                   # default scripted evidence: occluded everywhere
    assert f["valid"] and f["basis"] == "cache, images unverifiable" and f["age"] == 1 and f["estimator_calls"] == 0 and f["unverifiable_observations"] == 1
    assert not [c for c in calls if c[0] == "shank"]
    script["evidence"] = {"near": {"samples": 60, "hook": 0.9, "occluder": 0.0, "open": 0.1}}
    f = p.sense(FRAMES, IDS, RING, SHANK)["features"][SHANK]
    assert f["basis"] == "cache, images supported" and f["age"] == 2 and f["last_verified_at"] == 2
    script["evidence"] = {"near": {"samples": 60, "hook": 0.0, "occluder": 0.0, "open": 1.0}}
    f = p.sense(FRAMES, IDS, RING, SHANK)["features"][SHANK]                   # contradicted, and no valid estimate to replace it
    assert f["valid"] is False and "geometry" not in f and f["evidence"] == "contradicted" and f["estimator_calls"] == 2
    p.reset()
    assert p.t == 0 and p.cache.entries == {}


def test_the_ring_is_never_cached(sense):
    PS, script, calls = sense
    p = PS.Perception("G2")
    script["shank"], script["ring"] = {"near": True}, {"near": True}
    p.sense(FRAMES, IDS, RING, SHANK)
    script["ring"] = {}
    assert p.sense(FRAMES, IDS, RING, SHANK)["features"][RING]["valid"] is False
