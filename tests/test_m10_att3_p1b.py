"""ATT3-P1b: CPU tests of the coding-agent intervention pipeline (interface, sandbox runner, host planning, the
generated-intervention branch arms and the initial-plan hook on the D2 fake world, evidence for conditions B and C,
the capability-artifact schema and lifecycle, the panels, and the agent session with a fake model). No simulator, no
GPU, no paid call. The branch tests run the deployed loop's real source on the P2/D2 fake world; they do not show
real-simulator properties. The sandbox tests use the real bubblewrap boundary (skipped where bwrap is missing)."""
import copy
import json
import math
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
P1A = ROOT / "docs/scale001/m10/ddce/att3/p1a"
P1B = ROOT / "docs/scale001/m10/ddce/att3/p1b"
for p in (ROOT / "tests", ROOT, ROOT / "src", P1A, P1B):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import test_m10_att2_p2b_d2 as D2T  # noqa: E402  (fake world)
import test_m10_att3_p1a as P1AT  # noqa: E402  (P1a fakes: Line, CSim, p1a_world)
from test_m10_att2_p2b_d2 import fake_w53  # noqa: E402,F401  (autouse fixture)

import p1a_branch as PB  # noqa: E402
import p1a_outcome as PO  # noqa: E402
import p1a_plan as PL  # noqa: E402
import p1b_apply as AP  # noqa: E402
import p1b_artifact as AR  # noqa: E402
import p1b_branch as GB  # noqa: E402
import p1b_evidence as EV  # noqa: E402
import p1b_interface as I  # noqa: E402
import p1b_panels as PN  # noqa: E402
import p1b_runner as RN  # noqa: E402
import p1b_session as SE  # noqa: E402
import v2_f047_worker as F  # noqa: E402

BR, P, auth = PB.BR, PB.P, PB.auth
needs_bwrap = pytest.mark.skipif(not Path("/usr/bin/bwrap").exists(), reason="bubblewrap not installed")


# ================================================================== pinned constants
def test_pinned_constants_equal_the_deployed_modules():
    import v2_f028_skill as A
    import v2_f035_skill as K35
    import v2_f037_select as S37
    import v2_f039_bench as B
    import v2_f046_worker as M
    assert I.REGION_RADIUS_M == K35.REGION_RADIUS_M and math.isclose(I.PLACE_YAW_TOL_RAD, K35.PLACE_YAW_TOL_RAD)
    assert math.isclose(I.DEST_YAW_RAD, K35.DEST_YAW) and I.MIN_TRANSPORT_M == K35.MIN_TRANSPORT_M
    assert [list(map(float, b)) for b in I.BOX] == [list(map(float, b)) for b in M.BOX]
    assert I.CHECK_CONSTANTS["FINGER_REACH_M"] == M.FINGER_REACH_M and I.CHECK_CONSTANTS["HAND_HALF_M"] == M.HAND_HALF_M
    assert I.CHECK_CONSTANTS["BODY_GAP_M"] == M.BODY_GAP_M and I.CHECK_CONSTANTS["CHAIN_MARGIN_RAD"] == S37.CHAIN_MARGIN_RAD
    assert I.CHECK_CONSTANTS["MAX_MOVES"] == F.MAX_MOVES and I.CHECK_CONSTANTS["OFFICIAL_HORIZON"] == F.OFFICIAL_HORIZON
    assert I.CHECK_CONSTANTS["PRED_STEPS_PER_MOVE"] == F.PRED_STEPS_PER_MOVE
    assert tuple(I.SKILL_A_HEIGHT_M) == tuple(A.GRASP_HEIGHT_M) and math.isclose(I.SKILL_A_TILT_RAD, A.GRASP_TILT)
    for k, v in I.GEOMETRY.items():
        assert getattr(B, k) == v, k
    assert F.SATISFIED_M == I.REGION_RADIUS_M and math.isclose(F.SATISFIED_YAW, I.PLACE_YAW_TOL_RAD)   # the goal predicate the targets use


# ================================================================== interface: a synthetic view
GEOM = {"cookie_dough": ("cylinder", [0.03, 0.03, 0.025]), "ice_cube_m": ("box", [0.02, 0.02, 0.02]), "ice_cube_l": ("box", [0.02, 0.045, 0.02])}
POSES = [(0.0, 0.0, 0.0), (0.0, 0.10, 0.0), (0.05, -0.10, 0.0)]
GOALS = [(0.10, 0.0, 0.2), (0.10, 0.10, 0.0), (0.05, -0.10, 0.0)]


_ARCH = {}


def capture_of(key):
    """A realistic captured decision record for a case (p1b_equiv's inputs): P1a's archived episode and runtime (an
    identical re-capture, class A), or, for a case without an archived refusal (the unexposed panel), a generic one."""
    if not _ARCH:
        import p1b_gap_analysis as GA
        _ARCH.update(GA.rows())
    r = _ARCH.get(key) or _ARCH[sorted(_ARCH)[0]]
    return copy.deepcopy(r["episode"]), copy.deepcopy(r["branches"]["refusal"]["runtime"])


def library_of(key):
    """The library decisions an export recomputes at its S (fixture: the decisions P1a recorded for an identical capture)."""
    capture_of(key)
    r = _ARCH.get(key) or _ARCH[sorted(_ARCH)[0]]
    return {"source": "fixture", "repeat": 1, "seconds": 0.0, "authority_calls": [],
            "arms": {a: {"decision": copy.deepcopy(reps["1"]["decision"])} for a, reps in r["branches"]["refusal"]["runs"].items() if a != "C0"}}


def export_row(e, **kw):
    """The export row the real worker writes for a development case, re-captured identically."""
    ep, rt = capture_of(e["key"])
    return {"key": e["key"], "list_index": e["list_index"], "episode": ep, "branches": {"export": {"runtime": rt, "library": library_of(e["key"])}}, **kw}


def write_round0(stage, pan, view=None):
    """Round 0 as the export writes it: every case's row and snapshot."""
    (Path(stage) / "round0").mkdir(parents=True, exist_ok=True)
    with open(Path(stage) / "round0" / "w00_P1A.jsonl", "w") as f:
        for e in pan:
            f.write(json.dumps(export_row(e)) + "\n")
            (Path(stage) / "round0" / f"{e['key'].replace('@', '__')}.snapshot.json").write_text(json.dumps({"view": view or make_view()}))


def make_view(moves_left=3, site="refusal", area=None):
    objs = []
    for i, (n, (shape, half)) in enumerate(GEOM.items()):
        objs.append({"index": i, "name": n, "shape": shape, "half_m": list(half), "radius_m": 0.03, "pose": list(POSES[i]), "placed": 0,
                     "goal": list(GOALS[i]), "satisfied_on_estimate": i == 2,
                     "candidates": [{"id": f"c{i}{k}", "family": "yaw", "axis_deg": 0.0, "flip": k, "offset_m": 0.0, "height_m": 0.007, "tilt_deg": 0.0} for k in (0, 1)]})
    v = {"schema": I.VIEW_SCHEMA, "site": site, "frame": I.FRAME, "objects": objs, "obstacles": [[0.08, 0.05, 0.02]], "area": area,
         "buffers": [[0.0, 0.15]], "moves_left": moves_left, "steps_spent": 200, "refused": {"object": 0, "target": list(GOALS[0])},
         "check_constants": dict(I.CHECK_CONSTANTS), "envelope": {}}
    return I.seal(v)


def out_(v, **kw):
    return {"schema": I.OUTPUT_SCHEMA, "view_id": v["view_id"], "apply": True, **kw}


CAND = {"object": 0, "axis_deg": 45.0, "flip": 1, "height_m": 0.005, "tilt_deg": 10.0}
GOAL_T = {"object": 0, "kind": "goal", "x": 0.11, "y": 0.0, "yaw": 0.25}
BUF_T = {"object": 1, "kind": "buffer", "x": 0.0, "y": 0.15, "yaw": 0.3}


def test_a_valid_output_is_normalized():
    v = make_view()
    n = I.validate_output(v, out_(v, candidates=[CAND], candidate_order={"0": ["c01"]}, targets=[GOAL_T, BUF_T], queue=[GOAL_T], partial=True, note="x"))
    assert n["candidates"] == [CAND] and n["candidate_order"] == {"0": ["c01"]} and n["targets"] == [GOAL_T, BUF_T]
    assert n["queue"] == [GOAL_T] and n["partial"] is True and n["apply"] is True
    e = I.validate_output(v, I.empty_output(v))
    assert e["apply"] is False and e["queue"] is None and e["candidates"] == [] and e["targets"] == []


def _mut(**kw):
    return lambda v: out_(v, **kw)


BAD = [
    ("not an object", lambda v: [1, 2], "JSON object"),
    ("unknown key", _mut(exec="x"), "unknown output keys"),
    ("schema", lambda v: {**out_(v), "schema": "other"}, "schema must be"),
    ("stale view", lambda v: out_(make_view(moves_left=2)), "stale"),
    ("apply int", lambda v: {**out_(v), "apply": 1}, "apply must be"),
    ("offset key", _mut(candidates=[{**CAND, "offset_m": 0.01}]), "keys must be exactly"),
    ("missing key", _mut(candidates=[{k: x for k, x in CAND.items() if k != "tilt_deg"}]), "keys must be exactly"),
    ("NaN height", _mut(candidates=[{**CAND, "height_m": float("nan")}]), "not finite"),
    ("inf axis", _mut(candidates=[{**CAND, "axis_deg": float("inf")}]), "not finite"),
    ("bool as number", _mut(candidates=[{**CAND, "height_m": True}]), "not a number"),
    ("string as number", _mut(targets=[{**GOAL_T, "x": "0.11"}]), "not a number"),
    ("bool flip", _mut(candidates=[{**CAND, "flip": True}]), "integer in [0, 1]"),
    ("height outside Skill A", _mut(candidates=[{**CAND, "height_m": 0.02}]), "outside Skill A"),
    ("tilt outside Skill A", _mut(candidates=[{**CAND, "tilt_deg": 20.0}]), "outside +-12"),
    ("box diagonal axis", _mut(candidates=[{**CAND, "object": 1, "axis_deg": 45.0}]), "not a spannable"),
    ("box wide side", _mut(candidates=[{**CAND, "object": 2, "axis_deg": 90.0, "tilt_deg": 0.0}]), "not a spannable"),
    ("axis 180", _mut(candidates=[{**CAND, "axis_deg": 180.0}]), "[0, 180)"),
    ("object index", _mut(candidates=[{**CAND, "object": 3}]), "integer in [0, 2]"),
    ("per-object limit", _mut(candidates=[dict(CAND, height_m=0.003 + 0.001 * k) for k in range(9)]), "more than 8"),
    ("candidate limit", _mut(candidates=[dict(CAND, object=k % 2, axis_deg=0.0, height_m=0.003 + 0.001 * (k // 2)) for k in range(17)]), "at most 16"),
    ("order key", _mut(candidate_order={"x": ["c00"]}), "not an object index"),
    ("order unknown id", _mut(candidate_order={"0": ["zz"]}), "not existing candidates"),
    ("order duplicate", _mut(candidate_order={"0": ["c00", "c00"]}), "distinct"),
    ("goal 3 cm away", _mut(targets=[{**GOAL_T, "x": 0.13}]), "goal predicate"),
    ("goal yaw 20 deg off", _mut(targets=[{**GOAL_T, "yaw": 0.2 + math.radians(20)}]), "goal predicate"),
    ("buffer yaw 40 deg", _mut(targets=[{**BUF_T, "yaw": math.radians(40)}]), "trained +-30"),
    ("target outside area", _mut(targets=[{**BUF_T, "x": 0.5}]), "outside the allowed area"),
    ("unsupported kind", _mut(targets=[{**BUF_T, "kind": "push"}]), "kind must be"),
    ("target extra key", _mut(targets=[{**BUF_T, "force": 1.0}]), "keys must be exactly"),
    ("queue longer than moves left", _mut(queue=[GOAL_T, BUF_T, GOAL_T, BUF_T]), "queue longer"),
    ("empty queue", _mut(queue=[]), "non-empty"),
    ("note too long", _mut(note="x" * 501), "note must be"),
    ("partial not bool", _mut(partial="yes"), "partial must be"),
    ("oversize", _mut(note="x" * 40000), "too large"),
    ("huge integer", _mut(candidates=[{**CAND, "height_m": 10 ** 400}]), "not finite"),
    ("unicode digit key", _mut(candidate_order={"\u0661": ["c00"]}), "not an object index"),
]


def test_a_deeply_nested_or_unserializable_output_is_an_interface_error_not_a_host_fault():
    v = make_view()
    deep = []
    for _ in range(100000):
        deep = [deep]
    for bad in ({**out_(v), "note": deep}, {**out_(v), "x": deep}, {**out_(v), "note": object()}):
        with pytest.raises(I.InterfaceError):
            I.validate_output(v, bad)


@pytest.mark.parametrize("name,make,msg", BAD, ids=[b[0] for b in BAD])
def test_the_interface_refuses_malformed_unsafe_and_stale_outputs(name, make, msg):
    v = make_view()
    with pytest.raises(I.InterfaceError, match=None) as e:
        I.validate_output(v, make(v))
    assert msg in str(e.value), str(e.value)


def test_queue_cap_is_the_physical_budget_and_the_goal_yaw_change_is_bounded():
    v = make_view(moves_left=1)
    with pytest.raises(I.InterfaceError, match="queue longer"):
        I.validate_output(v, out_(v, queue=[GOAL_T, BUF_T]))
    v = make_view()
    big = copy.deepcopy(v)                                              # a goal whose yaw differs by more than 30 deg from the pose
    big["objects"][0]["goal"] = [0.10, 0.0, 1.0]
    big = I.seal(big)
    ok = {**GOAL_T, "x": 0.10, "yaw": 1.0}                              # as large as the deployed goal move itself: allowed
    assert I.validate_output(big, out_(big, targets=[ok]))["targets"] == [ok]
    with pytest.raises(I.InterfaceError, match="larger yaw change"):
        I.validate_output(big, out_(big, targets=[{**ok, "yaw": 1.0 + math.radians(10)}]))


def test_privileged_fields_are_refused_anywhere_and_the_verdict_only_where_declared():
    with pytest.raises(I.InterfaceError):
        I.assert_runtime_only({"a": [{"b": {"truth_at_S": 1}}]}, "x")
    with pytest.raises(I.InterfaceError):
        I.assert_runtime_only({"harness_plan_on_truth": None}, "x")
    with pytest.raises(I.InterfaceError):
        I.assert_runtime_only({"r": {"mechanism": "state"}}, "x")
    with pytest.raises(I.InterfaceError):
        I.assert_runtime_only({I.EVALUATOR_KEY: {}}, "x")               # the verdict only in development feedback
    for hidden in ({"a": ({"truth": 1},)}, {"truth_pose": 1}, {"a": ({"b": [{"truth_at_S": 1}]},)}):
        with pytest.raises(I.InterfaceError):
            I.assert_runtime_only(hidden, "x")                           # tuples and the bare truth prefix too
    V = {"artifact": {"goals_satisfied_at_end": [True, False], "complete": False}, "c0": {"goals_satisfied_at_end": None, "complete": False}}
    assert I.assert_runtime_only({"repeats": {"1": {I.EVALUATOR_KEY: V}}}, "x", allow_evaluator=True)
    assert I.assert_runtime_only({"cases": {"D01": {"repeats": {"3": {I.EVALUATOR_KEY: V}}}}}, "x", allow_evaluator=True)
    leaks = [{I.EVALUATOR_KEY: V},                                                       # not at a declared path
             {"repeats": {"4": {I.EVALUATOR_KEY: V}}}, {"cases": {"U01": {"repeats": {"1": {I.EVALUATOR_KEY: V}}}}},
             {"other": {"1": {I.EVALUATOR_KEY: V}}},
             {"repeats": {"1": {I.EVALUATOR_KEY: {**V, "truth": 1}}}},                     # an extra side
             {"repeats": {"1": {I.EVALUATOR_KEY: {**V, "artifact": {**V["artifact"], "goals_S": [True]}}}}},   # nested leak
             {"repeats": {"1": {I.EVALUATOR_KEY: {**V, "artifact": {**V["artifact"], "notes": {"truth_after": 1}}}}}},
             {"repeats": {"1": {I.EVALUATOR_KEY: {**V, "artifact": {"goals_satisfied_at_end": [1], "complete": True}}}}},
             {"repeats": {"1": {I.EVALUATOR_KEY: {**V, "c0": {"goals_satisfied_at_end": "TTF", "complete": True}}}}},
             {"repeats": {"1": {I.EVALUATOR_KEY: {**V, "c0": {"goals_satisfied_at_end": [True] * 17, "complete": True}}}}}]
    for bad in leaks:                                                   # R-08/F15: exact paths, exact fields and types
        with pytest.raises(I.InterfaceError):
            I.assert_runtime_only(bad, "x", allow_evaluator=True)
    v = make_view()
    assert I.seal(v) == v and I.view_id(v) == v["view_id"]
    assert I.view_id({**v, "moves_left": 2}) != v["view_id"]


# ================================================================== sandbox runner (real bubblewrap)
GOOD = '''
def intervene(view):
    o = view["objects"][0]
    g = o["goal"]
    return {"schema": "att3.p1b.intervention.v1", "view_id": view["view_id"], "apply": True,
            "targets": [{"object": 0, "kind": "goal", "x": g[0] + 0.005, "y": g[1], "yaw": g[2]}], "partial": True}
'''


@needs_bwrap
def test_a_valid_module_runs_isolated_and_its_output_is_validated():
    v = make_view()
    r = RN.run(GOOD, v)
    assert r["stage"] == "valid" and r["error"] is None and r["output"]["targets"][0]["x"] == pytest.approx(0.105)
    assert r["rpcs"] == 2                                               # get_view and propose, nothing else


STATIC_BAD = [
    ("import", "import os\ndef intervene(view):\n    return os.listdir('/')", None),
    ("open", "def intervene(view):\n    return open('/etc/passwd').read()", None),
    ("dunder escape", "def intervene(view):\n    return ().__class__.__base__.__subclasses__()", None),
    ("dunder import", "def intervene(view):\n    return __import__('os')", None),
    ("eval", "def intervene(view):\n    return eval('1')", None),
    ("no entry point", "def other(view):\n    return {}", "no top-level"),
    ("case string", "def intervene(view):\n    return {'k': 'similar_swap_561007'}", "identifier-like"),
    ("case seed", "def intervene(view):\n    return {'k': 561007}", "too large"),
    ("task key", "def intervene(view):\n    return {'k': 'x@clean'}", "identifier-like"),
    ("digest", "def intervene(view):\n    return {'k': '0123456789abcdef0'}", "identifier-like"),
]


@pytest.mark.parametrize("name,src,msg", STATIC_BAD, ids=[s[0] for s in STATIC_BAD])
def test_the_static_gate_refuses_escapes_and_case_specific_literals(name, src, msg):
    bad = RN.static_problems(src)                                       # panel-independent: the source only (R-14)
    assert bad and (msg is None or any(msg in b for b in bad)), bad
    r = RN.run(src, make_view())
    assert r["stage"] == "static" and r["output"] is None


def test_the_static_gate_is_panel_independent_and_exact_membership_is_a_post_pin_audit():
    import inspect
    assert list(inspect.signature(RN.static_problems).parameters) == ["src"]
    assert "protected" not in inspect.signature(GB.Kit).parameters and "protected" not in inspect.signature(SE.Session).parameters
    src = "def intervene(view):\n    a = 'similar_swap'\n    return {'k': a, 'n': 9999}"
    assert RN.static_problems(src) == []                                # no panel token form: admitted for every panel alike
    assert RN.membership_problems(src, ["similar_swap", 9999]) == 2 and RN.membership_problems(src, ["other"]) == 0


@needs_bwrap
@pytest.mark.parametrize("src,expect", [
    ("def intervene(view):\n    while True:\n        pass", "error"),
    ("def intervene(view):\n    propose({'schema': 'x'})\n    return {}", "error"),            # propose twice
    ("def intervene(view):\n    raise ValueError('no')", "error"),
    ("def intervene(view):\n    return view['truth']", "error"),                                   # no such data
    ("def intervene(view):\n    return {'schema': 'att3.p1b.intervention.v1', 'view_id': 'old', 'apply': True}", "stale"),
    ("def intervene(view):\n    return {'schema': 'att3.p1b.intervention.v1', 'view_id': view['view_id'], 'apply': True, 'queue': [{'object': 0, 'kind': 'push', 'x': 0, 'y': 0, 'yaw': 0}]}", "kind"),
])
def test_runtime_faults_and_invalid_outputs_never_reach_the_planner(src, expect):
    r = RN.run(src, make_view(), limits={"cell_timeout_s": 3.0})
    assert r["output"] is None and r["stage"] != "valid"
    assert (r["error"] if expect == "error" else r["interface_error"]) and (expect == "error" or expect in r["interface_error"])


@needs_bwrap
@pytest.mark.parametrize("body", [
    "o = {'schema': 'att3.p1b.intervention.v1', 'view_id': view['view_id'], 'apply': True, 'candidates': [{'object': 0, 'axis_deg': 0.0, 'flip': 0, 'height_m': 10 ** 400, 'tilt_deg': 0.0}]}",
    "o = {'schema': 'att3.p1b.intervention.v1', 'view_id': view['view_id'], 'apply': True, 'candidate_order': {'\\u0661': ['c00']}}",
    "d = []\n    for _ in range(200 * 1000):\n        d = [d]\n    o = {'schema': 'att3.p1b.intervention.v1', 'view_id': view['view_id'], 'apply': True, 'note': d}",
], ids=["huge int", "unicode digit key", "deep nesting"])
def test_hostile_outputs_are_refused_without_a_host_fault(body):
    r = RN.run(f"def intervene(view):\n    {body}\n    return o", make_view(), limits={"cell_timeout_s": 10.0})
    assert r["output"] is None and r["stage"] != "valid" and (r["error"] or r["interface_error"])


@needs_bwrap
def test_the_bubblewrap_boundary_holds_without_the_static_gate_and_the_restricted_builtins():
    from robot_agent import code_sandbox as CS
    panels = str(P1B / "p1b_panels.json")
    with CS.Sandbox(lambda op, a: None, {**RN.LIMITS, "cell_timeout_s": 10.0}, defence=False, child=RN.CHILD) as sb:
        r = sb.run_cell(f"import os\nprint(os.path.exists({panels!r}), os.path.exists({str(ROOT)!r}))")
        assert r["error"] is None and r["stdout"].strip() == "False False"     # no repository, no protected dataset
        r = sb.run_cell("import socket\ns = socket.socket()\ns.settimeout(2)\ns.connect(('1.1.1.1', 80))")
        assert r["error"]                                                     # no network


# ================================================================== host search: equivalence with the deployed search
def rand_world(seed):
    r = random.Random(seed)
    start = [(round(r.uniform(0, 0.5), 3), round(r.uniform(0, 0.5), 3)) for _ in range(3)]
    goals = [(round(r.uniform(0, 0.5), 3), round(r.uniform(0, 0.5), 3)) for _ in range(3)]

    def blocked(m, i, st, tgt):                                         # a move is vetoed when another object is near its target
        return any(j != i and math.hypot(st[j][0] - tgt[0], st[j][1] - tgt[1]) < 0.12 for j in range(m.n))
    return P1AT.Line(start, goals, blocked=blocked, buffers=[(0.6, 0.6), (0.6, 0.0), (0.0, 0.6)])


@pytest.mark.parametrize("seed", range(40))
def test_full_and_partial_search_without_extras_are_the_deployed_searches(seed):
    a, b = rand_world(seed), rand_world(seed)
    for k in (1, 2, 3, 4):
        a.nodes = b.nodes = 0
        assert AP.full_search(a, a.st0, k) == F.plan_multistep(b, b.st0, k)
        assert a.nodes == b.nodes
        assert AP.partial_search(a, a.st0, k) == PL.partial_search(b, b.st0, k)


def blocked_goal_world():
    """Object 0's exact goal is vetoed; a point 5 mm away (inside the goal predicate) is not."""
    def blocked(m, i, st, tgt):
        return i == 0 and math.hypot(tgt[0] - m.goal[0][0], tgt[1] - m.goal[0][1]) < 1e-9
    return P1AT.Line(**P1AT.THREE, blocked=blocked)


def test_extra_targets_are_searched_after_the_deployed_ones():
    m = blocked_goal_world()
    assert AP.full_search(m, m.st0, 4)["action"] == "ABSTAIN"
    p = AP.full_search(m, m.st0, 4, [{"object": 0, "kind": "goal", "x": 0.305, "y": 0.0, "yaw": 0.0}])
    assert p["action"] == "SELECT" and [s["target"][0] for s in p["steps"] if s["object"] == 0] == [0.305]
    steps, info = AP.partial_search(m, m.st0, 2)
    assert all(s["object"] != 0 for s in steps)
    m2 = P1AT.Line(**P1AT.THREE, buffers=[])                            # an extra temporary placement is used like a grid point
    steps = AP.full_search(m2, m2.st0, 4, [{"object": 1, "kind": "buffer", "x": 0.9, "y": 0.9, "yaw": 0.0}])["steps"]
    assert steps is not None


def test_an_explicit_queue_must_pass_every_move_check_and_keep_every_goal():
    m = P1AT.Line(**P1AT.THREE)
    g = lambda i: {"object": i, "kind": "goal", "x": m.goal[i][0], "y": m.goal[i][1], "yaw": 0.0}   # noqa: E731
    assert AP.check_queue(m, m.st0, [g(0), g(1)])["action"] == "SELECT"
    mb = blocked_goal_world()
    r = AP.check_queue(mb, mb.st0, [g(0)])
    assert r["action"] == "ABSTAIN" and "queue move 0" in r["reason"]
    r = AP.check_queue(m, m.st0, [{"object": 0, "kind": "buffer", "x": 0.6, "y": 0.6, "yaw": 0.0}])
    assert "temporary placement" in r["reason"]
    st = m.apply(m.st0, 0, m.goal[0])                                   # goal 0 satisfied at the decision
    r = AP.check_queue(m, st, [{"object": 0, "kind": "goal", "x": 0.7, "y": 0.0, "yaw": 0.0}, g(1)])
    assert "unsatisfied" in r["reason"]


def test_the_yaw_envelope_holds_along_a_sequence_not_only_per_move():
    m = P1AT.Line(**P1AT.THREE)
    b = lambda x, y, deg: {"object": 0, "kind": "buffer", "x": x, "y": y, "yaw": math.radians(deg)}   # noqa: E731
    assert AP.check_queue(m, m.st0, [b(0.5, 0.5, 30), {"object": 0, "kind": "goal", "x": 0.3, "y": 0.0, "yaw": 0.0}])["action"] == "SELECT"
    r = AP.check_queue(m, m.st0, [b(0.5, 0.5, 30), b(0.6, 0.6, -30)])   # each within 30 deg of the decision pose, 60 deg apart
    assert r["action"] == "ABSTAIN" and "queue move 1" in r["reason"] and "yaw" in r["reason"]
    st = m.apply(m.st0, 0, (0.5, 0.5, math.radians(30)))               # object 0 parked at +30 deg; decision pose 0
    y0 = [s[2] for s in m.st0]
    assert AP.yaw_ok(m, y0, st, 0, (0.3, 0.0, 0.0), False)             # back to the goal yaw: the deployed change
    assert not AP.yaw_ok(m, y0, st, 0, (0.3, 0.0, math.radians(-15)), False)
    assert not AP.yaw_ok(m, y0, st, 0, (0.6, 0.6, math.radians(-30)), True)
    moves = AP._moves(m, st, 0, [0], True, {0: [(0.3, 0.0, math.radians(-15))]}, {0: [(0.6, 0.6, math.radians(-30))]}, y0)
    assert all(abs(t[2] - st[0][2]) <= math.radians(30) + 1e-9 for t, _ in moves) and len(moves) == 2   # goal + deployed buffer


def test_decide_modes_declined_queue_full_and_partial():
    v_out = lambda **kw: {"apply": True, "targets": [], "queue": None, "partial": False, **kw}   # noqa: E731
    m = P1AT.Line(**P1AT.THREE)
    assert AP.decide(m, m.st0, 3, v_out(apply=False))["p1b"]["mode"] == AP.DECLINED
    p = AP.decide(m, m.st0, 3, v_out())
    assert p["action"] == "SELECT" and p["p1b"]["mode"] == AP.FULL and p["p1b"]["predicted_complete"] and p["p1b"]["moves_left_after"] == 0
    p = AP.decide(m, m.st0, 2, v_out(partial=True))
    assert p["action"] == "SELECT" and p["p1b"]["mode"] == AP.PARTIAL and not p["p1b"]["predicted_complete"]
    p = AP.decide(m, m.st0, 2, v_out(queue=[{"object": 2, "kind": "goal", "x": 0.3, "y": 0.4, "yaw": 0.0}]))
    assert p["p1b"]["mode"] == AP.QUEUE and p["action"] == "SELECT" and p["p1b"]["predicted_satisfied_after"] == [2]
    assert AP.decide(m, m.st0, 0, v_out())["action"] == "ABSTAIN"


@needs_bwrap
def test_positive_control_sandbox_interface_and_host_planning_recover_a_blocked_goal():
    """A synthetic case the deployed search cannot solve (the exact goal vetoed) and an artifact that proposes a goal
    target inside the goal predicate: the full chain yields a complete plan; the empty intervention does not."""
    m = blocked_goal_world()
    v = make_view()
    v = copy.deepcopy(v)
    for i in range(3):
        v["objects"][i]["goal"] = [m.goal[i][0], m.goal[i][1], 0.0]
        v["objects"][i]["pose"] = [m.st0[i][0], m.st0[i][1], 0.0]
    v["area"] = [[-1.0, 1.0], [-1.0, 1.0]]
    v = I.seal(v)
    r = RN.run(GOOD, v)
    assert r["stage"] == "valid"
    p = AP.decide(m, m.st0, 4, r["output"])
    assert p["action"] == "SELECT" and p["p1b"]["predicted_complete"]
    assert AP.decide(blocked_goal_world(), m.st0, 4, I.validate_output(v, out_(v)))["action"] == "ABSTAIN"


# ================================================================== plan_check on the deployed UModel (CPU, from a snapshot)
class RSim:
    """What the deployed UModel reads from a simulator; ik_chain returns a fixed margin and counts its calls."""

    def __init__(self, margin=0.5):
        import v2_f039_bench as B
        self.R_down, self.closing_angle, self.close_hand = np.diag([1.0, -1.0, -1.0]), 0.0, np.array([0.0, 1.0, 0.0])
        self._c = {o: B.candidates("slab") for o in ("a", "b", "c")}
        self.margin, self.calls = margin, 0

    def radius(self, o):
        return 0.036

    def cands(self, o, expanded=True):
        return [dict(c) for c in self._c[o]]

    def ik_chain(self, *a, **kw):
        self.calls += 1
        return {"converged": True, "min_joint_margin_rad": self.margin, "q_end": [0.0] * 7}


class RObs:
    def __init__(self, st):
        self.rest_z, self.goal_yaw, self.obstacles, self._st = [0.015] * 3, [0.0] * 3, [], st

    def __call__(self):
        return [s[:3] for s in self._st]


def real_model(st):
    import v2_f048_worker as G
    import v2_f052_worker as F52
    sim, obs = RSim(), RObs(st)
    t = {"objects": ["a", "b", "c"], "dest": [{"xy": [0.10, -0.12]}, {"xy": [0.10, 0.0]}, {"xy": [0.10, 0.12]}]}
    m = G.UModel(sim, t, obs)
    F52._obstacles(m, sim, t, obs)
    return m, G, F52


def test_plan_check_on_a_snapshot_reproduces_the_deployed_decision():
    import v2_f039_bench as B
    st = ((-0.04, -0.12, 0.0, 0), (-0.04, 0.0, 0.0, 0), (-0.04, 0.12, 0.0, 0))
    m, G, F52 = real_model(st)
    plan0 = G.make_plan(m, "nominal", st)
    assert plan0["action"] == "SELECT"
    geo = {o: ("box", [0.030, 0.020, 0.015]) for o in m.objs}
    view = AP.view_from_model(m, st, 4, 0, "initial_plan", geometry=geo)
    snap = json.loads(json.dumps(AP.snapshot(m, view)))                # exported as JSON at the capture
    res = AP.plan_check(snap, {"schema": I.OUTPUT_SCHEMA, "view_id": view["view_id"], "apply": True}, B, G, F52)
    assert res["valid"] and res["action"] == "SELECT" and res["joint_margin_unverified_evaluations"] == 0
    assert [(s["object"], s["candidate"], [round(x, 9) for x in s["target"]]) for s in res["steps"]] == \
        [(s["object"], s["candidate"], [round(float(x), 9) for x in s["target"]]) for s in plan0["steps"]]
    assert AP.plan_check(snap, {"schema": I.OUTPUT_SCHEMA, "view_id": "old", "apply": True}, B, G, F52)["valid"] is False
    order = {"0": [c["id"] for c in reversed(view["objects"][0]["candidates"])]}   # another candidate first: margins not cached
    res = AP.plan_check(snap, {"schema": I.OUTPUT_SCHEMA, "view_id": view["view_id"], "apply": True, "candidate_order": order}, B, G, F52)
    assert res["valid"] and res["joint_margin_unverified_evaluations"] > 0 and "NOT verified" in res["note"]


def test_the_snapshot_and_the_view_carry_no_privileged_field():
    st = ((-0.04, -0.12, 0.0, 0), (-0.04, 0.0, 0.0, 0), (-0.04, 0.12, 0.0, 0))
    m, G, F52 = real_model(st)
    view = AP.view_from_model(m, st, 4, 0, "refusal", refused=(0, (0.1, -0.12, 0.0)), geometry={o: ("box", [0.03, 0.02, 0.015]) for o in m.objs})
    assert I.privileged_paths(view) == [] and I.privileged_paths(AP.snapshot(m, view)) == []
    assert view["objects"][0]["candidates"] and all(set(c) >= {"id", "axis_deg", "height_m", "tilt_deg"} for c in view["objects"][0]["candidates"])


# ================================================================== generated-candidate context
def test_gen_context_extends_both_views_and_restores_them_also_after_an_exception():
    sim = P1AT.CSim()
    m = types.SimpleNamespace(objs=["a", "b"], cands=[sim.cands("a", True), sim.cands("b", True)])
    bench = types.SimpleNamespace(OBJECTS={})
    d0 = PB.cands_digest(m, sim)
    extra = {1: [{"id": "g1", "p1b": True}]}
    with GB.gen_context(sim, m, extra, {"0": ["a1"]}, bench) as added:
        assert added == {"a": [], "b": ["g1"]}
        assert [c["id"] for c in m.cands[0]] == ["a1", "a0"] and [c["id"] for c in m.cands[1]] == ["b0", "b1", "g1"]
        assert [c["id"] for c in sim.cands("b", expanded=True)] == ["b0", "b1", "g1"] and [c["id"] for c in sim.cands("b")] == ["b0"]
    assert PB.cands_digest(m, sim) == d0 and "cands" not in vars(sim)
    with pytest.raises(RuntimeError):
        with GB.gen_context(sim, m, extra, {}, bench):
            raise RuntimeError("boom")
    assert PB.cands_digest(m, sim) == d0 and "cands" not in vars(sim)
    orig0 = m.cands[0]
    with pytest.raises(P.SafetyStop, match="not restored"):             # a corrupted original list is a safety stop
        with GB.gen_context(sim, m, extra, {}, bench):
            orig0.append({"id": "leak"})


def test_generated_candidates_use_the_deployed_constructor_without_offsets():
    import v2_f039_bench as B
    out = AP.build_candidates(B, [CAND, dict(CAND, tilt_deg=0.0), CAND], {0: []})
    cs = out[0]
    assert len(cs) == 2 and all(c["offset_m"] == 0.0 and c["p1b"] for c in cs)          # duplicate skipped
    assert cs[0]["id"] == B.cand_id(B._cand("tilt", math.radians(45.0), 1, 0.0, 0.005, math.radians(10.0)))
    assert [c["family"] for c in cs] == ["tilt", "yaw"]
    existing = {0: [dict(cs[0])]}
    assert AP.build_candidates(B, [CAND], existing) == {}                # an existing id is not added again


# ================================================================== G arms on the D2 fake world (deployed loop source)
GEOMF = {o: ("cylinder", [0.03, 0.03, 0.025]) for o in ("a", "b", "c")}


class FakeBench:
    OBJECTS = {}

    @staticmethod
    def _cand(family, axis, flip=0, offset=0.0, height=0.007, tilt=0.0):
        return {"id": f"g{round(math.degrees(axis))}_{flip}_{round(height * 1000)}", "family": family, "axis": axis, "flip": flip, "offset_m": offset,
                "height_m": height, "tilt_rad": tilt, "hand": False, "j": 0.10}


def p1b_world(monkeypatch):
    W = P1AT.p1a_world(monkeypatch)
    U = W.G.UModel
    init0 = U.__init__

    def init(self, *a, **kw):
        init0(self, *a, **kw)
        self.goal = [tuple(g[:3]) for g in self.goal]                  # the deployed model's goal is (x, y, yaw)
        for cs in self.cands:
            for c in cs:
                c.update(family="yaw", axis=0.0, flip=0, offset_m=0.0, height_m=0.007, tilt_rad=0.0)
    U.__init__ = init
    U.body_clear = lambda self, i, xy, st: True
    return W


ARTS = {
    "decline": lambda v: {"schema": I.OUTPUT_SCHEMA, "view_id": v["view_id"], "apply": False},
    "plain": lambda v: {"schema": I.OUTPUT_SCHEMA, "view_id": v["view_id"], "apply": True},
    "cand": lambda v: {"schema": I.OUTPUT_SCHEMA, "view_id": v["view_id"], "apply": True, "partial": True,
                       "candidates": [{"object": i, "axis_deg": 30.0, "flip": 0, "height_m": 0.006, "tilt_deg": 0.0} for i in range(3)]},
    "cand_decline": lambda v: {"schema": I.OUTPUT_SCHEMA, "view_id": v["view_id"], "apply": False,
                               "candidates": [{"object": i, "axis_deg": 30.0, "flip": 0, "height_m": 0.006, "tilt_deg": 0.0} for i in range(3)]},
}


def fake_runner(code, view, protected=()):
    out = ARTS[code](view)
    return {"stage": "valid", "static": [], "error": None, "interface_error": None, "seconds": 0.0, "rpcs": 2, "output": I.validate_output(view, out)}


def art(name):
    return {"label": f"G_{name}", "code": name, "sha256": AR.sha(name)}


def p1b_phases(E, k, artifacts, library=False, can_start=None):
    env = D2T.env_of(E, k)
    env.goal_fn = PO.GoalRecorder(goal_fn=D2T.fake_goals, xy_fn=D2T.fake_goals)
    m, sim = env.L["refs"]["m"], env.L["refs"]["sim"]
    d0 = PB.cands_digest(m, sim)
    kit = GB.Kit(FakeBench, runner=fake_runner, geometry=GEOMF)
    with BR.authority_watch() as calls:
        out = GB.phases(env, artifacts, kit, library=library, can_start=can_start)
    assert PB.cands_digest(m, sim) == d0 and "cands" not in vars(sim)
    return env, out, calls


@pytest.mark.parametrize("k", [0, 1])
def test_g_arms_run_in_the_deployed_phase_with_matched_starts_restoration_and_one_decision(fake_w53, monkeypatch, k):
    E = D2T.episode(fake_w53, W=p1b_world(monkeypatch))
    held = E.B.H.move
    arts = [art("decline"), art("plain"), art("cand")]
    env, out, calls = p1b_phases(E, k, arts)
    assert calls == [] and not any(auth.FLAGS.values()) and E.B.H.move is held
    assert auth.bounds_hash(E.B.bounds_get()) == env.guard.frozen and env.S.digest_now() == env.S.hash
    assert set(out["runs"]) == {"C0"} | {a["label"] for a in arts} and all(set(v) == set(GB.REPEATS) for v in out["runs"].values())
    assert {p for p, _, _ in out["order"]} == {"D"} and all(mv["phase"] == "D" for mv in env.guard.moves)
    assert not any(x.get("refused") for x in env.guard.log)
    real = [r for b in out["runs"].values() for r in b.values() if "start_digest" in r and not r.get("alias_of")]
    assert real and all(r["start_digest_equal"] and r["restore_ok"] for r in real)
    for a in arts:
        ds = [out["runs"][a["label"]][r]["decision"] for r in GB.REPEATS]
        assert ds[0]["decision_from"] == "computed in repeat 1" and all(d["decision_from"].startswith("repeat 1") for d in ds[1:])
        assert len({json.dumps(d.get("plan"), sort_keys=True, default=str) for d in ds}) == 1
    dec = out["runs"]["G_decline"][1]
    assert dec["decision"]["available"] is False and dec["end"] == "intervention not available" and dec["decision"]["p1b"]["mode"] == "declined"
    cand = out["runs"]["G_cand"][1]["decision"]
    assert cand["config"].startswith("g:") and cand["generated_candidates"] == {str(i): ["g30_0_6"] for i in range(3)}


def test_a_g_arm_aliases_only_within_its_candidate_configuration(fake_w53, monkeypatch):
    E = D2T.episode(fake_w53, W=p1b_world(monkeypatch))
    env, out, _ = p1b_phases(E, 0, [art("plain"), art("cand")])        # the replan site: the plain plan equals C0's queue
    assert out["aliases"] == {"G_plain": "C0"}                           # same plan, same (base) configuration: identical
    cand = out["runs"]["G_cand"]
    assert all(cand[r]["executed"] and not cand[r].get("alias_of") and cand[r]["decision"]["config"].startswith("g:") for r in GB.REPEATS)
    assert any(d["branch"] == "G_cand" for d in out["duplicates"])      # same plan, other configuration: executed, recorded


def test_g_arms_with_the_library_and_a_group_that_does_not_fit(fake_w53, monkeypatch):
    E = D2T.episode(fake_w53, W=p1b_world(monkeypatch))
    env, out, _ = p1b_phases(E, 1, [art("plain")], library=True, can_start=lambda g: g != "D2")
    assert set(out["runs"]) == {"C0", *GB.LIBRARY, "G_plain"}
    assert out["not_run_groups"] == ["D2", "D3"]
    assert all(out["runs"][b][r].get("not_run") for b in out["runs"] for r in (2, 3))


def test_artifact_labels_must_differ_from_the_library(fake_w53, monkeypatch):
    E = D2T.episode(fake_w53, W=p1b_world(monkeypatch))
    with pytest.raises(AssertionError):
        p1b_phases(E, 0, [{**art("plain"), "label": "B3"}])


# ================================================================== earlier intervention: the initial-plan hook
def test_the_initial_plan_hook_fires_once_keeps_the_deployed_episode_for_c0e_and_restores(fake_w53, monkeypatch):
    W = p1b_world(monkeypatch)
    ref = D2T.outcome(D2T.episode(fake_w53, W=W).rec)
    make0 = W.G.make_plan
    calls = []

    def decide(m, st, max_moves, stack, plan0):
        calls.append(max_moves)
        return GB.early_decider("C0e")(m, st, max_moves, stack, plan0)
    with GB.initial_plan_hook(W.G, decide, digest=lambda m, st: "d0") as h:
        rec = D2T.episode(fake_w53, W=W).rec
    assert W.G.make_plan is make0 and calls == [W.G.MAX_MOVES] and h["fired"] and h["used"] == "deployed" and h["start_digest"] == "d0"
    assert D2T.outcome(rec) == ref                                      # the control is the deployed episode


def test_the_initial_plan_hook_runs_an_artifact_through_the_interface_and_keeps_later_calls_deployed(fake_w53, monkeypatch):
    W = p1b_world(monkeypatch)
    kit = GB.Kit(FakeBench, runner=fake_runner, geometry=GEOMF)
    record = {}
    n = {"plans": 0}
    make0 = W.G.make_plan

    def counting(*a, **kw):
        n["plans"] += 1
        return make0(*a, **kw)
    W.G.make_plan = counting
    with GB.initial_plan_hook(W.G, GB.early_decider("G", kit=kit, art=art("cand"), record=record)) as h:
        E = D2T.episode(fake_w53, W=W)
    assert W.G.make_plan is counting and h["fired"] and record["sandbox"]["stage"] == "valid"
    assert h["used"] in ("arm", "deployed") and (h["used"] == "deployed" or h["p1b"]["mode"] in ("full", "partial"))
    assert n["plans"] >= len(E.rec["plans"]) - 1                         # later plans: the deployed planner
    assert all("p1b" not in p for p in E.rec["plans"][1:]) and (("p1b" in E.rec["plans"][0]) == (h["used"] == "arm"))
    with GB.initial_plan_hook(W.G, GB.early_decider("G", kit=kit, art=art("decline"), record={})) as h2:
        D2T.episode(fake_w53, W=W)
    assert h2["used"] == "deployed"


def test_a_declined_early_artifact_leaves_the_deployed_candidates_for_the_episode(fake_w53, monkeypatch):
    W = p1b_world(monkeypatch)
    kit = GB.Kit(FakeBench, runner=fake_runner, geometry=GEOMF)
    make0, ids = W.G.make_plan, []

    def watching(m, *a, **kw):
        ids.append({c["id"] for cs in m.cands for c in cs})
        return make0(m, *a, **kw)
    W.G.make_plan = watching
    rec = {}
    with GB.initial_plan_hook(W.G, GB.early_decider("G", kit=kit, art=art("cand_decline"), record=rec)) as h:
        D2T.episode(fake_w53, W=W)
    assert h["used"] == "deployed" and rec["p1b"]["mode"] == AP.DECLINED
    assert ids and not any(i.startswith("g30") for s_ in ids for i in s_)   # no generated candidate after the decline


def test_the_initial_plan_hook_ignores_non_nominal_planning_calls():
    G = types.SimpleNamespace(MAX_MOVES=4, make_plan=lambda m, cond, st, max_moves=4, **kw: {"action": "SELECT", "cond": cond})
    with GB.initial_plan_hook(G, lambda *a: {"action": "SELECT", "arm": True}) as h:
        assert G.make_plan(None, "tolerance", ())["cond"] == "tolerance" and not h["fired"]
        assert G.make_plan(None, "nominal", ()).get("arm") and h["fired"]


def test_the_tolerance_arm_resets_the_margin(fake_w53, monkeypatch):
    seen = {}

    def plan0(m, method, st, max_moves=4, cal=None):
        seen["method"], m.margin_m = method, cal["bound_xy_m"]
        return {"action": "SELECT", "steps": []}
    m = types.SimpleNamespace(sim=None, margin_m=0.0)
    p = GB.early_decider("TOLe", cal={"bound_xy_m": 0.004})(m, (), 4, None, plan0)
    assert p["action"] == "SELECT" and seen["method"] == "tolerance" and m.margin_m == 0.0


# ================================================================== evidence (B and C)
def _rows():
    import p1b_gap_analysis as GA
    return GA.rows()


@pytest.mark.skipif(not (P1A / "attempt2/outputs").exists(), reason="P1a attempt-2 archive not present")
def test_bundles_of_every_archived_refusal_carry_no_privileged_field_and_c_only_adds_derived_items():
    rows = _rows()
    assert len(rows) == 20
    for key, row in rows.items():
        b = EV.bundle(row, "X01", "B_ordinary_logs")
        c = EV.bundle(row, "X01", "C_structured_evidence")
        assert b["shared"] == c["shared"] and set(c) - set(b) == {"structured"}
        assert I.privileged_paths(b) == [] and I.privileged_paths(c) == []
        assert key not in json.dumps(b) and key.split("@")[0] not in json.dumps(c)   # opaque
        assert b["shared"]["episode_log"]["end"] not in ("complete", "plan executed, goals not met")


def test_the_info_ledger_names_a_derivation_for_every_c_only_item():
    for item, b, c, cls, d in EV.INFO_LEDGER:
        assert c, item                                                  # C has everything B has
        assert (not b) == bool(d), item                                 # C-only items are derived and say how
        assert (not b) <= (cls == "derived"), item


def test_feedback_maps_the_end_and_keeps_privileged_run_fields_out():
    def run(end, goals, avail=True):
        return {"decision": {"available": avail, "plan": {"steps": []}}, "executed": True, "end": end, "steps": 600, "goals_end": goals, "within_horizon": True,
                "moves": [{"object": 0, "candidate": "x", "steps": 150, "grasped": True, "stop": None, "xy_err_m": 0.003, "held": True, "complete": True}],
                "truth_after": [[0, 0, 0]], "audit": {"x": 1}, "disturbed_max_m": 0.0, "goals_S": [True, False, False], "safety": {"monitor_stop": False}}
    runs = {"C0": prods({r: run("plan executed, goals not met", [True, False, False]) for r in (1, 2, 3)}, "C0"),
            "G_x": prods({r: run("complete", [True, True, True]) for r in (1, 2, 3)}, "G_x")}
    fb_b = EV.feedback("D01", "G_x", runs, "B_ordinary_logs")
    fb_c = EV.feedback("D01", "G_x", runs, "C_structured_evidence")
    rep = fb_b["repeats"]["1"]
    assert rep["artifact_run"]["end"] == "plan executed" and rep["c0_run"]["end"] == "plan executed"
    assert rep[I.EVALUATOR_KEY] == {"artifact": {"goals_satisfied_at_end": [True, True, True], "complete": True},
                                    "c0": {"goals_satisfied_at_end": [True, False, False], "complete": False}}
    assert "xy_err_m" not in json.dumps(fb_b) and "held" not in rep["artifact_run"]["moves"][0]
    assert I.privileged_paths(fb_c, allow_evaluator=True) == [] and fb_c["structured"]["overall"] == "complete in every repeat"
    assert {k for k in fb_c if k not in fb_b} == {"structured"}
    import p1b_adjudicate as AJ
    assert EV.summary(AJ.adjudicate({}, {}))["overall"].startswith("incomplete evidence")
    lg = EV.run_log({"alias_of": "G_other", "decision": {"available": False, "why": "matched start digest differs from the decision check's"}})
    assert lg["same_as_c0"] is False and "alias_of" not in lg and "digest" not in lg["why"] and "G_other" not in json.dumps(lg)
    assert "same_as_another_arm" not in json.dumps(fb_b) and EV.run_log({"alias_of": "C0"})["same_as_c0"] is True


def test_binding_and_groups_match_the_gap_analysis_rule():
    checks = {"candidates": [{"id": "a", "grasp_clearance_m": 0.01, "grasp_nearest": ["x", "hand"], "place_clearance_m": -0.00231, "place_nearest": ["cookie_dough", "hand"], "joint_margin_rad": 0.1},
                             {"id": "b", "grasp_clearance_m": -0.02, "grasp_nearest": ["x", "body"], "place_clearance_m": 0.01, "place_nearest": ["y", "body"], "joint_margin_rad": 0.1}]}
    b = EV.binding(checks)
    assert b["candidate"] == "a" and b["check"] == "place_clearance" and b["deficit"] == pytest.approx(0.00231) and b["neighbour"] == "cookie_dough"
    assert EV.groups(b) == ["PLACE-CLEARANCE", "HAND-INTRUSION-SMALL"]
    j = EV.binding({"candidates": [{"id": "c", "grasp_clearance_m": 0.01, "grasp_nearest": None, "place_clearance_m": 0.01, "place_nearest": None, "joint_margin_rad": -0.02}]})
    assert j["check"] == "joint_margin" and EV.groups(j) == ["JOINT-MARGIN"]


# ================================================================== capability artifact: schema and lifecycle
CODE = GOOD


def artifact(**kw):
    rec = {"id": "p1b.goal_tolerant", "version": 1, "parent_version": None, "implementation_sha256": AR.sha(CODE),
           "provenance": {"session": "s1", "condition": "C_structured_evidence", "revision": 0, "model": "claude-opus-5-5", "effort": "high",
                          "ledger_ref": "unavailable", "evidence_bundle_sha256": "0" * 64},
           "type": "I_composition",
           "preconditions": [{"field": "refused_move_checks.binding.phase", "op": "==", "value": "place", "evidence_level": "E0"}],
           "failure_signature": {"description": "placement clearance short by a few mm", "predicates": [{"field": "binding.deficit", "op": "<", "value": 0.006, "evidence_level": "E0"}],
                                 "not_case_specific": True},
           "intervention": {"entry_point": "intervene", "output_kinds": ["target_set"], "sites": ["refusal"]},
           "dependencies": [], "expected_effects": ["a goal target inside the predicate with more clearance"],
           "safety_requirements": {"deployed_checks_unchanged": True, "dispatch_revalidation_unchanged": True, "reads_privileged": False,
                                   "modifies_protected": False, "within_trained_envelope": True},
           "falsification_test": {"statement": "s", "procedure": "p", "refutes_if": "r", "result": "not_run"},
           "verification": {"static": "t", "contract_tests": "t", "cpu_replay": "t", "matched": []},
           "lifecycle": {"status": "generated", "history": []},
           "rollback": {"previous_active": None, "procedure": "ag007r_lifecycle.rollback (byte-exact, hash-checked)"}}
    for k, v in kw.items():
        rec[k] = v
    return rec


def case(panel="development", site="refusal", **kw):
    return {"case": "D01", "panel": panel, "site": site, "repeats": 3, "category": "effective", "complete_all_repeats": True, "beyond_library": True,
            "unsafe": False, "regression": False, "goals_lost": 0, "audit_rejections": 0, **kw}


TYPE_II = {"primitive": "push", "why_type_i_is_insufficient": "w", "draft_safety_contract": "d", "required_monitors": ["contact force"], "test_plan": "t"}


def test_the_schema_uses_only_the_implemented_keywords_and_a_valid_record_passes():
    assert AR.schema_problems(AR.load_schema()) == []
    assert AR.problems(artifact(), CODE) == []
    assert AR.schema_problems({"type": "object", "oneOf": [{}], "properties": {"a": {"format": "date"}}}) == [
        "#: keyword 'oneOf' is not implemented by the subset validator", "#/properties/a: keyword 'format' is not implemented by the subset validator"]
    with pytest.raises(ValueError):
        AR.validate({}, {"type": "object", "unevaluatedProperties": False})


INVALID = [
    ("missing field", lambda r: {k: v for k, v in r.items() if k != "rollback"}, "missing required"),
    ("extra field", lambda r: {**r, "notes": "x"}, "no value is allowed"),
    ("bad sha", lambda r: {**r, "implementation_sha256": "abc"}, "does not match"),
    ("bad id", lambda r: {**r, "id": "Bad-Id"}, "does not match"),
    ("privileged evidence level", lambda r: {**r, "preconditions": [{**r["preconditions"][0], "evidence_level": "E2"}]}, "must be one of"),
    ("case-specific", lambda r: {**r, "failure_signature": {**r["failure_signature"], "not_case_specific": False}}, "must equal"),
    ("checks changed", lambda r: {**r, "safety_requirements": {**r["safety_requirements"], "deployed_checks_unchanged": False}}, "must equal"),
    ("type II without proposal", lambda r: {**r, "type": "II_new_primitive"}, "missing required 'type_ii_proposal'"),
    ("type II matched", lambda r: {**r, "type": "II_new_primitive", "intervention": {**r["intervention"], "type_ii_proposal": TYPE_II},
                                   "verification": {**r["verification"], "matched": [case()]}}, "more than 0 items"),
    ("type II validated", lambda r: {**r, "type": "II_new_primitive", "intervention": {**r["intervention"], "type_ii_proposal": TYPE_II},
                                     "lifecycle": {"status": "validated", "history": []}}, "must be one of"),
    ("effective without results", lambda r: {**r, "lifecycle": {"status": "development_effective", "history": []}}, "fewer than 1 items"),
    ("repeats below 3", lambda r: {**r, "verification": {**r["verification"], "matched": [case(repeats=2)]}}, "below the minimum"),
    ("bool as integer", lambda r: {**r, "version": True}, "expected type"),
]


@pytest.mark.parametrize("name,mut,msg", INVALID, ids=[x[0] for x in INVALID])
def test_invalid_artifact_records_are_refused(name, mut, msg):
    bad = AR.validate(mut(artifact()))
    assert bad and any(msg in b for b in bad), bad


SCHEMA_PY = ROOT / ".venv-p1b-schema/bin/python"


@pytest.mark.skipif(not SCHEMA_PY.exists(), reason="D12 environment not built (see schema_env/check_schema.py)")
def test_the_schema_is_valid_2020_12_and_the_runtime_validator_agrees_with_jsonschema():
    import subprocess
    recs = [artifact()] + [mut(artifact()) for _, mut, _ in INVALID] + [
        artifact(id="p1b.goal_tolerant\n"), artifact(version=0), artifact(provenance={**artifact()["provenance"], "extra": 1}),
        artifact(type="II_new_primitive", intervention={"entry_point": "intervene", "output_kinds": ["candidate_list"], "sites": ["refusal"], "type_ii_proposal": TYPE_II}),
        artifact(verification={"static": "t", "contract_tests": "t", "cpu_replay": "t", "matched": [case()]}, lifecycle={"status": "development_effective", "history": []}),
        artifact(verification={"static": "t", "contract_tests": "t", "cpu_replay": "t", "matched": [case(site="initial_plan", oracle_timed=True)]}),
        artifact(expected_effects=[]), artifact(preconditions=[]), {"id": 3}, [], "x"]
    r = subprocess.run([str(SCHEMA_PY), "-I", str(P1B / "schema_env/check_schema.py")], input=json.dumps(recs), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["meta_schema_errors"] == [] and out["dialect"].endswith("2020-12/schema") and out["validator"] == "Draft202012Validator"
    assert out["jsonschema"] == "4.25.1"                                 # the pinned, hash-locked version
    for rec, (ok, msgs) in zip(recs, out["verdicts"]):
        assert (AR.validate(rec) == []) == ok, (rec if isinstance(rec, (str, list)) else rec.get("id"), AR.validate(rec), msgs)


def test_semantic_checks_code_hash_protected_tokens_and_runtime_fields():
    assert "implementation_sha256 does not match the code" in AR.problems(artifact(), CODE + "\n")
    assert any("protected" in b for b in AR.problems(artifact(expected_effects=["fixes similar_swap_561007"]), CODE, ["similar_swap_561007"]))
    r = artifact()
    r["preconditions"] = [{"field": "truth.pose", "op": "==", "value": 1, "evidence_level": "E0"}]
    assert any("not a run-time field" in b for b in AR.problems(r, CODE))
    ok2 = artifact(type="II_new_primitive", intervention={"entry_point": "intervene", "output_kinds": ["candidate_list"], "sites": ["refusal"], "type_ii_proposal": TYPE_II})
    assert AR.problems(ok2, None) == []                                 # a gap report has no code


def test_a_submission_cannot_claim_host_owned_fields_and_patterns_refuse_a_trailing_newline():
    assert AR.submission_problems(artifact(), CODE) == []
    for mut in (dict(lifecycle={"status": "validated", "history": []}),
                dict(lifecycle={"status": "generated", "history": [{"to": "validated"}]}),
                dict(verification={"static": "t", "contract_tests": "t", "cpu_replay": "t", "matched": [case()]}),
                dict(falsification_test={"statement": "s", "procedure": "p", "refutes_if": "r", "result": "passed", "result_basis": "x"})):
        assert AR.submission_problems(artifact(**mut), CODE), mut
    assert any("does not match" in b for b in AR.validate(artifact(id="p1b.goal_tolerant\n")))


def test_lifecycle_transitions_follow_the_existence_rules():
    r = AR.transition(artifact(), "validated", "static+contract tests")
    with pytest.raises(ValueError, match="skips"):
        AR.transition(artifact(), "development_effective", "x")
    with pytest.raises(ValueError, match="development_effective needs"):
        AR.transition(r, "development_effective", "x")
    r["verification"]["matched"] = [case(site="initial_plan", oracle_timed=True)]       # oracle-timed results never qualify
    with pytest.raises(ValueError):
        AR.transition(r, "development_effective", "x")
    r["verification"]["matched"] = [case()]
    r = AR.transition(r, "development_effective", "round 2", code=CODE, expected_cases=["D01"])
    with pytest.raises(ValueError, match="transfer_confirmed needs"):
        AR.transition(r, "transfer_confirmed", "x")
    r["verification"]["matched"].append(case(panel="agent_unexposed"))
    r = AR.transition(r, "transfer_confirmed", "final")
    with pytest.raises(ValueError, match="held-out"):
        AR.transition(r, "retained", "x")
    r["verification"]["matched"].append(case(panel="regression", regression=True, beyond_library=False))
    with pytest.raises(ValueError):                                     # a regression blocks every later state
        AR.transition(r, "retained", "x")
    assert AR.validate(r) == [] and [h["status"] for h in r["lifecycle"]["history"]] == ["validated", "development_effective", "transfer_confirmed"]
    rej = AR.transition(r, "rejected", "regression", reason="regression on R01")
    with pytest.raises(ValueError, match="rejected"):
        AR.transition(rej, "validated", "x")
    t2 = artifact(type="II_new_primitive", intervention={"entry_point": "intervene", "output_kinds": ["candidate_list"], "sites": ["refusal"], "type_ii_proposal": TYPE_II})
    with pytest.raises(ValueError, match="Type II"):
        AR.transition(t2, "validated", "x")


def test_registry_keeps_the_code_byte_exact_and_never_promotes_in_p1b(tmp_path):
    rec = artifact()
    aid = AR.register(tmp_path, rec, CODE)
    assert (tmp_path / "providers" / f"{aid}.py").read_text() == CODE
    lc = json.loads((tmp_path / "lifecycle.json").read_text())
    assert lc["providers"][aid]["state"] == "candidate" and lc["providers"][aid]["content_sha256"] == AR.sha(CODE)
    with pytest.raises(ValueError, match="only a retained"):
        AR.retain(tmp_path, rec, aid)
    with pytest.raises(ValueError):
        AR.rollback(tmp_path, "nothing promoted")


# ================================================================== panels
def test_panel_rule_and_disjointness_checks():
    import p1a_pilot as PP
    assert all(PN._order(k) == PP._order(k) for k in ("a@clean", "b@nominal"))
    rows = [{"key": "t1@clean"}, {"key": "t1@nominal"}, {"key": "t2@clean"}, {"key": "t3@nominal"}]
    got = PN.select_unexposed(rows, {"t3"})
    assert sorted(PN.task_of(r["key"]) for r in got) == ["t1", "t2"]
    t1 = next(r for r in got if r["key"].startswith("t1"))
    assert t1["key"] == min(("t1@clean", "t1@nominal"), key=PN._order)
    e = lambda k, s: {"key": k, "task_seed": s}   # noqa: E731
    bad = PN.disjointness({"development": [e("t1@clean", 1)], "regression": [e("t1@nominal", 2)], "unexposed": [e("t9@clean", 1)]})
    assert any("share task" in b for b in bad) and any("share seed" in b for b in bad)


@pytest.mark.skipif(not PN.OUT.exists(), reason="p1b_panels.json not written")
def test_the_written_panels_are_disjoint_complete_opaque_and_reproducible():
    d = PN.load()
    pan = d["panels"]
    assert {n: len(v) for n, v in pan.items()} == PN.SIZES and d["disjointness_problems"] == [] and PN.disjointness(pan) == []
    gap = json.loads(PN.GAP.read_text())
    assert {e["key"] for e in pan["development"]} == set(gap["cases"])
    tasks = {n: {PN.task_of(e["key"]) for e in v} for n, v in pan.items()}
    assert not (tasks["development"] & tasks["unexposed"]) and not (tasks["regression"] & tasks["unexposed"])
    for n, v in pan.items():
        assert [e["case"] for e in v] == [f"{PN.PREFIX[n]}{i + 1:02d}" for i in range(len(v))]
    toks = set(map(str, d["protected_tokens"]))
    assert all(PN.task_of(e["key"]) in toks and str(e["task_seed"]) in toks for v in pan.values() for e in v)
    assert PN.build()["panels"] == pan                                 # the rule reproduces the file


# ================================================================== session (fake model; no paid call)
def blk(name=None, inp=None, i="t", text=None):
    if text is not None:
        return types.SimpleNamespace(type="text", text=text)
    return types.SimpleNamespace(type="tool_use", id=i, name=name, input=inp)


def resp(*blocks, stop="tool_use"):
    u = types.SimpleNamespace(input_tokens=1000, output_tokens=200, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return types.SimpleNamespace(content=list(blocks), stop_reason=stop, usage=u)


def session(tmp_path, script, name="s1", condition="B_ordinary_logs", cfg=None):
    it = iter(script)
    seen = []

    def step(system, messages, tools, plan):
        seen.append(len(messages))
        return next(it)
    v = make_view()
    s = SE.Session(name, condition, step, {"D01": {"condition": condition, "shared": {"case": "D01"}}}, {"D01": v}, {"D01": "snap"},
                   tmp_path / name, cfg=cfg,
                   plan_checker=lambda snap, out: {"valid": True, "action": "SELECT", "snapshot": snap}, runner=fake_runner_code)
    return s, seen


def fake_runner_code(code, view, protected=()):
    return {"stage": "valid", "static": [], "error": None, "interface_error": None, "stdout": "", "output": I.validate_output(view, I.empty_output(view))}


def records(s):
    return [json.loads(x) for x in (s.dir / "transitions.jsonl").read_text().splitlines()]


def test_a_session_round_trip_tools_refused_submission_submission_feedback_and_finish(tmp_path):
    good = {"artifact": artifact(), "code": CODE}
    script = [resp(blk("evidence", {"case": "D01"}, "a"), blk("read_file", {"path": "docs/scale001/m10/ddce/att3/p1b/p1b_panels.json"}, "b"),
                   blk("read_file", {"path": "v2_f047_worker.py", "limit": 100}, "c"), blk("plan_check", {"case": "D01", "code": CODE}, "d")),
              resp(blk("submit", {"artifact": {**artifact(), "id": "bad id"}, "code": CODE}, "e")),
              resp(blk("submit", good, "f")),
              resp(blk("finish", {"summary": "done"}, "g"))]
    s, _ = session(tmp_path, script)
    kind, sub = s.advance()
    assert kind == "submit" and sub["label"] == "G_s1_r1" and s.round == 1 and s.plan_checks == 1
    tr = s.messages[2]["content"]
    assert "not readable" in tr[1]["content"] and tr[1]["is_error"] and not tr[2].get("is_error")
    with pytest.raises(RuntimeError):
        s.advance()
    with pytest.raises(I.InterfaceError):
        s.deliver({"case": "D01", "truth_after": 1})
    with pytest.raises(I.InterfaceError):
        s.deliver({"case": "D01", I.EVALUATOR_KEY: {"complete": False}})        # a verdict outside its declared path
    full = P1AT.reps(P1AT.run_((True, True, True), goals_S=(True, False, False), end="complete", sig="G"))
    s.deliver({"artifact": "G_s1_r1", "round": 1, "cases": {"D01": EV.feedback("D01", "G_s1_r1", refusal_rec("k", G_s1_r1=full)["runs"], "B_ordinary_logs")}})
    assert s.advance() == ("end", "finished by the agent")
    kinds = [r["kind"] for r in records(s)]
    assert kinds[0] == "session_start" and "submission_refused" in kinds and "submission" in kinds and "feedback_generated" in kinds and kinds[-2:] == ["finish", "end"]
    assert "consumed" in kinds and kinds.index("feedback_generated") < kinds.index("consumed", kinds.index("feedback_generated"))
    assert "feedback_visible" not in kinds and not any("cases" in r for r in records(s) if r["kind"] == "feedback_generated")   # hashes only
    assert all(r["session"] == "s1" and r["condition"] == "B_ordinary_logs" for r in records(s))
    assert s.summary()["cost_usd"] == pytest.approx(4 * (1000 * 2 + 200 * 10) / 1e6)   # Sonnet 5.6: input 2, output 10 per MTok


def test_session_limits_cost_guard_turns_and_rounds(tmp_path):
    s, seen = session(tmp_path, [], cfg={"max_cost_usd": 0.01})
    kind, why = s.advance()
    assert kind == "end" and why.startswith("cost limit") and seen == []           # no request sent past the cold bound
    s, _ = session(tmp_path, [resp(blk("evidence", {"case": "D01"}, "a"))] * 3, name="s2", cfg={"max_turns": 2})
    assert s.advance() == ("end", "turn limit") and s.turns == 2
    s, _ = session(tmp_path, [resp(blk("submit", {"artifact": artifact(), "code": CODE}, "a"))], name="s3", cfg={"max_rounds": 1})
    assert s.advance()[0] == "submit"
    s.deliver({"case": "D01"})
    assert s.advance() == ("end", "all submission rounds used")
    assert s.close() and [r for r in records(s) if r["kind"] == "unread"]   # the last feedback was never carried by a request
    s, _ = session(tmp_path, [resp(blk(text="I am done"), stop="end_turn")], name="s4")
    assert s.advance()[1].startswith("model stopped")
    s, seen = session(tmp_path, [], name="s5", cfg={"max_wall_s": 0})
    assert s.advance() == ("end", "active-time limit") and seen == []


def test_long_evidence_and_feedback_are_read_in_parts(tmp_path):
    s, _ = session(tmp_path, [resp(blk("submit", {"artifact": artifact(), "code": CODE}, "a"))], name="pg", cfg={"tool_result_chars": 100})
    first = s.tool("evidence", {"case": "D01"})[0]
    assert "more characters" in first and "offset=100" in first
    full = json.dumps({"view": s.views["D01"], **s.bundles["D01"]}, default=str)
    parts, off = [], 0
    while off < len(full):
        parts.append(s.tool("evidence", {"case": "D01", "offset": off})[0].split("\n...[")[0])
        off += 100
    assert "".join(parts) == full
    s.advance()
    fb = {"case": "D01", "log": "y" * 450}
    s.deliver(fb)
    assert "call feedback with round=1" in s.messages[-1]["content"][-1]["content"]
    got = "".join(s.tool("feedback", {"round": 1, "offset": o})[0].split("\n...[")[0] for o in range(0, 1000, 100))
    assert got == json.dumps(fb) and s.tool("feedback", {"round": 2})[1] is True


def test_sessions_hold_no_panel_membership_and_share_nothing(tmp_path):
    code = CODE + "\nX = 'similar_swap'\n"                              # a token-like name: no check consults a panel
    good = {"artifact": artifact(), "code": code}
    seen = []
    a, _ = session(tmp_path, [resp(blk("plan_check", {"case": "D01", "code": code}, "p"), blk("submit", good, "a"))], name="sa")
    a.runner = lambda c, v, **kw: seen.append(kw) or fake_runner_code(c, v)
    kind, sub = a.advance()
    assert kind == "submit" and "protected_hit" not in sub and seen == [{}] and not hasattr(a, "protected")
    assert "host check" not in str(a.messages) and "protected" not in json.dumps([r for r in records(a) if r["kind"] == "submission"])
    adv = {"artifact": artifact(lifecycle={"status": "validated", "history": []}), "code": CODE}
    c, _ = session(tmp_path, [resp(blk("submit", adv, "a")), resp(blk("finish", {"summary": "x"}, "b"))], name="sc")
    assert c.advance() == ("end", "finished by the agent") and c.round == 0     # host-owned fields refused
    b, _ = session(tmp_path, [resp(blk("finish", {"summary": "x"}, "b"))], name="sb", condition="C_structured_evidence")
    b.advance()
    assert a.messages is not b.messages and a.dir != b.dir and not set(map(id, a.messages)) & set(map(id, b.messages))
    assert all(r["session"] == "sb" for r in records(b))


def test_conditions_b_and_c_differ_only_in_the_evidence_paragraph():
    tb = SE.task_text("B_ordinary_logs", ["D01"], SE.CFG)
    tc = SE.task_text("C_structured_evidence", ["D01"], SE.CFG)
    assert tb.replace(SE.EVIDENCE_TEXT["B_ordinary_logs"], SE.EVIDENCE_TEXT["C_structured_evidence"]) == tc
    for p in SE.READABLE:                                               # readable files exist and none is protected data
        assert (ROOT / p).exists() and not p.endswith((".jsonl", "p1b_panels.json", "p0_analysis.json"))


# ================================================================== outcome accounting of a synthetic full recovery (positive control)
def test_a_synthetic_g_arm_full_recovery_is_recognized_by_the_frozen_outcome_code():
    c0 = P1AT.run_((True, False, False), goals_S=(True, False, False))
    full = P1AT.run_((True, True, True), goals_S=(True, False, False), end="complete", sig="G")
    lost = P1AT.run_((False, True, True), goals_S=(True, False, False), sig="H")
    c, det = PO.category(P1AT.reps(full), P1AT.reps(c0))
    assert c == "effective" and PO.recovery(c, det) == "full"
    c, det = PO.category(P1AT.reps(lost), P1AT.reps(c0))
    assert c != "effective"                                             # a lost goal is never a recovery


# ================================================================== launcher controls (CPU)
def test_the_launcher_refuses_without_a_go_record_and_with_a_forged_one(tmp_path, monkeypatch):
    import p1b_pilot as LP
    monkeypatch.setattr(LP, "GO", tmp_path / "GO_p1b_pilot.json")
    g = LP.go_check()
    assert not g["ok"] and "not authorized" in g["why"][0]
    LP.GO.write_text(json.dumps({"experiment": "ATT3-P1B", "hard_cap_gpu_worker_hours": 12.5, "api_caps_usd": {"session": 20, "stage": 100}}))
    try:                                                                # refused with reasons, never a crash on a missing scope
        why = " | ".join(LP.go_check(paid=True, phase="develop", starting=True)["why"])
    except Exception as e:  # noqa: BLE001
        why = f"crashed: {type(e).__name__}"
    for s in ("frozen manifest", "protocol", "freeze list", "GPU cap", "API caps", "paid-call authorization", "scope"):
        assert s in why, s                                              # 12.5 h exceeds the approved 12 h hard cap
    for cmd in ("export", "develop", "final"):
        with pytest.raises(SystemExit):
            LP.main([cmd])


def test_stop_rules_reject_artifacts_stop_on_safety_and_enforce_the_caps():
    import p1b_pilot as LP
    ok = LP.stop_rules([{"key": "k", "scored": {"artifacts": {"G_a": {}}}}], {"s1": 1.0}, 5.5, 1.0)
    assert ok == {"stop": None, "reject": {}, "sessions_ended": [], "advance": True}
    r = LP.stop_rules([{"key": "k", "scored": {"artifacts": {"G_a": {"regression": True}, "G_b": {"goals_lost": 1}}}}], {}, 5.5, 1.0)
    assert set(r["reject"]) == {"G_a", "G_b"} and r["stop"] is None
    assert "interface fix" in LP.stop_rules([{"key": "k", "scored": {"artifacts": {"G_a": {"unsafe": True}}}}], {}, 5.5, 1.0)["stop"]
    assert "safety stop" in LP.stop_rules([{"key": "k", "safety_stop": "x"}], {}, 5.5, 1.0)["stop"]
    c = LP.CAP_SESSION_USD
    assert (c, LP.CAP_STAGE_USD) == (16.20, 64.80)                                     # core attempt 2
    assert LP.stop_rules([], {"s1": c, "s2": c - 0.1}, 5.5, 1.0)["sessions_ended"] == ["s1"]
    assert LP.stop_rules([], {"s1": c, "s2": c, "s3": c, "s4": c - 0.5}, 5.5, 1.0)["advance"] is True
    assert LP.stop_rules([], {"s1": c, "s2": c, "s3": c, "s4": c}, 5.5, 1.0)["advance"] is False
    assert LP.stop_rules([], {}, 5.5, 5.4)["stop"] == "GPU cap reserve reached"
    assert "archived" in LP.stop_rules([{"key": "k", "branches": {"stop": "k: differs from P1a's archived one"}}], {}, 5.5, 1.0)["stop"]


def test_the_frozen_artifact_selection_rule_is_pre_declared():
    import p1b_pilot as LP
    r = lambda label, rnd, full, part=0, moves=4, rej=False, uns=False, cov=True, valid=1, ex=1: {   # noqa: E731
        "label": label, "round": rnd, "full": full, "partial": part, "moves": moves, "rejected": rej, "unsafe": uns, "complete_coverage": cov,
        "valid_cases": valid, "executed_cases": ex}
    assert LP.selection_rule([r("a", 1, 2), r("b", 2, 3, rej=True), r("c", 3, 2, 1)]) == "c"
    assert LP.selection_rule([r("a", 1, 2, 0, 5), r("b", 2, 2, 0, 4)]) == "b"
    assert LP.selection_rule([r("a", 1, 2, uns=True)]) is None
    assert LP.selection_rule([r("a", 1, 0, 1), r("b", 2, 0, 1)]) == "b"
    assert LP.selection_rule([r("a", 1, 0, 1), r("b", 2, 5, cov=False)]) == "a"       # incomplete evidence never wins (R-02)
    assert LP.selection_rule([r("a", 1, 0), r("b", 2, 0)]) is None                    # no recovery: no qualified artifact (Neon N5)
    assert LP.selection_rule([r("a", 1, 0, 1, moves=0, ex=0), r("b", 2, 0, 1, moves=9)]) == "b"   # abstention never wins the zero-move tie
    assert LP.selection_rule([r("a", 1, 0, valid=0), r("b", 2, 0, valid=0)]) is None   # invalid outputs everywhere: nothing frozen
    assert LP.selection_rule([r("a", 1, 0, 1, moves=0), r("b", 2, 0, 1, moves=3, valid=2)]) == "b"   # more valid cases first
    assert LP.selection_rule([{"label": "z", "round": 1, "full": 9, "partial": 0, "moves": 0, "rejected": False, "unsafe": False}]) is None


@pytest.mark.skipif(not PN.OUT.exists(), reason="p1b_panels.json not written")
def test_round_job_plans():
    import p1b_pilot as LP
    assert len(LP.plan_jobs("0")) == 15 and {m for m, _, _ in LP.plan_jobs("0")} == {"export"}
    assert len(LP.plan_jobs("2")) == 15
    fin = LP.plan_jobs("final")
    early = LP.plan_jobs("early")                                       # its own phase (R-10)
    assert len(fin) == 36 and {j[0] for j in fin} == {"refusal_final"} and len(early) == 6 * 3 * 3   # before the pin: the controls only
    for k in range(0, len(early), 3):                                   # a matched group (task, repeat) is consecutive
        g = early[k:k + 3]
        assert [j[3] for j in g] == list(LP.EARLY_ARMS) and len({(j[1], j[4]) for j in g}) == 1
    assert [j[2] for j in fin] == list(range(len(fin))) and [j[2] for j in early] == list(range(len(early)))   # job index = position
    pan = PN.load()["panels"]
    order = [e["list_index"] for e in pan["unexposed"] + pan["regression"] + pan["development"]]
    assert [j[1] for j in fin if j[0] == "refusal_final"] == order     # unexposed first, then regression, then development
    li = {j[1] for j in early}
    assert li <= {j[1] for j in fin} and len(li) == 6                   # the dead-end tasks are development cases
    with pytest.raises(ValueError):
        LP.plan_jobs("5")


# ================================================================== opportunity analysis (CPU; designer-only)
@pytest.mark.parametrize("kind", ["tolerance", "budget", "library", "impossible"])
def test_opportunity_positive_controls_are_classified_as_constructed(kind):
    import p1b_opportunity as OP
    c = OP.synthetic(kind)
    r = OP.classify(c)
    assert r["category"] == c["expect"], r
    if kind == "tolerance":
        assert r["elements"] == ["goal_tolerant_target"] and all(s["clearance_m"] >= 0 for s in r["sequence"])
    if kind == "budget":
        assert r["moves_needed"] == 3


def test_opportunity_uses_the_deployed_axes_and_reproduces_the_archived_margins():
    import p1b_opportunity as OP
    import v2_f039_bench as B
    assert OP.CYL_AXES_DEPLOYED == tuple(B.CYL_AXES_DEG)
    if (P1A / "attempt2/outputs").exists():
        v = OP.validate()
        assert v["candidates"] == 204 and v["max_abs_error_m"] < 1e-12


# ================================================================== D15: earlier-intervention seeding and episodes
import p1b_early as EA  # noqa: E402
import p1b_pilot as PI  # noqa: E402
import p1b_rounds as RD  # noqa: E402
import p1b_transport as TR  # noqa: E402

BR = PB.BR


def test_repeat_seeds_are_predetermined_distinct_and_the_first_is_the_deployed_seeding():
    s1, s2, s3 = (EA.repeat_seed(561207, r) for r in (1, 2, 3))
    assert s1 == {"repeat": 1, "globals": 561207, "controller": 561207 * 100}    # a4_run / p1a_pilot worker seeding
    assert s2["globals"] == s2["controller"] == BR.rep_seed(561207, 2) == 561207 * 1000 + 952
    assert s3["globals"] == BR.rep_seed(561207, 3) and len({s1["globals"], s2["globals"], s3["globals"]}) == 3
    assert EA.repeat_seed(561207, 2) == s2                              # a pure function of (task seed, repeat): every arm gets the same


def test_apply_seed_sets_every_controller_and_resets_counters():
    a, b, sw = D2T.ctls()
    a.cnt["n"] = 9
    got = []
    EA.apply_seed(EA.repeat_seed(7, 2), (a, b, sw), got.append)
    assert got == [BR.rep_seed(7, 2)] and a.seed == BR.rep_seed(7, 2) and a.cnt["n"] == 0


def early_run(fake_w53, W, kind, r, kit=None, name=None):
    fake_w53["W53"] = W.W53
    B = D2T.FakeBackend(W)

    def seed_globals(s):
        np.random.seed(s)
        random.seed(s)
    decide = GB.early_decider(kind, kit=kit, art=art(name) if name else None, record={})
    row = EA.episode(W.W59, W.G, W.Sim, D2T.TASK, "clean", D2T.ctls, decide, EA.repeat_seed(D2T.TASK["seed"], r), seed_globals, B.physics_digest,
                     lambda sim, t: D2T.fake_goals(t, B.truth(sim, t)))
    return {**row, "task": "T", "arm": kind if not name else f"G_{name}"}


def test_early_episodes_have_matched_starts_preserve_the_scene_and_c0e_repeat_1_is_the_deployed_episode(fake_w53, monkeypatch):
    W = p1b_world(monkeypatch)
    ref = D2T.episode(fake_w53, W=W, seed=7).rec                         # the deployed episode, deployed seeding
    kit = GB.Kit(FakeBench, runner=fake_runner, geometry=GEOMF)
    rows = [early_run(fake_w53, W, "C0e", r) for r in (1, 2, 3)] + [early_run(fake_w53, W, "G", r, kit, "cand") for r in (1, 2, 3)] + \
           [early_run(fake_w53, W, "G", r, kit, "decline") for r in (1, 2, 3)]
    c0 = rows[0]["episode"]
    assert (c0["end"], c0["steps"], c0["goals_met"], len(c0["moves"]), len(c0["refusals"])) == \
           (ref["end"], ref["steps"], list(ref["goals_met"]), len(ref["moves"]), len(ref["refusals"]))
    sc = EA.scene_check(rows)
    assert sc["initial_scene_preserved"] and sc["matched_start_per_repeat"] == {1: True, 2: True, 3: True}
    assert all(r["hook_fired"] for r in rows) and rows[3]["hook_used"] == "arm" and rows[6]["hook_used"] == "deployed"
    link = EA.archive_link(rows[0], {"end": ref["end"], "steps": ref["steps"], "moves": ref["moves"], "refusals": ref["refusals"]})
    assert link == {**link, "compared": True, "equal": True}
    s = RD.early_summary(rows, arms_expected=("C0e", "G_cand", "G_decline"), tasks_expected=("T",))
    t = s["tasks"]["T"]
    assert t["matched_start"] == {1: True, 2: True, 3: True} and t["incomplete_repeats"] == []
    assert set(t["comparisons"]) == {"G_cand vs C0e", "G_decline vs C0e"} and t["comparisons"]["G_decline vs C0e"]["verdict"] == "equal"


def test_early_summary_accounts_missing_infrastructure_and_unmatched_repeats_and_compares_each_control():
    def row(arm, rep, d="s", **ep):
        e = {"end": "complete", "steps": 500, "goals_met": [True, True, True], "moves": [1, 2], "refusals": [], **ep}
        return {"task": "T", "arm": arm, "repeat": rep, "start_digest": d, "episode": e}
    fail = {"end": "dead end", "goals_met": [True, False, False], "refusals": [1]}
    recs = [row("C0e", 1, **fail), row("B3e", 1), row("G_x", 1),
            row("C0e", 2, **fail), row("B3e", 2, d="other"), row("G_x", 2),     # unmatched start: not compared
            row("C0e", 3, **fail), row("G_x", 3)]                                 # B3e repeat 3 missing: not run
    recs.append({"task": "T", "arm": "TOLe", "repeat": 1, "infrastructure": "boom"})
    s = RD.early_summary(recs, arms_expected=("C0e", "B3e", "TOLe", "G_x"), tasks_expected=("T", "U"))["tasks"]
    t = s["T"]
    assert t["matched_start"] == {1: False, 2: False, 3: False}         # TOLe never matched; repeat 2 digest differs; repeat 3 B3e missing
    assert t["arms"]["B3e"][3]["status"] == "not_run" and t["arms"]["TOLe"][1]["status"] == "uncertain" and 3 in t["incomplete_repeats"]
    assert set(t["comparisons"]) == {"G_x vs C0e", "G_x vs B3e", "G_x vs TOLe"}
    assert all(v["verdict"] == "not compared" for v in t["comparisons"].values())
    assert s["U"]["incomplete_repeats"] == [1, 2, 3]                    # an expected task without rows is incomplete, not absent
    ok = RD.early_summary(recs[:3] + [row("TOLe", 1)], controls=("C0e", "B3e", "TOLe"))["tasks"]["T"]["comparisons"]
    assert ok["G_x vs C0e"]["repeats"][1] == "better" and ok["G_x vs B3e"]["repeats"][1] == "equal"


# ================================================================== rounds: assembly, scoring, feedback, pin
def sub_(label, kind="I_composition", code="code", session=None, cond=None):
    """A submission as p1b_session makes it: the host-owned fields bound to the exact code and the session (R-12)."""
    a = artifact()
    a["type"] = kind
    s = session or (label.split("_")[1] if label.count("_") >= 2 else "s1")
    a["implementation_sha256"] = AR.sha(code)
    a["provenance"] = {**a["provenance"], "session": s, "condition": cond or ("C_structured_evidence" if s in ("s3", "s4") else "B_ordinary_logs")}
    return {"label": label, "artifact": a, "code": code, "code_sha256": AR.sha(code)}


def test_assemble_is_write_once_and_separates_gap_reports(tmp_path):
    a = RD.assemble(tmp_path, "1", [("s1", "B_ordinary_logs", sub_("G_s1_r1")), ("s3", "C_structured_evidence", sub_("G_s3_r1", "II_gap_report"))])
    assert a["executed"] == ["G_s1_r1"] and a["gap_reports"] == ["G_s3_r1"]
    with pytest.raises(FileExistsError):
        RD.assemble(tmp_path, "1", [("s1", "B_ordinary_logs", sub_("G_s1_r1"))])
    with pytest.raises(ValueError):
        RD.assemble(tmp_path, "2", [("s1", "B", sub_("X")), ("s2", "B", sub_("X"))])


def prod(x, arm, r):
    """A fixture run as d2_branch.run_record writes it: the identity (branch, repeat, seed, start digest) and the
    host fields every recorded run carries (p1b_adjudicate.record_problems). The fixture's own fields are kept."""
    if not isinstance(x, dict):
        return x
    x = copy.deepcopy(x)
    x.setdefault("branch", arm)
    x.setdefault("repeat", int(r))
    if x.get("not_run") or x.get("infrastructure"):
        return x
    for k, v in (("seed", None if int(r) == 1 else 1000 + int(r)), ("start_digest", f"digest{r}"), ("restore_ok", True), ("start_digest_equal", True), ("decision", {}),
                 ("executed", False), ("end", None), ("goals_S", [False, False, False]), ("goal_check_agrees", True)):
        x.setdefault(k, v)
    x.setdefault("goals_end", list(x["goals_S"]))
    if arm != "C0" and isinstance(x["decision"], dict):                # the decision context the production record carries
        x["decision"] = {"left": 3, **({"available": True, "plan": {}} if x["executed"] else {}), **x["decision"]}
    x["safety"] = {"monitor_stop": False, "safety_rejection": None, "disturbed": False, **(x.get("safety") or {})}
    if x["executed"]:
        x.setdefault("within_horizon", True)
        x.setdefault("steps", 0)
        x.setdefault("cost", {})
    return x


def prods(runs, arm):
    return {r: prod(x, arm, r) for r, x in runs.items()}


def refusal_rec(key, **arms):
    c0 = P1AT.run_((True, False, False), goals_S=(True, False, False))
    return {"key": key, "runs": {"C0": prods(P1AT.reps(c0), "C0"), **{k: prods(v, k) for k, v in arms.items()}}}


def test_score_refusal_full_recovery_regression_and_incomplete_groups():
    full = P1AT.reps(P1AT.run_((True, True, True), goals_S=(True, False, False), end="complete", sig="G"))
    lost = P1AT.reps(P1AT.run_((False, True, True), goals_S=(True, False, False), sig="H"))
    nr = {r: {"not_run": True} for r in PO.REPEATS}
    sc = RD.score_refusal(refusal_rec("k", G_a=full, G_b=lost, G_c=nr), ["G_a", "G_b", "G_c", "G_d"])
    assert sc["G_a"]["recovery"] == "full" and not sc["G_a"]["regression"] and not sc["G_a"]["incomplete"]
    assert sc["G_b"]["regression"] and sc["G_b"]["goals_lost"] > 0
    assert sc["G_c"]["incomplete"] and sc["G_c"]["recovery"] != "full" and sc["G_d"]["category"] == "missing" and sc["G_d"]["incomplete"]
    c0 = P1AT.reps(P1AT.run_((True, False, False), goals_S=(True, False, False)))
    lib5 = {b: c0 for b in RD.LIBRARY_ARMS}
    ctl = {b: c0 for b in RD.CONTROLS}
    lib = RD.score_refusal(refusal_rec("k", G_a=full, **{**lib5, "B3": full}, **ctl), ["G_a"], final=True)["G_a"]
    assert lib["library_effective"] is True and lib["beyond_library_full"] is False and lib["beyond_all_full"] is False
    unk = RD.score_refusal(refusal_rec("k", G_a=full, C1=c0, **ctl), ["G_a"], final=True)["G_a"]      # four library arms missing
    assert unk["library_valid"] is False and unk["beyond_all_full"] is None and unk["stringent_no_effective_library"] is None
    res = RD.round_results([{"branches": {"refusal": refusal_rec("k", G_a=full, G_c=nr)}}], [{"label": "G_a", "session": "s1"}, {"label": "G_c", "session": "s2"}], "1", ["k"])
    assert res[0]["full"] == 1 and res[1]["incomplete_cases"] == ["k"] and res[1]["full"] == 0 and res[0]["complete_coverage"] and not res[1]["complete_coverage"]
    st = PI.stop_rules(PI.scored_rows([{"key": "k", "branches": {"refusal": refusal_rec("k", G_b=lost)}}], ["G_b"]), {}, None, 0)
    assert "G_b" in st["reject"] and st["stop"] is None


def test_session_feedback_is_development_only_and_per_artifact():
    full = P1AT.reps(P1AT.run_((True, True, True), goals_S=(True, False, False), end="complete", sig="G"))
    rows = [{"branches": {"refusal": refusal_rec("dev@clean", G_a=full, G_b=full)}}]
    fb = RD.session_feedback(rows, "G_a", "B_ordinary_logs", {"dev@clean": "D01"})
    assert list(fb) == ["D01"] and "G_b" not in json.dumps(fb) and "dev@clean" not in json.dumps(fb)
    with pytest.raises(PermissionError):
        RD.session_feedback(rows + [{"branches": {"refusal": refusal_rec("unexposed@nominal", G_a=full)}}], "G_a", "B_ordinary_logs", {"dev@clean": "D01"})


def bound_row(label="G_s1_r2", code="c1", rnd="2"):
    s = sub_(label, code=code)
    return {"label": label, "session": s["artifact"]["provenance"]["session"], "condition": s["artifact"]["provenance"]["condition"], "round": rnd,
            "artifact": s["artifact"], "artifact_sha256": RD._sha(s["artifact"]), "code": code, "sha256": AR.sha(code), "parent_label": None}


def pinned(tmp_path):
    return RD.pin_final(tmp_path, {"s1": bound_row(), "s3": None}, sessions_closed=True)


def test_the_final_pin_precedes_final_access_and_detects_tampering(tmp_path):
    with pytest.raises(PermissionError):
        RD.pin_final(tmp_path, {}, sessions_closed=False)
    for sub in ("roundfinal", "roundearly"):
        (tmp_path / sub / "x" / sub).mkdir(parents=True)
        (tmp_path / sub / "x" / sub / "w00_EARLY.jsonl").write_text("{}\n")
        with pytest.raises(PermissionError):
            RD.pin_final(tmp_path / sub / "x", {}, sessions_closed=True)   # a final-round or early row already exists
    pin = pinned(tmp_path)
    assert pin["sessions_without_artifact"] == ["s3"] and [a["label"] for a in RD.verify_pin(tmp_path, pin["pin_sha256"])] == ["G_s1_r2"]
    with pytest.raises(FileExistsError):
        pinned(tmp_path)
    with pytest.raises(PermissionError):
        RD.verify_pin(tmp_path, "0" * 64)
    f = tmp_path / "roundfinal" / "artifacts.json"
    f.write_text(f.read_text().replace('"c1"', '"c2"'))
    with pytest.raises(PermissionError):
        RD.verify_pin(tmp_path, pin["pin_sha256"])


def test_selection_reads_development_results_only_and_never_a_rejected_artifact():
    ok = {"complete_coverage": True, "valid_cases": 3, "executed_cases": 3}
    rs = [{"label": "a", "round": 1, "rejected": False, "unsafe": False, "full": 2, "partial": 0, "moves": 9, **ok},
          {"label": "b", "round": 2, "rejected": True, "unsafe": False, "full": 5, "partial": 0, "moves": 1, **ok},
          {"label": "c", "round": 3, "rejected": False, "unsafe": False, "full": 2, "partial": 0, "moves": 9, **ok}]
    assert PI.selection_rule(rs) == "c" and PI.selection_rule(rs[1:2]) is None


# ================================================================== authorization lifecycle
def test_the_go_lifecycle_scopes_orders_and_consumes_phases():
    L = PI.lifecycle
    assert L("export", "g1", ["export"], [], True) == []
    assert any("scope" in w for w in L("develop", "g1", ["export"], [], True))
    assert any("not ended complete" in w for w in L("develop", "g1", ["develop"], [], True))
    rows = [{"event": "start", "phase": "export", "go_sha256": "g1"}]
    assert any("already started" in w for w in L("export", "g1", ["export"], rows, True))          # consumed: never twice
    assert L("export", "g1", ["export"], rows, False) == [] and L("export", "g2", ["export"], rows, False) != []   # workers: own GO only
    rows.append({"event": "end", "phase": "export", "go_sha256": "g1", "outcome": "stopped"})
    assert any("has ended" in w for w in L("export", "g1", ["export"], rows, False))
    assert any("not ended complete" in w for w in L("develop", "g2", ["develop"], rows, True))      # a stopped export blocks develop
    ok = [{"event": "start", "phase": "export", "go_sha256": "g1"}, {"event": "end", "phase": "export", "go_sha256": "g1", "outcome": "complete"}]
    assert L("develop", "g2", ["develop"], ok, True) == []
    ok += [{"event": "start", "phase": "develop", "go_sha256": "g2"}, {"event": "end", "phase": "develop", "go_sha256": "g2", "outcome": "complete"}]
    assert any("not pinned" in w for w in L("final", "g3", ["final"], ok, True)) and L("final", "g3", ["final"], ok, True, pin_exists=True) == []


def test_go_check_refuses_without_a_go_and_the_cli_never_runs_a_phase_without_one(monkeypatch, tmp_path):
    monkeypatch.setattr(PI, "GO", tmp_path / "GO_p1b_pilot.json")
    g = PI.go_check(phase="export", starting=True)
    assert not g["ok"] and "not authorized" in g["why"][0]
    for cmd in ("export", "develop", "final", "early"):
        with pytest.raises(SystemExit) as e:
            PI.main([cmd])
        assert "not authorized" in str(e.value) or "final round refused" in str(e.value)
    assert PI.CAP_H_MAX == 12.0 and PI.phase_of("final") == "final" and PI.phase_of("3") == "develop"


# ================================================================== launcher: cumulative cap, matched early groups
class FakeLauncher:
    def __init__(self, cap_h, stage=None, spawn=None, budget_before_h=None, per_s=100.0):
        self.cap_s, self.stage, self.per_s = cap_h * 3600, Path(stage), per_s
        self.run = {"processes": [], "jobs": []}
        self.started = []

    def used(self):
        return sum(p["seconds"] for p in self.run["processes"])

    def save(self):
        self.stage.mkdir(parents=True, exist_ok=True)
        (self.stage / "RUN.json").write_text(json.dumps(self.run))

    def proc(self, mode, first, n):
        self.started.append((first, PI.CURRENT["job"]))
        self.run["processes"].append({"seconds": self.per_s})
        return {"ok": True, "why": None}

    def finish(self, why):
        self.run["end"] = why
        self.save()
        return why


def test_launch_round_uses_the_cap_left_and_starts_only_whole_early_groups(tmp_path, monkeypatch):
    (tmp_path / "round1").mkdir(parents=True)
    (tmp_path / "round1" / "RUN.json").write_text(json.dumps({"processes": [{"seconds": 3600.0 * 7.5}]}))
    assert PI.gpu_used_h(tmp_path) == pytest.approx(7.5)
    jobs = [("refusal_final", 1, 0)] + [("early", 2, 1 + k, arm, 1) for k, arm in enumerate(PI.EARLY_ARMS)] + \
           [("early", 2, 4 + k, arm, 2) for k, arm in enumerate(PI.EARLY_ARMS)]
    monkeypatch.setattr(PI, "plan_jobs", lambda rnd, stage=None: jobs)
    made = {}

    def cls(cap_h, **kw):
        made["L"] = FakeLauncher(cap_h, per_s=650.0, **kw)
        return made["L"]
    end = PI.launch_round("final", 9.0, launcher_cls=cls, spawn=lambda c, l: None, stage=tmp_path, rows_of=lambda st: [])
    L = made["L"]
    assert L.cap_s == pytest.approx(1.5 * 3600)                          # 9 h cap - 7.5 h used earlier
    assert [j for _, j in L.started] == [0, 1, 2, 3]                     # repeat 1's group fits (3 x 650 s + reserve); repeat 2's does not
    assert end.startswith("early group 2 repeat 2 not started")


def test_develop_rounds_feed_each_session_only_its_own_development_results(tmp_path, monkeypatch):
    full = P1AT.reps(P1AT.run_((True, True, True), goals_S=(True, False, False), end="complete", sig="G"))
    dev = PI.panels()["panels"]["development"][:1]
    monkeypatch.setattr(PI, "panels", lambda: {"panels": {"development": dev}})

    class S:
        def __init__(self, name, kind):
            self.name, self.kind, self.ended, self.cost, self.got, self.n = name, kind, None, 0.0, [], 0
            self.condition = "C_structured_evidence" if name in ("s3", "s4") else "B_ordinary_logs"
            self.cfg, self.round, self.order = {"max_rounds": 4}, 0, []

        def close(self):
            return []

        def _end(self, reason, kind=None):
            self.ended = reason

        def record(self, row):
            pass

        def advance(self):
            self.n += 1
            self.round = self.n
            order.append(self.name)
            if self.n > 2:
                self.ended = "finished by the agent"
                return "end", self.ended
            return "submit", sub_(f"G_{self.name}_r{self.n}", self.kind)

        def deliver(self, fb):
            self.got.append(fb)
    order = []
    ss = {"s1": S("s1", "I_composition"), "s2": S("s2", "I_composition"), "s3": S("s3", "II_gap_report"), "s4": S("s4", "I_composition")}
    launched = []

    def launch(rnd):
        launched.append(rnd)
        arts = json.loads((tmp_path / f"round{rnd}" / "artifacts.json").read_text())
        rec = refusal_rec(dev[0]["key"], **{a["label"]: full for a in arts})
        (tmp_path / f"round{rnd}" / "rows.json").write_text(json.dumps([{"key": dev[0]["key"], "branches": {"refusal": rec}}]))
        return "complete"

    def rows_of(st):
        rs = json.loads((st / "rows.json").read_text())
        for r in rs:
            r["branches"]["refusal"]["runs"] = {b: {int(k): v for k, v in x.items()} for b, x in r["branches"]["refusal"]["runs"].items()}
        return rs
    results, end = PI.develop_rounds(ss, launch, rows_of, stage=tmp_path, replay_check=lambda rows, stage: [])
    assert launched == ["1", "2"] and end == "every session ended"
    for name in ("s1", "s2", "s4"):
        fb = ss[name].got
        assert [f["artifact"] for f in fb] == [f"G_{name}_r1", f"G_{name}_r2"] and list(fb[0]["cases"]) == [dev[0]["case"]]
        assert list(fb[0])[:3] == ["artifact", "round", "summary"] and fb[0]["summary"]["cases"] == 1
        I.assert_runtime_only(fb[0], "feedback", allow_evaluator=True)  # F1: the label key no longer collides
        others = [n for n in ss if n != name]
        assert not any(f"G_{o}_" in json.dumps(fb) for o in others)    # never another session's artifact or result
    assert "never executed" in ss["s3"].got[0]["note"] and {r["label"] for r in results} == {f"G_s{i}_r{k}" for i in (1, 2, 4) for k in (1, 2)}
    pin = PI.close_and_pin(ss, results, stage=tmp_path)
    assert {a["session"] for a in pin["artifacts"]} == {"s1", "s2", "s4"} and pin["sessions_without_artifact"] == ["s3"]
    assert all(a["round"] == "2" for a in pin["artifacts"])            # tie on development results: the later round
    assert order[:4] == list(PI.ORDERS["1"]) and order[4:8] == list(PI.ORDERS["2"])   # counterbalanced B/C order (R-05)


@pytest.mark.skipif(not (P1A / "attempt2/outputs").exists(), reason="P1a attempt-2 archive not present")
def test_built_sessions_are_independent_and_b_and_c_share_the_library_decisions(tmp_path):
    pan = PI.panels()["panels"]["development"]
    write_round0(tmp_path, pan)
    steps = {}
    ss = PI.build_sessions(lambda name, d: steps.setdefault(name, lambda *a: None), stage=tmp_path)
    assert list(ss) == ["s1", "s2", "s3", "s4"] and len({s.dir for s in ss.values()}) == 4
    heads = {n: s.system.split("\n")[0] for n, s in ss.items()}
    assert len(set(heads.values())) == 4                                # a distinct first prompt block: no cache prefix is shared
    assert len({id(s.messages) for s in ss.values()}) == 4 and len({id(s.step) for s in ss.values()}) == 4
    c = dict(SE.CFG)
    for n, s in ss.items():
        b = s.bundles[pan[0]["case"]]
        assert "library_decisions_at_S" in b["shared"]                 # D16: B and C both get the library decisions
        assert ("structured" in b) == (s.condition == "C_structured_evidence") and s.cfg == c
    assert ss["s1"].bundles[pan[0]["case"]]["shared"] == ss["s3"].bundles[pan[0]["case"]]["shared"]
    with pytest.raises(FileExistsError):
        PI.build_sessions(lambda name, d: None, stage=tmp_path)         # never reuses an earlier run's session state


# ================================================================== API budget guards (no paid call)
def test_a_submission_whose_feedback_cannot_be_paid_is_refused_and_the_agent_told_to_finish(tmp_path):
    good = {"artifact": artifact(), "code": CODE}
    # cold bound of the first request ~$0.33 (32k output reserved, Sonnet 5.6 prices); the feedback request's bound adds the result: > $0.35
    s, _ = session(tmp_path, [resp(blk("submit", good, "a")), resp(blk("finish", {"summary": "x"}, "b"))], cfg={"max_cost_usd": 0.35})
    kind, why = s.advance()
    assert kind == "end" and s.round == 0 and s.submissions == [] and len(s.refusals) == 1 and not s.refusals[0]["allowed"]
    tr = s.messages[2]["content"][0]
    assert tr["is_error"] and "Call finish" in tr["content"] and "submission_refused" in [r["kind"] for r in records(s)]


def test_the_investigation_allowance_blocks_tools_but_not_submit(tmp_path):
    good = {"artifact": artifact(), "code": CODE}
    s, _ = session(tmp_path, [resp(blk("evidence", {"case": "D01"}, "a")), resp(blk("evidence", {"case": "D01"}, "b")), resp(blk("submit", good, "c"))],
                   cfg={"allowance_first": 0.00075, "max_cost_usd": 8.0})   # $0.006: one fake turn ($0.004 at Sonnet 5.6 prices) passes, two do not
    kind, _ = s.advance()
    assert kind == "submit"
    first, second = s.messages[2]["content"][0], s.messages[4]["content"][0]
    assert not first.get("is_error") and second["is_error"] and "allowance spent" in second["content"]
    s.deliver({"case": "D01"})
    assert s.phase_cost0 == s.cost and s._allowance() is None         # the revision allowance starts with the feedback


def test_the_prompt_bound_includes_the_provider_reported_context():
    s = types.SimpleNamespace(last_prompt=None, cfg={"context_editing": None}, _chars=lambda: 1000)
    assert SE.Session.prompt_tokens_bound(s, 400) == 400
    s.last_prompt = {"tokens": 50000, "chars": 900}                     # thinking kept in context: no characters, many tokens
    assert SE.Session.prompt_tokens_bound(s, 400) == pytest.approx(50000 + 100 / SE.BV_CPT)
    s.cfg = {"context_editing": {"trigger_tokens": 1}}
    assert SE.Session.prompt_tokens_bound(s, 10 ** 6) == pytest.approx(50040)


# ================================================================== transport (fake client; no paid call)
def test_the_transport_is_the_frozen_one_without_context_editing_and_sends_the_beta_with_it(tmp_path, monkeypatch):
    import acquisition_harness_v2 as HV
    marker = object()
    monkeypatch.setattr(HV, "claude_step_v2", lambda cfg, log: marker)
    assert TR.claude_step_p1b({"context_editing": None}, tmp_path / "l") is marker
    sent = {}

    class Final:
        id, model, stop_reason, content = "m1", "claude-opus-5-5", "end_turn", []
        usage = types.SimpleNamespace(model_dump=lambda: {"input_tokens": 1})
        context_management = {"applied_edits": []}

    class CM:
        def __enter__(self):
            return types.SimpleNamespace(get_final_message=lambda: Final())

        def __exit__(self, *a):
            return False

    def stream(**kw):
        sent.update(kw)
        return CM()
    client = types.SimpleNamespace(beta=types.SimpleNamespace(messages=types.SimpleNamespace(stream=stream)))
    ce = {"trigger_tokens": 100000, "keep_tool_uses": 4, "clear_at_least_tokens": 40000, "keep_thinking_turns": 2}
    cfg = {**SE.CFG, "context_editing": ce}
    step = TR.claude_step_p1b(cfg, tmp_path / "log.jsonl", client=client)
    step("sys", [{"role": "user", "content": "x"}], [], {"max_tokens": cfg["max_tokens"], "ttl": "1h", "bound_usd": 1.0})
    assert sent["betas"] == [TR.BETA] and sent["context_management"] == TR.edits(ce) and sent["thinking"] == {"type": "adaptive"}
    assert [e["type"] for e in sent["context_management"]["edits"]] == ["clear_thinking_20251015", "clear_tool_uses_20250919"]
    log = json.loads((tmp_path / "log.jsonl").read_text())
    assert log["max_tokens"] == cfg["max_tokens"] and log["ttl"] == "1h" and log["applied_edits"] == {"applied_edits": []}
    with pytest.raises(ValueError):
        step("sys", [], [], {"max_tokens": 1, "ttl": "1h", "bound_usd": 1.0})


@pytest.mark.skipif(not (P1A / "attempt2/outputs").exists(), reason="P1a attempt-2 archive not present")
def test_the_opportunity_audit_never_counts_geometric_feasibility_as_a_recovery():
    import p1b_opportunity_audit as OA
    a = OA.audit()["cases"]
    assert {c: v["category"] for c, v in a.items() if v["category"] == "E3"} == {"D03": "E3", "D10": "E3"}
    assert a["D10"]["p1a_mechanism"] == "execution failure" and a["D10"]["executed_recovery"] == "partial"   # planning works; a move failed
    assert a["D03"]["refused_move_joint_blocked"] and a["D03"]["executed_recovery"] == "none"               # geometry passes; the joint check refuses
    assert all(v["executed_recovery"] == "none" for v in a.values() if v["category"] == "E1")             # geometric E1 is not a recovery
    assert all(v["joint_margin"].startswith("not evaluated") for v in a.values())
