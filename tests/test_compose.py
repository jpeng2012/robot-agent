"""Capability composition under uncertain results, stage 1 (M10 C1 turn 42). Mocked motion only; CPU, no model call."""
import json
import random
import subprocess

import pytest

import m10_compose as M
from robot_agent import compose as C

F = frozenset
CAM, COL, GEO = F({"camera"}), F({"colour"}), F({"geometry"})


def kit(estimates=(("doubtful", 1),), gap=1.0, images=None, planner=None, motor=None, **over):
    """A minimal task-free registry. estimates: (reliability, value) per call, or an Exception or any raw return."""
    world, est, img, moves = C.World({"o": {"x": 0.0, "y": 0.0}}), iter(estimates), iter(images or range(99)), []

    def estimate(_):
        e = next(est)
        if isinstance(e, Exception):
            raise e
        return {"value": e[1], "reliability": e[0]} if isinstance(e, tuple) else e

    def go(name, action):
        moves.append((name, action))
        if name == "act":
            world.log("act")
        return motor(name, action, world) if motor else True
    caps = {"see": dict(inputs=(), output="img", fn=lambda: {"value": next(img)}, observes=True, assumptions=CAM, survives=F({"turn"})),
            "look": dict(inputs=(), output="img", fn=lambda: {"value": next(img)}, observes=True, motion="look", assumptions=CAM, survives=F({"turn"})),
            "est": dict(inputs=("img",), output="val", fn=estimate, assumptions=COL, doubts=COL, survives=F({"turn"})),
            "check": dict(inputs=("val", "img"), output="val", fn=lambda v, i: {"value": v, "evidence": {"gap": gap(v, i) if callable(gap) else gap}}, verifies=True, requires={"gap": ("<=", 2)}, assumptions=GEO | CAM, survives=F({"turn"})),
            "agree": dict(inputs=("val", "val"), output="val", fn=lambda a, b: {"value": b, "evidence": {"diff": abs(a - b)}}, verifies=True, requires={"diff": ("<=", 1)}, assumptions=F({"rigid"}), survives=F({"turn"})),
            "pass_on": dict(inputs=("val",), output="val", fn=lambda v: {"value": v, "reliability": "use", "evidence": {"confidence": 1.0}, "reason": "I am certain"}, assumptions=F({"none of yours"}), survives=F({"turn"})),
            "act": dict(inputs=("val",), output=None, motion="task")}
    for k, v in over.items():
        caps[k] = {**caps.get(k, {}), **v}
    reg = {k: C.Capability(k, **v) for k, v in caps.items()}
    plans = {"act": planner or (lambda v, w: {"object": "o", "target": {"v": v}}), "look": lambda w: {"object": "o", "target": {}}}
    return reg, world, plans, go, moves


def go(tree, **kw):
    *args, moves = kit(**kw)
    out = C.run(tree if isinstance(tree, str) else json.dumps(tree), *args)
    json.dumps(out)
    return out, [m[0] for m in moves]


def seq(*a):
    return {"sequence": list(a)}


def fb(*a):
    return {"fallback": list(a)}


def c(call, *ins, out=None, any=False):
    return {"call": call, **({"in": list(ins)} if ins else {}), **({"out": out} if out else {}), **({"accept": ["use", "doubtful"]} if any else {})}


SEE, EST, CHECK, ACT = c("see", out="i"), c("est", "i", out="e", any=True), c("check", "e", "i", out="b"), c("act", "b")


# ---------------------------------------------------------------- trees

@pytest.mark.parametrize("tree,why", [
    ("not json", "not valid JSON"), ("[" * 4000, "not valid JSON"), ("{}", "tree"), ("[]", "tree"), ('{"call":"see","out":"i","call":"act"}', "appears twice"),
    ({"parallel": [SEE]}, "tree"), ({"sequence": []}, "sequence"), ({"sequence": [SEE], "extra": 1}, "extra"), ({"sequence": [SEE], "fallback": [SEE]}, "fallback"),
    ({"retry": 0, "node": SEE}, "retry"), ({"retry": 4, "node": SEE}, "retry"), ({"retry": True, "node": SEE}, "retry"), ({"retry": 1}, "node"),
    (c("launch", out="x"), "unknown capability"), (c("see"), "needs out"), (c("see", out="__class__"), "out"), (c("see", "x", out="i"), "takes 0"),
    (c("est", "nothing", out="e"), "not certain to exist"), (seq(SEE, c("act", "i")), "needs val"), (seq(SEE, SEE), "already used"),
    (seq(SEE, EST, {**c("act", "e"), "accept": ["doubtful"]}), "is an action"), (seq(SEE, EST, {**c("act", "e"), "out": "z"}), "is an action"),
    (seq(SEE, {**EST, "accept": ["no_answer"]}), "accept"), (seq(SEE, {**EST, "reliability": "use"}), "reliability"),
    (seq(SEE, fb(EST, c("est", "i", out="f", any=True)), c("act", "e")), "not certain to exist"),          # only one branch makes it
    (seq(*[c("see", out=f"i{k}") for k in range(25)]), "more than 25 nodes"),
    (seq(seq(seq(seq(seq(seq(seq(seq(SEE)))))))), "deeper"), (" " * 9 + '"' + "x" * 11_000 + '"', "bytes"), ("null", "tree")])
def test_malformed_trees_are_rejected_and_nothing_runs(tree, why):
    out, moves = go(tree if isinstance(tree, str) else json.dumps(tree))
    assert out["outcome"] == "invalid_tree" and why in out["reason"] and not moves and out["calls"] == 0


def test_a_valid_tree_acts_and_a_code_fence_is_allowed():
    out, moves = go("```json\n" + json.dumps(seq(SEE, EST, CHECK, ACT)) + "\n```")
    assert out["outcome"] == "acted" and out["tree_succeeded"] and moves == ["act"]


def test_sequence_stops_and_fallback_takes_the_first_success():
    out, _ = go(seq(SEE, c("est", "i", out="e"), CHECK, ACT))                     # e is doubtful and not accepted
    assert [t["call"] for t in out["trace"]] == ["see", "est"] and out["outcome"] == "abstained"
    out, _ = go(seq(fb(c("see", out="i"), c("look", out="i")), EST, CHECK, ACT))
    assert out["looks"] == 0 and out["outcome"] == "acted"


# ---------------------------------------------------------------- results

@pytest.mark.parametrize("raw", [ValueError("x"), None, 3, {}, {"value": None}, {"value": 1, "reliability": "no_answer"}, {"value": 1, "reliability": "certain"}, {"value": float("nan")},
                                 {"value": float("inf")}, {"value": object()}, {"value": "x" * 30_000}, {"value": 1, "authorized": True}, {"value": 1, "valid": True}, {"value": 1, "evidence": {"gap": float("nan")}},
                                 {"value": 1, "evidence": {"gap": True}}, {"value": 1, "doubts": []}])
def test_a_failed_or_malformed_result_is_no_answer_and_never_acts(raw):
    out, moves = go(seq(SEE, EST, c("act", "e")), estimates=[raw])
    assert out["outcome"] == "abstained" and not moves
    assert out["results"]["r2"]["reliability"] == "no_answer" and out["results"]["r2"]["valid"] is False and out["results"]["r2"]["value"] is None


def test_validity_and_reliability_are_separate():
    out, _ = go(seq(SEE, EST, c("act", "e")))
    r = out["results"]["r2"]
    assert r["valid"] is True and r["reliability"] == "doubtful" and out["outcome"] == "abstained"
    assert set(r) == {"id", "kind", "value", "valid", "reliability", "reason", "evidence", "assumptions", "doubts", "provenance"}      # no permission to move anywhere


def test_the_declared_value_check_applies():
    assert go(seq(SEE, EST, c("act", "e")), estimates=[("use", 99)], est={"valid": lambda v: "out of range" if v > 9 else None})[0]["outcome"] == "abstained"
    assert go(seq(SEE, EST, c("act", "e")), estimates=[("use", "nine")], est={"valid": lambda v: None if v > 9 else "low"})[0]["outcome"] == "abstained"      # a value check that raises


def test_failure_propagates_through_the_tree():
    out, moves = go(seq(SEE, EST, CHECK, ACT), estimates=[RuntimeError("boom")])
    assert "est failed: RuntimeError" in out["reason"] and out["calls"] == 2 and not moves


# ---------------------------------------------------------------- reliability updates

def test_confidence_alone_never_lifts_a_doubtful_value():
    assert go(seq(SEE, EST, c("pass_on", "e", out="b", any=True), c("act", "b")))[0]["outcome"] == "abstained"
    out, _ = go(seq(SEE, EST, c("act", "e")), estimates=[{"value": 1, "reliability": "use", "evidence": {"confidence": 1.0}, "reason": "sure"}], est={"trusted": False})
    assert out["outcome"] == "abstained"                                          # agent-written code cannot vouch for itself


def test_an_independent_check_on_the_same_observation_lifts_it():
    out, _ = go(seq(SEE, EST, CHECK, ACT))
    lift = out["results"]["r3"]["provenance"]["lifted"][0]
    assert out["outcome"] == "acted" and lift["route"] == "independent check" and lift["observations"] == []


@pytest.mark.parametrize("over", [{"check": {"assumptions": COL}},                                      # shares the assumption in doubt
                                  {"est": {"doubts": F()}, "check": {"assumptions": CAM}},              # everything is in doubt, the camera included
                                  {"check": {"assumptions": F()}},                                      # says nothing about its assumptions
                                  {"est": {"assumptions": F(), "doubts": F()}, "see": {"assumptions": F()}}])
def test_a_check_that_is_not_independent_does_not_lift(over):
    out, _ = go(seq(SEE, EST, CHECK, ACT), **over)
    assert out["outcome"] == "abstained" and "adds no support" in out["reason"]


def test_shared_assumptions_are_disclosed():
    out, _ = go(seq(SEE, EST, c("look", out="j"), c("check", "e", "j", out="b"), ACT))
    lift = out["results"]["r4"]["provenance"]["lifted"][0]
    assert lift["route"] == "new observation" and len(lift["observations"]) == 1 and lift["shared_assumptions"] == ["camera"]


TWO = seq(SEE, EST, c("look", out="j"), c("est", "j", out="f", any=True), c("agree", "e", "f", out="b"), ACT)


def test_new_observations_that_agree_lift_and_an_identical_image_does_not():
    out, _ = go(TWO, estimates=[("doubtful", 1), ("doubtful", 1.5)], est={"doubts": F()})
    assert out["outcome"] == "acted" and {x["route"] for x in out["results"]["r5"]["provenance"]["lifted"]} == {"new observation"}
    out, _ = go(TWO, estimates=[("doubtful", 1), ("doubtful", 1.5)], images=[7, 7], est={"doubts": F()}, agree={"assumptions": COL})
    assert out["outcome"] == "abstained" and "no support" in out["reason"]


def test_two_values_from_one_image_cannot_vouch_for_each_other():
    t = seq(SEE, EST, c("est2", "i", out="f", any=True), c("agree", "e", "f", out="b"), ACT)
    est2 = dict(inputs=("img",), output="val", fn=lambda i: {"value": 1, "reliability": "doubtful"}, assumptions=COL)
    out, moves = go(t, est2=est2)                                                 # found by the random trees: "agree" itself does not mention colour
    assert out["outcome"] == "abstained" and "assumption in doubt (colour)" in out["reason"] and not moves


def test_failing_a_check_does_not_loosen_a_named_doubt():
    t = seq(SEE, EST, fb(CHECK, seq(c("look", out="j"), c("est", "j", out="f", any=True), c("agree", "e", "f", out="b"))), ACT)
    assert go(t, estimates=[("doubtful", 1), ("doubtful", 1)], gap=9)[0]["outcome"] == "acted"
    assert go(t, estimates=[("doubtful", 1), ("doubtful", 1)], gap=9, agree={"assumptions": COL})[0]["outcome"] == "abstained"


def test_new_observations_do_not_lift_a_named_doubt_they_share():
    out, _ = go(TWO, estimates=[("doubtful", 1), ("doubtful", 1)], agree={"assumptions": COL})
    assert out["outcome"] == "abstained" and "assumption in doubt (colour)" in out["reason"]


def test_disagreement_does_not_lift():
    assert go(TWO, estimates=[("doubtful", 1), ("doubtful", 5)])[0]["outcome"] == "abstained"


def test_a_failed_check_puts_the_value_and_its_descendants_in_doubt():
    t = seq(SEE, EST, c("pass_on", "e", out="d"), fb(CHECK, c("pass_on", "e", out="b")), c("act", "d"))
    out, moves = go(t, estimates=[("use", 1)], gap=9)
    assert out["outcome"] == "abstained" and not moves
    assert out["results"]["r2"]["reliability"] == out["results"]["r3"]["reliability"] == "doubtful"


def test_a_failed_check_cannot_be_repeated_or_shopped_around():
    gaps = iter([9, 1, 1, 1])
    out, _ = go(seq(SEE, EST, {"retry": 3, "node": CHECK}, ACT), gap=lambda v, i: next(gaps))
    assert out["outcome"] == "abstained"
    other = dict(inputs=("val", "img"), output="val", fn=lambda v, i: {"value": v, "evidence": {"gap": 0}}, verifies=True, requires={"gap": ("<=", 2)}, assumptions=F({"shape", "camera"}))
    out, _ = go(seq(SEE, EST, fb(CHECK, c("other", "e", "i", out="b")), ACT), gap=9, other=other)
    assert out["outcome"] == "abstained"


def test_repeating_an_estimate_on_the_same_image_cannot_turn_doubtful_into_use():
    out, _ = go(seq(SEE, {"retry": 3, "node": c("est", "i", out="b")}, ACT), estimates=[("doubtful", 1), ("use", 1), ("use", 1), ("use", 1)])
    assert out["outcome"] == "abstained"
    out, _ = go(seq(SEE, {"retry": 3, "node": c("est", "i", out="b")}, ACT), estimates=[RuntimeError(), ("use", 1)])
    assert out["outcome"] == "acted"                                              # but a crash may be retried


# ---------------------------------------------------------------- staleness

def drop(name, action, world):
    world.log("turn")
    if name == "look":
        world.log("drop")
    return True


def test_a_value_ends_with_the_world_it_described():
    out, moves = go(seq(SEE, c("est", "i", out="b"), c("look", out="j"), ACT), estimates=[("use", 1)], motor=drop)
    assert out["outcome"] == "abstained" and "stale: drop" in out["reason"] and "act" not in moves
    out, _ = go(seq(SEE, c("est", "i", out="b"), c("look", out="j"), ACT), estimates=[("use", 1)], motor=lambda n, a, w: w.log("turn") or True)
    assert out["outcome"] == "acted"                                              # turning does not end it


def test_stale_evidence_cannot_support_a_fresh_value():
    out, _ = go(TWO, estimates=[("doubtful", 1), ("doubtful", 1)], motor=drop)
    assert out["outcome"] == "abstained" and "stale" in out["reason"]


def test_a_derived_value_is_no_fresher_than_its_oldest_input():
    reg, world, plans, motor, _ = kit()
    led = C.Ledger(world)
    a = led.record(reg["see"], [], {"value": 1}, 0)
    world.log("drop")
    b = led.record(reg["est"], [a.id], {"value": 1}, world.version)
    assert led.usable(a.id).startswith("stale") and led.usable(b.id).startswith("stale")


def test_an_event_during_the_step_itself_makes_its_result_stale():
    reg, world, plans, motor, _ = kit()
    reg["est"] = C.Capability("est", ("img",), "val", lambda i: world.log("drop") or {"value": 1})
    assert C.run(json.dumps(seq(SEE, c("est", "i", out="b"), ACT)), reg, world, plans, motor)["outcome"] == "abstained"


def test_incompatible_evidence_is_rejected_before_running():
    other = dict(inputs=("img",), output="another object", fn=lambda i: {"value": 1})
    out, _ = go(seq(SEE, EST, c("other", "i", out="x"), c("agree", "e", "x", out="b"), ACT), other=other)
    assert out["outcome"] == "invalid_tree" and "needs val" in out["reason"]


def test_a_failed_branch_leaves_no_usable_name():
    bad = fb(seq(c("look", out="j"), c("est", "j", out="b"), c("check", "b", "j", out="z")), seq(SEE, EST))
    out, moves = go(seq(bad, ACT), estimates=[("use", 1)], gap=9)
    assert out["outcome"] == "invalid_tree"                                       # b does not exist on every path
    reg, world, plans, motor, moves = kit(estimates=[("use", 1)], gap=9)
    out = C.run(json.dumps(seq({"retry": 1, "node": seq(SEE, c("est", "i", out="b"), c("check", "b", "i", out="z"))}, ACT)), reg, world, plans, motor)
    assert out["outcome"] == "abstained" and not moves


def test_the_runner_itself_drops_the_names_of_a_failed_branch(monkeypatch):
    """Second layer: the tree check already rejects such trees, so it is bypassed here."""
    monkeypatch.setattr(C, "parse_tree", lambda t, r: (C._Doc.model_validate({"tree": json.loads(t)}).tree, []))
    inner = seq(SEE, c("est", "i", out="b"), c("check", "b", "i", out="z"))
    for tree in (seq(fb(inner, SEE), ACT), seq(fb(fb(inner), SEE), ACT), seq(fb(seq(SEE, c("est", "i", out="b"), fb(c("check", "b", "i", out="z"))), SEE), ACT)):
        *args, moves = kit(estimates=[("use", 1)], gap=9)
        with pytest.raises(KeyError):
            C.run(json.dumps(tree), *args)
        assert not moves


def test_a_derived_value_expires_with_any_event_that_ends_an_input():
    reg, world, *_ = kit(est={"survives": F({"turn", "drop"})})
    led = C.Ledger(world)
    b = led.record(reg["est"], [led.record(reg["see"], [], {"value": 1}, 0).id], {"value": 1}, 0)
    world.log("drop")
    assert led.usable(b.id).startswith("stale")


# ---------------------------------------------------------------- limits

def test_retry_is_bounded_and_the_call_limit_holds():
    out, _ = go(seq(SEE, {"retry": 3, "node": c("est", "i", out="b")}, ACT), estimates=[RuntimeError()] * 9)
    assert sum(t["call"] == "est" for t in out["trace"]) == 4
    nest = c("est", "i", out="b")
    for _ in range(3):
        nest = {"retry": 3, "node": nest}
    out, _ = go(seq(SEE, nest, ACT), estimates=[RuntimeError()] * 99)
    assert out["calls"] == C.LIMITS["calls"] and out["outcome"] == "abstained" and "call limit" in out["reason"]


def test_at_most_two_looks_and_one_action():
    out, moves = go(seq({"retry": 3, "node": seq(c("look", out="i"), c("est", "i", out="b"), ACT)}), estimates=[RuntimeError()] * 9)
    assert moves == ["look", "look"] and out["looks"] == 2 and out["outcome"] == "abstained"
    out, moves = go(seq(SEE, c("est", "i", out="b"), ACT, ACT), estimates=[("use", 1)], see={"survives": F({"act"})}, est={"survives": F({"act"})})
    assert moves == ["act"] and out["outcome"] == "acted" and not out["tree_succeeded"] and "at most 1" in out["reason"]


# ---------------------------------------------------------------- abstention and the gate

@pytest.mark.parametrize("tree", [SEE, seq(SEE, EST), seq(SEE, EST, c("act", "e"))])
def test_anything_that_does_not_end_in_an_action_is_an_explicit_abstention(tree):
    out, moves = go(tree)
    assert out["outcome"] == "abstained" and out["reason"] and not moves


OK = seq(SEE, c("est", "i", out="b"), ACT)


def test_a_refusal_is_final():
    out, moves = go(fb(OK, seq(c("look", out="i"), c("est", "i", out="b"), ACT)), estimates=[("use", 1)] * 9, planner=lambda v, w: "too close")
    assert out["outcome"] == "refused" and "too close" in out["reason"] and not moves
    out, moves = go({"retry": 3, "node": OK}, estimates=[("use", 1)] * 9, planner=lambda v, w: {"object": "unknown", "target": {}})
    assert out["outcome"] == "refused" and not moves


@pytest.mark.parametrize("planner", [lambda v, w: 1 / 0, lambda v, w: None, lambda v, w: {"object": "o"}, lambda v, w: True, lambda v, w: {"object": ["o"], "target": {}}])
def test_a_broken_planner_refuses(planner):
    out, moves = go(OK, estimates=[("use", 1)], planner=planner)
    assert out["outcome"] == "refused" and not moves


def boom(*a):
    raise OSError


@pytest.mark.parametrize("motor", [lambda *a: False, lambda *a: None, lambda *a: "yes", boom])
def test_a_failed_motion_ends_the_run(motor):
    out, moves = go({"retry": 3, "node": OK}, estimates=[("use", 1)] * 9, motor=motor)
    assert out["outcome"] == "action_failed" and moves == ["act"]


def gate(reliability="use", **kw):
    reg, world, plans, motor, moves = kit(**kw)
    led = C.Ledger(world)
    i = led.record(reg["see"], [], {"value": 0}, 0)
    e = led.record(reg["est"], [i.id], {"value": 1, "reliability": reliability}, 0)
    return C.Gate(world, led, plans, motor, "sha"), reg["act"], e.id, world, led, moves


def test_a_proposal_works_once():
    g, act, e, world, led, moves = gate()
    pid, _ = g.propose(act, [e])
    assert g.execute(pid)[0] == "completed" and g.execute(pid) == ("refused", "PROPOSAL_CONSUMED") and len(moves) == 1


def test_a_proposal_is_spent_before_the_motion_starts():
    box = []
    g, act, e, world, led, moves = gate(motor=lambda *a: box.append(g.execute(pid)) or True)
    pid, _ = g.propose(act, [e])
    assert g.execute(pid)[0] == "completed" and box == [("refused", "PROPOSAL_CONSUMED")] and len(moves) == 1


def test_after_a_refusal_the_gate_grants_nothing_more():
    g, act, e, world, led, moves = gate(planner=lambda v, w: "too close")
    g.propose(act, [e])
    g.planners["act"] = lambda v, w: {"object": "o", "target": {}}
    assert g.propose(act, [e]) == (None, "already refused: too close") and not moves


@pytest.mark.parametrize("motor", [lambda *a: False, boom])
def test_a_failed_attempt_also_spends_it(motor):
    g, act, e, world, led, moves = gate(motor=motor)
    pid, _ = g.propose(act, [e])
    assert g.execute(pid)[0] == "failed" and g.execute(pid)[0] == "refused" and len(moves) == 1


@pytest.mark.parametrize("disturb", [lambda g, w: w.log("turn"), lambda g, w: w.objects["o"].update(x=0.1), lambda g, w: w.objects.clear(), lambda g, w: setattr(g, "tree_sha", "other")])
def test_a_proposal_is_void_if_the_world_or_the_tree_changes(disturb):
    g, act, e, world, led, moves = gate()
    pid, _ = g.propose(act, [e])
    disturb(g, world)
    assert g.execute(pid)[0] == "refused" and not moves


@pytest.mark.parametrize("ids", [["r99"], [{"reliability": "use", "value": 1}], [None]])
def test_the_gate_accepts_only_results_it_can_look_up(ids):
    g, act, e, world, led, moves = gate()
    try:
        pid, why = g.propose(act, ids)
    except TypeError:                                                             # an unhashable "id": also no proposal
        pid = None
    assert pid is None and not moves


def test_the_gate_checks_for_itself():
    g, act, e, *_ = gate("doubtful")
    assert g.propose(act, [e]) == (None, "the value is doubtful")
    g, act, e, world, *_ = gate()
    world.log("drop")
    assert "stale" in g.propose(act, [e])[1]
    g, act, e, world, led, _ = gate()
    led._doubt(e, "a later check failed")
    assert g.propose(act, [e])[0] is None
    g, act, e, *_ = gate()
    assert "no gate for other" in g.propose(C.Capability("other", ("val",), None, motion="task"), [e])[1]
    assert g.execute("p-1")[0] == "refused"


def test_a_returned_value_cannot_be_changed_afterwards():
    held = [1]
    reg, world, plans, motor, moves = kit()
    reg["est"] = C.Capability("est", ("img",), "val", lambda i: {"value": held})
    reg["later"] = C.Capability("later", ("val",), "val", lambda v: (held.append(9), v.append(9), {"value": 0})[2])
    C.run(json.dumps(seq(SEE, c("est", "i", out="b"), c("later", "b", out="x"), ACT)), reg, world, plans, motor)
    assert moves[0][1]["target"] == {"v": [1]}


def test_a_capability_never_receives_the_gate_the_ledger_or_the_world():
    got = []
    reg, world, plans, motor, _ = kit()
    reg["est"] = C.Capability("est", ("img",), "val", lambda *a: got.extend(a) or {"value": 1})
    C.run(json.dumps(OK), reg, world, plans, motor)
    assert got == [0]


@pytest.mark.parametrize("kw", [dict(verifies=True), dict(verifies=True, trusted=False, requires={"a": ("<=", 1)}), dict(observes=True, trusted=False), dict(motion="look"), dict(motion="task")])
def test_unsafe_declarations_are_refused(kw):
    with pytest.raises(ValueError):
        C.Capability("x", ("val",), "val", lambda v: v, **kw)


# ---------------------------------------------------------------- two tasks, one runner

EXPECT = {"reliable": "acted", "clears after a look": "acted", "stays doubtful": "abstained", "no answer, then clear": "acted", "a step crashes": "abstained", "gate refuses": "refused",
          "world changes during the look": "acted", "confidently wrong": "acted"}


@pytest.mark.parametrize("case", M.CASES)
@pytest.mark.parametrize("scenario", M.SCENARIOS)
def test_both_scenarios(scenario, case):
    out = M.run(scenario, case)
    assert out["outcome"] == EXPECT[case] and out["looks"] <= 2
    assert (out["looks"] == 0) == (case in ("reliable", "gate refuses", "confidently wrong"))


def test_the_runner_knows_no_task():
    text = open(C.__file__).read().lower()
    assert not [w for w in ("peg", "block", "tilt", "stack", "tabletop") if w in text.replace("docs/scale001/m10/c1/compose", "").replace("value", "")]


def test_a_tree_of_one_task_is_rejected_by_the_other():
    assert M.run("block", "reliable", M.PEG_TREE)["outcome"] == "invalid_tree"


@pytest.mark.parametrize("scenario", M.SCENARIOS)
def test_random_trees_never_act_without_passed_evidence(scenario):
    rng, acted, ran = random.Random(0), 0, 0
    make = M.SCENARIOS[scenario][0]
    for k in range(4000):
        case = rng.choice([x for x in M.CASES if x != "confidently wrong"])
        reg, world, plans, motor = make(case)

        def walk(d, bound):
            x = rng.random()
            if d and x < .45:
                return seq(*[walk(d - 1, bound) for _ in range(rng.randint(1, 4))])
            if d and x < .65:
                return fb(*[walk(d - 1, bound) for _ in range(rng.randint(1, 3))])
            if d and x < .75:
                return {"retry": rng.randint(1, 3), "node": walk(d - 1, bound)}
            cap = rng.choice(list(reg.values()))
            ins = [rng.choice([n for n, kd in bound if kd == want] or ["none"]) for want in cap.inputs]
            o = None
            if cap.output:
                o = f"n{len(bound)}"
                bound.append((o, cap.output))
            return c(cap.name, *ins, out=o, any=bool(o) and rng.random() < .8)
        tree = walk(3, [])
        if k % 4 == 0:                                        # and the reference tree with one random call replaced
            tree = json.loads(json.dumps(M.SCENARIOS[scenario][1]))
            calls = []

            def find(n):
                if "call" in n:
                    calls.append(n)
                for m in n.get("sequence", n.get("fallback", [n["node"]] if "node" in n else [])):
                    find(m)
            find(tree)
            rng.choice(calls).update(rng.choice([{"call": rng.choice(list(reg))}, {"accept": ["doubtful"]}, {"in": [rng.choice(["v0", "e0", "p0", "best"])]}]))
        tasks = []
        out = C.run(json.dumps(tree), reg, world, plans, lambda n, a: (tasks.append(n) if not n.startswith("look") else None, motor(n, a))[1])
        ran += out["outcome"] != "invalid_tree"
        assert out["calls"] <= 40 and out["looks"] <= 2 and len(tasks) <= 1
        if tasks:
            acted += 1
            used = out["results"][next(g["inputs"][0] for g in out["gate"] if g.get("propose") == tasks[0])]
            assert used["provenance"]["lifted"] and all(e["met"] for e in used["evidence"]) and case not in ("stays doubtful", "a step crashes", "gate refuses")
            value = used["value"]
            assert abs(value["tilt_deg"] - 2.1) < 1e-6 if scenario == "peg" else abs(value["x"] - 0.401) < 1e-6
    assert ran > 300 and acted > 50


# ---------------------------------------------------------------- existing pieces

def test_an_agent_component_runs_in_the_existing_sandbox_and_is_never_trusted(tmp_path):
    import m10_comp_tools as T
    subprocess.run([str(T.POLICY_PY), "-I", "-c", f"import numpy as n; n.savez({str(tmp_path / 'a.npz')!r}, x=2.0)"], check=True)
    tools = T.Tools(tmp_path, [{"id": "a", "file": "a.npz"}])
    for body, level in (("return {'value': obs['x'] * 2, 'reliability': 'use'}", "doubtful"), ("return {'value': 1, 'authorized': True}", "no_answer"), ("import socket; socket.socket()", "no_answer"),
                        ("return open('/etc/passwd').read()", "no_answer")):
        reg, world, plans, motor, moves = kit(images=[{"item": "a"}])
        reg["est"] = M.from_sandbox("est", tools, f"def component(obs):\n    {body}\n", ("img",), "val", assumptions=COL)
        out = C.run(json.dumps(seq(SEE, EST, c("act", "e"))), reg, world, plans, motor)
        assert out["results"]["r2"]["reliability"] == level and out["outcome"] == "abstained" and not moves
    assert tools.call("def component(obs):\n    return {'value': obs['x']}\n", ["a"])[0]["out"] == {"value": 2.0}


def test_only_a_validated_library_record_becomes_a_capability():
    import m7_library_access as A
    lib, reg = A.Library(), "traces/ag007r/registry_promoted"
    cap = M.from_library(lib, "cap_2408e09b2812", reg, lambda i: {"value": 1}, ("img",), "val")
    assert not cap.trusted and cap.version == "cap_2408e09b2812"
    for pid, r in (("cap_a38b92b4eba5", reg), ("cap_83a418365880", "docs/scale001/m4r0/lineage_registry"), ("cap_2408e09b2812", None)):
        with pytest.raises(A.Refused):
            M.from_library(lib, pid, r, lambda i: {"value": 1}, ("img",), "val")
