"""F041: recovery decisions, candidate expansion, hard safety checks and symmetry handling (no simulator)."""
import pytest

np = pytest.importorskip("numpy")

import v2_f039_bench as B  # noqa: E402
import v2_f040_bench as F  # noqa: E402
import v2_f041_bench as R  # noqa: E402


def est(sigma=0.0, valid=True, stamp=10.0, yaw=0.0, obj="can"):
    return F.StateEstimate(obj, (0.0, 0.0, 0.85), yaw, sigma, sigma, tuple(B.half_extents(obj)), B.OBJECTS[obj]["shape"], stamp, valid, "test")


def plan(clear_m=0.010, margin=0.30, local=True):
    """A plan record with the given predicted clearance and place-chain joint margin."""
    checks = {"chain": {"converged": True, "min_joint_margin_rad": margin}, "release_pos": [0.0, 0.0, 0.9], "clearance_m": clear_m}
    v = B.evaluate({"source": "predicted", "lever_m": 0.0}, checks, "can")
    return {"local": {"feasible": local}, "verdict": v, "nominal_ok": bool(local and v["feasible"])}


def scene(first, later=None, expanded=None, sigma=0.0, stamps=None, valid=None):
    """Callbacks for recover(): `first` / `later` map candidate id -> plan for 1 / more observations."""
    cands = B.candidates("can")
    calls = {"obs": 0, "expand": 0}
    fill = lambda d: {c["id"]: d.get(c["id"], plan(0.0)) for c in cands}     # noqa: E731

    def at(n):
        calls["obs"] = max(calls["obs"], n)
        e = est(sigma / np.sqrt(n), valid=True if valid is None else valid[min(n, len(valid)) - 1], stamp=10.0 if stamps is None else stamps[min(n, len(stamps)) - 1])
        return e, fill(first if n == 1 or later is None else later)

    def exp(n):
        calls["expand"] += 1
        ex = R.expand("can", cands, ["yaw", "yaw/flip", "tilt"])
        return ex, {c["id"]: (expanded or {}).get(c["id"], plan(0.0)) for c in ex}
    return cands, at, exp, calls


def test_hard_check_is_independent_of_the_planning_margins():
    e = est()
    assert R.hard_check(plan(0.010), e, 10.0)["ok"]
    soft = plan(0.003)                                                  # rejected by the evaluator (4 mm), hard-safe (2 mm)
    assert not soft["nominal_ok"] and R.hard_check(soft, e, 10.0)["ok"]
    assert not R.hard_check(plan(0.0015), e, 10.0)["ok"]
    assert not R.hard_check(plan(0.010, margin=0.04), e, 10.0)["checks"]["joint_margin"]
    assert R.hard_check(plan(0.010, margin=0.06), e, 10.0)["checks"]["joint_margin"]
    assert not R.hard_check(plan(0.010, local=False), e, 10.0)["ok"]
    assert not R.hard_check(plan(0.010), e, 10.0 + R.MAX_AGE_S + 0.1)["checks"]["estimate_fresh"]
    assert not R.hard_check(plan(0.010), est(valid=False), 10.0)["ok"]


def test_expansion_is_deterministic_bounded_and_new():
    for obj in B.OBJECTS:
        cands = B.candidates(obj)
        a, b = R.expand(obj, cands), R.expand(obj, cands)
        assert [c["id"] for c in a] == [c["id"] for c in b] and len(a) <= R.MAX_EXPANDED
        assert not {c["id"] for c in a} & {c["id"] for c in cands}
        assert all(c["expanded"] and c["supported"] for c in a)
    cyl = R.expand("can", B.candidates("can"))
    assert sorted({round(float(np.degrees(c["axis"]))) for c in cyl}) == [30, 90, 150] and {c["flip"] for c in cyl} == {0, 1}
    box = R.expand("slab", B.candidates("slab", default_index=0))
    assert box and all(abs(c["axis"] - B.candidates("slab", default_index=0)[0]["axis"]) > 1e-9 and c["flip"] == 0 for c in box)
    assert R.expand("bar", B.candidates("bar")) == []                    # one spannable axis only: nothing to move the variations to


def test_expansion_marks_unsupported_families():
    ex = R.expand("slab", B.candidates("slab"), ["yaw", "yaw/flip", "offset"])
    assert any(not c["supported"] for c in ex) and all(c["supported"] == (B.cell(c) in ["yaw", "yaw/flip", "offset"]) for c in ex)


def test_select_when_the_first_set_passes_is_the_same_in_every_condition():
    cands, at, exp, calls = scene({B.candidates("can")[1]["id"]: plan()})
    out = {c: R.recover(c, cands, at, exp, lambda: 10.0) for c in R.CONDITIONS}
    assert {d["candidate"] for d in out.values()} == {cands[1]["id"]} and all(d["stage"] == "first" and d["requests"] == 0 for d in out.values())
    assert calls == {"obs": 1, "expand": 0}


def test_exact_state_abstention_is_not_reobserved_but_expanded():
    ex_id = R.expand("can", B.candidates("can"))[1]["id"]
    cands, at, exp, calls = scene({}, expanded={ex_id: plan()})
    assert R.recover("nominal", cands, at, exp, lambda: 10.0)["reason"] == F.NO_NOMINAL
    d = R.recover("reobserve", cands, at, exp, lambda: 10.0)
    assert d["action"] == F.ABSTAIN and d["requests"] == 0 and calls["obs"] == 1
    d = R.recover("combined", cands, at, exp, lambda: 10.0)
    assert (d["action"], d["candidate"], d["stage"]) == (F.SELECT, ex_id, "expand") and d["expanded"]["accepted"] == [ex_id] and calls["expand"] == 1


def test_reobservation_is_bounded_and_can_recover():
    cid = B.candidates("can")[2]["id"]
    cands, at, exp, calls = scene({}, later={cid: plan()}, sigma=0.005)
    d = R.recover("reobserve", cands, at, exp, lambda: 10.0)
    assert (d["action"], d["candidate"], d["n_obs"], d["requests"], d["stage"]) == (F.SELECT, cid, 2, 1, "reobserve")
    assert d["trail"][0]["action"] == F.REOBSERVE
    cands, at, exp, calls = scene({}, sigma=0.005)
    d = R.recover("reobserve", cands, at, exp, lambda: 10.0)
    assert d["action"] == F.ABSTAIN and d["n_obs"] == R.MAX_OBSERVATIONS and d["requests"] == R.MAX_OBSERVATIONS - 1 and calls["obs"] == R.MAX_OBSERVATIONS
    d = R.recover("combined", cands, at, exp, lambda: 10.0)
    assert d["action"] == F.ABSTAIN and d["reason"] == R.NO_EXPANDED and d["stage"] == "expand" and calls["expand"] == 1


def test_unsupported_expanded_candidates_are_never_selected():
    cands = B.candidates("can")
    ex = R.expand("can", cands, ["yaw"])                                 # flipped hand yaw not validated
    bad = next(c for c in ex if not c["supported"])
    out = R.recover("expand", cands, lambda n: (est(), {c["id"]: plan(0.0) for c in cands}), lambda n: (ex, {c["id"]: plan() if c is bad else plan(0.0) for c in ex}), lambda: 10.0)
    assert out["action"] == F.ABSTAIN and out["expanded"]["supported"] < out["expanded"]["generated"]


def test_conditional_fallback_needs_hard_safety_and_a_certain_estimate():
    cid = B.candidates("can")[3]["id"]
    cands, at, exp, _ = scene({cid: plan(0.003)})
    d = R.recover("cond_fallback", cands, at, exp, lambda: 10.0)
    assert (d["action"], d["candidate"], d["stage"]) == (F.SELECT, cid, "cond_fallback")
    for first, sigma in (({cid: plan(0.0015)}, 0.0), ({cid: plan(0.003, margin=0.07)}, 0.0), ({cid: plan(0.003)}, 0.005)):
        cands, at, exp, _ = scene(first, sigma=sigma)
        d = R.recover("cond_fallback", cands, at, exp, lambda: 10.0)
        assert d["action"] == F.ABSTAIN and d["reason"] == R.NO_FALLBACK
    cands, at, exp, _ = scene({cid: plan(0.0015)})                       # F039's fallback executes it anyway: the diagnostic reference
    assert R.recover("f039_fallback", cands, at, exp, lambda: 10.0)["action"] == F.SELECT


def test_stale_and_invalid_estimates_are_never_planned_on():
    cid = B.candidates("can")[0]["id"]
    for kw in ({"stamps": [4.0, 10.0]}, {"valid": [False, True]}):
        cands, at, exp, calls = scene({cid: plan()}, **kw)
        d = R.recover("nominal", cands, at, exp, lambda: 10.0)
        assert d["action"] == F.ABSTAIN and d["reason"] in (R.STALE, F.INVALID)
        for cond in ("expand", "cond_fallback", "f039_fallback"):
            assert R.recover(cond, cands, at, exp, lambda: 10.0)["action"] == F.ABSTAIN and calls["expand"] == 0
        d = R.recover("combined", cands, at, exp, lambda: 10.0)
        assert (d["action"], d["n_obs"], d["requests"]) == (F.SELECT, 2, 1)


def test_symmetry_order_and_hypotheses():
    assert R.symmetry_order("cylinder", [0.02, 0.02, 0.02]) == 0
    assert R.symmetry_order("cube", [0.02127, 0.02054, 0.02008]) == 4    # the control cube: sides 0.7 mm apart
    assert R.symmetry_order("box", [0.018, 0.018, 0.035]) == 4
    assert R.symmetry_order("box", [0.030, 0.020, 0.015]) == 2
    h = R.yaw_hypotheses(0.3, 4)
    assert len(h) == 4 and np.allclose(np.diff(h), np.pi / 2)
    assert R.yaw_hypotheses(0.3, 0) == [None]


def test_resolution_by_the_task_and_ambiguity_without_it():
    true, goal = 0.49, 0.60                                             # the task turns the object by 0.11 rad
    hyps = R.yaw_hypotheses(true + np.pi / 2, 4)                         # the fit returned the frame 90 degrees off
    r = R.resolve(hyps, goal)
    assert r["outcome"] == "resolved" and abs(r["consistent"][0] - true) < 1e-9 and r["by"] == "task turn limit"
    r = R.resolve(hyps, goal, max_turn=None)
    assert r["outcome"] == "ambiguous" and len(r["consistent"]) == 4
    assert R.resolve(R.yaw_hypotheses(true + np.radians(45), 4), goal)["outcome"] == "invalid"
    assert R.resolve([None], goal)["outcome"] == "resolved"


def test_equivalent_hypotheses_give_the_same_physical_grasps_for_an_exact_symmetry():
    import v2_f028_skill as K
    R_down, cands = K.rotvec_to_mat(np.array([np.pi, 0.0, 0.0])), [c for c in B.candidates("slab") if c["family"] == "yaw"]
    sets = [[B.pose([0.1, 0.0, 0.85], y, c, R_down, 0.0) for c in cands] for y in R.yaw_hypotheses(0.2, 2)]
    g = R.distinct_grasps(sets)
    assert g["same_set"] and g["distinct"] == len(cands)
    sets = [[B.pose([0.1, 0.0, 0.85], y, c, R_down, 0.0) for c in cands] for y in (0.2, 0.5)]
    assert not R.distinct_grasps(sets)["same_set"]
