"""ATT3-P1a: CPU tests of the classical intervention arms (B1 partial-satisfaction replan, B3 expanded grasp
candidates), their branch integration with the frozen D2 harness, the goal predicate (yaw), the outcome accounting
and the pilot's panel rule and authorization. No simulator, no GPU. The branch tests run the deployed loop's real
source on the P2/D2 fake world (tests/test_m10_att2_p2b_d2.py); they do not show real-simulator properties."""
import json
import math
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P1A = ROOT / "docs/scale001/m10/ddce/att3/p1a"
for p in (ROOT / "tests", P1A):
    sys.path.insert(0, str(p))
import test_m10_att2_p2b_d2 as D2T  # noqa: E402  (fake world, fixtures)
from test_m10_att2_p2b_d2 import fake_w53  # noqa: E402,F401  (autouse fixture)

import p1a_branch as PB  # noqa: E402
import p1a_outcome as PO  # noqa: E402
import p1a_plan as PL  # noqa: E402
import v2_f047_worker as F  # noqa: E402

O, BR, auth = PO.O, PB.BR, PB.auth


# ================================================================== B1 on a small model with the planner's interface
class Line:
    """Objects in the plane; a goal is satisfied within 1 cm; `blocked(m, i, st, tgt)` vetoes a move."""

    def __init__(self, start, goals, blocked=lambda m, i, st, tgt: False, buffers=((0.5, 0.5),), timeout_after=None):
        self.n, self.st0 = len(start), tuple((x, y, 0.0, 0) for x, y in start)
        self.goal = [(x, y, 0.0) for x, y in goals]
        self.blocked, self.buffers = blocked, list(buffers)
        self.nodes, self.ik_calls, self.t0, self.calls, self.timeout_after = 0, 0, 0.0, 0, timeout_after

    def satisfied(self, i, st):
        return math.hypot(st[i][0] - self.goal[i][0], st[i][1] - self.goal[i][1]) < 0.01

    def unsat(self, st):
        return [i for i in range(self.n) if not self.satisfied(i, st)]

    def option(self, i, st, tgt):
        self.nodes += 1
        if math.hypot(tgt[0] - st[i][0], tgt[1] - st[i][1]) < 0.05 or self.blocked(self, i, st, tgt):
            return None
        return f"{i}c0"

    def apply(self, st, i, tgt):
        return tuple((float(tgt[0]), float(tgt[1]), float(tgt[2]), 1) if j == i else st[j] for j in range(self.n))

    def budget(self):
        self.calls += 1
        if self.timeout_after is not None and self.calls > self.timeout_after:
            raise TimeoutError

    def near_first(self, i, st):
        return sorted(self.buffers, key=lambda b: math.hypot(b[0] - st[i][0], b[1] - st[i][1]))

    def body_clear(self, i, xy, st):
        return True


G = types.SimpleNamespace(make_plan=lambda m, cond, st, max_moves=4: {**F.plan_multistep(m, st, max_moves), "nodes": m.nodes, "ik_calls": 0, "planning_s": 0.0, "max_moves": max_moves})
THREE = dict(start=[(0.0, 0.0), (0.0, 0.2), (0.0, 0.4)], goals=[(0.3, 0.0), (0.3, 0.2), (0.3, 0.4)])


def no_repeat(steps):
    return all(a["object"] != b["object"] for a, b in zip(steps, steps[1:]))


def test_b1_prefers_the_deployed_full_plan():
    m = Line(**THREE)
    p = PL.plan_b1(G, m, m.st0, 3)
    full = F.plan_multistep(Line(**THREE), m.st0, 3)
    assert p["action"] == "SELECT" and p["b1"]["mode"] == PL.FULL and p["steps"] == full["steps"]
    assert p["b1"]["after"]["pending"] == [] and not p["b1"]["after"]["dead_end"]


def test_b1_partial_when_the_move_bound_is_too_small_and_dead_end_is_reported():
    m = Line(**THREE)
    p = PL.plan_b1(G, m, m.st0, 2)
    assert p["action"] == "SELECT" and p["b1"]["mode"] == PL.PARTIAL and p["b1"]["deployed_reason"] == "no feasible sequence within the move bound"
    assert len(p["steps"]) == 2 and not any(s["buffer"] for s in p["steps"]) and no_repeat(p["steps"])
    st = m.st0
    for s in p["steps"]:
        st = m.apply(st, s["object"], tuple(s["target"]))
    assert len(PL.satisfied_set(m, st)) == 2 == len(p["b1"]["predicted_satisfied_after"])
    assert p["b1"]["after"] == {"pending": [2], "moves_left": 0, "direct_feasible": [], "dead_end": True}


def test_b1_never_loses_a_goal_or_leaves_an_object_on_a_temporary_placement():
    # object 0 sits on its goal and blocks object 1's goal; only 0 -> buffer, 1 -> goal, 0 -> goal works (3 moves)
    blocked = lambda m, i, st, tgt: i == 1 and math.hypot(st[0][0] - m.goal[0][0], st[0][1] - m.goal[0][1]) < 0.01   # noqa: E731
    m = Line(start=[(0.3, 0.0), (0.0, 0.2)], goals=[(0.3, 0.0), (0.3, 0.2)], blocked=blocked)
    p = PL.plan_b1(G, m, m.st0, 2)
    assert p["action"] == "ABSTAIN" and p["b1"]["mode"] == PL.NONE         # the 2-move prefix would lose 0's goal and park it
    p3 = PL.plan_b1(G, Line(start=[(0.3, 0.0), (0.0, 0.2)], goals=[(0.3, 0.0), (0.3, 0.2)], blocked=blocked), m.st0, 3)
    assert p3["b1"]["mode"] == PL.FULL and [s["buffer"] for s in p3["steps"]] == [True, False, False]
    # object 2 can never reach its goal and blocks 1's: parking 2 would add 1's goal but leave 2 parked -> refused
    blocked2 = lambda m, i, st, tgt: i == 2 and not tgt[0] == 0.5 or (i == 1 and math.hypot(st[2][0] - 0.3, st[2][1] - 0.25) < 0.01)   # noqa: E731
    m2 = Line(start=[(0.3, 0.0), (0.0, 0.2), (0.3, 0.25)], goals=[(0.3, 0.0), (0.3, 0.2), (0.0, 0.6)], blocked=blocked2)
    p2 = PL.plan_b1(G, m2, m2.st0, 3)
    assert p2["action"] == "ABSTAIN"


def test_b1_budget_stop_returns_the_best_sequence_found_so_far():
    m = Line(**THREE, timeout_after=None)
    # the deployed planner (first) must not consume the injected timeout: count from the partial search on
    p = PL.plan_b1(types.SimpleNamespace(make_plan=lambda m, c, st, max_moves=4: {"action": "ABSTAIN", "steps": None, "reason": "planning budget"}), m, m.st0, 2)
    assert len(p["steps"]) == 2 and not p["b1"]["search"]["budget_stop"]
    m = Line(**THREE, timeout_after=2)                                   # depth 1 completes, depth 2 stops at its first child
    p = PL.plan_b1(types.SimpleNamespace(make_plan=lambda m, c, st, max_moves=4: {"action": "ABSTAIN", "steps": None, "reason": "planning budget"}), m, m.st0, 2)
    assert p["b1"]["search"]["budget_stop"] and p["action"] == "SELECT" and len(p["steps"]) == 1


def test_b1_prefers_fewer_moves_for_the_same_goals():
    m = Line(start=[(0.0, 0.0), (0.3, 0.2)], goals=[(0.3, 0.0), (0.3, 0.2)], blocked=lambda m, i, st, tgt: i == 1)
    steps, info = PL.partial_search(m, m.st0, 3)
    assert [s["object"] for s in steps] == [0] and info["satisfied_after"] == 2


# ================================================================== B3
def test_b3_candidates_are_new_fixed_and_inside_the_trained_ranges():
    import v2_f039_bench as B
    import v2_f041_bench as R
    B.OBJECTS["p1a:cyl"] = {"shape": "cylinder", "radius": 0.025, "half_h": 0.03, "split": "test"}
    B.OBJECTS["p1a:wide"] = {"shape": "cylinder", "radius": 0.040, "half_h": 0.03, "split": "test"}
    B.OBJECTS["p1a:box"] = {"shape": "box", "half": [0.02, 0.03, 0.025], "split": "test"}
    for key, n in (("p1a:cyl", 12), ("p1a:box", 4), ("p1a:wide", 0)):
        cs = B.candidates(key, 0)
        cs = cs + R.expand(key, cs)
        ex = PL.extra_candidates(B, key, cs)
        assert len(ex) == n and all(c["b3"] for c in ex)
        ids = [c["id"] for c in cs + ex]
        assert len(ids) == len(set(ids))
        assert all(abs(c["tilt_rad"]) <= math.radians(5.0) + 1e-9 and c["offset_m"] == 0.0 for c in ex)
        assert PL.extra_candidates(B, key, cs + ex) == []                # idempotent
    cyl = PL.extra_candidates(B, "p1a:cyl", B.candidates("p1a:cyl", 0))
    assert sorted({round(math.degrees(c["axis"])) for c in cyl}) == [15, 45, 75, 105, 135, 165]
    box = PL.extra_candidates(B, "p1a:box", B.candidates("p1a:box", 0))
    assert {c["axis"] for c in box} == set(B.axes("p1a:box"))            # no new closing axis for boxes


class CSim:
    obj = "a"

    def key(self, o=None):
        return "k:" + (o or self.obj)

    def cands(self, o=None, expanded=False):
        o = o or self.obj
        return [{"id": f"{o}0"}] + ([{"id": f"{o}1"}] if expanded else [])


def test_candidate_context_extends_both_views_and_restores_them_also_after_an_exception(monkeypatch):
    monkeypatch.setattr(PL, "extra_candidates", lambda B, key, existing: [{"id": key + "_b3", "b3": True}])
    sim = CSim()
    m = types.SimpleNamespace(objs=["a", "b"], cands=[sim.cands("a", True), sim.cands("b", True)])
    d0 = PB.cands_digest(m, sim)
    with PB.candidate_context(sim, m, True, bench=object()) as added:
        assert added == {"a": ["k:a_b3"], "b": ["k:b_b3"]}
        assert [c["id"] for c in m.cands[1]] == ["b0", "b1", "k:b_b3"]
        assert [c["id"] for c in sim.cands("b", expanded=True)] == ["b0", "b1", "k:b_b3"]   # the executor resolves the new id
        assert [c["id"] for c in sim.cands("b")] == ["b0"]
    assert PB.cands_digest(m, sim) == d0 and "cands" not in vars(sim)
    with pytest.raises(RuntimeError):
        with PB.candidate_context(sim, m, True, bench=object()):
            raise RuntimeError("boom")
    assert PB.cands_digest(m, sim) == d0 and "cands" not in vars(sim)
    with PB.candidate_context(sim, m, False) as added:
        assert added == {} and PB.cands_digest(m, sim) == d0


# ================================================================== goal predicate (yaw)
TASK_Y = {"objects": ["a", "b"], "yaw": [0.3, 3.0], "dest": [{"xy": [0.1, 0.2], "yaw": 0.2}, {"xy": [0.4, 0.0], "yaw": 0.2}]}


def test_goal_yaw_is_start_plus_destination_and_is_required_for_completion():
    g = O.goal_poses(TASK_Y)
    assert g[0] == (0.1, 0.2, 0.5) and math.isclose(g[1][2], 3.2)
    tol = F.SATISFIED_YAW
    ok = {"a": [0.1, 0.2, 0.8, 0.5 + 0.9 * tol], "b": [0.4, 0.0, 0.8, 3.2 - 2 * math.pi]}          # yaw wraps around
    bad = {"a": [0.1, 0.2, 0.8, 0.5 + 1.1 * tol], "b": [0.4 + 1.5 * F.SATISFIED_M, 0.0, 0.8, 3.2]}
    assert O.goals(TASK_Y, ok) == [True, True]
    assert O.goals(TASK_Y, bad) == [False, False]
    assert PO.goals_xy(TASK_Y, bad) == [True, False]                     # position-only: reported separately, no completion credit
    rec = PO.GoalRecorder()
    assert rec(TASK_Y, bad) == [False, False] and rec.last_xy == [True, False]


# ================================================================== outcomes
def run_(goals_end, goals_S=(False, False, False), end="plan executed, goals not met", safe=True, available=True, executed=True, steps=500, **kw):
    return {"decision": {"available": available, "plan": {"signature": kw.pop("sig", None), "steps": kw.pop("steps_plan", [])}}, "executed": executed,
            "restore_ok": True, "start_digest_equal": True, "goal_check_agrees": True, "end": end, "within_horizon": True,
            "goals_end": list(goals_end), "goals_S": list(goals_S), "steps": steps, "moves": kw.pop("moves", []),
            "safety": {"monitor_stop": not safe, "safety_rejection": None, "disturbed": False}, "cost": {"steps": 100}, **kw}


def reps(r):
    return {k: r for k in PO.REPEATS}


def test_p1a_ordering_ranks_preservation_before_progress():
    c0 = PO.c0_vector(run_((True, False, False), goals_S=(True, False, False)))
    gain_but_lose = PO.vector(run_((False, True, True), goals_S=(True, False, False)))
    assert O.compare(gain_but_lose, c0) == "better"                      # D2's key: progress first
    assert PO.compare(gain_but_lose, c0) == "worse"                      # P1a: a lost goal outranks more goals
    done = PO.vector(run_((True, True, True), goals_S=(True, False, False), end="complete"))
    assert PO.compare(done, c0) == "better"


def test_full_and_partial_recovery_and_fallback_arm_outcomes():
    c0 = run_((False, False, False))
    full = run_((True, True, True), end="complete", sig="P")
    part = run_((True, False, False), sig="Q")
    na = run_((False, False, False), available=False)
    c, det = PO.category(reps(full), reps(c0))
    assert c == "effective" and PO.recovery(c, det) == "full"
    c, det = PO.category(reps(part), reps(c0))
    assert c == "effective" and PO.recovery(c, det) == "partial"
    rec = {"key": "k", "task": "t", "aliases": {}, "runs": {"C0": reps(dict(c0, branch="C0", decision={"available": True, "plan": {"queue_signature": None}})),
                                                          "C1": reps(na), "C2": reps(part), "B1": reps(full), "B3": reps(na), "B13": reps(full)}}
    assert PO.arm_vector(rec, "A", 1)[1] == "C2" and PO.arm_vector(rec, "B3", 1)[1] == "C0"
    s = PO.refusal(rec)
    assert s["versus"]["B1 vs A"]["verdict"] == "better" and s["versus"]["B3 vs A"]["verdict"] == "worse"
    assert s["versus"]["B13 vs B1"]["verdict"] == "equal" and s["library_effective"] and s["recovered_beyond_library"] == []
    assert s["arms"]["B13"]["novelty"][1] == {"vs_library": "new", "vs_B1_B3": "duplicate"}
    summ = PO.summary([rec], strata={"k": {"mechanism": "state"}})
    assert summ["arms"]["B1"]["full_recovery"] == 1 and summ["arms"]["C2"]["partial_recovery"] == 1
    assert summ["strata"]["mechanism"]["state"]["B1"] == {"effective": 1}


def test_reselection_compares_planned_and_dispatched_candidates():
    r = run_((False,), steps_plan=[{"object": 0, "candidate": "x"}, {"object": 1, "candidate": "y"}, {"object": 2, "candidate": "z"}],
             moves=[{"object": 0, "candidate": "x", "complete": True}, {"object": 1, "candidate": "w", "complete": False}, {"object": 0, "candidate": "q"}])
    assert PO.reselection(r) == [{"same": True, "complete": True, "stop": False}, {"same": False, "complete": False, "stop": False}]


# ================================================================== the branch phases on the fake world (deployed loop source)
def p1a_world(monkeypatch, extra=True):
    W = D2T.real_world()
    U = W.G.UModel
    init0 = U.__init__

    def init(self, *a, **kw):
        init0(self, *a, **kw)
        self.cands = [self.cands[i] for i in range(self.n)]              # the real UModel keeps a list
    U.__init__ = init
    U.budget = lambda self: None
    U.unsat = lambda self, st: [i for i in range(self.n) if not self.satisfied(i, st)]
    U.near_first = lambda self, i, st: []
    W.Sim.key = lambda self, o=None: "k:" + str(o)
    W.Sim.cands = lambda self, o=None, expanded=False: []
    W.Sim.obj = "a"
    monkeypatch.setattr(PL, "extra_candidates", (lambda B, key, existing: [{"id": key + "_b3", "hand": False, "j": 0.10, "b3": True}]) if extra else (lambda B, key, existing: []))
    monkeypatch.setattr(PB, "_bench", lambda: object())
    return W


def p1a_phases(E, k, can_start=None):
    env = D2T.env_of(E, k)
    env.goal_fn = PO.GoalRecorder(goal_fn=D2T.fake_goals, xy_fn=D2T.fake_goals)
    m, sim = env.L["refs"]["m"], env.L["refs"]["sim"]
    d0 = PB.cands_digest(m, sim)
    with BR.authority_watch() as calls:
        out = PB.phases(env, can_start=can_start)
    assert PB.cands_digest(m, sim) == d0 and "cands" not in vars(sim)
    return env, out, calls


@pytest.mark.parametrize("k", [0, 1])
def test_phases_run_every_arm_in_the_deployed_phase_with_matched_starts_and_restoration(fake_w53, monkeypatch, k):
    E = D2T.episode(fake_w53, W=p1a_world(monkeypatch))
    held = E.B.H.move
    env, out, calls = p1a_phases(E, k)
    assert calls == [] and not any(auth.FLAGS.values()) and E.B.H.move is held
    assert auth.bounds_hash(E.B.bounds_get()) == env.guard.frozen and env.S.digest_now() == env.S.hash
    assert set(out["runs"]) == set(PB.BRANCHES) and all(set(v) == set(PB.REPEATS) for v in out["runs"].values())
    assert {p for p, _, _ in out["order"]} == {"D"} and all(m["phase"] == "D" for m in env.guard.moves)
    assert not any(x.get("refused") for x in env.guard.log)
    real = [r for b in out["runs"].values() for r in b.values() if "start_digest" in r and not r.get("alias_of")]
    assert real and all(r["start_digest_equal"] and r["restore_ok"] for r in real)
    assert all("goals_end_xy" in r for r in real)
    for b in PB.NEW:                                                     # one decision per refusal, reused in repeats 2-3
        ds = [out["runs"][b][r]["decision"] for r in PB.REPEATS]
        assert ds[0]["decision_from"] == "computed in repeat 1" and all(d["decision_from"].startswith("repeat 1") for d in ds[1:])
        assert len({json.dumps(d.get("plan"), sort_keys=True) for d in ds}) == 1


def test_b_arms_alias_only_within_their_candidate_configuration(fake_w53, monkeypatch):
    E = D2T.episode(fake_w53, W=p1a_world(monkeypatch))
    env, out, _ = p1a_phases(E, 0)                                        # the replan site: C1's plan equals C0's queue
    assert out["aliases"].get("C1") == "C0" and out["aliases"].get("B1") in ("C0", "C1")
    assert "B3" not in out["aliases"]                                     # same plan, other configuration: executed
    assert out["aliases"].get("B13") == "B3"
    assert any(d["branch"] == "B3" for d in out["duplicates"])


def test_a_b_decision_is_never_executed_from_another_start(fake_w53, monkeypatch):
    E = D2T.episode(fake_w53, W=p1a_world(monkeypatch))
    env = D2T.env_of(E, 0)
    env.guard.phase = "D"
    held = E.B.H.move
    E.B.H.move = env.guard.deployed
    try:
        BR.branch(env, "C0", 1)                                          # sets the repeat's matched start
        d, q = PB.decision_check(env, "B3", 1)
        assert q                                                         # a plan exists at S
        env.start_digest[1] = "another state"
        run = PB.branch_b(env, "B3", 1, d, q)
    finally:
        E.B.H.move = held
    assert not run["executed"] and run["decision"]["why"] == "matched start digest differs from the decision check's" and run["moves"] == []


def test_a_group_that_does_not_fit_is_not_run(fake_w53, monkeypatch):
    E = D2T.episode(fake_w53, W=p1a_world(monkeypatch))
    env, out, _ = p1a_phases(E, 1, can_start=lambda g: g == "D1")
    assert out["not_run_groups"] == ["D2", "D3"] and all(out["runs"][b][3].get("not_run") for b in PB.BRANCHES)
    rec = {"key": "k", "task": "t", "runs": out["runs"], "aliases": out["aliases"]}
    assert PO.refusal(rec)["complete"] is False


# ================================================================== the pilot runner (panel rule, authorization)
def test_panel_rule_one_refusal_per_task_quotas_and_determinism():
    import p1a_pilot as PP
    rows = []
    for k in range(12):
        for lvl in ("clean", "nominal"):
            mech = ["state", "conservative", "budget_only", "other"][k % 4]
            rows.append({"key": f"x_{['crowded', 'cycle', 'swap'][k % 3]}_{k}@{lvl}", "level": lvl, "kind": ["crowded", "cycle", "swap"][k % 3], "mechanism": mech})
    a, b = PP.select(rows), PP.select(list(reversed(rows)))
    assert [r["key"] for r in a] == [r["key"] for r in b]
    assert len({r["key"].split("@")[0] for r in a}) == len(a) == 12      # only 12 tasks exist
    pan = PP.panel()
    keys = [p["key"] for p in pan]
    assert len(pan) == PP.N_PANEL and len({k.split("@")[0] for k in keys}) == PP.N_PANEL
    assert [p["strata"]["mechanism"] for p in pan[:4]] == ["other", "budget_only", "state", "conservative"]
    dev = set(PP.RUN.DEFS["episodes"]["keys"])
    assert all(k in dev for k in keys) and all(p["list_index"] == PP.RUN.DEFS["episodes"]["keys"].index(p["key"]) for p in pan)


def test_go_check_refuses_without_a_go_record(tmp_path, monkeypatch):
    import p1a_pilot as PP
    monkeypatch.setattr(PP, "GO", tmp_path / "GO_p1a_pilot.json")
    assert not PP.go_check()["ok"]
    (tmp_path / "GO_p1a_pilot.json").write_text(json.dumps({"experiment": "ATT3-P1A-PILOT", "hard_cap_gpu_worker_hours": 9}))
    why = " ".join(PP.go_check()["why"])
    assert "manifest" in why and "hard cap" in why


def test_budget_uses_the_largest_observed_group():
    import p1a_pilot as PP
    t = [0.0]
    b = PP.Budget(1000.0, now=lambda: t[0])
    assert b("D1")
    t[0] = 400.0
    assert b("D2")                                                       # 400 s observed: 800 <= 1000
    t[0] = 700.0
    assert not b("D3")                                                   # 700 + 400 > 1000


# ================================================================== review R168 regressions
def test_r168_1_a_b_branch_executes_with_the_planner_cache_its_decision_left(fake_w53, monkeypatch):
    E = D2T.episode(fake_w53, W=p1a_world(monkeypatch))
    seen = {}
    resume0 = BR.resume

    def spy(N, ctx, rec, queue, moved, st_c):
        seen.setdefault(len(seen), dict(ctx["m"].ik))
        return resume0(N, ctx, rec, queue, moved, st_c)
    monkeypatch.setattr(BR, "resume", spy)
    env = D2T.env_of(E, 0)
    env.guard.phase = "D"
    held = E.B.H.move
    E.B.H.move = env.guard.deployed
    try:
        BR.branch(env, "C0", 1)
        d, q = PB.decision_check(env, "B3", 1)
        want = dict(env.p1a_ik[("B3", 1)])
        assert q and want
        seen.clear()
        PB.branch_b(env, "B3", 1, d, q)
    finally:
        E.B.H.move = held
    assert seen and all(seen[0].get(k) == v for k, v in want.items())   # warm, as C1 after its own planning


def test_r168_2_a_decision_check_at_another_start_yields_no_plan_and_is_not_executed(fake_w53, monkeypatch):
    E = D2T.episode(fake_w53, W=p1a_world(monkeypatch))
    env = D2T.env_of(E, 1)
    env.guard.phase = "D"
    held = E.B.H.move
    E.B.H.move = env.guard.deployed
    try:
        env.start_digest[1] = "another state"
        d, q = PB.decision_check(env, "B1", 1)
        assert q is None and not d["available"] and not d["start_digest_equal"]
        env.start_digest.clear()
        d2, q2 = PB.decision_check(env, "B3", 1)                         # sets nothing: C0 has not run, so no matched start
        env.start_digest[1] = PB._prepare(env, "B3", 1, "probe")[5]
        run = PB.branch_b(env, "B3", 1, {**d2, "available": True}, [{"object": 0, "target": [0.3, 0.0, 0.0], "candidate": "0c0", "buffer": False}])
    finally:
        E.B.H.move = held
    assert not run["executed"] and run["moves"] == []


def test_r168_3_c2_is_its_own_alias_configuration(fake_w53, monkeypatch):
    assert PB.CONFIG["C2"] not in {PB.CONFIG[b] for b in PB.BRANCHES if b != "C2"}
    E = D2T.episode(fake_w53, W=p1a_world(monkeypatch))
    _, out, _ = p1a_phases(E, 0)
    assert all(r.get("alias_of") != "C2" for b in PB.BRANCHES if b != "C2" for r in out["runs"][b].values())


def test_r168_4_b3_use_means_a_dispatched_added_candidate():
    import p1a_pilot as PP
    base = {"executed": True, "decision": {"b3_added": {"a": ["a_b3"]}}, "moves": [{"candidate": "a1"}]}
    assert not PP.uses_b3([base])                                        # a re-selection among base candidates is not B3 use
    assert PP.uses_b3([{**base, "moves": [{"candidate": "a1"}, {"candidate": "a_b3"}]}])
    assert not PP.uses_b3([{**base, "alias_of": "B3", "moves": [{"candidate": "a_b3"}]}])
    assert not PP.uses_b3([{**base, "decision": {"b3_added": {"a": ["a_b3"]}, "plan": {"steps": [{"candidate": "a_b3"}]}}}])   # planned, not dispatched


def test_r168_5_partial_recovery_needs_more_goals_and_none_lost():
    det = {"complete": {1: False, 2: False, 3: False}, "delta": {1: (0.0, 0), 2: (0.0, 0), 3: (0.0, 0)}, "undone": {1: 0, 2: 0, 3: 0}}
    assert PO.recovery("effective", det) == "other"                      # better only because C0 was unsafe or lost a goal
    det["delta"] = {1: (0.34, 0), 2: (0.34, 0), 3: (0.34, 0)}
    assert PO.recovery("effective", det) == "partial"
    det["undone"][2] = 1
    assert PO.recovery("effective", det) == "other"
