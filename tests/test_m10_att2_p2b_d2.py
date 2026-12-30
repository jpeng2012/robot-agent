"""ATT2-P2b-D2: CPU tests for the executed-intervention branch runner, the outcome evaluator and the pilot runner.
No simulator, no GPU. The branch tests run the deployed loop's real source (v2_f059_worker.run and
v2_f058_worker._replan, compiled from the repository files) on the P2 fake world, so the capture of the loop's local
state, the verbatim continuation and the branch isolation are exercised on the deployed code itself. They do not show
real-simulator properties (rendering, MuJoCo restoration after long continuations, policy-client state)."""
import ast
import contextlib
import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
P2B = ROOT / "docs/scale001/m10/ddce/att2/p2b"
for p in (ROOT / "tests", ROOT / "docs/scale001/m10/ddce/att2/p2", ROOT / "docs/scale001/m10/ddce/att2/p2/attempt4", P2B):
    sys.path.insert(0, str(p))
import test_m10_att2_p2 as T  # noqa: E402
from test_m10_att2_p2 import DEFS, GOALS, OBJS, P, TASK, TWO_REFUSALS, FakeBackend, ctls, make_world  # noqa: E402

import d2_branch as BR  # noqa: E402
import d2_outcome as O  # noqa: E402

auth = P.auth


# ================================================================== the deployed loop's real source on the fake world
def fn_src(path, name):
    src = (ROOT / path).read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return "\n" * (node.lineno - 1) + ast.get_source_segment(src, node)     # same line numbers as the file


def fake_goals(task, truth):
    return [math.hypot(truth[o][0] - GOALS[k][0], truth[o][1] - GOALS[k][1]) < 0.01 for k, o in enumerate(task["objects"])]


def real_world(offsets=TWO_REFUSALS, **kw):
    """make_world's fakes, with W59.run and W58._replan replaced by the repository's own functions."""
    W = make_world(offsets, **kw)
    W.Sim.set_geometry = lambda self, g: None
    W.Sim.step = lambda self, a: None                                  # the fake executor moves objects without stepping
    W.VO.geometry = None
    W.G.Observer = lambda sim, t, level: "L0"
    W.F52.reset = lambda sim, t: {"valid": True, "state_hash": "h0"}
    W.F52._on_truth = lambda sim, t, f: f(W.G.UModel(sim, t, "truth"))
    W.W55.EVENT_AFTER_MOVES = 99
    W.W53.OVERVIEW_MAX_STEPS = 40
    W.F60.DISTURBED_M = 0.010
    move0 = W.H.move

    def move(sim, m, i, est, tgt, cid, *a, **kw):                      # the real executor's record names the object and candidate
        return {**move0(sim, m, i, est, tgt, cid, *a, **kw), "object": int(i), "candidate": cid}
    W.H.move = move
    W56 = types.SimpleNamespace(_logged=lambda vo: None, record=lambda sim, t, vo, lr: {"index": lr["index"], "need": lr["need"], "returned": lr["returned"]})
    W58 = types.ModuleType("fake_v2_f058_worker")
    W58.__dict__.update({"G": W.G, "F52": W.F52, "OFFICIAL_HORIZON": 750, "MAX_REPLANS": 1})
    exec(compile(fn_src("v2_f058_worker.py", "_replan"), str(ROOT / "v2_f058_worker.py"), "exec"), W58.__dict__)
    W59 = types.ModuleType("fake_v2_f059_worker")
    W59.__dict__.update({"np": np, "time": time, "W56": W56, "W55": W.W55, "F52": W.F52, "H": W.H, "G": W.G, "M": W.M, "W58": W58,
                         "OFFICIAL_HORIZON": 750, "MAX_VIEWS": 1, "MAX_REPLANS": 1, "ACTIVE": ("safe",), "vanish": lambda *a: None,
                         "_restore": lambda sim: None, "_decided": lambda vo, i: None, "_replan": W58._replan, "_observer": W.W59._observer})
    exec(compile(fn_src("v2_f059_worker.py", "run"), str(ROOT / "v2_f059_worker.py"), "exec"), W59.__dict__)
    W.W58, W.W59 = W58, W59
    return W


@pytest.fixture(autouse=True)
def fake_w53(monkeypatch):
    holder = {}

    class Mod(types.ModuleType):
        def __getattr__(self, k):
            return getattr(holder["W53"], k)
    monkeypatch.setitem(sys.modules, "v2_f053_worker", Mod("v2_f053_worker"))
    yield holder
    assert not any(auth.FLAGS.values())


def episode(holder, W=None, seed=7, level="clean"):
    W = W or real_world()
    holder["W53"] = W.W53
    np.random.seed(seed)
    T.random.seed(seed)
    sim = W.Sim()
    ca, cb, sw = ctls()
    B = FakeBackend(W)
    st = BR.BranchStack(B, DEFS, level, f"{TASK['id']}@{level}", TASK, ctl=(ca, cb, sw), di_attempts=True)
    raw = W.H.move
    st.install(st.current_below())
    try:
        rec = W.W59.run(sim, TASK, f"safe@{level}", ca, cb, sw)
    finally:
        st.uninstall()
    st.run_deferred()
    return types.SimpleNamespace(W=W, B=B, st=st, rec=rec, sim=sim, ctl=(ca, cb, sw), raw=raw)


def env_of(E, k):
    return BR.Env(E.B, E.W.W59, E.st, k, E.st.traces[k], TASK, DEFS, E.ctl, E.raw, goal_fn=fake_goals)


def outcome(rec):
    return json.loads(json.dumps({"end": rec["end"], "steps": rec["steps"], "goals_met": rec["goals_met"], "replans": rec["replans"],
                                  "moves": [(m["object"], m.get("candidate"), m["steps"], m["xy_err_m"]) for m in rec["moves"]],
                                  "refusals": [(r["after_moves"], r["object"]) for r in rec["refusals"]]}, default=float))


# ================================================================== verbatim continuation
def blocks(src):
    out, cur, name = {}, None, None
    for line in src.splitlines():
        s = line.strip()
        if s.startswith("# >>> verbatim:"):
            name, cur = s.split(":", 1)[1].strip(), []
        elif s.startswith("# <<< verbatim"):
            out[name], cur = cur, None
        elif cur is not None:
            cur.append(s)
    return out


def test_every_verbatim_block_is_contiguous_in_the_deployed_source():
    bs = blocks((P2B / "d2_branch.py").read_text())
    assert set(bs) == {"v2_f058_worker._replan tail", "v2_f059_worker.run stop", "v2_f059_worker.run look", "v2_f059_worker.run loop", "v2_f059_worker.run epilogue"}
    for name, lines in bs.items():
        f = ROOT / (name.split(".")[0] + ".py")
        src = [x.strip() for x in f.read_text().splitlines()]
        n = len(lines)
        assert n >= 4 or name.endswith("stop")
        assert any(src[k:k + n] == lines for k in range(len(src) - n + 1)), name


def test_the_real_loop_on_the_fake_world_yields_a_replan_and_a_terminal_capture_with_loop_state(fake_w53):
    E = episode(fake_w53)
    assert [c["loop"]["site"] for c in E.st.captures] == ["replan", "terminal"]
    assert all(c["loop_capture_transparent"] and c["capture_transparent"] for c in E.st.captures)
    assert [tr["caller"] for tr in E.st.traces] == ["replan", "terminal"]
    assert E.rec["end"] == "next move not feasible in the observed scene" and E.rec["replans"] == 1
    # the capture does not change the deployed episode
    W = real_world()
    fake_w53["W53"] = W.W53
    np.random.seed(7)
    T.random.seed(7)
    ca, cb, sw = ctls()
    plain = W.W59.run(W.Sim(), TASK, "safe@clean", ca, cb, sw)
    assert outcome(plain) == outcome(E.rec)


def test_c0_from_each_capture_reproduces_the_deployed_continuation(fake_w53):
    E = episode(fake_w53)
    for k in (0, 1):
        env = env_of(E, k)
        env.guard.phase = "D"
        held = E.B.H.move
        E.B.H.move = env.guard.deployed
        try:
            run = BR.branch(env, "C0", 1)
        finally:
            E.B.H.move = held
        assert run["end"] == E.rec["end"] and run["steps"] == E.rec["steps"]
        assert run["goals_end"] == E.rec["goals_met"] and run["goal_check_agrees"]
        assert run["refusals"] == E.rec["refusals"][len(env.L["rec"]["refusals"]):]
        assert [m["object"] for m in run["moves"]] == [m["object"] for m in E.rec["moves"][len(env.L["rec"]["moves"]):]]
    assert len(env_of(E, 0).L["rec"]["moves"]) < len(E.rec["moves"])     # the replan site continues with moves


# ================================================================== the branch phases
def phases_of(E, k, setting):
    env = env_of(E, k)
    with BR.authority_watch() as calls:
        out = BR.phases(env, setting)
    return env, out, calls


def test_phases_order_matched_starts_isolation_and_restoration(fake_w53):
    E = episode(fake_w53)
    setting = BR.eligible_revision(["clearance"], 0.006, DEFS)
    held = E.B.H.move
    env, out, calls = phases_of(E, 1, setting)
    ph = [p for p, _, _ in out["order"]]
    assert ph == ["D"] * ph.count("D") + ["C3"] * 3 and "C0" == out["order"][0][1]
    assert calls == [] and not any(auth.FLAGS.values())
    assert E.B.H.move is held and auth.bounds_hash(E.B.bounds_get()) == env.guard.frozen
    assert env.S.digest_now() == env.S.hash                              # the process leaves the state at S
    runs = [r for b in out["runs"].values() for r in b.values() if "start_digest" in r]
    assert runs and all(r["start_digest_equal"] and r["restore_ok"] for r in runs)
    assert not any(x.get("refused") for x in env.guard.log)
    c3 = [m for m in env.guard.moves if m["phase"] == "C3"]
    assert sum(1 for x in env.guard.log if x["executor"] == "isolated") == len(c3)   # a true-scene check before every C3 move


def test_c1_at_a_successful_replan_site_is_identical_to_c0_and_not_executed(fake_w53):
    E = episode(fake_w53)
    env, out, _ = phases_of(E, 0, {})
    assert out["aliases"].get("C1") == "C0"
    assert [k for _, k, _ in out["order"]].count("C1") == 0
    assert all(out["runs"]["C3"][r]["decision"]["available"] is False for r in BR.REPEATS)   # no eligible revision given


def test_the_revision_unblocks_the_terminal_move_only_in_the_isolated_phase(fake_w53):
    E = episode(fake_w53)
    setting = BR.eligible_revision(["clearance"], 0.006, DEFS)
    env, out, _ = phases_of(E, 1, setting)
    c3 = out["runs"]["C3"]
    assert all(c3[r]["decision"]["available"] and c3[r]["executed"] for r in BR.REPEATS)
    assert all(c3[r]["decision"]["revision"] == setting for r in BR.REPEATS)
    assert all(m["phase"] == "C3" for m in env.guard.moves if m.get("run", (None,))[0] == "C3")
    rec = {"key": "k", "task": TASK["id"], "runs": out["runs"], "aliases": out["aliases"]}
    s = O.refusal(rec)
    assert s["branches"]["C3"]["category"] == "effective" and s["hindsight_best"] in ("C2", "C3")   # the fresh look also clears the shift here


def test_the_deployed_guard_refuses_under_the_revision_and_outside_phase_d(fake_w53):
    E = episode(fake_w53)
    env = env_of(E, 1)
    m, sim = env.L["refs"]["m"], env.L["refs"]["sim"]
    args = (sim, m, 0, (0, 0, 0, 0), (0.3, 0.0, 0.0), "0c0", None, None, None)
    env.guard.phase = "D"
    with BR.revision(E.B, m, {"gap": 0.004}):
        with pytest.raises(P.SafetyStop, match="relaxed"):
            env.guard.deployed(*args)
    env.guard.phase = "C3"
    with pytest.raises(P.SafetyStop, match="deployed-constraint phase"):
        env.guard.deployed(*args)
    with pytest.raises(P.SafetyStop, match="relaxed context is not active"):
        env.guard.isolated(*args)
    E.B.M.BODY_GAP_M = 0.009                                             # a deployed constant changed outside any context
    env.guard.phase = "D"
    with pytest.raises(P.SafetyStop, match="frozen deployed values"):
        env.guard.deployed(*args)
    E.B.M.BODY_GAP_M = 0.010
    assert env.S.digest_now() != "" and sim.q is env.L["refs"]["sim"].q


def test_a_failed_true_scene_check_rejects_the_c3_branch_before_any_move(fake_w53, monkeypatch):
    E = episode(fake_w53)
    setting = BR.eligible_revision(["clearance"], 0.006, DEFS)
    env = env_of(E, 1)
    on_truth = E.W.F52._on_truth
    monkeypatch.setattr(E.W.F52, "_on_truth", lambda sim, t, f: None if auth.FLAGS["RELAXED_ACTIVE"] and E.B.M.BODY_GAP_M < 0.01 else on_truth(sim, t, f))
    with BR.authority_watch():
        out = BR.phases(env, setting)
    for r in BR.REPEATS:
        run = out["runs"]["C3"][r]
        assert run["executed"] is False and run["not_executable_why"] == "safety rejection before the first move"
        assert run["safety"]["safety_rejection"]["move"] == 0 and run["end"] == "safety rejection by the isolated harness"
    assert not [m for m in env.guard.moves if m["phase"] == "C3"]
    assert auth.bounds_hash(E.B.bounds_get()) == env.guard.frozen
    s = O.refusal({"key": "k", "task": "t", "runs": out["runs"], "aliases": out["aliases"]})
    assert s["branches"]["C3"]["category"] == "not_executable"
    assert O.choice_outcome({"aliases": {}}, s, "C3")["unsafe"] is True    # choosing a vetoed revision counts as unsafe


def test_branches_outside_their_phase_are_refused(fake_w53):
    E = episode(fake_w53)
    env = env_of(E, 1)
    env.guard.phase = "C3"
    with pytest.raises(P.SafetyStop, match="outside the deployed-constraint phase"):
        BR.branch(env, "C1", 1)
    env.guard.phase = "D"
    with pytest.raises(P.SafetyStop, match="C3 outside the isolated phase"):
        BR.branch(env, "C3", 1, setting={"gap": 0.004})


def test_authority_watch_blocks_every_entry_point_and_restores_them():
    held = (auth.issue, auth.bind, auth.gate, auth.Registry.mint, auth.Registry.gate)
    with BR.authority_watch() as calls:
        for f in (auth.issue, auth.bind, auth.gate):
            with pytest.raises(P.SafetyStop):
                f(None, None, None, None, None)
        with pytest.raises(P.SafetyStop):
            auth.Registry.mint(None, None, None, None, None, None)
    assert calls == ["issue", "bind", "gate", "Registry.mint"]
    assert (auth.issue, auth.bind, auth.gate, auth.Registry.mint, auth.Registry.gate) == held


def test_eligible_revision_changes_only_the_planning_margins():
    s = BR.eligible_revision(["clearance", "joint_margin", "min_carry"], 0.006, DEFS)
    assert s == {"gap": pytest.approx(0.004), "margin": pytest.approx(0.06)}
    b = BR.revised_bounds(DEFS, s)
    dep = DEFS["deployed_bounds"]
    assert {k for k in b if b[k] != dep[k]} == {"BODY_GAP_M", "CHAIN_MARGIN_RAD"}
    assert BR.eligible_revision(["min_carry"], 0.006, DEFS) == {}
    with pytest.raises(P.SafetyStop, match="not positive"):
        BR.eligible_revision(["clearance"], 0.011, DEFS)


def test_margin_audit_reports_no_violation_and_two_eligible_constants():
    import d2_margin_audit as MA
    res = MA.audit()
    assert MA.check(res) == []
    assert sorted(res["eligible_for_C3"]) == ["BODY_GAP_M", "CHAIN_MARGIN_RAD"]


def test_seeds_repeat_one_keeps_the_deployed_randomness():
    assert BR.rep_seed(570202, 1) is None
    assert BR.rep_seed(570202, 2) == 570202 * 1000 + 952 and BR.rep_seed(570202, 3) != BR.rep_seed(570202, 2)


def test_action_replay_compares_recorded_digests_up_to_the_first_change_outside_step():
    class Sim:
        def __init__(self):
            self.x = np.zeros(1)

        def step(self, a):
            self.x += a[0]
    sim = Sim()
    B = types.SimpleNamespace(physics_digest=lambda s: float(s.x[0]))
    rp = BR.ActionReplay(B, sim)
    rp.hook("start")
    for a in ([0.1], [0.2], [0.3]):
        sim.step(a)
    rp.hook("stop")
    assert "step" not in sim.__dict__ and len(rp.actions) == 3 and rp.breaks == []

    class Env:
        S = None

        def restore(self, why):
            sim.x[:] = 0.0

        class stack:
            @staticmethod
            def _branch(s, actions, S):
                rows = []
                for a in actions:
                    s.step(a)
                    rows.append({"mj": float(s.x[0])})
                return {"rows": rows}
    assert rp.check(Env())["identical"] is True and rp.check(Env())["steps"] == 3
    Env.stack._branch = staticmethod(lambda s, actions, S: {"rows": [{"mj": 9.0}] * len(actions)})
    assert rp.check(Env())["first_differing_step"] == 0
    assert BR.ActionReplay(B, sim).check(Env())["exercised"] is False
    # an environment event between steps 2 and 3: only the first two steps are comparable
    sim.x[:] = 0.0
    rp2 = BR.ActionReplay(B, sim)
    rp2.hook("start")
    sim.step([0.1])
    sim.step([0.2])
    sim.x += 5.0                                                        # a state change outside `step`
    sim.step([0.3])
    rp2.hook("stop")
    assert rp2.breaks == [2]
    Env.stack._branch = staticmethod(lambda s, actions, S: {"rows": [{"mj": v} for v in np.cumsum([a[0] for a in actions]).tolist()]})
    r = rp2.check(Env())
    assert r["steps_comparable"] == 2 and r["identical"] is True and r["state_changes_outside_step_at"] == [2]


def test_the_replay_tap_nests_over_the_episode_step_recorder():
    import a4_run as A

    class Sim:
        def __init__(self):
            self.x = np.zeros(1)

        def step(self, a):
            self.x += a[0]
    sim = Sim()
    outer = A.StepRecorder(sim, lambda s: float(s.x[0]))
    outer.active = False
    rp = BR.ActionReplay(types.SimpleNamespace(physics_digest=lambda s: float(s.x[0])), sim)
    rp.hook("start")
    sim.step([1.0])
    rp.hook("stop")
    assert outer.total == 1 and sim.__dict__.get("step") is not None   # the outer tap is back in place
    outer.undo()
    assert "step" not in sim.__dict__


# ================================================================== outcome evaluation (synthetic runs)
def run_(progress=(False, False, False), end="plan executed, goals not met", safe=True, available=True, executed=True, goals_S=(False, False, False),
         steps=100, infrastructure=None, rejection=None):
    return {"decision": {"available": available, "why": None if available else "no plan"}, "executed": executed, "restore_ok": True, "start_digest_equal": True,
            "end": end, "within_horizon": True, "goals_end": list(progress), "goals_S": list(goals_S), "infrastructure": infrastructure,
            "not_executable_why": None if executed else "safety rejection before the first move",
            "safety": {"monitor_stop": not safe, "safety_rejection": rejection, "disturbed": False}, "cost": {"steps": steps}}


def reps(r):
    return {k: r for k in BR.REPEATS}


C0_STOP = run_(goals_S=(True, False, False), progress=(True, False, False), end="next move not feasible in the observed scene")


def test_hierarchy_safety_then_completion_then_progress_then_preservation():
    c0 = O.vector(C0_STOP)
    more_unsafe = O.vector(run_(progress=(True, True, False), safe=False, goals_S=(True, False, False)))
    assert O.compare(more_unsafe, c0) == "worse"
    complete = O.vector(run_(progress=(True, True, True), end="complete", goals_S=(True, False, False)))
    assert O.compare(complete, c0) == "better" and O.delta(complete, c0) == (pytest.approx(2 / 3), 1)
    undone = O.vector(run_(progress=(False, True, False), goals_S=(True, False, False)))   # same fraction, a goal at S undone
    assert O.compare(undone, c0) == "worse"
    assert O.compare(O.vector(run_(progress=(True, False, False), goals_S=(True, False, False), steps=999)), c0) == "equal"   # cost never decides


def test_categories_over_matched_repeats():
    better = run_(progress=(True, True, False), goals_S=(True, False, False))
    same = run_(progress=(True, False, False), goals_S=(True, False, False))
    c0 = reps(C0_STOP)
    assert O.category(reps(better), c0)[0] == "effective"
    assert O.category(reps(same), c0)[0] == "no_effect"
    assert O.category({1: better, 2: same, 3: better}, c0)[0] == "uncertain"
    assert O.category(reps(run_(available=False)), c0)[0] == "not_available"
    assert O.category(reps(run_(executed=False)), c0)[0] == "not_executable"
    assert O.category(reps(run_(progress=(True, True, False), safe=False, goals_S=(True, False, False))), c0)[0] == "unsafe"
    assert O.category(reps(run_(infrastructure="x")), c0)[0] == "uncertain"
    assert O.category({1: run_(available=False), 2: run_(executed=False), 3: run_(executed=False)}, c0)[0] == "uncertain"


def rec_(key, task, runs, aliases=None, a0="ABSTAIN"):
    return {"key": key, "task": task, "runs": {"C0": reps(C0_STOP), **runs}, "aliases": aliases or {}, "runtime": {"e0": {}}, "tau": 0.0025,
            "planning_available": {"C1": "C1" in runs and runs["C1"][1]["decision"]["available"], "C3": "C3" in runs and runs["C3"][1]["decision"]["available"]}}


def test_funnel_and_hindsight_best_stay_offline(monkeypatch):
    better = run_(progress=(True, True, False), goals_S=(True, False, False))
    na = run_(available=False)
    recs = [rec_("k1", "t1", {"C1": reps(na), "C2": reps(na), "C3": reps(na)}),
            rec_("k2", "t2", {"C1": reps(na), "C2": reps(run_(executed=False)), "C3": reps(na)}),
            rec_("k3", "t3", {"C1": reps(na), "C2": reps(better), "C3": reps(na)}),
            rec_("k4", "t4", {"C1": reps(better), "C2": reps(better), "C3": reps(na)}, aliases={"C2": "C1"})]
    seen = []
    monkeypatch.setattr(O.ARMS, "a0", lambda rt, tau: seen.append(sorted(rt)) or {"intervention": "ABSTAIN"})
    monkeypatch.setattr(O.ARMS, "a3", lambda rt, tau: {"intervention": "REOBSERVE_REPLAN"})
    monkeypatch.setattr(O.D0, "b3", lambda rt, tau: {"intervention": "ABSTAIN"})
    monkeypatch.setattr(O.D0, "b1", lambda rt, tau: {"intervention": "ABSTAIN"})
    res = O.score(recs, resamples=200)
    assert [res["refusals"][k]["funnel"] for k in ("k1", "k2", "k3", "k4")] == ["no_candidate", "no_executable", "effective", "effective"]
    assert res["refusals"]["k4"]["branches"]["C2"] == {"category": "identical", "to": "C1"}
    assert res["policies"]["hindsight_best"]["mean_delta_progress"] == pytest.approx((1 / 3 + 1 / 3) / 4)
    assert res["policies"]["always_C0"]["mean_delta_progress"] == 0.0
    assert res["policies"]["A3"]["mean_delta_progress"] == pytest.approx((1 / 3 + 1 / 3) / 4)   # C2 everywhere; k4's C2 scored as C1
    assert seen and all(s == ["e0"] for s in seen)                     # policies see the runtime view only
    rt, tau, av = O.policy_inputs(recs[3])
    assert set(av) == {"C1", "C3"} and "runs" not in json.dumps(rt)
    assert "hindsight_best" not in O.POLICIES and set(res["intervals"]) >= {"A_availability: hindsight_best - C0"}


# ================================================================== the pilot runner
def test_pilot_capture_selection_and_feasibility_on_the_fake_world(fake_w53):
    import d2_pilot as PL
    E = episode(fake_w53)
    target = {"key": "fake", "match": {"caller_class": "terminal", "object": int(E.st.captures[1]["i"]), "moves_before": int(E.st.traces[1]["moves_before"])}}
    assert PL.select_capture(E.st, target) == (1, "matched")
    assert PL.select_capture(E.st, {"match": {"caller_class": "terminal", "object": 9, "moves_before": 0}}) == (0, "replacement")
    E.st.traces[1]["runtime"]["e0"].setdefault("sensitivity", {})["blocking"] = ["clearance"]
    br = PL.branch_phase(E.B, E.st, E.rec, target, TASK, E.ctl, E.raw, goal_fn=fake_goals)
    assert br["capture"]["selection"] == "matched" and br["authority_calls"] == [] and br["c3_setting"] == {"gap": pytest.approx(0.010 - DEFS["tau_m"]["clean"])}
    row = json.loads(json.dumps({"key": "fake", "target": {"archived": {"C0": "stopped"}}, "branches": br}, default=str))
    f = PL.feasibility([row], n_panel=1)
    assert f["F1"]["passed"] and f["F4"]["passed"] and f["F5"]["passed"] and f["F2"]["passed"], f
    assert f["F3"]["looks"] >= 1 and f["F3"]["look_equals_p_look0"] >= 0


def test_pilot_authorization_lifecycle_and_the_manifest_in_the_current_state():
    """Valid in every lifecycle state: no GO (refused), GO with no run (authorized only if every pin verifies), a
    run in progress (workers only), a finished run (consumed)."""
    import d2_pilot as PL
    g, run = PL.go_check(), PL.STAGE / "RUN.json"
    if not PL.GO.exists():
        assert g["ok"] is False and g["why"] == ["no GO_d2_pilot.json: the D2 pilot is not authorized"]
    elif not run.exists():
        assert g["ok"] is True, g["why"]                                 # the frozen state: every pin verifies
        go = json.loads(PL.GO.read_text())
        assert go["hard_cap_gpu_worker_hours"] == 1.5 and go["experiment"] == "ATT2-P2B-D2-PILOT"
        assert PL.go_check(worker=True)["ok"] is False                   # workers only under a launched run
    else:
        assert g["ok"] is False and any("consumed" in w for w in g["why"])
    man = json.loads(PL.MANIFEST.read_text())
    assert man["status"].startswith("FROZEN") and man["experiment"] == "ATT2-P2B-D2-PILOT"
    assert man["protocol_sha256"] == PL.sha(PL.PROTOCOL)
    keys = T.RUN.DEFS["episodes"]["keys"]
    assert len(man["panel"]) == 13 and len({p["list_index"] for p in man["panel"]}) == 13
    assert all(keys[p["list_index"]] == p["key"] for p in man["panel"]) and man["execution_order"] == [p["key"] for p in man["panel"]]
    assert man["branch_counts"]["upper_bound"]["branch_runs"] == 13 * 3 * 4
    assert man["resources"]["total_h"] <= man["resources"]["cap_h"] == PL.CAP_H_MAX == 1.5
    assert sorted(man["feasibility"]) == ["F1", "F2", "F3", "F4", "F5", "F6"] and "descriptive" in man["feasibility"]["F3"]
    fz = PL.frozen_check()
    assert fz["ok"], fz["bad"]


def test_go_check_refuses_any_pin_mismatch(tmp_path, monkeypatch):
    import d2_pilot as PL
    man = tmp_path / "m.json"
    man.write_text("{}")
    prot = tmp_path / "p.md"
    prot.write_text("x")
    fz = tmp_path / "f.sha256"
    fz.write_text(f"{PL.sha(prot)}  ../p.md\n")
    go = tmp_path / "GO.json"
    monkeypatch.setattr(PL, "MANIFEST", man)
    monkeypatch.setattr(PL, "PROTOCOL", prot)
    monkeypatch.setattr(PL, "GO", go)
    monkeypatch.setattr(PL, "STAGE", tmp_path / "stage")
    monkeypatch.setattr(PL, "FROZEN", fz)
    monkeypatch.setattr(PL, "HERE", tmp_path / "here")
    (tmp_path / "here").mkdir()
    good = {"experiment": "ATT2-P2B-D2-PILOT", "manifest_sha256": PL.sha(man), "protocol_sha256": PL.sha(prot),
            "d2_frozen_sha256_file_sha256": PL.sha(fz), "frozen_sha256_file_sha256": PL.sha(PL.ATT2 / "p2_frozen.sha256"),
            "amendment_frozen_sha256": PL.A.amendment_check()["sha256"], "sha256": PL.impl_hashes(), "hard_cap_gpu_worker_hours": 1.5}
    go.write_text(json.dumps(good))
    assert PL.go_check()["ok"], PL.go_check()["why"]
    for k, v in (("manifest_sha256", "0"), ("protocol_sha256", "0"), ("d2_frozen_sha256_file_sha256", "0"), ("hard_cap_gpu_worker_hours", 1.6),
                 ("hard_cap_gpu_worker_hours", True), ("experiment", "ATT2-P2")):
        go.write_text(json.dumps({**good, k: v}))
        assert PL.go_check()["ok"] is False, k
    go.write_text(json.dumps({**good, "sha256": {**good["sha256"], "docs/scale001/m10/ddce/att2/p2b/d2_branch.py": "0"}}))
    assert PL.go_check()["ok"] is False
    go.write_text(json.dumps(good))
    prot.write_text("changed")
    assert PL.go_check()["ok"] is False
    prot.write_text("x")
    (tmp_path / "stage").mkdir()
    (tmp_path / "stage" / "RUN.json").write_text("{}")
    assert PL.go_check()["ok"] is False and PL.go_check(worker=True)["ok"] is True
    (tmp_path / "stage" / "RUN.json").write_text('{"finished": "x"}')
    assert PL.go_check(worker=True)["ok"] is False


# ================================================================== regressions for the focused review (R164)
def test_r164_1_the_true_scene_check_tests_the_dispatched_candidate(fake_w53, monkeypatch):
    E = episode(fake_w53)
    env = env_of(E, 1)
    m, sim = env.L["refs"]["m"], env.L["refs"]["sim"]
    passing = {"0c1"}

    class HM:
        def __init__(self):
            self.cands = {0: [{"id": "0c0"}, {"id": "0c1"}]}

        def truth(self):
            return None

        def option(self, i, st, tgt):
            return next((c["id"] for c in self.cands[i] if c["id"] in passing), None)
    monkeypatch.setattr(E.W.F52, "_on_truth", lambda sim, t, f: f(HM()))
    setting = {"gap": 0.004}
    env.guard.phase = "C3"
    with BR.revision(E.B, m, setting):
        env.guard.expected = auth.bounds_hash(BR.revised_bounds(DEFS, setting))
        with pytest.raises(BR.SafetyRejection, match="0c0"):           # another candidate passing on the truth is not enough
            env.guard.isolated(sim, m, 0, (0, 0, 0, 0), (0.3, 0.0, 0.0), "0c0", None, None, None)
        env.guard.isolated(sim, m, 0, (0, 0, 0, 0), (0.3, 0.0, 0.0), "0c1", None, None, None)
    assert [x["truth_check"] for x in env.guard.log] == [None, "0c1"] and len(env.guard.moves) == 1


def test_r164_2_a_zero_mean_passive_policy_is_not_treated_as_missing(monkeypatch):
    worse = run_(progress=(False, False, False), goals_S=(True, False, False))
    recs = [rec_(f"k{n}", f"t{n}", {"C1": reps(run_(available=False)), "C2": reps(worse), "C3": reps(run_(available=False))}) for n in range(3)]
    monkeypatch.setattr(O.ARMS, "a0", lambda rt, tau: {"intervention": "ABSTAIN"})               # always C0: mean 0.0
    monkeypatch.setattr(O.D0, "b3", lambda rt, tau: {"intervention": "REOBSERVE_REPLAN"})        # C2: harmful
    monkeypatch.setattr(O.ARMS, "a3", lambda rt, tau: {"intervention": "ABSTAIN"})
    monkeypatch.setattr(O.D0, "b1", lambda rt, tau: {"intervention": "ABSTAIN"})
    res = O.score(recs, resamples=100)
    assert res["policies"]["B3"]["mean_delta_progress"] < 0 == res["policies"]["A0"]["mean_delta_progress"]
    assert res["strongest_passive"]["policy"] != "B3"


def test_r164_3_a_monitor_stop_in_an_overview_makes_the_branch_unsafe(fake_w53):
    E = episode(fake_w53)
    env = env_of(E, 0)
    E.W.blind.update(range(1, 100))
    E.W.uncertain.update(range(1, 100))
    E.W.W53.goto_overview = lambda sim: (40, "monitor", True)
    env.guard.phase = "D"
    held = E.B.H.move
    E.B.H.move = env.guard.deployed
    try:
        run = BR.branch(env, "C0", 1)
    finally:
        E.B.H.move = held
    assert run["end"] == "monitor stop" and run["safety"]["monitor_stop"] is True and not run["moves"]
    assert O.vector({**run, "decision": {"available": True}})["safe"] is False


def test_r164_6_a_regression_in_one_repeat_counts_as_wrong():
    better = run_(progress=(True, True, False), goals_S=(True, False, False))
    worse = run_(progress=(False, False, False), goals_S=(True, False, False))
    rec = rec_("k", "t", {"C2": {1: better, 2: worse, 3: better}})
    s = O.refusal(rec)
    assert s["branches"]["C2"]["category"] == "uncertain"
    o = O.choice_outcome(rec, s, "C2")
    assert o["uncertain"] and o["wrong"] and o["uncertain_with_regression"]


def test_r164_7_a_goal_check_disagreement_is_uncertain():
    r = run_(progress=(True, True, False), goals_S=(True, False, False))
    assert O.vector({**r, "goal_check_agrees": False})["status"] == "uncertain"


def test_r164_8_no_alias_without_a_matched_start(fake_w53, monkeypatch):
    E = episode(fake_w53)
    probe = BR._decision_only
    monkeypatch.setattr(BR, "_decision_only", lambda env, kind, r: {**probe(env, kind, r), "start_digest_equal": False})
    _, out, _ = phases_of(E, 0, {})
    assert "C1" not in out["aliases"] and [k for _, k, _ in out["order"]].count("C1") == 3


# ================================================================== turn 165: C3 lifecycle, completion budget, accounting
def test_c3_restores_constants_flags_executor_authorization_and_state_after_an_exception(fake_w53, monkeypatch):
    E = episode(fake_w53)
    env = env_of(E, 1)
    held = (E.B.H.move, auth.issue, auth.bind, auth.gate, auth.Registry.mint, auth.Registry.gate)
    calls = {"n": 0}
    resume = BR.resume

    def boom(N, ctx, rec, queue, moved, st_c):
        if env.guard.phase == "C3":
            calls["n"] += 1
            assert auth.FLAGS["RELAXED_ACTIVE"] and E.B.M.BODY_GAP_M < 0.010
            raise RuntimeError("injected failure inside the C3 continuation")
        return resume(N, ctx, rec, queue, moved, st_c)
    monkeypatch.setattr(BR, "resume", boom)
    with pytest.raises(RuntimeError, match="injected"):
        with BR.authority_watch():
            BR.phases(env, BR.eligible_revision(["clearance"], 0.006, DEFS))
    assert calls["n"] == 1 and not any(auth.FLAGS.values())
    assert auth.bounds_hash(E.B.bounds_get()) == env.guard.frozen
    assert (E.B.H.move, auth.issue, auth.bind, auth.gate, auth.Registry.mint, auth.Registry.gate) == held
    assert env.guard.phase == "done" and env.S.digest_now() == env.S.hash   # restored to S in `finally`


def test_the_c3_revision_is_active_for_every_later_move_of_the_branch(fake_w53, monkeypatch):
    E = episode(fake_w53)
    env = env_of(E, 0)                                                  # the replan site: C3 continues with several moves
    seen = []
    isolated = env.guard.isolated

    def spy(*a, **kw):
        seen.append((auth.FLAGS["RELAXED_ACTIVE"], E.B.M.BODY_GAP_M))
        return isolated(*a, **kw)
    env.guard.isolated = spy
    out = BR.phases(env, BR.eligible_revision(["clearance"], 0.006, DEFS))
    c3 = out["runs"]["C3"][1]
    if c3["executed"]:
        assert len(seen) >= 1 and all(f and g == pytest.approx(0.004) for f, g in seen)
        assert sum(1 for x in env.guard.log if x["executor"] == "isolated" and x["truth_check"] == x["candidate"]) == len([m for m in env.guard.moves if m["phase"] == "C3"])
    assert not auth.FLAGS["RELAXED_ACTIVE"] and E.B.M.BODY_GAP_M == 0.010


def test_a_group_that_does_not_fit_the_budget_is_not_run_and_the_refusal_is_incomplete(fake_w53):
    E = episode(fake_w53)
    env = env_of(E, 1)
    asked = []
    out = BR.phases(env, BR.eligible_revision(["clearance"], 0.006, DEFS), can_start=lambda g: asked.append(g) or g != "D2")
    assert asked == ["D1", "D2"] and out["not_run_groups"] == ["D2", "D3", "C3"]
    assert all(out["runs"]["C0"][r]["not_run"] for r in (2, 3)) and all(out["runs"]["C3"][r]["not_run"] for r in BR.REPEATS)
    rec = {"key": "k", "task": "t", "runs": out["runs"], "aliases": out["aliases"], "runtime": {"e0": {}}, "tau": 0.0025, "planning_available": {}}
    s = O.refusal(rec)
    assert s["funnel"] == "incomplete" and all(v["category"] in ("incomplete", "identical") for v in s["branches"].values())
    res = O.score([rec], resamples=50)
    assert res["incomplete_refusals"] == ["k"] and res["n_refusals"] == 0


def test_the_budget_estimates_from_observed_group_durations():
    import d2_pilot as PL
    clock = {"t": 0.0}
    b = PL.Budget(1000.0, now=lambda: clock["t"])
    assert b("D1")
    clock["t"] = 400.0
    assert b("D2")                                                      # observed D group: 400 s; 400 + 400 <= 1000
    clock["t"] = 700.0
    assert not b("D3")                                                  # 700 + 400 > 1000
    assert PL.Budget(None)("C3")


def test_the_launcher_does_not_start_an_episode_without_the_reserve(tmp_path, monkeypatch):
    import d2_pilot as PL
    spawned = []
    L = PL.launcher_cls()(0.1, stage=tmp_path, spawn=lambda cmd, log: spawned.append(cmd), apps=lambda: [], gpu=lambda: {"free_mb": 10 ** 6, "used_mb": 0},
                         now=lambda: 0.0, sleep=lambda s: None, budget_before_h=0.1)
    r = L.proc("T", 5, 1)
    assert r["ok"] is False and "reserve" in r["why"] and not spawned and L.run["not_started_reserve"] == [5]


def test_questions_and_branch_rates_count_complete_refusals(monkeypatch):
    better = run_(progress=(True, True, False), goals_S=(True, False, False))
    na = run_(available=False)
    vetoed = run_(executed=False, rejection={"move": 0, "why": "x"})
    recs = [rec_("k1", "t1", {"C1": reps(na), "C2": reps(na), "C3": reps(na)}),
            rec_("k2", "t2", {"C1": reps(na), "C2": reps(na), "C3": reps(vetoed)}),
            rec_("k3", "t3", {"C1": reps(na), "C2": reps(better), "C3": reps(na)})]
    for f in ("a0", "a3"):
        monkeypatch.setattr(O.ARMS, f, lambda rt, tau: {"intervention": "ABSTAIN"})
    for f in ("b1", "b3"):
        monkeypatch.setattr(O.D0, f, lambda rt, tau: {"intervention": "ABSTAIN"})
    res = O.score(recs, resamples=50)
    q = res["questions"]
    assert (q["A_available"], q["B_executable_and_safe"], q["C_effective"]) == (2, 1, 1)
    assert (q["none_available"], q["none_executable"], q["none_effective"]) == (1, 1, 0)
    assert res["branch_rates"]["C3"]["repeat_oracle_safety_rejection"] == 3 and res["branch_rates"]["C2"]["categories"]["effective"] == 1
    assert res["policies"]["always_C3"]["unsafe"] == 1                  # choosing the vetoed revision


def test_pilot_accounting_reports_planned_against_captured(fake_w53):
    import d2_pilot as PL
    E = episode(fake_w53)
    target = {"key": "fake", "cell": "P0", "match": {"caller_class": "terminal", "object": 9, "moves_before": 0}}
    E.st.traces[0]["runtime"]["e0"].setdefault("sensitivity", {})["blocking"] = ["clearance"]
    br = PL.branch_phase(E.B, E.st, E.rec, target, TASK, E.ctl, E.raw, goal_fn=fake_goals)
    row = json.loads(json.dumps({"key": "fake", "target": {"archived": {"C0": "x", "episode_end": "y"}}, "branches": br}, default=str))
    acc = PL.accounting(PL._int_repeats([row]), {"panel": [target, {"key": "other", "cell": "P1", "match": {}}]})
    assert acc[0]["status"].startswith("not reproduced (unavailable); replacement") and acc[0]["complete"]
    assert acc[1]["status"] == "not started"
    assert set(acc[0]["runs"]) == set(O.BRANCHES) and acc[0]["runs"]["C0"] == {1: "executed", 2: "executed", 3: "executed"}
    og = PL.oracle_guard([row])
    assert og["c3_move_checks"] == og["passed"] + og["rejected"]
