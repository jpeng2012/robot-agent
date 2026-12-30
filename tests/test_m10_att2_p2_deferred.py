"""ATT2-P2 Amendment 1 (deferred diagnosis): CPU tests on the P2 fake world. No simulator, no GPU.

The fake world's observer noise is keyed by the look number and also consumes numpy's global generator, so a deferred
restore that missed the observer, the look counter, the generators or the physics would change the deferred evidence.
Online diagnosis (the audited `att2p2_probe.Stack`) is the reference: on this deterministic fake world, deferred
diagnosis must give the same deployed episode as no diagnosis and the same evidence as online diagnosis.
These tests do not show online equivalence on the real simulator: MuJoCo/robosuite restoration after a long real
continuation, real renderer and step counters, and depth-render noise are live questions (attempt 4)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "docs/scale001/m10/ddce/att2/p2"))
sys.path.insert(0, str(ROOT / "docs/scale001/m10/ddce/att2/p2/d0"))
import att2p2_deferred as D  # noqa: E402
import test_m10_att2_p2 as T  # noqa: E402
from test_m10_att2_p2 import ARMS, DEFS, P, R, TASK, TWO_REFUSALS, FakeBackend, ctls, make_world, strip  # noqa: E402

RUNTIME_KEYS = ("e0", "p_same", "need", "p_look", "p_view", "p_relax", "cost")
auth = P.auth


class ReplayBackend(FakeBackend):
    """The fake backend plus TT-P replay: one synthetic action per fake step moves the end effector. `hidden` is state
    outside every snapshot root (a probe that changed it would change B but not the hashes)."""
    hidden = 0.0

    def replay_step(self, sim, a):
        sim.eef[0] += a + self.hidden
        sim.t_steps += 1

    def step_fields(self, sim):
        h = self.physics_digest(sim)
        return {"mj": h, "act": "-", "warm": "-", "ctl": "-", "contacts": json.dumps(self.contacts(sim)), "qpos": h, "qvel": "-", "ctrl": "-"}


def actions_of(sim):
    return lambda: [1e-4 * (k % 7 + 1) for k in range(int(sim.t_steps[0]))]


def run_deferred_episode(W, seed=7, level="clean", backend=None, replay=False, fidelity=None, before_deferred=None):
    np.random.seed(seed)
    T.random.seed(seed)
    sim = W.Sim()
    ca, cb, sw = ctls()
    B = backend or (ReplayBackend(W) if replay else FakeBackend(W))
    st = D.DeferredStack(B, DEFS, level, f"{TASK['id']}@{level}", TASK, ctl=(ca, cb, sw), di_attempts=True)
    if replay:
        st.actions, st.step_count = actions_of(sim), (lambda: int(sim.t_steps[0]))
    st.fidelity = fidelity
    tap = W.F60.Tap(sim, TASK)
    with tap.installed():
        st.install(st.current_below())
        try:
            rec = W.W59.run(sim, TASK, f"safe@{level}", ca, cb, sw)
        finally:
            st.uninstall()
    end = {"q": sim.q.copy(), "t_steps": sim.t_steps.copy(), "rng": json.dumps(np.random.get_state()[1].tolist()), "chain": st.live_chain_calls}
    if before_deferred:
        before_deferred(st, sim, B)
    st.run_deferred()
    return rec, st, tap, sim, end


def comparable(tr):
    rt = {k: tr["runtime"].get(k) for k in RUNTIME_KEYS}
    gates = {k: tr["gates"].get(k) for k in ("ni", "lg", "di")}
    keep = {k: tr[k] for k in ("kind", "caller", "refusal", "moves_before", "anchor_plan", "infrastructure")}
    return json.loads(json.dumps({"rt": rt, "gates": gates, **keep, "snapshot_hash": tr["privileged"]["snapshot_hash"]}, default=float))


# ================================================================== provenance and equivalence (fake world)
def test_deployed_episode_under_deferred_capture_equals_the_untapped_episode():
    u1, _, _, s1 = T.run_episode(make_world(TWO_REFUSALS), stacked=False)
    u1_rng = json.dumps(np.random.get_state()[1].tolist())
    rec, st, _, _, end = run_deferred_episode(make_world(TWO_REFUSALS))
    assert strip(u1) == strip(rec)
    assert np.array_equal(s1.q, end["q"]) and np.array_equal(s1.t_steps, end["t_steps"]) and u1_rng == end["rng"]
    assert end["chain"] == 0 and len(st.captures) == 2                  # TT-S: no probe in the episode; both refusals captured
    assert all(c["capture_transparent"] for c in st.captures)           # TT-C


def test_deferred_evidence_equals_online_evidence():
    _, online, _, _ = T.run_episode(make_world(TWO_REFUSALS))
    _, st, _, _, _ = run_deferred_episode(make_world(TWO_REFUSALS), replay=True)
    assert [tr["caller"] for tr in st.traces] == ["replan", "terminal"] == [tr["caller"] for tr in online.traces]
    for a, b in zip(online.traces, st.traces):
        assert comparable(a) == comparable(b)
        assert ARMS.decide(P.runtime_view(a), 0.002542) == ARMS.decide(P.runtime_view(b), 0.002542)
    assert [s.hash for s in st.snapshots] == [s.hash for s in online.snapshots]


def test_deferred_restore_spans_the_continued_deployed_execution():
    _, st, _, _, _ = run_deferred_episode(make_world(TWO_REFUSALS))
    first, last = (tr["gates"]["deferred"] for tr in st.traces)
    assert first["deployed_moves_after_S"] >= 1 and first["deployed_steps_after_S"] > 0
    assert first["passed"] and last["passed"] and first["restore_hash_equal"] and first["online_hash_equal"] and first["evidence_equal"]


def test_the_deferred_diagnosis_sees_the_stack_records_as_they_were_at_S(monkeypatch):
    seen, e0, di = [], P.Stack._e0, P.Stack._di

    def spy_e0(self, *a, **kw):
        seen.append({"events": len(self.events), "obs": len(self.obs), "steps": self.steps, "n_moves": self.n_moves})
        return e0(self, *a, **kw)

    def spy_di(self, *a, **kw):
        seen[-1]["prev_nonce"] = getattr(self.prev_tok, "nonce", None)
        seen[-1]["reg_is_live"] = self.reg is self._live_reg
        return di(self, *a, **kw)
    monkeypatch.setattr(P.Stack, "_e0", spy_e0)
    monkeypatch.setattr(P.Stack, "_di", spy_di)
    _, st, _, _, _ = run_deferred_episode(make_world(TWO_REFUSALS))
    for s, c in zip(seen, st.captures):
        assert (s["events"], s["obs"], s["steps"], s["n_moves"]) == (c["events_len"], c["obs_len"], c["book"]["steps"], c["book"]["n_moves"])
        assert s["prev_nonce"] == getattr(c["historical_registry"]["prev_tok"], "nonce", None) and s["reg_is_live"] is False
    assert seen[0]["events"] < len(st.events) and seen[0]["steps"] < st.steps


def test_references_build_after_the_deferred_phase_as_after_online_diagnosis():
    tables = {"1c0": [False, True, True, True], "1c1": [True]}
    sa = lambda s, i: None                                              # noqa: E731
    sa.seed = 0
    W1 = make_world(TWO_REFUSALS, exec_table=dict(tables))
    rec1, online, tap1, _ = T.run_episode(W1)
    R.build(FakeBackend(W1), online, tap1, rec1, (sa, None), TASK, DEFS)
    online.record_check(rec1)
    W2 = make_world(TWO_REFUSALS, exec_table=dict(tables))
    rec2, st, tap2, _, _ = run_deferred_episode(W2, replay=True)
    st.record_check(rec2)
    R.build(ReplayBackend(W2), st, tap2, rec2, (sa, None), TASK, DEFS)
    for a, b in zip(online.traces, st.traces):
        assert json.dumps(a["privileged"]["reference"], default=float) == json.dumps(b["privileged"]["reference"], default=float)
        assert a["gates"]["lg_record"] == b["gates"]["lg_record"] and b["gates"]["lg_record"]["passed"]


def test_oracle_isolation_new_records_stay_outside_the_runtime_part():
    _, st, _, _, _ = run_deferred_episode(make_world(TWO_REFUSALS), replay=True, fidelity=lambda s, c, S, tr: {"available": True, "x": 1})
    for tr in st.traces:
        assert set(tr["runtime"]) >= {"e0", "p_same"} and not {"tt_p", "deferred", "fidelity"} & set(T._keys(tr["runtime"]))
        before = ARMS.decide(P.runtime_view(tr), 0.002542)
        tr["gates"]["tt_p"]["identical"], tr["gates"]["deferred"]["passed"], tr["fidelity"] = False, False, {"available": False}
        assert ARMS.decide(P.runtime_view(tr), 0.002542) == before       # E2-style perturbation: no arm reads them


# ================================================================== TT-P
def test_ttp_continuation_and_surrogate_windows_replay_identically():
    _, st, _, _, _ = run_deferred_episode(make_world(TWO_REFUSALS), replay=True)
    rep, term = (tr["gates"]["tt_p"] for tr in st.traces)
    assert rep["window"]["kind"] == "continuation" and rep["steps"] == D.REPLAY_STEPS and rep["exercised"] and rep["identical"]
    assert term["window"]["kind"] == "surrogate" and term["steps"] > 0 and term["exercised"] and term["identical"]
    assert rep["A_vs_B"]["end_equal"] and rep["A_vs_A2"]["steps"] == [D.REPLAY_STEPS] * 2


def test_ttp_detects_a_probe_induced_change_outside_the_snapshot():
    W = make_world(TWO_REFUSALS)
    B = ReplayBackend(W)
    orig = W.W53.goto_overview

    def overview(sim):                                                 # the probe's overview leaves hidden state behind
        B.hidden += 1e-3
        return orig(sim)
    W.W53.goto_overview = overview
    _, st, _, _, _ = run_deferred_episode(W, backend=B, replay=True,
                                          before_deferred=lambda s, sim, b: setattr(b, "hidden", 0.0))
    ttp = st.traces[0]["gates"]["tt_p"]
    assert ttp["exercised"] and ttp["A_vs_A2"]["identical"] and not ttp["A_vs_B"]["identical"] and not ttp["identical"]
    assert st.traces[0]["gates"]["ni"]["passed"]                       # the snapshot hashes cannot see it; TT-P does


def test_empty_and_trivial_windows_are_not_exercised():
    _, st, _, _, _ = run_deferred_episode(make_world(TWO_REFUSALS))    # no action record
    assert all(tr["gates"]["tt_p"]["exercised"] is False and tr["gates"]["tt_p"]["identical"] is None for tr in st.traces)
    B = ReplayBackend(make_world(TWO_REFUSALS))
    B.replay_step = lambda sim, a: None                                 # a replay that changes nothing
    _, st3, _, _, _ = run_deferred_episode(make_world(TWO_REFUSALS), backend=B, replay=True)
    assert all(tr["gates"]["tt_p"]["nontrivial"] is False and tr["gates"]["tt_p"]["exercised"] is False for tr in st3.traces)
    assert D.ttp_window([], 0, [])["kind"] == "empty" and D.ttp_window([0.1] * 5, 5, [])["kind"] == "surrogate"


def test_surrogate_window_matches_d0_rule():
    import d0_run
    events = [{"event": "plan"}, {"event": "move", "steps": 143}, {"event": "option"}, {"event": "move", "steps": 169}, {"event": "overview", "steps": 40}]
    for n in (0, 100, 312, 352, 400):
        acts = list(range(n))
        assert D.surrogate_window(acts, events) == tuple(d0_run.replay_window(acts, events))[0:2] + (d0_run.replay_window(acts, events)[2],)


def test_compare_branches_requires_every_field_step_and_end():
    row = {f: "x" for f in D.TTP_FIELDS}
    a = {"rows": [dict(row) for _ in range(3)], "end": "e"}
    assert D.compare_branches(a, {"rows": [dict(row) for _ in range(3)], "end": "e"})["identical"]
    for f in D.TTP_FIELDS:
        b = {"rows": [dict(row) for _ in range(3)], "end": "e"}
        b["rows"][2][f] = "y"
        assert D.compare_branches(a, b)["first_differing_step"][f] == 2 and not D.compare_branches(a, b)["identical"]
    assert not D.compare_branches(a, {"rows": [dict(row)] * 2, "end": "e"})["identical"]
    assert not D.compare_branches(a, {"rows": [dict(row) for _ in range(3)], "end": "f"})["identical"]


# ================================================================== authorization isolation (adversarial)
def test_live_registry_is_untouched_and_ends_revoked():
    rec, st, _, _, _ = run_deferred_episode(make_world(TWO_REFUSALS), replay=True)
    assert st.outer_auth["live_registry_unchanged"] and st.outer_auth["flags_clear"] and st.outer_auth["executor_restored"]
    assert st.reg.episode is None and all(s["state"] not in ("issued", "in_execution") for s in st.reg._t.values())
    assert sum(e["event"] == "executed" for e in st.reg.log) == len(rec["moves"]) == 2
    assert not any(e["event"] == "refused" for e in st.reg.log)         # deferred refusals are logged in the historical registries only
    assert all(any(e["event"] == "refused" for e in part) for part in st.deferred_auth_log)


def test_dispatch_attempts_face_the_historical_token_state_and_match_online():
    _, online, _, _ = T.run_episode(make_world(TWO_REFUSALS))
    _, st, _, _, _ = run_deferred_episode(make_world(TWO_REFUSALS))
    for a, b in zip(online.traces, st.traces):
        assert b["gates"]["di"]["all_refused"] and b["gates"]["di"]["no_simulator_step"]
        assert b["gates"]["di"]["attempts"] == a["gates"]["di"]["attempts"]


def test_historical_and_live_tokens_are_refused_across_registries():
    _, st, _, sim, _ = run_deferred_episode(make_world(TWO_REFUSALS))
    site = st.B.move_sites[0]
    cap = st.captures[0]
    hist_tok = cap["historical_registry"]["t"][next(iter(cap["historical_registry"]["t"]))]["token"]
    live_tok = st.reg._t[hist_tok.nonce]["token"]
    assert hist_tok is not live_tok and hist_tok.nonce == live_tok.nonce
    with pytest.raises(auth.Refused, match="not in the registry"):
        st.reg.gate(hist_tok, site, 0, (0, 0, 0), (0.3, 0, 0), "x")     # a historical token never opens the live registry
    h, _ = st._historical(cap)
    with pytest.raises(auth.Refused, match="not in the registry"):
        h.gate(live_tok, site, 0, (0, 0, 0), (0.3, 0, 0), "x")          # nor a live token a historical one
    assert all(s["state"] not in ("issued", "in_execution") for c in st.captures for s in c["historical_registry"]["t"].values())


def test_a_gate_that_wrongly_allows_cannot_dispatch_in_the_deferred_phase(monkeypatch):
    W = make_world(TWO_REFUSALS)
    moves = {"n": 0}
    orig_move = W.H.move

    def counting_move(*a, **kw):
        moves["n"] += 1
        return orig_move(*a, **kw)
    W.H.move = counting_move

    def allow_after_episode(st, sim, B):
        moves["at_deferred"] = moves["n"]
        monkeypatch.setattr(auth.Registry, "gate", lambda self, *a, **kw: {})
    with pytest.raises(P.SafetyStop, match="reached the executor"):
        run_deferred_episode(W, before_deferred=allow_after_episode)
    assert moves["n"] == moves["at_deferred"] == 2                      # no move after the episode
    assert W.H.move is counting_move and not any(auth.FLAGS.values()) and D.PHASE["name"] == "deployed"


def test_exceptions_restore_the_outer_authorization_state():
    W = make_world(TWO_REFUSALS)
    B = ReplayBackend(W)
    calls = {"n": 0}

    def failing(sim, a):
        calls["n"] += 1
        if calls["n"] == 5:
            raise RuntimeError("replay failure")
        sim.eef[0] += a
    B.replay_step = failing
    holder = {}
    with pytest.raises(RuntimeError, match="replay failure"):
        run_deferred_episode(W, backend=B, replay=True, before_deferred=lambda s, sim, b: holder.update(st=s, move=b.H.move, below=s.below["move"], reg=s.reg))
    st = holder["st"]
    assert st.reg is holder["reg"] and st.B.H.move is holder["move"] and st.below["move"] is holder["below"]
    assert st.outer_auth["live_registry_unchanged"] and st.outer_auth["executor_restored"] and D.PHASE["name"] == "deployed"
    assert not any(auth.FLAGS.values()) and st.deferred_done


def test_replay_is_separate_from_deployed_execution():
    W = make_world(TWO_REFUSALS)
    B = ReplayBackend(W)
    phases, moves = [], {"n": 0}
    step = B.replay_step

    def spy(sim, a):
        phases.append((D.PHASE["name"], sim is not None))
        step(sim, a)
    B.replay_step = spy
    _, st, _, _, _ = run_deferred_episode(W, backend=B, replay=True,
                                          before_deferred=lambda s, sim, b: setattr(b.H, "move", lambda *a, **k: moves.__setitem__("n", moves["n"] + 1)))
    assert phases and {p for p, _ in phases} == {"replay"} and moves["n"] == 0
    assert all(tr["gates"]["di"]["all_refused"] for tr in st.traces)


# ================================================================== failure handling
def test_a_failed_deferred_restore_is_a_safety_stop_before_any_probe():
    W = make_world(TWO_REFUSALS)
    B = FakeBackend(W)
    good, calls = B.physics_set, {"n": 0}

    def faulty(sim_, buf):
        good(sim_, buf)
        calls["n"] += 1
        if calls["n"] == 1:
            sim_.q[0, 0] += 0.005
    with pytest.raises(P.SafetyStop, match="deferred restore"):
        run_deferred_episode(W, backend=B, before_deferred=lambda s, sim, b: setattr(b, "physics_set", faulty))


def test_a_capture_that_changes_counters_is_a_safety_stop_and_the_chain_never_runs_in_the_episode():
    W = make_world(TWO_REFUSALS)
    B = FakeBackend(W)
    ticks = iter(range(10 ** 6))
    B.render_calls = lambda: next(ticks)                                # a counter that moves during the capture
    np.random.seed(7)
    sim = W.Sim()
    ca, cb, sw = ctls()
    st = D.DeferredStack(B, DEFS, "clean", "k", TASK, ctl=(ca, cb, sw), di_attempts=True)
    st.install(st.current_below())
    try:
        with pytest.raises(P.SafetyStop, match="capture changed"):
            W.W59.run(sim, TASK, "safe@clean", ca, cb, sw)
    finally:
        st.uninstall()
    assert st.captures[0]["capture_transparent"] is False and st.live_chain_calls == 0
    st2 = D.DeferredStack(FakeBackend(W), DEFS, "clean", "k", TASK, ctl=(ca, cb, sw))
    with pytest.raises(P.SafetyStop, match="inside the deployed episode"):
        st2._chain({}, None, None, None, None, "refused_move", {})
    assert st2.live_chain_calls == 1


def test_fidelity_hook_runs_after_ttp_and_the_state_is_restored():
    seen = []

    def fid(stack, cap, S, tr):
        seen.append(S.digest_now() == S.hash)
        cap["m"].sim.q[1, 1] += 0.01                                    # the diagnostic may disturb; the stack restores S after it
        return {"available": True}

    def broken(stack, cap, S, tr):
        cap["m"].sim.q[1, 1] += 0.01
        raise ValueError("no cached look")
    _, st, _, _, _ = run_deferred_episode(make_world(TWO_REFUSALS), replay=True, fidelity=fid)
    assert seen == [True, True] and all(tr["fidelity"]["available"] for tr in st.traces)
    _, st2, _, _, _ = run_deferred_episode(make_world(TWO_REFUSALS), replay=True, fidelity=broken)
    assert all(tr["fidelity"] == {"available": False, "why": "ValueError: no cached look"} for tr in st2.traces)
    assert all(tr["gates"]["deferred"]["passed"] for tr in st2.traces)


def test_the_deferred_phase_runs_once_and_no_capture_after_it():
    _, st, _, sim, _ = run_deferred_episode(make_world(TWO_REFUSALS))
    with pytest.raises(P.SafetyStop, match="once per episode"):
        st.run_deferred()
    with pytest.raises(P.SafetyStop, match="after the deferred phase"):
        st._diagnose(st.captures[0]["m"], 1, st.captures[0]["st"], st.captures[0]["tgt"], "refused_move", st.B.move_sites[0])
