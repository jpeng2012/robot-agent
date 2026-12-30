"""ATT3-P1a corrective refreeze v2: regression tests for the B3/B13 candidate-context restoration guard.

Attempt 1 stopped on the real simulator because the guard read the simulator's candidate view through `sim.key`,
which follows the simulator's geometry mode. The deployed epilogue (`d2_branch.epilogue`, verbatim v2_f059) clears
that mode (`sim.set_geometry(None)`) at the end of every executed branch, so entry and exit were read at different
legitimate states. The fakes below model the deployed VisSim behaviour: key follows geometry, candidates follow key.
No simulator, no GPU."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P1A = ROOT / "docs/scale001/m10/ddce/att3/p1a"
for p in (ROOT / "tests", P1A):
    sys.path.insert(0, str(p))
import test_m10_att2_p2b_d2 as D2T  # noqa: E402
from test_m10_att2_p2b_d2 import fake_w53  # noqa: E402,F401  (autouse fixture)
import test_m10_att3_p1a as T1  # noqa: E402

import p1a_branch as PB  # noqa: E402
import p1a_plan as PL  # noqa: E402

BR, P = PB.BR, PB.P


def attempt1_module():
    """The frozen attempt-1 p1a_branch (byte copy archived in attempt1/frozen_impl, hash-verified there)."""
    spec = importlib.util.spec_from_file_location("p1a_branch_attempt1", P1A / "attempt1/frozen_impl/p1a_branch.py")
    mod = importlib.util.module_from_spec(spec)
    path0, nobc = list(sys.path), sys.dont_write_bytecode
    sys.dont_write_bytecode = True                                      # leave the archive byte-identical (no __pycache__)
    try:                                                                # its module code puts its own folder on sys.path
        spec.loader.exec_module(mod)
    finally:
        sys.path[:], sys.dont_write_bytecode = path0, nobc
    assert not any("frozen_impl" in str(vars(x).get("__file__") or "") for k, x in list(sys.modules.items()) if k != "p1a_branch_attempt1" and hasattr(x, "__dict__"))
    return mod


TABLE = {}                                                              # the generator's input table (as B.OBJECTS)


class GeoSim:
    """The deployed VisSim's candidate behaviour: `key` follows the geometry mode, the class's `cands` follows `key`."""
    obj = "box"
    geometry = None

    def set_geometry(self, g):
        self.geometry = g

    def key(self, o=None):
        return ("f051:" if self.geometry is not None else "f046:") + (o or self.obj)

    def cands(self, o=None, expanded=False):
        k = self.key(o or self.obj)
        n = TABLE.get(k, 2)
        cs = [{"id": f"{k}/c{j}", "w": n} for j in range(n)]
        return cs + ([{"id": f"{k}/x"}] if expanded else [])


OBJS = ["box", "cyl"]


@pytest.fixture
def geo(monkeypatch):
    TABLE.clear()
    TABLE.update({"f051:box": 2, "f046:box": 3, "f051:cyl": 2, "f046:cyl": 2})   # estimated and true sizes differ for the box
    monkeypatch.setattr(PL, "extra_candidates", lambda B, key, existing: [{"id": key + "/b3", "b3": True}] if not any(c.get("b3") for c in existing) else [])
    sim = type("Sim", (GeoSim,), {})()                                  # a fresh class per test: class-level leaks stay local
    sim.set_geometry({"est": True})                                     # the deployed loop sets it after its first look
    m = types.SimpleNamespace(objs=list(OBJS), cands=[sim.cands(o, expanded=True) for o in OBJS])   # the model is built with it
    return sim, m


def epilogue(sim, m):
    sim.set_geometry(None)                                              # d2_branch.epilogue, verbatim v2_f059


# ================================================================== the original failure, and the correction
def test_attempt1_guard_stops_on_the_deployed_epilogue_geometry_reset(geo):
    sim, m = geo
    A1 = attempt1_module()
    with pytest.raises(P.SafetyStop, match="candidate lists not restored after the B3 candidate context"):
        with A1.candidate_context(sim, m, True, bench=object()):
            epilogue(sim, m)


def test_corrected_guard_passes_the_same_sequence_and_restores_both_views(geo):
    sim, m = geo
    outer, inner = m.cands, list(m.cands)
    content = json.dumps(m.cands, sort_keys=True)
    with PB.candidate_context(sim, m, True, bench=object(), label="B3 repeat 1") as added:
        assert added == {"box": ["f051:box/b3"], "cyl": ["f051:cyl/b3"]}
        assert "f051:box/b3" in [c["id"] for c in sim.cands("box", expanded=True)]
        epilogue(sim, m)
    assert m.cands is outer and all(a is b for a, b in zip(m.cands, inner))          # the original list objects
    assert json.dumps(m.cands, sort_keys=True) == content and "cands" not in vars(sim)
    assert not any(c["id"].endswith("/b3") for o in OBJS for c in sim.cands(o, expanded=True))


def test_digest_is_pinned_to_the_entry_keys_and_otherwise_follows_the_geometry_mode(geo):
    sim, m = geo
    keys = PB.cand_keys(m, sim)
    d_est = PB.cands_digest(m, sim, keys)
    epilogue(sim, m)
    assert PB.cands_digest(m, sim, keys) == d_est                       # same state at the same keys
    assert PB.cands_digest(m, sim) != d_est                             # unpinned: a different legitimate state


# ================================================================== actual leakage is still detected (also with the geometry reset)
@pytest.mark.parametrize("reset", [False, True])
def test_leak_into_the_original_model_list_is_a_stop(geo, reset):
    sim, m = geo
    orig = m.cands[0]
    with pytest.raises(P.SafetyStop) as e:
        with PB.candidate_context(sim, m, True, bench=object(), label="B3 repeat 2"):
            orig.append({"id": "f051:box/b3", "b3": True})              # a B3 candidate written into the base list
            if reset:
                epilogue(sim, m)
    ev = e.value.evidence
    assert ev["label"] == "B3 repeat 2" and "B3 repeat 2" in str(e.value)
    assert ev["leaked_ids"] == {"box": ["f051:box/b3"]} and "model" in ev["state_components"]


@pytest.mark.parametrize("reset", [False, True])
def test_leak_into_the_simulator_class_resolution_is_a_stop(geo, reset):
    sim, m = geo
    cls = type(sim)
    base = cls.cands

    def leaky(self, o=None, expanded=False):
        cs = base(self, o, expanded)
        return cs + ([{"id": "f051:" + (o or self.obj) + "/b3"}] if expanded else [])
    with pytest.raises(P.SafetyStop) as e:
        with PB.candidate_context(sim, m, True, bench=object(), label="B13 repeat 1"):
            cls.cands = leaky                                           # the extension survives the context
            if reset:
                epilogue(sim, m)
    ev = e.value.evidence
    assert ev["leaked_ids"] == {"box": ["f051:box/b3"], "cyl": ["f051:cyl/b3"]} and "generator" in ev["state_components"]


@pytest.mark.parametrize("reset", [False, True])
def test_changed_generator_input_is_a_stop(geo, reset):
    sim, m = geo
    with pytest.raises(P.SafetyStop) as e:
        with PB.candidate_context(sim, m, True, bench=object(), label="B3 decision check, repeat 1"):
            TABLE["f051:box"] = 4                                       # the candidate table changed under the arm
            if reset:
                epilogue(sim, m)
    assert e.value.evidence["state_components"] == ["generator"]


def test_a_simulator_override_present_at_entry_is_restored_by_identity(geo):
    sim, m = geo
    own = sim.cands                                                     # an instance attribute present before the context
    sim.cands = own
    with PB.candidate_context(sim, m, True, bench=object()):
        epilogue(sim, m)
    assert vars(sim)["cands"] is own


# ================================================================== exceptions, nesting, repetition
def test_an_exception_propagates_after_a_verified_restoration(geo):
    sim, m = geo
    with pytest.raises(RuntimeError, match="boom"):
        with PB.candidate_context(sim, m, True, bench=object()):
            epilogue(sim, m)
            raise RuntimeError("boom")
    assert "cands" not in vars(sim) and not any(c.get("b3") for cs in m.cands for c in cs)


def test_a_failed_restoration_with_an_exception_in_flight_is_a_chained_stop(geo):
    sim, m = geo
    orig = m.cands[1]
    with pytest.raises(P.SafetyStop) as e:
        with PB.candidate_context(sim, m, True, bench=object(), label="B3 repeat 3"):
            orig.append({"id": "f051:cyl/b3", "b3": True})
            raise RuntimeError("boom")
    assert isinstance(e.value.__context__, RuntimeError) and e.value.evidence["leaked_ids"] == {"cyl": ["f051:cyl/b3"]}


def test_nested_contexts_restore_level_by_level(geo):
    sim, m = geo
    lists0 = list(m.cands)
    with PB.candidate_context(sim, m, True, bench=object(), label="outer") as a:
        lists1, view1 = list(m.cands), vars(sim)["cands"]
        with PB.candidate_context(sim, m, True, bench=object(), label="inner") as b:
            assert b == {"box": [], "cyl": []}                          # nothing new over the outer extension
            assert [c["id"] for c in sim.cands("box", expanded=True)].count("f051:box/b3") == 1
            epilogue(sim, m)
        assert all(x is y for x, y in zip(m.cands, lists1)) and vars(sim)["cands"] is view1
        assert a["box"] == ["f051:box/b3"]
    assert all(x is y for x, y in zip(m.cands, lists0)) and "cands" not in vars(sim)


def test_a_leak_inside_a_nested_context_stops_at_the_inner_exit(geo):
    sim, m = geo
    with PB.candidate_context(sim, m, True, bench=object(), label="outer"):
        held = m.cands[0]                                               # the outer extension's list
        with pytest.raises(P.SafetyStop, match="inner"):
            with PB.candidate_context(sim, m, True, bench=object(), label="inner"):
                held.append({"id": "extra"})
        held.pop()                                                      # the test undoes its own leak before the outer exit


def test_repeated_branches_do_not_accumulate(geo):
    sim, m = geo
    lists0, content0 = list(m.cands), json.dumps(m.cands, sort_keys=True)
    for r in (1, 2, 3):
        sim.set_geometry({"est": True})                                 # the restore of S
        with PB.candidate_context(sim, m, True, bench=object(), label=f"B3 repeat {r}"):
            epilogue(sim, m)
    assert all(x is y for x, y in zip(m.cands, lists0)) and json.dumps(m.cands, sort_keys=True) == content0


# ================================================================== the phases on the fake world with the geometry mode (deployed loop source)
def geo_world(monkeypatch):
    W = T1.p1a_world(monkeypatch)
    W.VO.geometry = {"est": True}                                       # the loop's `sim.set_geometry(vo.geometry)` sets the mode
    W.Sim.geometry = None
    W.Sim.set_geometry = lambda self, g: setattr(self, "geometry", g)
    W.Sim.key = lambda self, o=None: ("f051:" if self.geometry is not None else "f046:") + str(o)
    W.Sim.cands = lambda self, o=None, expanded=False: [{"id": self.key(o) + "/c0"}] + ([{"id": self.key(o) + "/c1"}] if expanded else [])
    return W


def test_attempt1_phases_stop_on_the_fake_world_with_the_geometry_mode(fake_w53, monkeypatch):
    A1 = attempt1_module()
    monkeypatch.setattr(A1, "_bench", lambda: object())
    E = D2T.episode(fake_w53, W=geo_world(monkeypatch))
    env = D2T.env_of(E, 0)
    env.goal_fn = T1.PO.GoalRecorder(goal_fn=D2T.fake_goals, xy_fn=D2T.fake_goals)
    with pytest.raises(P.SafetyStop, match="B3 candidate context"):
        A1.phases(env)


ORDERS = [PB.BRANCHES, ("C0", "B3", "B13", "C1", "C2", "B1"), ("B13", "B3", "B1", "C2", "C1", "C0")]


def run_phases(fake_w53, monkeypatch, order):
    E = D2T.episode(fake_w53, W=geo_world(monkeypatch))
    monkeypatch.setattr(PB, "BRANCHES", order)
    env = D2T.env_of(E, 0)
    env.goal_fn = T1.PO.GoalRecorder(goal_fn=D2T.fake_goals, xy_fn=D2T.fake_goals)
    m, sim = env.L["refs"]["m"], env.L["refs"]["sim"]
    env.restore("test start")
    base = {"model": [[c["id"] for c in cs] for cs in m.cands], "sim": {o: [c["id"] for c in sim.cands(o, expanded=True)] for o in m.objs}}
    keys0 = PB.cand_keys(m, sim)
    d0 = PB.cands_digest(m, sim, keys0)
    seen, restore0, decide0 = [], BR.Env.restore, BR.decide

    def look(kind):
        seen.append((kind, [[c["id"] for c in cs] for cs in m.cands], {o: [c["id"] for c in sim.cands(o, expanded=True)] for o in m.objs}))

    def decide(env_, kind, *a, **kw):                                   # what C1/C2 (and C3) decide on
        look(kind)
        return decide0(env_, kind, *a, **kw)
    monkeypatch.setattr(BR, "decide", decide)
    out = PB.phases(env)
    assert PB.cands_digest(m, sim, keys0) == d0 and "cands" not in vars(sim)
    return out, base, seen


@pytest.mark.parametrize("order", ORDERS)
def test_corrected_phases_pass_in_any_arm_order_and_c_arms_keep_their_candidates(fake_w53, monkeypatch, order):
    out, base, seen = run_phases(fake_w53, monkeypatch, order)
    assert set(out["runs"]) == set(PB.BRANCHES)
    assert {k for k, _, _ in seen} == {"C1", "C2"}                      # C arms decided in every order
    for kind, model_ids, sim_ids in seen:                               # never a B3 id, always the original sets
        assert model_ids == base["model"] and sim_ids == base["sim"], kind


def test_c_arm_outcomes_do_not_depend_on_the_arm_order(fake_w53, monkeypatch):
    def c_view(out):
        return {k: {r: {f: out["runs"][k][r].get(f) for f in ("end", "moves", "goals_end", "executed")} for r in PB.REPEATS} for k in ("C0", "C1", "C2")}
    ref = None
    for order in ORDERS:
        with monkeypatch.context() as mp:
            out, _, _ = run_phases(fake_w53, mp, order)
        v = json.loads(json.dumps(c_view(out), default=str))
        ref = ref or v
        assert v == ref, order


# ================================================================== incident reporting
def test_a_stop_in_the_phases_names_the_arm_and_keeps_the_partial_runs_out_of_scoring(fake_w53, monkeypatch):
    import p1a_pilot as PP
    E = D2T.episode(fake_w53, W=geo_world(monkeypatch))
    env = D2T.env_of(E, 0)
    env.goal_fn = T1.PO.GoalRecorder(goal_fn=D2T.fake_goals, xy_fn=D2T.fake_goals)
    m = env.L["refs"]["m"]
    env.restore("test start")
    orig0 = m.cands[0]                                                  # the original list object (restored as such)
    decide0 = PB.decide_b

    def decide_b(env_, kind, *a, **kw):
        if kind == "B3":
            orig0.append({"id": "leak"})                                # inside the B3 context: a write into the base list
        return decide0(env_, kind, *a, **kw)
    monkeypatch.setattr(PB, "decide_b", decide_b)
    with pytest.raises(P.SafetyStop) as e:
        PB.phases(env)
    inc = PP.incident(e.value)
    assert inc["scored"] is False and inc["evidence"]["label"] == "B3 decision check, repeat 1"
    assert "B3 decision check, repeat 1" in inc["stop"] and "model" in inc["evidence"]["state_components"]
    order = [tuple(x) for x in inc["partial"]["order"]]                 # executed runs only (aliases are not executed)
    assert order[0] == ("D", "C0", 1) and not any(k in ("B3", "B13") for _, k, _ in order)
    assert {"C0:r1", "C1:r1", "C2:r1", "B1:r1"} <= set(inc["partial"]["runs_before_stop"]) and "B3:r1" not in inc["partial"]["runs_before_stop"]
    row = {"key": "k", "safety_stop": inc["stop"], "incident": inc}
    assert PP.integrity([row], 1)["episodes"]["passed"] is False         # the run is invalid
    assert PP.integrity([row], 1)["restore"]["passed"] is False         # and nothing under `branches` is scored


# ================================================================== review R-v2 gaps (b) and (c), closed
def test_a_change_at_the_other_geometry_key_is_a_stop(geo):
    sim, m = geo
    bench = types.SimpleNamespace(OBJECTS=dict.fromkeys(TABLE))           # the table holds both geometry modes
    assert PB.table_keys(m, sim, bench)["box"] == ["f046:box", "f051:box"]
    with pytest.raises(P.SafetyStop) as e:
        with PB.candidate_context(sim, m, True, bench=bench, label="B3 repeat 1"):
            TABLE["f046:box"] = 5                                       # not the entry key: missed by a single pinned key
            epilogue(sim, m)
    assert e.value.evidence["state_components"] == ["generator"]


def test_an_instance_key_override_left_behind_is_a_stop(geo):
    sim, m = geo
    with pytest.raises(P.SafetyStop) as e:
        with PB.candidate_context(sim, m, True, bench=object(), label="B3 repeat 1"):
            sim.key = lambda o=None: "f051:" + (o or "box")             # an arm-level change of the key resolution
    assert e.value.evidence["state_components"] == ["override"]
