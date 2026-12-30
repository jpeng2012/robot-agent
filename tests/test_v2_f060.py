"""V2-F060: diagnostics of planning failures. The worker only copies what the unchanged F059 episode decides on and
examines the copies afterwards; the study classifies recorded and diagnostic episodes. (No simulator.)"""
import inspect
import json
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f060_study as S  # noqa: E402
import v2_f060_worker as W  # noqa: E402

G, F52, M = W.G, W.F52, W.M


class Fake:
    """The planner's clearance test without a simulator: F048's `clear` and F047's `body_clear` on given radii."""
    clear, body_clear = G.UModel.clear, G.F.Model.body_clear

    def __init__(self, rad, obstacles):
        self.n, self.rad, self.objs, self.margin_m = len(rad), list(rad), [f"o{j}" for j in range(len(rad))], 0.0
        self._f052 = F52._Clear(self, obstacles)
        self.clear = self._f052.clear


def test_the_margin_is_the_planners_own_clearance_test_as_a_distance():
    r = np.random.default_rng(60)
    agree = near = 0
    for _ in range(4000):
        m = Fake(r.uniform(0.015, 0.04, 3), [(float(r.uniform(-0.1, 0.15)), float(r.uniform(-0.2, 0.2)), float(r.uniform(0.015, 0.03)))] if r.random() < 0.6 else [])
        st = tuple((float(r.uniform(-0.05, 0.12)), float(r.uniform(-0.16, 0.16)), 0.0, 0) for _ in range(3))
        a = r.uniform(0, np.pi)
        u, c = np.array([np.cos(a), np.sin(a)]), (float(r.uniform(-0.05, 0.12)), float(r.uniform(-0.16, 0.16)))
        s, who, part = W.clear_slack(m, 0, c, u, st)
        assert (s >= 0) == bool(m.clear(0, c, u, st))
        agree += 1
        near += abs(s) < 0.005
    assert agree == 4000 and near > 100                                 # many cases close to the boundary on both sides


def test_the_worker_calls_the_unchanged_f059_episode_and_is_not_a_controller():
    src = inspect.getsource(W)
    assert 'rec = W59.run(sim, t, f"safe@{e[\'level\']}", ctl_a, ctl_b, switch)' in src
    assert "def run(" not in src and W.W59.run.__module__ == "v2_f059_worker"
    assert "sim.true_pose" in inspect.getsource(W._truth)               # ground truth is read by the records, never handed to the episode's model:
    body = inspect.getsource(W.Tap.installed)
    assert "return plan0(m, cond, st, max_moves=max_moves)" in body and "r = option0(self, i, st, tgt, checked)" in body and "r = diagnose0(self, i, st, tgt)" in body and "mv = move0(sim, m, i, est, tgt, cid, *a, **kw)" in body


class Sim:
    half = {"x": (0.02, 0.02, 0.02)}

    def __init__(self):
        self.env = SimpleNamespace(sim=SimpleNamespace(get_state=lambda: SimpleNamespace(flatten=lambda: np.arange(5.0))))

    def true_pose(self, o):
        return np.array([0.1, 0.2, 0.9]), np.eye(3)


def test_the_taps_return_what_the_originals_return_and_are_removed(monkeypatch):
    calls = []
    plan = {"action": "SELECT", "steps": [{"object": 0, "target": [0.0, 0.1, 0.0], "candidate": "c", "buffer": False}], "nodes": 3}
    monkeypatch.setattr(G, "make_plan", lambda m, cond, st, max_moves=4: calls.append(("plan", st, max_moves)) or plan)
    monkeypatch.setattr(G.UModel, "option", lambda self, i, st, tgt, checked=True: calls.append(("option", i)) or "c")
    monkeypatch.setattr(G.UModel, "diagnose", lambda self, i, st, tgt: calls.append(("diagnose", i)) or {"candidates": 1})
    monkeypatch.setattr(W.H, "move", lambda sim, m, i, est, tgt, cid, *a, **k: calls.append(("move", i, cid)) or {"complete": True, "grasped": True, "stop": None, "steps": 150})
    before = (G.make_plan, G.UModel.option, G.UModel.diagnose, W.H.move)
    m = object.__new__(G.UModel)
    m.obs, m._f052 = object(), SimpleNamespace(obstacles=[(0.0, 0.0, 0.02)])
    t = {"objects": ["a", "b", "c"], "distractor": {"object": "x"}}
    st = ((0.0, 0.0, 0.0, 0), (0.1, 0.0, 0.0, 0), (0.0, 0.2, 0.0, 0))
    tap = W.Tap(Sim(), t)
    with tap.installed():
        assert G.make_plan(m, "nominal", st, max_moves=3) is plan
        assert m.option(0, st, (0.0, 0.1, 0.0)) == "c"
        assert W.H.move(tap.sim, m, 0, st[0], (0.0, 0.1, 0.0), "c")["steps"] == 150
        assert m.diagnose(1, st, (0.0, 0.0, 0.0)) == {"candidates": 1} and m.diagnose(1, st, (0.0, 0.0, 0.0)) == {"candidates": 1}
        harness = object.__new__(G.UModel)
        harness.obs = object.__new__(G.Observer)
        assert G.make_plan(harness, "nominal", st) is plan              # the harness's own model of the true scene is passed through and not recorded
    assert (G.make_plan, G.UModel.option, G.UModel.diagnose, W.H.move) == before
    assert [c[0] for c in calls] == ["plan", "option", "move", "diagnose", "diagnose", "plan"] and calls[0][2] == 3
    assert [p["kind"] for p in tap.points] == ["plan", "move", "refusal"]     # the second identical refusal record is the same decision
    assert tap.points[1]["st"] == [list(s) for s in st] and tap.points[1]["remaining"] == plan["steps"] and tap.points[2]["remaining"] == [] and tap.points[0]["truth"][0] == [0.1, 0.2, 0.0]
    assert all(isinstance(p["sim"], np.ndarray) and p["true_extra"] is not None for p in tap.points)


def test_a_changed_setting_is_put_back():
    hm = SimpleNamespace(buffers=[(0.0, 0.0)], t={})
    old = (M.BODY_GAP_M, W.S37.CHAIN_MARGIN_RAD, W.K35.MIN_TRANSPORT_M)
    with W._setting(hm, W.VARIANTS["all"]):
        assert (M.BODY_GAP_M, W.S37.CHAIN_MARGIN_RAD, W.K35.MIN_TRANSPORT_M) == (0.0, 0.0, 0.02) and len(hm.buffers) > 21
    assert (M.BODY_GAP_M, W.S37.CHAIN_MARGIN_RAD, W.K35.MIN_TRANSPORT_M) == old and hm.buffers == [(0.0, 0.0)]
    with pytest.raises(RuntimeError):
        with W._setting(hm, {"gap": 0.0}):
            raise RuntimeError
    assert M.BODY_GAP_M == old[0]


def ep(end, steps=300, moves=1, plans=1, **kw):
    return {"end": end, "steps": steps, "complete": end == "complete", "moves": [{"object": 0, "complete": True, "grasped": True, "stop": None}] * moves, "plans": [{"action": "SELECT", "reason": None}] * plans,
            "looks": {"c": []}, "event": None, "refusals": [], **kw}


def test_primary_categories_are_exclusive_and_read_the_end_of_the_episode():
    cases = [(ep("complete", 700), None), (ep("complete", 760), S.PRIMARY[6]), (ep("perception abstain", 0, 0, 0), S.PRIMARY[0]), (ep("abstain", 0, 0), S.PRIMARY[1]),
             (ep(S.REFUSED, refusals=[{"after_moves": 1, "harness_move_check_on_truth": None, "checks": {"transport": 0, "grasp_clearance": 14, "placement_clearance": 0, "joint_margin": 0}}]), S.PRIMARY[2]),
             (ep("perception abstain", 160, 1), S.PRIMARY[3]), (ep("monitor stop"), S.PRIMARY[4]), (ep("no grasp"), S.PRIMARY[4]), (ep("plan executed, goals not met", 600, 4, goals_met=[True, False, True]), S.PRIMARY[5])]
    assert [S.primary(e) for e, _ in cases] == [p for _, p in cases] and {p for _, p in cases if p} == set(S.PRIMARY)
    s = S.secondary(cases[4][0], "c")
    assert s["stage"] == "after 1 move" and s["planner_test_on_true_scene"] == "fails" and s["first_failing_check"] == "grasp_clearance"
    assert S.secondary(cases[8][0], "c")["never_moved"] == [1]


def test_origin_is_the_first_failing_link_and_mechanism_the_first_that_applies():
    chain = {"as_planned": True, "true_initial_with_planned_placements": True, "true_initial_with_actual_placements": True, "true_now": True}
    o = lambda **kw: S.origin({"chain": {**chain, **kw}})             # noqa: E731
    assert o() == S.ORIGINS[3] and o(true_now=False) == S.ORIGINS[2] and o(true_initial_with_actual_placements=False, true_now=False) == S.ORIGINS[1]
    assert o(true_initial_with_planned_placements=False, true_now=False) == S.ORIGINS[0] and o(as_planned=False) == S.ORIGINS[4]
    no, yes = {"action": "ABSTAIN"}, {"action": "SELECT"}
    p = {"kind": "plan", "B1": no, "B2": no, "completeness": {"moves_4": no, "fine_grid": yes, "body_gap_0": yes, "all": yes}}
    assert S.mechanism(p) == (S.MECHANISMS[3], "fine_grid") and S.mechanism({**p, "B2": yes})[0] == S.MECHANISMS[1] and S.mechanism({**p, "B1": yes, "B2": yes})[0] == S.MECHANISMS[0]
    assert S.mechanism({"kind": "refusal", "replan": {"B1": no, "B2": no}, "completeness": {"body_gap_0": yes, "joint_margin_0": yes, "all": yes}}) == (S.MECHANISMS[4], "body_gap_0+joint_margin_0")
    assert S.mechanism({"kind": "plan", "B1": no, "B2": no, "completeness": {"all": no}}) == (S.MECHANISMS[6], None)
    f = lambda b1, b3: S.factor({"B1": {"option": b1}, "B3": {"option": b3}})     # noqa: E731
    assert [f("c", None), f(None, "c"), f("c", "c"), f(None, None)] == ["true poses alone are enough", "true sizes and obstacle alone are enough", "either alone is enough", "both are needed"]


def test_the_recorded_taxonomy_accounts_for_every_episode_and_matches_f059s_counts():
    if not (S.F059 / "compose" / "f1r1").exists():
        pytest.skip("F059's recorded rows not on this machine (traces/v2/f059, archived in docs/v2_f059/results.tar.gz)")
    t = S.taxonomy()
    assert t["episodes_per_level"] == 304 and t["tasks_distinct"] == 217
    f59 = json.loads((S.ROOT / "docs" / "v2_f059" / "summary.json").read_text())["fresh"]["performance"]["complete_within_750"]
    for cd, v in t["by"].items():
        c, lv = cd.split("@")
        assert v["complete"] == f59[lv][c]["k"] and v["complete"] + v["not_completed"] == 304
        assert sum(x["episodes"] for x in v["primary"].values()) == v["not_completed"] and all(sum(x["sub"].values()) == x["episodes"] for x in v["primary"].values())
        assert sorted(sum(t["tasks"][cd].values(), [])) == sorted(set(sum(t["tasks"][cd].values(), [])))     # no episode in two categories


def test_the_frozen_protocol_matches_the_worker_and_the_episode_list():
    p = S.OUT / "protocol.json"
    if not p.exists():
        pytest.skip("protocol not frozen yet")
    frozen = json.loads(p.read_text())
    assert frozen["diagnostic"]["worker_sha256"] == S.sha(S.ROOT / "v2_f060_worker.py") and frozen["completeness"]["variants"] == json.loads(json.dumps(W.VARIANTS))
    assert frozen["recorded"]["primary_categories"] == S.PRIMARY and frozen["propagation"]["origins"] == S.ORIGINS and frozen["completeness"]["mechanisms"] == S.MECHANISMS
    listed = json.loads((S.OUT / "episodes.json").read_text())
    assert frozen["diagnostic"]["episodes_sha256"] == listed["sha256"] and frozen["diagnostic"]["episodes"] == listed["episodes"] == len(listed["list"])
    if (S.F059 / "compose" / "f1r1").exists():
        assert [(e["task"]["id"], e["level"]) for e in S.selection()] == [(e["id"], e["level"]) for e in listed["list"]]
