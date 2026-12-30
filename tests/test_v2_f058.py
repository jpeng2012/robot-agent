"""V2-F058: one bounded replan at a refused move. The episode is F057's line for line plus the marked lines; the replan
reads only the state of the look that refused the move, once, within the moves left in the horizon. (No simulator.)"""
import inspect
import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f057_worker as W57  # noqa: E402
import v2_f058_worker as W  # noqa: E402

MARK = "# F058"
STATE = ((0.1, 0.0, 0.0, 0), (0.0, 0.1, 0.0, 0), (-0.1, 0.0, 0.0, 0))


def _body(fn):
    lines = inspect.getsource(fn).split("\n")
    return [ln for ln in lines if '"""One episode' not in ln]


class Model:
    def __init__(self):
        self.calls = []

    def diagnose(self, i, st, tgt):
        self.calls.append(("diagnose", st))
        return {"candidates": 8}


def planner(answer, log):
    def make_plan(m, cond, st, max_moves=None):
        log.append(("plan", cond, st, max_moves))
        return dict(answer)
    return make_plan


@pytest.fixture
def stub(monkeypatch):
    log = []

    class G:
        MAX_MOVES, PRED_STEPS_PER_MOVE = W.G.MAX_MOVES, W.G.PRED_STEPS_PER_MOVE
        make_plan = None

    class F52:
        @staticmethod
        def _on_truth(sim, t, f):
            log.append(("truth",))
            return None
    monkeypatch.setattr(W, "G", G)
    monkeypatch.setattr(W, "F52", F52)
    return G, log


def rec(steps=150, moves=1):
    return {"replans": 0, "steps": steps, "moves": [{}] * moves, "plans": [{"action": "SELECT"}]}


def test_the_episode_is_f057s_line_for_line_plus_the_marked_lines():
    new, old = _body(W.run), _body(W57.run)
    marked = [ln for ln in new if ln.rstrip().endswith(MARK)]
    assert [ln for ln in new if not ln.rstrip().endswith(MARK)] == old
    assert [ln.split("#")[0].strip() for ln in marked] == ['rec["replans"] = 0', "queue = _replan(rec, m, st_c, i, tgt, sim, t)", "if queue is not None:", "fresh = True", "continue"]
    k = new.index(next(ln for ln in new if "_replan(" in ln))
    assert new[k - 1].strip() == "if cid is None:" and new[k + 4].strip() == 'rec["end"] = "next move not feasible in the observed scene"'     # only at a refused move; otherwise the episode ends as F057's
    assert W.vanish is W57.vanish and W._decided is W57._decided and W.MAX_VIEWS == W57.MAX_VIEWS and W.OFFICIAL_HORIZON == W57.OFFICIAL_HORIZON == 750


def test_the_other_conditions_run_f057s_episode_and_resume_uses_f057s_corrected_observer(monkeypatch):
    seen = []
    monkeypatch.setattr(W57, "run", lambda *a, **k: seen.append(("f057", a[2])) or {})
    monkeypatch.setattr(W, "run", lambda *a, **k: seen.append(("f058", a[2])) or {})
    for c in ("track@nominal", "active@nominal", "fixed@nominal", "resume@nominal"):
        W.run_any(None, None, c, None, None)
    assert seen == [("f057", "track@nominal"), ("f057", "active@nominal"), ("f057", "fixed@nominal"), ("f058", "resume@nominal")]
    asked = []
    monkeypatch.setattr(W57, "_observer", lambda spec, sim, t: asked.append(spec))
    W._observer("resume@nominal", None, None), W._observer("track@clean", None, None)
    assert asked == ["fixed@nominal", "track@clean"] and W.ACTIVE == W57.ACTIVE + ("resume",)


def test_a_refused_move_is_replanned_once_from_the_state_of_the_look_that_refused_it(stub):
    G, log = stub
    steps = [{"object": 2, "target": (0.0, 0.0, 0.0), "candidate": "c", "buffer": False}]
    G.make_plan = staticmethod(planner({"action": "SELECT", "steps": steps}, log))
    r, m = rec(), Model()
    q = W._replan(r, m, STATE, 1, (0.0, 0.0, 0.0), None, None)
    assert q == steps and q is not steps and r["replans"] == 1 and len(r["plans"]) == 2
    plans = [x for x in log if x[0] == "plan"]
    assert len(plans) == 1 and plans[0][1] == "nominal" and plans[0][2] is STATE     # the returned state itself: nothing older, nothing from the simulator
    assert [x[0] for x in log] == ["plan", "truth"]                    # the harness's truth check is read after the planner has answered
    assert r["plans"][-1]["replan"]["after_moves"] == 1 and r["plans"][-1]["replan"]["object"] == 1
    assert W._replan(r, m, STATE, 1, (0.0, 0.0, 0.0), None, None) is None and r["replans"] == 1 and len(r["plans"]) == 2 and len(plans) == 1     # once per episode
    assert W.MAX_REPLANS == 1


def test_the_replan_is_bounded_by_the_moves_left_in_the_official_horizon(stub):
    G, log = stub
    G.make_plan = staticmethod(planner({"action": "SELECT", "steps": []}, log))
    for steps, left in ((0, 4), (150, 3), (390, 2), (391, 1), (570, 1), (571, 0), (700, 0)):
        log.clear()
        r = rec(steps)
        q = W._replan(r, Model(), STATE, 0, (0.0, 0.0, 0.0), None, None)
        asked = [x[3] for x in log if x[0] == "plan"]
        assert r["plans"][-1]["replan"]["max_moves"] == left
        if left:
            assert asked == [left] and q == []                         # a plan without steps: the goals hold in the returned state; the harness scores the true scene as always
        else:
            assert asked == [] and q is None and r["plans"][-1]["action"] == "ABSTAIN"     # no move fits: the planner is not asked and the episode ends as F057's


def test_no_sequence_from_the_planner_ends_the_episode_as_before(stub):
    G, log = stub
    G.make_plan = staticmethod(planner({"action": "ABSTAIN", "steps": None, "reason": "no feasible sequence within the move bound"}, log))
    r = rec()
    assert W._replan(r, Model(), STATE, 0, (0.0, 0.0, 0.0), None, None) is None and r["plans"][-1]["action"] == "ABSTAIN" and r["replans"] == 1


def test_a_look_that_returns_no_state_never_reaches_the_replan():
    src = _body(W.run)
    k = src.index(next(ln for ln in src if "_replan(" in ln))
    loop = src[next(i for i, ln in enumerate(src) if ln.strip().startswith("while queue")):k]
    stop = next(i for i, ln in enumerate(loop) if ln.strip() == "elif st is None:")
    assert loop[stop + 1].strip() == 'rec.setdefault("end", "perception abstain")' and loop[stop + 2].strip() == "break"     # lost, occluded or ambiguous: the episode ends before any planning
    assert any(ln.strip() == "st_c = st" for ln in loop[stop:])        # the state planned on is the one this look returned
    assert sum("_replan(" in ln for ln in src) == 1 and "truth" not in inspect.getsource(W._replan).split("p = G.make_plan")[0]


def test_paired_development_trajectories_resume_only_differs_after_a_refusal():
    import v2_f058_study as S
    rows = S._jsonl(S.TRACES, "dev/d1/refusal_[0-9].jsonl")
    if not rows:
        pytest.skip("development rows not on this machine (traces/v2/f058/dev, archived in docs/v2_f058/results.tar.gz)")
    refused = replanned = 0
    for r in rows:
        for lv in S.LEVELS:
            f, x = r["conditions"][f"fixed@{lv}"], r["conditions"][f"resume@{lv}"]
            if not f.get("valid"):
                continue
            assert S.S57.UNSUPPORTED(S.S57.support(x, f"resume@{lv}")) == 0
            a = S.S57.actions(x, f"resume@{lv}")
            assert a["stale-pose action"] == 0 and a["wrong object"] == 0 and x["replans"] <= 1
            if f["end"] == S.S55.S52.REFUSED:                           # scripted experts: deterministic, so `resume` reaches the same refusal
                refused += 1
                assert x["replans"] == 1 and len(x["moves"]) >= len(f["moves"]) and [m["name"] for m in x["moves"][:len(f["moves"])]] == [m["name"] for m in f["moves"]]
            if x["replans"]:
                replanned += 1
                assert x["plans"][-1]["replan"]["after_moves"] <= len(x["moves"])
            else:
                assert (x["end"], x["steps"], len(x["moves"])) == (f["end"], f["steps"], len(f["moves"]))     # no refusal: the same episode
    assert refused and replanned >= refused


def test_the_frozen_protocol_matches_the_code():
    import v2_f058_study as S
    assert (S.BASE, S.ORIGINAL, S.ABLATION, S.PRIMARY) == ("track", "active", "fixed", "resume") and S.SETS == list(S.S57.HELD)
    p = S.OUT / "protocol.json"
    if not p.exists():
        pytest.skip("protocol not frozen yet")
    frozen = json.loads(p.read_text())
    f57 = json.loads((S.S57.OUT / "protocol.json").read_text())
    assert frozen["gates"] == f57["gates"] == json.loads(json.dumps(S.S57.GATES)) and frozen["phase_2"]["conditions"] == S.CLOSED and frozen["max_replans"] == W.MAX_REPLANS
    assert frozen["tasks"]["sha256"] == {s: v["sha256"] for s, v in json.loads((S.S57.OUT / "tasks.json").read_text()).items()}
