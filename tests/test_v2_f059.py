"""V2-F059: the first move of a replanned sequence is validated like every other move. The episode is F058's line for
line without `fresh = True`; a scripted harness (no simulator) replays the similar_swap_551003 pattern through F058's
and F059's episodes: F058 moves an object on its commanded place, F059 looks first."""
import inspect
import json

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("robosuite")

import v2_f053_worker as W53  # noqa: E402
import v2_f057_worker as W57  # noqa: E402
import v2_f058_worker as W58  # noqa: E402
import v2_f059_worker as W  # noqa: E402

REMOVED = "fresh = True"
NAMES = ["cookie_dough", "ice_cube_s", "ice_cube_l"]
START = {"cookie_dough": (0.10, 0.00), "ice_cube_s": (0.00, 0.10), "ice_cube_l": (-0.10, 0.00)}
BUFFER, GOAL_A, GOAL_B, GOAL_C = (0.20, 0.20), (0.00, -0.20), (0.10, 0.00), (-0.20, 0.20)


def _body(fn):
    return [ln for ln in inspect.getsource(fn).split("\n") if '"""One episode' not in ln]


# ------------------------------------------------------------------------------------------------- scripted harness
class Sim:
    def __init__(self):
        self.true = dict(START)
        self.look_id = 0
        self.looks = 0

    def set_geometry(self, g):
        pass

    def new_look(self):
        self.looks += 1

    def activate(self, o):
        pass

    def true_pose(self, o):
        return ((self.true[o][0], self.true[o][1], 0.0),)


class Cam:
    frames_taken = 0


class Observer:
    """The rule of v2_f057_observer.Corrected in miniature: an object whose cluster fails the checks (`bad`) keeps its
    commanded place as `predicted` after a verified move, and the look abstains if that object is required; an object
    that is `gone` is lost and one that is `twin` is ambiguous: no state."""

    def __init__(self, sim):
        self.sim, self.geometry, self.looks, self.unverified = sim, object(), [], [False] * 3
        self.est = [(START[n][0], START[n][1], 0.0) for n in NAMES]
        self.moved, self.bad, self.gone, self.twin, self.retry_clears = [False] * 3, set(), set(), set(), True

    def note_move(self, i, tgt, grasped=True, released=True):
        self.est[i], self.moved[i] = (tgt[0], tgt[1], 0.0), True

    def retry(self):
        if self.retry_clears:
            self.bad.clear()

    def look(self, need=()):
        objs, why = [], []
        for i, n in enumerate(NAMES):
            if i in self.gone or i in self.twin:
                objs.append({"status": "lost" if i in self.gone else "ambiguous"})
                why.append("no state")
            elif i in self.bad:
                objs.append({"status": "predicted" if self.moved[i] else "held", "first_status": "request", "why": ["height"], "kept": True, "support": "verified grasp and release"})
                if self.moved[i] and i in need:
                    why.append("the object to grasp has no accepted estimate since the robot last carried it")
            else:
                objs.append({"status": "accepted", "support": "cluster"})
        rec = {"index": len(self.looks), "objects": objs, "abstain": bool(why)}
        self.looks.append(rec)
        if why:
            rec.update({"why_abstain": why[0], "uncertain": True})
            return None, rec
        for i, n in enumerate(NAMES):
            if objs[i]["status"] == "accepted":
                self.est[i], self.moved[i] = (self.sim.true[n][0], self.sim.true[n][1], 0.0), False
        return tuple(self.est), rec


class Model:
    n = 3

    def __init__(self, world):
        self.w = world

    def option(self, i, st, tgt):
        self.w.options.append((i, st[i][:2], tuple(tgt)))
        return None if self.w.refuse and self.w.refuse[0] == len(self.w.options) and self.w.refuse.pop(0) else "c"

    def diagnose(self, i, st, tgt):
        return {}

    def truth(self):
        return None

    def satisfied(self, i, truth):
        return True


class World:
    """One scripted episode: the plans the planner returns in turn, which `option` calls are refused (by their order),
    what each move costs and where the executor really puts the object."""

    def __init__(self, plans, refuse=(), move_steps=150, offset=(0.0, 0.0), after_move=None):
        self.sim, self.plans, self.refuse, self.move_steps, self.offset, self.after_move = Sim(), list(plans), list(refuse), move_steps, offset, after_move
        self.vo, self.options, self.poses, self.asked, self.overviews = Observer(self.sim), [], [], [], 0

    def patch(self, mp, mod):
        w = self

        class G:
            MAX_MOVES, PRED_STEPS_PER_MOVE = 4, 180
            UModel = staticmethod(lambda sim, t, vo: Model(w))
            Observer = staticmethod(lambda sim, t, lv: None)

            @staticmethod
            def make_plan(m, cond, st, max_moves=None):
                w.asked.append(max_moves)
                return dict(w.plans.pop(0))

        class F52:
            reset = staticmethod(lambda sim, t: {"valid": True, "state_hash": "h"})
            _obstacles = staticmethod(lambda m, sim, t, vo: None)
            _on_truth = staticmethod(lambda sim, t, f: None)

        class H:
            @staticmethod
            def move(sim, m, i, pose, tgt, cid, a, b, switch, mode=None, level=None):
                w.poses.append((i, tuple(pose[:2])))
                sim.true[NAMES[i]] = (tgt[0] + w.offset[0], tgt[1] + w.offset[1])
                if w.after_move:
                    w.after_move(w, len(w.poses))
                return {"object": i, "name": NAMES[i], "steps": w.move_steps, "grasped": True, "complete": True, "stop": False}

        class W56:
            _logged = staticmethod(lambda vo: None)
            record = staticmethod(lambda sim, t, vo, lr: lr)

        class W55:
            EVENT_AFTER_MOVES = 1
            _everything = staticmethod(lambda sim, t: NAMES)

        def overview(sim):
            w.overviews += 1
            return 40, False, True
        for k, v in (("G", G), ("F52", F52), ("H", H), ("W56", W56), ("W55", W55), ("_observer", lambda spec, sim, t: (w.vo, Cam())), ("_restore", lambda sim: None)):
            mp.setattr(mod, k, v)
        mp.setattr(W58, "G", G), mp.setattr(W58, "F52", F52)             # _replan is F058's function
        mp.setattr(W53, "goto_overview", overview)
        return self

    def run(self, mod, cond):
        return mod.run(self.sim, {"objects": NAMES}, cond, None, None)


def step(i, tgt, buffer=False):
    return {"object": i, "target": tgt, "candidate": "c", "buffer": buffer}


PLAN_1 = {"action": "SELECT", "steps": [step(0, BUFFER, True), step(1, GOAL_B), step(0, GOAL_A), step(2, GOAL_C)]}
PLAN_2 = {"action": "SELECT", "steps": [step(0, GOAL_A), step(1, GOAL_B), step(2, GOAL_C)]}     # the new sequence starts with ANOTHER object than the refused one
PLAN_2_SAME = {"action": "SELECT", "steps": [step(1, GOAL_C), step(2, GOAL_B)]}                 # ... with the refused object itself


def badly_seen_after_first_move(w, n):
    if n == 1:
        w.vo.bad.add(0)                                                 # the carried object's cluster fails a check from now on (551003: `height`)


def episode_551003(mp, mod, cond, **kw):
    """Move 1 carries cookie_dough to the buffer and releases it 3 cm from the commanded place. The look for the next
    move (ice_cube_s) returns a state in which cookie_dough is `predicted`; that move is refused (the 1st `option`)."""
    w = World([PLAN_1, kw.pop("plan_2", PLAN_2)], refuse=kw.pop("refuse", [1]), offset=(0.03, 0.0), after_move=badly_seen_after_first_move, **kw).patch(mp, mod)
    return w, w.run(mod, cond)


# ------------------------------------------------------------------------------------------------------------ tests
def test_the_episode_is_f058s_line_for_line_without_the_one_line():
    new, old = _body(W.run), _body(W58.run)
    gone = [ln for ln in old if ln.split("#")[0].strip() == REMOVED]
    assert len(gone) == 1 and [ln for ln in old if ln.split("#")[0].strip() != REMOVED] == new
    assert W._replan is W58._replan and W._decided is W57._decided and (W.MAX_REPLANS, W.MAX_VIEWS, W.OFFICIAL_HORIZON) == (1, W57.MAX_VIEWS, 750)
    assert "fresh = True" not in "\n".join(new[new.index(next(ln for ln in new if "while queue" in ln)):])     # inside the loop every move takes the look and the feasibility check


def test_conditions_are_routed_and_safe_uses_f057s_corrected_observer(monkeypatch):
    seen = []
    monkeypatch.setattr(W57, "run", lambda *a, **k: seen.append(("f057", a[2])) or {})
    monkeypatch.setattr(W58, "run", lambda *a, **k: seen.append(("f058", a[2])) or {})
    monkeypatch.setattr(W, "run", lambda *a, **k: seen.append(("f059", a[2])) or {})
    for c in ("track@nominal", "active@clean", "fixed@nominal", "resume@nominal", "safe@nominal"):
        W.run_any(None, None, c, None, None)
    assert seen == [("f057", "track@nominal"), ("f057", "active@clean"), ("f057", "fixed@nominal"), ("f058", "resume@nominal"), ("f059", "safe@nominal")]
    asked = []
    monkeypatch.setattr(W57, "_observer", lambda spec, sim, t: asked.append(spec))
    done = []
    monkeypatch.setattr(W58, "compose", lambda *a, **k: done.append(W58.run_any))
    monkeypatch.setattr(W58, "run_any", W58.run_any)
    W.compose("o", "t", 0, 1, ["safe@clean"])
    assert done == [W.run_any] and W._run_any58 is not W.run_any         # compose routes through this module without recursion
    W._observer("safe@nominal", None, None), W._observer("fixed@clean", None, None)
    assert asked == ["fixed@nominal", "fixed@clean"] and W.ACTIVE == W57.ACTIVE + ("safe",)


def test_f058_moves_the_other_object_on_its_commanded_place(monkeypatch):
    w, e = episode_551003(monkeypatch, W58, "resume@nominal")
    assert e["replans"] == 1 and e["end"] == "complete" and w.overviews == 0
    i, pose = w.poses[1]
    assert (i, pose) == (0, BUFFER) and e["moves"][1]["decided_on"]["status"] == "predicted"     # the defect: no look required cookie_dough; the pose is the commanded one
    assert e["moves"][1]["decided_on"]["look"] == 1 and [lk["index"] for lk in e["looks"]["resume@nominal"]][:2] == [0, 1]


def test_f059_takes_a_look_requiring_that_object_and_the_refreshed_pose_drives_the_move(monkeypatch):
    w, e = episode_551003(monkeypatch, W, "safe@nominal")
    looks = e["looks"]["safe@nominal"]
    assert e["replans"] == 1 and e["plans"][-1]["replan"]["after_moves"] == 1
    assert looks[2]["need"] == [0] and looks[2]["abstain"] and looks[2]["objects"][0]["status"] == "predicted"     # the commanded place is not a confirmation: the look abstains
    assert w.overviews == 1 and looks[3].get("after_overview") and looks[3]["returned"]                          # existing recovery: the overview, then the look once more
    i, pose = w.poses[1]
    assert i == 0 and pose == pytest.approx((BUFFER[0] + 0.03, BUFFER[1])) and pose != BUFFER                  # the pose of the look, 3 cm from the commanded one
    assert e["moves"][1]["decided_on"] == {"look": 3, "status": "accepted", "first_status": None, "why": None, "kept": False, "support": "cluster"}
    assert w.options[1] == (0, pytest.approx((BUFFER[0] + 0.03, BUFFER[1])), GOAL_A)                            # the feasibility check ran on the refreshed state
    assert e["end"] == "complete" and e["steps"] == 4 * 150 + 40 and all(m["decided_on"]["status"] == "accepted" for m in e["moves"])


def test_f059_abstains_when_the_object_cannot_be_confirmed(monkeypatch):
    def unresolved(w_, n):
        badly_seen_after_first_move(w_, n)
        w_.vo.retry_clears = False
    w = World([PLAN_1, PLAN_2], refuse=[1], after_move=unresolved).patch(monkeypatch, W)
    e = w.run(W, "safe@nominal")
    assert e["end"] == "perception abstain" and len(e["moves"]) == 1 and w.overviews == 1 and len(w.poses) == 1     # overview taken, still not seen: no move
    for kind in ("gone", "twin"):                                       # missing, or identity ambiguous, at the look before the first replanned move
        w = World([PLAN_1, PLAN_2], refuse=[1]).patch(monkeypatch, W)
        orig = w.vo.look

        def look(need=(), w=w, orig=orig, kind=kind):
            if len(w.vo.looks) == 2:                                    # looks 0 (plan) and 1 (refused move) are done: this is the look after the replan
                getattr(w.vo, kind).add(0)
            return orig(need)
        w.vo.look = look
        e = w.run(W, "safe@nominal")
        assert e["end"] == "perception abstain" and len(e["moves"]) == 1 and len(w.poses) == 1 and e["replans"] == 1


def test_f059_same_object_first_and_a_refusal_after_the_one_replan(monkeypatch):
    w, e = episode_551003(monkeypatch, W, "safe@nominal", plan_2=PLAN_2_SAME)
    looks = e["looks"]["safe@nominal"]
    assert [lk["need"] for lk in looks[:3]] == [[], [1], [1]] and not looks[2]["abstain"] and w.overviews == 0     # the refused object is looked at again
    assert w.poses[1] == (1, START["ice_cube_s"]) and w.options[1] == (1, START["ice_cube_s"], GOAL_C) and e["end"] == "complete"
    w, e = episode_551003(monkeypatch, W, "safe@nominal", plan_2=PLAN_2_SAME, refuse=[1, 2])
    assert e["end"] == "next move not feasible in the observed scene" and e["replans"] == 1 and len(e["moves"]) == 1 and len(e["plans"]) == 2     # no second replan
    assert e["refusals"][0]["after_moves"] == 1


def test_step_budgets_hold_with_the_extra_look(monkeypatch):
    w, e = episode_551003(monkeypatch, W, "safe@nominal", move_steps=200)
    # after one move of 200 steps the replan may plan 3 moves; the overview needs 200 + 40 + 180 * 3 = 780 > 750: not taken, the look's abstention ends the episode
    assert w.asked == [None, 3] and w.overviews == 0 and e["end"] == "perception abstain" and e["steps"] == 200 and len(e["moves"]) == 1
    w, e = episode_551003(monkeypatch, W, "safe@nominal", move_steps=170)
    assert w.overviews == 1 and e["steps"] == 4 * 170 + 40 and e["end"] == "complete" and e["within_official_horizon"]      # 170 + 40 + 540 = 750: allowed
    w, e = episode_551003(monkeypatch, W, "safe@nominal", move_steps=260, plan_2=PLAN_2_SAME)
    assert w.asked == [None, 2] and e["complete"] and e["steps"] == 3 * 260 and not e["within_official_horizon"]            # reaching the goals after 750 steps is not counted
    w, e = episode_551003(monkeypatch, W, "safe@nominal", move_steps=400)
    assert w.asked == [None, 1]                                          # one move left in the horizon: the replan may plan one move
    w, e = episode_551003(monkeypatch, W, "safe@nominal", move_steps=600)
    assert w.asked == [None] and e["end"] == "next move not feasible in the observed scene" and e["plans"][-1]["action"] == "ABSTAIN"     # none left: the planner is not asked


def test_episodes_without_a_refusal_are_the_same_in_f057_f058_and_f059(monkeypatch):
    recs = []
    for mod, cond in ((W57, "fixed@nominal"), (W58, "resume@nominal"), (W, "safe@nominal")):
        w = World([PLAN_1]).patch(monkeypatch, mod)
        e = w.run(mod, cond)
        recs.append(({k: v for k, v in e.items() if k not in ("condition", "looks", "replans", "frames")}, [{k: v for k, v in lk.items() if k != "seconds"} for lk in list(e["looks"].values())[0]], w.poses, w.options))
    assert recs[0] == recs[1] == recs[2] and recs[0][0]["end"] == "complete" and len(recs[0][2]) == 4
    # and with a refusal that the planner cannot repair, F058 and F059 end alike
    out = []
    for mod, cond in ((W58, "resume@nominal"), (W, "safe@nominal")):
        w = World([PLAN_1, {"action": "ABSTAIN", "steps": None}], refuse=[1]).patch(monkeypatch, mod)
        e = w.run(mod, cond)
        out.append((e["end"], e["steps"], len(e["moves"]), e["replans"], w.poses))
    assert out[0] == out[1] and out[0][0] == "next move not feasible in the observed scene"


def test_the_action_metric_reads_the_look_each_move_was_decided_on():
    import v2_f057_study as S57
    import v2_f059_study as S
    acc, pred = {"status": "accepted"}, {"status": "predicted", "first_status": "request", "why": ["height"]}
    looks = [{"index": 0, "objects": [acc, acc, acc]}, {"index": 1, "objects": [pred, acc, acc]}, {"index": 2, "objects": [acc, acc, acc]}]
    mv = lambda i, look: {"object": i, "name": NAMES[i], "grasped": True, "complete": True, "wrong_object": False, "decided_on": {"look": look}}     # noqa: E731
    f058 = {"looks": {"c": looks[:2]}, "moves": [mv(0, 0), mv(0, 1)], "event": None}
    f059 = {"looks": {"c": looks}, "moves": [mv(0, 0), mv(0, 2)], "event": None}
    assert S.actions(f058, "c")["stale-pose action"] == 1 == S57.actions(f058, "c")["stale-pose action"]
    assert S.actions(f059, "c")["stale-pose action"] == 0
    assert S57.actions(f059, "c")["stale-pose action"] == 1               # F057's count-aligned reading takes look 1 for the second move: wrong once a look can return a state without a move
    assert S.UNSUPPORTED(S.support(f059, "c")) == 0


def test_the_metrics_equal_f057s_on_every_recorded_episode():
    import v2_f057_study as S57
    import v2_f059_study as S
    rows = [r for d in (S.T57, S.T58) for r in S._jsonl(d, "compose/*_[0-9].jsonl")]
    if not rows:
        pytest.skip("recorded rows not on this machine (traces/v2/f057, traces/v2/f058; archived in docs)")
    n = 0
    for r in rows:
        for cd, e in r["conditions"].items():
            if e.get("valid"):
                n += 1
                assert S.actions(e, cd) == S57.actions(e, cd), (r["id"], cd)
                if not e.get("replans"):
                    assert S.support(e, cd) == S57.support(e, cd), (r["id"], cd)
    assert n > 1000


def test_paired_development_trajectories():
    import v2_f059_study as S
    rows = S._jsonl(S.TRACES, "dev/d1/dev_[0-9].jsonl")
    if not rows:
        pytest.skip("development rows not on this machine (traces/v2/f059/dev, archived in docs/v2_f059/results.tar.gz)")
    replanned = 0
    for r in rows:
        for lv in S.LEVELS:
            f, x, s = (r["conditions"][f"{c}@{lv}"] for c in ("fixed", "resume", "safe"))
            if not f.get("valid"):
                continue
            assert S.UNSUPPORTED(S.support(s, f"safe@{lv}")) == 0
            a = S.actions(s, f"safe@{lv}")
            assert a["stale-pose action"] == 0 and a["wrong object"] == 0 and s["replans"] <= 1
            assert all(m["decided_on"]["status"] in ("accepted", "reacquired", "held") for m in s["moves"])
            if s["replans"] and s["plans"][-1]["action"] == "SELECT" and s["plans"][-1]["steps"]:
                replanned += 1
                k, first = s["plans"][-1]["replan"]["after_moves"], s["plans"][-1]["steps"][0]["object"]
                after = [lk for lk in s["looks"][f"safe@{lv}"] if lk["index"] > max([m["decided_on"]["look"] for m in s["moves"][:k]] + [0])]
                assert any(lk["need"] == [first] for lk in after[1:])     # a look requiring the first object of the new sequence follows the look that refused
            if not s["replans"]:                                         # scripted experts: deterministic, so without a refusal the three episodes are one
                assert (s["end"], s["steps"], len(s["moves"])) == (f["end"], f["steps"], len(f["moves"])) == (x["end"], x["steps"], len(x["moves"]))
    assert replanned


def test_the_frozen_protocol_matches_the_code():
    import v2_f057_study as S57
    import v2_f059_study as S
    assert (S.BASE, S.ORIGINAL, S.ABLATION, S.DIAGNOSTIC, S.PRIMARY) == ("track", "active", "fixed", "resume", "safe")
    p = S.OUT / "protocol.json"
    if not p.exists():
        pytest.skip("protocol not frozen yet")
    frozen = json.loads(p.read_text())
    assert frozen["gates"] == json.loads((S57.OUT / "protocol.json").read_text())["gates"] == json.loads(json.dumps(S57.GATES))
    assert frozen["fresh"]["conditions"] == S.FRESH and frozen["performance_rule"]["min_points"] == S.MIN_POINTS
    t = json.loads((S.OUT / "tasks.json").read_text())
    assert frozen["fresh"]["tasks_sha256"] == {b: {s: v["sha256"] for s, v in t[b].items()} for b in t}
