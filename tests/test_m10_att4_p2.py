"""ATT4-P2 CPU tests: forward safety corrections, contract H, the P2A bench and the common gap record. No simulator is run."""
import inspect
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ATT4 = ROOT / "docs/scale001/m10/ddce/att4"
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ATT4 / "p2"), str(ATT4 / "p1"), str(ATT4 / "hand_model"), str(ATT4 / "gap")]
import p2_bench as B2  # noqa: E402
import p2_model as M  # noqa: E402
import p2_safe as SF  # noqa: E402
import test_m10_att2_p2_deferred as DT  # noqa: E402
import test_m10_att4_p1 as P1T  # noqa: E402
from test_m10_att2_p2b_d2 import fake_w53  # noqa: E402,F401

D, T = DT.D, DT.T
SafetyStop = DT.P.SafetyStop


# ================================================================== every step is watched
class Base:
    bad = None

    def __init__(self):
        self.obj, self.others, self.others0, self.base0, self.cube0, self.done = "a", ["b"], {"b": np.zeros(3)}, np.zeros(3), np.zeros(3), []

    def step(self, a):
        self.done.append(a)
        if a == "bad":
            self.bad = "joint margin (joint 7)"


class Sub(Base):
    def monitor(self, grasped):
        return self.bad


def test_no_step_leaves_a_violating_state_whoever_makes_it():
    step0, mon0 = Base.step, Sub.monitor
    with SF.Watch(Base, Sub) as w:
        s = Sub()
        s.step("ok")
        s.step("bad")                                                   # nobody asks the monitor, as in the old replay and set-up
        with pytest.raises(SafetyStop):
            s.step("ok")
        assert s.done == ["ok", "bad"]                                  # refused before moving
        r = w.report()
        assert r["complete"] and r["unseen"] == 1 and r["violations"][0]["continued"]
        s.bad = None                                                    # the state is restored: motion may go on
        s.step("ok")
        s.step("bad")
        assert s.monitor(False) and w.report()["violations"][-1]["seen_by_the_caller"]
    assert Base.step is step0 and Sub.monitor is mon0


def test_the_watch_changes_no_bit_of_the_physics(tmp_path):
    a = P1T.play()
    with SF.Watch(P1T.W0, P1T.M0) as w:
        w.rule = lambda sim: None
        b = P1T.play(tmp_path)                                          # with the recorder, as in a worker
    assert a[0] == b[0] and a[1] == b[1] and w.n == w.checked == 20


def test_a_task_that_sets_an_object_down_elsewhere_is_no_disturbance_but_everything_else_still_is(monkeypatch):
    """v2_f055_worker.event as it is: objects are placed, others0 is left as it was, five still steps follow (Neon 2.1)."""
    import v2_f055_worker as W55
    import v2_f059_worker as W59
    event0, vanish0 = W55.event, W59.vanish

    class S(Base):
        def __init__(self):
            super().__init__()
            self.pos, self.others, self.others0 = {"b": np.zeros(3), "c": np.zeros(3)}, ["b", "c"], {"b": np.zeros(3), "c": np.zeros(3)}

        def pose_of(self, o):
            return self.pos[o].copy(), np.eye(3)

    class Mon(S):
        def monitor(self, grasped):
            return next((f"another object displaced ({o})" for o in self.others if np.linalg.norm(self.pos[o] - self.others0[o]) > 0.005), None)
    monkeypatch.setattr(W55, "event", lambda sim, push=None: (sim.pos.__setitem__("b", np.array([0.06, 0, 0])), [sim.step("ok") for _ in range(2)], push and sim.pos["c"].__iadd__(0.02), [sim.step("ok") for _ in range(3)]))
    placed = W55.event
    with SF.Watch(Base, Mon) as w, SF.task_events(w):
        s, seen = Mon(), []
        w.after_event = lambda sim: seen.append(len(sim.done))
        W55.event(s)
        s.step("ok")
        assert not w.violations and w.events == 1 and seen == [0] and s.others0["b"][0] == 0     # the caller's own reference is untouched
        assert np.allclose(w.trace[-1][1]["others0"]["b"], [0.06, 0, 0])
        same = s.others0
        for place in ([0.0, 0, 0], [0.09, 0, 0]):                          # the state before the event is restored in place, then another event sets it down elsewhere
            s.pos["b"], same["b"] = np.array(place) * 0, np.zeros(3)
            s.step("ok")
            w.before_event = {o: s.pose_of(o)[0] for o in s.others}
            s.pos["b"] = np.array(place)
            s.step("ok")
            s.step("ok")
        assert not w.violations and np.allclose(w.references(s)["b"], [0.09, 0, 0])
        s.others0 = {o: p.copy() for o, p in s.pos.items()}                # the next move takes new references
        s.pos["b"] = s.pos["b"] + 0.02
        s.step("ok")
        assert w.violations and "(b)" in w.violations[-1]["why"]
        t = Mon()
        with pytest.raises(SafetyStop):
            W55.event(t, push=True)                                     # another object moves meanwhile
    assert W55.event is placed and W59.vanish is vanish0
    monkeypatch.undo()
    assert W55.event is event0


# ================================================================== the determinism replay starts where the motion began
class Rec:
    def __init__(self):
        self.actions, self.digests = [], []


def safe_episode(fake_w53, W=None, spoil=None):  # noqa: F811
    """The deployed loop's real source on the fake world, whose moves here ARE recorded steps, under SafeStack."""
    import test_m10_att2_p2b_d2 as D2T
    W = W or D2T.real_world()
    fake_w53["W53"] = W.W53
    np.random.seed(7)
    T.random.seed(7)

    class Sim(W.Sim):
        def step(self, a):
            self.q[int(a[0])] += np.asarray(a[1:4])
            self.eef[:] = self.q[int(a[0])]
            self.t_steps[0] += 1

        def monitor(self, grasped):
            return "outside" if np.abs(self.q[:, :2]).max() > 0.6 else None
    sim, B, rec, phases = Sim(), DT.ReplayBackend(W), Rec(), []
    sim.obj, sim.others, sim.others0, sim.base0, sim.cube0 = "x", [], {}, np.zeros(3), np.zeros(3)
    B.replay_step = lambda s, a: (phases.append(D.PHASE["name"]), s.step(a))
    move0 = W.H.move

    def move(s, m, i, est, tgt, cid, *a, **kw):                         # the fake executor's jump, made in ten recorded steps
        q0, t0 = s.q.copy(), s.t_steps.copy()
        mv = move0(s, m, i, est, tgt, cid, *a, **kw)
        q1 = s.q.copy()
        s.q[:], s.t_steps[:] = q0, t0
        for k in range(10):
            s.step(np.array([i, *((q1 - q0)[i] / 10)]))
        return {**mv, "steps": 10, "object": int(i), "candidate": cid}
    W.H.move = move
    ca, cb, sw = T.ctls()
    with SF.Watch(Sim, Sim) as w:
        raw_move = W.H.move
        step1 = Sim.step

        def step(self, a):                                              # the runner's recorder, as attempt 4's
            step1(self, a)
            if D.PHASE["name"] == "deployed":
                rec.actions.append(np.array(a))
                rec.digests.append(B.physics_digest(self))
        sim.step = types.MethodType(step, sim)
        st = SF.safe_stack(D2T.BR.BranchStack, w)(B, T.DEFS, "clean", "k@clean", T.TASK, ctl=(ca, cb, sw), di_attempts=True)
        st.actions, st.step_count, st.live_digests = (lambda: rec.actions), (lambda: len(rec.actions)), (lambda: rec.digests)
        st.install(st.current_below())
        try:
            W.W59.run(sim, T.TASK, "safe@clean", ca, cb, sw)
        finally:
            st.uninstall()
        assert W.H.move is raw_move                                      # no wrapper left behind (Neon N1)
        if spoil:
            spoil(st, rec)
        st.run_deferred()
    return st, sim, w, phases, rec


def test_the_replay_of_a_terminal_refusal_starts_at_the_moves_own_source_and_ends_at_S(fake_w53):  # noqa: F811
    st, sim, w, phases, rec = safe_episode(fake_w53)
    term = st.traces[-1]["gates"]["source_replay"]
    assert term["window"]["kind"] == "surrogate" and "source state" in term["window"]["source"] and term["ok"] and len(term["replays"]) == 3
    assert all(r["first_step_that_differs_from_the_episode"] is None and r["ends_at_S"] and r["steps"] == 10 for r in term["replays"])
    assert st.captures[-1]["S"].digest_now() == st.captures[-1]["S"].hash    # S is back after it
    assert w.n == w.checked > len(rec.actions) and set(phases) == {"replay"}
    assert st.traces[-1]["gates"]["tt_p"]["exercised"] and st.traces[-1]["gates"]["tt_p"]["identical"]
    ctx = w.contexts_of(rec.actions[-10:])                               # D2's own replay of C0 finds the references its steps had
    assert len(ctx) == 10 and w.contexts_of([np.zeros(4) + 9]) is None
    cont = st.traces[0]["gates"]["source_replay"]
    assert cont["window"]["kind"] == "continuation" and cont["ok"]


def test_the_old_replay_would_have_moved_from_the_wrong_place(fake_w53):  # noqa: F811
    st, sim, w, _, rec = safe_episode(fake_w53)
    cap = st.captures[-1]
    old = D.ttp_window(rec.actions, cap["step_index"], [{"event": "move", "steps": 10}])
    cap["S"].restore()
    for a in old["actions"]:
        type(sim).step(sim, a)
    assert st.B.physics_digest(sim) != cap["S"].parts["physics"]          # the last move made twice


def test_a_capture_whose_replay_never_happened_is_not_ok_and_borrows_no_window(fake_w53):  # noqa: F811
    st, *_ = safe_episode(fake_w53)
    cap = st.captures[-1]
    cap["S"].restore = lambda: (False, ["spoilt"])
    with pytest.raises(SafetyStop):
        st._one({"caller": "test"}, cap, st.events, st.obs, [], [], {"steps": 0, "n_moves": 0, **cap["book"]})
    assert st.traces[-1]["gates"]["source_replay"] == {"window": None, "replays": [], "ok": False}


def test_a_replay_that_is_not_the_episode_is_reported(fake_w53):  # noqa: F811
    def spoil(st, rec):
        rec.digests[-3] = "other"
    st, *_ = safe_episode(fake_w53, spoil=spoil)
    g = st.traces[-1]["gates"]["source_replay"]
    assert not g["ok"] and g["replays"][0]["first_step_that_differs_from_the_episode"] == 7


# ================================================================== set-up without motion
def test_the_reset_is_the_deployed_one_but_for_the_prelude():
    import v2_f045_worker as W45
    norm = lambda s: [x.strip() for x in s.splitlines() if x.strip()]                                           # noqa: E731
    dep, mine = norm(inspect.getsource(W45.CounterSim.reset)), norm(inspect.getsource(SF.reset))
    blocks, cur = [], None
    for x in mine:
        if x.startswith("# >>> deployed"):
            cur = []
        elif x.startswith("# <<< deployed"):
            blocks.append(cur)
            cur = None
        elif cur is not None:
            cur.append(x)
    assert len(blocks) == 2 and len(blocks[0]) > 20 and len(blocks[1]) > 10
    a = dep.index("env = self.env")
    assert dep[a:a + len(blocks[0])] == blocks[0] and dep[-len(blocks[1]):] == blocks[1]
    between = dep[a + len(blocks[0]):-len(blocks[1])]
    assert between[0] == "ok = False" and any("range(240)" in x for x in between) and sum("self.step(" in x for x in between) == 2     # what is left out is the driven prelude, whole


class FakeCounter:
    """What `reset` touches, with a real joint range; steps are counted."""


def fake_reset(monkeypatch, q, eef_error=0.0, monitor=None):
    import v2_f045_worker as W45
    calls, order = [], []
    s = FakeCounter()
    qpos, qvel = np.zeros(9), np.ones(9)
    part = types.SimpleNamespace(update=lambda force: order.append("update"), input_ref_frame="base", goal_pos="world", goal_ori="world")
    cc = types.SimpleNamespace(part_controllers={"right": part}, update_state=lambda: order.append("state"), reset=lambda: order.append("goal"))
    rob = types.SimpleNamespace(gripper={"right": types.SimpleNamespace(current_action=np.zeros(1))}, composite_controller=cc)
    model = types.SimpleNamespace(_model=types.SimpleNamespace(njnt=9, jnt_qposadr=np.arange(9), jnt_dofadr=np.arange(9), joint=lambda j: types.SimpleNamespace(name=f"robot0_joint{j}")))
    s.env = types.SimpleNamespace(sim=types.SimpleNamespace(data=types.SimpleNamespace(qpos=qpos, qvel=qvel), forward=lambda: order.append("forward"), model=model), reset=lambda: None, robots=[rob], rng=None)
    s.qadr = s.vadr = np.arange(7)
    s.fadr, s.jrange, s.names, s.obj, s.others, s.cube_half, s.torso_adr = np.array([7, 8]), np.array(P1T.AC.PANDA_RANGE), {"a": "A"}, "a", [], np.array([.02, .02, .02]), 8
    s.R_down, s.closing_angle = np.array(W45.TRAIN_R_DOWN), W45.TRAIN_CLOSING_ANGLE
    scene = {"reset_seed": 5, "cube_yaw": 0.0, "cube_xy": [0.0, 0.0], "grasp": {"face": 0, "offset_m": 0.0, "height_m": 0.0, "tilt_rad": 0.0}, "start": {"pos": [0.1, 0.0, 1.0], "yaw": 0.0, "tilt": [0.0, 0.0]}}
    s._place_robot, s._set_object = (lambda: None), (lambda *a: None)
    s.cube, s.pose_of, s.base_pose = (lambda: (np.array([0.0, 0.0, 0.82]), np.eye(3))), None, (lambda: np.zeros(3))
    s.eef = lambda: (np.array([0.1 + eef_error, 0.0, 1.0]), s.R_down)
    s.step, s.monitor, s.state_hash = (lambda a: calls.append(np.array(a))), (lambda g: monitor), (lambda: "h")
    monkeypatch.setattr(SF, "recorded_start", lambda sc: q)
    log = []
    return SF.reset(s, scene, log), s, calls, order, log[0]


GOOD = np.array([0.1, 0.4, 0.1, -2.1, -0.1, 2.5, 1.0])


def test_the_arm_is_placed_not_driven_and_then_settles(monkeypatch):
    r, s, calls, order, log = fake_reset(monkeypatch, GOOD)
    assert r["start_reached"] and r["prelude_steps"] == 0 and len(calls) == SF.SETTLE_STEPS and all(not a[:6].any() and a[6] == -1 for a in calls)
    assert np.allclose(s.env.sim.data.qpos[:7], GOOD) and not s.env.sim.data.qvel.any() and order[-3:] == ["update", "state", "goal"]
    c = s.env.robots[0].composite_controller.part_controllers["right"]
    assert c.goal_pos is None and c.goal_ori is None                      # no goal in the wrong frame is left behind
    assert (s.env.robots[0].gripper["right"].current_action == [1, -1]).all() and log["margin_rad"] > SF.START_MARGIN_RAD


@pytest.mark.parametrize("kw", [{"q": np.array([0.1, 0.4, 0.1, -0.10, -0.1, 2.5, 1.0])}, {"q": GOOD, "eef_error": 0.01}, {"q": GOOD, "monitor": "robot contact with the kitchen"}, {"q": np.full(7, np.nan)}])
def test_a_bad_start_posture_steps_nothing(monkeypatch, kw):
    r, _, calls, _, log = fake_reset(monkeypatch, **kw)
    assert not r["valid"] and not calls and log["why"]


def test_the_recorded_starts_are_inside_the_planners_margin_and_belong_to_their_scenes():
    x = json.loads(SF.STARTS.read_text())["starts"]
    assert {"distinct_crowded_570205@clean", "similar_crowded_561200@clean"} <= {s["key"] for s in x}
    assert all(SF.check_start(np.array(s["q_rad"]), np.array(P1T.AC.PANDA_RANGE))[0] is None and s["max_speed_rad_s"] < 0.05 for s in x)
    s = x[2]
    assert SF.recorded_start({"reset_seed": s["reset_seed"], "start": {"pos": s["pos"]}}) is not None
    assert SF.recorded_start({"reset_seed": s["reset_seed"], "start": {"pos": [0, 0, 1]}}) is None


# ================================================================== the height-aware model
def test_the_boxes_contain_the_hand_at_every_opening():
    H = M.Boxes()
    for w in (0.0, 0.022, 0.04):
        L = {i: (p, R) for i, p, R in H.local(w)}
        for ids, (g, c, h) in zip(([0], [1, 3], [2, 4]), H.boxes):
            for k in ids:
                i = H.hand_ids[k]
                v = (L[i][1] @ H._vertices(i).T).T + L[i][0]
                assert (np.abs((v - L[g][0]) @ L[g][1] - c) <= h + 1e-6).all()


def test_the_check_is_never_more_generous_than_the_real_hand():
    rng, B, R = np.random.default_rng(0), M.Boxes(), M.hm.Hand()
    c = M.hm.Q.cand_from_id("a000_f0_o+00_h+06_t+00")
    p, Rm = M.hm.Q.hand_pose((0, 0), 0.3, .0193, c)
    for _ in range(60):
        s = [("n", "box", .0169, .0174, *rng.uniform(-.12, .12, 2), rng.uniform(-3, 3))]
        w = rng.uniform(.02, .04)
        a = B.hand_clear(p, Rm, w, B.neighbours(s))[0]
        assert a <= R.hand_clear(p, Rm, w, R.neighbours(s))[0] + 1e-4


def test_the_path_is_the_executors_own_law_and_covers_every_phase():
    own, c = ("box", .0246, .0193), M.hm.Q.cand_from_id("a090_f0_o+00_h+06_t+00")
    P, _ = M.path(own, (0, -.05, .1), (.1, .1, .3), c, start=(np.array([.05, -.1, 1.05]), M.hm.Q.R_DOWN))
    assert tuple(P) == M.PHASES
    allp = [x for v in P.values() for x in v]
    assert max(np.linalg.norm(a[0] - b[0]) for a, b in zip(allp, allp[1:])) <= M.GAP_M + 1e-9
    src = (ATT4 / "p2/p2_model.py").read_text()
    assert "K.expert_action(" in src and "K35.place_action(" in src
    assert not any(x in src for x in ("true_pose", "p1_handpaths", "paths_index", ".npz"))   # neither truth nor recordings


def test_an_input_that_is_not_a_number_is_refused():
    H, c, own = M.Boxes(), M.hm.Q.cand_from_id("a000_f0_o+00_h+06_t+00"), ("box", .0246, .0193)
    n = ("n", "box", .0169, .0174, .2, 0.0, 0.0)
    good = dict(src=(0, 0, 0), tgt=(.1, -.15, 0), solids=[n])
    assert M.clearance(H, own, cand=c, **good)
    for k, v in (("src", (math.nan, 0, 0)), ("tgt", (.1, math.inf, 0)), ("solids", [(*n[:4], math.nan, 0.0, 0.0)])):
        with pytest.raises(ValueError):
            M.clearance(H, own, cand=c, **{**good, k: v})


def test_a_path_that_does_not_end_is_refused():
    m = P1T.model(0.0785)
    with B2.HeightAware(m) as HA:
        HA.M = types.SimpleNamespace(clearance=lambda *a, **k: (_ for _ in ()).throw(ValueError("the request's path does not end")))
        assert HA.option(0, m.st, (0.2, -0.2, 0.0)) is None and not HA.ok
        HA.M, HA.memo = types.SimpleNamespace(clearance=lambda *a, **k: {"approach": (math.nan, "n", "finger")}), {}
        assert HA.option(0, m.st, (0.2, -0.2, 0.0)) is None


# ================================================================== contract H in the planner, at dispatch and in motion
TGT = (-0.2, 0.05, 0.0)


def beside(margin=0.2, k=1.0):
    """A cube with one neighbour diagonally beside each closing axis: inside the 58 x 30 mm rectangle, outside the real fingers."""
    r = [0.0246 * math.sqrt(2)] + [0.0169 * math.sqrt(2)] * 2
    return P1T.PM([(0.0, 0.0, 0.0, 0), (0.060 * k, 0.045 * k, 0.0, 0), (0.045 * k, -0.060 * k, 0.0, 0)], r, ["ice_cube_l", "ice_cube_m", "ice_cube_m"], margin)


def test_contract_H_only_adds_moves_and_keeps_every_other_check():
    m = P1T.model(0.10)
    want = m.option(0, m.st, TGT)
    with B2.HeightAware(m) as HA:
        assert m.option(0, m.st, TGT) == want is not None and not HA.ok
    m = beside()                                                        # the rectangle refuses; the real hand has room
    assert m.option(0, m.st, TGT) is None
    with B2.HeightAware(m) as HA:
        cid = m.option(0, m.st, TGT)
        assert cid is not None and HA.key(0, m.st[0], TGT, cid) in HA.ok and min(v[0] for v in HA.log[-1]["clearance_mm"].values()) >= 10
        assert m.option(0, m.st, (0.05, 0.0, 0.0)) is None
    assert "option" not in vars(m)
    for bad in (beside(margin=0.07), P1T.model(0.075)):
        with B2.HeightAware(bad) as HA:
            assert bad.option(0, bad.st, TGT) is None and not HA.ok


class HandAt(P1T.Hand):
    def __init__(self):
        super().__init__(z=1.0)
        self.at, self.R = np.array([0.0, 0.0, 1.0]), M.hm.Q.R_DOWN

    def eef(self):
        return self.at, self.R

    def monitor(self, grasped):
        return None


def accepted():
    m = beside()
    HA = B2.HeightAware(m).__enter__()
    return m, HA, m.option(0, m.st, TGT)


def test_dispatch_checks_again_from_where_the_hand_is_and_moves_nothing_if_it_fails():
    m, HA, cid = accepted()
    calls = []
    raw = lambda *a, **k: calls.append(1) or {"steps": 5, "stop": None, "complete": True, "grasped": True}            # noqa: E731
    s = HandAt()
    mv = B2.move_H(s, HA, raw, m, 0, m.st[0], TGT, cid)
    assert calls == [1] and mv["complete"] and mv["aperture"]["at_dispatch_mm"]["entry"] and "monitor" not in vars(s)
    low = HandAt()
    low.at = np.array([0.060, 0.045, 0.84])                              # beside a neighbour: the way in is not clear
    shut = HandAt()
    shut.q[7:] = [0.03, -0.03]
    held = HandAt()
    held.held = True
    for x in (low, shut, held):
        mv = B2.move_H(x, HA, raw, m, 0, m.st[0], TGT, cid)
        assert calls == [1] and mv["steps"] == 0 and mv["aperture"]["refused"] and mv["stop"] is None and not mv["complete"]


def test_the_live_guard_uses_the_real_fingers_and_stops_near_an_estimated_neighbour():
    m, HA, cid = accepted()
    c, solids = HA.ok[HA.key(0, m.st[0], TGT, cid)]
    s, log = HandAt(), {"lowest_mm": [250.0, None, None], "stop": None}
    s.observe = lambda *a, **k: {"finger_qpos": np.zeros(2)}            # what a skill is shown plays no part
    with B2.guarded(s, HA, 0, m.st[0], c, solids, log):
        assert s.monitor(False) is None
        s.at = np.array([0.060, 0.0, 0.83])
        assert "contract" in s.monitor(False) and log["stop"] and log["lowest_mm"][0] < 4
    assert "monitor" not in vars(s)
    s.at = np.array([math.nan] * 3)
    with B2.guarded(s, HA, 0, m.st[0], c, solids, {"lowest_mm": [250.0, None, None], "stop": None}):
        assert "not finite" in s.monitor(False)                          # not a number: stop
    wide = HandAt()
    wide.q[7:] = [0.2, -0.2]
    with B2.guarded(wide, HA, 0, m.st[0], c, solids, {"lowest_mm": [250.0, None, None], "stop": None}):
        assert "out of range" in wide.monitor(False)


def test_a_stop_reported_only_by_the_move_reaches_its_record_and_the_recorder(monkeypatch):
    m, HA, cid = accepted()
    marks = {"phase": None, "w": None, "stop": None}
    monkeypatch.setattr(P1T.AC, "MARKS", marks)
    mv = B2.move_H(HandAt(), HA, lambda *a, **k: {"steps": 5, "stop": "contract: contact", "complete": False, "grasped": True}, m, 0, m.st[0], TGT, cid)
    assert mv["aperture"]["stop"] == marks["stop"] == "contract: contact"


def test_the_guard_also_runs_in_the_still_steps_after_a_placement(monkeypatch):
    import v2_f035_skill as K35
    m, HA, cid = accepted()
    c, solids = HA.ok[HA.key(0, m.st[0], TGT, cid)]
    s, log, n = HandAt(), {"lowest_mm": [250.0, None, None], "stop": None}, []
    s.dest, s.rest_z, s.yaw_goal, s.goal_world_b, s.finger0 = {"xy": [0.0, 0.0], "radius_m": 0.02}, 0.0, 0.0, (np.array([0, 0, 0.86]), None), 0.024
    s.env.cube, s.world_state = types.SimpleNamespace(contact_geoms=[]), lambda: None
    step0 = s.step

    def step(a):
        step0(a)
        n.append(1)
        if len(n) == 3:
            s.at = np.array([0.060, 0.0, 0.83])                          # drifts beside an estimated neighbour while "still"
    s.step = step
    with B2.guarded(s, HA, 0, m.st[0], c, solids, log):
        out, _ = s.run_place(lambda obs, t: (B2.BN and P1T.K.track_action(np.zeros(3), np.zeros(3), -1.0), "release"))
    assert len(n) == 3 < 1 + K35.STABLE_HOLD_STEPS and "contract" in out["stop"] and "run_place" not in vars(s)


# ================================================================== the bench
def test_nothing_runs_without_its_own_go(tmp_path, monkeypatch):
    monkeypatch.setattr(B2, "GO", tmp_path / "go.json")
    monkeypatch.setattr(B2, "OUT", tmp_path / "out")
    assert not B2.go_check()["ok"]
    for f in (B2.launch, lambda: B2.worker(0)):
        with pytest.raises(SystemExit):
            f()
    for f in ("PROTOCOL", "CONTRACT_H", "CONTRACT_A"):
        monkeypatch.setattr(B2, f, tmp_path / f)
        (tmp_path / f).write_text(f)
    good = B2.go_template()
    B2.GO.write_text(json.dumps(good))
    assert B2.go_check()["ok"]
    for k, v in (("experiment", "ATT4-P1"), ("contracts_approved", ["R", "A"]), ("hard_cap_gpu_worker_hours", 0.6), ("workers", 2), ("api_usd", 1), ("contract_H_sha256", "0"), ("sha256", {})):
        B2.GO.write_text(json.dumps({**good, k: v}))
        assert not B2.go_check()["ok"], k


def test_jobs_and_registered_expectations():
    j = B2.jobs()
    assert [x["case"] for x in j] == ["D04", "D08", "D14"] and all(x["key"] and x["list_index"] is not None for x in j) and set(B2.EXPECT) == set(B2.CASES)
    assert j[0]["key"] == B2.CASES["D04"] and j[1]["key"] == B2.CASES["D08"]


def matched(fake):
    return P1T.matched_env(fake)


class StubHA(B2.HeightAware):
    accept = True

    def __init__(self, m, hand=None):
        self.m, self.ok, self.log, self.memo = m, {}, [], {}

    def option(self, i, st, tgt, checked=True):
        cid = f"{i}c0"
        if self.accept:
            self.ok[self.key(i, st[i], tgt, cid)] = (None, [])
            return cid
        return None


class No(StubHA):
    accept, width = False, {}

    def __init__(self, m, sides=(), hand=None):
        super().__init__(m)


class Forgets(StubHA):
    """A check whose memory was spoiled by an imagined scene, as the first version's: it accepts while planning and not when asked again."""
    calls = 0

    def option(self, i, st, tgt, checked=True):
        type(self).calls += 1
        return super().option(i, st, tgt, checked) if type(self).calls <= Forgets.until else f"{i}other"


def test_a_move_is_checked_again_on_the_scene_it_is_made_in(fake_w53, monkeypatch):  # noqa: F811
    E, env = matched(fake_w53)
    monkeypatch.setattr(B2, "HeightAware", Forgets)
    calls, plan0 = [], env.N.G.make_plan

    def make_plan(*a, **k):
        p = plan0(*a, **k)
        Forgets.until = Forgets.calls + 1                                # the loop's own check before the move still passes; the one at dispatch is answered differently
        return p
    monkeypatch.setattr(env.N.G, "make_plan", make_plan)
    monkeypatch.setattr(B2, "move_H", lambda *a, **k: calls.append(1))
    Forgets.until, n = 10 ** 9, len(env.guard.moves)
    x = B2.run_arm(env_phase(env), "HF", 1)
    assert not calls and len(env.guard.moves) == n and x["decision"]["dispatched"][0]["contract"] == "refused" and "checked again" in x["apertures"][0]["refused"]
    assert env.N.G.make_plan is make_plan


def test_the_check_at_dispatch_sees_the_present_neighbours_not_an_imagined_scene():
    m = beside()
    with B2.HeightAware(m) as HA:
        cid = m.option(0, m.st, TGT)
        k = HA.key(0, m.st[0], TGT, cid)
        far = next(f for f in ([m.st[0], m.st[1], (0, 0.3, 0, 0)], [m.st[0], (0.3, 0, 0, 0), m.st[2]]) if m.option(0, f, TGT) == cid)
        assert k not in HA.ok            # an imagined scene the deployed check accepts wipes the memory
        assert m.option(0, m.st, TGT) == cid and [x[4:6] for x in HA.ok[k][1]] == [m.st[1][:2], m.st[2][:2]]    # asking again on the present one restores it


def test_hf_runs_from_the_matched_state_and_records_plan_and_dispatch_apart(fake_w53, monkeypatch):  # noqa: F811
    E, env = matched(fake_w53)
    monkeypatch.setattr(B2, "HeightAware", StubHA)
    monkeypatch.setattr(B2, "move_H", lambda sim, HA, raw, m, i, est, tgt, cid, *a, **k: {**raw(sim, m, i, est, tgt, cid, *a, **k), "aperture": {"contract": "H"}})
    monkeypatch.setattr(B2.BN, "Openings", No)
    runs = B2.extra_arms(env)
    assert not runs["PA"][1]["executed"]
    assert set(runs) == {"HF", "PA"} and set(runs["HF"]) == {1, 2, 3}
    x = runs["HF"][1]
    assert x["start_digest_equal"] and x["executed"] and x["decision"]["plan"] and x["decision"]["dispatched"] and all(d["contract"] == "H" for d in x["decision"]["dispatched"])
    assert len(x["apertures"]) == len(x["moves"]) and "option" not in vars(env.L["refs"]["m"]) and env.S.digest_now() == env.S.hash
    assert [o[1] for o in env.order if o[1] == "HF"] == ["HF"] * 3


def test_hf_without_a_plan_moves_nothing(fake_w53, monkeypatch):  # noqa: F811
    E, env = matched(fake_w53)
    monkeypatch.setattr(B2, "HeightAware", No)
    n = len(env.guard.moves)
    x = B2.run_arm(env_phase(env), "HF", 1)
    assert not x["executed"] and x["moves"] == [] and len(env.guard.moves) == n


def env_phase(env):
    env.guard.phase = "D"
    return env


def test_the_readings_never_claim_that_a_narrow_hand_is_needed():
    run = P1T.run_of
    base = {k: {r: run(1) for r in (1, 2, 3)} for k in B2.BN.COMPARATORS if k != "LK"}
    three = lambda n, **k: {r: run(n, **k) for r in (1, 2, 3)}                                                 # noqa: E731
    a = B2.reading({**base, "HF": three(3), "PA": three(3)}, "D04")
    b = B2.reading({**base, "HF": three(1), "PA": three(3)}, "D04")
    c = B2.reading({**base, "HF": three(3, safety={"monitor_stop": True, "disturbed": False})}, "D04")
    assert a["representation_claim"].startswith("confirmed") and b["representation_claim"].startswith("inconclusive") and c["representation_claim"].startswith("inconclusive")
    assert {x["partial_opening_physically_needed"] for x in (a, b, c)} == {"untested"}
    assert B2.reading({**base, "HF": three(1, executed=False)}, "D14")["representation_claim"] == "control as expected"


def test_an_unwatched_step_or_an_unseen_violation_stops_the_run():
    j, ok = {"key": "k"}, {"complete": True, "unseen": 0, "violations": []}
    row = {"key": "k", "branches": {"refusal": {"runs": {"C0": {1: P1T.run_of(0)}}}}}
    assert B2.stop_reason(j, [row], [ok]) is None
    for bad in (None, [], [{**ok, "complete": False}], [{**ok, "unseen": 1}], [{**ok, "violations": [{"continued": True}]}]):
        assert "watched" in B2.stop_reason(j, [row], bad)
    assert "replay" in B2.stop_reason(j, [{**row, "traces": [{"gates": {"source_replay": {"ok": False}}}]}], [ok])
    lost = {"key": "k", "branches": {"refusal": {"runs": {"HF": {1: P1T.run_of(0, s=(True, False, False))}}}}}
    assert "lost a goal" in B2.stop_reason(j, [lost], [ok])


def test_the_launcher(monkeypatch, tmp_path):
    monkeypatch.setattr(B2, "OUT", tmp_path)
    monkeypatch.setattr(B2, "go_check", lambda worker=False: {"ok": True, "cap_h": 0.5, "go_sha256": "g"})
    monkeypatch.setattr(B2, "preflight", lambda: {"ok": True})
    monkeypatch.setattr(B2, "stop_reason", lambda j, rows, rep: None)
    seen, held = [], B2.BN.OUT

    def spawn(job, log, left):
        seen.append(job)
        return types.SimpleNamespace(wait=lambda timeout=None: 0 if job < 1 else 3)
    r = B2.launch(spawn=spawn, host=lambda: [])
    assert seen == [0, 1] and "worker ended with 3" in r["end"] and r["finished"] and B2.BN.OUT == held


# ================================================================== the common gap record
def test_the_gap_record_never_turns_a_failed_search_into_a_missing_skill():
    import gap_record as G
    ev = lambda gap, **k: G.evidence("X", gap, "c", "i", "s", **k)                                             # noqa: E731
    fail = [ev(g, restored=0, repeats=3, coverage="bounded search", exhaustive=False) for g in G.CHEAPER]
    v = G.verdicts(fail)
    assert all(x["verdict"] == "inconclusive" for x in v.values() if x["evidence"]) and v["physical_primitive"]["verdict"] == "untested" and not G.may_acquire(fail)["ok"]
    works = ev("physical_primitive", restored=3, repeats=3, coverage="scripted narrow grasp")
    assert not G.may_acquire(fail + [works])["ok"]                       # the cheaper causes are not refuted, only not found
    ruled = [ev(g, restored=0, repeats=3, coverage="complete", exhaustive=True) for g in G.CHEAPER]
    assert G.may_acquire(ruled + [works])["ok"] and not G.may_acquire(ruled)["ok"]
    a = G.may_acquire(fail + [works], accepted=G.CHEAPER)                 # only a person can accept open causes, and the record says so
    assert a["ok"] and a["open"] and a["accepted_by_a_person"]
    assert not G.may_acquire(fail + [works, ev("internal_model", restored=3, repeats=3)], accepted=G.CHEAPER)["ok"]
    two = [ev("internal_model", restored=3, repeats=3), ev("information", restored=3, repeats=3)]
    assert [k for k, x in G.verdicts(two).items() if x["verdict"] == "confirmed"] == ["information", "internal_model"]     # several causes may stand
    assert G.verdicts([ev("internal_model", restored=2, repeats=3)])["internal_model"]["verdict"] == "inconclusive"
    assert G.verdicts([ev("internal_model", restored=3, repeats=3, matched=False)])["internal_model"]["verdict"] == "inconclusive"
    with pytest.raises(ValueError):
        ev("internal_model", restored=0, repeats=3, exhaustive=True)     # a refutation must say what was covered


def test_the_archived_records_are_reproducible():
    import gap_record as G
    d = json.loads((ATT4 / "gap/gap_records.json").read_text())
    assert d == json.loads(json.dumps(G.archived())) and not any(c["may_acquire"]["ok"] for c in d["cases"].values())
    assert d["cases"]["D04"]["verdicts"]["internal_model"]["verdict"] == "inconclusive" and d["cases"]["D03"]["verdicts"]["recovery_access"]["verdict"] == "confirmed"
