"""V2-F047: task layouts, the buffer-aware rule and the multi-step planner (no simulator)."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("robosuite")

import v2_f047_worker as F  # noqa: E402

B, Wk = F.B, F.Wk
B.OBJECTS["f047:test"] = {"shape": "cylinder", "radius": 0.02, "half_h": 0.02, "split": "f047"}
CANDS = B.candidates("f047:test", 0)
del B.OBJECTS["f047:test"]                                              # F039's object table is left as it was
FAR = [[-0.04, -0.15], [0.10, 0.0], [-0.04, 0.15]]


class FakeSim:
    """Poses, radii and F039 candidates of a 4 cm cylinder; the kinematic check passes unless `bad(hand position)`."""
    R_down, closing_angle = np.asarray(Wk.TRAIN_R_DOWN), Wk.TRAIN_CLOSING_ANGLE

    def __init__(self, pos, bad=None):
        self.pos, self.bad = [list(p) for p in pos], bad or (lambda p: False)
        self.close_hand = self.R_down.T @ np.array([np.cos(self.closing_angle), np.sin(self.closing_angle), 0.0])

    def pose_of(self, o):
        return np.array([*self.pos[F.OBJECTS.index(o)], 0.82]), np.eye(3)

    def radius(self, o):
        return 0.02

    def cands(self, o=None, expanded=False):
        return CANDS

    def ik_chain(self, waypoints, q0=None, **kw):
        return {"converged": True, "min_joint_margin_rad": -1.0 if any(self.bad(p) for p, _ in waypoints) else 0.3, "q_end": np.zeros(7)}


def _model(start, dest, bad=None, area=None, stay=()):
    t = {"objects": F.OBJECTS, **({"area": area} if area else {})}
    goals = [{"dest": {"xy": start[i] if i in stay else dest[i]}, "yaw_goal": 0.0} for i in range(3)]
    m = F.Model(FakeSim(start, bad), t, goals)
    return m, m.observe()


def _replay(m, st, plan):
    for s in plan["steps"]:
        assert m.option(s["object"], st, s["target"]) is not None
        st = m.apply(st, s["object"], s["target"])
    assert not m.unsat(st)


def test_layouts_have_the_structure_of_their_kind():
    for kind in F.KINDS:
        got = 0
        for seed in range(440300, 440320):
            t = F.task(seed, kind)
            if t is None:
                continue
            got += 1
            s, d = [np.asarray(x) for x in t["start"]], [np.asarray(x["xy"]) for x in t["dest"]]
            on = lambda i, j: np.linalg.norm(d[i] - s[j]) <= 0.03 + 1e-9     # noqa: E731
            assert all(F.BOX[0][0] <= p[0] <= F.BOX[0][1] and F.BOX[1][0] <= p[1] <= F.BOX[1][1] for p in s + d)
            if kind in ("swap", "crowded", "no_area"):
                assert on(0, 1) and on(1, 0)
            if kind == "cycle":
                assert on(0, 1) and on(1, 2) and on(2, 0)
            if kind == "overlap":
                assert np.linalg.norm(d[0] - d[1]) <= 0.03 + 1e-9
            if kind == "stay_conflict":
                assert on(0, 2) and t["stay"][2] and np.allclose(d[2], s[2])
            if kind == "no_area":
                assert "area" in t and t["stay"][2]
            assert t == F.task(seed, kind)
        assert got >= 10, kind


def test_a_swap_needs_one_temporary_placement_and_only_the_buffer_conditions_use_one():
    m, st = _model(FAR, [FAR[1], FAR[0], None], stay=(2,))
    assert [s["buffer"] for s in F.make_plan(m, "fixed", st)["steps"]] == [False, False]
    assert [s["object"] for s in F.make_plan(m, "blocker_rule", st)["steps"]] == [1, 0]
    for cond in ("buffer_rule", "multistep"):
        p = F.make_plan(m, cond, st)
        assert p["action"] == "SELECT" and [(s["object"], s["buffer"]) for s in p["steps"]] == [(0, True), (1, False), (0, False)]
        _replay(m, st, p)
    b = F.make_plan(m, "buffer_rule", st)["steps"][0]["target"]
    assert all(np.hypot(b[0] - g[0], b[1] - g[1]) >= F.M.OCCUPIED_M for g in m.goal[:2])


def test_a_three_cycle_takes_four_moves_and_is_refused_when_the_horizon_allows_three():
    m, st = _model(FAR, [FAR[1], FAR[2], FAR[0]])
    p = F.make_plan(m, "multistep", st)
    assert p["action"] == "SELECT" and len(p["steps"]) == 4 and sum(s["buffer"] for s in p["steps"]) == 1
    _replay(m, st, p)
    assert F.make_plan(m, "multistep", st, 3)["action"] == "ABSTAIN" and F.make_plan(m, "buffer_rule", st, 3)["action"] == "ABSTAIN"
    assert F.MAX_MOVES == 4 and F.MAX_MOVES * F.PRED_STEPS_PER_MOVE <= F.OFFICIAL_HORIZON < (F.MAX_MOVES + 1) * F.PRED_STEPS_PER_MOVE


def test_dependencies_without_a_cycle_are_ordered_with_no_temporary_placement():
    m, st = _model(FAR, [FAR[1], FAR[2], [0.10, -0.15]])                 # 0 -> where 1 stands, 1 -> where 2 stands
    for cond in ("blocker_rule", "buffer_rule", "multistep"):
        p = F.make_plan(m, cond, st)
        assert [(s["object"], s["buffer"]) for s in p["steps"]] == [(2, False), (1, False), (0, False)], cond


def test_infeasible_tasks_are_refused_before_any_move():
    m, st = _model(FAR, [[0.10, -0.15], [0.10, -0.14], [0.03, 0.05]])    # two goals on top of each other
    p = F.make_plan(m, "multistep", st)
    assert p["action"] == "ABSTAIN" and "goal configuration" in p["reason"] and F.make_plan(m, "buffer_rule", st)["action"] == "ABSTAIN"
    m, st = _model(FAR, [FAR[2], [0.03, 0.0], None], stay=(2,))          # a goal on an object that has to stay
    assert F.make_plan(m, "multistep", st)["action"] == "ABSTAIN" and F.make_plan(m, "buffer_rule", st)["action"] == "ABSTAIN"
    m, st = _model(FAR, [FAR[1], FAR[0], None], stay=(2,), area=[[-0.06, -0.02], [-0.17, -0.13]])     # a swap with nowhere to put anything down
    assert not m.buffers or all(abs(b[1] + 0.15) < 0.03 for b in m.buffers)
    assert F.make_plan(m, "multistep", st)["action"] == "ABSTAIN" and F.make_plan(m, "buffer_rule", st)["action"] == "ABSTAIN"
    assert F.make_plan(m, "fixed", st)["action"] == "SELECT"             # the unchecked conditions go ahead (and are stopped by the monitor)


def test_search_finds_another_placement_when_the_rules_first_choice_has_no_continuation():
    m, st = _model(FAR, [FAR[1], FAR[0], None], stay=(2,))
    b = np.asarray(F.make_plan(m, "buffer_rule", st)["steps"][0]["target"][:2])
    dest0 = np.asarray(FAR[1])

    real = m.margin

    def margin(i, src, tgt, c):                                         # object 0 cannot be carried from the rule's placement to its goal
        return -1.0 if i == 0 and np.linalg.norm(np.asarray(src[:2]) - b) < 1e-6 and np.linalg.norm(np.asarray(tgt[:2]) - dest0) < 0.031 else real(i, src, tgt, c)
    m.margin = margin
    assert F.make_plan(m, "buffer_rule", st)["action"] == "ABSTAIN"
    p = F.make_plan(m, "multistep", st)
    assert p["action"] == "SELECT" and sum(s["buffer"] for s in p["steps"]) == 1
    assert np.linalg.norm(np.asarray(next(s["target"][:2] for s in p["steps"] if s["buffer"])) - b) > 0.01 or p["steps"][0]["object"] != 0
    _replay(m, st, p)


def test_planning_is_bounded():
    m, st = _model(FAR, [FAR[1], FAR[0], None], stay=(2,))
    m.margin = lambda *a: -1.0                                           # nothing is reachable: the search has to end by itself
    p = F.make_plan(m, "multistep", st)
    assert p["action"] == "ABSTAIN" and p["nodes"] <= F.MAX_NODES + 1 and p["planning_s"] < F.MAX_PLAN_S
    assert F.MAX_RETRIES == 1 and F.OFFICIAL_HORIZON == 750 and F.signature(p) == ("ABSTAIN", ())
