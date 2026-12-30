"""V2-F048: the observer boundary, execution-aware planning and the survival score (no simulator)."""
import types

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("robosuite")

import v2_f048_worker as G  # noqa: E402

F, B, Wk = G.F, G.F.B, G.F.Wk
B.OBJECTS["f048:test"] = {"shape": "cylinder", "radius": 0.02, "half_h": 0.02, "split": "f048"}
CANDS = B.candidates("f048:test", 0)
del B.OBJECTS["f048:test"]                                              # F039's object table is left as it was
FAR = [[-0.04, -0.15], [0.10, 0.0], [-0.04, 0.15]]
ZERO = {"bound_xy_m": 0.0, "samples": [[0.0, 0.0, 0.0]]}


class FakeSim:
    R_down, closing_angle = np.asarray(Wk.TRAIN_R_DOWN), Wk.TRAIN_CLOSING_ANGLE

    def __init__(self, pos, yaw=(0.0, 0.0, 0.0)):
        self.pos, self.yaw = [list(p) for p in pos], list(yaw)
        self.close_hand = self.R_down.T @ np.array([np.cos(self.closing_angle), np.sin(self.closing_angle), 0.0])
        self.half = {o: np.array([0.02, 0.02, 0.02]) for o in G.OBJECTS}
        self.env = types.SimpleNamespace(sim=types.SimpleNamespace(data=types.SimpleNamespace(time=0.0)))

    def true_pose(self, o):
        j = G.OBJECTS.index(o)
        return np.array([*self.pos[j], 0.82]), G.K.rz(self.yaw[j])

    def key(self, o):
        return "f046:" + o

    def radius(self, o):
        return 0.02

    def cands(self, o=None, expanded=False):
        return CANDS

    def ik_chain(self, waypoints, q0=None, **kw):
        return {"converged": True, "min_joint_margin_rad": 0.3, "q_end": np.zeros(7)}


@pytest.fixture
def table(monkeypatch):
    for o in G.OBJECTS:
        monkeypatch.setitem(B.OBJECTS, "f046:" + o, {"shape": "cylinder" if o == "cookie_dough" else "box", "radius": 0.02, "half_h": 0.02, "half": [0.02, 0.02, 0.02], "split": "f046"})


def _task(start, dest, stay=(), yaw=(0.0, 0.0, 0.0), seed=7):
    return {"seed": seed, "objects": G.OBJECTS, "yaw": list(yaw), "dest": [{"xy": start[i] if i in stay else dest[i], "yaw": 0.0, "radius_m": 0.02} for i in range(3)]}


def _model(start, dest, level="L0", truth=None, **kw):
    t = _task(start, dest, **kw)
    sim = FakeSim(start if truth is None else truth)
    m = G.UModel(sim, t, G.Observer(sim, t, level))
    return m, sim


SWAP = [FAR[1], FAR[0], None]


def test_exact_level_observes_the_truth_and_noise_scales_with_the_level(table):
    m, sim = _model(FAR, SWAP, stay=(2,))
    assert np.allclose([s[:3] for s in m.observe()], [[*p, 0.0] for p in FAR])
    errs = {}
    for level in ("L1", "L2", "L3"):
        m, _ = _model(FAR, SWAP, stay=(2,), level=level)
        errs[level] = np.array([s[:2] for s in m.observe()]) - np.array(FAR)
        assert np.abs(errs[level]).max() <= G.F40.TRUNC * G.LEVELS[level][0] + 1e-12 and np.abs(errs[level]).max() > 0
    assert np.allclose(errs["L2"], errs["L1"] * 2.5) and np.allclose(errs["L3"], errs["L1"] * 5)     # one noise stream, scaled
    assert G.LEVELS["L2"] == (0.005, np.radians(5.0))


def test_a_square_box_is_reported_up_to_a_quarter_turn_and_resolved_by_its_goal(table):
    t = _task(FAR, SWAP, stay=(2,), yaw=(0.3, 0.3 + np.pi / 2, -0.2))    # the true yaw of box 1 is a quarter turn away from its recorded one
    sim = FakeSim(FAR, yaw=(0.3, 0.3 + np.pi / 2, -0.2 + np.pi))
    t["yaw"] = [0.3, 0.3, -0.2]
    st = G.Observer(sim, t, "L0")()
    assert np.isclose(st[1][2], 0.3) and np.isclose(st[2][2], -0.2)      # boxes: the branch nearest the goal yaw
    assert np.isclose(st[0][2], 0.3)                                     # the cylinder's yaw is passed through


def test_planning_reads_only_the_observation(table):
    """Leak check: with the observation held fixed the plan does not change when the true scene does; when the
    observation changes, it does (negative control)."""
    t = _task(FAR, SWAP, stay=(2,))

    class Fixed:
        sigma, rest_z, goal_yaw = (0.0, 0.0), [0.82] * 3, [0.0] * 3

        def __init__(self, poses):
            self.poses = poses

        def __call__(self):
            return tuple((*p, 0.0) for p in self.poses)
    plans = []
    for truth in (FAR, [[0.05, 0.05], [-0.02, -0.1], [0.1, 0.17]]):
        m = G.UModel(FakeSim(truth), t, Fixed(FAR))
        plans.append(F.signature(G.make_plan(m, "empirical", m.observe(), cal=ZERO)))
    assert plans[0] == plans[1] and plans[0][0] == "SELECT"
    m = G.UModel(FakeSim(FAR), t, Fixed([FAR[0], FAR[1], [0.03, -0.10]]))
    assert F.signature(G.make_plan(m, "empirical", m.observe(), cal=ZERO)) != plans[0]


def test_tolerance_widens_clearances_only_for_placed_objects(table):
    m, _ = _model(FAR, SWAP, stay=(2,))
    st = m.observe()
    u = np.array([1.0, 0.0])
    near = (FAR[2][0] + 0.11, FAR[2][1], 0.0)                            # 11 cm from object 2 along the closing axis: clear by the hand model
    assert m.clear(0, near, u, st)
    m.margin_m = 0.05
    assert m.clear(0, near, u, st)                                       # object 2 is observed, not placed: no widening
    placed = m.apply(st, 2, (*FAR[2], 0.0))
    assert not m.clear(0, near, u, placed)                               # the same object as a planned placement: widened
    m, _ = _model(FAR, SWAP, stay=(2,))
    assert G.make_plan(m, "tolerance", m.observe(), cal={"bound_xy_m": 0.0, "samples": [[0, 0, 0]]})["action"] == "SELECT"
    assert G.make_plan(m, "tolerance", m.observe(), cal={"bound_xy_m": 0.5, "samples": [[0, 0, 0]]})["action"] == "ABSTAIN"     # an absurd bound: nothing fits


def test_survival_is_one_without_error_and_falls_when_a_placement_error_breaks_a_later_move(table):
    m, _ = _model(FAR, SWAP, stay=(2,))
    st = m.observe()
    p = G.make_plan(m, "nominal", st)
    assert p["action"] == "SELECT" and G.survival(m, st, p["steps"], ZERO) == 1.0
    big = {"bound_xy_m": 0.0, "samples": [[0.0, 0.12, 0.0]]}             # every placement lands 12 cm off: the goal of the other object is covered
    assert G.survival(m, st, p["steps"], big) < 1.0


def test_empirical_never_abstains_where_nominal_plans_and_keeps_the_nominal_plan_on_a_tie(table):
    m, _ = _model(FAR, SWAP, stay=(2,))
    st = m.observe()
    nom, emp = G.make_plan(m, "nominal", st), G.make_plan(m, "empirical", st, cal=ZERO)
    assert emp["action"] == "SELECT" and emp["chosen"] == 0 and F.signature(emp) == F.signature(nom)
    assert len(emp["scores"]) <= G.K_PLANS and emp["sequences"] >= 2
    m, _ = _model(FAR, [[0.10, -0.15], [0.10, -0.14], [0.03, 0.05]])     # an infeasible task: both abstain
    assert G.make_plan(m, "nominal", m.observe())["action"] == "ABSTAIN" and G.make_plan(m, "empirical", m.observe(), cal=ZERO)["action"] == "ABSTAIN"


def test_empirical_prefers_the_sequence_that_survives_the_measured_errors(table):
    m, _ = _model(FAR, SWAP, stay=(2,))
    st = m.observe()
    plans, _ = G.enumerate_plans(m, st, G.MAX_MOVES, G.K_PLANS)
    first = np.asarray(next(s["target"][:2] for s in plans[0] if s["buffer"]))
    real = m.option

    def option(i, st2, tgt):                                            # object 0 cannot be picked up again if it came to rest off its first-choice placement
        if i == 0 and np.linalg.norm(np.asarray(st2[0][:2]) - first) < 0.02 and np.linalg.norm(np.asarray(st2[0][:2]) - first) > 1e-6:
            return None
        return real(i, st2, tgt)
    m.option = option
    cal = {"bound_xy_m": 0.0, "samples": [[0.004, 0.0, 0.0]]}
    p = G.make_plan(m, "empirical", st, cal=cal)
    assert p["scores"][0] == 0.0 and p["chosen"] != 0 and p["scores"][p["chosen"]] == 1.0
    assert F.signature(G.make_plan(m, "nominal", st))[1][0][1] == tuple(np.round([*first, 0.0], 4))     # the nominal planner keeps the first choice


def test_budgets_are_those_of_f047():
    assert (G.MAX_MOVES, G.MAX_RETRIES, G.OFFICIAL_HORIZON) == (4, 1, 750) and G.METHODS[0] == "nominal" and G.SCORE_BUDGET_S < F.MAX_PLAN_S
