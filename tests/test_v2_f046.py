"""V2-F046: three-object task layouts and the order-and-grasp planner (no simulator)."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("robosuite")

import v2_f028_skill as K  # noqa: E402
import v2_f046_worker as M  # noqa: E402

OBJS = ["cookie_dough", "ice_cube_m", "ice_cube_l"]


class FakeSim:
    """Positions, radii and candidates for the planner. Each object has two candidates: closing axis along x, then along y."""
    close_hand = np.array([1.0, 0.0, 0.0])

    def __init__(self, pos, bad=()):
        self.pos, self.bad, self.active, self.dest = dict(pos), set(bad), None, None

    def pose_of(self, o):
        return np.array([*self.pos[o], 0.82]), np.eye(3)

    def radius(self, o):
        return 0.02

    def activate(self, o):
        self.active = o

    def set_destination(self, dest, yaw_goal):
        self.dest = dest

    def cands(self, o=None, expanded=False):
        return [{"id": "ax_x"}, {"id": "ax_y"}]

    def cand_goal(self, c):
        return np.zeros(3), (np.eye(3) if c["id"] == "ax_x" else K.rz(np.pi / 2))

    def chain_margin(self, c, dest=None, yaw_goal=None):
        return -1.0 if (self.active, c["id"]) in self.bad else 0.3


def _plan(start, dest, cond, bad=()):
    sim = FakeSim({o: s for o, s in zip(OBJS, start)}, bad)
    goals = [{"dest": {"xy": d}, "yaw_goal": 0.0} for d in dest]
    return M.Planner(sim, {"objects": OBJS}, goals).plan(cond, [0, 1, 2])


FAR = [[-0.05, -0.15], [0.10, 0.0], [-0.05, 0.15]]


def test_layouts_have_the_structure_of_their_kind():
    for kind in M.KINDS:
        got = 0
        for seed in range(420300, 420330):
            t = M.task3(seed, OBJS, kind)
            if t is None:
                continue
            got += 1
            s, d = [np.asarray(x) for x in t["start"]], [np.asarray(x["xy"]) for x in t["dest"]]
            assert all(np.linalg.norm(s[i] - s[j]) >= 0.10 and np.linalg.norm(d[i] - d[j]) >= 0.10 for i in range(3) for j in range(i))
            if kind in ("blocker", "chain"):
                assert np.linalg.norm(d[0] - s[1]) <= 0.03 + 1e-9
            if kind == "chain":
                assert np.linalg.norm(d[1] - s[2]) <= 0.03 + 1e-9
            if kind == "independent":
                assert all(np.linalg.norm(d[i] - s[j]) >= 0.10 for i in range(3) for j in range(3) if i != j)
            if kind == "near":
                assert 0.055 - 1e-9 <= min(np.linalg.norm(d[0] - s[1]), np.linalg.norm(d[0] - s[2])) <= 0.08 + 1e-9
            assert t == M.task3(seed, OBJS, kind)
        assert got >= 5, kind


def test_independent_tasks_keep_the_given_order_under_every_condition():
    dest = [[0.10, -0.15], [-0.05, 0.0], [0.10, 0.15]]
    for cond in ("fixed", "blocker_rule", "transition"):
        assert _plan(FAR, dest, cond)["order"] == [0, 1, 2]
    assert _plan(FAR, dest, "local")["order"] == [0]


def test_chain_of_blockers_is_ordered_without_a_named_rule():
    dest = [FAR[1], FAR[2], [0.10, -0.15]]                               # 0 -> where 1 stands, 1 -> where 2 stands
    assert _plan(FAR, dest, "fixed")["order"] == [0, 1, 2]
    assert _plan(FAR, dest, "local")["order"] == [0]                     # the grasp is fine: the placement is not examined
    assert _plan(FAR, dest, "blocker_rule")["order"] == [2, 1, 0]
    p = _plan(FAR, dest, "transition")
    assert p["action"] == "SELECT" and p["order"] == [2, 1, 0]


def test_closing_axis_is_chosen_to_clear_a_neighbour_which_the_blocker_rule_cannot_do():
    start = [[-0.05, -0.15], [0.10, 0.0], [-0.05, 0.15]]
    dest = [[0.10 - 0.065, 0.0], [-0.05, 0.0], [0.10, 0.15]]             # object 0 goes 6.5 cm beside object 1, along x
    assert _plan(start, dest, "blocker_rule")["order"][0] == 1           # the rule sees an occupied destination and reorders ...
    p = _plan(start, dest, "transition")
    assert p["order"] == [0, 1, 2] and p["cands"][0] == "ax_y"           # ... the planner keeps the order and turns the hand
    q = _plan(start, dest, "transition", bad={("cookie_dough", "ax_y")})  # that grasp cannot reach the placement: move the neighbour first
    assert q["action"] == "SELECT" and q["order"][0] != 0 or q["action"] == "ABSTAIN"


def test_abstains_when_no_order_passes_and_stays_bounded():
    dest = [FAR[1], FAR[0], [0.10, 0.15]]                                # 0 and 1 want each other's places: no buffer is used
    p = _plan(FAR, dest, "transition")
    assert p["action"] == "ABSTAIN" and p["orders_examined"] <= 6
    assert _plan(FAR, dest, "fixed")["action"] == "SELECT"
    assert M.MAX_RETRIES == 1 and M.OFFICIAL_HORIZON == 750
