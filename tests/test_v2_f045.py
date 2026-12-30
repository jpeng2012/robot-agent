"""V2-F045: two-object task construction and planning conditions on the RoboCasa counter (no simulator)."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("robosuite")

import v2_f028_skill as K  # noqa: E402
import v2_f035_skill as K35  # noqa: E402
import v2_f045_worker as Wk  # noqa: E402


class FakeSim:
    """Object poses and chain margins for plan_two."""

    def __init__(self, pos, margins):
        self.pos, self.margins, self.active = pos, margins, None

    def pose_of(self, o):
        return np.array([*self.pos[o], 0.82]), np.eye(3)

    def set_active(self, o, grasp):
        self.active = o

    def grasp_goal(self, f):
        return ("g", f)

    def chain(self, steps):
        return {"min_joint_margin_rad": self.margins[self.active]["grasp"][steps[0][1][1]]}

    def plan_face(self, f, dest, yaw_goal):
        return {"min_joint_margin_rad": self.margins[self.active]["chain"][f]}


def _task(q_at_p_dest=True):
    t = {"objects": {"P": "ice_cube_m", "Q": "ice_cube_l"}}
    goals = {"P": {"dest": {"xy": [0.10, 0.10]}, "yaw_goal": 0.0, "grasp": {"face": 0}}, "Q": {"dest": {"xy": [0.00, -0.15]}, "yaw_goal": 0.0, "grasp": {"face": 1}}}
    pos = {"ice_cube_m": [-0.05, -0.05], "ice_cube_l": [0.11, 0.10] if q_at_p_dest else [0.10, -0.05]}
    ok = {"grasp": {0: 0.3, 1: 0.3}, "chain": {0: 0.3, 1: 0.3}}
    return t, goals, FakeSim(pos, {"ice_cube_m": ok, "ice_cube_l": ok})


def test_task_layouts_have_the_dependency_they_claim():
    for seed in range(400100, 400140):
        for kind in ("dependency", "free"):
            t = Wk.task_for(seed, "ice_cube_m", kind)
            if t is None:
                continue
            pd, ps, qs, qd = (np.asarray(v) for v in (t["scene"]["destination"]["xy"], t["scene"]["cube_xy"], t["Q"]["xy"], t["Q"]["destination"]["xy"]))
            assert np.linalg.norm(qs - ps) >= Wk.START_CLEAR_M and np.linalg.norm(qd - pd) >= 0.10 and np.linalg.norm(qd - qs) >= K35.MIN_TRANSPORT_M
            assert (np.linalg.norm(qs - pd) <= 0.03 + 1e-9) if kind == "dependency" else (np.linalg.norm(qs - pd) >= 0.10)
            assert K.CUBE_X[0] <= qs[0] <= K.CUBE_X[1] and K.CUBE_Y[0] <= qs[1] <= K.CUBE_Y[1] and t["objects"]["Q"] != t["objects"]["P"]
    assert Wk.task_for(400100, "ice_cube_m", "dependency") == Wk.task_for(400100, "ice_cube_m", "dependency")


def test_only_the_transition_aware_planner_moves_the_blocker_first():
    t, goals, sim = _task(True)
    assert Wk.plan_two(sim, t, goals, "fixed")["order"] == ["P", "Q"]
    assert Wk.plan_two(sim, t, goals, "local")["order"] == ["P", "Q"]
    p = Wk.plan_two(sim, t, goals, "transition")
    assert p["action"] == "SELECT" and p["order"] == ["Q", "P"] and p["faces"] == {"Q": 1, "P": 0}
    t, goals, sim = _task(False)                                         # counterfactual: nothing on P's destination
    assert Wk.plan_two(sim, t, goals, "transition")["order"] == ["P", "Q"]


def test_grasp_face_follows_the_downstream_chain_margin_and_abstention_is_explicit():
    t, goals, sim = _task(False)
    sim.margins["ice_cube_m"] = {"grasp": {0: 0.3, 1: 0.3}, "chain": {0: 0.02, 1: 0.3}}     # the default face cannot reach the placement
    assert Wk.plan_two(sim, t, goals, "local")["faces"]["P"] == 0
    assert Wk.plan_two(sim, t, goals, "transition")["faces"]["P"] == 1
    sim.margins["ice_cube_m"]["chain"] = {0: 0.02, 1: 0.02}
    p = Wk.plan_two(sim, t, goals, "transition")
    assert p["action"] == "ABSTAIN" and p["order"] is None
    assert Wk.plan_two(sim, t, goals, "fixed")["action"] == "SELECT"


def test_replan_covers_only_the_objects_still_to_move():
    t, goals, sim = _task(False)
    p = Wk.plan_two(sim, t, goals, "transition", ("Q",))
    assert p["order"] == ["Q"] and set(p["faces"]) == {"Q"} and Wk.MAX_RETRIES == 1
