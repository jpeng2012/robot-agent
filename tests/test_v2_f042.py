"""V2-F042: push skill geometry and expert, skill contracts, and the bounded three-skill planner (no simulator)."""
import pytest

np = pytest.importorskip("numpy")

import v2_f028_skill as K  # noqa: E402
import v2_f042_bench as P  # noqa: E402

R_DOWN = K.rotvec_to_mat(np.array([np.pi, 0.0, 0.0]))


class FakeWorld:
    """grasps: {push id or None: [(id, local, next_ok, score)]}; pushes: [(id, local)]."""

    def __init__(self, grasps, pushes):
        self.g, self.p, self.calls = grasps, pushes, []

    def grasp_options(self, push):
        key = None if push is None else push["id"]
        self.calls.append(key)
        return [{"id": i, "local": lo, "next_ok": ok, "score": s, "default": n == 0} for n, (i, lo, ok, s) in enumerate(self.g[key])]

    def push_options(self):
        return [{"id": i, "local": lo} for i, lo in self.p]


def test_push_goal_geometry():
    g = P.push_goal([0.1, 0.05, 0.83], 0.3, 1, 0.07, 0.8, R_DOWN, 0.0)
    d = P.push_dir(0.3, 1)
    assert np.allclose(g["target"][:2], np.array([0.1, 0.05]) + 0.07 * d[:2])
    assert np.isclose((g["end"] - g["start"])[:2] @ d[:2], 0.07 + P.STANDOFF_M - P.CONTACT_M)
    closing = (g["hand_R"] @ R_DOWN.T)[:2, 0]                            # the reference closing axis (x) turned with the hand
    assert abs(closing @ d[:2]) < 1e-9                                   # the closed fingers face the push direction
    assert np.isclose(g["start"][2], 0.8 + P.PUSH_HEIGHT_M) and len(g["waypoints"]) == 4


def _goal(hand, block, target, z=0.83):
    g = np.zeros(K.GOAL_DIM)
    end = np.array([target[0], target[1], z]) - (P.BLOCK_HALF_M + P.CONTACT_M) * np.array([1.0, 0.0, 0.0])
    g[0], g[1:4] = 1.0, end - hand
    g[7], g[8:11] = 1.0, np.array([block[0], block[1], z]) - hand
    g[11], g[12:15] = 1.0, np.array([target[0], target[1], z]) - hand
    return g


def test_push_expert_phases_are_a_function_of_the_observation():
    d, closed = np.array([1.0, 0.0, 0.0]), np.zeros(2)
    block, target = (0.10, 0.0), (0.17, 0.0)
    lab = lambda hand, b=block: P.push_action(_goal(np.asarray(hand, float), b, target), d, closed)[1]     # noqa: E731
    assert lab([0.0, 0.1, 0.95]) == "transit"
    assert lab([0.0, 0.1, 0.87]) == "rise"
    assert lab([0.10 - P.BLOCK_HALF_M - P.STANDOFF_M, 0.0, 0.90]) == "descend"
    assert lab([0.10 - P.BLOCK_HALF_M - P.CONTACT_M, 0.0, 0.832]) == "push"
    a, _ = P.push_action(_goal(np.array([0.06, 0.0, 0.832]), block, target), d, closed)
    assert a[0] > 0 and a[6] > 0                                         # forward, gripper commanded closed
    at = (0.17, 0.0)
    assert lab([0.17 - P.BLOCK_HALF_M - P.CONTACT_M, 0.0, 0.831], at) == "backoff"
    a, l = P.push_action(_goal(np.array([0.17 - P.BLOCK_HALF_M - 0.03, 0.0, 0.86]), at, target), d, closed)
    assert l == "retreat" and a[2] > 0 and a[6] < 0


def test_push_outcome_classes():
    base = {"stop": None, "done": True, "final_err_m": 0.004, "yaw_change_rad": 0.01, "block_upright": True, "object_move_m": 0.0, "post_move_m": 0.0, "moved_m": 0.066, "dist_m": 0.07}
    assert P.push_outcome(base)["success"]
    assert P.push_outcome({**base, "final_err_m": 0.03})["failure_class"] == P.FAILURES_C[1]
    assert P.push_outcome({**base, "final_err_m": 0.06, "moved_m": 0.01})["failure_class"] == P.FAILURES_C[0]
    assert P.push_outcome({**base, "yaw_change_rad": 0.5})["failure_class"] == P.FAILURES_C[2]
    assert P.push_outcome({**base, "object_move_m": 0.02})["failure_class"] == P.FAILURES_C[3]
    assert P.push_outcome({**base, "done": False})["failure_class"] == P.FAILURES_C[4]
    assert P.push_outcome({**base, "stop": "joint margin (joint 7)"})["reason"].startswith("monitor")


def test_push_candidates_respect_the_object_and_the_table():
    cs = P.push_candidates([0.10, 0.0], 0.0, np.array([0.10, 0.16]))
    assert len(cs) == 8 and len({c["id"] for c in cs}) == 8
    assert not next(c for c in cs if c["id"] == "push_k1_d070")["local_geometry"]        # toward the object: ends closer than the minimum distance
    assert next(c for c in cs if c["id"] == "push_k3_d070")["local_geometry"]
    assert not any(c["local_geometry"] for c in P.push_candidates([0.32, 0.0], 0.0, np.array([0.0, 0.3])) if c["k"] == 0)   # off the table


def test_contracts_cover_the_three_skills():
    assert set(P.CONTRACTS) == {"reach_to_grasp", "transport_and_place", P.PUSH}
    for c in P.CONTRACTS.values():
        assert c.goal_schema and c.preconditions and c.expected_effects and c.termination and c.failure_conditions and c.safety and c.max_steps > 0
    assert P.CONTRACTS[P.PUSH].checkpoint != P.CONTRACTS["reach_to_grasp"].checkpoint == P.CONTRACTS["transport_and_place"].checkpoint
    assert K.SKILLS.index(P.PUSH_ONEHOT) not in (K.SKILLS.index("reach_to_grasp"), K.SKILLS.index("place"))
    for seq in P.SEQUENCES:                                               # each skill's effects supply the next one's holding precondition
        for a, b in zip(seq, seq[1:]):
            need = "object_held" if b == "transport_and_place" else "hand_empty"
            assert need in P.CONTRACTS[b].preconditions and any(e.startswith(need) for e in P.CONTRACTS[a].expected_effects)


def test_two_skills_when_the_placement_check_passes():
    w = FakeWorld({None: [("g0", True, True, 1.0), ("g1", True, True, 2.0)]}, [("p0", True)])
    for la in ("adjacent", "multi"):
        d = P.plan(w, la)
        assert d["sequence"] == P.SEQUENCES[0] and d["grasp"] == "g0" and d["push"] is None
    assert P.plan(w, "fixed")["sequence"] == P.SEQUENCES[1] and P.plan(w, "local")["push"] == "p0"       # no downstream check: they always follow the long sequence


def test_lookaheads_differ_where_a_later_constraint_matters():
    grasps = {None: [("g0", True, False, -1.0)], "p0": [("g0", True, False, -1.0)], "p1": [("g0", True, False, -0.5), ("g1", True, True, 0.7)]}
    w = FakeWorld(grasps, [("pX", False), ("p0", True), ("p1", True)])
    assert P.plan(w, "fixed")["push"] == "pX"                            # default goal, unchecked
    assert P.plan(w, "local")["push"] == "p0"                            # first locally feasible push
    a = P.plan(w, "adjacent")
    assert a["push"] == "p0" and a["grasp"] is None                      # leaves a locally feasible grasp; the placement is not examined yet
    m = P.plan(w, "multi")
    assert (m["push"], m["grasp"]) == ("p1", "g1") and m["sequence"] == P.SEQUENCES[1]


def test_abstains_when_nothing_passes_and_respects_the_push_budget():
    grasps = {None: [("g0", True, False, -1.0)], "p0": [("g0", True, False, -1.0)]}
    w = FakeWorld(grasps, [("p0", True)])
    d = P.plan(w, "multi")
    assert d["action"] == P.ABSTAIN and d["reason"] == P.NO_PLAN
    assert P.plan(w, "adjacent")["push"] == "p0"
    assert P.plan(w, "adjacent", allow_push=False, pushes_done=1)["action"] == P.ABSTAIN
    assert P.plan(w, "adjacent", allow_push=True, pushes_done=1 + P.MAX_REPLANS)["action"] == P.ABSTAIN       # budget spent: no further push
    assert P.plan(w, "local", pushes_done=1)["sequence"] == P.SEQUENCES[0]


def test_planning_is_bounded():
    grasps = {None: [("g0", True, False, -1.0)], **{f"p{i}": [("g0", True, False, -1.0)] for i in range(20)}}
    w = FakeWorld(grasps, [(f"p{i}", True) for i in range(20)])
    d = P.plan(w, "multi")
    assert d["action"] == P.ABSTAIN and d["examined"]["pushes"] == P.MAX_PLANNED_PUSHES and len(w.calls) == 1 + P.MAX_PLANNED_PUSHES
