"""ARL000: the development suite's task structures, the budgets and the summary statistics (no simulator episode)."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("robosuite")

import arl000_study as S  # noqa: E402
import arl000_worker as A  # noqa: E402


def test_the_structures_are_the_named_dependencies_and_their_move_bounds():
    assert A.structure("cycle", 4) == ({0: 1, 1: 2, 2: 3, 3: 0}, []) and A.min_moves("cycle", 4) == 5 and A.min_moves("cycle", 5) == 6
    assert A.min_moves("two_swaps", 4) == 6 and A.min_moves("two_swaps", 5) == 7              # two cycles of length two
    assert A.structure("swap_cycle", 5)[0] == {0: 1, 1: 0, 2: 3, 3: 4, 4: 2} and A.min_moves("swap_cycle", 5) == 7 and A.min_moves("swap_cycle", 4) == 5
    assert A.structure("chain", 4) == ({0: 1, 1: 2, 2: 3}, [3]) and A.min_moves("chain", 4) == 4 and A.min_moves("chain", 5) == 5      # ordering only
    assert A.min_moves("crowded", 5) == 6


def test_the_budgets_scale_with_the_objects_and_leave_room_beyond_the_shortest_sequence():
    assert A.MOVE_BUDGET == {4: 8, 5: 10} and A.step_budget(4) == 1440 and A.step_budget(5) == 1800 and A.STEPS_PER_MOVE == A.F.PRED_STEPS_PER_MOVE
    assert all(A.min_moves(k, n) < A.MOVE_BUDGET[n] for k in A.KINDS for n in (4, 5))
    assert A.REF_NODES > A.F.MAX_NODES and len(set(A.OBJECTS)) == 5


def test_a_generated_task_respects_its_structure_and_the_workspace():
    t = A.task(700000, "two_swaps", 4)
    s, d = np.array(t["start"]), np.array([x["xy"] for x in t["dest"]])
    on, _ = A.structure("two_swaps", 4)
    assert t["n"] == 4 and len(set(t["objects"])) == 4 and set(t["objects"]) <= set(A.OBJECTS) and t["move_budget"] == 8 and t["step_budget"] == 1440
    assert all(np.linalg.norm(d[i] - s[j]) <= 0.03 + 1e-9 for i, j in on.items())            # a destination on the other object's start
    assert all(np.linalg.norm(s[i] - s[j]) >= A.SEP_M for i in range(4) for j in range(i)) and all(np.linalg.norm(d[i] - s[i]) >= A.K35.MIN_TRANSPORT_M for i in range(4))
    assert all(A.F.BOX[0][0] <= p[0] <= A.F.BOX[0][1] and A.F.BOX[1][0] <= p[1] <= A.F.BOX[1][1] for p in list(s) + list(d))
    assert A.task(700000, "two_swaps", 4) == t                                                # deterministic in the seed


def test_the_search_budget_is_restored_after_the_reference_block():
    old = (A.F.MAX_NODES, A.F.MAX_PLAN_S)
    with A.search_budget(123, 4.5):
        assert (A.F.MAX_NODES, A.F.MAX_PLAN_S) == (123, 4.5)
    assert (A.F.MAX_NODES, A.F.MAX_PLAN_S) == old


def ep(end, moves, steps, replans=0, budget=True):
    return {"valid": True, "reset_identical": True, "end": end, "complete": end == "complete", "within_budget": end == "complete" and budget, "steps": steps, "replans": replans, "plans": [{}] * (1 + replans),
            "moves": [{"complete": True, "stop": None, "steps": 160, "wall_s": 8.0, "skill_b": {"final_xy_err_m": 0.004}}] * moves, "decisions": [{"kind": "replan", "found": True}] * replans}


def test_the_paired_difference_and_the_closed_loop_summary_count_within_budget_completions():
    d = S.paired([1, 1, 1, 0], [1, 0, 0, 0])
    assert d["difference_points"] == pytest.approx(50.0) and d["x_only"] == 2 and d["y_only"] == 0 and d["low"] <= 50 <= d["high"]
    rows = [{"id": "a", "kind": "cycle", "n": 4, "conditions": {"once": ep("next move not feasible in the observed scene", 4, 640), "replan": ep("complete", 7, 1070, 1)}},
            {"id": "b", "kind": "chain", "n": 5, "conditions": {"once": ep("complete", 5, 800), "replan": ep("complete", 5, 800)}},
            {"id": "c", "kind": "chain", "n": 5, "conditions": {"once": ep("complete", 5, 800), "replan": ep("complete", 5, 2000, budget=False)}}]
    out, ok = S.closed_loop(rows, {"a": 5, "b": 5, "c": 5})
    assert len(ok) == 3 and out["once"]["complete_within_budget"] == 2 and out["replan"]["complete_within_budget"] == 2
    assert out["replan"]["replans"] == 1 and out["replan"]["replans_that_found_a_sequence"] == 1 and out["replan"]["extra_moves_when_complete"] == {2: 1, 0: 1}
    assert out["by_n"]["4"] == {"scenarios": 1, "once": 0, "replan": 1} and out["replan_minus_once"]["x_only"] == 1 and out["replan_minus_once"]["y_only"] == 1


def test_the_training_estimates_divide_the_budgets_by_the_measured_rate():
    e = S.estimates(2000.0, 8.0, "x")
    assert e["10000"] == {"hours": 5.0, "episodes": 1250.0} and e["100000"]["hours"] == 50.0
