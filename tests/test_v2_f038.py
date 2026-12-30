"""F038: the frozen protocols, the joint-training budget, the selector's inputs and decision rule, the single-threshold
and goal-ablated controls, the oracle diagnostics, the counterfactual measures, and the recorded results."""
import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
P = pytest.importorskip("v2_f038_study")

RESET = {"q": [0.1, 0.9, 0.0, -1.8, 0.0, 2.8, 0.7], "eef_pos": [0.0, 0.1, 1.0], "eef_yaw": 1.8, "object_pos": [0.05, 0.08, 0.82], "object_yaw": 0.3,
         "grasp": {"0": {"pos": [0.05, 0.085, 0.83], "yaw": 1.9, "approach": [0.0, 0.1, -0.99]}, "1": {"pos": [0.055, 0.08, 0.83], "yaw": 0.33, "approach": [0.1, 0.0, -0.99]}}}
DEST = {"xy": [0.1, -0.1], "yaw": 0.4, "radius_m": 0.02}


def test_protocols_are_frozen_and_match_the_code():
    for name, fn in (("protocol_a.json", P.protocol_a), ("protocol_b.json", P.protocol_b)):
        f = P.DOCS / name
        if not f.exists():
            pytest.skip(f"{name} not present")
        assert json.loads(f.read_text()) == json.loads(json.dumps(fn())), name


def test_joint_budget_equals_the_staged_lineage_and_frozen_checkpoints_are_not_outputs():
    assert P.STAGED_UPDATES == 32000 == P.JOINT["steps"] and [s["steps"] for s in P.STAGED_LINEAGE] == [12000, 6000, 6000, 8000]
    assert P.JOINT["batch_size"] == 16 and P.STAGED_LINEAGE[0]["from"] == "lerobot/smolvla_base" and P.JOINT["optimizer_lr"] == P.STAGED_LINEAGE[0]["lr"]
    assert set(P.STAGED_MODELS) == {"f035_s1000", "f035_s2000"} and all("f038_joint" in v for v in P.JOINT_MODELS.values()) and not set(P.STAGED_MODELS.values()) & set(P.JOINT_MODELS.values())
    src = (ROOT / "v2_f038_train.py").read_text()
    tr = src[src.index("def train("):src.index("def report(")]
    assert "--policy.path=lerobot/smolvla_base" in tr and "load_model" not in tr and "f035_multiskill" not in tr           # from the pretrained checkpoint; no project checkpoint is loaded
    assert 'assert not out_dir.exists()' in tr and "T35.MERGED" in tr                                                    # F035's merged set, never overwriting a run


def test_selector_input_has_no_geometric_check_label_or_outcome():
    assert list(inspect.signature(P.feature_vector).parameters) == ["reset", "face", "dest"]
    x = P.feature_vector(RESET, 0, DEST)
    assert x.shape == (len(P.FEATURES),) == (27,) and np.isfinite(x).all()
    assert not any(k in " ".join(P.FEATURES) for k in ("margin", "plan", "feasible", "label", "success"))
    x2 = P.feature_vector(RESET, 0, {**DEST, "xy": [0.0, 0.15], "yaw": -0.3})
    changed = np.flatnonzero(x != x2).tolist()
    assert changed and set(changed) <= set(P.GOAL_FEATURES)                                                              # only the goal features move when only the goal changes
    assert set(np.flatnonzero(P.feature_vector(RESET, 1, DEST) != x).tolist()) & set(range(2, 9))                        # the candidate's grasp pose is in the input


def _sel(w_goal, ablate=False):
    """A hand-made one-member selector whose logit is w_goal times one standardized goal feature."""
    W1 = np.zeros((2, 27))
    W1[0, P.GOAL_FEATURES[2]], W1[1, P.GOAL_FEATURES[2]] = 1.0, -1.0
    return {"mean": [0.0] * 27, "std": [1.0] * 27, "goal_ablated": ablate, "members": [[[W1.tolist(), [0.0, 0.0]], [[[w_goal, -w_goal]], [0.0]]]]}


def test_score_choose_and_goal_ablation():
    x = P.feature_vector(RESET, 0, DEST)
    s = P.score(_sel(5.0), x)[0]
    assert abs(s - 1 / (1 + np.exp(-5.0 * np.sin(0.4)))) < 1e-9
    assert P.score(_sel(5.0, ablate=True), x)[0] == 0.5                                                                  # the ablated control cannot see the goal
    assert P.score(_sel(5.0, ablate=True), P.feature_vector(RESET, 0, {**DEST, "yaw": -0.4}))[0] == 0.5
    assert P.choose({0: 0.9, 1: 0.99}, 0) == {"face": 0, "reason": "default accepted", "scores": {0: 0.9, 1: 0.99}}      # the default is kept when accepted
    assert P.choose({0: 0.2, 1: 0.8}, 0)["face"] == 1 and P.choose({0: 0.2, 1: 0.8}, 1)["face"] == 1
    c = P.choose({0: 0.3, 1: 0.1}, 1)
    assert c["face"] == 0 and c["reason"].startswith("no candidate accepted")
    assert P.choose({"0": P.ACCEPT, "1": 1.0}, 0)["face"] == 0


def test_single_threshold_reference():
    u = np.array([-1.0, -0.5, 0.0, 0.4, 0.9, 1.4])
    st = P.stump_fit(u, u < 0.6)
    assert st["balanced_accuracy_train"] == 1.0 and st["sign"] == -1
    st["centre"] = 0.0
    assert P.stump_score(st, [0.0, 1.0]).tolist() == [1.0, 0.0]
    assert np.allclose(P.wrap([3 * np.pi, -3.5 * np.pi]), [-np.pi, 0.5 * np.pi]) or np.allclose(P.wrap([3 * np.pi, -3.5 * np.pi]), [np.pi, 0.5 * np.pi])


def _epi(ok, stop=None):
    return {"skill_a": {"stable_grasp": True, "stop": None, "steps": 70}, "b": {"success": ok, "stop": stop, "steps": 80}}


def test_end_to_end_evaluation_and_oracle_diagnostics():
    tasks = [{"id": "a", "default_face": 0}, {"id": "b", "default_face": 0}, {"id": "c", "default_face": 1}]
    pick = lambda d, g, l: {"direct": {"face": d}, "geometric": {"face": g}, "learned": {"face": l}, "goal_ablated": {"face": d}, "single_threshold": {"face": d}, "single_threshold_goal_blind": {"face": d}}   # noqa: E731
    ch = {"a": pick(0, 1, 1), "b": pick(0, 0, 1), "c": pick(1, 1, 1)}
    t0 = {"a": {0: _epi(False, "joint margin (joint 7)"), 1: _epi(True)}, "b": {0: _epi(True), 1: _epi(True)}, "c": {0: _epi(False), 1: _epi(True)}}
    t1 = {"a": {0: _epi(False), 1: _epi(True)}, "b": {0: _epi(True), 1: _epi(False)}, "c": {0: _epi(False), 1: _epi(False)}}
    res, per = P.evaluate_set(tasks, ch, [t0, t1])
    c = res["conditions"]
    assert c["direct"]["per_trial_successes"] == [2, 1] and c["geometric"]["per_trial_successes"] == [3, 2] and c["learned"]["per_trial_successes"] == [3, 1]
    assert abs(c["learned"]["success_mean_over_trials"] - 4 / 6) < 1e-9 and c["learned"]["switched_from_default"] == 2 and c["direct"]["monitor_stops_per_trial"] == 0.5
    o = res["oracle"]
    assert o["hindsight_success"] == 5 / 6                                                                               # either candidate, per trial: an upper bound
    assert o["best_candidate_leave_one_trial_out_success"] == 5 / 6 and o["scenes_where_a_face_outcome_differs_between_trials"] == 2
    assert res["paired"]["learned_minus_direct"]["estimate"] == pytest.approx(100 * (4 / 6 - 3 / 6)) and res["missing_executions"] == 0
    assert c["geometric"]["chose_a_best_candidate"] == 3 and c["learned"]["chose_a_best_candidate"] == 2
    res2, _ = P.evaluate_set(tasks, ch, [{k: {t["default_face"]: v[t["default_face"]]} for (k, v), t in zip(t0.items(), tasks)}])
    assert "oracle" not in res2 and res2["missing_executions"] > 0                                                       # no oracle without both candidates


def test_counterfactual_measures():
    def task(seed, goal, cat):
        return {"id": f"CF_{seed}_{goal}", "seed": seed, "goal": goal, "category": cat, "default_face": 0, "faces": [0, 1], "destination": DEST}
    tasks = [task(1, g, "should_change") for g in ("P1", "P2", "P1_yaw2", "P1_xy2")] + [task(2, g, "control_keep") for g in ("P1", "P2")] + [task(3, g, "control_other") for g in ("P1", "P2")]
    f = lambda face: {c: {"face": face} for c in P.CONDITIONS_B}                                                         # noqa: E731
    ch = {t["id"]: f(0) for t in tasks}
    ch["CF_1_P2"] = {**f(0), "learned": {"face": 1}, "geometric": {"face": 1}}
    ch["CF_1_P1_yaw2"] = {**f(0), "learned": {"face": 1}, "geometric": {"face": 1}}
    for g in ("P1", "P2"):
        ch[f"CF_3_{g}"] = {**f(0), "learned": {"face": 1}, "geometric": {"face": 1}}
    plan = lambda m: {"converged": True, "min_joint_margin_rad": m}                                                      # noqa: E731
    sv = {t["id"]: {"plans": {"0": plan(0.5), "1": plan(0.5)}} for t in tasks}
    sv["CF_1_P1_yaw2"] = {"plans": {"0": plan(0.0), "1": plan(0.5)}}
    out0 = {t["id"]: {0: _epi(True), 1: _epi(True)} for t in tasks}
    out0["CF_1_P2"] = {0: _epi(False), 1: _epi(True)}
    scr = {t["id"]: {"faces": {"0": {"skill_b": {"success": t["id"] != "CF_1_P2"}}, "1": {"skill_b": {"success": True}}}} for t in tasks}
    r = P.counterfactual(tasks, ch, sv, out0, scr)
    assert r["pairs"]["should_change"]["learned"] == {"changed_as_expected": 1, "choice_differs": 1} and r["pairs"]["should_change"]["goal_ablated"]["changed_as_expected"] == 0
    assert r["pairs"]["control_keep"]["learned"]["unchanged_and_expected"] == 1 and r["pairs"]["control_other"]["learned"]["unchanged_and_expected"] == 1
    assert r["pairs"]["control_other"]["goal_ablated"] == {"unchanged_and_expected": 0, "unchanged": 1}                  # unchanged, but on the wrong face
    sf = r["single_factor"]
    assert sf["P1_yaw2"]["chain_says_switch"] == 1 and sf["P1_yaw2"]["learned"]["switched_where_chain_says_switch"] == 1 and sf["P1_xy2"]["chain_says_keep"] == 1 and sf["P1_xy2"]["learned"]["kept_where_chain_says_keep"] == 1
    v = r["verified_by_execution"]
    assert v["genuine_by_learned_execution"] == 1 and v["genuine_by_scripted_labels"] == 1 and v["learned"]["changed_as_expected_on_genuine"] == 1
    e = r["end_to_end_all_counterfactual_goals"]
    assert e["tasks"] == 8 and e["direct"] == 7 and e["learned"] == 8 and e["either_candidate"] == 8


def test_workers_keep_labels_out_of_the_selection_and_reuse_frozen_evaluation_code():
    src = (ROOT / "v2_f038_worker.py").read_text()
    pol = src[src.index("def _direct("):src.index("# ---------------------------------------------------------------------------------------------------------- Part A")]
    assert "W.expert" not in pol and "expert_b" not in pol and "oracle" not in pol and 'pol.switch("transport_and_place")' in pol and "readiness" not in pol     # direct execution only
    fr = src[src.index("def frozen_eval("):src.index('if __name__ == "__main__":')]
    assert "X35.rollout(" in fr and "X36.run(" in fr and "X37.run(" in fr and 'P.TRACES / "f035sets"' in fr                                                      # unchanged harnesses, outputs under F038
    st = (ROOT / "v2_f038_study.py").read_text()
    chs = st[st.index("def choices("):st.index("def _ok(")]
    assert "scripted_feasible" not in chs and "outcomes" not in chs and "label" not in chs


def test_recorded_selector_and_results():
    f = P.DOCS / "summary_b.json"
    if not f.exists():
        pytest.skip("Part B summary not present")
    s = json.loads(f.read_text())
    assert s["gates"] == P.GATES_B and set(s["models"]) == set(P.SEEDS) and s["inputs"]["rejected"] == 0 and s["inputs"]["pipeline_mismatch"] == 0 and s["inputs"]["rejected_goals"] == 0
    tasks = json.loads((P.TRACES / "tasks" / "selector.json").read_text()) if (P.TRACES / "tasks" / "selector.json").exists() else None
    if tasks:
        e = {t["seed"] for k in ("E1", "E2", "counterfactual") for t in json.loads((P.TRACES / "tasks" / f"{k}.json").read_text())}
        assert not {t["seed"] for t in tasks} & e and all((t["seed"] % P.VALIDATION_MOD == 0) == (t["split"] == "validation") for t in tasks)                       # no test scene in the selector's data
    for r in s["models"].values():
        for k in ("E1", "E2"):
            assert r[k]["scenes"] == 50 and r[k]["missing_executions"] == 0 and r[k]["trials"] == P.TRIALS
        e1 = r["E1"]
        assert e1["oracle"]["hindsight_success"] >= max(v["success_mean_over_trials"] for v in e1["conditions"].values()) - 1e-9                                   # the hindsight oracle bounds every selector
        g = r["gate_results"]
        assert g["beats_direct"] == (e1["paired"]["learned_minus_direct"]["estimate"] >= 20.0) and g["approaches_geometric"] == (e1["paired"]["learned_minus_geometric"]["estimate"] >= -5.0)
        assert g["exceeds_geometric"] == (e1["paired"]["learned_minus_geometric"]["ci95"][0] > 0) and g["ordinary"] == (r["E2"]["paired"]["learned_minus_direct"]["estimate"] >= -2.0)
        cf = r["counterfactual"]["pairs"]
        assert cf["should_change"]["goal_ablated"]["choice_differs"] == 0                                              # a selector that cannot see the goal never changes its choice with the goal


def test_recorded_joint_comparison():
    f = P.DOCS / "summary_a.json"
    if not f.exists():
        pytest.skip("Part A summary not present")
    s = json.loads(f.read_text())
    assert s["margin_points"] == P.MARGIN_POINTS and set(s["seeds"]) == set(P.SEEDS)
    for r in s["seeds"].values():
        d = {k: v["joint_minus_staged"]["estimate"] for k, v in r["primary"].items()}
        want = "staged advantage" if min(d.values()) < -P.MARGIN_POINTS else "joint advantage" if max(d.values()) > P.MARGIN_POINTS else "matches"
        assert set(d) == set(P.PRIMARY_A) and r["decision"] == want
    labels = {r["decision"] for r in s["seeds"].values()}
    assert s["decision"] == (labels.pop() if len(labels) == 1 else "mixed")
