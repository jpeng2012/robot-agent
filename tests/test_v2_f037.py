"""F037: the downstream-aware selection rule, the geometry it relies on, readiness contract v2, the condition outcomes
and failure attribution, the frozen protocol, and the recorded manifests, readiness validation and results."""
import inspect
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
S = pytest.importorskip("v2_f037_select")
C, K, K35 = S.C, S.K, S.K35

DOWN = np.diag([1.0, -1.0, -1.0])
ENV = {"bounds": {"object_in_hand_x_m": [-0.0013, 0.0015], "object_in_hand_y_m": [-0.014, 0.012], "object_in_hand_z_m": [0.0003, 0.0145], "closing_axis_to_face_rad": [-0.0148, 0.0301],
                  "object_tilt_rad": [0.0, 0.021], "finger_m": [0.0199, 0.0211], "joint_speed_max_rad_s": [0.0, 0.28], "object_speed_m_s": [0.0, 0.023]}}


def _plan(m, conv=True):
    return {"converged": conv, "min_joint_margin_rad": m}


def _state(**kw):
    hs = {"object_in_hand_m": [0.0, 0.002, 0.008], "closing_axis_to_face_rad": 0.0, "object_tilt_rad": 0.002, "finger_m": 0.0205, "joint_speed_max_rad_s": 0.01, "object_speed_m_s": 0.001,
          "pad_contact": [True, True], "joint_margin_rad": [0.8] * 7, "monitor": None, "release_pos": [0.1, 0.1, 0.83], "chain": _plan(0.6), "state_finite": True}
    hs.update(kw)
    return hs


def test_protocol_is_frozen_and_matches_the_code():
    f = S.DOCS / "protocol.json"
    if not f.exists():
        pytest.skip("protocol not present")
    assert json.loads(f.read_text()) == json.loads(json.dumps(S.protocol()))
    assert set(S.CKPT) == {"f035_s1000", "f035_s2000"} and K.MONITOR["joint_margin_rad"] == 0.05 and S.CHAIN_MARGIN_RAD > K.MONITOR["joint_margin_rad"]


def test_selection_uses_only_the_candidates_chain_checks():
    assert list(inspect.signature(S.select_face).parameters) == ["plans", "default"]                 # no label, no outcome
    s = S.select_face({"0": _plan(0.5), "1": _plan(0.7)}, 0)
    assert s["face"] == 0 and s["reason"] == "default predicted feasible"                              # the default is kept when it is predicted feasible
    s = S.select_face({"0": _plan(0.02), "1": _plan(0.4)}, 0)
    assert s["face"] == 1 and s["reason"] == "alternative predicted feasible"
    assert S.select_face({"0": _plan(0.4), "1": _plan(0.02)}, 1)["face"] == 0
    s = S.select_face({"0": _plan(0.01), "1": _plan(0.03)}, 0)
    assert s["face"] == 1 and s["reason"].startswith("no candidate")
    assert S.select_face({"0": _plan(0.9, conv=False), "1": _plan(0.3)}, 0)["face"] == 1                  # an unconverged chain is not feasible
    assert S.select_face({"0": _plan(S.CHAIN_MARGIN_RAD), "1": _plan(0.9)}, 0)["face"] == 0               # the threshold itself counts as feasible


def test_waypoints_and_staging_candidates():
    g = (np.array([0.05, 0.1, 0.83]), DOWN)
    wp = S.grasp_waypoints(g)
    assert len(wp) == 2 and np.allclose(wp[0][0], [0.05, 0.1, 0.83 + K.PREGRASP_M]) and np.allclose(wp[1][0], g[0])
    rel = (np.array([0.1, -0.1, 0.83]), K.rz(0.4) @ DOWN)
    wp = S.place_waypoints(g, rel)
    assert len(wp) == 3 and np.allclose(wp[0][0], g[0] + [0, 0, K35.LIFT_CLEAR_M]) and np.allclose(wp[1][0], rel[0] + [0, 0, K35.PRE_M]) and np.allclose(wp[2][1], rel[1])
    obj, fin = [0.05, 0.1], [0.1, -0.1]
    pts = S.staging_points(obj, fin)
    assert pts and all(K35.DEST_X[0] <= p[0] <= K35.DEST_X[1] and K35.DEST_Y[0] <= p[1] <= K35.DEST_Y[1] for p in pts)
    assert all(np.hypot(p[0] - obj[0], p[1] - obj[1]) >= K35.MIN_TRANSPORT_M and np.hypot(p[0] - fin[0], p[1] - fin[1]) >= K35.MIN_TRANSPORT_M for p in pts)
    opts = [{"converged": True, "chain_min_joint_margin_rad": 0.3, "face": 0}, {"converged": True, "chain_min_joint_margin_rad": 0.5, "face": 1}, {"converged": False, "chain_min_joint_margin_rad": 0.9, "face": 1}]
    assert S.choose_staging(opts)["face"] == 1 and S.choose_staging(opts)["chain_min_joint_margin_rad"] == 0.5
    assert S.choose_staging([{"converged": True, "chain_min_joint_margin_rad": 0.05, "face": 0}]) is None      # no feasible transition: abstain


def test_readiness_v2_keeps_the_hard_requirements_and_fixes_the_envelope():
    r = S.readiness(_state(), env=ENV)
    assert r["decision"] == "ready" and set(r["checks"]) == set(C.CONDITIONS)
    cases = {"grasp_contact": {"pad_contact": [True, False]}, "joint_margin": {"joint_margin_rad": [0.8] * 6 + [0.04]}, "clearance": {"monitor": "robot contact with the table"},
             "settled": {"joint_speed_max_rad_s": 0.5}, "destination_feasible": {"chain": _plan(0.05)}, "state_consistent": {"state_finite": False}, "object_in_hand": {"finger_m": 0.03}}
    for name, kw in cases.items():
        r = S.readiness(_state(**kw), env=ENV)
        assert r["decision"] == "not_ready" and r["failed"] == [name], name                             # ready or not_ready only; no hold
    assert S.readiness(_state(chain=_plan(0.6, conv=False)), env=ENV)["failed"] == ["destination_feasible"]
    assert S.readiness(_state(release_pos=[0.5, 0.0, 0.83]), env=ENV)["failed"] == ["destination_feasible"]
    for v in (0.0326214475203459, 0.03700326108833263):                                                  # the two valid learned grasps F036 rejected
        assert S.readiness(_state(closing_axis_to_face_rad=v), env=ENV)["decision"] == "ready"
    assert S.readiness(_state(closing_axis_to_face_rad=0.0301 + C.ENVELOPE_ANG_RAD + 0.001), env=ENV)["decision"] == "not_ready"      # the envelope is still a bound
    e = S.build_envelope([_state(closing_axis_to_face_rad=-0.003), _state(closing_axis_to_face_rad=0.001)], [_state(closing_axis_to_face_rad=0.03)])
    assert e["bounds"]["closing_axis_to_face_rad"] == [-0.003, 0.03] and e["f036_bounds"]["closing_axis_to_face_rad"] == [-0.003, 0.001]


def _ep(stable=True, ready=True, b=True, oracle=True, stop=None, bstop=None):
    return {"skill_a": {"stable_grasp": stable, "stop": stop, "steps": 70, "inference_s": 1.0, "requests": []}, "readiness": {"decision": "ready" if ready else "not_ready", "failed": [] if ready else ["destination_feasible"], "outside_envelope": []},
            "b": {"success": b, "stop": bstop, "steps": 75, "inference_s": 1.0, "requests": []}, "oracle": {"success": oracle}, "oracle_restore_identical": True}


def _row(default, other=None, sel=None, recovery=None):
    r = {"id": "x", "default_face": 0, "reset_identical": True, "selection": {"face": 0 if sel is None else sel, "reason": ""}, "default": default}
    if other is not None:
        r["other"] = other
    if recovery is not None:
        r["recovery"] = recovery
    return r


def test_condition_outcomes():
    o = S.outcomes(_row(_ep()))
    assert o["D"] and o["A"] and o["B"] and o["C"] and not o["transition_requested"]
    bad = _ep(ready=False, b=False, oracle=False, bstop="joint margin (joint 7)")
    o = S.outcomes(_row(bad, other=_ep(), sel=1))
    assert not o["D"] and not o["A"] and o["B"] and not o["C"] and o["transition_requested"] and not o["transition_attempted"]
    rec = {"restore_identical": True, "staging": {"face": 1}, "ended": "complete"}
    o = S.outcomes(_row(bad, other=_ep(), sel=1, recovery=rec))
    assert o["C"] and o["transition_attempted"] and not o["A"]                                           # recovery counts for C only
    o = S.outcomes(_row(_ep(ready=False, b=True)))                                                       # a rejected handoff that would have succeeded
    assert o["D"] and not o["A"] and not o["B"] and not o["C"]                                           # abstention is not completion
    assert not S.outcomes(_row(bad, recovery={"restore_identical": True, "staging": None, "ended": "transition_not_feasible"}))["C"]
    o = S.outcomes(_row(_ep(stable=False)))
    assert not any(o[c] for c in "DABC") and not o["transition_requested"]


def test_failure_attribution():
    cl, lab = S.CLASSES, {"0": False, "1": True}
    bad = _ep(ready=False, b=False, oracle=False)
    assert S.attribute(_row(_ep()), "A", lab) is None
    assert S.attribute(_row(_ep(stable=False)), "A", lab) == cl[0] and S.attribute(_row(_ep(stable=False, stop="joint margin (joint 7)")), "A", lab) == cl[8]
    assert S.attribute(_row(bad), "A", lab) == cl[4] and S.attribute(_row(_ep(ready=False, b=True)), "A", lab) == cl[3]
    assert S.attribute(_row(_ep(b=False, oracle=False)), "A", lab) == cl[2]
    assert S.attribute(_row(_ep(b=False, bstop="joint margin (joint 7)")), "A", lab) == cl[8] and S.attribute(_row(_ep(b=False)), "A", lab) == cl[7]
    assert S.attribute(_row(bad, sel=0), "B", lab) == cl[1]                                              # kept the scripted-infeasible default although the other face was feasible
    assert S.attribute(_row(bad, other=_ep(b=False), sel=1), "B", lab) == cl[7]
    for ended, want in (("staging_failed", cl[5]), ("regrasp_failed", cl[6]), ("transition_not_feasible", cl[4]), ("not_ready_after_regrasp", cl[4])):
        assert S.attribute(_row(bad, recovery={"restore_identical": True, "ended": ended}), "C", lab) == want
    fin = {"restore_identical": True, "ended": "final_placement_failed", "oracle_restore_identical": True}
    assert S.attribute(_row(bad, recovery={**fin, "oracle": {"success": False}, "final": {"stop": None}}), "C", lab) == cl[2]
    assert S.attribute(_row(bad, recovery={**fin, "oracle": {"success": True}, "final": {"stop": "joint margin (joint 7)"}}), "C", lab) == cl[8]
    assert S.attribute(_row(bad, recovery={**fin, "oracle": {"success": True}, "final": {"stop": None}}), "C", lab) == cl[7]
    assert S.attribute(_row(_ep(ready=False, b=True), recovery={"restore_identical": True, "ended": "staging_failed"}), "C", lab) == cl[3]      # the rejection itself was wrong
    assert S.attribute(_row(bad, recovery={"restore_identical": False}), "C", lab) == cl[9]


def test_worker_keeps_labels_and_experts_out_of_the_learned_conditions():
    src = (ROOT / "v2_f037_worker.py").read_text()
    run = src[src.index("def run("):src.index('if __name__ == "__main__":')]
    assert "scripted_feasible" not in run and "default_compatible" not in run and "scripted_recovery" not in run and "W.expert" not in run and "expert_b" not in run
    assert run.index("S.select_face(plans, d)") < run.index('rec["default"] = _episode(')                # the selection is made at reset, before any rollout
    rec = src[src.index("def recover("):src.index("def _expert_recovery(")]
    assert "sim.restore(" not in rec and "reset_task" not in rec and "W.expert" not in rec and "expert_b" not in rec                           # the transition continues from the actual state with the given controllers
    assert rec.index('on_switch("transport_and_place")') < rec.index("sim.begin_place()") and rec.index('on_switch("reach_to_grasp")') < rec.index("sim.begin_grasp(")
    ep = src[src.index("def _episode("):src.index("def run(")]
    assert ep.index('pol.switch("transport_and_place")') < ep.index("sim.begin_place()") < ep.index('rec["b"] = _place(sim, pol)') < ep.index("X36.oracle(sim)")
    assert "x[\"readiness\"][\"decision\"] != \"ready\"" in run and run.count("recover(") == 1            # one transition at most, only after a not-ready handoff


def test_recorded_manifests():
    f = S.DOCS / "manifests.json"
    if not f.exists():
        pytest.skip("manifests not present")
    m = json.loads(f.read_text())
    e1, e2 = m["E1"]["episodes"], m["E2"]["episodes"]
    assert len(e1) == S.N_E1 and len(e2) == S.N_E2 and len({e["seed"] for e in e1 + e2}) == S.N_E1 + S.N_E2
    assert all(S.SPLITS["E1_screen"][0] <= e["seed"] <= S.SPLITS["E1_screen"][1] for e in e1) and all(S.SPLITS["E2"][0] <= e["seed"] <= S.SPLITS["E2"][1] for e in e2)
    f36 = json.loads((C.DOCS / "manifests.json").read_text())
    assert not {e["seed"] for e in e1 + e2} & {e["seed"] for k in ("main", "conflict") for e in f36[k]["episodes"]}       # F036's scenes are development only
    for e in e1:
        assert e["conflict"] and sorted(e["scripted_feasible"].values()) == [False, True] and e["default_compatible"] == e["scripted_feasible"][str(e["default_face"])] and e["both_faces"]
    assert all(any(e["scripted_feasible"].values()) and not e["both_faces"] for e in e2)
    assert m["E1"]["default_compatible"] + m["E1"]["default_incompatible"] == S.N_E1 and m["E1_screen"]["screened"] == S.ATTEMPTS["E1"][1]


def test_recorded_readiness_validation():
    f = S.DOCS / "readiness_validation.json"
    if not f.exists():
        pytest.skip("validation not present")
    v = json.loads(f.read_text())
    d = v["f036_defect"]
    assert d["feature"] == "closing_axis_to_face_rad" and len(d["rejected_states"]) == 2 and all(s["value"] > d["f036_limits"][1] and s["scripted_oracle_success"] for s in d["rejected_states"])
    assert all(v["v2_limits"]["closing_axis_to_face_rad"][0] < s["value"] < v["v2_limits"]["closing_axis_to_face_rad"][1] for s in d["rejected_states"])
    assert v["f036_conflict_learned_states"]["outside_v2_envelope"] == 0 and v["v2_on_scripted_development_states"]["false_ready"] == 0
    assert v["v2_limits"]["finger_m"] == v["f036_limits"]["finger_m"] and v["v2_limits"]["object_in_hand_y_m"] == v["f036_limits"]["object_in_hand_y_m"]       # not everything was widened


def test_recorded_results():
    f = S.DOCS / "summary.json"
    if not f.exists():
        pytest.skip("summary not present")
    s = json.loads(f.read_text())
    assert s["gates"] == S.GATES and set(s["models"]) == set(S.SEEDS) and s["inputs"]["rejected"] == 0 and s["inputs"]["pipeline_mismatch"] == 0 and s["inputs"]["rejected_goals"] == 0
    for r in s["models"].values():
        for k, n in (("E1", S.N_E1), ("E2", S.N_E2)):
            x = r[k]
            assert x["scenes"] == n and not x["restoration_defects"] and x["request_violations"] == 0
            assert all(v["n"] == n for v in x["complete_task"].values())                                # every rate over all eligible scenes
            assert x["complete_task"]["A"]["k"] <= x["complete_task"]["D"]["k"] and x["complete_task"]["A"]["k"] <= x["complete_task"]["C"]["k"]      # abstention never adds a completion
            assert all(sum(v.values()) == n - x["complete_task"][c]["k"] for c, v in x["failure_attribution"].items())
        g, e1, e2 = r["gate_results"], r["E1"], r["E2"]
        ct = e1["complete_task"]
        assert g["selection"]["pass"] == (ct["B"]["rate"] >= 0.80 and e1["paired"]["B_minus_A"]["difference_points"]["estimate"] >= 20.0 and e1["selection"]["selected_scripted_feasible"]["rate"] >= 0.90)
        d = e1["paired"]["C_minus_A"]["difference_points"]
        assert g["recovery"]["pass"] == (d["estimate"] > 0 and d["ci95"][0] > 0 and (e1["recovery"]["recovered_of_validated"]["rate"] or 0) >= 0.50)
        c2 = e2["complete_task"]
        assert g["natural"]["pass"] == (max(100 * (c2["D"]["rate"] - c2[c]["rate"]) for c in "ABC") <= 5.0 and e2["rejected_handoffs_A"]["direct_succeeded"] <= 2 and e2["recovery"]["unnecessary_transitions"] <= 2)
