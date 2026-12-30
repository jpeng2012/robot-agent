"""F036: the complete skill request and its validation, the handoff-readiness predicate, failure attribution, the
readiness-aware condition, the frozen protocol, and the recorded manifests and results."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np = pytest.importorskip("numpy")
C = pytest.importorskip("v2_f036_compose")
K, K35 = C.K, C.K35

DOWN = np.diag([1.0, -1.0, -1.0])
ENV = {"bounds": {"object_in_hand_x_m": [-0.0006, 0.0005], "object_in_hand_y_m": [-0.014, 0.012], "object_in_hand_z_m": [0.0003, 0.014], "closing_axis_to_face_rad": [-0.003, 0.001],
                  "object_tilt_rad": [0.0, 0.021], "finger_m": [0.0199, 0.0211], "joint_speed_max_rad_s": [0.0, 0.28], "object_speed_m_s": [0.0, 0.023]}}


def _goal(skill):
    if skill == "reach_to_grasp":
        return K.goal_vector(K.make_subgoal("reach_to_grasp", ee_pos=[0.1, 0.0, 0.85], ee_R=DOWN), [0.0, 0.05, 1.0], DOWN)
    return K.goal_vector(K.make_subgoal("place", ee_pos=[0.2, 0.1, 0.85], ee_R=DOWN, obj_pos=[0.0, 0.0, 0.84], region=[0.2, 0.1, 0.82, 0.02]), [0.0, 0.0, 0.85], DOWN)


def _state(**kw):
    hs = {"object_in_hand_m": [0.0, 0.002, 0.008], "closing_axis_to_face_rad": 0.0, "object_tilt_rad": 0.002, "finger_m": 0.0205, "joint_speed_max_rad_s": 0.01, "object_speed_m_s": 0.001,
          "pad_contact": [True, True], "joint_margin_rad": [0.8] * 7, "monitor": None, "release_pos": [0.1, 0.1, 0.83], "ik": {"converged": True, "min_joint_margin_rad": 0.6}, "state_finite": True}
    hs.update(kw)
    return hs


def test_protocol_is_frozen_and_matches_the_code():
    f = C.DOCS / "protocol.json"
    if not f.exists():
        pytest.skip("protocol not present")
    assert json.loads(f.read_text()) == json.loads(json.dumps(C.protocol()))
    assert set(C.CKPT) == {"f035_s1000", "f035_s2000"} and C.K.MONITOR["joint_margin_rad"] == 0.05


def test_complete_requests_pass_and_any_stale_field_is_rejected():
    for s in ("reach_to_grasp", "transport_and_place"):
        C.validate_request(s, C.INSTRUCTIONS[s], _goal(s))
    b = "transport_and_place"
    with pytest.raises(ValueError, match="instruction"):                # Skill A's instruction surviving into Skill B
        C.validate_request(b, C.INSTRUCTIONS["reach_to_grasp"], _goal(b))
    with pytest.raises(ValueError, match="one-hot"):                    # Skill A's goal surviving into Skill B
        C.validate_request(b, C.INSTRUCTIONS[b], _goal("reach_to_grasp"))
    g = _goal(b)
    g[16:] = 0
    g[16] = 1                                                           # F035's wrong-skill request: only the one-hot is stale
    with pytest.raises(ValueError, match="one-hot"):
        C.validate_request(b, C.INSTRUCTIONS[b], g)
    g = _goal("reach_to_grasp")
    g[16:] = 0
    g[16 + K.SKILLS.index("place")] = 1                                 # the one-hot switched but the goal parts are Skill A's
    with pytest.raises(ValueError, match="goal parts"):
        C.validate_request(b, C.INSTRUCTIONS[b], g)
    with pytest.raises(ValueError):
        C.validate_request("push", "push it", _goal(b))
    ok = ["transport_and_place", C.INSTRUCTIONS[b], "place", [1, 1, 1]]
    assert C.request_violations([ok, ok], b) == 0 and C.request_violations([ok, ["reach_to_grasp", C.INSTRUCTIONS["reach_to_grasp"], "reach_to_grasp", [1, 0, 0]]], b) == 1


def test_readiness_conditions_and_decisions():
    r = C.readiness(_state(), env=ENV)
    assert r["decision"] == "ready" and not r["failed"] and set(r["checks"]) == set(C.CONDITIONS)
    cases = {"grasp_contact": {"pad_contact": [True, False]}, "object_in_hand": {"object_in_hand_m": [0.0, 0.019, 0.008]}, "joint_margin": {"joint_margin_rad": [0.8] * 6 + [0.04]},
             "clearance": {"monitor": "robot contact with the table"}, "destination_feasible": {"ik": {"converged": True, "min_joint_margin_rad": 0.1}}, "state_consistent": {"state_finite": False}}
    for name, kw in cases.items():
        r = C.readiness(_state(**kw), env=ENV)
        assert r["decision"] == "not_ready" and r["failed"] == [name], name
    assert C.readiness(_state(release_pos=[0.5, 0.0, 0.83]), env=ENV)["failed"] == ["destination_feasible"]
    assert C.readiness(_state(ik={"converged": False, "min_joint_margin_rad": 0.6}), env=ENV)["failed"] == ["destination_feasible"]
    moving = _state(joint_speed_max_rad_s=0.5)
    assert C.readiness(moving, env=ENV)["decision"] == "hold" and C.readiness(moving, allow_hold=False, env=ENV)["decision"] == "not_ready"
    assert C.readiness(_state(joint_speed_max_rad_s=0.5, pad_contact=[False, True]), env=ENV)["decision"] == "not_ready"       # the hold is only for motion
    # readiness is not Skill A's predicate: pad contact holds, the object sits outside the entry-state envelope
    r = C.readiness(_state(finger_m=0.03), env=ENV)
    assert r["checks"]["grasp_contact"] and r["decision"] == "not_ready" and r["outside_envelope"] == ["finger_m"]
    # the widening is ENVELOPE_POS_M / ENVELOPE_ANG_RAD
    assert C.readiness(_state(object_in_hand_m=[0.0, 0.012 + 0.0019, 0.008]), env=ENV)["decision"] == "ready"
    assert C.readiness(_state(object_in_hand_m=[0.0, 0.012 + 0.0021, 0.008]), env=ENV)["decision"] == "not_ready"


def _row(**kw):
    ra = ["reach_to_grasp", C.INSTRUCTIONS["reach_to_grasp"], "reach_to_grasp", [1, 0, 0]]
    rb = ["transport_and_place", C.INSTRUCTIONS["transport_and_place"], "place", [1, 1, 1]]
    r = {"reset_identical": True, "oracle_restore_identical": True, "skill_a": {"stable_grasp": True, "stop": None, "requests": [ra]},
         "b": {"success": True, "stop": None, "failure_class": None, "requests": [rb]}, "oracle": {"success": True}, "readiness": {"decision": "ready", "failed": []}}
    for k, v in kw.items():
        r[k] = {**r[k], **v} if isinstance(v, dict) and isinstance(r.get(k), dict) else v
    return r


def test_failure_attribution():
    cl = C.CLASSES
    assert C.attribute(_row()) is None
    assert C.attribute(_row(skill_a={"stable_grasp": False})) == cl[0]
    assert C.attribute(_row(skill_a={"stable_grasp": False, "stop": "joint margin (joint 7)"})) == cl[5]
    assert C.attribute(_row(b={"success": False, "stop": "joint margin (joint 7)", "failure_class": K35.FAILURES[6]}, oracle={"success": False})) == cl[1]
    assert C.attribute(_row(b={"success": False, "stop": "joint margin (joint 7)", "failure_class": K35.FAILURES[6]})) == cl[5]
    assert C.attribute(_row(b={"success": False, "failure_class": K35.FAILURES[0]})) == cl[2]
    assert C.attribute(_row(b={"success": False, "failure_class": K35.FAILURES[1]})) == cl[3]
    for i in (3, 4, 5):
        assert C.attribute(_row(b={"success": False, "failure_class": K35.FAILURES[i]})) == cl[4]
    stale = _row()
    stale["b"]["requests"] = copy.deepcopy(stale["skill_a"]["requests"])
    assert C.attribute(stale) == cl[6]
    assert C.attribute(_row(oracle_restore_identical=False)) == cl[7] and C.attribute(_row(reset_identical=False)) == cl[7]


def test_readiness_aware_condition_counts_abstention_as_not_completed():
    assert C.condition_c(_row())["complete"] and not C.condition_c(_row())["transition"]
    r = _row()
    assert C.condition_c(r)["skill_b"] is r["b"]                        # ready: the same Skill B execution as condition B
    c = C.condition_c(_row(readiness={"decision": "not_ready", "failed": ["object_in_hand"]}))             # B succeeded, C abstained
    assert c == {"skill_b_attempted": False, "complete": False, "transition": False, "abstained": True}
    c = C.condition_c(_row(readiness={"decision": "hold", "failed": ["settled"]}, c_transition={"restore_identical": True, "readiness_after_hold": {"decision": "ready"}, "skill_b": {"success": True}}))
    assert c["complete"] and c["transition"] and c["skill_b_attempted"]
    c = C.condition_c(_row(readiness={"decision": "hold", "failed": ["settled"]}, c_transition={"restore_identical": True, "readiness_after_hold": {"decision": "not_ready"}}))
    assert c["abstained"] and c["transition"] and not c["complete"]
    assert not C.condition_c(_row(skill_a={"stable_grasp": False}))["skill_b_attempted"]


def test_worker_switches_the_whole_request_and_keeps_the_expert_out_of_learned_phases():
    src = (ROOT / "v2_f036_worker.py").read_text()
    sw = src[src.index("    def switch("):src.index("    def __call__(")]
    assert "self.interrupt()" in sw and "self.skill_id, self.task, self.sent = skill_id, C.INSTRUCTIONS[skill_id], []" in sw      # pending actions dropped, id and instruction together
    call = src[src.index("    def __call__("):src.index("# ---------------------------------------------------------------------------------------------------------- expert passes")]
    assert "C.validate_request(self.skill_id, self.task, obs[\"goal\"])" in call                                                    # every inference request is validated
    la = src[src.index("def _learned_a("):src.index("def _restore(")]
    assert "W.expert" not in la and "expert_b" not in la and "sim.run_grasp(pol)" in la
    pl = src[src.index("def _place("):src.index("def _learned_a(")]
    assert "expert" not in pl and "sim.run_place(pol)" in pl
    ho = src[src.index("def _handoff("):src.index("def run(")]
    assert ho.index("pol.switch(\"transport_and_place\")") < ho.index("sim.begin_place()") < ho.index("rec[\"b\"] = _place(sim, pol)") < ho.index("oracle(sim)")   # the oracle runs after, from a replayed state


def test_recorded_manifests():
    f = C.DOCS / "manifests.json"
    if not f.exists():
        pytest.skip("manifests not present")
    m = json.loads(f.read_text())
    eps = m["main"]["episodes"]
    assert len(eps) == C.N_MAIN and len({e["seed"] for e in eps}) == C.N_MAIN and m["disjoint"]
    assert all(C.SPLITS["main"][0] <= e["seed"] <= C.SPLITS["main"][1] and e["heldout_zone"] == K35.in_zone(e["destination"]["xy"]) for e in eps)
    x = m["conflict"]["episodes"]
    assert len(x) % 2 == 0 and len(x) <= 2 * C.N_CONFLICT
    for a, b in zip(x[::2], x[1::2]):                                   # a natural conflict: same scene, two faces, exactly one expert-feasible
        assert a["seed"] == b["seed"] and {a["face"], b["face"]} == {0, 1} and a["expert_feasible"] != b["expert_feasible"]


def test_recorded_results():
    f = C.DOCS / "summary.json"
    if not f.exists():
        pytest.skip("summary not present")
    s = json.loads(f.read_text())
    assert set(s["models"]) == set(C.SEEDS) and s["inputs"]["rejected"] == 0 and s["inputs"]["pipeline_mismatch"] == 0 and s["inputs"]["rejected_goals"] == 0
    for r in s["models"].values():
        n = r["scenes"]
        assert n == C.N_MAIN and not r["restoration_defects"] and r["request_log"]["violations"] == 0
        a, b, c = (r[k]["complete_task"] for k in ("A_expert_handoff", "B_direct_learned_handoff", "C_readiness_aware"))
        assert a["n"] == b["n"] == c["n"] == n                          # every rate is over all eligible scenes
        j = r["B_direct_learned_handoff"]["joint_categories"]
        assert j["a_ok_b_ok"] == b["k"] and sum(j.values()) == n and sum(r["failure_attribution_B"].values()) == n - b["k"]
        cr = r["C_readiness_aware"]
        assert c["k"] == b["k"] - len(r["paired"]["disagreements"]["B_not_C"]) + len(r["paired"]["disagreements"]["C_not_B"])
        assert cr["rejected_handoffs"] == sum(cr["rejected_handoffs_by_b_outcome"].values()) and (cr["corrective_transitions"] > 0 or len(r["paired"]["disagreements"]["C_not_B"]) == 0)
        assert r["criteria"]["readiness_improves_completion"] == (c["k"] > b["k"]) and r["criteria"]["baseline_valid"] == (a["rate"] >= C.VALIDITY)
    v = all(r["criteria"]["baseline_valid"] for r in s["models"].values())
    assert s["decision_label"] == ("baseline invalid" if not v else "reliable" if all(r["criteria"]["direct_composition_rate"] >= C.RELIABLE for r in s["models"].values()) else "gap")
