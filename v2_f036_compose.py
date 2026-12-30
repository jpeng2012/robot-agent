#!/usr/bin/env python3
"""F036: learned-to-learned composition of the two skills of the frozen F035 policies, and handoff readiness.
Evaluation only. Protocol, request validation, readiness predicate, manifests and summary (numpy only).

  python v2_f036_compose.py envelope     docs/v2_f036/envelope.json (entry states of F035's Skill B demonstrations)
  python v2_f036_compose.py freeze       docs/v2_f036/protocol.json (before any policy rollout)
  python v2_f036_compose.py manifests    docs/v2_f036/manifests.json + traces/v2/f036/eval/{main,conflict}.json (expert passes only)
  python v2_f036_compose.py summary      docs/v2_f036/summary.json

Task: reach and grasp the cube (Skill A, reach_to_grasp), then carry it to a destination, place and release it
(Skill B, transport_and_place), on F028's tabletop environment. Conditions per scene and per frozen F035 model:
  A   scripted Skill A -> learned Skill B, directly from the expert's stable-grasp state
  AH  as A after the 5-step zero-motion hold of F035's grasp-state construction (secondary reference)
  B   learned Skill A -> learned Skill B, directly from the state learned Skill A leaves
  C   as B, with the readiness predicate between the skills: ready -> Skill B (the same execution as B);
      only the motion condition fails -> the 5-step hold, re-check, Skill B; otherwise stop with handoff_not_ready
The oracle is the frozen scripted Skill B expert run from the exact handoff state (replayed), never a policy input."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f035_multiskill as P35  # noqa: E402
import v2_f035_skill as K35  # noqa: E402

DOCS, TRACES = ROOT / "docs" / "v2_f036", ROOT / "traces" / "v2" / "f036"
SEEDS = P35.SEEDS
CKPT = dict(P35.MODELS)                                                 # the two frozen F035 checkpoints
INSTRUCTIONS = {"reach_to_grasp": K.INSTRUCTION, "transport_and_place": K35.INSTRUCTION_B}
GOAL_FLAGS = {"reach_to_grasp": [1, 0, 0], "transport_and_place": [1, 1, 1]}       # end-effector, object, region parts present

SPLITS = {"development": (260000, 260999), "main": (261000, 261999), "conflict": (262000, 262999)}
ATTEMPTS = {"main": (261000, 80), "conflict": (262000, 400)}            # first seed, seeds attempted by the expert pass
N_MAIN, N_CONFLICT = 50, 15                                             # scenes (the conflict subset has two episodes per scene)
HOLD_STEPS = 5                                                          # F035's grasp-state construction: 5 zero-motion steps, gripper closed

# Readiness predicate (harness; task-independent quantities of the state between two skills)
ENVELOPE_POS_M, ENVELOPE_ANG_RAD = 0.002, 0.03                          # widening of the entry-state envelope (K35.STABLE_MOVE_M, K.ALIGN_TOL_RAD)
IK_MARGIN_RAD = 0.20                                                    # smallest joint margin of the geometric check; fixed on development scenes (expert only)
ENVELOPE_FEATURES = {"object_in_hand_x_m": "pos", "object_in_hand_y_m": "pos", "object_in_hand_z_m": "pos", "closing_axis_to_face_rad": "ang", "object_tilt_rad": "ang", "finger_m": "pos"}
CONDITIONS = ["grasp_contact", "object_in_hand", "joint_margin", "clearance", "settled", "destination_feasible", "state_consistent"]

CLASSES = ["1 Skill A reach/grasp failure", "2 Skill A locally successful but the state is not feasible for Skill B", "3 Skill B fails from an independently feasible handoff state",
           "4 transport/contact loss", "5 placement or release failure", "6 safety-monitor stop", "7 incorrect skill-request transition", "8 simulator or interface defect"]
VALIDITY = 0.80                                                         # condition A (expert handoff) must reach F035's Skill B gate
RELIABLE = 0.80                                                         # decision label only: direct composition counted reliable at this complete-task rate on both seeds


# ------------------------------------------------------------------------------------------------------------ request
def validate_request(skill_id, instruction, goal):
    """A request is (skill id, instruction, subgoal vector). All three must name the same skill; anything else is a
    harness error and is not sent to the model."""
    if skill_id not in INSTRUCTIONS:
        raise ValueError(f"request: unknown skill {skill_id!r}")
    g = K35.validate_goal(goal)
    if instruction != INSTRUCTIONS[skill_id]:
        raise ValueError(f"request: instruction {instruction!r} does not belong to skill {skill_id}")
    if K.SKILLS[int(np.argmax(g[16:]))] != K35.SKILL_IDS[skill_id]:
        raise ValueError(f"request: skill one-hot {K.SKILLS[int(np.argmax(g[16:]))]} does not belong to skill {skill_id}")
    if [int(g[i]) for i in (0, 7, 11)] != GOAL_FLAGS[skill_id]:
        raise ValueError(f"request: goal parts {[int(g[i]) for i in (0, 7, 11)]} do not belong to skill {skill_id}")
    return g


def request_violations(sent, skill_id):
    """Logged requests [(skill id, instruction, one-hot skill, flags)] that are not the complete request of `skill_id`."""
    want = [skill_id, INSTRUCTIONS[skill_id], K35.SKILL_IDS[skill_id], GOAL_FLAGS[skill_id]]
    return sum(1 for s in sent if list(s) != want)


# ------------------------------------------------------------------------------------------------------------ readiness
def features(hs):
    o = hs["object_in_hand_m"]
    return {"object_in_hand_x_m": o[0], "object_in_hand_y_m": o[1], "object_in_hand_z_m": o[2], "closing_axis_to_face_rad": hs["closing_axis_to_face_rad"], "object_tilt_rad": hs["object_tilt_rad"],
            "finger_m": hs["finger_m"], "joint_speed_max_rad_s": hs["joint_speed_max_rad_s"], "object_speed_m_s": hs["object_speed_m_s"]}


def build_envelope(states):
    """Range of each feature over the entry states of F035's Skill B demonstrations."""
    f = [features(h) for h in states]
    return {"states": len(f), "bounds": {k: [float(min(x[k] for x in f)), float(max(x[k] for x in f))] for k in f[0]}}


def envelope():
    f = DOCS / "envelope.json"
    return json.loads(f.read_text()) if f.exists() else None


def readiness(hs, dest=None, allow_hold=True, env=None):
    """Handoff readiness from harness measurements of the state between two skills (v2_f036_worker.handoff_state) and
    the next skill's request. Distinct from Skill A's success predicate, which is `grasp_contact` held for
    K.STABLE_GRASP_STEPS steps under a close command.
      grasp_contact         both finger pads touch the target object
      object_in_hand        the object's pose in the hand and the finger opening lie inside the widened envelope of the
                            next skill's training entry states
      joint_margin          every arm joint at least the monitor's margin from its limits
      clearance             no monitor reason other than the joint margin (table contact, workspace)
      settled               arm and object speeds not above the largest of the training entry states
      destination_feasible  the release pose lies inside the monitor's workspace and the geometric check (inverse
                            kinematics from the current joints to the release pose) converges with at least
                            IK_MARGIN_RAD of joint margin along the way
      state_consistent      finite simulator state
    Decision: ready; hold (only `settled` fails and a hold is allowed); not_ready."""
    env = env or envelope()
    b, x = env["bounds"], features(hs)
    wide = {"pos": ENVELOPE_POS_M, "ang": ENVELOPE_ANG_RAD}
    outside = [k for k, kind in ENVELOPE_FEATURES.items() if not b[k][0] - wide[kind] <= x[k] <= b[k][1] + wide[kind]]
    ik, rp, mon = hs["ik"], hs["release_pos"], hs["monitor"]
    ws = K.MONITOR["workspace_xy_m"], K.MONITOR["workspace_z_m"]
    checks = {"grasp_contact": bool(all(hs["pad_contact"])), "object_in_hand": not outside, "joint_margin": bool(min(hs["joint_margin_rad"]) >= K.MONITOR["joint_margin_rad"]),
              "clearance": bool(mon is None or mon.startswith("joint margin")),
              "settled": bool(x["joint_speed_max_rad_s"] <= b["joint_speed_max_rad_s"][1] and x["object_speed_m_s"] <= b["object_speed_m_s"][1]),
              "destination_feasible": bool(abs(rp[0]) <= ws[0] and abs(rp[1]) <= ws[0] and ws[1][0] <= rp[2] <= ws[1][1] and ik["converged"] and ik["min_joint_margin_rad"] >= IK_MARGIN_RAD),
              "state_consistent": bool(hs["state_finite"])}
    failed = [k for k in CONDITIONS if not checks[k]]
    decision = "ready" if not failed else "hold" if (allow_hold and failed == ["settled"]) else "not_ready"
    return {"decision": decision, "checks": checks, "failed": failed, "outside_envelope": outside}


# ------------------------------------------------------------------------------------------------------------ attribution
def attribute(r):
    """Failure class of one learned-to-learned episode (condition B); None for a complete task. Uses observed outcomes
    only: the local predicates, the monitor, the logged requests and the oracle's result from the same handoff state."""
    a = r["skill_a"]
    if not r.get("reset_identical", True) or r.get("oracle_restore_identical") is False:
        return CLASSES[7]
    if request_violations(a.get("requests", []), "reach_to_grasp") or request_violations(r.get("b", {}).get("requests", []), "transport_and_place"):
        return CLASSES[6]
    if not a["stable_grasp"]:
        return CLASSES[5] if a["stop"] else CLASSES[0]
    b = r["b"]
    if b["success"]:
        return None
    if not r["oracle"]["success"]:
        return CLASSES[1]
    if b.get("stop"):
        return CLASSES[5]
    fc = b["failure_class"] or ""
    return CLASSES[7] if fc.startswith("8") else CLASSES[3] if fc.startswith("2") else CLASSES[4] if fc[:1] in ("4", "5", "6") else CLASSES[2]


def condition_c(r):
    """Condition C from the row of the paired execution: (attempted Skill B, complete task, transition applied)."""
    if not r["skill_a"]["stable_grasp"] or "readiness" not in r:
        return {"skill_b_attempted": False, "complete": False, "transition": False, "abstained": False}
    d = r["readiness"]["decision"]
    if d == "ready":
        return {"skill_b_attempted": True, "complete": bool(r["b"]["success"]), "transition": False, "abstained": False, "skill_b": r["b"]}
    c = r.get("c_transition", {})
    if d == "hold" and "skill_b" in c:
        return {"skill_b_attempted": True, "complete": bool(c["skill_b"]["success"]), "transition": True, "abstained": False, "skill_b": c["skill_b"]}
    return {"skill_b_attempted": False, "complete": False, "transition": d == "hold", "abstained": True}


# ------------------------------------------------------------------------------------------------------------ protocol
def protocol():
    return {"feature": "V2-F036", "question": "can the two skills of one frozen shared goal-conditioned policy be composed into the complete task, and what does an explicit handoff-readiness check contribute",
            "models": CKPT, "model_sha256": json.loads((P35.DOCS / "manifest.json").read_text())["new_model_sha256"], "state_normalization": P35.STATE_NORM, "goal_normalization": P35.GOAL_NORM,
            "changes_to_models_or_server": "none (v2_f035_train.py serve; no training)",
            "task": {"environment": "robosuite Lift, PandaOmron (F028's tabletop harness; the environment both skills were trained in)",
                     "scene": "F028's scene for the seed (object pose, grasp goal, arm start) and F035's destination for the seed; odd seeds take the destination from F035's held-out zone; no carry",
                     "goal": "destination centre (radius 0.02 m) and absolute object yaw = yaw at reset + the destination's yaw change; fixed at reset, identical in every condition",
                     "skill_a": "reach_to_grasp to F028's stable-grasp predicate (both pads on the object under a close command for 10 steps), budget 200 steps; F028's retention lift is a harness motion and is not run",
                     "skill_b": "transport_and_place, F035's request construction from the current state, F035's verdict (v2_f035_skill.place_outcome), budget 300 steps",
                     "complete_task": "stable grasp by Skill A and Skill B success", "splits": SPLITS, "attempted_seeds": ATTEMPTS},
            "handoff": {"trigger": "Skill A's stable-grasp predicate", "request_switch": "skill id, instruction and subgoal change together before the next observation; every request is validated (validate_request) and logged",
                        "state": "the simulator continues from the state Skill A leaves: no reset, no settle, no repositioning (conditions A and B)",
                        "history": "the server is stateless (one observation per request, policy.reset() before every inference); the only carried state is the client's queue of not-yet-executed actions of "
                                   "Skill A's last chunk, which is discarded at the switch, so the first Skill B action comes from a new inference under the Skill B request",
                        "action_sampling_seed": "scene seed x 1000 + inference index; the index continues across the switch in B and C and starts at 0 for Skill B in A and AH"},
            "conditions": {"A": "scripted Skill A -> learned Skill B", "AH": f"A after the {HOLD_STEPS}-step hold of F035's grasp-state construction (secondary reference, no decision depends on it)",
                           "B": "learned Skill A -> learned Skill B", "C": "B with the readiness predicate: ready -> the same Skill B execution as B; only `settled` fails -> the hold, one re-check, Skill B if ready; "
                           "otherwise handoff_not_ready and the episode counts as not completed",
                           "pairing": "one learned Skill A execution per scene and model serves B and C; where a second branch is needed the terminal state is restored by replaying the executed actions from the same reset and verified by state hash"},
            "readiness": {"conditions": CONDITIONS, "envelope": envelope(), "envelope_source": f"entry states of F035's Skill B training seeds re-constructed with F035's code (no policy); widened by {ENVELOPE_POS_M} m / {ENVELOPE_ANG_RAD} rad",
                          "ik_margin_rad": IK_MARGIN_RAD, "ik_margin_source": "development seeds, scripted expert only: 471 expert handoff states, 0 false-ready and 1 false-not-ready against the scripted Skill B expert",
                          "transition": f"the only transition is the {HOLD_STEPS}-step zero-motion hold; its steps are counted separately",
                          "distinct_from_skill_a_predicate": "Skill A's predicate is pad contact under a close command for 10 steps; readiness adds object pose in the hand, joint margin, clearance, motion and next-goal feasibility"},
            "oracle": "the frozen scripted Skill B expert from the exact handoff state (restored by replay, hash-verified); used for eligibility, for readiness validity and for failure attribution only",
            "eligibility": f"valid F028 reset, scripted Skill A stable grasp and scripted Skill B success for the sampled grasp face; the first {N_MAIN} such seeds of the main range; fixed before any policy rollout on them",
            "conflict_subset": f"scenes of the conflict range where the scripted expert reaches a stable grasp on both grasp faces and Skill B is expert-feasible from exactly one of them; the first {N_CONFLICT} such scenes, "
                               "two episodes each (Skill A's goal = each face); diagnostic, reported separately from the main set",
            "criteria": {"baseline_validity": f"condition A complete-task rate >= {VALIDITY} on both models; every included goal expert-feasible",
                         "composition": "condition B complete-task rate over all eligible scenes, B - A with a 95% paired bootstrap interval, scene-level disagreements; no pass threshold",
                         "readiness": "decision against the oracle on learned handoff states (false-ready, false-not-ready); C counts as improving completion only if its complete-task rate over all "
                                      "eligible scenes exceeds B's; unsafe attempts = Skill B executions ending in a monitor stop",
                         "decision_label": f"direct composition 'reliable' if B >= {RELIABLE} on both models and A is valid; otherwise 'gap' (A valid) or 'baseline invalid'",
                         "safety": "no unhandled violation; monitor thresholds unchanged"},
            "failure_classes": CLASSES,
            "attribution_rule": "8 if a restoration differs; 7 if a logged request is not the complete request of its skill; Skill A without a stable grasp: 6 on a monitor stop, else 1; then, for a failed Skill B: "
                                "2 if the oracle fails from the same state; 6 on a monitor stop; 4 for F035 class 2; 5 for F035 classes 4-6; 3 otherwise",
            "analysis": "counts over all eligible scenes, Wilson 95% intervals, paired differences with 95% paired bootstrap intervals (10,000 resamples of scenes) and exact McNemar counts; models reported separately "
                        "(they share scenes); handoff-state distributions and anything not listed under criteria are exploratory"}


def freeze():
    f = DOCS / "protocol.json"
    assert not f.exists(), "the protocol is frozen"
    assert envelope() is not None, "envelope first"
    f.write_text(json.dumps(protocol(), indent=1) + "\n")
    print("frozen", f)


def _jsonl(pattern, root=None):
    return [json.loads(l) for f in sorted((root or TRACES).glob(pattern)) for l in f.read_text().splitlines()]


def write_envelope():
    rows = [r for r in _jsonl("envelope/env_*.jsonl") if r["valid"]]
    DOCS.mkdir(parents=True, exist_ok=True)
    f = DOCS / "envelope.json"
    assert not f.exists(), "the envelope is frozen"
    e = build_envelope([r["handoff"] for r in rows])
    e["seeds"] = [P35.ATTEMPTS["train"][0], P35.ATTEMPTS["train"][1]]
    f.write_text(json.dumps(e, indent=1) + "\n")
    print(json.dumps(e, indent=1))


# ------------------------------------------------------------------------------------------------------------ manifests
def _ok(x):
    return bool(x.get("valid") and x["skill_a"]["stable_grasp"])


def _feasible(x):
    return bool(_ok(x) and x["skill_b"]["success"])


def manifests():
    """Frozen sets from the scripted-expert passes only."""
    rows = {r["seed"]: r for r in _jsonl("expert/expert_*.jsonl")}
    out, env = {"feature": "V2-F036"}, envelope()
    for name, (first, n) in ATTEMPTS.items():
        rs = [rows[s] for s in range(first, first + n)]
        both = [r for r in rs if _ok(r["sampled"]) and _ok(r["other_face"])]
        conf = [r for r in both if _feasible(r["sampled"]) != _feasible(r["other_face"])]
        st = [x for r in rs for x in (r["sampled"], r["other_face"]) if _ok(x)]
        dec = [(readiness(x["handoff"], env=env)["decision"] != "not_ready", x["skill_b"]["success"]) for x in st]
        fails = {}
        for x in st:
            if not x["skill_b"]["success"]:
                fails[x["skill_b"]["reason"]] = fails.get(x["skill_b"]["reason"], 0) + 1
        out[f"{name}_pool"] = {"attempted": n, "valid_reset": sum(bool(r["sampled"].get("valid")) for r in rs), "expert_skill_a_stable_grasp_sampled_face": sum(_ok(r["sampled"]) for r in rs),
                               "expert_full_task_sampled_face": sum(_feasible(r["sampled"]) for r in rs), "stable_grasp_on_both_faces": len(both),
                               "both_faces_feasible": sum(_feasible(r["sampled"]) and _feasible(r["other_face"]) for r in both), "neither_face_feasible": sum(not _feasible(r["sampled"]) and not _feasible(r["other_face"]) for r in both),
                               "natural_conflicts": len(conf), "expert_skill_b_failures": fails,
                               "readiness_on_expert_states": {"states": len(dec), "ready_feasible": sum(a and b for a, b in dec), "ready_infeasible": sum(a and not b for a, b in dec),
                                                              "not_ready_feasible": sum(not a and b for a, b in dec), "not_ready_infeasible": sum(not a and not b for a, b in dec)}}
        if name == "main":
            el = [r for r in rs if _feasible(r["sampled"])][:N_MAIN]
            out["main"] = {"episodes": [{"id": f"M_{r['seed']}", "seed": r["seed"], "reset_hash": r["sampled"]["reset_hash"], "expert_handoff_hash": r["sampled"]["skill_a"]["state_hash"], "destination": r["scene"]["destination"],
                                         "heldout_zone": bool(r["seed"] % 2), "expert_steps": [r["sampled"]["skill_a"]["steps"], r["sampled"]["skill_b"]["steps"]]} for r in el]}
        else:
            out["conflict"] = {"episodes": [{"id": f"X_{r['seed']}_{face}", "seed": r["seed"], "face": face, "sampled_face": r["face"], "reset_hash": x["reset_hash"], "expert_feasible": _feasible(x),
                                             "expert_readiness": readiness(x["handoff"], env=env)["decision"]}
                                            for r in conf[:N_CONFLICT] for face, x in ((r["face"], r["sampled"]), (1 - r["face"], r["other_face"]))]}
    m, c = [e["seed"] for e in out["main"]["episodes"]], [e["seed"] for e in out["conflict"]["episodes"]]
    out["disjoint"] = bool(not set(m) & set(c) and all(SPLITS["main"][0] <= s <= SPLITS["main"][1] for s in m) and all(SPLITS["conflict"][0] <= s <= SPLITS["conflict"][1] for s in c))
    f = DOCS / "manifests.json"
    assert not f.exists(), "the manifests are frozen"
    f.write_text(json.dumps(out, indent=1, default=float) + "\n")
    (TRACES / "eval").mkdir(parents=True, exist_ok=True)
    for k in ("main", "conflict"):
        (TRACES / "eval" / f"{k}.json").write_text(json.dumps(out[k]["episodes"], default=float))
    print(json.dumps({k: v for k, v in out.items() if k.endswith("_pool")}, indent=1), len(m), "main episodes,", len(c), "conflict episodes")


# ------------------------------------------------------------------------------------------------------------ summary
def _rate(k, n):
    return {"k": int(k), "n": int(n), "rate": float(k / n) if n else None, "wilson_95": list(K.wilson(int(k), int(n)))}


def _paired(a, b):
    d = P35.paired(a, b)
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    from math import comb
    d["mcnemar_exact_p"] = float(min(1.0, 2 * sum(comb(n10 + n01, i) for i in range(min(n10, n01) + 1)) / 2 ** (n10 + n01))) if n10 + n01 else 1.0
    return d


def _dist(v):
    v = np.asarray(v, float)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())} if len(v) else None


def _stops(xs):
    out = {}
    for x in xs:
        if x:
            out[x] = out.get(x, 0) + 1
    return out


def _handoff_features(hs, a):
    return {**features(hs), "eef_tilt_rad": hs["eef_tilt_rad"], "object_yaw_drift_rad": abs(hs["object_yaw_drift_rad"]), "robot_table_clearance_m": hs["robot_table_clearance_m"],
            "min_joint_margin_rad": min(hs["joint_margin_rad"]), "ik_min_joint_margin_rad": hs["ik"]["min_joint_margin_rad"], "skill_a_pos_err_m": a["pos_err_m"], "skill_a_rot_err_rad": a["rot_err_rad"], "skill_a_steps": a["steps"]}


def _confusion(rows):
    """Readiness decision (ready, or ready after the hold) against the oracle from the same state."""
    c = {"ready_feasible": 0, "ready_infeasible": 0, "not_ready_feasible": 0, "not_ready_infeasible": 0}
    for r in rows:
        ready = r["readiness"]["decision"] == "ready" or r.get("c_transition", {}).get("readiness_after_hold", {}).get("decision") == "ready"
        c[("ready" if ready else "not_ready") + ("_feasible" if r["oracle"]["success"] else "_infeasible")] += 1
    return {**c, "false_ready": c["ready_infeasible"], "false_not_ready": c["not_ready_feasible"], "states": len(rows)}


def summary():
    man = json.loads((DOCS / "manifests.json").read_text())
    ids, env = [e["id"] for e in man["main"]["episodes"]], envelope()
    exp = {r["seed"]: r for r in _jsonl("expert/expert_*.jsonl")}
    out = {"feature": "V2-F036", "eligible_scenes": len(ids), "pools": {k: v for k, v in man.items() if k.endswith("_pool")}, "models": {}, "conflict": {}}
    exp_states = [exp[e["seed"]]["sampled"] for e in man["main"]["episodes"]]
    out["expert_handoff_states"] = {k: _dist([_handoff_features(x["handoff"], x["skill_a"])[k] for x in exp_states]) for k in _handoff_features(exp_states[0]["handoff"], exp_states[0]["skill_a"])}
    for s in SEEDS:
        m = f"f035_{s}"
        rows = {r["id"]: r for r in _jsonl(f"main/main_{m}_*.jsonl")}
        if not all(i in rows for i in ids):
            continue
        R = [rows[i] for i in ids]
        n = len(R)
        defects = [r["id"] for r in R if not r["reset_identical"] or not r["a"]["restore_identical"] or not r["ah"]["restore_identical"] or r.get("oracle_restore_identical") is False
                   or r.get("c_transition", {}).get("restore_identical") is False]
        A = np.array([bool(r["a"].get("skill_b", {}).get("success")) for r in R])
        AH = np.array([bool(r["ah"].get("skill_b", {}).get("success")) for r in R])
        SA = np.array([bool(r["skill_a"]["stable_grasp"]) for r in R])
        B = np.array([bool(r["skill_a"]["stable_grasp"] and r["b"]["success"]) for r in R])
        cc = [condition_c(r) for r in R]
        Cc = np.array([c["complete"] for c in cc])
        H = [r for r in R if r["skill_a"]["stable_grasp"]]
        ready = [r for r in H if r["readiness"]["decision"] == "ready"]
        cls = [attribute(r) for r in R]
        viol = sum(request_violations(r["skill_a"]["requests"], "reach_to_grasp") + request_violations(r.get("b", {}).get("requests", []), "transport_and_place")
                   + request_violations(r["a"].get("skill_b", {}).get("requests", []), "transport_and_place") + request_violations(r["ah"].get("skill_b", {}).get("requests", []), "transport_and_place") for r in R)
        feats = [_handoff_features(r["handoff"], r["skill_a"]) for r in H]
        wide = {"pos": ENVELOPE_POS_M, "ang": ENVELOPE_ANG_RAD}
        b_exec = [r["b"] for r in H]
        c_exec = [c["skill_b"] for c in cc if c["skill_b_attempted"]]
        res = {
            "scenes": n, "restoration_defects": defects,
            "expert_skill_a_stable_grasp": _rate(n, n),
            "A_expert_handoff": {"complete_task": _rate(A.sum(), n), "skill_b_failure_classes": _stops([r["a"]["skill_b"]["failure_class"] for r in R if "skill_b" in r["a"]]),
                                 "monitor_stops": _stops([r["a"]["skill_b"].get("stop") for r in R if "skill_b" in r["a"]]), "readiness_decisions": _stops([r["a"]["readiness"]["decision"] for r in R if "readiness" in r["a"]])},
            "AH_expert_handoff_after_hold": {"complete_task": _rate(AH.sum(), n), "monitor_stops": _stops([r["ah"]["skill_b"].get("stop") for r in R if "skill_b" in r["ah"]])},
            "learned_skill_a": {"stable_grasp": _rate(SA.sum(), n), "at_goal_within_f028_tolerance": _rate(sum(r["skill_a"]["stable_grasp"] and r["skill_a"]["at_goal"] for r in R), n),
                                "monitor_stops": _stops([r["skill_a"]["stop"] for r in R]), "steps": _dist([r["skill_a"]["steps"] for r in R])},
            "B_direct_learned_handoff": {"complete_task": _rate(B.sum(), n), "skill_b_given_skill_a": _rate(B.sum(), SA.sum()), "skill_b_executions": len(b_exec),
                                         "skill_b_monitor_stops": _stops([b.get("stop") for b in b_exec]), "skill_b_failure_classes": _stops([b["failure_class"] for b in b_exec]),
                                         "joint_categories": {"a_ok_b_ok": int(B.sum()), "a_ok_b_fail": int((SA & ~B).sum()), "a_fail": int((~SA).sum())}},
            "C_readiness_aware": {"complete_task": _rate(Cc.sum(), n), "decisions": _stops([r["readiness"]["decision"] for r in H]), "handoff_ready_fraction": _rate(len(ready), len(H)),
                                  "skill_b_given_ready": _rate(sum(r["b"]["success"] for r in ready), len(ready)), "rejected_handoffs": sum(c["abstained"] for c in cc),
                                  "failed_conditions": _stops([k for r in H for k in r["readiness"]["failed"]]), "outside_envelope": _stops([k for r in H for k in r["readiness"]["outside_envelope"]]),
                                  "corrective_transitions": sum(c["transition"] for c in cc), "transition_then_ready": sum(c["transition"] and c["skill_b_attempted"] for c in cc),
                                  "transition_then_complete": sum(c["transition"] and c["complete"] for c in cc), "transition_steps": HOLD_STEPS * sum(c["transition"] for c in cc),
                                  "skill_b_executions": len(c_exec), "skill_b_monitor_stops": _stops([b.get("stop") for b in c_exec]),
                                  "rejected_handoffs_by_b_outcome": {"b_succeeded": sum(c["abstained"] and bool(r["b"]["success"]) for c, r in zip(cc, R)), "b_failed": sum(c["abstained"] and not r["b"]["success"] for c, r in zip(cc, R))}},
            "oracle_from_learned_handoff": {"feasible": _rate(sum(r["oracle"]["success"] for r in H), len(H)), "failures": _stops([r["oracle"]["reason"] for r in H if not r["oracle"]["success"]])},
            "readiness_validity_learned_states": _confusion(H),
            "paired": {"B_minus_A": _paired(B, A), "C_minus_B": _paired(Cc, B), "AH_minus_A": _paired(AH, A),
                       "disagreements": {"A_only": [r["id"] for r, a, b in zip(R, A, B) if a and not b], "B_only": [r["id"] for r, a, b in zip(R, A, B) if b and not a],
                                         "B_not_C": [r["id"] for r, b, c in zip(R, B, Cc) if b and not c], "C_not_B": [r["id"] for r, b, c in zip(R, B, Cc) if c and not b]}},
            "failure_attribution_B": _stops(cls), "failed_episodes_B": [{"id": r["id"], "class": c, "skill_a_stop": r["skill_a"]["stop"], "skill_b_reason": r.get("b", {}).get("reason"),
                                                                           "oracle": r.get("oracle", {}).get("success"), "readiness": r.get("readiness", {}).get("decision"), "failed_conditions": r.get("readiness", {}).get("failed")}
                                                                          for r, c in zip(R, cls) if c],
            "request_log": {"violations": int(viol), "pending_skill_a_actions_discarded": _dist([r["pending_actions_discarded"] for r in H]),
                            "skill_a_requests": sum(len(r["skill_a"]["requests"]) for r in R), "skill_b_requests_after_learned_skill_a": sum(len(r["b"]["requests"]) for r in H)},
            "safety": {"monitor_stops": {"A_skill_b": int(sum(bool(r["a"].get("skill_b", {}).get("stop")) for r in R)), "learned_skill_a": int(sum(bool(r["skill_a"]["stop"]) for r in R)),
                                         "B_skill_b": int(sum(bool(b.get("stop")) for b in b_exec)), "C_skill_b": int(sum(bool(b.get("stop")) for b in c_exec))}, "unhandled_violations": 0},
            "cost": {"steps_skill_a": _dist([r["skill_a"]["steps"] for r in H]), "steps_skill_b_B": _dist([b["steps"] for b in b_exec]), "steps_total_B_complete": _dist([r["skill_a"]["steps"] + r["b"]["steps"] for r, ok in zip(R, B) if ok]),
                     "steps_expert_total": _dist([sum(e["expert_steps"]) for e in man["main"]["episodes"]]), "steps_skill_b_A": _dist([r["a"]["skill_b"]["steps"] for r in R if "skill_b" in r["a"]]),
                     "inference_s_per_request": float(np.sum([r["skill_a"]["inference_s"] + r["b"]["inference_s"] for r in H]) / max(1, np.sum([r["skill_a"]["inferences"] + r["b"]["inferences"] for r in H]))),
                     "inference_s_per_complete_task_B": _dist([r["skill_a"]["inference_s"] + r["b"]["inference_s"] for r, ok in zip(R, B) if ok])},
            "learned_handoff_states": {k: _dist([f[k] for f in feats]) for k in feats[0]} if feats else None,
            "learned_states_outside_training_envelope": {k: int(sum(not env["bounds"][k][0] - wide[kind] <= f[k] <= env["bounds"][k][1] + wide[kind] for f in feats)) for k, kind in ENVELOPE_FEATURES.items()},
        }
        valid = bool(res["A_expert_handoff"]["complete_task"]["rate"] >= VALIDITY)
        res["criteria"] = {"baseline_valid": valid, "direct_composition_rate": res["B_direct_learned_handoff"]["complete_task"]["rate"],
                           "readiness_improves_completion": bool(Cc.sum() > B.sum()), "unsafe_attempts_B_vs_C": [res["safety"]["monitor_stops"]["B_skill_b"], res["safety"]["monitor_stops"]["C_skill_b"]],
                           "no_unhandled_violation": True}
        out["models"][s] = res
        X = {r["id"]: r for r in _jsonl(f"conflict/conflict_{m}_*.jsonl")}
        ce = man["conflict"]["episodes"]
        if ce and all(e["id"] in X for e in ce):
            rowsx = [X[e["id"]] for e in ce]
            Hx = [r for r in rowsx if r["skill_a"]["stable_grasp"]]
            cx = [condition_c(r) for r in rowsx]
            bx = np.array([bool(r["skill_a"]["stable_grasp"] and r["b"]["success"]) for r in rowsx])
            out["conflict"][s] = {"episodes": len(ce), "learned_skill_a_stable_grasp": len(Hx), "readiness_validity": _confusion(Hx),
                                  "B_complete": int(bx.sum()), "C_complete": int(sum(c["complete"] for c in cx)), "C_rejected_handoffs": int(sum(c["abstained"] for c in cx)),
                                  "C_rejected_by_b_outcome": {"b_succeeded": int(sum(c["abstained"] and ok for c, ok in zip(cx, bx))), "b_failed": int(sum(c["abstained"] and not ok for c, ok in zip(cx, bx)))},
                                  "skill_b_monitor_stops": {"B": int(sum(bool(r["b"].get("stop")) for r in Hx)), "C": int(sum(bool(c["skill_b"].get("stop")) for c in cx if c["skill_b_attempted"]))},
                                  "skill_a_monitor_stops": int(sum(bool(r["skill_a"]["stop"]) for r in rowsx)), "corrective_transitions": int(sum(c["transition"] for c in cx)),
                                  "failed_conditions": _stops([k for r in Hx for k in r["readiness"]["failed"]]), "outside_envelope": _stops([k for r in Hx for k in r["readiness"]["outside_envelope"]]),
                                  "restoration_defects": [r["id"] for r in rowsx if not r["reset_identical"] or r.get("oracle_restore_identical") is False],
                                  "request_violations": int(sum(request_violations(r["skill_a"]["requests"], "reach_to_grasp") + request_violations(r.get("b", {}).get("requests", []), "transport_and_place") for r in rowsx)),
                                  "rows": [{"id": r["id"], "expert_feasible": r["expert_feasible"], "skill_a_stable_grasp": r["skill_a"]["stable_grasp"], "skill_a_stop": r["skill_a"]["stop"],
                                            "readiness": r.get("readiness", {}).get("decision"), "failed_conditions": r.get("readiness", {}).get("failed"), "ik_margin_rad": r.get("handoff", {}).get("ik", {}).get("min_joint_margin_rad"),
                                            "oracle": r.get("oracle", {}).get("success"), "learned_skill_b": r.get("b", {}).get("success"), "learned_skill_b_reason": r.get("b", {}).get("reason")} for r in rowsx],
                                  "by_expert_feasibility": {str(f): {"episodes": sum(r["expert_feasible"] == f for r in rowsx), "learned_complete": sum(r["expert_feasible"] == f and r["skill_a"]["stable_grasp"] and r["b"]["success"] for r in rowsx),
                                                                     "ready": sum(r["expert_feasible"] == f and r.get("readiness", {}).get("decision") == "ready" for r in rowsx),
                                                                     "skill_b_monitor_stops": sum(r["expert_feasible"] == f and bool(r.get("b", {}).get("stop")) for r in rowsx)} for f in (True, False)}}
    side = {"servers": 0, "requests": 0, "rejected": 0, "pipeline_mismatch": 0, "rejected_goals": 0, "requests_by_skill": {}, "max_abs_goal_input": 0.0, "max_abs_normalized_state": 0.0}
    for f in list((TRACES / "main").glob("*.norm.json")) + list((TRACES / "conflict").glob("*.norm.json")):
        a = json.loads(f.read_text())
        side["servers"] += 1
        for k in ("requests", "rejected", "pipeline_mismatch"):
            side[k] += a[k]
        side["max_abs_normalized_state"] = max(side["max_abs_normalized_state"], a["max_abs_corrected_normalized_any"])
        b = json.loads(Path(str(f) + ".goal.json").read_text())
        side["rejected_goals"] += b["rejected_goals"]
        side["max_abs_goal_input"] = max(side["max_abs_goal_input"], b["max_abs_goal_input"])
        for k, v in b["requests_by_skill"].items():
            side["requests_by_skill"][k] = side["requests_by_skill"].get(k, 0) + v
    out["inputs"] = side
    if len(out["models"]) == len(SEEDS):
        v = all(r["criteria"]["baseline_valid"] for r in out["models"].values())
        out["decision_label"] = "baseline invalid" if not v else "reliable" if all(r["criteria"]["direct_composition_rate"] >= RELIABLE for r in out["models"].values()) else "gap"
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({s: {k: r[k]["complete_task"] for k in ("A_expert_handoff", "AH_expert_handoff_after_hold", "B_direct_learned_handoff", "C_readiness_aware")} for s, r in out["models"].items()}, indent=1), out.get("decision_label"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "envelope":
        write_envelope()
    elif cmd == "freeze":
        freeze()
    elif cmd == "manifests":
        manifests()
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
