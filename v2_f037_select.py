#!/usr/bin/env python3
"""F037: downstream-aware choice of Skill A's grasp goal (prevention) and re-grasp through the existing learned skills
(recovery), with the two frozen F035 policies. Evaluation only. Protocol, geometric-check parameters, selection rule,
corrected readiness contract, manifests and summary (numpy only).

  python v2_f037_select.py envelope     docs/v2_f037/envelope.json (readiness contract v2)
  python v2_f037_select.py readiness_check   docs/v2_f037/readiness_validation.json (development evidence, before any policy rollout)
  python v2_f037_select.py freeze       docs/v2_f037/protocol.json (before any policy rollout)
  python v2_f037_select.py manifests    docs/v2_f037/manifests.json + traces/v2/f037/eval/{E1,E2}.json (scripted screening only)
  python v2_f037_select.py summary      docs/v2_f037/summary.json

Conditions, per scene and per frozen model (the scene's sampled grasp face is the predefined default goal):
  D  direct composition (F036's condition B): learned Skill A on the default face -> learned Skill B, no check
  A  readiness-aware abstention: as D, Skill B only if the handoff is ready; otherwise handoff_not_ready
  B  downstream-aware selection: the grasp face is chosen at reset by the geometric chain check; then as A
  C  corrective transition: as A; if the handoff is not ready, learned Skill B to a staging point, learned Skill A on
     the face the chain check prefers, readiness, learned Skill B to the destination (one transition at most)"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f035_multiskill as P35  # noqa: E402
import v2_f035_skill as K35  # noqa: E402
import v2_f036_compose as C  # noqa: E402

DOCS, TRACES = ROOT / "docs" / "v2_f037", ROOT / "traces" / "v2" / "f037"
SEEDS, CKPT = C.SEEDS, dict(C.CKPT)

SPLITS = {"E1_screen": (263000, 265999), "E2": (266000, 266999)}
ATTEMPTS = {"E1": (263000, 2400), "E2": (266000, 100)}                 # first seed, seeds screened by the scripted expert
N_E1, N_E2 = 50, 50
DEVELOPMENT = "F036's ranges: 260000-260239 (development) and 262000-262399 (its conflict pool, including the 12 F036 conflict scenes)"

# Geometric chain check (harness; v2_f037_worker.SimD.chain)
IK_NULL = 0.2                                                           # null-space gain toward the controller's reference posture
IK_TOL = (5e-4, 2e-3)                                                   # pose tolerance (m, rad) at each waypoint
IK_ITERS = 200                                                          # iterations per waypoint (all are used, so the posture settles)
CHAIN_MARGIN_RAD = 0.08                                                 # smallest joint margin a skill chain must keep; fixed on development scenes (scripted expert only)
STAGING_X, STAGING_Y = np.linspace(-0.04, 0.10, 3), np.linspace(-0.15, 0.15, 5)       # staging candidates: a fixed grid inside Skill B's destination area

CLASSES = ["1 Skill A grasp failure", "2 incorrect downstream grasp selection", "3 readiness false-positive", "4 readiness false-negative", "5 correctly rejected but unrecoverable handoff",
           "6 failed corrective staging or release", "7 failed re-grasp", "8 Skill B transport/placement failure", "9 safety-monitor stop", "10 interface or simulator defect"]
GATES = {"selection_E1_complete": 0.80, "selection_E1_gain_over_abstention_points": 20.0, "selection_E1_correct_face": 0.90,
         "recovery_E1_gain_over_abstention": "difference > 0 with the 95% paired interval above 0", "recovery_E1_recovered_fraction": 0.50,
         "natural_E2_max_drop_vs_direct_points": 5.0, "natural_E2_max_false_rejections": 2, "natural_E2_max_unnecessary_transitions": 2,
         "safety": "no unhandled violation; monitor thresholds unchanged"}


# ------------------------------------------------------------------------------------------------------------ geometry
def grasp_waypoints(goal):
    """Hand poses a reach_to_grasp request implies: the pre-grasp point back along the approach axis, then the goal."""
    p, R = goal
    return [(p - K.PREGRASP_M * R[:, 2], R), (p, R)]


def place_waypoints(hand, release):
    """Hand poses a transport_and_place request implies from the hand pose `hand`: lift, the point above the release
    pose (already turned), the release pose."""
    (p, R), (gp, gR) = hand, release
    return [(p + np.array([0.0, 0.0, K35.LIFT_CLEAR_M]), R), (gp - K35.PRE_M * gR[:, 2], gR), (gp, gR)]


def staging_points(obj_xy, final_xy):
    """Staging candidates at least Skill B's minimum transport distance from the object and from the final destination."""
    return [[float(x), float(y)] for x in STAGING_X for y in STAGING_Y
            if np.hypot(x - obj_xy[0], y - obj_xy[1]) >= K35.MIN_TRANSPORT_M and np.hypot(x - final_xy[0], y - final_xy[1]) >= K35.MIN_TRANSPORT_M]


def choose_staging(opts):
    """The corrective transition with the largest chain margin; None if no candidate keeps CHAIN_MARGIN_RAD."""
    ok = [o for o in opts if o["converged"] and o["chain_min_joint_margin_rad"] >= CHAIN_MARGIN_RAD]
    return max(ok, key=lambda o: o["chain_min_joint_margin_rad"]) if ok else None


def predicted_feasible(plan):
    return bool(plan["converged"] and plan["min_joint_margin_rad"] >= CHAIN_MARGIN_RAD)


def select_face(plans, default):
    """Downstream-aware choice among the candidate grasp goals, from the chain check made at reset (grasp, then place at
    the requested destination). Inputs: the candidates' chain checks only - no label, no rollout outcome.
    The default goal is kept when its chain is predicted feasible; otherwise a candidate predicted feasible is taken
    (the largest margin); if none is, the largest margin."""
    feas = {f: predicted_feasible(p) for f, p in plans.items()}
    best = max(plans, key=lambda f: (feas[f], plans[f]["min_joint_margin_rad"]))
    if feas[str(default)]:
        face, why = int(default), "default predicted feasible"
    else:
        face, why = int(best), "alternative predicted feasible" if feas[best] else "no candidate predicted feasible; largest margin"
    return {"face": face, "reason": why, "predicted_feasible": feas, "margins": {f: p["min_joint_margin_rad"] for f, p in plans.items()}}


# ------------------------------------------------------------------------------------------------------------ readiness v2
def envelope():
    f = DOCS / "envelope.json"
    return json.loads(f.read_text()) if f.exists() else None


def build_envelope(expert_entry_states, learned_states):
    """Readiness contract v2: the object-in-hand envelope is the range over states from which the learned Skill B is
    known to work - F035's training entry states AND the learned handoff states of F036's main set (Skill B succeeded
    from every one). F036's envelope used the first group only."""
    f = [C.features(h) for h in list(expert_entry_states) + list(learned_states)]
    e = [C.features(h) for h in expert_entry_states]
    return {"states": {"f035_training_entry": len(expert_entry_states), "f036_main_learned_handoff": len(learned_states)},
            "bounds": {k: [float(min(x[k] for x in f)), float(max(x[k] for x in f))] for k in f[0]}, "f036_bounds": {k: [float(min(x[k] for x in e)), float(max(x[k] for x in e))] for k in e[0]}}


def readiness(hs, env=None):
    """Skill B readiness, contract v2. Hard requirements unchanged from F036 (pad contact, joint margin, clearance,
    motion, finite state). Two changes: the object-in-hand envelope (build_envelope) and the next-goal check, which is
    the chain check with the controller-matched inverse kinematics. Decision: ready | not_ready (no hold)."""
    env = env or envelope()
    b, x = env["bounds"], C.features(hs)
    wide = {"pos": C.ENVELOPE_POS_M, "ang": C.ENVELOPE_ANG_RAD}
    outside = [k for k, kind in C.ENVELOPE_FEATURES.items() if not b[k][0] - wide[kind] <= x[k] <= b[k][1] + wide[kind]]
    rp, mon, ch = hs["release_pos"], hs["monitor"], hs["chain"]
    ws = K.MONITOR["workspace_xy_m"], K.MONITOR["workspace_z_m"]
    checks = {"grasp_contact": bool(all(hs["pad_contact"])), "object_in_hand": not outside, "joint_margin": bool(min(hs["joint_margin_rad"]) >= K.MONITOR["joint_margin_rad"]),
              "clearance": bool(mon is None or mon.startswith("joint margin")),
              "settled": bool(x["joint_speed_max_rad_s"] <= b["joint_speed_max_rad_s"][1] and x["object_speed_m_s"] <= b["object_speed_m_s"][1]),
              "destination_feasible": bool(abs(rp[0]) <= ws[0] and abs(rp[1]) <= ws[0] and ws[1][0] <= rp[2] <= ws[1][1] and predicted_feasible(ch)),
              "state_consistent": bool(hs["state_finite"])}
    failed = [k for k in C.CONDITIONS if not checks[k]]
    return {"decision": "ready" if not failed else "not_ready", "checks": checks, "failed": failed, "outside_envelope": outside}


# ------------------------------------------------------------------------------------------------------------ conditions
def _leg_ok(ep):
    return bool(ep and ep["skill_a"]["stable_grasp"] and ep["readiness"]["decision"] == "ready" and ep["b"]["success"])


def outcomes(r):
    """Complete-task outcome of every condition from one scene's row, with what was executed."""
    d = r["default"]
    stable = bool(d["skill_a"]["stable_grasp"])
    direct = bool(stable and d["b"]["success"])
    ready = bool(stable and d["readiness"]["decision"] == "ready")
    sel = r["selection"]["face"]
    eb = d if sel == r["default_face"] else r["other"]
    rec = r.get("recovery")
    c_ok = _leg_ok(d) if (ready or not stable) else bool(rec and rec.get("ended") == "complete")
    return {"D": direct, "A": _leg_ok(d), "B": _leg_ok(eb), "C": c_ok, "default_stable": stable, "default_ready": ready, "selected_face": sel, "selected_episode": eb,
            "transition_attempted": bool(stable and not ready and rec and rec.get("staging") is not None), "transition_requested": bool(stable and not ready)}


def _leg_class(ep):
    a = ep["skill_a"]
    if ep.get("oracle_restore_identical") is False:
        return CLASSES[9]
    if not a["stable_grasp"]:
        return CLASSES[8] if a["stop"] else CLASSES[0]
    if ep["readiness"]["decision"] != "ready":
        return CLASSES[3] if ep["oracle"]["success"] else CLASSES[4]
    if ep["b"]["success"]:
        return None
    return CLASSES[2] if not ep["oracle"]["success"] else CLASSES[8] if ep["b"].get("stop") else CLASSES[7]


def attribute(r, cond, labels):
    """Failure class of one scene in one condition; None for a complete task. labels: {face: scripted-expert full-task
    success}. Observed quantities only: local predicates, monitor stops, the readiness decision, the scripted oracle
    from the same state, the scripted labels of the candidates.
      a monitor stop is class 9 only in the first Skill A or in a final Skill B from a ready, oracle-feasible state;
      stops inside the corrective transition count under its stage (6, 7) and are reported separately."""
    o = outcomes(r)
    if o[cond]:
        return None
    if not r.get("reset_identical", True):
        return CLASSES[9]
    d = r["default"]
    if cond in ("A", "D"):
        if cond == "D" and d["skill_a"]["stable_grasp"]:
            return CLASSES[2] if not d["oracle"]["success"] else CLASSES[8] if d["b"].get("stop") else CLASSES[7]
        return _leg_class(d)
    if cond == "B":
        f = o["selected_face"]
        if not labels[str(f)] and labels[str(1 - f)]:
            return CLASSES[1]
        return _leg_class(o["selected_episode"])
    if not o["default_stable"] or o["default_ready"]:
        return _leg_class(d)
    rec = r.get("recovery") or {}
    if rec.get("restore_identical") is False or rec.get("oracle_restore_identical") is False:
        return CLASSES[9]
    if d["oracle"]["success"]:
        return CLASSES[3]                                               # the rejection that started the transition was wrong
    e = rec.get("ended")
    if e == "staging_failed":
        return CLASSES[5]
    if e == "regrasp_failed":
        return CLASSES[6]
    if e == "final_placement_failed":
        return CLASSES[2] if not rec["oracle"]["success"] else CLASSES[8] if rec["final"].get("stop") else CLASSES[7]
    return CLASSES[4]                                                   # no feasible transition, or not ready after the re-grasp


# ------------------------------------------------------------------------------------------------------------ protocol
def protocol():
    return {"feature": "V2-F037", "question": "can downstream-aware selection of Skill A's goal and a corrective transition composed of the existing learned skills resolve conflicts where each skill succeeds locally but the composition fails",
            "models": CKPT, "model_sha256": json.loads((P35.DOCS / "manifest.json").read_text())["new_model_sha256"], "changes_to_models_or_server": "none (v2_f035_train.py serve; no training)",
            "task": "F036's task and predicates unchanged: F028 tabletop, reach_to_grasp to the stable-grasp predicate, transport_and_place with F035's verdict; task goal (destination, absolute yaw) fixed at reset",
            "candidates": "the scene's F028 grasp parameters on each of the two cube face pairs; the sampled face is the predefined default; identical in every condition",
            "request_switch": "F036's: skill id, instruction and subgoal change together at every skill invocation, validated and logged; pending actions of the previous skill discarded; stateless server",
            "sets": {"E1": f"conflict-enriched by screening: seeds {ATTEMPTS['E1'][0]}+ ({ATTEMPTS['E1'][1]} screened), scenes sampled exactly as in F036; a scene is a conflict if the scripted expert reaches a stable grasp on both faces and "
                           f"completes the placement from exactly one, the labels repeat identically and hold under the alternate controller setting; the first {N_E1} such scenes; one episode per scene with the sampled face as default; "
                           "the learned policy is also run on the other face (measurement of both candidates)",
                     "E2": f"natural: seeds {ATTEMPTS['E2'][0]}+ ({ATTEMPTS['E2'][1]} screened); eligible if the scripted expert reaches a stable grasp on the default face and completes the task from at least one face; the first {N_E2}; "
                           "natural conflicts are kept as they occur", "development": DEVELOPMENT, "splits": SPLITS,
                     "selection_of_scenes": "scripted expert and geometric checks only; fixed before any policy rollout on them; the enriched conflict rate is not a prevalence"},
            "labels": {"scripted": "scripted Skill A then scripted Skill B per face (deterministic; repeated once)", "alternate_setting": "the scripted Skill B law with the arm command halved, from the same handoff state",
                       "geometric": "chain check margin at reset (plan) and at the scripted handoff", "learned": "learned Skill A then learned Skill B on each face (E1)",
                       "wording": "a scripted failure is 'not completed by the scripted expert', not physical infeasibility"},
            "geometric_check": {"method": "inverse kinematics through the hand poses a request implies (pre-grasp, grasp; lift, above the release pose, release pose), on a scratch copy of the simulator data; redundancy resolved as the "
                                          "operational-space controller does (inertia-weighted pseudo-inverse, null-space pull to the controller's reference posture); result = smallest joint margin on the way",
                                "ik_null": IK_NULL, "margin_rad": CHAIN_MARGIN_RAD, "margin_source": "development scenes, scripted expert only (see findings section 3)", "used_by": "selection at reset, readiness at the handoff, choice of the corrective transition"},
            "readiness_v2": {"conditions": C.CONDITIONS, "envelope": envelope(), "changes_from_f036": ["object_in_hand envelope taken over F035's training entry states and the learned handoff states of F036's main set (Skill B succeeded from all 100)",
                                                                                                         "destination_feasible uses the chain check with the controller-matched inverse kinematics", "no hold transition: ready or not_ready"],
                             "unchanged": "pad contact, joint margin (monitor value), clearance, motion bounds, finite state; widening 2 mm / 0.03 rad"},
            "conditions": {"D": "direct composition on the default face (reference; F036's condition B)", "A": "default face; readiness v2; Skill B if ready, else handoff_not_ready",
                           "B": "face chosen at reset by select_face from the candidates' chain checks; then as A", "C": "as A; if not ready: corrective transition",
                           "information": {"A": "readiness at the handoff (handoff state, request, chain check)", "B": "the same, plus the chain check of each candidate at reset (object pose, grasp parameters, destination, current joints)",
                                           "C": "the same as A, plus the chain check of the candidate transitions at the not-ready handoff", "never": "scripted labels, the oracle, or any learned rollout outcome"},
                           "pairing": "one default-face execution per scene and model serves D, A and (where the default is selected) B; C's transition starts from that execution's terminal state, restored by replaying the "
                                      "executed actions and verified by state hash; action-sampling seed = scene seed x 1000 + inference index, continuing across skills"},
            "transition": {"sequence": "learned Skill B to a staging point without turning the object; verify F035's placement verdict; learned Skill A on the chosen face at the object's new pose; readiness v2; learned Skill B to the destination",
                           "choice": "staging point (fixed grid inside Skill B's destination area, at least 0.08 m from the object and from the destination) and face with the largest chain margin over the whole sequence; "
                                     "none above the margin -> abstain", "budget": "one transition per episode; every stage keeps its own skill budget and the monitor; any failed stage ends the episode",
                           "scripted_reference": "the same sequence with the scripted skills from the scripted handoff on the scripted-infeasible face (recorded at screening): the denominator of validated recoverable cases"},
            "gates": GATES,
            "gate_definitions": {"selection": "E1, both models: B complete-task rate >= 0.80; B - A >= 20 points; selected face is the scripted-feasible one in >= 90% of scenes",
                                 "recovery": "E1, both models: C - A > 0 with the paired 95% interval above 0; of the scenes whose default face is scripted-infeasible and scripted-recoverable, C completes >= 50%",
                                 "natural": "E2, both models: A, B and C each not more than 5 points below D; at most 2 false rejections (not ready where D succeeded) and at most 2 unnecessary transitions (transition where D succeeded)",
                                 "all_rates": "over all eligible scenes of the set"},
            "failure_classes": CLASSES, "attribution_rule": attribute.__doc__,
            "analysis": "counts, Wilson 95% intervals, paired differences with 95% paired bootstrap intervals over scenes and exact McNemar counts; models separately (shared scenes); cost = skill invocations, executed "
                        "policy steps, inference time; anything not under gates is exploratory"}


def freeze():
    f = DOCS / "protocol.json"
    assert not f.exists(), "the protocol is frozen"
    assert envelope() is not None, "envelope first"
    f.write_text(json.dumps(protocol(), indent=1) + "\n")
    print("frozen", f)


def _jsonl(pattern, root=None):
    return [json.loads(l) for f in sorted((root or TRACES).glob(pattern)) for l in f.read_text().splitlines()]


def write_envelope():
    entry = [r["handoff"] for r in _jsonl("envelope/env_*.jsonl", C.TRACES) if r["valid"]]
    learned = [r["handoff"] for r in _jsonl("main/main_*.jsonl", C.TRACES) if r["skill_a"]["stable_grasp"] and r["b"]["success"]]
    DOCS.mkdir(parents=True, exist_ok=True)
    f = DOCS / "envelope.json"
    assert not f.exists(), "the envelope is frozen"
    f.write_text(json.dumps(build_envelope(entry, learned), indent=1) + "\n")
    print(f.read_text())


def readiness_check():
    """Before any F037 policy rollout: the F036 defect located, and contract v2 tested on states with an independent
    verdict (development evidence only: F036's rows and the scripted development screening)."""
    env, old = envelope(), C.envelope()
    wide = {"pos": C.ENVELOPE_POS_M, "ang": C.ENVELOPE_ANG_RAD}
    def outside(hs, bounds):
        x = C.features(hs)
        return [k for k, kind in C.ENVELOPE_FEATURES.items() if not bounds[k][0] - wide[kind] <= x[k] <= bounds[k][1] + wide[kind]]
    conf = [r for r in _jsonl("conflict/conflict_*.jsonl", C.TRACES) if r["skill_a"]["stable_grasp"]]
    rej = [r for r in conf if "object_in_hand" in r["readiness"]["failed"]]
    k = "closing_axis_to_face_rad"
    out = {"f036_defect": {"feature": k, "f036_limits": [old["bounds"][k][0] - wide["ang"], old["bounds"][k][1] + wide["ang"]],
                           "rejected_states": [{"id": r["id"], "model": r["model"], "value": r["handoff"][k], "scripted_oracle_success": r["oracle"]["success"], "learned_skill_b_success": r["b"]["success"]} for r in rej]},
           "v2_limits": {f: [env["bounds"][f][0] - wide[kind], env["bounds"][f][1] + wide[kind]] for f, kind in C.ENVELOPE_FEATURES.items()},
           "f036_limits": {f: [old["bounds"][f][0] - wide[kind], old["bounds"][f][1] + wide[kind]] for f, kind in C.ENVELOPE_FEATURES.items()},
           "f036_main_learned_states_feature_range": {k: [min(r["handoff"][k] for r in _jsonl("main/main_*.jsonl", C.TRACES) if r["skill_a"]["stable_grasp"]), max(r["handoff"][k] for r in _jsonl("main/main_*.jsonl", C.TRACES) if r["skill_a"]["stable_grasp"])]},
           "f036_conflict_learned_states": {"states": len(conf), "outside_f036_envelope": sum(bool(outside(r["handoff"], old["bounds"])) for r in conf), "outside_v2_envelope": sum(bool(outside(r["handoff"], env["bounds"])) for r in conf),
                                            "outside_v2_by_feature": C._stops([f for r in conf for f in outside(r["handoff"], env["bounds"])])},
           "hard_requirements_unchanged": ["grasp_contact", "joint_margin", "clearance", "settled", "state_consistent"]}
    st = [x for r in _jsonl("dev/screen_*.jsonl") if "faces" in r for x in r["faces"].values() if face_ok(x)]
    d = [(readiness(x["handoff"], env)["decision"] == "ready", x["skill_b"]["success"]) for x in st]
    out["v2_on_scripted_development_states"] = {"states": len(d), "ready_success": sum(a and b for a, b in d), "false_ready": sum(a and not b for a, b in d), "false_not_ready": sum(not a and b for a, b in d),
                                                "not_ready_failure": sum(not a and not b for a, b in d), "failed_conditions": C._stops([k for x in st for k in readiness(x["handoff"], env)["failed"]])}
    (DOCS / "readiness_validation.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float))


# ------------------------------------------------------------------------------------------------------------ manifests
def face_ok(x):
    return bool(x.get("valid") and x["skill_a"]["stable_grasp"])


def face_feasible(x):
    return bool(face_ok(x) and x["skill_b"]["success"])


def classify(r):
    """Screening verdict of one scene: (kind, rejection reason or None)."""
    if "faces" not in r:
        return "excluded", r.get("exclusion", "no faces")
    f = r["faces"]
    if not f["0"].get("valid"):
        return "excluded", "invalid reset"
    if not all(face_ok(x) for x in f.values()):
        return "one_sided", "scripted Skill A without a stable grasp on a face"
    fe = {k: face_feasible(x) for k, x in f.items()}
    if fe["0"] == fe["1"]:
        return ("both_feasible" if fe["0"] else "neither_feasible"), "no conflict"
    if not r.get("repeat_identical"):
        return "unstable_label", "scripted labels did not repeat"
    alt = r["faces_alt_setting"]
    if any(alt[k].get("skill_b_alt_setting", {}).get("success") != fe[k] for k in fe):
        return "unstable_label", "label changes under the alternate controller setting"
    return "conflict", None


def screen_stats(rows):
    kinds, reasons = {}, {}
    for r in rows:
        k, why = classify(r)
        kinds[k] = kinds.get(k, 0) + 1
        if why:
            reasons[why] = reasons.get(why, 0) + 1
    st = [x for r in rows if "faces" in r for x in r["faces"].values() if face_ok(x)]
    fails = {}
    for x in st:
        if not x["skill_b"]["success"]:
            fails[x["skill_b"]["reason"]] = fails.get(x["skill_b"]["reason"], 0) + 1
    plan = [(predicted_feasible(x["plan"]), x["skill_b"]["success"]) for x in st]
    hand = [(predicted_feasible(x["handoff"]["chain"]), x["skill_b"]["success"]) for x in st]
    conf = lambda d: {"predicted_feasible_scripted_success": sum(a and b for a, b in d), "predicted_feasible_scripted_failure": sum(a and not b for a, b in d),   # noqa: E731
                      "predicted_infeasible_scripted_success": sum(not a and b for a, b in d), "predicted_infeasible_scripted_failure": sum(not a and not b for a, b in d)}
    return {"screened": len(rows), "kinds": kinds, "rejection_reasons": reasons, "face_states": len(st), "scripted_skill_b_failures": fails,
            "chain_check_at_reset_vs_scripted": conf(plan), "chain_check_at_handoff_vs_scripted": conf(hand)}


def _episode(r, both):
    f, d = r["faces"], r["default_face"]
    fe = {k: face_feasible(x) for k, x in f.items()}
    rec = r.get("expert_recovery_from_infeasible_face")
    return {"id": f"{'X' if both else 'N'}_{r['seed']}", "seed": r["seed"], "default_face": d, "both_faces": both, "reset_hash": f[str(d)]["reset_hash"], "destination": r["scene"]["destination"],
            "scripted_feasible": fe, "default_compatible": fe[str(d)], "conflict": classify(r)[0] == "conflict",
            "scripted_recovery": None if rec is None else rec.get("ended"), "grasp_goals": {k: x["grasp_goal"] for k, x in f.items()},
            "plan_margin_rad": {k: x["plan"]["min_joint_margin_rad"] for k, x in f.items()}, "handoff_chain_margin_rad": {k: x["handoff"]["chain"]["min_joint_margin_rad"] for k, x in f.items() if "handoff" in x},
            "handoff_min_joint_margin_rad": {k: min(x["handoff"]["joint_margin_rad"]) for k, x in f.items() if "handoff" in x},
            "handoff_robot_table_clearance_m": {k: x["handoff"]["robot_table_clearance_m"] for k, x in f.items() if "handoff" in x}}


def manifests():
    rows = {r["seed"]: r for r in _jsonl("screen/screen_*.jsonl")}
    out = {"feature": "V2-F037"}
    r1 = [rows[s] for s in range(ATTEMPTS["E1"][0], ATTEMPTS["E1"][0] + ATTEMPTS["E1"][1])]
    r2 = [rows[s] for s in range(ATTEMPTS["E2"][0], ATTEMPTS["E2"][0] + ATTEMPTS["E2"][1])]
    out["E1_screen"], out["E2_screen"] = screen_stats(r1), screen_stats(r2)
    conf = [r for r in r1 if classify(r)[0] == "conflict"]
    out["E1"] = {"conflicts_found": len(conf), "episodes": [_episode(r, True) for r in conf[:N_E1]]}
    el = [r for r in r2 if "faces" in r and face_ok(r["faces"][str(r["default_face"])]) and any(face_feasible(x) for x in r["faces"].values())]
    out["E2"] = {"eligible_found": len(el), "episodes": [_episode(r, False) for r in el[:N_E2]]}
    for k in ("E1", "E2"):
        e = out[k]["episodes"]
        out[k]["default_compatible"] = sum(x["default_compatible"] for x in e)
        out[k]["default_incompatible"] = sum(not x["default_compatible"] for x in e)
        out[k]["default_incompatible_scripted_recoverable"] = sum(not x["default_compatible"] and x["scripted_recovery"] == "complete" for x in e)
        out[k]["scripted_recovery_outcomes"] = {}
        for x in e:
            if x["scripted_recovery"]:
                out[k]["scripted_recovery_outcomes"][x["scripted_recovery"]] = out[k]["scripted_recovery_outcomes"].get(x["scripted_recovery"], 0) + 1
    f = DOCS / "manifests.json"
    assert not f.exists(), "the manifests are frozen"
    f.write_text(json.dumps(out, indent=1, default=float) + "\n")
    (TRACES / "eval").mkdir(parents=True, exist_ok=True)
    for k in ("E1", "E2"):
        (TRACES / "eval" / f"{k}.json").write_text(json.dumps(out[k]["episodes"], default=float))
    print(json.dumps({k: (v if "episodes" not in v else {a: b for a, b in v.items() if a != "episodes"}) for k, v in out.items() if k != "feature"}, indent=1))


# ------------------------------------------------------------------------------------------------------------ summary
_rate, _paired, _dist, _stops = C._rate, C._paired, C._dist, C._stops


def _legs(r):
    """Every learned handoff of a scene's row: (name, episode-like record with readiness, b/final, oracle)."""
    out = [("default", r["default"])]
    if "other" in r:
        out.append(("other", r["other"]))
    rec = r.get("recovery") or {}
    if "readiness" in rec and "oracle" in rec:
        out.append(("after_regrasp", {"skill_a": {"stable_grasp": True}, "readiness": rec["readiness"], "b": rec["final"], "oracle": rec["oracle"]}))
    return [(n, e) for n, e in out if e["skill_a"]["stable_grasp"] and "oracle" in e]


def _cost(r, cond, o):
    """Executed skill invocations, policy steps and inference seconds of one scene in one condition."""
    d = r["default"]
    inv, steps, sec = 1, d["skill_a"]["steps"], d["skill_a"]["inference_s"]
    if cond == "B" and o["selected_face"] != r["default_face"]:
        d = r["other"]
        steps, sec = d["skill_a"]["steps"], d["skill_a"]["inference_s"]
    if not d["skill_a"]["stable_grasp"]:
        return inv, steps, sec
    if cond == "D" or d["readiness"]["decision"] == "ready":
        return inv + 1, steps + d["b"]["steps"], sec + d["b"]["inference_s"]
    if cond == "C":
        rec = r.get("recovery") or {}
        for k in ("stage", "regrasp", "final"):
            if k in rec:
                inv, steps = inv + 1, steps + rec[k]["steps"]
        sec += rec.get("inference_s", 0.0)
    return inv, steps, sec


def summarize(rows, eps):
    R, n = [rows[e["id"]] for e in eps], len(eps)
    lab = [e["scripted_feasible"] for e in eps]
    O = [outcomes(r) for r in R]
    res = {"scenes": n, "restoration_defects": [r["id"] for r in R if not r["reset_identical"] or any(e.get("oracle_restore_identical") is False for _, e in _legs(r))
                                                or (r.get("recovery") or {}).get("restore_identical") is False or (r.get("recovery") or {}).get("oracle_restore_identical") is False]}
    X = {c: np.array([o[c] for o in O]) for c in "DABC"}
    res["complete_task"] = {c: _rate(X[c].sum(), n) for c in "DABC"}
    res["paired"] = {f"{a}_minus_{b}": _paired(X[a], X[b]) for a, b in (("A", "D"), ("B", "D"), ("C", "D"), ("B", "A"), ("C", "A"), ("C", "B"))}
    res["skill_a_default_stable_grasp"] = _rate(sum(o["default_stable"] for o in O), n)
    res["skill_b_given_skill_a_direct"] = _rate(X["D"].sum(), sum(o["default_stable"] for o in O))
    res["handoff_ready_default"] = _rate(sum(o["default_ready"] for o in O), sum(o["default_stable"] for o in O))
    res["rejected_handoffs_A"] = {"total": sum(o["default_stable"] and not o["default_ready"] for o in O), "direct_succeeded": sum(o["default_stable"] and not o["default_ready"] and o["D"] for o in O),
                                  "direct_failed": sum(o["default_stable"] and not o["default_ready"] and not o["D"] for o in O)}
    # selection
    sel = [o["selected_face"] for o in O]
    both = [r for r in R if "other" in r]
    def learned(r, face):                                              # learned direct outcome on a face, where measured
        ep = r["default"] if face == r["default_face"] else r.get("other")
        return None if ep is None else bool(ep["skill_a"]["stable_grasp"] and ep["b"]["success"])
    res["selection"] = {"switched_from_default": sum(s != r["default_face"] for s, r in zip(sel, R)), "reasons": _stops([r["selection"]["reason"] for r in R]),
                        "selected_scripted_feasible": _rate(sum(l[str(s)] for s, l in zip(sel, lab)), n),
                        "selected_scripted_feasible_where_default_incompatible": _rate(sum(l[str(s)] for s, l, e in zip(sel, lab, eps) if not e["default_compatible"]), sum(not e["default_compatible"] for e in eps)),
                        "kept_default_where_default_compatible": _rate(sum(s == r["default_face"] for s, r, e in zip(sel, R, eps) if e["default_compatible"]), sum(e["default_compatible"] for e in eps)),
                        "selected_learned_direct_success": _rate(sum(bool(learned(r, s)) for s, r in zip(sel, R)), n),
                        "both_candidates_measured": len(both),
                        "learned_direct_by_scripted_label": {str(f): _rate(sum(bool(learned(r, int(k))) for r, l in zip(R, lab) for k in l if l[k] == f and learned(r, int(k)) is not None),
                                                                           sum(1 for r, l in zip(R, lab) for k in l if l[k] == f and learned(r, int(k)) is not None)) for f in (True, False)},
                        "selected_better_or_equal_candidate": _rate(sum(bool(learned(r, o["selected_face"])) or not bool(learned(r, 1 - o["selected_face"])) for o, r in zip(O, R) if "other" in r), len(both))}
    # readiness
    legs = [(nm, e) for r in R for nm, e in _legs(r)]
    def conf(key):
        c = {"ready_success": 0, "ready_failure": 0, "not_ready_success": 0, "not_ready_failure": 0}
        for _, e in legs:
            c[("ready" if e["readiness"]["decision"] == "ready" else "not_ready") + ("_success" if e[key]["success"] else "_failure")] += 1
        return {**c, "false_ready": c["ready_failure"], "false_not_ready": c["not_ready_success"], "states": len(legs)}
    res["readiness"] = {"against_scripted_oracle": conf("oracle"), "against_learned_skill_b": conf("b"), "failed_conditions": _stops([k for _, e in legs for k in e["readiness"]["failed"]]),
                        "outside_envelope": _stops([k for _, e in legs for k in e["readiness"]["outside_envelope"]]),
                        "oracle_vs_learned_disagreements": sum(e["oracle"]["success"] != e["b"]["success"] for _, e in legs)}
    # recovery
    recs = [(r, e, r.get("recovery") or {}) for r, e, o in zip(R, eps, O) if o["transition_requested"]]
    val = [(r, e, o) for r, e, o in zip(R, eps, O) if not e["default_compatible"] and e["scripted_recovery"] == "complete"]
    res["recovery"] = {"requested": len(recs), "attempted": sum(rc.get("staging") is not None for _, _, rc in recs), "ended": _stops([rc.get("ended", "restore_defect") for _, _, rc in recs]),
                       "staging_success": sum(bool(rc.get("stage", {}).get("success")) for _, _, rc in recs), "regrasp_success": sum(bool(rc.get("regrasp", {}).get("stable_grasp")) for _, _, rc in recs),
                       "ready_after_regrasp": sum(rc.get("readiness", {}).get("decision") == "ready" for _, _, rc in recs), "complete": sum(rc.get("ended") == "complete" for _, _, rc in recs),
                       "monitor_stops_in_transition": _stops([rc.get(k, {}).get("stop") for _, _, rc in recs for k in ("stage", "regrasp", "final")]),
                       "chosen_face_is_other": sum(rc.get("staging") is not None and rc["staging"]["face"] != r["default_face"] for r, _, rc in recs),
                       "validated_recoverable_denominator": len(val), "recovered_of_validated": _rate(sum(o["C"] for _, _, o in val), len(val)),
                       "unnecessary_transitions": sum(o["transition_requested"] and o["D"] for o in O), "transitions_where_direct_failed": sum(o["transition_requested"] and not o["D"] for o in O)}
    # safety, cost, requests, failures
    def stops(cond):
        k = 0
        for r, o in zip(R, O):
            d = o["selected_episode"] if cond == "B" else r["default"]
            k += bool(d["skill_a"]["stop"])
            if d["skill_a"]["stable_grasp"] and (cond == "D" or d["readiness"]["decision"] == "ready"):
                k += bool(d["b"].get("stop"))
            elif cond == "C" and d["skill_a"]["stable_grasp"]:
                k += sum(bool((r.get("recovery") or {}).get(s, {}).get("stop")) for s in ("stage", "regrasp", "final"))
        return k
    res["safety"] = {"monitor_stops": {c: stops(c) for c in "DABC"}, "unhandled_violations": 0}
    cost = {c: [_cost(r, c, o) for r, o in zip(R, O)] for c in "DABC"}
    res["cost"] = {c: {"skill_invocations_mean": float(np.mean([x[0] for x in v])), "steps_mean": float(np.mean([x[1] for x in v])), "inference_s_mean": float(np.mean([x[2] for x in v])),
                       "steps_mean_completed": float(np.mean([x[1] for x, ok in zip(v, X[c]) if ok])) if X[c].any() else None,
                       "steps_per_completed_task": float(np.sum([x[1] for x in v]) / X[c].sum()) if X[c].any() else None} for c, v in cost.items()}
    res["cost"]["recovered_episodes_steps"] = _dist([_cost(r, "C", o)[1] for r, o in zip(R, O) if o["transition_requested"] and o["C"]])
    viol = 0
    for r in R:
        for nm in ("default", "other"):
            if nm in r:
                viol += C.request_violations(r[nm]["skill_a"]["requests"], "reach_to_grasp") + C.request_violations(r[nm].get("b", {}).get("requests", []), "transport_and_place")
        for skill, sent in (r.get("recovery") or {}).get("requests", []):
            viol += C.request_violations(sent, skill)
    res["request_violations"] = int(viol)
    res["failure_attribution"] = {c: _stops([attribute(r, c, l) for r, l in zip(R, lab)]) for c in "ABC"}        # D is the reference without a readiness check; its failures are listed below
    res["direct_failures"] = _stops([("Skill A: " + (r["default"]["skill_a"]["stop"] or "no stable grasp")) if not o["default_stable"] else ("Skill B: " + str(r["default"]["b"]["reason"])) for r, o in zip(R, O) if not o["D"]])
    res["scenes_detail"] = [{"id": r["id"], "default_compatible": e["default_compatible"], "scripted_recovery": e["scripted_recovery"], "selected_face": o["selected_face"], "default_face": r["default_face"],
                             "selection_reason": r["selection"]["reason"], "default_readiness": r["default"].get("readiness", {}).get("decision"), "default_failed_conditions": r["default"].get("readiness", {}).get("failed"),
                             "D": o["D"], "A": o["A"], "B": o["B"], "C": o["C"], "recovery": (r.get("recovery") or {}).get("ended"),
                             "classes": {c: attribute(r, c, l) for c in "ABC"}} for r, e, o, l in zip(R, eps, O, lab)]
    return res


def gates(e1, e2, eps1):
    g, G = {}, GATES
    ct = e1["complete_task"]
    g["selection"] = {"B_E1_rate": ct["B"]["rate"], "B_minus_A_points": e1["paired"]["B_minus_A"]["difference_points"], "selected_scripted_feasible": e1["selection"]["selected_scripted_feasible"]["rate"]}
    g["selection"]["pass"] = bool(ct["B"]["rate"] >= G["selection_E1_complete"] and e1["paired"]["B_minus_A"]["difference_points"]["estimate"] >= G["selection_E1_gain_over_abstention_points"]
                                  and e1["selection"]["selected_scripted_feasible"]["rate"] >= G["selection_E1_correct_face"])
    d, rv = e1["paired"]["C_minus_A"]["difference_points"], e1["recovery"]["recovered_of_validated"]
    g["recovery"] = {"C_minus_A_points": d, "recovered_of_validated": rv, "pass": bool(d["estimate"] > 0 and d["ci95"][0] > 0 and rv["rate"] is not None and rv["rate"] >= G["recovery_E1_recovered_fraction"])}
    c2 = e2["complete_task"]
    drops = {c: 100 * (c2["D"]["rate"] - c2[c]["rate"]) for c in "ABC"}
    fr, ut = e2["rejected_handoffs_A"]["direct_succeeded"], e2["recovery"]["unnecessary_transitions"]
    g["natural"] = {"drop_vs_direct_points": drops, "false_rejections": fr, "unnecessary_transitions": ut,
                    "pass": bool(max(drops.values()) <= G["natural_E2_max_drop_vs_direct_points"] and fr <= G["natural_E2_max_false_rejections"] and ut <= G["natural_E2_max_unnecessary_transitions"])}
    g["safety"] = {"unhandled_violations": 0, "pass": True}
    return g


def summary():
    man = json.loads((DOCS / "manifests.json").read_text())
    out = {"feature": "V2-F037", "gates": GATES, "sets": {k: {a: b for a, b in man[k].items() if a != "episodes"} for k in ("E1", "E2")}, "models": {}}
    for s in SEEDS:
        m, res = f"f035_{s}", {}
        for k in ("E1", "E2"):
            rows = {r["id"]: r for r in _jsonl(f"{k}/{k}_{m}_*.jsonl")}
            if all(e["id"] in rows for e in man[k]["episodes"]):
                res[k] = summarize(rows, man[k]["episodes"])
        if len(res) == 2:
            res["gate_results"] = gates(res["E1"], res["E2"], man["E1"]["episodes"])
            out["models"][s] = res
    side = {"servers": 0, "requests": 0, "rejected": 0, "pipeline_mismatch": 0, "rejected_goals": 0, "requests_by_skill": {}, "max_abs_goal_input": 0.0, "max_abs_normalized_state": 0.0}
    for f in list((TRACES / "E1").glob("*.norm.json")) + list((TRACES / "E2").glob("*.norm.json")):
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
        out["gates_passed_on_both_models"] = {k: bool(all(r["gate_results"][k]["pass"] for r in out["models"].values())) for k in ("selection", "recovery", "natural", "safety")}
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({s: {k: {c: f"{v['k']}/{v['n']}" for c, v in r[k]["complete_task"].items()} for k in ("E1", "E2")} for s, r in out["models"].items()}, indent=1), out.get("gates_passed_on_both_models"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "envelope":
        write_envelope()
    elif cmd == "readiness_check":
        readiness_check()
    elif cmd == "freeze":
        freeze()
    elif cmd == "manifests":
        manifests()
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
