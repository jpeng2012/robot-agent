#!/usr/bin/env python3
"""V2-F042 study side: task lists from the scripted scans, the frozen protocol and the summary.

  python v2_f042_study.py tasks      atomic push tasks and composition tasks (T3, T2, T0) from traces/v2/f042/scan
  python v2_f042_study.py cf         counterfactual variants of the T3 tasks (decisions and executions only; no scripted label)
  python v2_f042_study.py freeze     write docs/v2_f042/protocol.json (refuses to overwrite)
  python v2_f042_study.py summary    gates and tables -> docs/v2_f042/summary.json"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f035_skill as K35  # noqa: E402
import v2_f039_bench as B  # noqa: E402
import v2_f039_study as S39  # noqa: E402
import v2_f042_bench as P  # noqa: E402

DOCS, TRACES = ROOT / "docs" / "v2_f042", ROOT / "traces" / "v2" / "f042"
OBJECTS = ["cube", "slab", "post", "can", "puck", "tube", "jar"]         # objects with obstacle scenes in F039's validated domain; the jar is in no push demonstration
TRAIN_OBJECTS = ["cube", "slab", "post", "can", "puck", "tube"]
CONDITIONS = ["fixed", "local", "adjacent", "multi", "adjacent_replan", "multi_replan"]
PER_OBJECT = {"atomic": 12, "T3": 6, "T2": 3, "CF": 3}
SEEDS = {"train": "300000 + 1000 k .. + 109 (k: index in TRAIN_OBJECTS)", "development": "310000-310999", "atomic": "320000 + 100 k .. + 29 (k: index in OBJECTS)",
         "composition, block on the destination": "330000 + 1000 k .. + 35", "composition, block beside the destination": "330500 + 1000 k .. + 19"}
GATES = {
    "A_min_success": 0.80, "A_min_direction": 0.95,
    "A": "atomic capability: the learned push succeeds on at least 80% of the held-out push goals, and the block moves along the requested direction (within 25 degrees) in at least 95% of the executions that move it",
    "B_min_effect": 0.80, "B_min_balanced_accuracy": 0.75,
    "B": "contract correctness: after a terminated learned push the block is within the push tolerance of its predicted position in at least 80% of cases; and over every executed grasp-then-place of the composition "
         "runs the placement check (A -> B verdict at the state the grasp was chosen in) predicts the outcome with balanced accuracy at least 0.75",
    "C_min_complete": 0.60, "C_max_monitor_stops": 0.10,
    "C": "three-skill composition: on T3 (tasks where scripted experts complete no two-skill plan and at least one three-skill plan) the multi-step planner completes at least 60% of the assigned tasks with monitor stops in at most 10%",
    "D_cf_change": 0.80, "D_cf_remain": 0.80,
    "D": "multi-step reasoning: on T3 the multi-step planner completes more tasks than adjacent-only and than local-only (paired difference, 95% interval above 0); and on the counterfactual pairs it changes the "
         "earlier decision in at least 80% of should-change pairs (push under the obstructed goal, no push under the far goal) and keeps the push in at least 80% of should-remain pairs",
    "E_min_no_push": 0.90, "E_max_regression_points": 10.0, "E_min_abstain": 0.80,
    "E": "recovery and regression: no condition executes more than 1 + MAX_REPLANS pushes; each replanning condition completes at least as many T3 tasks as the same look-ahead without replanning; on T2 (a two-skill "
         "plan completes) the multi-step planner pushes in at most 10% of tasks and completes within 10 points of the share scripted experts complete; on T0 (no plan found by the scripted search) it abstains in at least 80%"}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


_rate, paired = S39._rate, S39.paired


def _jsonl(pattern):
    return [json.loads(l) for f in sorted(TRACES.glob(pattern)) for l in f.read_text().splitlines()]


# ------------------------------------------------------------------------------------------------------------ tasks
def tasks():
    """Atomic: the first valid push goals per object on which the scripted expert is defined (its outcome does not
    select). Composition: T3 / T2 / T0 by the scripted labels of the scans; no learned-policy outcome is used."""
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    out = {"seeds": SEEDS, "per_object": PER_OBJECT, "sets": {}}
    at = []
    for o in OBJECTS:
        rows = [r for r in _jsonl(f"scan/atomic_{o}.jsonl") if r["valid"]][:PER_OBJECT["atomic"]]
        at += [{"id": f"atomic_{o}_{r['seed']}", "seed": r["seed"], "object": o, "k": r["push"]["k"], "dist_m": r["push"]["dist_m"], "reset_hash": r["reset_hash"], "scripted_success": r["expert"]["success"]} for r in rows]
    sets = {"atomic": at, "T3": [], "T2": [], "T0": []}
    scan = {"on": {}, "beside": {}}
    for o in OBJECTS:
        on = [r for r in _jsonl(f"scan/on_{o}.jsonl") if r["valid"]]
        be = [r for r in _jsonl(f"scan/beside_{o}.jsonl") if r["valid"]]
        scan["on"][o] = {"valid": len(on), "two_skill": int(sum(r["two_skill_complete"] for r in on)), "three_skill_only": int(sum(not r["two_skill_complete"] and r["three_skill_complete"] for r in on)),
                         "none": int(sum(not r["two_skill_complete"] and not r["three_skill_complete"] for r in on))}
        scan["beside"][o] = {"valid": len(be), "two_skill": int(sum(r["two_skill_complete"] for r in be))}

        def task(r, kind):
            t = {**r["task"], "id": f"{kind}_{o}_{r['seed']}", "reset_hash": r["reset_hash"], "set": kind}
            t["labels"] = {"two_skill": {x["id"]: x["complete"] for x in r["two_skill"]}, "pushes": {p["id"]: {"local": p["local"], "complete": p["complete"], "push_ok": p.get("push", {}).get("success"),
                                                                                                             "grasps": {x["id"]: x["complete"] for x in p["grasps"]}} for p in r["pushes"]}}
            return t
        sets["T3"] += [task(r, "T3") for r in on if not r["two_skill_complete"] and r["three_skill_complete"]][:PER_OBJECT["T3"]]
        sets["T0"] += [task(r, "T0") for r in on if not r["two_skill_complete"] and not r["three_skill_complete"]]
        sets["T2"] += [task(r, "T2") for r in be if r["two_skill_complete"]][:PER_OBJECT["T2"]]
    for name, ts in sets.items():
        (TRACES / "tasks" / f"{name}.json").write_text(json.dumps(ts, indent=1) + "\n")
        out["sets"][name] = {"tasks": len(ts), "by_object": dict(Counter(t["object"] for t in ts)), "sha256": _sha(TRACES / "tasks" / f"{name}.json")}
    t3 = sets["T3"]
    first = [next((k for k, v in t["labels"]["pushes"].items() if v["local"]), None) for t in t3]
    out["sets"]["T3"].update({"completing_pushes_of_8_mean": float(np.mean([sum(v["complete"] for v in t["labels"]["pushes"].values()) for t in t3])),
                              "first_locally_feasible_push_completes": int(sum(bool(f and t["labels"]["pushes"][f]["complete"]) for f, t in zip(first, t3))),
                              "default_push_completes": int(sum(t["labels"]["pushes"]["push_k0_d040"]["complete"] for t in t3))})
    out["scan"] = scan
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return out


def cf():
    """Counterfactual variants of the first T3 tasks per object: the scene, the object and the block are unchanged; only
    the placement goal differs. far: another destination at least 12 cm from the block (should change: no push needed);
    yaw: the same destination with the goal yaw turned by 10 degrees (should remain: the same push)."""
    t3 = json.loads((TRACES / "tasks" / "T3.json").read_text())
    out = []
    for o in OBJECTS:
        for t in [x for x in t3 if x["object"] == o][:PER_OBJECT["CF"]]:
            scene = B.sample_scene(t["seed"], o)
            base = {k: v for k, v in t.items() if k not in ("labels", "id", "set")}
            far = next((d for d in (K35.sample_destination(t["seed"] * 10 + j, scene["cube_xy"], zone=bool(j % 2)) for j in range(40)) if d is not None and np.hypot(d["xy"][0] - t["block_xy"][0], d["xy"][1] - t["block_xy"][1]) >= 0.12), None)
            d0 = scene["destination"]
            yaw = {**d0, "yaw": float(d0["yaw"] + np.radians(10.0) * (-1 if d0["yaw"] > 0 else 1))}
            out.append({**base, "id": f"CF_base_{o}_{t['seed']}", "set": "CF", "variant": "base", "pair": t["id"], "reset_hash": t["reset_hash"]})
            if far is not None:
                out.append({**base, "id": f"CF_far_{o}_{t['seed']}", "set": "CF", "variant": "far", "pair": t["id"], "destination": far, "reset_hash": t["reset_hash"]})
            out.append({**base, "id": f"CF_yaw_{o}_{t['seed']}", "set": "CF", "variant": "yaw", "pair": t["id"], "destination": yaw, "reset_hash": t["reset_hash"]})
    (TRACES / "tasks" / "CF_draft.json").write_text(json.dumps(out, indent=1) + "\n")
    print(len(out), dict(Counter(t["variant"] for t in out)))

# ------------------------------------------------------------------------------------------------------------ protocol
FAILURE_CLASSES = ["1 skill selection or planning: abstained on a task with a scripted plan, or executed a grasp its own placement check rejected or never examined",
                   "2 intermediate-goal generation: no goal in the planner's candidate sets completes (scripted labels)", "3 incorrect transition prediction: the placement check passed, the placement failed, and the scripted placement fails from the same state",
                   "4 atomic skill execution: a learned skill failed where its scripted counterpart succeeds or its own completion check failed", "5 observation or state estimation", "6 monitor stop"]


def protocol():
    import v2_f042_train as T
    merge = json.loads((T.MERGED / "meta" / "f042_merge.json").read_text())
    return {
        "feature": "V2-F042", "naming": "V1 has unrelated files f042_*; this milestone's files are v2_f042_* and docs/v2_f042",
        "question": "can an agent compose three independently executable goal-conditioned skills by reasoning about preconditions, effects and intermediate states, without retraining the existing skills",
        "baseline": {"commit": "4609245 (V2-F041)", "skills_a_b": {"checkpoint": "joint_s1000", "sha256": _sha(ROOT / S39.MODEL_PATH / "model.safetensors"), "status": "frozen; not retrained"},
                     "unchanged": "goal encoding, Skill A / B requests, monitors for A and B, joint thresholds, step budgets, completion criteria; F039's candidates and evaluator; F040's estimate boundary; F041's expansion"},
        "third_skill": {"choice": "push an obstruction: with the fingers closed, move a free-standing block along one of its face normals by a requested distance, lift and open",
                        "why": "it changes the scene the other two skills act in, has a parameterized goal with a measurable effect (block displacement), and its effect matters two skills later (placement clearance), not at the next skill",
                        "not_chosen": {"drawer": "no articulated fixture in the tabletop harness; RoboCasa drawer work so far is reach-to-grasp inside an already open drawer", "reorient": "Skill B already turns the object; a regrasp would reuse A and B"},
                        "environment_change": f"the obstacle of F039-F041 (fixed) is a free body here: 6 cm cube, density {P.BLOCK_DENSITY} kg/m3. Skills A and B treat it as before (any robot contact is a monitor stop). "
                                              "During the push only the gripper may touch it; arm contact, table contact, joint margin and displacement of the manipulated object remain stops",
                        "goal": {"vector": "F028's 24-D subgoal: end-effector part = hand pose at the end of the stroke, object part = the block (fresh at every observation), region part = block target and radius", "one_hot": P.PUSH_ONEHOT,
                                 "instruction": P.INSTRUCTION_C, "directions": 4, "distance_m": list(P.PUSH_RANGE_M)},
                        "completion": {"block_to_target_m": P.PUSH_POS_TOL_M, "yaw_change_rad": P.PUSH_YAW_TOL_RAD, "object_move_m": P.PUSH_OBJECT_MOVE_M, "hand_retreat_m": P.PUSH_RETREAT_DONE_M, "rest_move_m": K35.STABLE_MOVE_M, "max_steps": P.MAX_STEPS_C},
                        "expert": P.push_action.__doc__,
                        "training": {**T.TRAINING, "dataset": merge, "output": str(T.OUT.relative_to(ROOT)), "served_by": "v2_f035_train.py serve (unchanged)"}},
        "contracts": {k: {"onehot": c.onehot, "checkpoint": c.checkpoint, "goal_schema": c.goal_schema, "preconditions": c.preconditions, "expected_effects": c.expected_effects, "termination": c.termination,
                          "failure_conditions": c.failure_conditions, "safety": c.safety, "max_steps": c.max_steps} for k, c in P.CONTRACTS.items()},
        "planner": {"sequences": P.SEQUENCES, "plan": P.plan.__doc__, "push_candidates": P.push_candidates.__doc__, "budgets": {"push_goals_per_plan": P.MAX_PLANNED_PUSHES, "replans": P.MAX_REPLANS, "replan_block_m": P.REPLAN_BLOCK_M},
                    "world_model": "grasp options: F039's local check and evaluator (with F041's expanded set when the first set is rejected) on the object estimate, with the block at its observed or predicted position and the arm at its "
                                   "current or predicted joints; push options: stroke waypoints reachable with the planning joint margin, clear of the table and the object. Predicted effect of a push: the block at its target, yaw unchanged",
                    "state": "object: F040's estimate at exact state (L0). Block: observed pose, exact. No noise level is run in this milestone",
                    "monitoring": "after every skill the state is observed again and the remainder is planned from it; without replanning no further push is allowed (abstain if no grasp passes); with replanning one more push is"},
        "conditions": {"fixed": "push with the first candidate, then the default grasp, nothing checked", "local": "the first locally feasible push, then a locally feasible grasp",
                       "adjacent": "each skill checked with the next one only", "multi": "the whole remaining sequence checked", "adjacent_replan / multi_replan": "the same with one replan (a further push) allowed",
                       "oracle": "diagnostic, not executed: the scripted labels of the task lists (which pushes and grasps complete with scripted experts)", "execution": "conditions that decide alike share one execution; states are restored by exact replay"},
        "seeds": SEEDS, "tasks": json.loads((DOCS / "tasks.json").read_text()),
        "sets": {"atomic": "held-out push goals, 12 per object (7 objects; the jar is in no demonstration)", "T3": "block within 5 cm of the destination centre; scripted experts complete no two-skill plan and at least one three-skill plan",
                 "T2": "block beside the destination (F039's placement); a two-skill plan completes with scripted experts (regression)", "T0": "block on the destination; the scripted search found no completing plan (abstention expected)",
                 "CF": cf.__doc__},
        "selection_disclosure": "task sets are chosen by scripted-expert outcomes only (as F039 chose its conflict sets); the scripted search tries at most 4 grasp candidates per block position, so T0 means 'none found', not proven infeasible. "
                                "Before the freeze the learned push ran only on development seeds: a 2-task smoke test of the composition code (can, 310101 / 310102), after which the push termination was "
                                "made to require that the hand has been at the stroke height (a second push ended at its first step otherwise)",
        "metrics": {"primary": ["three-skill completion per assigned task", "completion minus fixed and minus adjacent-only (paired)", "first push among those labelled completing", "monitor stops", "abstention on T0", "recovery after replanning"],
                    "secondary": ["atomic success of each skill inside the episodes", "placement-check accuracy", "push effect error", "replans", "steps", "planning time"], "failure_classes": FAILURE_CLASSES},
        "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired differences with paired bootstrap intervals over tasks; anything outside the gates is exploratory"}

def amend():
    """Amendment 1 (after the first atomic test, before any composition run): goal encoding v2 of the push skill, a
    retrained checkpoint and a fresh held-out atomic set. Gates, composition sets and conditions are unchanged."""
    import v2_f042_train as T
    p = DOCS / "amendment_1.json"
    if p.exists():
        sys.exit(f"{p} exists")
    v1 = [r for r in _jsonl("runs/atomic_[0-9].jsonl") if r["valid"]]
    at = []
    for o in OBJECTS:
        rows = [r for r in _jsonl(f"scan/atomic2_{o}.jsonl") if r["valid"]][:PER_OBJECT["atomic"]]
        at += [{"id": f"atomic2_{o}_{r['seed']}", "seed": r["seed"], "object": o, "k": r["push"]["k"], "dist_m": r["push"]["dist_m"], "reset_hash": r["reset_hash"], "scripted_success": r["expert"]["success"]} for r in rows]
    (TRACES / "tasks" / "atomic2.json").write_text(json.dumps(at, indent=1) + "\n")
    rec = {"feature": "V2-F042", "amends": {"protocol_sha256": _sha(DOCS / "protocol.json")},
           "first_attempt": {"checkpoint": "traces/v2/train/f042_push_s1000 (goal encoding v1: end-effector part = hand pose at the END of the stroke)", "atomic_success": [int(sum(r["push"]["success"] for r in v1)), len(v1)],
                             "by_reason": dict(Counter(str(r["push"]["reason"]) for r in v1)), "gate_A": "fail (threshold 80%)",
                             "diagnosis": "on 5 development scenes the learned policy brought the hand down near the end-effector goal - the far side of the block - in 4 (the fifth never descended), as Skills A and B taught it to go to that goal; "
                                          "the stroke then starts on the wrong side. A representation defect of the request, not a planning result"},
           "change": {"goal_encoding_v2": "end-effector part = the hand pose the stroke STARTS from (behind the block, at the stroke height); object and region parts unchanged; expert law, completion criteria and tolerances unchanged",
                      "training": {**T.TRAINING, "dataset": json.loads((T.MERGED / "meta" / "f042_merge.json").read_text()), "output": str(T.OUT.relative_to(ROOT)), "note": "the same training seeds, fewer per object (80); same recipe and step count"},
                      "atomic_set": {"seeds": "320030 + 100 k .. + 29: not used by the first attempt", "tasks": len(at), "by_object": dict(Counter(t["object"] for t in at)), "sha256": _sha(TRACES / "tasks" / "atomic2.json")}},
           "unchanged": "every gate and threshold, the composition task lists (T3, T2, T0, CF), the planning conditions, budgets and analysis. No composition episode had been run with either checkpoint on a held-out seed",
           "disclosure": "the first attempt's held-out atomic outcomes were seen before the change; the second attempt is therefore scored on seeds the first never touched, and the first result stays in the record. "
                         "A 5-scene diagnostic run of the first checkpoint used development seeds"}
    p.write_text(json.dumps(rec, indent=1, default=float) + "\n")
    print("amendment", _sha(p), rec["first_attempt"]["atomic_success"], rec["change"]["atomic_set"])


def freeze():
    p = DOCS / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    p.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", _sha(p))

# ------------------------------------------------------------------------------------------------------------ summary
def load(name):
    return {r["id"]: r for r in _jsonl(f"runs/{name}_[0-9].jsonl")}


def _tasks(name):
    return json.loads((TRACES / "tasks" / f"{name}.json").read_text())


def outcome(r, cond, t):
    """One condition's episode on one task: counts, the first decision and the failure class."""
    if not r["valid"]:
        return {"complete": False, "abstain": False, "stop": False, "pushes": 0, "invalid": True, "cls": "harness", "first_push": None, "steps": 0, "planning_s": 0.0}
    e = r["conditions"][cond]
    pushes = [s["push"] for s in e["trail"] if "push" in s]
    ab = next((s["ab"] for s in e["trail"] if "ab" in s), None)
    last = e["trail"][-1] if e["trail"] else None
    stop = bool(any(p["stop"] for p in pushes) or (ab and (ab["skill_a"]["stop"] or ab.get("b", {}).get("stop"))))
    lab = t.get("labels")
    feasible = bool(lab and (any(lab["two_skill"].values()) or any(v["complete"] for v in lab["pushes"].values())))
    cls = None
    if not e["complete"]:
        if stop:
            cls = FAILURE_CLASSES[5]
        elif e["end"] == "abstain":
            cls = FAILURE_CLASSES[0] if feasible else "correct abstention"
        elif e["end"].startswith("push") or any(not p["success"] for p in pushes):
            cls = FAILURE_CLASSES[3]
        elif ab is None:
            cls = "harness"
        elif not ab["skill_a"]["stable_grasp"]:
            cls = FAILURE_CLASSES[3]
        else:
            opt = next(o for o in last["world"]["grasp_options"]["None"] if o["id"] == ab["id"])
            cls = FAILURE_CLASSES[0] if not opt["next_ok"] else FAILURE_CLASSES[3] if ab.get("oracle", {}).get("success") else FAILURE_CLASSES[2]
    first = e["trail"][0]["decisions"][cond] if e["trail"] else None
    steps = sum(p["steps"] for p in pushes) + (ab["skill_a"]["steps"] + ab.get("b", {}).get("steps", 0) if ab else 0)
    return {"complete": bool(e["complete"]), "abstain": e["end"] == "abstain", "stop": stop, "pushes": len(pushes), "invalid": False, "cls": cls, "first_push": first and first["push"], "first_action": first and first["action"],
            "steps": steps, "planning_s": float(sum(s["world"]["planning_s"]["grasp_sets_s"] + s["world"]["planning_s"]["push_s"] for s in e["trail"])), "push_ok": [bool(p["success"]) for p in pushes],
            "push_err": [p["prediction_error_m"] for p in pushes if p["done"]], "ab": ab, "last": last}


def _set(name, conds=CONDITIONS):
    ts, rows = _tasks(name), load(name)
    assert len(rows) == len(ts), (name, len(rows), len(ts))
    oc = {c: [outcome(rows[t["id"]], c, t) for t in ts] for c in conds}
    res = {"tasks": len(ts), "invalid": int(sum(o["invalid"] for o in oc[conds[0]])), "conditions": {}}
    for c in conds:
        v = oc[c]
        d = {"complete": _rate(sum(o["complete"] for o in v), len(v)), "abstained": int(sum(o["abstain"] for o in v)), "monitor_stops": int(sum(o["stop"] for o in v)), "pushed": int(sum(o["pushes"] > 0 for o in v)),
             "two_pushes": int(sum(o["pushes"] == 2 for o in v)), "max_pushes": int(max(o["pushes"] for o in v)), "failure_classes": dict(Counter(o["cls"] for o in v if o["cls"])),
             "steps_mean_executed": float(np.mean([o["steps"] for o in v if o["steps"]] or [0])), "planning_s_mean": float(np.mean([o["planning_s"] for o in v])),
             "push_success": [int(sum(sum(o["push_ok"]) for o in v if not o["invalid"])), int(sum(len(o["push_ok"]) for o in v if not o["invalid"]))]}
        lab = [(t, o) for t, o in zip(ts, v) if t.get("labels") and o["first_push"] in t["labels"]["pushes"]]
        d["first_push_labelled_completing"] = [int(sum(t["labels"]["pushes"][o["first_push"]]["complete"] for t, o in lab)), len(lab)]
        res["conditions"][c] = d
    res["paired_points"] = {f"{a} - {b}": paired([o["complete"] for o in oc[a]], [o["complete"] for o in oc[b]]) for a, b in (("multi", "fixed"), ("multi", "local"), ("multi", "adjacent"), ("adjacent", "local"), ("multi_replan", "multi"),
                                                                                                                               ("adjacent_replan", "adjacent")) if a in conds and b in conds}
    return res, oc, ts, rows


def summary():
    G = GATES
    # atomic
    at_t, at = _tasks("atomic2"), load("atomic2")                        # amendment 1: the retrained push on a fresh held-out set
    rows = [at[t["id"]] for t in at_t]
    val = [r for r in rows if r["valid"]]
    moved = [r for r in val if r["push"]["moved_m"] >= 0.01]

    def direction_ok(r):
        b0, b1 = np.asarray(r["push"]["predicted_block"]["xy"]), np.asarray(r["push"]["observed_block"]["xy"])
        d = P.push_dir(r["push"]["predicted_block"]["yaw"], r["k"])[:2]
        start = b0 - r["dist_m"] * d
        v = b1 - start
        return bool(v @ d / max(np.linalg.norm(v), 1e-9) >= np.cos(np.radians(25.0)))
    atomic = {"tasks": len(rows), "valid": len(val), "success": _rate(sum(r["push"]["success"] for r in val), len(val)), "by_object": {o: [int(sum(r["push"]["success"] for r in val if r["object"] == o)), int(sum(r["object"] == o for r in val))] for o in OBJECTS},
              "monitor_stops": int(sum(bool(r["push"]["stop"]) for r in val)), "failure_classes": dict(Counter(r["push"]["failure_class"] for r in val if not r["push"]["success"])),
              "final_err_m_median": float(np.median([r["push"]["final_err_m"] for r in val])), "final_err_m_p90": float(np.percentile([r["push"]["final_err_m"] for r in val], 90)),
              "direction_followed": _rate(sum(direction_ok(r) for r in moved), len(moved)), "steps_mean": float(np.mean([r["push"]["steps"] for r in val])), "wall_s_mean": float(np.mean([r["push"]["wall_s"] for r in val])),
              "scripted_expert_on_the_same_goals": [int(sum(t["scripted_success"] for t in at_t)), len(at_t)],
              "distance_response": float(np.corrcoef([r["dist_m"] for r in moved], [r["push"]["moved_m"] for r in moved])[0, 1])}
    ga = {"success": atomic["success"]["rate"], "direction": atomic["direction_followed"]["rate"], "pass": bool(atomic["success"]["rate"] >= G["A_min_success"] and atomic["direction_followed"]["rate"] >= G["A_min_direction"])}
    # composition
    t3, oc3, ts3, rows3 = _set("T3")
    t2, oc2, ts2, _ = _set("T2")
    t0, oc0, _, _ = _set("T0")
    seen, pairs, perr = set(), [], []
    for name, (oc, ts) in (("T3", (oc3, ts3)), ("T2", (oc2, ts2))):
        for c in CONDITIONS:
            for t, o in zip(ts, oc[c]):
                for e in o.get("push_err", []):
                    perr.append((name, t["id"], round(e, 6)))
                ab = o.get("ab")
                if ab and ab["skill_a"]["stable_grasp"]:
                    key = (t["id"], ab["id"], ab["skill_a"]["state_hash"])
                    if key not in seen:
                        seen.add(key)
                        opt = next(x for x in o["last"]["world"]["grasp_options"]["None"] if x["id"] == ab["id"])
                        pairs.append((bool(opt["next_ok"]), bool(ab["b"]["success"])))
    perr = sorted(set(perr))
    conf = S39.confusion(pairs)
    eff = _rate(sum(e[2] <= P.PUSH_POS_TOL_M for e in perr), len(perr))
    gb = {"push_effect_within_tolerance": eff, "push_effect_error_m_median": float(np.median([e[2] for e in perr] or [0])), "placement_check": conf,
          "pass": bool(eff["rate"] >= G["B_min_effect"] and (conf["balanced_accuracy"] or 0) >= G["B_min_balanced_accuracy"])}
    m = t3["conditions"]["multi"]
    gc = {"complete": m["complete"], "monitor_stop_rate": m["monitor_stops"] / t3["tasks"], "pass": bool(m["complete"]["rate"] >= G["C_min_complete"] and m["monitor_stops"] / t3["tasks"] <= G["C_max_monitor_stops"])}
    # counterfactual
    cft, cfr = _tasks("CF"), load("CF")
    cf_res = {}
    for c in ("multi", "adjacent"):
        ch, rm, det = [], [], []
        for b in [t for t in cft if t["variant"] == "base"]:
            d0 = cfr[b["id"]]["conditions"][c]["trail"][0]["decisions"][c] if cfr[b["id"]]["valid"] else None
            for v in [t for t in cft if t["pair"] == b["pair"] and t["variant"] != "base"]:
                e = cfr[v["id"]]["conditions"][c] if cfr[v["id"]]["valid"] else None
                d1 = e["trail"][0]["decisions"][c] if e else None
                if v["variant"] == "far":
                    ok = bool(d0 and d1 and d0["push"] is not None and d1["action"] == P.SELECT and d1["push"] is None)
                    ch.append(ok)
                else:
                    ok = bool(d0 and d1 and d0["push"] is not None and d1["push"] == d0["push"])
                    rm.append(ok)
                det.append({"pair": b["pair"], "variant": v["variant"], "base_push": d0 and d0["push"], "changed_push": d1 and d1["push"], "changed_action": d1 and d1["action"], "appropriate": ok, "changed_complete": bool(e and e["complete"])})
        cf_res[c] = {"should_change": _rate(sum(ch), len(ch)), "should_remain": _rate(sum(rm), len(rm)), "far_goal_complete": int(sum(x["changed_complete"] for x in det if x["variant"] == "far")),
                     "yaw_goal_complete": int(sum(x["changed_complete"] for x in det if x["variant"] == "yaw")), "pairs": det}
    pp = t3["paired_points"]
    gd = {"multi_minus_adjacent": pp["multi - adjacent"], "multi_minus_local": pp["multi - local"], "counterfactual_multi": {k: cf_res["multi"][k] for k in ("should_change", "should_remain")},
          "pass": bool(pp["multi - adjacent"]["ci95"][0] > 0 and pp["multi - local"]["ci95"][0] > 0 and cf_res["multi"]["should_change"]["rate"] >= G["D_cf_change"] and cf_res["multi"]["should_remain"]["rate"] >= G["D_cf_remain"])}
    maxp = max(d["max_pushes"] for s in (t3, t2, t0) for d in s["conditions"].values())
    k3 = lambda c: t3["conditions"][c]["complete"]["k"]                 # noqa: E731
    m2, m0 = t2["conditions"]["multi"], t0["conditions"]["multi"]
    ge = {"max_pushes_in_an_episode": int(maxp), "T3_complete": {c: k3(c) for c in CONDITIONS}, "T2_multi": {"complete": m2["complete"], "pushed": m2["pushed"], "scripted_two_skill_share": 1.0},
          "T0_multi": {"abstained": m0["abstained"], "tasks": t0["tasks"], "complete": m0["complete"]["k"], "monitor_stops": m0["monitor_stops"]},
          "pass": bool(maxp <= 1 + P.MAX_REPLANS and k3("multi_replan") >= k3("multi") and k3("adjacent_replan") >= k3("adjacent") and m2["pushed"] / t2["tasks"] <= 1 - G["E_min_no_push"]
                       and m2["complete"]["rate"] * 100 >= 100 - G["E_max_regression_points"] and m0["abstained"] / max(t0["tasks"], 1) >= G["E_min_abstain"])}
    skills = {}
    for c in CONDITIONS:
        ab = [o["ab"] for oc in (oc3, oc2) for o in oc[c] if o.get("ab")]
        skills[c] = {"skill_a_stable": [int(sum(a["skill_a"]["stable_grasp"] for a in ab)), len(ab)], "skill_b_success_from_stable": [int(sum(a["b"]["success"] for a in ab if a["skill_a"]["stable_grasp"])), int(sum(a["skill_a"]["stable_grasp"] for a in ab))]}
    oracle = {"T3_first_scripted_completing_push_exists": len(ts3), "note": "the scripted labels are the oracle diagnostic: every T3 task has a scripted three-skill plan, every T2 task a scripted two-skill plan, no T0 task a plan within the search"}
    out = {"feature": "V2-F042", "gates": G, "atomic": atomic, "T3": t3, "T2": t2, "T0": t0, "counterfactual": cf_res, "skills_inside_episodes": skills, "oracle": oracle,
           "gate_results": {"A_atomic": ga, "B_contract": gb, "C_three_skill": gc, "D_multi_step": gd, "E_recovery_regression": ge}}
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out["gate_results"], indent=1, default=float))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"tasks": tasks, "cf": cf, "amend": amend, "freeze": freeze, "summary": summary}.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    fn()
