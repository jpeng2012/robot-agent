#!/usr/bin/env python3
"""F039 study: protocol, task manifests and summaries of the generalized skill-transition benchmark (numpy only).

  python v2_f039_study.py freeze        docs/v2_f039/protocol.json (before any policy evaluation run)
  python v2_f039_study.py dev           docs/v2_f039/development.json (scripted development screening)
  python v2_f039_study.py atomic_tasks  traces/v2/f039/tasks/atomic.json
  python v2_f039_study.py gate_a        docs/v2_f039/gate_a.json (atomic skill coverage; fixes the supported domain)
  python v2_f039_study.py manifests     docs/v2_f039/manifests.json + traces/v2/f039/tasks/{E_joint,E_clear,E_ord,CF}.json (scripted screening only)
  python v2_f039_study.py summary       docs/v2_f039/summary.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f035_skill as K35  # noqa: E402
import v2_f036_compose as C  # noqa: E402
import v2_f039_bench as B  # noqa: E402

DOCS, TRACES = ROOT / "docs" / "v2_f039", ROOT / "traces" / "v2" / "f039"
MODEL = "joint_s1000"                                                   # the one fixed execution checkpoint (F038's joint-trained seed 1000, final)
MODEL_PATH = "traces/v2/train/f038_joint_s1000/checkpoints/last/pretrained_model"

ATOMIC_OBJECTS = ["cube", "bar", "slab", "post", "can", "puck", "tube", "bar_heavy", "brick", "jar"]
BLOCK_OBJECTS = ["cube", "slab", "post", "can", "puck", "tube", "jar"]   # objects with more than one closing axis
ATOMIC = {"first": 284000, "stride": 100, "plain": 10, "block_offset": 50, "block": 12}
EVAL = {"first": 285000, "stride": 400, "plain": 300, "block_offset": 300, "block": 60}
CF = {"first": 290000, "stride": 200, "plain": 24, "block_offset": 100, "block": 24, "dests": 3}
N_SET = 40                                                              # scenes per evaluation set (fewer if screening yields fewer)
TRIALS = 3
GATES = {"A_cell_skill_a": 0.80, "A_cell_skill_b": 0.80, "A_cell_min_n": 8, "A_min_objects": 4,
         "B_min_scenes_per_mechanism": 20,
         "C": "balanced accuracy of the transition evaluator (predicted state) on the learned outcome of every locally feasible candidate exceeds the local-only and the goal-blind baseline; paired bootstrap 95% interval over scenes above 0",
         "D_conflict": "E_joint and E_clear: transition minus direct > 0 and transition minus local-only > 0, 95% paired intervals above 0", "D_ordinary_max_drop_points": 5.0,
         "D_vs_f037": "adopt the transition evaluator over F037's rule only if it is better on at least one set (interval above 0) and not more than 5 points worse on any",
         "CF_should_change": 0.80, "CF_should_remain": 0.90}


def protocol():
    return {"feature": "V2-F039", "question": "can frozen goal-conditioned skills be composed across objects and intermediate goals by predicting skill-transition compatibility, without retraining",
            "execution_checkpoint": {"name": MODEL, "path": MODEL_PATH, "sha256": json.loads((ROOT / "docs/v2_f038/manifest.json").read_text())["joint_models_sha256"],
                                     "note": "one checkpoint for every comparison; no training, no change to the server (v2_f035_train.py serve)"},
            "unchanged": "policy contract, 24-D subgoal vector, instructions, completion criteria, monitor thresholds, step budgets (F028/F035); request switching (F036); chain check and its 0.08 rad margin (F037)",
            "objects": B.OBJECTS, "object_note": "rigid red objects substituted for the cube when the environment is built; the instruction strings are unchanged ('... the red cube ...')",
            "candidates": {"definition": B.candidates.__doc__, "pose": B.pose.__doc__, "local_check": B.local_check.__doc__,
                           "constants": {k: getattr(B, k) for k in ("MAX_GRASP_WIDTH_M", "PAD_HALF_M", "MIN_SITE_HEIGHT_M", "MIN_PAD_BELOW_TOP_M", "MAX_TOP_ABOVE_SITE_M", "HEIGHT_MID_M", "TILT_RAD", "OFFSET_FRACTION", "MIN_OFFSET_M", "CYL_AXES_DEG", "LOCAL_MARGIN_RAD")},
                           "source": "object geometry and simulator ground-truth pose (no perception in this milestone)"},
            "obstacle": {"half_m": B.BLOCK_HALF.tolist(), "gap_m": B.BLOCK_GAP_M, "min_from_object_m": B.BLOCK_MIN_FROM_OBJECT_M, "placement": B.block_pose.__doc__,
                         "monitor": "robot contact with the obstacle stops the episode, as robot contact with the table does (an added stop; no threshold relaxed)"},
            "transition_evaluator": {"definition": B.evaluate.__doc__, "mechanisms": B.MECHANISMS, "clearance_min_m": B.CLEAR_MIN_M, "kinematic_margin_rad": B.LOCAL_MARGIN_RAD, "settled": B.SETTLED, "in_hand_max_m": B.IN_HAND_MAX_M,
                                     "predicted_vs_actual": "selection uses the predicted handoff state only (candidate pose, object at rest, current joints); the actual handoff state is scored after Skill A and never used to choose",
                                     "constants_source": "set before the development screening or on it (scripted experts only); no policy outcome"},
            "selection": {"rules": B.select.__doc__, "blind_destinations": B.BLIND_DESTINATIONS},
            "splits": B.SPLITS, "seeds": {"atomic": ATOMIC, "evaluation": EVAL, "counterfactual": CF},
            "phase_2_atomic": {"objects": ATOMIC_OBJECTS, "block_objects": BLOCK_OBJECTS,
                               "per_candidate": ["learned Skill A (stable grasp; requested pose reached within F028's 10 mm / 10 degrees)", "learned Skill B from the learned handoff", "scripted Skill B from the same learned handoff (state restored by replay)",
                                                 "learned Skill B from the scripted handoff", "scripted Skill B from the scripted handoff"],
                               "cell": "object x candidate family (yaw, yaw/flip, offset, height, tilt)",
                               "covered": f"Skill A stable-grasp rate >= {GATES['A_cell_skill_a']} over locally feasible candidates, and learned Skill B success >= {GATES['A_cell_skill_b']} over scripted handoffs from which the scripted Skill B succeeds, "
                                          f"each with n >= {GATES['A_cell_min_n']}", "supported_domain": "the covered cells; an object is supported if its yaw cell is covered",
                               "gate_A": f"the control cube and at least {GATES['A_min_objects']} other objects supported, with at least one prism and one cylinder",
                               "attribution": "Skill A never stable -> atomic (not a composition failure); Skill B fails where the scripted Skill B succeeds from the same state -> Skill B execution; both fail -> the handoff state does not allow the placement"},
            "phase_4_sets": {"screening": "scripted Skill A then scripted Skill B on the default candidate; where it does not complete the task, on every candidate (and the default once more)",
                             "E_joint": "no obstacle; default not completed with a joint-margin stop; at least one other locally feasible candidate completes", "E_clear": "obstacle; default not completed with an obstacle-contact stop; at least one other locally feasible candidate completes",
                             "E_ord": "default completes (half without, half with the obstacle)", "size": N_SET, "restricted_to": "supported objects (Gate A); development and atomic seeds excluded",
                             "gate_B": f"at least {GATES['B_min_scenes_per_mechanism']} scenes for each of the two mechanisms",
                             "not_reproduced": "load / retention: no scripted retention failure in development (1.04 kg bar, 22 mm lever); initiation failures cannot be scripted and are reported as they occur in learned handoffs"},
            "phase_5": {"conditions": B.SELECTORS, "pairing": "identical scenes, candidates, checkpoint, monitors and budgets; one execution per (scene, candidate, trial) serves every condition that selects that candidate",
                        "trials": TRIALS, "trial_0": "every locally feasible candidate is executed (prediction accuracy); later trials execute the selected candidates only",
                        "oracle": "selection from the scripted outcomes of the screening (diagnostic upper reference; never available to the other rules)"},
            "phase_6": {"pairs": "same scene, candidates and (fixed) obstacle; two task goals that differ only in the destination: another table position without the obstacle, the position beside another side of the same obstacle with it",
                        "should_change": "the default completes under one goal and not the other (scripted), and another candidate completes where it does not",
                        "should_remain": "the default completes under both", "validation": "the transition rule's choice is executed by the frozen policy under each goal"},
            "gates": GATES,
            "analysis": "counts with Wilson 95% intervals; paired differences with paired bootstrap intervals over scenes (trials averaged within a scene); per object category and mechanism; anything outside the gates is exploratory"}


def freeze():
    DOCS.mkdir(parents=True, exist_ok=True)
    f = DOCS / "protocol.json"
    assert not f.exists(), "the protocol is frozen"
    f.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", f)


def _jsonl(pattern):
    return [json.loads(l) for f in sorted(TRACES.glob(pattern)) for l in f.read_text().splitlines()]


def _rate(k, n):
    lo, hi = K.wilson(int(k), int(n))
    return {"k": int(k), "n": int(n), "rate": float(k / n) if n else None, "ci95": [lo, hi]}


# ------------------------------------------------------------------------------------------------------------ tasks
def _seeds(spec, obj, objects, block):
    i = objects.index(obj)
    first = spec["first"] + spec["stride"] * i + (spec["block_offset"] if block else 0)
    return range(first, first + spec["block" if block else "plain"])


def atomic_tasks():
    out = []
    for obj in ATOMIC_OBJECTS:
        for block in (False, True):
            if block and obj not in BLOCK_OBJECTS:
                continue
            for seed in _seeds(ATOMIC, obj, ATOMIC_OBJECTS, block):
                if B.sample_scene(seed, obj)["destination"] is None:
                    continue
                out.append({"id": f"{'AB' if block else 'AP'}_{obj}_{seed}", "seed": seed, "object": obj, "block_side": (seed // 2) % 4 if block else None, "candidates": "all"})
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    f = TRACES / "tasks" / "atomic.json"
    assert not f.exists(), "task list exists"
    f.write_text(json.dumps(out))
    print(len(out), "atomic tasks")


# ------------------------------------------------------------------------------------------------------------ development
def _runs(c, scene):
    """Every scripted Skill B execution recorded for a screened candidate: (block side, record, actual, predicted)."""
    if "skill_b" not in c:
        return []
    out = [(scene["block_side"], c["skill_b"], c["actual"], c["predicted"])]
    return out + [(x["block_side"], x["skill_b"], x["actual"], p) for x, p in zip(c.get("alt", []), c.get("predicted_alt", [])) if "skill_b" in x]


def mechanism(b):
    """Mechanism of a failed transport-and-place, from the harness verdict."""
    r = str(b["reason"])
    return None if b["success"] else "joint_limit" if "joint margin" in r else "clearance" if "obstacle" in r else "other: " + r


def development():
    rows = _jsonl("dev/*.jsonl")
    out = {"scenes": len(rows), "valid": sum(bool(r.get("valid")) for r in rows), "objects": {}}
    conf = {s: {} for s in ("predicted", "actual")}
    for r in rows:
        if not r.get("valid"):
            continue
        o = out["objects"].setdefault(r["object"] + ("+obstacle" if r["scene"]["block_side"] is not None else ""), {"scenes": 0, "candidates": 0, "locally_feasible": 0, "scripted_grasp": 0, "placements": 0, "placed": 0, "failures": {}})
        o["scenes"] += 1
        for c in r["candidates"]:
            o["candidates"] += 1
            o["locally_feasible"] += c["predicted"]["local"]["feasible"]
            o["scripted_grasp"] += bool(c.get("skill_a", {}).get("stable_grasp"))
            for _, b, act, pred in _runs(c, r["scene"]):
                o["placements"] += 1
                o["placed"] += b["success"]
                m = mechanism(b)
                if m:
                    o["failures"][m] = o["failures"].get(m, 0) + 1
                for src, s in (("predicted", pred), ("actual", act)):
                    v = B.evaluate(s["state"], s["checks"], r["object"])
                    k = ("feasible" if v["feasible"] else "+".join(v["failed"])) + " | " + (m or "placed")
                    conf[src][k] = conf[src].get(k, 0) + 1
    out["evaluator_vs_scripted"] = conf
    off = [(c["id"], b["success"]) for r in rows if r.get("valid") and r["object"] == "bar_heavy" for c in r["candidates"] if c["family"] == "offset" for _, b, _, _ in _runs(c, r["scene"])]
    out["load_probe"] = {"object": "bar_heavy", "mass_kg": B.mass("bar_heavy"), "lever_m": B.OFFSET_FRACTION * (0.045 - B.PAD_HALF_M), "off_centre_placements": len(off), "placed": sum(s for _, s in off)}
    out["note"] = "scripted experts only; the screening was stopped before its planned 40 scenes per configuration to free the machine (rows are complete scenes)"
    (DOCS / "development.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float))


# ------------------------------------------------------------------------------------------------------------ Gate A
def cell_of(x):
    return x["family"] + ("/flip" if "_f1_" in x["id"] else "")                # v2_f039_bench.cell from a recorded candidate id


def atomic_class(x):
    """Attribution of one learned candidate execution (protocol, phase 2)."""
    a = x["skill_a"]
    if not a["stable_grasp"]:
        return "skill_a: " + (f"monitor: {a['stop']}" if a["stop"] else "no stable grasp")
    if x["b"]["success"]:
        return "complete"
    if x.get("oracle") is None:
        return "restore defect"
    return "skill_b execution (scripted placement succeeds from the same state)" if x["oracle"]["success"] else "handoff state does not allow the placement (scripted fails too): " + str(mechanism(x["b"]) or x["b"]["reason"])


def gate_a():
    rows = _jsonl("atomic/atomic_t0_*.jsonl")
    tasks = json.loads((TRACES / "tasks" / "atomic.json").read_text())
    assert {r["id"] for r in rows} == {t["id"] for t in tasks}, "atomic runs incomplete"
    cells, objects = {}, {}
    for r in rows:
        blk = r.get("block") is not None
        o = objects.setdefault(r["object"], {"scenes": 0, "invalid_scenes": 0, "candidates": 0, "locally_infeasible": 0, "obstacle_b": [0, 0], "plain_b": [0, 0], "classes": {}, "request_violations": 0})
        o["scenes"] += 1
        if not r["valid"]:
            o["invalid_scenes"] += 1
            continue
        o["candidates"] += len(r["predictions"])
        o["locally_infeasible"] += sum(not p["local"]["feasible"] for p in r["predictions"].values())
        for x in r["candidates"]:
            c = cells.setdefault((r["object"], cell_of(x)), {"n": 0, "stable": 0, "at_goal": 0, "pos_err": [], "rot_err": [], "stops": {}, "b_learned_handoff": [0, 0], "b_learned_handoff_given_oracle": [0, 0],
                                                             "b_scripted_handoff_given_oracle": [0, 0], "scripted_handoffs": 0, "scripted_handoff_oracle_fail": 0})
            a = x["skill_a"]
            c["n"] += 1
            c["stable"] += a["stable_grasp"]
            c["at_goal"] += bool(a["stable_grasp"] and a["at_goal"])
            if a["stable_grasp"]:
                c["pos_err"].append(a["pos_err_m"])
                c["rot_err"].append(a["rot_err_rad"])
                c["b_learned_handoff"][0] += x["b"]["success"]
                c["b_learned_handoff"][1] += 1
                if x.get("oracle", {}).get("success"):
                    c["b_learned_handoff_given_oracle"][0] += x["b"]["success"]
                    c["b_learned_handoff_given_oracle"][1] += 1
            if a["stop"]:
                c["stops"][a["stop"]] = c["stops"].get(a["stop"], 0) + 1
            s = x["b_from_scripted_handoff"]
            if s.get("scripted_a", {}).get("stable_grasp"):
                c["scripted_handoffs"] += 1
                if s.get("oracle", {}).get("success"):
                    c["b_scripted_handoff_given_oracle"][0] += s["b"]["success"]
                    c["b_scripted_handoff_given_oracle"][1] += 1
                    k = "obstacle_b" if blk else "plain_b"
                    o[k][0] += s["b"]["success"]
                    o[k][1] += 1
                else:
                    c["scripted_handoff_oracle_fail"] += 1
            cl = atomic_class(x)
            o["classes"][cl] = o["classes"].get(cl, 0) + 1
            o["request_violations"] += a["request_violations"] + x.get("b", {}).get("request_violations", 0) + s.get("b", {}).get("request_violations", 0)
    G, out = GATES, {"feature": "V2-F039", "model": MODEL, "cells": {}, "objects": {}}
    for (obj, fam), c in sorted(cells.items()):
        ra, rb = _rate(c["stable"], c["n"]), _rate(*c["b_scripted_handoff_given_oracle"])
        enough = c["n"] >= G["A_cell_min_n"] and rb["n"] >= G["A_cell_min_n"]
        out["cells"][f"{obj}|{fam}"] = {"skill_a_stable": ra, "skill_a_at_goal": _rate(c["at_goal"], c["n"]), "pos_err_m_median": float(np.median(c["pos_err"])) if c["pos_err"] else None,
                                       "rot_err_rad_median": float(np.median(c["rot_err"])) if c["rot_err"] else None, "skill_a_stops": c["stops"],
                                       "skill_b_from_scripted_handoff": rb, "skill_b_from_learned_handoff": _rate(*c["b_learned_handoff"]), "skill_b_from_learned_handoff_where_scripted_succeeds": _rate(*c["b_learned_handoff_given_oracle"]),
                                       "scripted_handoffs": c["scripted_handoffs"], "scripted_placement_fails_from_scripted_handoff": c["scripted_handoff_oracle_fail"],
                                       "enough": bool(enough), "covered": bool(enough and ra["rate"] >= G["A_cell_skill_a"] and rb["rate"] >= G["A_cell_skill_b"])}
    for obj, o in objects.items():
        ob = _rate(*o["obstacle_b"])
        out["objects"][obj] = {**{k: v for k, v in o.items() if k not in ("obstacle_b", "plain_b")}, "skill_b_plain": _rate(*o["plain_b"]), "skill_b_beside_obstacle": ob,
                               "covered_cells": [k.split("|")[1] for k, v in out["cells"].items() if k.startswith(obj + "|") and v["covered"]],
                               "supported": bool(out["cells"].get(f"{obj}|yaw", {}).get("covered")),
                               "obstacle_scenes_supported": bool(ob["n"] >= G["A_cell_min_n"] and ob["rate"] >= G["A_cell_skill_b"])}
    sup = [o for o, v in out["objects"].items() if v["supported"] and o != "cube"]
    shapes = {B.OBJECTS[o]["shape"] for o in sup}
    out["supported_objects"] = sup
    out["gate_A"] = {"cube_supported": out["objects"]["cube"]["supported"], "other_objects_supported": len(sup), "shapes": sorted(shapes),
                     "pass": bool(out["objects"]["cube"]["supported"] and len(sup) >= G["A_min_objects"] and {"box", "cylinder"} <= shapes)}
    out["amendment_before_results"] = ("obstacle_scenes_supported (learned Skill B beside the obstacle, pooled over an object's cells, >= 0.80 with n >= 8) was added after the protocol was frozen and before any "
                                       "atomic result was read; it limits which objects enter the obstacle sets")
    (DOCS / "gate_a.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for k, v in out["cells"].items():
        print(f"{k:22s} A {v['skill_a_stable']['k']:3d}/{v['skill_a_stable']['n']:<3d} at-goal {v['skill_a_at_goal']['k']:3d}  B|scripted {v['skill_b_from_scripted_handoff']['k']:3d}/{v['skill_b_from_scripted_handoff']['n']:<3d} "
              f"B|learned {v['skill_b_from_learned_handoff']['k']:3d}/{v['skill_b_from_learned_handoff']['n']:<3d} covered {v['covered']}  stops {v['skill_a_stops']}")
    for k, v in out["objects"].items():
        print(k, "supported", v["supported"], "obstacle", v["obstacle_scenes_supported"], v["skill_b_beside_obstacle"]["k"], "/", v["skill_b_beside_obstacle"]["n"], v["classes"])
    print(out["gate_A"])


# ------------------------------------------------------------------------------------------------------------ manifests
def domain():
    g = json.loads((DOCS / "gate_a.json").read_text())
    return {o: {"families": v["covered_cells"], "obstacle": v["obstacle_scenes_supported"]} for o, v in g["objects"].items() if v["supported"]}


def _label(c, b=None):
    """Scripted full-task outcome of a screened candidate (for the scene's goal, or for the placement record `b`)."""
    b = c.get("skill_b") if b is None else b
    return bool(c["predicted"]["local"]["feasible"] and c.get("skill_a", {}).get("stable_grasp") and b and b["success"])


def classify(r, dom):
    """Screening verdict of one evaluation scene: (set or None, reason)."""
    if not r.get("valid"):
        return None, r.get("exclusion") or "invalid reset or obstacle placement"
    fam = dom[r["object"]]["families"]
    cs = [c for c in r["candidates"] if cell_of(c) in fam]
    d = r["candidates"][0]
    blk = r["scene"]["block_side"] is not None
    if blk and not dom[r["object"]]["obstacle"]:
        return None, "obstacle scenes not supported for the object"
    if not d["predicted"]["local"]["feasible"] or not d.get("skill_a", {}).get("stable_grasp"):
        return None, "default candidate not locally feasible or not grasped by the scripted expert"
    if d["skill_b"]["success"]:
        return "E_ord", None
    if not r.get("default_repeat_identical"):
        return None, "scripted label of the default did not repeat"
    if not any(_label(c) for c in cs[1:]):
        return None, "no other supported candidate completes"
    m = mechanism(d["skill_b"])
    if m == "joint_limit" and not blk:
        return "E_joint", None
    if m == "clearance" and blk:
        return "E_clear", None
    return None, f"default fails by another mechanism ({m}, obstacle={blk})"


def _round_robin(groups, n):
    out, i = [], 0
    while len(out) < n and any(groups.values()):
        for k in list(groups):
            if groups[k] and len(out) < n:
                out.append(groups[k].pop(0))
        i += 1
    return out


def _task(prefix, r, dom, dest=None, side="scene", labels=None, measure=None):
    t = {"id": f"{prefix}_{r['object']}_{r['seed']}", "seed": r["seed"], "object": r["object"], "block_side": r["scene"]["block_side"] if side == "scene" else side, "families": dom[r["object"]]["families"],
         "reset_hash": r["reset_hash"], "scripted": labels if labels is not None else {c["id"]: _label(c) for c in r["candidates"]}}
    if dest is not None:
        t["destination"] = dest
    if measure:
        t["measure"] = measure
    return t


def manifests():
    dom = domain()
    out = {"feature": "V2-F039", "domain": dom, "screening": {}, "sets": {}}
    sets = {"E_joint": {}, "E_clear": {}, "E_ord_plain": {}, "E_ord_obstacle": {}}
    for f in sorted((TRACES / "screen").glob("*.jsonl")):
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        obj = rows[0]["object"]
        st = {"screened": len(rows), "sets": {}, "exclusions": {}, "in_domain": obj in dom}
        for r in rows:
            if obj not in dom:
                continue
            k, why = classify(r, dom)
            if k == "E_ord":
                k = "E_ord_obstacle" if r["scene"]["block_side"] is not None else "E_ord_plain"
            if k:
                st["sets"][k] = st["sets"].get(k, 0) + 1
                sets[k].setdefault(obj, []).append(r)
            else:
                st["exclusions"][why] = st["exclusions"].get(why, 0) + 1
        out["screening"][f.stem] = st
    picked = {"E_joint": _round_robin(sets["E_joint"], N_SET), "E_clear": _round_robin(sets["E_clear"], N_SET),
              "E_ord": _round_robin(sets["E_ord_plain"], N_SET // 2) + _round_robin(sets["E_ord_obstacle"], N_SET // 2)}
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    for k, rows in picked.items():
        tasks = [_task(k, r, dom, measure="all") for r in rows]
        out["sets"][k] = {"scenes": len(tasks), "by_object": {o: sum(t["object"] == o for t in tasks) for o in dom}, "obstacle": sum(t["block_side"] is not None for t in tasks),
                          "default_scripted_feasible": sum(t["scripted"][next(iter(t["scripted"]))] for t in tasks),
                          "default_failure": {str(mechanism(r["candidates"][0]["skill_b"])): sum(str(mechanism(x["candidates"][0]["skill_b"])) == str(mechanism(r["candidates"][0]["skill_b"])) for x in rows) for r in rows},
                          "ids": [t["id"] for t in tasks]}
        f = TRACES / "tasks" / f"{k}.json"
        assert not f.exists(), "the task lists are frozen"
        f.write_text(json.dumps(tasks, default=float))
    # counterfactual pairs
    pairs = {"should_change": {}, "should_remain": {}}
    cf_tasks, cf_stats = {}, {}
    for f in sorted((TRACES / "cfscreen").glob("*.jsonl")):
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        obj = rows[0]["object"]
        if obj not in dom or (rows[0]["scene"]["block_side"] is not None and not dom[obj]["obstacle"]):
            continue
        kind = "obstacle" if rows[0]["scene"]["block_side"] is not None else "plain"
        for r in rows:
            if not r.get("valid") or not r.get("candidates"):
                continue
            cs = [c for c in r["candidates"] if cell_of(c) in dom[obj]["families"]]
            goals = [{"destination": None, "block_side": r["scene"]["block_side"], "labels": {c["id"]: _label(c) for c in cs}}]
            for j, alt in enumerate(r["alt_destinations"]):
                if all(len(c.get("alt", [])) <= j or c["alt"][j].get("restore_identical") for c in cs):
                    goals.append({"destination": alt["destination"], "block_side": alt["block_side"], "labels": {c["id"]: _label(c, c["alt"][j].get("skill_b")) if len(c.get("alt", [])) > j else False for c in cs}})
            d = cs[0]["id"]
            found = {}
            for a in range(len(goals)):
                for b in range(len(goals)):
                    if a == b:
                        continue
                    la, lb = goals[a]["labels"], goals[b]["labels"]
                    if la[d] and not lb[d] and any(v for i, v in lb.items() if i != d):
                        found.setdefault("should_change", (a, b))
                    if a < b and la[d] and lb[d]:
                        found.setdefault("should_remain_nontrivial" if any(la[i] != lb[i] for i in la) else "should_remain_trivial", (a, b))
            if "should_remain_nontrivial" in found or "should_remain_trivial" in found:
                found["should_remain"] = found.get("should_remain_nontrivial") or found["should_remain_trivial"]
            for typ in ("should_change", "should_remain"):
                if typ in found:
                    a, b = found[typ]
                    ids = []
                    for g in (a, b):
                        t = _task(f"CF_g{g}", r, dom, goals[g]["destination"], goals[g]["block_side"], goals[g]["labels"])
                        cf_tasks[t["id"]] = t
                        ids.append(t["id"])
                    pairs[typ].setdefault(f"{kind}:{obj}", []).append({"object": obj, "seed": r["seed"], "kind": kind, "base": ids[0], "changed": ids[1], "default": d,
                                                                      "nontrivial": typ == "should_change" or "should_remain_nontrivial" in found})
                    cf_stats[f"{typ}:{kind}"] = cf_stats.get(f"{typ}:{kind}", 0) + 1
    N_CF = 30
    chosen = {typ: _round_robin({k: v for k, v in pairs[typ].items() if k.startswith("plain")}, N_CF // 2) + _round_robin({k: v for k, v in pairs[typ].items() if k.startswith("obstacle")}, N_CF // 2) for typ in pairs}
    used = sorted({p[k] for v in chosen.values() for p in v for k in ("base", "changed")})
    f = TRACES / "tasks" / "CF.json"
    assert not f.exists(), "the task lists are frozen"
    f.write_text(json.dumps([cf_tasks[i] for i in used], default=float))
    out["counterfactual"] = {"pairs_found": cf_stats, "pairs": chosen, "tasks": len(used)}
    out["gate_B"] = {"E_joint": out["sets"]["E_joint"]["scenes"], "E_clear": out["sets"]["E_clear"]["scenes"],
                     "pass": bool(min(out["sets"]["E_joint"]["scenes"], out["sets"]["E_clear"]["scenes"]) >= GATES["B_min_scenes_per_mechanism"])}
    f = DOCS / "manifests.json"
    assert not f.exists(), "the manifests are frozen"
    f.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: {a: b for a, b in v.items() if a != "ids"} for k, v in out["sets"].items()}, indent=1), out["counterfactual"]["pairs_found"], {k: len(v) for k, v in chosen.items()}, out["gate_B"])


# ------------------------------------------------------------------------------------------------------------ summary
RULES = B.SELECTORS
CLASSES = ["1 Skill A: no stable grasp (atomic, not a composition failure)", "2 transition: joint limit in the placement", "3 transition: obstacle contact in the placement",
           "4 transition: initiation conditions not met at the handoff", "5 Skill B execution failure from a state the scripted placement completes", "6 other placement failure (the scripted placement fails too)",
           "7 interface or simulator defect"]


def paired(a, b, n_boot=10000):
    """Mean difference a - b over scenes (percentage points) with a paired bootstrap 95% interval."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0:
        return {"estimate": None, "ci95": [None, None], "n": 0}
    r = np.random.default_rng(39)
    idx = r.integers(0, len(a), (n_boot, len(a)))
    d = (a[idx] - b[idx]).mean(1) * 100
    return {"estimate": float((a - b).mean() * 100), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "n": int(len(a))}


def complete(x):
    return bool(x["skill_a"]["stable_grasp"] and x["b"]["success"])


def failure_class(x, valid=True):
    if not valid or x.get("oracle_restore_identical") is False:
        return CLASSES[6]
    if not x["skill_a"]["stable_grasp"]:
        return CLASSES[0]
    if x["b"]["success"]:
        return None
    m = mechanism(x["b"])
    if m == "joint_limit":
        return CLASSES[1]
    if m == "clearance":
        return CLASSES[2]
    v = B.evaluate(x["actual"]["state"], x["actual"]["checks"], x["_object"])
    if not v["verdicts"]["initiation"]:
        return CLASSES[3]
    return CLASSES[4] if x.get("oracle", {}).get("success") else CLASSES[5]


def _load(name):
    """rows[trial][task id] for one task list; candidates indexed by id."""
    tasks = json.loads((TRACES / "tasks" / f"{name}.json").read_text())
    rows = {}
    for f in sorted((TRACES / "runs").glob(f"{name}_t*_*.jsonl")):
        t = int(f.stem.split("_t")[-1].split("_")[0])
        for l in f.read_text().splitlines():
            r = json.loads(l)
            r["by_id"] = {x["id"]: {**x, "_object": r["object"]} for x in r.get("candidates", [])}
            rows.setdefault(t, {})[r["id"]] = r
    return tasks, rows


def predictors(r, i):
    """Feasibility predictions for candidate `i` of a scene's row: before Skill A (every rule's information) and, if it ran, after it."""
    p = r["predictions"][i]
    out = {"transition": bool(p["verdict"]["feasible"]), "local": bool(p["local"]["feasible"]), "goal_blind": bool(p["blind"] >= 0.5),
           "f037": bool(p["plan"]["converged"] and p["plan"]["min_joint_margin_rad"] >= B.LOCAL_MARGIN_RAD)}
    x = r["by_id"].get(i)
    if x and "actual" in x:
        out["transition_actual"] = bool(B.evaluate(x["actual"]["state"], x["actual"]["checks"], r["object"])["feasible"])
    return out


def confusion(pairs):
    """pairs: (predicted feasible, succeeded). False acceptance = predicted feasible among failures; false rejection = predicted infeasible among successes."""
    tp, fp = sum(p and y for p, y in pairs), sum(p and not y for p, y in pairs)
    fn, tn = sum(not p and y for p, y in pairs), sum(not p and not y for p, y in pairs)
    tpr, tnr = (tp / (tp + fn) if tp + fn else None), (tn / (tn + fp) if tn + fp else None)
    return {"n": len(pairs), "accepted_success": tp, "accepted_failure": fp, "rejected_success": fn, "rejected_failure": tn, "accuracy": (tp + tn) / len(pairs) if pairs else None,
            "balanced_accuracy": None if tpr is None or tnr is None else (tpr + tnr) / 2, "false_acceptance_rate": None if tnr is None else 1 - tnr, "false_rejection_rate": None if tpr is None else 1 - tpr}


def _bal(pairs):
    c = confusion(pairs)
    return c["balanced_accuracy"]


def prediction_gate(rows0, tasks, n_boot=4000):
    """Gate C on trial 0 (every locally feasible candidate executed): candidate-level prediction of the learned
    placement outcome, over candidates the learned Skill A grasped."""
    per_scene = []
    for t in tasks:
        r = rows0.get(t["id"])
        if not r or not r["valid"]:
            continue
        per_scene.append([(predictors(r, i), bool(x["b"]["success"]), bool(t["scripted"].get(i)) if i in t["scripted"] else None) for i, x in r["by_id"].items() if x["skill_a"]["stable_grasp"]])
    names = ["transition", "transition_actual", "f037", "goal_blind", "local"]
    flat = [c for s in per_scene for c in s]
    out = {"candidates": len(flat), "scenes": len(per_scene), "learned_success": sum(y for _, y, _ in flat), "vs_learned_placement": {n: confusion([(p[n], y) for p, y, _ in flat]) for n in names},
           "vs_scripted_label": {n: confusion([(p[n], l) for p, _, l in flat if l is not None]) for n in names if n != "transition_actual"}}
    r = np.random.default_rng(39)
    diffs = {n: [] for n in ("local", "goal_blind", "f037")}
    for _ in range(n_boot):
        samp = [c for j in r.integers(0, len(per_scene), len(per_scene)) for c in per_scene[j]]
        bt = _bal([(p["transition"], y) for p, y, _ in samp])
        for n in diffs:
            bn = _bal([(p[n], y) for p, y, _ in samp])
            if bt is not None and bn is not None:
                diffs[n].append(bt - bn)
    out["balanced_accuracy_difference"] = {f"transition_minus_{n}": {"estimate": out["vs_learned_placement"]["transition"]["balanced_accuracy"] - out["vs_learned_placement"][n]["balanced_accuracy"],
                                                                     "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]} for n, d in diffs.items() if d}
    return out


def summarize_set(name):
    tasks, rows = _load(name)
    trials = sorted(t for t in rows if all(x["id"] in rows[t] for x in tasks))
    res = {"scenes": len(tasks), "trials": trials, "by_object": {}}
    rules = [k for k in RULES if all(k in rows[trials[0]][t["id"]].get("selection", {k: 1}) for t in tasks)]
    S = {k: [] for k in rules}                                          # per scene: mean completion over trials
    sel, cls, steps, stops, exec_a, exec_b = {k: [] for k in rules}, {k: {} for k in rules}, {k: [] for k in rules}, {k: {} for k in rules}, [0, 0], [0, 0, 0, 0]
    invalid = []
    for t in tasks:
        r0 = rows[trials[0]][t["id"]]
        if not r0["valid"] or r0["reset_hash"] != t["reset_hash"]:
            invalid.append(t["id"])
        for k in rules:
            i = r0["selection"][k]["candidate"] if r0["valid"] else None
            sel[k].append(i)
            ok = []
            for tr in trials:
                r = rows[tr][t["id"]]
                x = r["by_id"].get(i) if r["valid"] else None
                assert x is not None or not r["valid"], (t["id"], k, tr)
                ok.append(bool(x and complete(x)))
                c = failure_class(x, True) if x else CLASSES[6]
                if c:
                    cls[k][c] = cls[k].get(c, 0) + 1
                if x:
                    steps[k].append(x["skill_a"]["steps"] + (x["b"]["steps"] if "b" in x else 0))
                    for st in (x["skill_a"]["stop"], x.get("b", {}).get("stop")):
                        if st:
                            stops[k][st] = stops[k].get(st, 0) + 1
            S[k].append(float(np.mean(ok)))
        for tr in trials:
            for x in rows[tr][t["id"]]["by_id"].values():
                exec_a[0] += x["skill_a"]["stable_grasp"]
                exec_a[1] += 1
                if x["skill_a"]["stable_grasp"]:
                    exec_b[0] += x["b"]["success"]
                    exec_b[1] += 1
                    if x.get("oracle", {}).get("success"):
                        exec_b[2] += x["b"]["success"]
                        exec_b[3] += 1
    n, T = len(tasks), len(trials)
    res["invalid_or_reset_mismatch"] = invalid
    res["complete_task"] = {k: {**_rate(round(sum(S[k]) * T), n * T), "scene_mean": float(np.mean(S[k]))} for k in rules}
    res["paired_points"] = {f"{a}_minus_{b}": paired(S[a], S[b]) for a, b in (("transition", "direct"), ("transition", "local"), ("transition", "f037"), ("transition", "goal_blind"), ("f037", "direct"), ("oracle", "transition")) if a in S and b in S}
    res["selection"] = {k: {"switched_from_default": sum(i != sel["direct"][j] for j, i in enumerate(sel[k])), "selected_scripted_feasible": _rate(sum(bool(t["scripted"].get(i)) for t, i in zip(tasks, sel[k]) if i in t["scripted"]), sum(i in t["scripted"] for t, i in zip(tasks, sel[k]))),
                            "reasons": C._stops([rows[trials[0]][t["id"]]["selection"][k]["reason"] for t in tasks if rows[trials[0]][t["id"]]["valid"]])} for k in rules}
    res["failure_classes"], res["monitor_stops"] = cls, stops
    res["steps_mean"] = {k: float(np.mean(v)) if v else None for k, v in steps.items()}
    res["skill_a_stable_grasp_executed"] = _rate(*exec_a)
    res["skill_b_from_stable_handoffs"] = _rate(exec_b[0], exec_b[1])
    res["skill_b_where_scripted_placement_succeeds"] = _rate(exec_b[2], exec_b[3])
    r0s = [rows[trials[0]][t["id"]] for t in tasks if rows[trials[0]][t["id"]]["valid"]]
    res["planning"] = {"candidates_per_scene_mean": float(np.mean([len(r["predictions"]) for r in r0s])), "locally_feasible_per_scene_mean": float(np.mean([sum(p["local"]["feasible"] for p in r["predictions"].values()) for r in r0s])),
                       "planning_s_per_scene_mean": float(np.mean([r["planning_s"] for r in r0s])), "note": "planning time includes the goal-blind reference (8 extra destinations per candidate); the transition rule alone needs one prediction per candidate"}
    # coverage and recall on trial 0 (every locally feasible candidate executed)
    cov = [any(complete(x) for x in r["by_id"].values()) for r in r0s]
    good = [(predictors(r, i)["transition"], complete(x)) for r in r0s for i, x in r["by_id"].items()]
    res["candidate_coverage"] = {"scenes_with_a_completing_candidate": _rate(sum(cov), len(cov)), "completing_candidates": sum(y for _, y in good), "feasible_candidate_recall_transition": _rate(sum(p and y for p, y in good), sum(y for _, y in good)),
                                 "selected_a_completing_candidate_where_one_exists": {k: _rate(sum(complete(r["by_id"][r["selection"][k]["candidate"]]) for r, c in zip(r0s, cov) if c), sum(cov)) for k in rules}}
    res["prediction"] = prediction_gate(rows[trials[0]], tasks)
    for o in sorted({t["object"] for t in tasks}):
        j = [i for i, t in enumerate(tasks) if t["object"] == o]
        res["by_object"][o] = {"scenes": len(j), **{k: float(np.mean([S[k][i] for i in j])) for k in rules}}
    res["scenes_detail"] = [{"id": t["id"], "selected": {k: sel[k][i] for k in rules}, "complete": {k: S[k][i] for k in rules}} for i, t in enumerate(tasks)]
    return res


def summarize_cf():
    man = json.loads((DOCS / "manifests.json").read_text())["counterfactual"]["pairs"]
    _, rows = _load("CF")
    rows = rows[0]
    out = {}
    for typ, ps in man.items():
        res = {"pairs": len(ps), "by_kind": {}, "rules": {}}
        for k in ("transition", "goal_blind", "f037", "local"):
            ok, val, detail = [], [], []
            for p in ps:
                a, b = rows[p["base"]], rows[p["changed"]]
                if not (a["valid"] and b["valid"]):
                    ok.append(False)
                    continue
                sa, sb = a["selection"][k]["candidate"], b["selection"][k]["candidate"]
                lab = {x["id"]: x for x in json.loads((TRACES / "tasks" / "CF.json").read_text())}[p["changed"]]["scripted"]
                good = bool(sa == p["default"] and sb != p["default"] and lab.get(sb)) if typ == "should_change" else bool(sa == p["default"] and sb == p["default"])
                ok.append(good)
                val.append((complete(a["by_id"][sa]), complete(b["by_id"][sb])))
                detail.append({"object": p["object"], "seed": p["seed"], "kind": p["kind"], "base": sa, "changed": sb, "appropriate": good, "executed_complete": list(val[-1])})
            res["rules"][k] = {"appropriate": _rate(sum(ok), len(ok)), "executed_complete_base": _rate(sum(v[0] for v in val), len(val)), "executed_complete_changed": _rate(sum(v[1] for v in val), len(val)), "pairs": detail}
        for kind in ("plain", "obstacle"):
            d = [x for x in res["rules"]["transition"]["pairs"] if x["kind"] == kind]
            res["by_kind"][kind] = {k: _rate(sum(x["appropriate"] for x in res["rules"][k]["pairs"] if x["kind"] == kind), len(d)) for k in res["rules"]}
        res["nontrivial"] = sum(p["nontrivial"] for p in ps)
        out[typ] = res
    return out


def representative():
    """One recorded trace per failure class and per evaluator error type (first in set, scene and candidate order; trial 0)."""
    out = {}
    for name in ("E_joint", "E_clear", "E_ord"):
        tasks, rows = _load(name)
        for t in tasks:
            r = rows[0][t["id"]]
            for i, x in r["by_id"].items():
                c = failure_class(x) or "complete"
                p = r["predictions"][i]["verdict"]
                keys = [c]
                if x["skill_a"]["stable_grasp"]:
                    keys += ["evaluator: accepted, learned placement failed"] if p["feasible"] and not x["b"]["success"] else ["evaluator: rejected, learned placement succeeded"] if not p["feasible"] and x["b"]["success"] else []
                for k in keys:
                    out.setdefault(k, {"trace": f"traces/v2/f039/runs/{name}_t0_*.jsonl", "task": t["id"], "candidate": i, "object": r["object"], "obstacle": r["block"] is not None, "predicted_verdict": p,
                                       "actual_verdict": B.evaluate(x["actual"]["state"], x["actual"]["checks"], r["object"]) if "actual" in x else None, "skill_a": {k2: x["skill_a"][k2] for k2 in ("steps", "stop", "stable_grasp")},
                                       "skill_b": {k2: x["b"][k2] for k2 in ("success", "reason", "stop", "steps")} if "b" in x else None, "scripted_placement_from_the_same_state": x.get("oracle", {}).get("success")})
    return out


def summary():
    man = json.loads((DOCS / "manifests.json").read_text())
    out = {"feature": "V2-F039", "model": MODEL, "gates": GATES, "gate_A": json.loads((DOCS / "gate_a.json").read_text())["gate_A"], "gate_B": man["gate_B"], "sets": {k: summarize_set(k) for k in ("E_joint", "E_clear", "E_ord")}}
    out["counterfactual"] = summarize_cf()
    s, G = out["sets"], GATES
    pooled = {"candidates": 0}
    pc = {}
    for k in s:
        for n, c in s[k]["prediction"]["vs_learned_placement"].items():
            a = pc.setdefault(n, [0, 0, 0, 0])
            for j, key in enumerate(("accepted_success", "accepted_failure", "rejected_success", "rejected_failure")):
                a[j] += c[key]
    out["prediction_pooled"] = {n: confusion([(True, True)] * a[0] + [(True, False)] * a[1] + [(False, True)] * a[2] + [(False, False)] * a[3]) for n, a in pc.items()}
    gc = {k: all(s[k]["prediction"]["balanced_accuracy_difference"].get(f"transition_minus_{n}", {"ci95": [0]})["ci95"][0] > 0 for n in ("local", "goal_blind")) for k in ("E_joint", "E_clear")}
    gd = {k: bool(s[k]["paired_points"]["transition_minus_direct"]["ci95"][0] > 0 and s[k]["paired_points"]["transition_minus_local"]["ci95"][0] > 0) for k in ("E_joint", "E_clear")}
    drop = 100 * (s["E_ord"]["complete_task"]["direct"]["scene_mean"] - s["E_ord"]["complete_task"]["transition"]["scene_mean"])
    vs = {k: s[k]["paired_points"]["transition_minus_f037"] for k in s}
    cf = out["counterfactual"]
    out["gate_results"] = {"C_prediction": {"per_set": gc, "pass": bool(all(gc.values()))},
                           "D_end_to_end": {"conflict_sets": gd, "ordinary_drop_points": drop, "pass": bool(all(gd.values()) and drop <= G["D_ordinary_max_drop_points"])},
                           "D_vs_f037": {"points": vs, "better_on": [k for k, v in vs.items() if v["ci95"][0] > 0], "worse_by_more_than_5_on": [k for k, v in vs.items() if v["estimate"] < -5.0],
                                         "adopt": bool(any(v["ci95"][0] > 0 for v in vs.values()) and not any(v["estimate"] < -5.0 for v in vs.values()))},
                           "counterfactual": {"should_change": cf["should_change"]["rules"]["transition"]["appropriate"], "should_remain": cf["should_remain"]["rules"]["transition"]["appropriate"],
                                              "pass": bool((cf["should_change"]["rules"]["transition"]["appropriate"]["rate"] or 0) >= G["CF_should_change"] and (cf["should_remain"]["rules"]["transition"]["appropriate"]["rate"] or 0) >= G["CF_should_remain"])}}
    viol = sum(x["skill_a"]["request_violations"] + x.get("b", {}).get("request_violations", 0) for f in (TRACES / "runs").glob("*.jsonl") for l in f.read_text().splitlines() for x in json.loads(l).get("candidates", []))
    out["request_violations"] = int(viol)
    out["representative_traces"] = representative()
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for k, v in s.items():
        print(k, {r: f"{c['k']}/{c['n']}" for r, c in v["complete_task"].items()})
    print(json.dumps(out["gate_results"], indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"freeze": freeze, "dev": development, "atomic_tasks": atomic_tasks, "gate_a": gate_a, "manifests": manifests, "summary": summary}.get(cmd)
    if not callable(fn):
        sys.exit(__doc__)
    fn()
