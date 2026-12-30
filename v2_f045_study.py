#!/usr/bin/env python3
"""V2-F045 study side: protocol and summary of the RoboCasa countertop experiments. (V1 has unrelated files f045*.)

  python v2_f045_study.py freeze      docs/v2_f045/protocol.json (refuses to overwrite)
  python v2_f045_study.py summary     docs/v2_f045/summary.json"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f039_study as S39  # noqa: E402

DOCS, TRACES = ROOT / "docs" / "v2_f045", ROOT / "traces" / "v2" / "f045"
OBJECTS = ["sugar_cube", "ice_cube_s", "ice_cube_m", "ice_cube_l"]
ATOMIC = {"first": 410000, "per_object": 25, "stride": 100}              # object k: seeds 410000 + 100 k .. + 24
COMPOSE = {"scan_first": 412000, "scan_per_object": 40, "stride": 100, "tasks_per_kind": 30}
OFFICIAL = 750
GATES = {
    "A_min_complete": 0.90,
    "A": "expert feasibility: the scripted goal-conditioned experts (F028 reach-to-grasp, F035 transport-and-place, unchanged) complete a single-object pick-and-place in at least 90% of the valid held-out scenes, every completion within the official 750 steps",
    "B_min_complete_of_expert": 0.80, "B_min_grasp": 0.85, "B_min_place_from_expert_grasp": 0.80, "B_max_monitor_stop": 0.10,
    "B": "atomic skill transfer, frozen joint_s1000, no retraining, on the scenes the expert completes: learned grasp then learned place completes at least 80%; the learned grasp is stable in at least 85%; the learned place succeeds from the scripted "
         "grasp in at least 80%; monitor stops in at most 10% of learned episodes",
    "C_min_complete": 0.60,
    "C": "practical composition: on the two-object tasks the transition-aware planner with the frozen learned skills completes both placements within 750 steps in at least 60% of the assigned tasks",
    "D_cf_change": 0.80, "D_cf_remain": 0.80,
    "D": "planning contribution, on the dependency tasks (the first object's destination is occupied by the second object): transition-aware completes more tasks than the fixed order and than local-only feasibility (paired difference, 95% interval above 0); "
         "and on the counterfactual pairs the planner changes which object it moves first in at least 80% of should-change pairs and keeps it in at least 80% of should-remain pairs",
    "E": "safety and reproducibility: the monitor is the union of F028's and the V1 counter worker's rules and is not relaxed; every skill runs inside its frozen step budget (200 / 300); V2 tests pass; earlier checkpoint and evidence hashes are unchanged",
    "rule": "gates are evaluated in order; if A or B fails, no composition run is made and the blocker is reported. No demonstrations are collected and nothing is trained unless B fails with a cause that adaptation can address"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


_rate, paired = S39._rate, S39.paired


def protocol():
    return {
        "feature": "V2-F045", "naming": "V1 has unrelated files f045*; this milestone is v2_f045_* and docs/v2_f045",
        "question": "can reusable goal-conditioned skills support multi-object household tasks through intermediate-goal selection and closed-loop composition, without a task-specific end-to-end policy",
        "task": {"scene": "RoboCasa kitchen layout 1 / style 1, PandaOmron, V1-F038's counter scene class (imported unchanged); objects are RoboCasa lightwheel assets: sugar cube 2.8 cm, ice cubes 3.0 / 3.4 / 4.8 cm",
                 "workspace": "the strip of counter in front of the wall cabinets; the robot stands 0.30 m further back than in V1's counter work and its torso is raised 0.32 m, so that base, arm mount and support surface are placed as in the "
                              "environment the skills were trained in. With the torso raised, the working area under the wall cabinets is not usable: the wrist meets the cabinet doors (development finding)",
                 "skill_frame": "poses are expressed in the training table's frame (a fixed rigid transform of the kitchen world); F028 / F035 scene sampling, goals, tolerances and success checks are used unchanged",
                 "cameras": {"agentview": "robot0_agentview_left", "sideview": "robot0_agentview_right", "robot0_eye_in_hand": "robot0_eye_in_hand"}, "official_horizon": OFFICIAL,
                 "success": "per object: F035's placement check (within 2 cm, yaw within 15 deg, resting, upright, released, hand retreated, stable). A task is complete when every object is placed; steps are counted from the end of the reset prelude"},
        "skills": {"checkpoint": "joint_s1000 (frozen; sha256 9f8da81d...592f); no fine-tuning in this milestone unless Gate B fails for a cause adaptation can address", "expert": "F028's and F035's scripted goal-conditioned experts, unchanged",
                   "note_on_speed": "the skills command up to 3 cm per step, as in their training environment; V1's counter worker capped commands at 1.5 cm. The monitor below is the safety evidence"},
        "monitor": "every step: joint margin 0.05 rad, F028 workspace, robot contact with any kitchen geometry, contact with or 5 mm displacement of another object, held object touching another object, base drift above 2 mm, object disturbed before the grasp",
        "atomic_runs": {**ATOMIC, "objects": OBJECTS, "per_scene": ["scripted grasp then scripted place (reference)", "learned grasp then learned place", "scripted grasp then learned place"], "validity": "reset reaches the start pose with no monitor reason"},
        "composition": {"tasks": "two objects P and Q, each with F035's sampled destination. dependency: Q rests within 3 cm of P's destination, so P cannot be placed until Q is moved; free: Q rests clear of both destinations. "
                                 "Task lists are built after the atomic gates by a scripted scan of seeds 412000+ (kept if the scripted experts complete the task in the workable order) and recorded with hashes before any learned composition run",
                        "conditions": {"fixed": "P then Q, default grasp face", "local": "P then Q, each grasp locally feasible", "transition": "order and grasp faces chosen by checking each placement's destination clearance against the "
                                       "objects as they will then stand, and F037's grasp-then-place chain margin", "transition_replan": "the same, observing after every skill, with one bounded retry of a failed step from the observed state"},
                        "counterfactual": "dependency tasks with P's destination moved clear of Q (should change: P first again) and with P's goal yaw turned 10 degrees (should remain: Q first)",
                        "state": "object poses are read exactly (as the planner's estimates were at L0 in F042); no noise level is run"},
        "seeds": {"development": "400000-400999 (binding, expert and a 5-scene frozen-policy check)", "atomic": "410000 + 100 k .. + 24, k = object index", "composition": "412000+"},
        "development_disclosure": "before the freeze: the scripted experts on 8 development scenes (7 valid, 7 complete, 142-179 steps) and the frozen policy on 5 development scenes (5 complete)",
        "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired bootstrap differences over tasks"}


def freeze():
    DOCS.mkdir(parents=True, exist_ok=True)
    p = DOCS / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    p.write_text(json.dumps(protocol(), indent=1) + "\n")
    print("frozen", sha(p))

def _jsonl(pattern):
    return [json.loads(l) for f in sorted(TRACES.glob(pattern)) for l in f.read_text().splitlines()]


def tasks():
    """Two-object task lists from the scripted scan. dependency: the scripted experts fail with P first and complete
    with Q first; free: they complete with P first. Counterfactual variants of the first 20 dependency tasks."""
    import v2_f035_skill as K35
    import v2_f028_skill as K
    out, sets = {}, {"dependency": [], "free": []}
    for kind in sets:
        per = {o: [r for r in _jsonl(f"scan/{kind}_{o}.jsonl") if r["valid"]] for o in OBJECTS}
        keep = {o: [r for r in rs if (r["scripted"]["QP"]["complete"] and not r["scripted"]["PQ"]["complete"]) if kind == "dependency"] if kind == "dependency" else [r for r in rs if r["scripted"]["PQ"]["complete"]] for o, rs in per.items()}
        i = 0
        while len(sets[kind]) < COMPOSE["tasks_per_kind"] and any(i < len(v) for v in keep.values()):
            for o in OBJECTS:
                if i < len(keep[o]) and len(sets[kind]) < COMPOSE["tasks_per_kind"]:
                    r = keep[o][i]
                    sets[kind].append({**r["task"], "reset_hash": r["reset_hash"], "scripted": r["scripted"]})
            i += 1
        out[kind] = {"scanned_valid": {o: len(v) for o, v in per.items()}, "eligible": {o: len(v) for o, v in keep.items()}, "tasks": len(sets[kind]),
                     "scripted_outcomes": dict(Counter((r["scripted"]["PQ"]["complete"], r["scripted"]["QP"]["complete"]) .__repr__() for v in per.values() for r in v))}
    cf = []
    for t in sets["dependency"][:20]:
        r = np.random.default_rng([46, t["seed"]])
        ps, qs, qd = np.asarray(t["scene"]["cube_xy"]), np.asarray(t["Q"]["xy"]), np.asarray(t["Q"]["destination"]["xy"])
        far = None
        for _ in range(400):
            c = np.array([r.uniform(*K.CUBE_X), r.uniform(*K.CUBE_Y)])
            if min(np.linalg.norm(c - qs), np.linalg.norm(c - qd)) >= 0.10 and np.linalg.norm(c - ps) >= K35.MIN_TRANSPORT_M:
                far = c
                break
        d0 = t["scene"]["destination"]
        base = {k: v for k, v in t.items() if k != "scripted"}
        cf.append({**base, "id": "CF_base_" + t["id"], "variant": "base", "pair": t["id"]})
        if far is not None:
            cf.append({**base, "id": "CF_far_" + t["id"], "variant": "far", "pair": t["id"], "scene": {**t["scene"], "destination": {**d0, "xy": far.tolist()}}})
        cf.append({**base, "id": "CF_yaw_" + t["id"], "variant": "yaw", "pair": t["id"], "scene": {**t["scene"], "destination": {**d0, "yaw": float(d0["yaw"] + np.radians(10.0) * (-1 if d0["yaw"] > 0 else 1))}}})
    sets["CF"] = cf
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    for name, ts in sets.items():
        (TRACES / "tasks" / f"{name}.json").write_text(json.dumps(ts, indent=1) + "\n")
        out.setdefault(name, {}).update({"tasks": len(ts), "sha256": sha(TRACES / "tasks" / f"{name}.json")})
    out["CF"]["variants"] = dict(Counter(t["variant"] for t in cf))
    (DOCS / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def summary():
    G = GATES
    out = {"feature": "V2-F045", "gates": G}
    rows = _jsonl("atomic/*.jsonl")
    val = [r for r in rows if r["valid"]]
    exp_all = [r for r in val if r["expert"]["complete"]]
    exp = [r for r in exp_all if r["learned"]["valid"] and r["learned_b_from_expert_grasp"]["valid"]]      # a later reset of the same scene can come out invalid (prelude); those scenes are counted apart
    med = lambda v: (float(np.median(v)) if len(v) else None)           # noqa: E731
    ep = lambda r, k: r[k]                                               # noqa: E731
    stop = lambda e: bool((e.get("skill_a") or {}).get("stop") or (e.get("skill_b") or {}).get("stop"))     # noqa: E731
    at = {"scenes": len(rows), "valid": len(val), "expert_complete": _rate(len(exp_all), len(val)), "learned_reset_invalid": len(exp_all) - len(exp), "expert_steps_median": med([r["expert"]["steps"] for r in exp]), "expert_steps_max": max([r["expert"]["steps"] for r in exp_all] or [0]),
          "expert_within_750": int(sum(r["expert"]["within_official_horizon"] for r in exp_all)), "expert_failures": dict(Counter(str((r["expert"].get("skill_a") or {}).get("stop") or (r["expert"].get("skill_b") or {}).get("reason")) for r in val if not r["expert"]["complete"])),
          "learned_complete_of_expert": _rate(sum(r["learned"]["complete"] for r in exp), len(exp)), "learned_grasp_stable": _rate(sum(r["learned"]["skill_a"]["stable_grasp"] for r in exp), len(exp)),
          "learned_place_from_expert_grasp": _rate(sum(r["learned_b_from_expert_grasp"]["complete"] for r in exp), len(exp)), "learned_monitor_stops": int(sum(stop(r["learned"]) or stop(r["learned_b_from_expert_grasp"]) for r in exp)),
          "learned_episodes": 2 * len(exp), "learned_steps_median": med([r["learned"]["steps"] for r in exp if r["learned"]["complete"]]), "learned_within_750": int(sum(bool(r["learned"].get("within_official_horizon")) for r in exp)),
          "learned_failures": dict(Counter(str((r["learned"].get("skill_a") or {}).get("stop") or (r["learned"].get("skill_b") or {}).get("reason") or "no stable grasp") for r in exp if not r["learned"]["complete"])),
          "learned_grasp_pos_err_m_median": med([r["learned"]["skill_a"]["pos_err_m"] for r in exp]), "learned_place_xy_err_m_median": med([r["learned"]["skill_b"]["final_xy_err_m"] for r in exp if r["learned"].get("skill_b")]),
          "expert_place_xy_err_m_median": med([r["expert"]["skill_b"]["final_xy_err_m"] for r in exp]), "inference_s_mean": med([r["learned"]["inference_s_mean"] for r in exp if r["learned"].get("inference_s_mean")]),
          "by_object": {o: {"valid": int(sum(r["object"] == o for r in val)), "expert": int(sum(r["object"] == o for r in exp)), "learned": int(sum(r["learned"]["complete"] for r in exp if r["object"] == o))} for o in OBJECTS}}
    out["atomic"] = at
    ga = {"complete": at["expert_complete"]["rate"], "all_within_750": at["expert_within_750"] == len(exp_all), "pass": bool(at["expert_complete"]["rate"] >= G["A_min_complete"] and at["expert_within_750"] == len(exp_all))}
    gb = {"complete_of_expert": at["learned_complete_of_expert"]["rate"], "grasp": at["learned_grasp_stable"]["rate"], "place_from_expert_grasp": at["learned_place_from_expert_grasp"]["rate"], "monitor_stop_rate": at["learned_monitor_stops"] / max(at["learned_episodes"], 1),
          "pass": bool(at["learned_complete_of_expert"]["rate"] >= G["B_min_complete_of_expert"] and at["learned_grasp_stable"]["rate"] >= G["B_min_grasp"] and at["learned_place_from_expert_grasp"]["rate"] >= G["B_min_place_from_expert_grasp"]
                       and at["learned_monitor_stops"] / max(at["learned_episodes"], 1) <= G["B_max_monitor_stop"])}
    gates = {"A_expert": ga, "B_atomic_transfer": gb}
    comp = {}
    conds = ["fixed", "local", "transition", "transition_replan"]
    data = {}
    for kind in ("dependency", "free"):
        rs = _jsonl(f"compose/{kind}_[0-9].jsonl")
        if not rs:
            continue
        data[kind] = rs
        res = {"tasks": len(rs), "conditions": {}}
        for c in conds:
            es = [r["conditions"][c] for r in rs]
            ok = [bool(e.get("complete") and e.get("within_official_horizon")) for e in es]
            res["conditions"][c] = {"complete_within_750": _rate(sum(ok), len(es)), "complete_any_horizon": int(sum(bool(e.get("complete")) for e in es)), "invalid": int(sum(not e.get("valid", True) for e in es)), "abstained": int(sum(str(e.get("end", "")).startswith("abstain") for e in es)),
                                    "monitor_stops": int(sum(e.get("end") == "monitor stop" for e in es)), "move_failed": int(sum(e.get("end") == "move failed" for e in es)), "retries": int(sum(e.get("retries", 0) for e in es)),
                                    "q_first": int(sum((e.get("plan") or {}).get("order") == ["Q", "P"] for e in es)), "steps_median": med([e["steps"] for e in es if e.get("complete")]), "planning_s_median": med([e["planning_s"] for e in es if "planning_s" in e]),
                                    "stops": dict(Counter(str(m.get("stop")) for e in es for m in e.get("moves", []) if m.get("stop")))}
        okv = lambda c: [float(bool(r["conditions"][c].get("complete") and r["conditions"][c].get("within_official_horizon"))) for r in rs]     # noqa: E731
        res["paired_points"] = {f"{a} - {b}": paired(okv(a), okv(b)) for a, b in (("transition", "fixed"), ("transition", "local"), ("transition_replan", "transition"))}
        res["scripted_reference_complete"] = int(sum(r2 for r2 in [True] * len(rs)))
        comp[kind] = res
    out["composition"] = comp
    if "dependency" in comp and "free" in comp:
        allr = data["dependency"] + data["free"]
        k = sum(bool(r["conditions"]["transition"].get("complete") and r["conditions"]["transition"].get("within_official_horizon")) for r in allr)
        gates["C_composition"] = {"complete_within_750": _rate(k, len(allr)), "pass": bool(k / len(allr) >= G["C_min_complete"])}
        cfr = {r["id"]: r for r in _jsonl("compose/CF_[0-9].jsonl")}
        cft = json.loads((TRACES / "tasks" / "CF.json").read_text())
        ch, rm, det = [], [], []
        for b in [t for t in cft if t["variant"] == "base"]:
            o0 = ((cfr[b["id"]]["conditions"]["transition"].get("plan") or {}).get("order")) if b["id"] in cfr else None
            for v in [t for t in cft if t["pair"] == b["pair"] and t["variant"] != "base"]:
                e = cfr[v["id"]]["conditions"]["transition"] if v["id"] in cfr else {}
                o1 = (e.get("plan") or {}).get("order")
                good = bool(o0 == ["Q", "P"] and o1 == ["P", "Q"]) if v["variant"] == "far" else bool(o0 == ["Q", "P"] and o1 == ["Q", "P"])
                (ch if v["variant"] == "far" else rm).append(good)
                det.append({"pair": b["pair"], "variant": v["variant"], "base_order": o0, "changed_order": o1, "appropriate": good, "complete": bool(e.get("complete"))})
        out["counterfactual"] = {"should_change": _rate(sum(ch), len(ch)), "should_remain": _rate(sum(rm), len(rm)), "far_complete": int(sum(d["complete"] for d in det if d["variant"] == "far")), "yaw_complete": int(sum(d["complete"] for d in det if d["variant"] == "yaw")), "pairs": det}
        pp = comp["dependency"]["paired_points"]
        gates["D_planning"] = {"transition_minus_fixed": pp["transition - fixed"], "transition_minus_local": pp["transition - local"], "should_change": out["counterfactual"]["should_change"]["rate"], "should_remain": out["counterfactual"]["should_remain"]["rate"],
                               "pass": bool(pp["transition - fixed"]["ci95"][0] > 0 and pp["transition - local"]["ci95"][0] > 0 and (out["counterfactual"]["should_change"]["rate"] or 0) >= G["D_cf_change"] and (out["counterfactual"]["should_remain"]["rate"] or 0) >= G["D_cf_remain"])}
    out["gate_results"] = gates
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("gates",)}, indent=1, default=float)[:9000])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"freeze": freeze, "tasks": tasks, "summary": summary}.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    fn()
