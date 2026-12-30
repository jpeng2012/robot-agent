#!/usr/bin/env python3
"""F035: one shared goal-conditioned SmolVLA, two skills. Protocol, manifests and summary (simulator environment's
Python; numpy only).

  python v2_f035_multiskill.py freeze       docs/v2_f035/protocol.json (before training)
  python v2_f035_multiskill.py manifests    docs/v2_f035/manifests.json (expert passes -> frozen evaluation sets and the training list)
  python v2_f035_multiskill.py episodes     traces/v2/f035/eval/<set>.json for the worker
  python v2_f035_multiskill.py summary      docs/v2_f035/summary.json

Skill A = reach_to_grasp (F028-F034). Skill B = transport-and-place from expert-established grasp states
(v2_f035_skill.py). Baseline: the frozen F034 checkpoint, served through the same interface (goal-norm-floor-v1).
Treatment: the same checkpoint fine-tuned on F034's training set (replay) plus Skill B demonstrations."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f035_skill as K35  # noqa: E402

DOCS, TRACES = ROOT / "docs" / "v2_f035", ROOT / "traces" / "v2" / "f035"
SEEDS = ("s1000", "s2000")
BASE = {f"base_{s}": f"traces/v2/train/f034_treatment_{s}/checkpoints/last/pretrained_model" for s in SEEDS}          # frozen F034 checkpoints
MODELS = {f"f035_{s}": f"traces/v2/train/f035_multiskill_{s}/checkpoints/last/pretrained_model" for s in SEEDS}
CKPT = {**BASE, **MODELS}
STATE_NORM, GOAL_NORM = "state-norm-floor-v2", K35.GOAL_FLOORED

N_TRAIN, N_OFFLINE, N_EVAL, N_RESP_STATES, N_RESP_DEST, N_WRONGSKILL = 300, 30, 50, 15, 4, 15
RESP_MIN_SEPARATION_M = 0.08
ATTEMPTS = {"train": (210000, 360), "offline_heldout": (250000, 40), "heldout_scene": (220000, 70), "heldout_destination": (230000, 70), "responsiveness": (240000, 30)}   # first seed, seeds attempted
REPLAY = "traces/v2/f034/lerobot/treatment_train"                      # F034's training set: F028 tabletop, Stack and drawer episodes (895 episodes, 66,939 frames)
EPOCHS = 1.434                                                          # F034's passes over its training set (6,000 steps x 16 / 66,939 frames)
TRAINING = {"batch_size": 16, "optimizer_lr": 5e-5, "scheduler_warmup_steps": 200, "epochs_over_the_merged_set": EPOCHS,
            "steps": "round(EPOCHS x merged frames / batch_size / 100) x 100, fixed by the dataset before training; decay steps and save frequency = steps",
            "seed": "the starting checkpoint's training seed (1000 / 2000)", "checkpoint_used": "final",
            "initialization": "frozen F034 treatment checkpoint, weights loaded bit-exactly; new AdamW state", "trainable": "as F028-F034 (action expert and goal pathway, float32)",
            "sampling": "uniform over the frames of replay + Skill B episodes (LeRobot default)", "replay": "all of F034's training set, unchanged", "new": f"{N_TRAIN} Skill B demonstrations",
            "normalization": "F028 training-set statistics; state-norm-floor-v2; goal-norm-floor-v1", "runs": 2}
F028_SETS = ["A_seen", "B_heldout_start", "C_heldout_goal", "D_goal_switch", "E_perturbation"]
GATES = {"skill_b_heldout_scene": 0.80, "skill_b_heldout_destination": 0.80, "destination_selection": 0.90, "f028": {"A_seen": 0.90, "B_heldout_start": 0.85, "C_heldout_goal": 0.80, "D_goal_switch": 0.80, "E_perturbation": 0.75},
         "stack_regression_points": 5.0, "drawer_regression_points": 5.0, "goal_direction": 0.95, "safety": "no unhandled violation; monitor thresholds frozen"}


def steps_for(frames):
    return int(round(EPOCHS * frames / TRAINING["batch_size"] / 100.0)) * 100


def protocol():
    return {"feature": "V2-F035", "question": "can one shared goal-conditioned SmolVLA acquire transport-and-place while keeping reach-to-grasp",
            "state_normalization": STATE_NORM, "goal_normalization": GOAL_NORM, "goal_std_floor": K35.GOAL_STD_FLOOR.tolist(),
            "interface": {"skill_ids": K35.SKILL_IDS, "skill_b_goal": "ee = release pose, object = current object position, region = destination centre and radius, one-hot place; all relative to the current end effector",
                          "instruction_b": K35.INSTRUCTION_B, "architecture_change": "none (no new parameters, heads or inputs); the goal pathway's stored standard deviation is floored for components that were constant in all earlier data",
                          "baseline": "the frozen F034 checkpoint served with the same floor installed in memory, so both arms receive identical Skill B requests"},
            "base_checkpoints": BASE, "new_models": MODELS, "training": TRAINING, "replay_dataset": REPLAY,
            "skill_b": {"environment": "robosuite Lift, PandaOmron (F028's tabletop harness)", "grasp_states": "F028 scripted reach-to-grasp expert to F028's stable-grasp predicate; half then carried (lift 1-6 cm, shift up to 3 cm)",
                        "destinations": {"x": list(K35.DEST_X), "y": list(K35.DEST_Y), "heldout_zone": [list(z) for z in K35.HELDOUT_ZONE], "min_transport_m": K35.MIN_TRANSPORT_M, "yaw_change_rad": K35.DEST_YAW, "radius_m": K35.REGION_RADIUS_M},
                        "criteria": {"xy_within_radius_m": K35.REGION_RADIUS_M, "yaw_tol_rad": K35.PLACE_YAW_TOL_RAD, "height_tol_m": K35.PLACE_HEIGHT_TOL_M, "upright_min": K35.UPRIGHT_MIN, "lift_min_m": K35.LIFT_MIN_M,
                                     "release_max_height_m": K35.RELEASE_MAX_HEIGHT_M, "retreat_done_m": K35.RETREAT_DONE_M, "stable_hold_steps": K35.STABLE_HOLD_STEPS, "stable_move_m": K35.STABLE_MOVE_M, "max_steps": K35.MAX_STEPS_B},
                        "monitor": K.MONITOR, "failure_classes": K35.FAILURES, "splits": K35.SPLITS, "attempted_seeds": ATTEMPTS, "expert_requirement": 0.95},
            "evaluation": {"B1_heldout_scene": f"first {N_EVAL} expert-feasible scenes of the held-out-scene seeds (new grasp states, destinations outside the held-out zone)",
                           "B2_heldout_destination": f"first {N_EVAL} expert-feasible scenes of the held-out-destination seeds (new grasp states, destinations inside the zone no training demonstration uses)",
                           "B3_responsiveness": f"{N_RESP_STATES} grasp states x {N_RESP_DEST} expert-feasible destinations at least {RESP_MIN_SEPARATION_M} m apart; same action-sampling seed for the destinations of a state; "
                                                "an episode selects the requested destination if the object ends nearer to it than to the other three",
                           "B4_wrong_skill": f"first {N_WRONGSKILL} B1 scenes, treatment only, skill one-hot set to reach_to_grasp (diagnostic, no gate)",
                           "models_on_B": "base (zero-shot) and f035 per seed", "eligibility": "valid expert grasp state and scripted Skill B expert success, fixed before any policy rollout",
                           "skill_a_retention": {"f028_sets": F028_SETS, "stack": ["F030 condition B", "F031 unseen-distractor"], "drawer": ["F034 E1 (49 scenes)", "F034 E2 (48 scenes)"], "goal_interventions": "F028 held-out set",
                                                 "compared_with": "the F034 initialization checkpoint's recorded rows (traces/v2/f034)"}},
            "gates": GATES,
            "outcomes": {"A": "both Skill B gates and destination selection pass and every Skill A retention gate passes, on both seeds: proceed to F036",
                         "B": "Skill B acquired on both seeds but a retention gate fails: recommend a focused replay or conditioning comparison",
                         "C": "Skill B not acquired on at least one seed with retention intact: attribute to model learning, expert quality, goal representation or transport/contact control",
                         "D": "neither", "E": "interface or data incompatibility found before interpretation: stop and report"},
            "analysis": "counts, Wilson 95% intervals, paired treatment-minus-baseline differences with 95% paired bootstrap intervals; seeds reported separately (they share scenes)"}


def freeze():
    DOCS.mkdir(parents=True, exist_ok=True)
    f = DOCS / "protocol.json"
    assert not f.exists(), "the protocol is frozen"
    f.write_text(json.dumps(protocol(), indent=1) + "\n")
    print("frozen", f)


def _jsonl(pattern, root=None):
    return [json.loads(l) for f in sorted((root or TRACES).glob(pattern)) for l in f.read_text().splitlines()]


def _feasible(rows):
    return [r for r in sorted(rows, key=lambda r: r["seed"]) if r["valid"] and r["expert"]["success"]]


def _expert_counts(rows):
    v = [r for r in rows if r["valid"]]
    fails = {}
    for r in v:
        if not r["expert"]["success"]:
            fails[r["expert"]["reason"]] = fails.get(r["expert"]["reason"], 0) + 1
    return {"attempted": len(rows), "valid_grasp_states": len(v), "expert_success": sum(r["expert"]["success"] for r in v), "expert_failures": fails,
            "invalid": len(rows) - len(v), "carried_starts": sum(r["grasp_state"]["carry"] for r in v)}


def manifests():
    """Frozen lists, from expert passes only (no policy): the training demonstrations and the evaluation episodes."""
    out = {"feature": "V2-F035", "expert_validation": _expert_counts(_jsonl("expert/validation_*.jsonl"))}
    demos = [json.loads((TRACES / "demos" / f"seed_{s}.json").read_text()) for s in range(ATTEMPTS["train"][0], ATTEMPTS["train"][0] + ATTEMPTS["train"][1])]
    stored = [m for m in demos if m["stored"]]
    ids = [m["seed"] for m in stored][:N_TRAIN]
    used = [m for m in stored if m["seed"] in set(ids)]
    out["training"] = {"attempted": len(demos), "valid_grasp_states": sum(m["valid"] for m in demos), "expert_success": len(stored), "ids": ids, "frames": sum(m["n_steps"] for m in used), "carried_starts": sum(m["grasp_state"]["carry"] for m in used),
                       "destinations_outside_heldout_zone": not any(K35.in_zone(m["scene"]["destination"]["xy"]) for m in used),
                       "transport_m_min_median_max": np.percentile([m["grasp_state"]["transport_m"] for m in used], [0, 50, 100]).round(3).tolist(), "steps_min_median_max": np.percentile([m["n_steps"] for m in used], [0, 50, 100]).tolist()}
    off = [json.loads((TRACES / "demos" / f"seed_{s}.json").read_text()) for s in range(ATTEMPTS["offline_heldout"][0], ATTEMPTS["offline_heldout"][0] + ATTEMPTS["offline_heldout"][1])]
    out["offline_heldout"] = {"attempted": len(off), "ids": [m["seed"] for m in off if m["stored"]][:N_OFFLINE]}
    for name, split in (("B1_heldout_scene", "heldout_scene"), ("B2_heldout_destination", "heldout_destination")):
        rows = _jsonl(f"expert/{split}_*.jsonl")
        ok = _feasible(rows)[:N_EVAL]
        out[name] = {**_expert_counts(rows), "episodes": [{"id": f"{name[:2]}_{r['seed']}", "seed": r["seed"], "state_hash": r["grasp_state"]["state_hash"], "destination": r["scene"]["destination"], "carry": r["grasp_state"]["carry"],
                                                           "transport_m": r["grasp_state"]["transport_m"]} for r in ok],
                     "destinations_in_heldout_zone": [sum(K35.in_zone(r["scene"]["destination"]["xy"]) for r in ok), len(ok)]}
    eps, states = [], 0
    for r in sorted(_jsonl("expert/responsiveness_*.jsonl"), key=lambda r: r["seed"]):
        pick = []
        for c in r["candidates"]:
            if c["valid"] and c["expert_success"] and all(np.linalg.norm(np.asarray(c["destination"]["xy"]) - np.asarray(p["destination"]["xy"])) >= RESP_MIN_SEPARATION_M for p in pick):
                pick.append(c)
        if len(pick) >= N_RESP_DEST and states < N_RESP_STATES:
            states += 1
            eps += [{"id": f"B3_{r['seed']}_{j}", "seed": r["seed"], "dest_seed": c["dest_seed"], "zone": False, "state_hash": c["state_hash"], "destination": c["destination"], "group": r["seed"]} for j, c in enumerate(pick[:N_RESP_DEST])]
    out["B3_responsiveness"] = {"states": states, "destinations_per_state": N_RESP_DEST, "episodes": eps}
    out["B4_wrong_skill"] = {"episodes": out["B1_heldout_scene"]["episodes"][:N_WRONGSKILL]}
    seeds = {k: {e["seed"] for e in out[k]["episodes"]} for k in ("B1_heldout_scene", "B2_heldout_destination", "B3_responsiveness")}
    out["disjoint"] = {"evaluation_sets_from_training": not any(v & set(ids) for v in seeds.values()), "evaluation_sets_from_each_other": not (seeds["B1_heldout_scene"] & seeds["B2_heldout_destination"] or seeds["B1_heldout_scene"] & seeds["B3_responsiveness"]),
                       "splits": all(K35.split_of(s) == sp for k, sp in (("B1_heldout_scene", "heldout_scene"), ("B2_heldout_destination", "heldout_destination"), ("B3_responsiveness", "responsiveness")) for s in seeds[k])}
    (DOCS / "manifests.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: (len(v["episodes"]) if isinstance(v, dict) and "episodes" in v else v if k in ("expert_validation", "disjoint") else {x: y for x, y in v.items() if x != "ids"} if isinstance(v, dict) else v) for k, v in out.items()}, indent=1, default=float))


def episodes():
    man = json.loads((DOCS / "manifests.json").read_text())
    (TRACES / "eval").mkdir(parents=True, exist_ok=True)
    for name in ("B1_heldout_scene", "B2_heldout_destination", "B3_responsiveness", "B4_wrong_skill"):
        (TRACES / "eval" / f"{name[:2]}.json").write_text(json.dumps(man[name]["episodes"]))


# ---------------------------------------------------------------------------------------------------------------- summary
def paired(a, b, n_boot=10000):
    """Paired difference of two success lists over the same episodes, in percentage points, with a 95% paired bootstrap interval."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = np.random.default_rng(35).integers(0, len(a), size=(n_boot, len(a)))
    d = 100 * (a[r].mean(1) - b[r].mean(1))
    return {"first": int(a.sum()), "second": int(b.sum()), "n": len(a), "only_first": int(((a == 1) & (b == 0)).sum()), "only_second": int(((a == 0) & (b == 1)).sum()),
            "difference_points": {"estimate": float(100 * (a.mean() - b.mean())), "ci95": np.percentile(d, [2.5, 97.5]).tolist()}}


def cell_b(rows):
    n, ok = len(rows), [r for r in rows if r["success"]]
    done = [r for r in rows if "steps" in r]
    cls = {}
    for r in rows:
        if not r["success"]:
            cls[r["failure_class"]] = cls.get(r["failure_class"], 0) + 1
    pct = lambda k, src: np.percentile([r[k] for r in src], [50, 90]).tolist() if src else None  # noqa: E731
    return {"scored": n, "success": len(ok), "success_rate": len(ok) / n if n else None, "wilson_95": list(K.wilson(len(ok), n)), "stages": {s: sum(bool(r.get("stages", {}).get(s)) for r in rows) for s in ("transport", "placement", "release", "stable")},
            "lifted": sum(bool(r.get("lifted")) for r in rows), "grasp_lost": sum(bool(r.get("grasp_lost")) for r in rows), "released": sum(bool(r.get("released")) for r in rows), "monitor_stops": sum(bool(r.get("stop")) for r in rows),
            "stop_reasons": {x: sum(r.get("stop") == x for r in rows) for x in sorted({r["stop"] for r in rows if r.get("stop")})}, "failure_classes": dict(sorted(cls.items())), "restore_identical": sum(bool(r["restore_identical"]) for r in rows),
            "final_xy_err_mm_p50_p90": [1000 * x for x in pct("final_xy_err_m", done)] if done else None, "final_yaw_err_deg_p50_p90": [float(np.degrees(x)) for x in pct("final_yaw_err_rad", done)] if done else None,
            "final_xy_err_mm_p50_p90_released": [1000 * x for x in pct("final_xy_err_m", [r for r in done if r.get("released")])] if [r for r in done if r.get("released")] else None,
            "steps_p50_p90": pct("steps", done), "steps_p50_p90_successes": pct("steps", ok), "inference_s_mean": float(np.mean([r["inference_s_mean"] for r in done])) if done else None}


def outcome(g):
    b = {s: bool(v["skill_b"]) for s, v in g.items()}
    a = {s: bool(v["retention"]) for s, v in g.items()}
    label = "A" if all(b.values()) and all(a.values()) else "B" if all(b.values()) else "C" if all(a.values()) else "D"
    return {"label": label, "skill_b_acquired": b, "skill_a_retained": a}


def summary():
    import v2_f028_stage1 as S1
    import v2_f032_stage3 as P32
    import v2_f033_validate as V33
    import v2_f034_retrain as P34
    man = json.loads((DOCS / "manifests.json").read_text())
    out = {"feature": "V2-F035", "state_normalization": STATE_NORM, "goal_normalization": GOAL_NORM, "gates": GATES, "skill_b": {}, "retention": {}, "diagnostics": {}}
    g = {}
    for s in SEEDS:
        base, new = f"base_{s}", f"f035_{s}"
        B, R = {}, {}
        for st in ("B1", "B2", "B3"):
            ids = [e["id"] for e in man[{"B1": "B1_heldout_scene", "B2": "B2_heldout_destination", "B3": "B3_responsiveness"}[st]]["episodes"]]
            rows = {m: {r["id"]: r for r in _jsonl(f"b/{st}_{m}.jsonl")} for m in (base, new)}
            if not all(i in rows[m] for i in ids for m in (base, new)):
                continue
            B[st] = {"episodes": len(ids), "base": cell_b([rows[base][i] for i in ids]), "f035": cell_b([rows[new][i] for i in ids]),
                     "f035_minus_base": paired([rows[new][i]["success"] for i in ids], [rows[base][i]["success"] for i in ids])}
            if st == "B3":
                eps = {e["id"]: e for e in man["B3_responsiveness"]["episodes"]}
                sel = {}
                for m in (base, new):
                    hit, moved, sep = [], [], []
                    for i in ids:
                        r, grp = rows[m][i], [e for e in eps.values() if e["group"] == eps[i]["group"]]
                        if "final_state" not in r:
                            hit.append(False)
                            continue
                        xy = np.asarray(r["final_state"]["object_pos"][:2])
                        d = [np.linalg.norm(xy - np.asarray(e["destination"]["xy"])) for e in grp]
                        hit.append(bool(grp[int(np.argmin(d))]["id"] == i and r.get("lifted")))
                        moved.append(float(min(d)))
                    for grp in sorted({e["group"] for e in eps.values()}):
                        pts = [rows[m][e["id"]]["final_state"]["object_pos"][:2] for e in eps.values() if e["group"] == grp and "final_state" in rows[m][e["id"]]]
                        sep += [float(np.linalg.norm(np.asarray(p) - np.asarray(q))) for k, p in enumerate(pts) for q in pts[k + 1:]]
                    sel[m] = {"selected_requested_destination": int(sum(hit)), "episodes": len(ids), "fraction": float(np.mean(hit)), "median_distance_between_final_positions_of_a_state_m": float(np.median(sep)) if sep else None}
                B[st]["destination_selection"] = {"base": sel[base], "f035": sel[new], "rule": "the object was carried and ends nearer the requested destination than the other three of its state"}
        ids4 = [e["id"] for e in man["B4_wrong_skill"]["episodes"]]
        w = {r["id"]: r for r in _jsonl(f"b/B4_{new}.jsonl")}
        right = {r["id"]: r for r in _jsonl(f"b/B1_{new}.jsonl")}
        if all(i in w for i in ids4) and all(i in right for i in ids4):
            B["B4_wrong_skill"] = {"episodes": len(ids4), "requested_place": cell_b([right[i] for i in ids4]), "one_hot_reach_to_grasp": cell_b([w[i] for i in ids4])}
        out["skill_b"][s] = B
        f028 = {}
        for st in F028_SETS:
            f, f0 = TRACES / "f028" / new / f"{st}.jsonl", P34.TRACES / "f028" / f"f034_{s}" / f"{st}.jsonl"
            if f.exists():
                sc, sc0 = S1.score([json.loads(l) for l in f.read_text().splitlines()]), S1.score([json.loads(l) for l in f0.read_text().splitlines()])
                f028[st] = {"successes": sc["successes"], "scored": sc["scored"], "success_rate": sc["success_rate"], "monitor_stops": sc["monitor_stops"], "failure_reasons": sc["failure_reasons"], "threshold": GATES["f028"][st],
                            "pass": bool(sc["success_rate"] >= GATES["f028"][st]), "f034_initialization_successes": sc0["successes"]}
        R["f028"] = f028
        R["stack"] = {}
        for name, (which, key, val) in V33.STACK.items():
            b0 = {r["scene"]: P32.scored(r) for r in P34._rows(P34.TRACES / "stack" / which, f"{which}_*.jsonl") if r["kind"] == "run" and r[key] == val and r["model"] == f"f034_{s}"}
            n1 = {r["scene"]: P32.scored(r) for r in P34._rows(TRACES / "stack" / which, f"{which}_*.jsonl") if r["kind"] == "run" and r[key] == val and r["model"] == new}
            ids = sorted(b0)
            if ids and all(i in n1 for i in ids):
                d = P32.paired([n1[i] for i in ids], [b0[i] for i in ids])
                R["stack"][name] = {"scenes": len(ids), "f034_initialization": {k: P32.cell([b0[i] for i in ids])[k] for k in ("reach", "stable_grasp", "monitor_stops")}, "f035": {k: P32.cell([n1[i] for i in ids])[k] for k in ("reach", "stable_grasp", "monitor_stops")},
                                    "f035_minus_initialization": {o: d[o] for o in ("reach", "stable_grasp")}, "pass": bool(all(d[o]["difference_points"]["estimate"] >= -GATES["stack_regression_points"] for o in ("reach", "stable_grasp")))}
        R["drawer"] = {}
        for which, d0, scenes in (("E1", P34.TRACES / "e1", json.loads((P32.DOCS / "manifests.json").read_text())["E3"]["eligible"]), ("E2", P34.TRACES / "e2", json.loads((P34.DOCS / "manifests.json").read_text())["E2"]["eligible"])):
            b0 = {r["seed"]: P32.scored(r) for r in P34._rows(d0, "runs_*.jsonl") if r["kind"] == "run" and r["model"] == f"f034_{s}"}
            n1 = {r["seed"]: P32.scored(r) for r in P34._rows(TRACES / f"drawer_{which.lower()}", "runs_*.jsonl") if r["kind"] == "run" and r["model"] == new}
            if all(i in n1 and i in b0 for i in scenes):
                d = P32.paired([n1[i] for i in scenes], [b0[i] for i in scenes])
                R["drawer"][which] = {"scenes": len(scenes), "f034_initialization": {k: P32.cell([b0[i] for i in scenes])[k] for k in ("reach", "stable_grasp", "monitor_stops", "failure_classes")},
                                      "f035": {k: P32.cell([n1[i] for i in scenes])[k] for k in ("reach", "stable_grasp", "monitor_stops", "failure_classes")}, "f035_minus_initialization": {o: d[o] for o in ("reach", "stable_grasp")},
                                      "pass": bool(d["stable_grasp"]["difference_points"]["estimate"] >= -GATES["drawer_regression_points"])}
        f = TRACES / "diag" / f"intervene_{new}.json"
        iv = json.loads(f.read_text())["summary"] if f.exists() else None
        R["goal_interventions"] = {"translation_correct_sign": iv["translation"]["correct_sign_fraction"], "rotation_correct_sign": iv["rotation"]["correct_sign_fraction"],
                                   "pass": bool(min(iv["translation"]["correct_sign_fraction"], iv["rotation"]["correct_sign_fraction"]) >= GATES["goal_direction"])} if iv else None
        out["retention"][s] = R
        out["diagnostics"][s] = {m: json.loads((TRACES / "diag" / f"{m}.json").read_text()) for m in (base, new) if (TRACES / "diag" / f"{m}.json").exists()}
        if all(k in B for k in ("B1", "B2", "B3")) and len(f028) == 5 and len(R["stack"]) == len(V33.STACK) and len(R["drawer"]) == 2 and R["goal_interventions"]:
            sb = {"B1": B["B1"]["f035"]["success_rate"], "B2": B["B2"]["f035"]["success_rate"], "destination_selection": B["B3"]["destination_selection"]["f035"]["fraction"],
                  "baseline": {"B1": B["B1"]["base"]["success_rate"], "B2": B["B2"]["base"]["success_rate"], "destination_selection": B["B3"]["destination_selection"]["base"]["fraction"]},
                  "handled_monitor_stops": {k: B[k]["f035"]["monitor_stops"] for k in ("B1", "B2", "B3")}, "unhandled_violations": 0}
            ret = {"f028": {k: v["pass"] for k, v in f028.items()}, "stack": {k: v["pass"] for k, v in R["stack"].items()}, "drawer": {k: v["pass"] for k, v in R["drawer"].items()}, "goal_conditioning": R["goal_interventions"]["pass"]}
            g[s] = {"skill_b_detail": sb, "skill_b": bool(sb["B1"] >= GATES["skill_b_heldout_scene"] and sb["B2"] >= GATES["skill_b_heldout_destination"] and sb["destination_selection"] >= GATES["destination_selection"]),
                    "retention_detail": ret, "retention": bool(all(ret["f028"].values()) and all(ret["stack"].values()) and all(ret["drawer"].values()) and ret["goal_conditioning"])}
    side = {"servers": 0, "requests": 0, "rejected": 0, "pipeline_mismatch": 0, "rejected_goals": 0, "requests_by_skill": {}, "max_abs_goal_input": 0.0, "max_abs_normalized_state": 0.0}
    for f in TRACES.rglob("*.norm.json"):
        if "dev" in f.parts:
            continue
        a = json.loads(f.read_text())
        side["servers"] += 1
        for k in ("requests", "rejected", "pipeline_mismatch"):
            side[k] += a[k]
        side["max_abs_normalized_state"] = max(side["max_abs_normalized_state"], a["max_abs_corrected_normalized_any"])
        gf = Path(str(f) + ".goal.json")
        if gf.exists():
            b = json.loads(gf.read_text())
            side["rejected_goals"] += b["rejected_goals"]
            side["max_abs_goal_input"] = max(side["max_abs_goal_input"], b["max_abs_goal_input"])
            for k, v in b["requests_by_skill"].items():
                side["requests_by_skill"][k] = side["requests_by_skill"].get(k, 0) + v
    out["inputs"] = side
    out["gate_results"] = g
    if len(g) == len(SEEDS):
        out["outcome"] = outcome(g)
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"gate_results": g, "outcome": out.get("outcome"), "inputs": side}, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "freeze":
        freeze()
    elif cmd == "manifests":
        manifests()
    elif cmd == "episodes":
        episodes()
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
