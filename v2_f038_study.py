#!/usr/bin/env python3
"""F038: (A) joint multi-task training against the staged F035 policy; (B) a learned downstream-aware grasp selector
against F037's geometric selector, on the frozen F035 policy. Protocols, manifests and summaries (numpy only).

  python v2_f038_study.py freeze_a      docs/v2_f038/protocol_a.json (before the joint training run)
  python v2_f038_study.py freeze_b      docs/v2_f038/protocol_b.json (before the selector is trained or any test rollout)
  python v2_f038_study.py summary_a     docs/v2_f038/summary_a.json
  python v2_f038_study.py summary_b     docs/v2_f038/summary_b.json

The two parts are separate experiments: Part A changes only how the execution policy was trained (no selection, no
recovery); Part B changes only how the grasp face is chosen (execution policy frozen)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f035_multiskill as P35  # noqa: E402
import v2_f036_compose as C  # noqa: E402
import v2_f037_select as S37  # noqa: E402

DOCS, TRACES = ROOT / "docs" / "v2_f038", ROOT / "traces" / "v2" / "f038"
SEEDS = P35.SEEDS
STAGED_MODELS = dict(P35.MODELS)                                        # frozen F035 checkpoints (read only)
JOINT_MODELS = {f"joint_{s}": f"traces/v2/train/f038_joint_{s}/checkpoints/last/pretrained_model" for s in SEEDS}
JOINT_INTERMEDIATE = {f"joint_{s}_{k:06d}": f"traces/v2/train/f038_joint_{s}/checkpoints/{k:06d}/pretrained_model" for s in SEEDS for k in (8000, 16000, 24000)}
CKPT = {**STAGED_MODELS, **JOINT_MODELS, **JOINT_INTERMEDIATE}

# ------------------------------------------------------------------------------------------------------------ Part A
STAGED_LINEAGE = [
    {"stage": "F028", "from": "lerobot/smolvla_base", "steps": 12000, "lr": 1e-4, "warmup": 500, "data": "294 tabletop reach-to-grasp demonstrations (22,876 frames)"},
    {"stage": "F031", "from": "F028", "steps": 6000, "lr": 5e-5, "warmup": 200, "data": "F028's 294 + 303 Stack demonstrations with visible non-target objects"},
    {"stage": "F034", "from": "F031", "steps": 6000, "lr": 5e-5, "warmup": 200, "data": "the previous 597 + 298 drawer demonstrations (895 episodes, 66,939 frames)"},
    {"stage": "F035", "from": "F034", "steps": 8000, "lr": 5e-5, "warmup": 200, "data": "the previous 895 + 300 transport-and-place demonstrations (1,195 episodes, 89,195 frames)"}]
STAGED_UPDATES = sum(s["steps"] for s in STAGED_LINEAGE)               # 32,000 optimizer updates along the lineage of each F035 checkpoint
JOINT = {"steps": STAGED_UPDATES, "batch_size": 16, "optimizer_lr": 1e-4, "scheduler_warmup_steps": 500, "save_freq": 8000,
         "initialization": "lerobot/smolvla_base, goal pathway installed and trainable parameters cast to float32 exactly as in F028", "dataset": "F035's merged training set, unchanged (traces/v2/f035/lerobot/multiskill_train)",
         "sampling": "uniform over all frames, shuffled (LeRobot default): every batch mixes both skills in the dataset's proportion (about 75% reach-to-grasp frames, 25% transport-and-place frames)",
         "schedule": "F028's from-pretrained schedule stretched over the whole budget: warm-up 500 steps to 1e-4, cosine decay over 32,000 steps", "normalization": "state-norm-floor-v2 and goal-norm-floor-v1 from the first step",
         "seed": "1000 / 2000 (paired with the staged checkpoint of the same seed)", "checkpoint_used": "final (32,000); 8,000 / 16,000 / 24,000 are saved for a budget diagnostic only"}
MARGIN_POINTS = 5.0
PRIMARY_A = {"skill_a_tabletop": "the five F028 sets pooled (250 episodes)", "skill_b": "F035's B1 and B2 pooled (100 episodes, expert-established grasp states)",
             "composition_ordinary": "F036's main set and F037's E2, direct composition on the default grasp, pooled (100 scenes)"}


def protocol_a():
    return {"feature": "V2-F038", "part": "A: joint multi-task learning baseline", "question": "does one SmolVLA trained jointly on both skills match the staged-training policy",
            "arms": {"staged": {"models": STAGED_MODELS, "note": "frozen F035 checkpoints, not retrained; their recorded F035/F036/F037 rows are the staged results", "lineage": STAGED_LINEAGE, "optimizer_updates": STAGED_UPDATES},
                     "joint": {"models": JOINT_MODELS, "recipe": JOINT},
                     "end_to_end_without_skill_boundaries": "not run: the existing data has no complete pick-and-place demonstrations (Skill B demonstrations start from grasp states) and the interface has no boundary-free request; "
                                                            "it would need a new collection and a new request type"},
            "matched": ["unique training data (the same 1,195 episodes)", "preprocessing and normalization statistics", "architecture, goal pathway and trainable parameter set", "batch size, optimizer class and its settings other than the schedule",
                        "total optimizer updates (32,000) and total example exposures (512,000 frames)", "training seed per pair", "evaluation sets, harness, monitor, budgets, action-sampling seeds"],
            "not_matched": ["learning-rate schedule: staged has four runs each with its own warm-up and decay and a fresh optimizer state (peak 1e-4, then 5e-5 three times); joint has one warm-up and one decay from 1e-4",
                            "per-skill and per-context exposure: staged saw tabletop reach-to-grasp frames in every stage and transport-and-place only in the last 8,000 updates; joint samples every frame uniformly throughout (see exposures)",
                            "state normalization during the first two staged stages was the legacy contract (it differs only on the three base-displacement inputs, which are zero outside the drawer)"],
            "exposures_frames": {"staged": {"transport_and_place": 31970, "note": "about 32,000 of 512,000 (6%); measured for the F035 stage, 0 before it"}, "joint_expected": {"transport_and_place": round(512000 * 22256 / 89195), "note": "25% of 512,000; the measured value is in training.json"}},
            "evaluation": {"skill_a": {"f028_sets": P35.F028_SETS, "stack": ["F030 condition B", "F031 unseen-distractor"], "drawer": ["F034 E1", "F034 E2"]}, "skill_b": ["F035 B1", "F035 B2", "F035 B3 (destination selection)"],
                           "composition_ordinary": ["F036 main set (50 scenes), direct composition", "F037 E2 (50 scenes), direct composition"],
                           "composition_conflict": "F037 E1 (50 conflict scenes), direct composition on each grasp face, no selection and no recovery; reported by whether the executed face is the scripted-feasible one",
                           "secondary": "F037's conditions A, B and C with the joint checkpoint (its own secondary comparison; never mixed with staged rows inside one comparison)",
                           "repeat": "E1 and E2 direct composition are run a second time for staged and joint with action-sampling seed offset 1 (scene seed x 1000 + 500 + inference index) to measure execution stochasticity",
                           "budget_diagnostic": "joint checkpoints at 8,000 / 16,000 / 24,000 updates on F035 B1 and F028 C_heldout_goal only; never used to choose a checkpoint"},
            "primary_metrics": PRIMARY_A, "margin_points": MARGIN_POINTS,
            "decision": {"per_seed": f"'matches' if joint minus staged is at least -{MARGIN_POINTS} points on every primary metric; 'staged advantage' if joint is more than {MARGIN_POINTS} points lower on a primary metric; "
                                     f"'joint advantage' if joint is more than {MARGIN_POINTS} points higher on a primary metric and not lower by more than the margin on any",
                         "overall": "the per-seed label if both seeds agree, otherwise 'mixed'; paired 95% bootstrap intervals and scene-level disagreements are reported with it",
                         "if_joint_is_worse": "diagnose task imbalance (per-skill exposure), forgetting (intermediate checkpoints), optimization budget (loss and intermediate checkpoints) and task conditioning (wrong-skill and goal interventions) before concluding"},
            "safety": "no unhandled violation; monitor thresholds and step budgets unchanged",
            "analysis": "counts, Wilson 95% intervals, paired joint-minus-staged differences with 95% paired bootstrap intervals over scenes; seeds separately"}


# ------------------------------------------------------------------------------------------------------------ Part B
TRIAL_SEED_STRIDE = 500                                                 # action-sampling seed of trial t: scene seed x 1000 + 500 t + inference index
SPLITS_B = {"selector_pool": (267000, 267599), "counterfactual_pool": (270000, 270299)}
K_DEST = 8                                                              # destinations surveyed per scene (even k outside F035's held-out zone, odd k inside)
HARD_MARGIN_RAD, N_HARD, N_EASY = 0.25, 400, 200                        # selector training tasks: near or below the geometric boundary, and as many others
VALIDATION_MOD = 5                                                      # scenes with seed % 5 == 0 are the selector's validation scenes
ACCEPT = 0.5                                                            # predicted success at or above this: the candidate is accepted
N_CF = {"should_change": 30, "control_other": 20, "control_keep": 20}
TRIALS = 3                                                              # executions per (scene, face) on E1: action-sampling trials 0 (F037's rows), 1, 2
SELECTOR = {"model": "MLP 27 -> 64 -> 64 -> 1 (ReLU, sigmoid), 5 members with different initializations, logits averaged", "loss": "binary cross-entropy, classes weighted to equal total weight",
            "optimizer": "Adam, lr 1e-3, weight decay 1e-4, full batch", "epochs": "at most 400; the epoch with the lowest validation loss is kept (patience 40)", "standardization": "training mean and standard deviation per feature",
            "target": "end-to-end success of the frozen execution checkpoint on that candidate (learned Skill A stable grasp and learned Skill B success, trial 0)", "one_selector_per_execution_checkpoint": True}
FEATURES = (["object_x", "object_y", "grasp_dx", "grasp_dy", "grasp_dz", "grasp_yaw_sin", "grasp_yaw_cos", "approach_x", "approach_y"] + [f"q{i}" for i in range(1, 8)]
            + ["eef_x", "eef_y", "eef_z", "eef_yaw_sin", "eef_yaw_cos"] + ["dest_x", "dest_y", "dest_yaw_sin", "dest_yaw_cos", "release_yaw_sin", "release_yaw_cos"])
GOAL_FEATURES = [FEATURES.index(k) for k in ("dest_x", "dest_y", "dest_yaw_sin", "dest_yaw_cos", "release_yaw_sin", "release_yaw_cos")]
GATES_B = {"learned_minus_direct_E1_points": 20.0, "learned_minus_geometric_E1_noninferiority_points": -5.0, "learned_minus_direct_E2_min_points": -2.0,
           "counterfactual_should_change_min": 0.80, "counterfactual_controls_unchanged_min": 0.90}


def requests_ok(sent, skill_id):
    return C.request_violations(sent, skill_id) == 0


def feature_vector(reset, face, dest):
    """Selector input for one candidate: reset-time measurements, the candidate's grasp pose, the placement goal. No
    inverse-kinematics result, no label, no rollout outcome."""
    g, o = reset["grasp"][str(face)], reset["object_pos"]
    ry = g["yaw"] + dest["yaw"]
    return np.array([o[0], o[1], g["pos"][0] - o[0], g["pos"][1] - o[1], g["pos"][2] - o[2], np.sin(g["yaw"]), np.cos(g["yaw"]), g["approach"][0], g["approach"][1]] + list(reset["q"])
                    + list(reset["eef_pos"]) + [np.sin(reset["eef_yaw"]), np.cos(reset["eef_yaw"])] + [dest["xy"][0], dest["xy"][1], np.sin(dest["yaw"]), np.cos(dest["yaw"]), np.sin(ry), np.cos(ry)], float)


def score(sel, x):
    """Predicted success probability of candidates x (n, 27) under a stored selector (numpy forward pass)."""
    z = (np.atleast_2d(x) - np.asarray(sel["mean"])) / np.asarray(sel["std"])
    if sel.get("goal_ablated"):
        z[:, GOAL_FEATURES] = 0.0
    logit = 0.0
    for m in sel["members"]:
        h = z
        for W, b in m[:-1]:
            h = np.maximum(h @ np.asarray(W).T + np.asarray(b), 0.0)
        logit = logit + (h @ np.asarray(m[-1][0]).T + np.asarray(m[-1][1]))[:, 0]
    return 1.0 / (1.0 + np.exp(-logit / len(sel["members"])))


def choose(scores, default):
    """Learned selection, same form as F037's rule: keep the default goal if it is accepted, otherwise the candidate
    with the highest predicted success."""
    s = {int(k): float(v) for k, v in scores.items()}
    if s[int(default)] >= ACCEPT:
        return {"face": int(default), "reason": "default accepted", "scores": s}
    best = max(s, key=lambda f: s[f])
    return {"face": best, "reason": "alternative accepted" if s[best] >= ACCEPT else "no candidate accepted; highest score", "scores": s}


def stump_fit(u, y):
    """Best single threshold on one scalar (either direction), by balanced accuracy: the 'one threshold' reference."""
    u, y = np.asarray(u, float), np.asarray(y, bool)
    best = (-1.0, None, None)
    for thr in np.unique(u):
        for sign in (1, -1):
            pred = (sign * u >= sign * thr)
            acc = 0.5 * (pred[y].mean() + (~pred[~y]).mean()) if y.any() and (~y).any() else float((pred == y).mean())
            if acc > best[0]:
                best = (float(acc), float(thr), sign)
    return {"balanced_accuracy_train": best[0], "threshold": best[1], "sign": best[2]}


def stump_score(st, angles):
    """1.0 / 0.0 acceptance of a fitted single-threshold rule on an angle."""
    u = wrap(np.asarray(angles, float) - st["centre"])
    return (st["sign"] * u >= st["sign"] * st["threshold"]).astype(float)


def wrap(a):
    return (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi


def _jsonl(pattern, root=None):
    return [json.loads(l) for f in sorted((root or TRACES).glob(pattern)) for l in f.read_text().splitlines()]


def _feas(plan):
    return S37.predicted_feasible(plan)


def selector_tasks():
    """Training/validation tasks for the selector from the geometric survey of the selector pool (no outcome used):
    every surveyed (scene, destination) whose smaller candidate margin is below HARD_MARGIN_RAD or whose check did not
    converge ("hard"): N_HARD of them, and N_EASY of the others, both drawn with a fixed generator."""
    rows = [r for r in _jsonl("survey/pool_*.jsonl") if r["valid"]]
    allt = [{"id": f"T_{r['seed']}_{d['k']}", "seed": r["seed"], "destination": d["destination"], "faces": [0, 1], "default_face": r["default_face"], "plans": d["plans"]} for r in sorted(rows, key=lambda r: r["seed"]) for d in r["destinations"]]
    hard = [t for t in allt if min(p["min_joint_margin_rad"] for p in t["plans"].values()) < HARD_MARGIN_RAD or not all(p["converged"] for p in t["plans"].values())]
    easy = [t for t in allt if t not in hard]
    rng = np.random.default_rng(38)
    hpick = sorted(rng.choice(len(hard), size=min(N_HARD, len(hard)), replace=False).tolist())
    pick = sorted(rng.choice(len(easy), size=min(N_EASY, len(easy)), replace=False).tolist())
    tasks = [dict(hard[i], hard=True) for i in hpick] + [dict(easy[i], hard=False) for i in pick]
    for t in tasks:
        t["split"] = "validation" if t["seed"] % VALIDATION_MOD == 0 else "train"
    info = {"scenes_surveyed": len(rows), "tasks_surveyed": len(allt), "hard_available": len(hard), "hard_used": len(hpick), "easy_used": len(pick), "train": sum(t["split"] == "train" for t in tasks),
            "validation": sum(t["split"] == "validation" for t in tasks), "geometric_candidates_infeasible": sum(not _feas(p) for t in tasks for p in t["plans"].values()),
            "tasks_with_exactly_one_geometric_feasible_face": sum(sum(_feas(p) for p in t["plans"].values()) == 1 for t in tasks), "tasks_with_no_geometric_feasible_face": sum(not any(_feas(p) for p in t["plans"].values()) for t in tasks)}
    return tasks, info


def counterfactual_tasks():
    """Counterfactual goal pairs from the geometric survey of the counterfactual pool: same scene and candidates, two
    destinations. Categories by the chain check of the default (d) and the other (o) face:
      should_change  P1: d feasible;  P2: d infeasible, o feasible      (the choice must move off the default)
      control_other  P1 and P2: d infeasible, o feasible                (the choice must stay on the other face)
      control_keep   P1 and P2: both feasible                           (the choice must stay on the default)
    For should_change pairs two single-factor goals are added: P1's position with P2's yaw, and P1's yaw with P2's position."""
    rows = [r for r in _jsonl("survey/cf_*.jsonl") if r["valid"]]
    out, count, neither = [], {k: 0 for k in N_CF}, 0
    for r in sorted(rows, key=lambda r: r["seed"]):
        d, o = str(r["default_face"]), str(1 - r["default_face"])
        ds = [x for x in r["destinations"] if all(p["converged"] for p in x["plans"].values())]
        neither += sum(not _feas(x["plans"][d]) and not _feas(x["plans"][o]) for x in ds)
        keep = [x for x in ds if _feas(x["plans"][d]) and _feas(x["plans"][o])]
        dfe = [x for x in ds if _feas(x["plans"][d])]
        oth = [x for x in ds if not _feas(x["plans"][d]) and _feas(x["plans"][o])]
        cat, pair = (("should_change", (dfe[0], oth[0])) if dfe and oth else ("control_other", (oth[0], oth[1])) if len(oth) >= 2 else ("control_keep", (keep[0], keep[1])) if len(keep) >= 2 else (None, None))
        if cat is None or count[cat] >= N_CF[cat]:
            continue
        count[cat] += 1
        goals = {"P1": pair[0]["destination"], "P2": pair[1]["destination"]}
        if cat == "should_change":
            goals["P1_yaw2"] = {**goals["P1"], "yaw": goals["P2"]["yaw"]}
            goals["P1_xy2"] = {**goals["P1"], "xy": goals["P2"]["xy"]}
        for name, dest in goals.items():
            out.append({"id": f"CF_{r['seed']}_{name}", "seed": r["seed"], "destination": dest, "faces": [0, 1], "default_face": r["default_face"], "category": cat, "goal": name})
    return out, {"scenes_surveyed": len(rows), "scenes_used": count, "surveyed_destinations_with_no_geometric_feasible_face": neither}


def manifest_tasks(name):
    """F037's E1 or E2 scenes as tasks (their own destination, both faces)."""
    man = json.loads((S37.DOCS / "manifests.json").read_text())[name]["episodes"]
    return [{"id": e["id"], "seed": e["seed"], "destination": e["destination"], "faces": [0, 1], "default_face": e["default_face"], "scripted_feasible": e["scripted_feasible"]} for e in man]


def protocol_b():
    return {"feature": "V2-F038", "part": "B: learned downstream-aware grasp selection", "question": "can a learned goal-conditioned selector choose the grasp that supports the placement, better than direct execution and close to or better than F037's geometric selector",
            "execution_policy": {"primary": STAGED_MODELS, "note": "frozen F035 checkpoints; never retrained; one selector per execution checkpoint, trained on that checkpoint's outcomes and evaluated with it only",
                                 "secondary": "if Part A's joint checkpoints are stronger, the same comparison is repeated with them separately"},
            "candidates": "F037's: the scene's F028 grasp parameters on each of the two cube face pairs; the sampled face is the default",
            "dataset": {"pool": SPLITS_B["selector_pool"], "destinations_per_scene": K_DEST, "task_choice": selector_tasks.__doc__, "hard_margin_rad": HARD_MARGIN_RAD, "n_hard": N_HARD, "n_easy": N_EASY,
                        "split": f"by scene: seed % {VALIDATION_MOD} == 0 is validation, the rest training; no test scene is in the pool",
                        "labels_per_candidate": {"immediate_grasp": "scripted Skill A stable grasp; learned Skill A stable grasp", "downstream_placement": "geometric chain check at reset (margin, converged); scripted Skill B from the scripted grasp",
                                                 "end_to_end": "learned Skill A then learned Skill B, direct, trial 0 (the training target)"},
                        "note": "the geometric check is used to decide which tasks are labelled, never as a training target or an input"},
            "selector": {**SELECTOR, "features": FEATURES, "feature_source": feature_vector.__doc__, "selection_rule": choose.__doc__, "accept_threshold": ACCEPT,
                         "controls": {"goal_ablated": "the same model with the six goal features zeroed in training and at test (cannot respond to the goal)",
                                      "single_threshold": "the best single threshold on the release hand yaw (grasp hand yaw + requested yaw change, relative to the mean accepted value), fitted on the training candidates",
                                      "single_threshold_goal_blind": "the best single threshold on the grasp hand yaw alone"},
                         "model_choice": "nothing is tuned on a test set; the validation scenes choose the stopping epoch only"},
            "test_sets": {"E1": "F037's 50 conflict scenes (held-out; never in the pool)", "E2": "F037's 50 natural scenes", "counterfactual": {"pool": SPLITS_B["counterfactual_pool"], "construction": counterfactual_tasks.__doc__, "scenes": N_CF}},
            "comparison": {"conditions": {"direct": "default face", "geometric": "F037's select_face on the chain checks at reset", "learned": "choose() on the selector's scores", "goal_ablated": "choose() on the goal-ablated control's scores",
                                          "oracle_hindsight": "per trial, success if either candidate succeeded in that trial (upper bound; not deployable)",
                                          "oracle_best_candidate": "per scene, the candidate with the higher success count in the other trials (ties: default), scored on the held-out trial (a selector that knows each candidate's success rate)"},
                           "execution": "learned Skill A on the chosen face then learned Skill B directly; no readiness gate, no abstention, no recovery; identical candidates, harness, monitor, budgets and action-sampling seeds",
                           "trials": f"{TRIALS} action-sampling trials per (scene, face) on E1 (trial 0 = F037's recorded rows); E2: the default face in {TRIALS} trials and the other face wherever a selector picks it; "
                                     "a condition's outcome in a trial is the outcome of its chosen face in that trial",
                           "primary_metric": "end-to-end task success over all scenes, mean over trials; paired differences with 95% bootstrap intervals over scenes"},
            "counterfactual_measures": {"choice_changes": "fraction of should_change pairs where the choice is the default under P1 and the other face under P2", "controls_unchanged": "fraction of control pairs with the same (expected) choice under P1 and P2",
                                        "single_factor": "the same for goals that differ from P1 only in yaw or only in position, where the chain check says the change matters", "verification": "scripted labels and learned execution of both faces under every goal, both models",
                                        "neither_feasible": "reported as found by the survey; none is constructed"},
            "generalization": ["E1 by conflict severity (chain margin of the scripted-infeasible face)", "destinations inside and outside F035's held-out zone", "counterfactual pool: scenes, destinations and joint configurations never used for training",
                               "feasibility mechanisms: the tightest joint and limit side of each scripted failure; a mechanism other than a joint limit is not available in this environment and is not claimed"],
            "gates": GATES_B,
            "gate_definitions": {"beats_direct": "E1, both models: learned minus direct >= 20 points", "approaches_geometric": "E1, both models: learned minus geometric >= -5 points; 'exceeds' only if the paired 95% interval is above 0",
                                 "ordinary": "E2, both models: learned minus direct >= -2 points", "goal_conditioning": "choice changes in >= 80% of should_change pairs and is unchanged in >= 90% of control pairs, both models",
                                 "recommendation": "the learned selector is recommended over the geometric one only if it is non-inferior on E1 and E2 and better somewhere that matters (success, counterfactuals or generalization); offline classification metrics alone decide nothing"},
            "secondary_metrics": ["candidate ranking accuracy on tasks with exactly one successful candidate", "false acceptance and false rejection per candidate at the accept threshold", "monitor stops", "abstention rate if no accepted candidate meant abstaining",
                                  "execution steps and inference time", "selection latency"],
            "safety": "no unhandled violation; monitor thresholds and budgets unchanged",
            "analysis": "counts, Wilson intervals, paired bootstrap over scenes (10,000 resamples); models separately"}


def freeze(name, fn):
    DOCS.mkdir(parents=True, exist_ok=True)
    f = DOCS / name
    assert not f.exists(), f"{name} is frozen"
    f.write_text(json.dumps(fn(), indent=1) + "\n")
    print("frozen", f)


# ------------------------------------------------------------------------------------------------------------ Part B summary
CONDITIONS_B = ["direct", "geometric", "learned", "goal_ablated", "single_threshold", "single_threshold_goal_blind"]


def choices(sel, task, sv):
    """The face every condition executes for one task (from reset-time information only)."""
    d, dest = task["default_face"], task["destination"]
    x = {f: feature_vector(sv["reset"], f, dest) for f in (0, 1)}
    out = {"direct": {"face": d}, "geometric": S37.select_face(sv["plans"], d)}
    for name in ("learned", "goal_ablated"):
        out[name] = choose({f: score(sel[name]["selector"], x[f])[0] for f in (0, 1)}, d)
    g = sv["reset"]["grasp"]
    out["single_threshold"] = choose({f: stump_score(sel["single_threshold"]["stump"], [g[str(f)]["yaw"] + dest["yaw"]])[0] for f in (0, 1)}, d)
    out["single_threshold_goal_blind"] = choose({f: stump_score(sel["single_threshold_goal_blind"]["stump"], [g[str(f)]["yaw"]])[0] for f in (0, 1)}, d)
    return out


def _ok(x):
    return bool(x and x.get("skill_a", {}).get("stable_grasp") and x["b"]["success"])


def _stop(x):
    return bool(x and (x.get("skill_a", {}).get("stop") or x.get("b", {}).get("stop")))


def _steps(x):
    return (x["skill_a"]["steps"] + (x["b"]["steps"] if "b" in x else 0)) if x and "skill_a" in x else None


def outcomes_f037(model, name):
    """Trial 0 on E1/E2 from F037's recorded rows: {id: {face: episode}} (direct execution on that face)."""
    out = {}
    for r in _jsonl(f"{name}/{name}_{model}_*.jsonl", S37.TRACES):
        out[r["id"]] = {r["default_face"]: r["default"]}
        if "other" in r:
            out[r["id"]][1 - r["default_face"]] = r["other"]
    return out


def outcomes_f038(pattern):
    """{trial: {id: {face: episode}}} from F038 policy rows."""
    out = {}
    for r in _jsonl(pattern):
        out.setdefault(r["trial"], {}).setdefault(r["id"], {}).update({int(k): v for k, v in r["faces"].items()})
    return out


def _boot(a, b):
    """Paired difference of per-scene success fractions (a - b) in points with a 95% bootstrap interval over scenes."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = np.random.default_rng(38).integers(0, len(a), size=(10000, len(a)))
    d = 100 * (a[r].mean(1) - b[r].mean(1))
    return {"estimate": float(100 * (a.mean() - b.mean())), "ci95": np.percentile(d, [2.5, 97.5]).tolist(), "scenes_first_better": int((a > b).sum()), "scenes_second_better": int((b > a).sum())}


def evaluate_set(tasks, ch, trials):
    """End-to-end comparison on one set. trials: [ {id: {face: episode}} ] (one dict per action-sampling trial).
    A condition's outcome in a trial is the outcome of its chosen face in that trial."""
    n, T = len(tasks), len(trials)
    res = {"scenes": n, "trials": T, "conditions": {}}
    per = {}
    missing = 0
    for c in CONDITIONS_B:
        m = np.full((n, T), np.nan)
        st, steps = [], []
        for i, t in enumerate(tasks):
            f = ch[t["id"]][c]["face"]
            for j, tr in enumerate(trials):
                x = tr.get(t["id"], {}).get(f)
                if x is None:
                    missing += 1
                    continue
                m[i, j] = _ok(x)
                st.append(_stop(x))
                steps.append(_steps(x))
        per[c] = np.nanmean(m, axis=1)
        res["conditions"][c] = {"success_mean_over_trials": float(np.nanmean(m)), "per_trial_successes": [int(np.nansum(m[:, j])) for j in range(T)], "switched_from_default": int(sum(ch[t["id"]][c]["face"] != t["default_face"] for t in tasks)),
                                "monitor_stops_per_trial": float(np.sum(st) / T), "steps_mean": float(np.mean([s for s in steps if s is not None])) if steps else None}
    full = [t for t in tasks if all(tr.get(t["id"], {}).get(f) is not None for tr in trials for f in (0, 1))]
    if full:                                                            # oracle diagnostics need both candidates in every trial
        Y = np.array([[[_ok(tr[t["id"]][f]) for f in (0, 1)] for tr in trials] for t in full], float)       # scene x trial x face
        hind = Y.max(2)
        loo = np.zeros(Y.shape[:2])
        for j in range(T):
            others = Y[:, [k for k in range(T) if k != j], :].sum(1) if T > 1 else Y[:, j, :]
            pick = np.array([int(np.argmax(o)) if o[0] != o[1] else t["default_face"] for o, t in zip(others, full)])
            loo[:, j] = Y[np.arange(len(full)), j, pick]
        res["oracle"] = {"scenes": len(full), "hindsight_success": float(hind.mean()), "best_candidate_leave_one_trial_out_success": float(loo.mean()), "face_success_rate": Y.mean(1).mean(0).tolist(),
                         "scenes_where_a_face_outcome_differs_between_trials": int(((Y.max(1) != Y.min(1)).any(1)).sum()), "candidate_trial_flips": int((Y.max(1) != Y.min(1)).sum()), "candidates": int(Y.shape[0] * 2)}
        best = Y.sum(1)                                                 # successes per face
        for c in ("geometric", "learned", "goal_ablated", "single_threshold"):
            f = np.array([ch[t["id"]][c]["face"] for t in full])
            res["conditions"][c]["chose_a_best_candidate"] = int((best[np.arange(len(full)), f] >= best.max(1)).sum())
        res["oracle"]["per_scene_hindsight"] = hind.mean(1).tolist()
        per["oracle_hindsight"], per["oracle_best_candidate"] = hind.mean(1), loo.mean(1)
    res["missing_executions"] = missing
    pairs = [("learned", "direct"), ("learned", "geometric"), ("geometric", "direct"), ("learned", "goal_ablated"), ("learned", "single_threshold")]
    res["paired"] = {f"{a}_minus_{b}": _boot(per[a], per[b]) for a, b in pairs}
    if "oracle_best_candidate" in per and len(full) == n:
        res["paired"]["oracle_best_candidate_minus_learned"] = _boot(per["oracle_best_candidate"], per["learned"])
        res["paired"]["oracle_best_candidate_minus_geometric"] = _boot(per["oracle_best_candidate"], per["geometric"])
    return res, per


def counterfactual(tasks, ch, sv, out0, scr):
    """Does the choice follow the goal? Pairs share scene and candidates and differ in the destination only."""
    by = {}
    for t in tasks:
        by.setdefault(t["seed"], {})[t["goal"]] = t
    res = {"pairs": {}, "single_factor": {}, "verified_by_execution": {}}
    conds = ["geometric", "learned", "goal_ablated", "single_threshold", "single_threshold_goal_blind"]
    def face(t, c):
        return ch[t["id"]][c]["face"]
    cats = {}
    for g in by.values():
        cats.setdefault(g["P1"]["category"], []).append(g)
    for cat, gs in cats.items():
        r = {"pairs": len(gs)}
        for c in conds:
            if cat == "should_change":
                r[c] = {"changed_as_expected": int(sum(face(g["P1"], c) == g["P1"]["default_face"] and face(g["P2"], c) != g["P2"]["default_face"] for g in gs)), "choice_differs": int(sum(face(g["P1"], c) != face(g["P2"], c) for g in gs))}
            else:
                want = (lambda g: g["P1"]["default_face"]) if cat == "control_keep" else (lambda g: 1 - g["P1"]["default_face"])
                r[c] = {"unchanged_and_expected": int(sum(face(g["P1"], c) == face(g["P2"], c) == want(g) for g in gs)), "unchanged": int(sum(face(g["P1"], c) == face(g["P2"], c) for g in gs))}
        res["pairs"][cat] = r
    sc = cats.get("should_change", [])
    for name in ("P1_yaw2", "P1_xy2"):                                  # one factor of the goal changed; expectation from the chain check of that goal
        flip = [g for g in sc if not _feas(sv[g[name]["id"]]["plans"][str(g[name]["default_face"])]) and _feas(sv[g[name]["id"]]["plans"][str(1 - g[name]["default_face"])])]
        stay = [g for g in sc if _feas(sv[g[name]["id"]]["plans"][str(g[name]["default_face"])])]
        res["single_factor"][name] = {"goals": len(sc), "chain_says_switch": len(flip), "chain_says_keep": len(stay),
                                      **{c: {"switched_where_chain_says_switch": int(sum(face(g[name], c) != g[name]["default_face"] for g in flip)), "kept_where_chain_says_keep": int(sum(face(g[name], c) == g[name]["default_face"] for g in stay))} for c in conds}}
    def succ(t, f):
        return _ok(out0.get(t["id"], {}).get(f))
    gen = [g for g in sc if succ(g["P1"], g["P1"]["default_face"]) and not succ(g["P2"], g["P2"]["default_face"]) and succ(g["P2"], 1 - g["P2"]["default_face"])]
    res["verified_by_execution"] = {"should_change_pairs": len(sc), "genuine_by_learned_execution": len(gen),
                                    "genuine_by_scripted_labels": int(sum(bool(scr[g["P1"]["id"]]["faces"][str(g["P1"]["default_face"])].get("skill_b", {}).get("success")) and not scr[g["P2"]["id"]]["faces"][str(g["P2"]["default_face"])].get("skill_b", {}).get("success")
                                                                          and bool(scr[g["P2"]["id"]]["faces"][str(1 - g["P2"]["default_face"])].get("skill_b", {}).get("success")) for g in sc)),
                                    **{c: {"changed_as_expected_on_genuine": int(sum(face(g["P1"], c) == g["P1"]["default_face"] and face(g["P2"], c) != g["P2"]["default_face"] for g in gen))} for c in conds}}
    allc = ["direct"] + conds
    res["end_to_end_all_counterfactual_goals"] = {"tasks": len(tasks), **{c: int(sum(succ(t, face(t, c)) for t in tasks)) for c in allc}, "either_candidate": int(sum(succ(t, 0) or succ(t, 1) for t in tasks))}
    return res


def summary_b():
    seld = json.loads((DOCS / "selector.json").read_text())
    sv = {k: {r["id"]: r for r in _jsonl(f"survey/tasks_{k}.jsonl")} for k in ("E1", "E2", "counterfactual")}
    tasks = {k: json.loads((TRACES / "tasks" / f"{k}.json").read_text()) for k in ("E1", "E2", "counterfactual")}
    scr_cf = {r["id"]: r for r in _jsonl("cf/scripted_*.jsonl")}
    man = {e["id"]: e for k in ("E1", "E2") for e in json.loads((S37.DOCS / "manifests.json").read_text())[k]["episodes"]}
    out = {"feature": "V2-F038", "part": "B", "gates": GATES_B, "models": {}}
    for s in SEEDS:
        model, sel = f"f035_{s}", seld["models"][s]
        res = {"selector_validation": {k: sel[k]["validation"] for k in ("learned", "goal_ablated", "single_threshold", "single_threshold_goal_blind")}, "selector_dataset": sel["dataset"]}
        ch = {k: {t["id"]: choices(sel, t, sv[k][t["id"]]) for t in tasks[k]} for k in tasks}
        res["choices"] = {k: {t["id"]: {c: v["face"] for c, v in ch[k][t["id"]].items()} for t in tasks[k]} for k in tasks}
        res["learned_scores"] = {k: {t["id"]: ch[k][t["id"]]["learned"]["scores"] for t in tasks[k]} for k in ("E1", "E2")}
        new = {k: outcomes_f038(f"e1e2/{k}_{model}_t*.jsonl") for k in ("E1", "E2")}
        for k in ("E1", "E2"):
            t0 = outcomes_f037(model, k)
            for i, d in new[k].get(0, {}).items():                      # trial-0 executions F037 did not make (the other face on E2)
                t0.setdefault(i, {}).update({f: x for f, x in d.items() if f not in t0.get(i, {})})
            trials = [t0] + [new[k][j] for j in range(1, TRIALS) if j in new[k]]
            res[k], per = evaluate_set(tasks[k], ch[k], trials)
            if k == "E1":                                               # candidate-level acceptance against the measured outcome (success in most trials)
                rows = [(ch[k][t["id"]]["learned"]["scores"][f] >= ACCEPT, np.mean([_ok(tr[t["id"]][f]) for tr in trials]) > 0.5) for t in tasks[k] for f in (0, 1)]
                lab = [(ch[k][t["id"]]["learned"]["face"], man[t["id"]]["scripted_feasible"]) for t in tasks[k]]
                sev = {t["id"]: min(man[t["id"]]["plan_margin_rad"][f] for f in ("0", "1") if not man[t["id"]]["scripted_feasible"][f]) for t in tasks[k]}
                strata = {"infeasible_face_margin_below_0": [t for t in tasks[k] if sev[t["id"]] < 0.0], "infeasible_face_margin_0_to_0.08": [t for t in tasks[k] if 0.0 <= sev[t["id"]] < S37.CHAIN_MARGIN_RAD],
                          "infeasible_face_margin_above_0.08": [t for t in tasks[k] if sev[t["id"]] >= S37.CHAIN_MARGIN_RAD], "destination_in_heldout_zone": [t for t in tasks[k] if K_in_zone(t)], "destination_outside_zone": [t for t in tasks[k] if not K_in_zone(t)],
                          "default_is_scripted_infeasible": [t for t in tasks[k] if not man[t["id"]]["default_compatible"]], "default_is_scripted_feasible": [t for t in tasks[k] if man[t["id"]]["default_compatible"]]}
                idx = {t["id"]: i for i, t in enumerate(tasks[k])}
                res[k]["learned_candidates"] = {"candidates": len(rows), "false_acceptance": int(sum(a and not y for a, y in rows)), "false_rejection": int(sum(not a and y for a, y in rows)), "failing_candidates": int(sum(not y for _, y in rows)),
                                                "no_candidate_accepted": int(sum(max(ch[k][t["id"]]["learned"]["scores"].values()) < ACCEPT for t in tasks[k])), "chosen_face_scripted_feasible": int(sum(l[str(f)] for f, l in lab))}
                res[k]["geometric_chosen_face_scripted_feasible"] = int(sum(man[t["id"]]["scripted_feasible"][str(ch[k][t["id"]]["geometric"]["face"])] for t in tasks[k]))
                res[k]["strata"] = {name: {"scenes": len(ts), **{c: float(np.mean([per[c][idx[t["id"]]] for t in ts])) if ts else None for c in ("direct", "geometric", "learned")}} for name, ts in strata.items()}
            else:
                res[k]["learned_no_candidate_accepted"] = int(sum(max(ch[k][t["id"]]["learned"]["scores"].values()) < ACCEPT for t in tasks[k]))
        cf0 = outcomes_f038(f"cf/policy_{model}_*.jsonl").get(0, {})
        if cf0:
            res["counterfactual"] = counterfactual(tasks["counterfactual"], ch["counterfactual"], sv["counterfactual"], cf0, scr_cf)
            cfr = res["counterfactual"]["pairs"]
            ctrl = [(cfr[c]["learned"]["unchanged_and_expected"], cfr[c]["pairs"]) for c in ("control_keep", "control_other") if c in cfr]
            e1, e2 = res["E1"]["paired"], res["E2"]["paired"]
            g = {"beats_direct": bool(e1["learned_minus_direct"]["estimate"] >= GATES_B["learned_minus_direct_E1_points"]),
                 "approaches_geometric": bool(e1["learned_minus_geometric"]["estimate"] >= GATES_B["learned_minus_geometric_E1_noninferiority_points"]),
                 "exceeds_geometric": bool(e1["learned_minus_geometric"]["ci95"][0] > 0), "ordinary": bool(e2["learned_minus_direct"]["estimate"] >= GATES_B["learned_minus_direct_E2_min_points"]),
                 "goal_conditioning": bool(cfr["should_change"]["learned"]["changed_as_expected"] / cfr["should_change"]["pairs"] >= GATES_B["counterfactual_should_change_min"]
                                           and sum(a for a, _ in ctrl) / max(1, sum(b for _, b in ctrl)) >= GATES_B["counterfactual_controls_unchanged_min"])}
            res["gate_results"] = g
        out["models"][s] = res
    mech = {}
    for r in list(scr_cf.values()) + _jsonl("labels/scripted_selector_*.jsonl"):
        for x in r["faces"].values():
            b = x.get("skill_b")
            if b and not b["success"]:
                k = f"joint {b['tightest_joint']} {b['tightest_limit']} limit" if (b["reason"] or "").startswith("monitor: joint margin") else str(b["reason"])
                mech[k] = mech.get(k, 0) + 1
    out["scripted_failure_mechanisms_pool_and_counterfactual"] = mech
    side = {"servers": 0, "requests": 0, "rejected": 0, "pipeline_mismatch": 0, "rejected_goals": 0}
    for f in TRACES.rglob("*.norm.json"):
        if "f035sets" in f.parts or "f036main" in f.parts or "f037sets" in f.parts:
            continue
        a, b = json.loads(f.read_text()), json.loads(Path(str(f) + ".goal.json").read_text())
        side["servers"] += 1
        for k in ("requests", "rejected", "pipeline_mismatch"):
            side[k] += a[k]
        side["rejected_goals"] += b["rejected_goals"]
    out["inputs"] = side
    (DOCS / "summary_b.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({s: {"E1": {c: round(v["success_mean_over_trials"], 3) for c, v in r["E1"]["conditions"].items()}, "E1_oracle": r["E1"].get("oracle", {}).get("hindsight_success"), "E2": {c: round(v["success_mean_over_trials"], 3) for c, v in r["E2"]["conditions"].items()},
                          "gates": r.get("gate_results")} for s, r in out["models"].items()}, indent=1))


def K_in_zone(t):
    import v2_f035_skill as K35
    return K35.in_zone(t["destination"]["xy"])


def e2_other_tasks():
    """E2 scenes where some condition executes the non-default face: that face has no F037 execution and is run in every trial."""
    seld = json.loads((DOCS / "selector.json").read_text())
    sv = {r["id"]: r for r in _jsonl("survey/tasks_E2.jsonl")}
    tasks = json.loads((TRACES / "tasks" / "E2.json").read_text())
    for s in SEEDS:
        need = [dict(t, faces=[1 - t["default_face"]]) for t in tasks if any(v["face"] != t["default_face"] for v in choices(seld["models"][s], t, sv[t["id"]]).values())]
        (TRACES / "tasks" / f"E2_other_{s}.json").write_text(json.dumps(need, default=float))
        print(s, len(need), "E2 scenes need the other face")


# ---------------------------------------------------------------------------------------------------- Part A summary
def _cmp(j, s):
    """Joint against staged on the same items: counts, Wilson intervals, paired difference in points."""
    d = C._paired(j, s)
    return {"n": len(j), "staged": C._rate(sum(s), len(s)), "joint": C._rate(sum(j), len(j)), "joint_minus_staged": d["difference_points"], "only_joint": d["only_first"], "only_staged": d["only_second"], "mcnemar_exact_p": d["mcnemar_exact_p"]}


def _compose_cell(eps):
    """Direct composition episodes (Skill A then Skill B on one face): where they ended."""
    a = [x for x in eps if x and "skill_a" in x]
    b = [x["b"] for x in a if x["skill_a"]["stable_grasp"]]
    return {"episodes": len(eps), "skill_a_stable_grasp": len(b), "complete": sum(_ok(x) for x in a), "skill_b_given_skill_a": C._rate(sum(x["success"] for x in b), len(b)),
            "monitor_stops": sum(_stop(x) for x in a), "stop_reasons": C._stops([x["skill_a"].get("stop") or x.get("b", {}).get("stop") for x in a]),
            "skill_a_failures_without_stop": sum(not x["skill_a"]["stable_grasp"] and not x["skill_a"].get("stop") for x in a), "skill_b_failure_classes": C._stops([x.get("failure_class") for x in b if not x["success"]]),
            "steps_p50_p90_complete": np.percentile([_steps(x) for x in a if _ok(x)], [50, 90]).tolist() if any(_ok(x) for x in a) else None}


def summary_a():
    import v2_f028_stage1 as S1
    import v2_f032_stage3 as P32
    import v2_f033_validate as V33
    import v2_f034_retrain as P34
    man35, man36, man37 = (json.loads((m.DOCS / "manifests.json").read_text()) for m in (P35, C, S37))
    f38 = TRACES / "f035sets"
    tr = json.loads((DOCS / "training.json").read_text()) if (DOCS / "training.json").exists() else None
    out = {"feature": "V2-F038", "part": "A", "margin_points": MARGIN_POINTS, "primary_metrics": PRIMARY_A, "staged_optimizer_updates": STAGED_UPDATES, "training": tr, "seeds": {}}
    for s in SEEDS:
        st, jt = f"f035_{s}", f"joint_{s}"
        res = {"primary": {}, "detail": {}, "secondary": {}}
        # Skill A, tabletop: the five F028 sets
        ja, sa, det = [], [], {}
        for name in P35.F028_SETS:
            fj, fs = f38 / "f028" / jt / f"{name}.jsonl", P35.TRACES / "f028" / st / f"{name}.jsonl"
            if not fj.exists():
                break
            rj, rs = ({r["id"]: r for r in map(json.loads, f.read_text().splitlines())} for f in (fj, fs))
            ids = [i for i in rs if rs[i]["valid"]]
            if not all(i in rj and rj[i]["valid"] for i in ids):
                break
            j, b = [bool(rj[i]["success"]) for i in ids], [bool(rs[i]["success"]) for i in ids]
            det[name] = {**_cmp(j, b), "joint_failure_reasons": S1.score(list(rj.values()))["failure_reasons"], "staged_failure_reasons": S1.score(list(rs.values()))["failure_reasons"],
                         "monitor_stops": {"joint": S1.score(list(rj.values()))["monitor_stops"], "staged": S1.score(list(rs.values()))["monitor_stops"]},
                         "steps_p50_p90_successes": {"joint": S1.score(list(rj.values()))["steps_p50_p90_successes"], "staged": S1.score(list(rs.values()))["steps_p50_p90_successes"]}}
            ja, sa = ja + j, sa + b
        if len(det) == len(P35.F028_SETS):
            res["primary"]["skill_a_tabletop"], res["detail"]["f028_sets"] = _cmp(ja, sa), det
        # Skill B: B1 and B2 (primary), B3 (secondary)
        jb, sb, det = [], [], {}
        for name, key in (("B1", "B1_heldout_scene"), ("B2", "B2_heldout_destination"), ("B3", "B3_responsiveness")):
            ids = [e["id"] for e in man35[key]["episodes"]]
            rj, rs = {r["id"]: r for r in _jsonl(f"f035sets/b/{name}_{jt}.jsonl")}, {r["id"]: r for r in P35._jsonl(f"b/{name}_{st}.jsonl")}
            if not all(i in rj for i in ids):
                continue
            j, b = [bool(rj[i]["success"]) for i in ids], [bool(rs[i]["success"]) for i in ids]
            det[name] = {**_cmp(j, b), "joint_cell": P35.cell_b([rj[i] for i in ids]), "staged_cell": P35.cell_b([rs[i] for i in ids])}
            if name != "B3":
                jb, sb = jb + j, sb + b
        if "B1" in det and "B2" in det:
            res["primary"]["skill_b"] = _cmp(jb, sb)
        res["detail"]["skill_b_sets"] = {k: v for k, v in det.items() if k != "B3"}
        if "B3" in det:
            res["secondary"]["B3_destination_selection_success"] = det["B3"]
        # ordinary composition: F036 main (direct) and F037 E2 (direct on the default face)
        ids36, ids2, ids1 = ([e["id"] for e in m] for m in (man36["main"]["episodes"], man37["E2"]["episodes"], man37["E1"]["episodes"]))
        m_j, m_s = {r["id"]: r for r in _jsonl(f"f036main/main_{jt}_*.jsonl")}, {r["id"]: r for r in C._jsonl(f"main/main_{st}_*.jsonl")}
        e_j = {k: {r["id"]: r for r in _jsonl(f"f037sets/{k}_{jt}_*.jsonl")} for k in ("E1", "E2")}
        e_s = {k: {r["id"]: r for r in S37._jsonl(f"{k}/{k}_{st}_*.jsonl")} for k in ("E1", "E2")}
        if all(i in m_j for i in ids36) and all(i in e_j["E2"] for i in ids2):
            j = [_ok(m_j[i]) for i in ids36] + [_ok(e_j["E2"][i]["default"]) for i in ids2]
            b = [_ok(m_s[i]) for i in ids36] + [_ok(e_s["E2"][i]["default"]) for i in ids2]
            res["primary"]["composition_ordinary"] = _cmp(j, b)
            res["detail"]["composition_ordinary"] = {"f036_main": {**_cmp(j[:len(ids36)], b[:len(ids36)]), "joint_cell": _compose_cell([m_j[i] for i in ids36]), "staged_cell": _compose_cell([m_s[i] for i in ids36])},
                                                     "f037_E2": {**_cmp(j[len(ids36):], b[len(ids36):]), "joint_cell": _compose_cell([e_j["E2"][i]["default"] for i in ids2]), "staged_cell": _compose_cell([e_s["E2"][i]["default"] for i in ids2])}}
        # conflict scenes: direct composition per executed face, by whether that face is the scripted-feasible one (no selection, no recovery)
        if all(i in e_j["E1"] for i in ids1):
            eps = {e["id"]: e for e in man37["E1"]["episodes"]}
            by = {}
            for i in ids1:
                for key, face in (("default", eps[i]["default_face"]), ("other", 1 - eps[i]["default_face"])):
                    if key in e_j["E1"][i] and key in e_s["E1"][i]:
                        lab = "scripted_feasible_face" if eps[i]["scripted_feasible"][str(face)] else "scripted_infeasible_face"
                        by.setdefault(lab, []).append((e_j["E1"][i][key], e_s["E1"][i][key]))
                        if key == "default":
                            by.setdefault("default_face", []).append((e_j["E1"][i][key], e_s["E1"][i][key]))
            res["secondary"]["conflict_direct"] = {k: {**_cmp([_ok(a) for a, _ in v], [_ok(b) for _, b in v]), "joint_cell": _compose_cell([a for a, _ in v]), "staged_cell": _compose_cell([b for _, b in v])} for k, v in by.items()}
            if all(i in e_j["E2"] for i in ids2):                          # F037's own conditions with the joint checkpoint (secondary; never mixed with staged rows)
                j1, j2 = S37.summarize(e_j["E1"], man37["E1"]["episodes"]), S37.summarize(e_j["E2"], man37["E2"]["episodes"])
                s37 = json.loads((S37.DOCS / "summary.json").read_text())["models"][s]
                res["secondary"]["f037_conditions"] = {"joint": {"E1": j1["complete_task"], "E2": j2["complete_task"], "gate_results": S37.gates(j1, j2, man37["E1"]["episodes"]), "safety": {"E1": j1["safety"], "E2": j2["safety"]},
                                                                 "request_violations": {"E1": j1["request_violations"], "E2": j2["request_violations"]}},
                                                       "staged_recorded_f037": {"E1": s37["E1"]["complete_task"], "E2": s37["E2"]["complete_task"]}}
        # Skill A with visible non-target objects and in the drawer (F035's retention sets)
        stack = {}
        for name, (which, key, val) in V33.STACK.items():
            b0 = {r["scene"]: P32.scored(r) for r in P34._rows(P35.TRACES / "stack" / which, f"{which}_*.jsonl") if r["kind"] == "run" and r[key] == val and r["model"] == st}
            n1 = {r["scene"]: P32.scored(r) for r in P34._rows(f38 / "stack" / which, f"{which}_*.jsonl") if r["kind"] == "run" and r[key] == val and r["model"] == jt}
            if b0 and all(i in n1 for i in b0):
                stack[name] = {o: _cmp([bool(n1[i][o]) for i in sorted(b0)], [bool(b0[i][o]) for i in sorted(b0)]) for o in ("reach", "stable_grasp")}
        drawer = {}
        for which, scenes in (("E1", json.loads((P32.DOCS / "manifests.json").read_text())["E3"]["eligible"]), ("E2", json.loads((P34.DOCS / "manifests.json").read_text())["E2"]["eligible"])):
            b0 = {r["seed"]: P32.scored(r) for r in P34._rows(P35.TRACES / f"drawer_{which.lower()}", "runs_*.jsonl") if r["kind"] == "run" and r["model"] == st}
            n1 = {r["seed"]: P32.scored(r) for r in P34._rows(f38 / f"drawer_{which.lower()}", "runs_*.jsonl") if r["kind"] == "run" and r["model"] == jt}
            if all(i in n1 and i in b0 for i in scenes):
                drawer[which] = {**{o: _cmp([bool(n1[i][o]) for i in scenes], [bool(b0[i][o]) for i in scenes]) for o in ("reach", "stable_grasp")},
                                 "failure_classes": {"joint": P32.cell([n1[i] for i in scenes])["failure_classes"], "staged": P32.cell([b0[i] for i in scenes])["failure_classes"]}}
        res["secondary"].update({"stack": stack, "drawer": drawer})
        # execution stochasticity: the same scenes and faces with another action-sampling seed (trial 1 against trial 0)
        rep = {}
        for model, t0 in ((st, {k: outcomes_f037(st, k) for k in ("E1", "E2")}), (jt, {k: {i: {r["default_face"]: r["default"], **({1 - r["default_face"]: r["other"]} if "other" in r else {})} for i, r in e_j[k].items()} for k in ("E1", "E2")})):
            for k in ("E1", "E2"):
                t1 = outcomes_f038(f"e1e2/{k}_{model}_t1_0.jsonl").get(1, {})
                pairs = [(_ok(t0[k][i][f]), _ok(t1[i][f])) for i in t1 for f in t1[i] if i in t0[k] and f in t0[k][i]]
                if pairs:
                    rep.setdefault("joint" if model == jt else "staged", {})[k] = {"episodes": len(pairs), "trial_0_complete": sum(a for a, _ in pairs), "trial_1_complete": sum(b for _, b in pairs), "outcome_changed": sum(a != b for a, b in pairs)}
        res["secondary"]["repeat_trial"] = rep
        # optimization budget: intermediate joint checkpoints (diagnostic; never used to choose a checkpoint)
        bud = {}
        for k in (8000, 16000, 24000, STAGED_UPDATES):
            m = jt if k == STAGED_UPDATES else f"{jt}_{k:06d}"
            b1, fc = _jsonl(f"f035sets/b/B1_{m}.jsonl"), f38 / "f028" / m / "C_heldout_goal.jsonl"
            if b1 and fc.exists():
                c = S1.score([json.loads(l) for l in fc.read_text().splitlines()])
                bud[str(k)] = {"skill_b_B1": C._rate(sum(r["success"] for r in b1), len(b1)), "skill_a_C_heldout_goal": C._rate(c["successes"], c["scored"])}
        res["secondary"]["budget_diagnostic_joint_checkpoints"] = bud
        if set(res["primary"]) == set(PRIMARY_A):
            d = [v["joint_minus_staged"]["estimate"] for v in res["primary"].values()]
            res["decision"] = "staged advantage" if min(d) < -MARGIN_POINTS else "joint advantage" if max(d) > MARGIN_POINTS else "matches"
            out["seeds"][s] = res
        else:
            out.setdefault("incomplete", {})[s] = res
    labels = {r["decision"] for r in out["seeds"].values()}
    out["decision"] = (labels.pop() if len(labels) == 1 else "mixed") if len(out["seeds"]) == len(SEEDS) else None
    (DOCS / "summary_a.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"decision": out["decision"], **{s: {"decision": r["decision"], **{k: [v["staged"]["k"], v["joint"]["k"], v["n"], round(v["joint_minus_staged"]["estimate"], 1)] for k, v in r["primary"].items()}} for s, r in out["seeds"].items()},
                      "incomplete": {s: sorted(r["primary"]) for s, r in out.get("incomplete", {}).items()}}, indent=1))


def build_tasks():
    """Task lists for the workers (geometry and manifests only; written once)."""
    d = TRACES / "tasks"
    d.mkdir(parents=True, exist_ok=True)
    sel, info = selector_tasks()
    cf, cinfo = counterfactual_tasks()
    out = {"selector": info, "counterfactual": cinfo}
    for name, tasks in (("selector", sel), ("counterfactual", cf), ("E1", manifest_tasks("E1")), ("E2", manifest_tasks("E2"))):
        f = d / f"{name}.json"
        assert not f.exists(), f"{f} exists"
        f.write_text(json.dumps(tasks, default=float))
        out[name + "_tasks"] = len(tasks)
    (DOCS / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "freeze_a":
        freeze("protocol_a.json", protocol_a)
    elif cmd == "freeze_b":
        freeze("protocol_b.json", protocol_b)
    elif cmd == "tasks":
        build_tasks()
    elif cmd == "e2_other":
        e2_other_tasks()
    elif cmd == "summary_a":
        summary_a()
    elif cmd == "summary_b":
        summary_b()
    else:
        sys.exit(__doc__)
