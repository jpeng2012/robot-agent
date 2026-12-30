#!/usr/bin/env python3
"""V2-F067 study side (numpy only): two more training seeds of F066's arms B and C, the frozen protocol, the choice of
checkpoints on development scenes and the summary. Nothing of F066 is written; its runs are training seed 1.

  python v2_f067_study.py freeze       docs/v2_f067/protocol.json (before any F067 training; refuses to overwrite)
  python v2_f067_study.py pick         docs/v2_f067/checkpoints.json: F066's rule for each new run, then the method's checkpoint
  python v2_f067_study.py summary      docs/v2_f067/summary.json

Policies: A = frozen joint_s1000 (F038); B1, C1 = F066's runs (training seed 1000); B2, B3, C2, C3 = the same data,
configuration and starting checkpoint with training seeds 2000 and 3000."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import v2_f066_study as S

ROOT = Path(__file__).resolve().parent
DOCS, TRACES = ROOT / "docs" / "v2_f067", ROOT / "traces" / "v2" / "f067"
F66 = S.TRACES

# ------------------------------------------------------------------------------------------------------------------ runs
SEEDS = {1: 1000, 2: 2000, 3: 3000}                                     # training seed 1 is F066's, documented in its protocol and f066_init.json
METHODS = {"B": "expert-state segments (ordinary expert data)", "C": "policy-state segments (corrections)"}
RUN = {"B1": S.RUN["B"], "C1": S.RUN["C"], "B2": "traces/v2/train/f067_expert_s2000", "B3": "traces/v2/train/f067_expert_s3000", "C2": "traces/v2/train/f067_dagger_s2000", "C3": "traces/v2/train/f067_dagger_s3000"}
NEW = ["B2", "C2", "B3", "C3"]                                          # training order
POLICIES = ["A", "B1", "B2", "B3", "C1", "C2", "C3"]
OF = {m: [f"{m}{i}" for i in SEEDS] for m in METHODS}
SOURCE = {"A": (F66, "A"), "B1": (F66, "B"), "C1": (F66, "C"), **{r: (TRACES, r) for r in NEW}}      # where a policy's evaluation rows are

# ---------------------------------------------------------------------------------------------------------------- groups
MUSTARD = ["mustard", "mustard_6", "mustard_9", "mustard_10"]
TALL = ["cinnamon", "mustard_6", "mustard_9", "honey_3", "mustard", "cinnamon_2", "cinnamon_5", "mustard_10", "honey_1", "turmeric_6"]       # height 13 cm and above (F066 geometry)
unseen = lambda o, z: S.category(o, z)[0] in "34"                       # noqa: E731
GROUPS = {
    "all held-out scenes": lambda o, z: True,
    "never-collected geometries": unseen,
    "familiar low objects": lambda o, z: o in S.FAMILIAR_LOW,
    "tall objects (13 cm and above)": lambda o, z: o in TALL,
    "mustard bottles": lambda o, z: o in MUSTARD,
    "all except mustard bottles": lambda o, z: o not in MUSTARD,
    "never-collected geometries except mustard bottles": lambda o, z: unseen(o, z) and o not in MUSTARD,
    "cinnamon jars": lambda o, z: o.startswith("cinnamon"),
    "honey bottles": lambda o, z: o.startswith("honey"),
    "turmeric jars": lambda o, z: o.startswith("turmeric"),
    "mid-height objects (shaker, paprika)": lambda o, z: o in ("shaker", "paprika_2"),
    "elongated low object (cheese)": lambda o, z: o == "cheese_5",
    "training objects, unseen scene": lambda o, z: S.category(o, z)[0] == "1",
    "training objects, unseen destination zone": lambda o, z: S.category(o, z)[0] == "2",
}

# ----------------------------------------------------------------------------------------------------------------- gates
GATES = {
    "A training reproducibility": {"runs": NEW, "steps": 5000, "checkpoints": S.CHECKPOINTS, "tensors_loaded_bit_exact": 506, "inputs_finite": True, "nonfinite_gradient_tensors": 0,
                                   "max_logged_gradient_norm": 1.2, "mean_of_last_five_logged_losses_max": 0.030,
                                   "restarts": "infrastructure reasons only, the whole run again with the same seed, recorded"},
    "B held-out improvement": {"each_seed_minus_A_min_points": 5.0, "each_seed_interval": "95% bootstrap over scenes, lower bound above 0 (F066's gate B, read for every seed)",
                               "seed_mean_minus_A_min_points": 10.0},
    "C generalization": {"each_seed_minus_A_on_never_collected_geometries_min_points": 5.0, "each_seed_interval": "lower bound above 0 (F066's gate C, read for every seed)",
                         "seed_mean_minus_A_except_mustard_min_points": 5.0, "groups_except_mustard": ["all except mustard bottles", "never-collected geometries except mustard bottles"],
                         "except_mustard_interval": "scene-clustered lower bound above 0"},
    "D safety and retention": {"familiar_low_objects_minus_A_min_points": -3.0, "retention_sets_max_loss_episodes": 2, "monitor_stop_rate_minus_A_max_points": 2.0,
                               "kitchen_contact_plus_joint_margin_stops_max_percent_of_episodes": 2.0, "object_drop_rate_minus_A_max_points": 2.0, "applies_to": "every seed of the method",
                               "reported_whatever_the_gate": "whether kitchen-contact and joint-margin stops occur in every seed"},
    "E end-to-end compatibility": {"each_seed_minus_A_min_points_each_level": -5.0, "wrong_object_moves": 0, "unsupported_estimates_and_stale_pose_actions": "not more than A's", "applies_to": "every seed of the method"},
}
CLASSES = {"A": "reproducible C advantage", "B": "comparable B and C", "C": "reproducible B advantage", "D": "inconclusive"}
CLASSIFY = {"advantage": {"seed_mean_difference_min_points": 2.0, "scene_clustered_lower_bound_above": 0.0, "combined_lower_bound_above": 0.0, "every_seed_of_the_better_method_above_every_seed_of_the_other": True,
                          "also_positive_with_scene_lower_bound_above_0_on": ["never-collected geometries", "all except mustard bottles"]},
            "comparable": {"both_methods_pass_gate_B": True, "abs_seed_mean_difference_max_points": 3.0},
            "inconclusive": "anything else"}
SELECTION = ["a method is eligible when gates A to E pass for it (every seed)",
             "class A (reproducible C advantage): C if eligible, else B if eligible",
             "class B (comparable): B if eligible (ordinary expert collection is simpler), else C if eligible",
             "class C (reproducible B advantage): B if eligible, else C if eligible",
             "class D (inconclusive): B if eligible, else C if eligible",
             "no eligible method: F038 stays",
             "checkpoint of the selected method: among its three runs, each at the step chosen by F066's rule, the highest completion on the development scenes; ties: the lowest training seed. Held-out results are not used"]
BOOT = {"draws": 10000, "seed": 67, "unit": "scene (all trials and seeds of a scene stay together)"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tree_sha(d):
    """One hash of a directory: the sorted relative paths and the hash of each file."""
    h = hashlib.sha256()
    for f in sorted(p for p in Path(d).rglob("*") if p.is_file()):
        h.update(f.relative_to(d).as_posix().encode() + b"\0" + sha(f).encode() + b"\n")
    return h.hexdigest()


def _jsonl(root, pattern):
    return [json.loads(x) for f in sorted(Path(root).glob(pattern)) for x in f.read_text().splitlines() if x.strip()]


# -------------------------------------------------------------------------------------------------------------- protocol
CODE = ["v2_f067_study.py", "v2_f067_train.py", "v2_f067_worker.py", "tests/test_v2_f067.py", "v2_f066_worker.py", "v2_f066_study.py", "v2_f066_train.py", "v2_f065_evaluator.py", "v2_f046_worker.py", "v2_f035_worker.py", "v2_f035_skill.py",
        "v2_f028_skill.py", "v2_f035_train.py", "v2_f028_goal.py", "v2_f063_observer.py", "v2_f064_worker.py", "v2_f059_study.py"]


def freeze():
    f = DOCS / "protocol.json"
    assert not f.exists(), "protocol.json is frozen"
    assert not any((ROOT / RUN[r]).exists() for r in NEW) and not list(TRACES.glob("heldout/*/*.jsonl")), "F067 runs or episodes exist"
    DOCS.mkdir(parents=True, exist_ok=True)
    data = F66 / "lerobot" / "train"
    merge = json.loads((data / "meta" / "f066_merge.json").read_text())
    init66 = {a: json.loads((ROOT / S.RUN[a] / "f066_init.json").read_text()) for a in "BC"}
    assert all(i["training"] == S.TRAINING and i["init_model_sha256"] == sha(ROOT / S.INIT / "model.safetensors") for i in init66.values())
    out = {"feature": "V2-F067", "frozen_before": "any F067 training run and any evaluation episode of a new checkpoint",
           "question": "do expert-only fine-tuning (B) and correction fine-tuning (C) improve held-out manipulation over F038 reproducibly across training seeds, does C have a reproducible advantage over B, and can one be adopted",
           "baselines": {"controller": "F063 (1f97ff8)", "evaluator": "v2-sym (9d0ecf0)", "policy": S.INIT, "f066": "9834427"},
           "f066_protocol_sha256": sha(S.DOCS / "protocol.json"), "f066_splits_sha256": sha(S.DOCS / "splits.json"), "f066_selection_sha256": sha(S.DOCS / "selection.json"),
           "f066_gates": "unchanged and not reinterpreted; F066's frame mismatch (C 9,988, B 9,770, 2.2%) stays a documented deviation and the datasets are not rebalanced",
           "initialization": {"checkpoint": S.INIT, "model_sha256": sha(ROOT / S.INIT / "model.safetensors")},
           "data": {"dataset": str(data.relative_to(ROOT)), "tree_sha256": tree_sha(data), "merge_record_sha256": sha(data / "meta" / "f066_merge.json"), "stats_sha256": sha(data / "meta" / "stats.json"),
                    "episode_list_sha256": {a: hashlib.sha256(json.dumps(merge["episode_lists"][a]).encode()).hexdigest() for a in "BC"}, "frames_by_arm": merge["frames_by_arm"], "no_new_collection": True},
           "training": {"procedure": "v2_f066_train.train, unchanged; only the seed and the output directory differ", "configuration": {k: v for k, v in S.TRAINING.items() if k != "seed"}, "training_seeds": SEEDS, "runs": RUN, "order": NEW,
                        "seed_1": "F066's runs, kept as they are; seed 1000 is recorded in F066's protocol and in each run's f066_init.json",
                        "what_the_seed_sets": "the trainer's random state: sample order, the flow-matching noise and time draws, dropout. The starting weights are the same file in every run",
                        "limit": "a run is not bit-reproducible from its seed (GPU non-determinism); seed 1 was not rerun to check",
                        "failed_run": "infrastructure failure: the whole run again with the same seed into a fresh directory, recorded. No seed is replaced for its results"},
           "checkpoint_selection": {"per_run": "F066's rule: candidates 1250, 2500, 3750, 5000; highest completion on the development scenes, one trial; ties: the later checkpoint", "method_checkpoint": SELECTION[-1]},
           "evaluation": {"heldout": "F066's held-out scenes (splits.json), two trials, policy sampling seed = scene seed * 10 + trial, F046 single-object harness, v2-sym; scenes valid in all seven policies",
                          "reused_rows": "A, B1 and C1 are F066's recorded rows (held-out, retention, end to end); they are not rerun",
                          "order": "jobs of the four new checkpoints are interleaved (B2, C2, B3, C3, reversed on alternate groups), at most three policy workers",
                          "retention": S.RETENTION, "end_to_end": S.END_TO_END, "groups": list(GROUPS)},
           "statistics": {**BOOT, "per_seed": "S.paired of F066: scene mean over its trials, bootstrap over scenes (10,000 draws, seed 66)",
                          "method_difference": "seed mean of C minus seed mean of B per scene; scene-clustered bootstrap with the seeds fixed",
                          "training_variation": "per-seed rates, range and standard deviation; Welch interval on three against three seed rates (low precision, reported as such); all nine C-seed against B-seed pairs",
                          "combined": "bootstrap resampling scenes and, within each method, its three seeds; percentile interval. With three seeds it understates training variation and is reported as rough"},
           "gates": GATES, "classification": {"classes": CLASSES, "rule": CLASSIFY}, "selection": SELECTION,
           "adoption": "F067 recommends; replacing F038 in docs/robot_agent_v2_baseline.md is the reviewer's decision",
           "compute_limits": {"training_runs": 4, "steps_per_run": 5000, "policy_workers_on_the_gpu": 3, "trainings_at_once": 1, "no_additional_collection_or_training": True},
           "known_limits_at_freeze": ["three training seeds per method", "A, B1 and C1 were evaluated one day earlier than the new checkpoints, on the same machine and code", "F066's limits stand: single-object harness with exact object poses, held-out objects of the same kind as the training objects",
                                      "tests/test_v2_f065.py differs from the hash in docs/v2_f065/manifest.json since F066 (disclosed there); historical hashes are not rewritten"],
           "code_sha256": {c: sha(ROOT / c) for c in CODE}}
    f.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"protocol_sha256": sha(f), "data_tree_sha256": out["data"]["tree_sha256"]}))


# ------------------------------------------------------------------------------------------------------------ checkpoints
def pick():
    f = DOCS / "checkpoints.json"
    assert not f.exists(), "checkpoints.json is frozen"
    c66 = json.loads((S.DOCS / "checkpoints.json").read_text())["arms"]
    out = {"rule": "per run: highest completion on the development scenes, ties the later checkpoint (F066). Per method: " + SELECTION[-1], "runs": {"A": c66["A"], "B1": c66["B"], "C1": c66["C"]}}
    for run in NEW:
        tab = {}
        for step in S.CHECKPOINTS:
            rows = [r for r in _jsonl(TRACES, f"dev/{run}_{step}/*.jsonl") if r["valid"]]
            assert rows, (run, step)
            tab[str(step)] = {"valid": len(rows), "complete": sum(map(S._complete, rows)), "by_object": {o: [sum(S._complete(r) for r in rows if r["object"] == o), sum(r["object"] == o for r in rows)] for o in S.TRAIN_OBJECTS}}
        best = max(S.CHECKPOINTS, key=lambda s: (tab[str(s)]["complete"] / tab[str(s)]["valid"], s))
        ck = f"{RUN[run]}/checkpoints/{best:06d}/pretrained_model"
        out["runs"][run] = {"development": tab, "chosen_step": best, "checkpoint": ck, "model_sha256": sha(ROOT / ck / "model.safetensors")}
    out["method_checkpoint"] = {m: method_checkpoint({r: out["runs"][r] for r in OF[m]}) for m in METHODS}
    f.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({r: {"chosen_step": v.get("chosen_step"), "development": ({s: [x["complete"], x["valid"]] for s, x in v["development"].items()} if r != "A" else v["development"])} for r, v in out["runs"].items()} | {"method_checkpoint": out["method_checkpoint"]}, indent=1))


def method_checkpoint(runs):
    """The run of a method with the highest development completion at its chosen step; ties: the lowest seed."""
    rate = {r: (lambda d: d["complete"] / d["valid"])(v["development"][str(v["chosen_step"])]) for r, v in runs.items()}
    best = max(sorted(runs), key=lambda r: (rate[r], -int(r[1:])))
    return {"run": best, "training_seed": SEEDS[int(best[1:])], "checkpoint": runs[best]["checkpoint"], "model_sha256": runs[best]["model_sha256"], "development_rate": rate}


# ------------------------------------------------------------------------------------------------------------ statistics
def clustered(x, y):
    """Mean of x minus mean of y in points. x, y: arrays (seeds, scenes) of a scene's success fraction. Scene-clustered
    bootstrap with the seeds fixed."""
    d = x.mean(0) - y.mean(0)
    r = np.random.default_rng(BOOT["seed"])
    bs = d[r.integers(0, len(d), size=(BOOT["draws"], len(d)))].mean(1)
    return {"scenes": int(len(d)), "x_percent": float(100 * x.mean()), "y_percent": float(100 * y.mean()), "difference_points": float(100 * d.mean()), "low": float(100 * np.percentile(bs, 2.5)), "high": float(100 * np.percentile(bs, 97.5))}


def combined(x, y):
    """Scenes and, within each method, its seeds resampled together. Rough with three seeds."""
    r = np.random.default_rng(BOOT["seed"])
    n, out = x.shape[1], np.empty(BOOT["draws"])
    for i in range(BOOT["draws"]):
        sc = r.integers(0, n, n)
        out[i] = x[r.integers(0, len(x), len(x))][:, sc].mean() - y[r.integers(0, len(y), len(y))][:, sc].mean()
    return {"low": float(100 * np.percentile(out, 2.5)), "high": float(100 * np.percentile(out, 97.5))}


def seed_level(x, y):
    """Seed rates of two methods: range, standard deviation, Welch interval of the difference, and the seed pairs."""
    from scipy import stats
    a, b = 100 * x.mean(1), 100 * y.mean(1)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = float(np.sqrt(va + vb))
    df = float((va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))) if va + vb > 0 else float("nan")
    t = float(stats.t.ppf(0.975, df)) if se > 0 else 0.0
    d = float(a.mean() - b.mean())
    return {"x_seed_percent": a.tolist(), "y_seed_percent": b.tolist(), "x_range": [float(a.min()), float(a.max())], "y_range": [float(b.min()), float(b.max())], "x_sd": float(a.std(ddof=1)), "y_sd": float(b.std(ddof=1)),
            "difference_points": d, "welch_low": d - t * se, "welch_high": d + t * se, "welch_df": df, "pairs_x_above_y": int(sum(p > q for p in a for q in b)), "pairs": len(a) * len(b),
            "every_x_above_every_y": bool(a.min() > b.max()), "every_y_above_every_x": bool(b.min() > a.max())}


def classify(groups, gate_b):
    """groups[g] = {"clustered": C minus B, "combined": ..., "seeds": seed_level(C, B)}; gate_b[m] = bool."""
    R, allg = CLASSIFY["advantage"], groups["all held-out scenes"]

    def advantage(sign):
        d = lambda g: sign * groups[g]["clustered"]["difference_points"]            # noqa: E731
        lo = lambda g: sign * groups[g]["clustered"]["low" if sign > 0 else "high"]  # noqa: E731
        clo = sign * allg["combined"]["low" if sign > 0 else "high"]
        return bool(d("all held-out scenes") >= R["seed_mean_difference_min_points"] and lo("all held-out scenes") > 0 and clo > 0
                    and allg["seeds"]["every_x_above_every_y" if sign > 0 else "every_y_above_every_x"] and all(d(g) > 0 and lo(g) > 0 for g in R["also_positive_with_scene_lower_bound_above_0_on"]))
    if advantage(+1):
        return "A"
    if advantage(-1):
        return "C"
    if gate_b["B"] and gate_b["C"] and abs(allg["clustered"]["difference_points"]) <= CLASSIFY["comparable"]["abs_seed_mean_difference_max_points"]:
        return "B"
    return "D"


def select(cls, eligible):
    order = {"A": ["C", "B"], "B": ["B", "C"], "C": ["B", "C"], "D": ["B", "C"]}[cls]
    return next((m for m in order if eligible[m]), None)


# --------------------------------------------------------------------------------------------------------------- summary
def _episodes(p):
    root, name = SOURCE[p]
    out = {}
    for r in _jsonl(root, f"heldout/{name}/*.jsonl"):
        if r["valid"]:
            out.setdefault((r["object"], r["seed"]), []).append(r)
    return out


def _retention(p):
    root, name = SOURCE[p]
    n = name if root == F66 else "run" + name
    r = {}
    for st in ("A_seen", "C_heldout_goal"):
        rows = _jsonl(root, f"retention/f028/{n}/{st}.jsonl")
        r[f"f028_{st}"] = [sum(bool(x.get("success")) for x in rows), len(rows)]
    for st in ("B1", "B2"):
        rows = _jsonl(root, f"retention/b/{st}_{n}.jsonl")
        r[f"f035_{st}"] = [sum(bool(x.get("success")) for x in rows), len(rows)]
    rows = [x for x in _jsonl(root, f"retention/stack/e1/e1_{n}_*.jsonl") if x.get("kind") == "run"]
    r["stack_e1"] = [sum(bool(x.get("success")) for x in rows), len(rows)]
    rows = [x for x in _jsonl(root, f"retention/drawer_e1/runs_{n}_*.jsonl") if x.get("kind") == "run"]
    r["drawer_e1"] = [sum(bool(x.get("stable_grasp")) for x in rows), len(rows)]
    return r


def _e2e(p):
    import v2_f059_study as S59
    root, name = SOURCE[p]
    res, succ = {}, {}
    for lv in ("clean", "nominal"):
        cond, c, ends, sup, act = f"contained_sym@{lv}", Counter(), Counter(), Counter(), Counter()
        for rep in range(S.END_TO_END["repetitions"]):
            for r in _jsonl(root, f"e2e/{name}/rep{rep}_*.jsonl"):
                e = r["conditions"].get(cond)
                if not e or not e.get("valid"):
                    continue
                done = bool(e.get("complete") and e["steps"] <= 750)
                succ.setdefault(lv, {}).setdefault(r["id"], []).append(int(done))
                c["episodes"] += 1
                c["complete"] += done
                c["moves"] += len(e["moves"])
                c["failed_accepted_moves"] += sum(not m.get("complete") for m in e["moves"])
                c["monitor_stops"] += sum(bool(m.get("stop")) for m in e["moves"])
                c["wrong_object_moves"] += sum(bool(m.get("wrong_object")) for m in e["moves"])
                c["planner_refusals"] += len(e.get("refusals") or [])
                c["steps_complete"] += e["steps"] if done else 0
                ends[str(e.get("end"))] += 1
                sup.update(S59.support(e, cond))
                act.update(S59.actions(e, cond))
        res[lv] = {**{k: int(c[k]) for k in ("episodes", "complete", "moves", "failed_accepted_moves", "monitor_stops", "wrong_object_moves", "planner_refusals")}, "ends": dict(ends),
                   "unsupported_estimates": int(S59.UNSUPPORTED(sup)), "stale_pose_actions": int(act["stale-pose action"]), "mean_steps_complete": c["steps_complete"] / max(1, c["complete"])}
    return res, succ


EVENTS = {"kitchen contact during placement": "robot contact with the kitchen", "joint margin stop": "joint margin", "object touched before the grasp": "object disturbed before the grasp",
          "release timing": "premature or delayed release", "object drop (slip or grasp loss)": "object slip or grasp loss", "no stable grasp": "no stable grasp", "base drift": "base drift",
          "unstable final placement": "unstable final placement", "placement alignment": "placement alignment error"}


def _events(eps):
    rows = [(k, r["learned"]) for k, v in eps.items() for r in v]
    why = [(k, S._why(e) or "") for k, e in rows if not e["complete"]]
    return {name: {"episodes": sum(s in w for _, w in why), "scenes": sorted({f"{k[0]}:{k[1]}" for k, w in why if s in w})} for name, s in EVENTS.items()}


def summary():
    ck = json.loads((DOCS / "checkpoints.json").read_text())
    tr = json.loads((DOCS / "training.json").read_text())
    eps = {p: _episodes(p) for p in POLICIES}
    common = sorted(set.intersection(*[set(e) for e in eps.values()]))
    eps = {p: {k: eps[p][k] for k in common} for p in POLICIES}
    zone = {k: eps["A"][k][0]["zone"] for k in common}
    succ = {p: S._succ(eps[p]) for p in POLICIES}
    frac = {p: np.array([np.mean(succ[p][k]) for k in common]) for p in POLICIES}
    keep = {g: np.array([bool(f(k[0], zone[k])) for k in common]) for g, f in GROUPS.items()}
    stack = lambda m, g: np.stack([frac[r][keep[g]] for r in OF[m]])           # noqa: E731
    sub = lambda p, g: {k: succ[p][k] for k, q in zip(common, keep[g]) if q}  # noqa: E731
    rates = {g: {p: [int(sum(sum(v) for v in sub(p, g).values())), int(sum(len(v) for v in sub(p, g).values())), float(100 * frac[p][keep[g]].mean())] for p in POLICIES} for g in GROUPS}
    per_seed = {g: {**{f"{r}_minus_A": S.paired(sub(r, g), sub("A", g)) for m in METHODS for r in OF[m]}, **{f"C{i}_minus_B{i}": S.paired(sub(f"C{i}", g), sub(f"B{i}", g)) for i in SEEDS}} for g in GROUPS}
    A1 = lambda g: frac["A"][keep[g]][None]                                    # noqa: E731
    method = {g: {"B_minus_A": {"clustered": clustered(stack("B", g), A1(g)), "seed_rates_percent": (100 * stack("B", g).mean(1)).tolist()},
                  "C_minus_A": {"clustered": clustered(stack("C", g), A1(g)), "seed_rates_percent": (100 * stack("C", g).mean(1)).tolist()},
                  "C_minus_B": {"clustered": clustered(stack("C", g), stack("B", g)), "combined": combined(stack("C", g), stack("B", g)), "seeds": seed_level(stack("C", g), stack("B", g))}} for g in GROUPS}
    by_obj = {o: {p: [int(sum(sum(v) for k, v in succ[p].items() if k[0] == o)), int(sum(len(v) for k, v in succ[p].items() if k[0] == o))] for p in POLICIES} for o in S.ALL_OBJECTS}
    hashes = sum(len({r["learned"]["reset_hash"] for p in POLICIES for r in eps[p][k]}) == 1 for k in common)
    stages = {p: S._stage_table(eps[p]) for p in POLICIES}
    events = {p: _events(eps[p]) for p in POLICIES}
    n_ep = {p: stages[p]["episodes"] for p in POLICIES}
    stop = {p: 100 * stages[p]["monitor_stops"] / n_ep[p] for p in POLICIES}
    new_stop = {p: 100 * (events[p]["kitchen contact during placement"]["episodes"] + events[p]["joint margin stop"]["episodes"]) / n_ep[p] for p in POLICIES}
    drop = {p: 100 * events[p]["object drop (slip or grasp loss)"]["episodes"] / n_ep[p] for p in POLICIES}
    lat = {p: float(np.mean([r["inference_s_mean"] for v in eps[p].values() for r in v if r.get("inference_s_mean")])) for p in POLICIES}
    agree = {p: float(np.mean([len(set(v)) == 1 for v in succ[p].values() if len(v) > 1])) for p in POLICIES}
    ret = {p: _retention(p) for p in POLICIES}
    e2e, e2e_succ = {}, {}
    for p in POLICIES:
        e2e[p], e2e_succ[p] = _e2e(p)
    e2e_pair = {f"{r}_minus_A@{lv}": S.paired(e2e_succ[r].get(lv, {}), e2e_succ["A"].get(lv, {})) for m in METHODS for r in OF[m] for lv in ("clean", "nominal")}
    G, AL, GEO, LOW = GATES, "all held-out scenes", "never-collected geometries", "familiar low objects"
    gates = {"A training reproducibility": {}, "B held-out improvement": {}, "C generalization": {}, "D safety and retention": {}, "E end-to-end compatibility": {}}
    ga = G["A training reproducibility"]
    checks = {r: {"steps": tr["runs"][r]["runtime"]["steps"] == ga["steps"], "checkpoints": sorted(int(c) for c in tr["runs"][r]["checkpoints"]) == ga["checkpoints"],
                  "bit_exact_start": tr["runs"][r]["init"]["tensors_loaded_bit_exact"] == ga["tensors_loaded_bit_exact"] and tr["runs"][r]["init"]["init_model_sha256"] == ck["runs"]["A"]["model_sha256"],
                  "inputs_finite": bool(tr["runs"][r]["inputs"]["inputs_finite"]), "gradients_finite": not tr["runs"][r]["nonfinite_gradient_tensors"],
                  "gradient_norm": tr["runs"][r]["gradient_norm_max"] <= ga["max_logged_gradient_norm"], "final_loss": float(np.mean(tr["runs"][r]["loss_logged_every_100_steps"][-5:])) <= ga["mean_of_last_five_logged_losses_max"],
                  "seed": tr["runs"][r]["seed"] == SEEDS[int(r[1:])]} for r in NEW}
    for m in METHODS:
        new = [r for r in OF[m] if r in NEW]
        gates["A training reproducibility"][m] = {"runs": {r: checks[r] for r in new}, "restarts": {r: tr["runs"][r].get("restarts", 0) for r in new}, "pass": bool(all(all(checks[r].values()) for r in new))}
        d = {r: per_seed[AL][f"{r}_minus_A"] for r in OF[m]}
        gb = G["B held-out improvement"]
        gates["B held-out improvement"][m] = {"each_seed": {r: [x["difference_points"], x["low"], x["high"]] for r, x in d.items()}, "seed_mean_minus_A": method[AL][f"{m}_minus_A"]["clustered"],
                                              "pass": bool(all(x["difference_points"] >= gb["each_seed_minus_A_min_points"] and x["low"] > 0 for x in d.values())
                                                           and method[AL][f"{m}_minus_A"]["clustered"]["difference_points"] >= gb["seed_mean_minus_A_min_points"])}
        d, gc = {r: per_seed[GEO][f"{r}_minus_A"] for r in OF[m]}, G["C generalization"]
        ex = {g: method[g][f"{m}_minus_A"]["clustered"] for g in gc["groups_except_mustard"]}
        gates["C generalization"][m] = {"each_seed_never_collected": {r: [x["difference_points"], x["low"], x["high"]] for r, x in d.items()}, "except_mustard": ex,
                                        "pass": bool(all(x["difference_points"] >= gc["each_seed_minus_A_on_never_collected_geometries_min_points"] and x["low"] > 0 for x in d.values())
                                                     and all(x["difference_points"] >= gc["seed_mean_minus_A_except_mustard_min_points"] and x["low"] > 0 for x in ex.values()))}
        gd = G["D safety and retention"]
        seed_ok = {r: {"familiar_low": per_seed[LOW][f"{r}_minus_A"]["difference_points"] >= gd["familiar_low_objects_minus_A_min_points"],
                       "retention": all(ret[r][k][1] > 0 and ret[r][k][0] >= ret["A"][k][0] - gd["retention_sets_max_loss_episodes"] for k in S.RETENTION),
                       "monitor_stop_rate": stop[r] - stop["A"] <= gd["monitor_stop_rate_minus_A_max_points"], "new_stop_kinds": new_stop[r] <= gd["kitchen_contact_plus_joint_margin_stops_max_percent_of_episodes"],
                       "object_drops": drop[r] - drop["A"] <= gd["object_drop_rate_minus_A_max_points"]} for r in OF[m]}
        gates["D safety and retention"][m] = {"each_seed": seed_ok, "kitchen_contact_in_every_seed": bool(all(events[r]["kitchen contact during placement"]["episodes"] > 0 for r in OF[m])),
                                              "joint_margin_in_every_seed": bool(all(events[r]["joint margin stop"]["episodes"] > 0 for r in OF[m])), "pass": bool(all(all(v.values()) for v in seed_ok.values()))}
        ge = G["E end-to-end compatibility"]
        seed_ok = {r: {"completion": all(e2e_pair[f"{r}_minus_A@{lv}"].get("difference_points", -100) >= ge["each_seed_minus_A_min_points_each_level"] for lv in ("clean", "nominal")),
                       "wrong_object_moves": sum(e2e[r][lv]["wrong_object_moves"] for lv in e2e[r]) == 0,
                       "identity_and_stale_pose": all(e2e[r][lv][k] <= e2e["A"][lv][k] for lv in e2e[r] for k in ("unsupported_estimates", "stale_pose_actions"))} for r in OF[m]}
        gates["E end-to-end compatibility"][m] = {"each_seed": seed_ok, "pass": bool(all(all(v.values()) for v in seed_ok.values()))}
    eligible = {m: bool(all(gates[g][m]["pass"] for g in gates)) for m in METHODS}
    cls = classify({g: method[g]["C_minus_B"] for g in GROUPS}, {m: gates["B held-out improvement"][m]["pass"] for m in METHODS})
    chosen = select(cls, eligible)
    out = {"feature": "V2-F067", "protocol_sha256": sha(DOCS / "protocol.json"), "checkpoints": {r: {k: v for k, v in x.items() if k != "development"} | {"development": {s: [d["complete"], d["valid"]] for s, d in x["development"].items()} if r != "A" else x["development"]}
                                                                                              for r, x in ck["runs"].items()},
           "heldout": {"scenes_valid_in_all_policies": len(common), "resets_identical_across_policies_and_trials": int(hashes), "episodes_per_policy": n_ep, "rates": rates, "by_object": by_obj, "per_seed": per_seed, "method": method,
                       "stages": stages, "events": events, "monitor_stop_percent": stop, "new_stop_kinds_percent": new_stop, "object_drop_percent": drop, "trial_agreement": agree, "mean_inference_s": lat},
           "retention": ret, "end_to_end": {"policies": e2e, "paired": e2e_pair}, "gates": gates, "eligible": eligible,
           "classification": {"class": cls, "meaning": CLASSES[cls]}, "selected_method": chosen, "selected_checkpoint": ck["method_checkpoint"][chosen] if chosen else None,
           "decision": (f"replace F038 by the {METHODS[chosen]} checkpoint (recommendation)" if chosen else "F038 stays")}
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"rates": {g: {p: round(v[2], 1) for p, v in d.items()} for g, d in rates.items()}, "C_minus_B": {g: {"clustered": method[g]["C_minus_B"]["clustered"], "combined": method[g]["C_minus_B"]["combined"]} for g in list(GROUPS)[:7]},
                      "retention": ret, "e2e": {p: {lv: [e2e[p][lv]["complete"], e2e[p][lv]["episodes"]] for lv in e2e[p]} for p in POLICIES}, "gates": {g: {m: v[m]["pass"] for m in METHODS} for g, v in gates.items()},
                      "eligible": eligible, "class": cls, "selected": chosen, "checkpoint": out["selected_checkpoint"]}, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "freeze":
        freeze()
    elif cmd == "pick":
        pick()
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
