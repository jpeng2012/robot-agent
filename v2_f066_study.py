#!/usr/bin/env python3
"""V2-F066 study side (numpy only): scenario splits, budgets, the frozen protocol, segment selection and the summary.

  python v2_f066_study.py splits       docs/v2_f066/splits.json (frozen before collection; refuses to overwrite)
  python v2_f066_study.py select       docs/v2_f066/selection.json: the takeover segments of each fine-tuning arm, equal budgets
  python v2_f066_study.py freeze       docs/v2_f066/protocol.json (frozen before any held-out episode; refuses to overwrite)
  python v2_f066_study.py pick         docs/v2_f066/checkpoints.json: the checkpoint of each arm by the frozen rule (development scenes)
  python v2_f066_study.py summary      docs/v2_f066/summary.json

Arms: A = frozen joint_s1000 (F038); B = fine-tuned on expert segments from expert-reached states; C = fine-tuned on
expert segments from policy-reached states. B and C differ only in which controller acted before the switch."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DOCS, TRACES = ROOT / "docs" / "v2_f066", ROOT / "traces" / "v2" / "f066"
INIT = "traces/v2/train/f038_joint_s1000/checkpoints/032000/pretrained_model"

# ------------------------------------------------------------------------------------------------------------- scenarios
TRAIN_OBJECTS = ["ice_cube_m", "ice_cube_l", "cookie_dough", "shaker", "cinnamon", "mustard_6", "mustard_9", "honey_3"]
HELDOUT_OBJECTS = {"mustard": "unseen instance", "cinnamon_2": "unseen instance", "cinnamon_5": "unseen instance", "mustard_10": "unseen instance", "honey_1": "unseen instance",
                   "turmeric_6": "unseen category", "turmeric_4": "unseen category", "paprika_2": "unseen category", "cheese_5": "out of distribution"}
FAMILIAR_LOW = ["ice_cube_m", "ice_cube_l", "cookie_dough"]            # the objects of the F047-F065 benchmark among the training objects
ALL_OBJECTS = TRAIN_OBJECTS + list(HELDOUT_OBJECTS)
N_TRAIN, N_DEV, N_HELDOUT = 48, 12, 24                                  # scenes per object
TRIALS = 2                                                              # policy sampling seeds per held-out scene and arm
BUDGET_FRAMES = 10000                                                   # expert-labelled state-action pairs per fine-tuning arm
BUDGET_TOL = 0.01                                                       # B and C frame counts agree within 1%


def seeds(split, obj):
    k = ALL_OBJECTS.index(obj)
    if split == "train":
        assert obj in TRAIN_OBJECTS
        return [660000 + 100 * k + i for i in range(N_TRAIN)]
    if split == "development":
        assert obj in TRAIN_OBJECTS
        return [665200 + 20 * k + i for i in range(N_DEV)]
    assert split == "heldout"
    return [670000 + 100 * k + i for i in range(N_HELDOUT)]


def category(obj, zone):
    """Generalization category of a held-out scene."""
    if obj in HELDOUT_OBJECTS:
        return {"unseen instance": "3 unseen instance of a training category", "unseen category": "4 unseen object category", "out of distribution": "5 out-of-distribution shape"}[HELDOUT_OBJECTS[obj]]
    return "2 training object, unseen destination zone" if zone else "1 training object, unseen scene"


# -------------------------------------------------------------------------------------------------------------- training
TRAINING = {"initialization": INIT + " (bit-exact; new AdamW state)", "steps": 5000, "save_freq": 1250, "batch_size": 16, "optimizer_lr": 5e-5, "scheduler_warmup_steps": 200, "seed": 1000,
            "replay": "every third episode of F035's merged training set (episode index % 3 == 0), the same for both arms", "new_data": "the arm's selected takeover segments, all frames"}
CHECKPOINTS = [1250, 2500, 3750, 5000]
ARMS = {"A": "frozen joint_s1000", "B": "expert-state segments", "C": "policy-state segments"}
RUN = {"B": "traces/v2/train/f066_expert_s1000", "C": "traces/v2/train/f066_dagger_s1000"}

# ----------------------------------------------------------------------------------------------------------------- gates
GATES = {
    "A": {"takeover_completion_from_policy_states_min": 0.90, "rows_consecutive_and_expert_law": True},
    "B": {"primary": "completion of grasp-then-place under v2-sym, all held-out scenes, trials pooled", "C_minus_A_min_points": 5.0, "interval": "95% bootstrap over scenes, lower bound above 0",
          "C_minus_B": "reported; 'corrections beat expert-only data' only if the lower bound is above 0"},
    "C": {"scenes": "held-out object geometries (categories 3 and 4)", "C_minus_A_min_points": 5.0, "interval": "lower bound above 0"},
    "D": {"familiar_low_objects_C_minus_A_min_points": -3.0, "retention_sets_max_loss_episodes": 2, "monitor_stop_rate_C_minus_A_max_points": 2.0},
    "E": {"end_to_end": "F063 controller unchanged, v2-sym, F064's fresh task list, clean and nominal, 2 repetitions", "C_minus_A_min_points_each_level": -5.0, "wrong_object_moves": 0},
}
BOOTSTRAP = {"draws": 10000, "seed": 66, "unit": "scene (both trials of a scene stay together)"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def splits():
    f = DOCS / "splits.json"
    assert not f.exists(), "splits.json is frozen"
    DOCS.mkdir(parents=True, exist_ok=True)
    geo = {}
    for g in ("geometry.json", "geometry_pool.json"):
        geo.update(json.loads((TRACES / "pilot" / g).read_text()))
    out = {"feature": "V2-F066", "harness": "single-object grasp-then-place (v2_f066_worker: F046's atomic harness, skills, scripted experts and monitor unchanged)",
           "scene": "F035's scene for the seed; destination zone: never F035's held-out zone for training scenes, odd seeds inside it otherwise",
           "objects": {o: {"role": "training" if o in TRAIN_OBJECTS else "held-out: " + HELDOUT_OBJECTS[o], "size_m": geo[o]["size_m"] if o in geo else "docs/v2_f064/geometry.json", "asset": geo.get(o, {}).get("asset")} for o in ALL_OBJECTS},
           "training": {o: seeds("train", o) for o in TRAIN_OBJECTS}, "development": {o: seeds("development", o) for o in TRAIN_OBJECTS}, "heldout": {o: seeds("heldout", o) for o in ALL_OBJECTS},
           "pilot_development_seeds": "665000-665011 (expert screen, frozen-policy baseline of candidate objects) and 665100-665115 (takeover pilot); disjoint from the three lists above",
           "object_choice": "objects were chosen from the pilot: scripted experts feasible, hand can span the object. Held-out objects were seen by the frozen policy only, on development seeds; no fine-tuned policy existed",
           "budgets": {"rollout_attempts_per_prefix": N_TRAIN * len(TRAIN_OBJECTS), "expert_labelled_frames_per_arm_max": BUDGET_FRAMES}}
    assert len({s for k in ("training", "development", "heldout") for v in out[k].values() for s in v}) == sum(len(v) for k in ("training", "development", "heldout") for v in out[k].values())
    f.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"sha256": sha(f), "training_scenes": sum(len(v) for v in out["training"].values()), "development_scenes": sum(len(v) for v in out["development"].values()), "heldout_scenes": sum(len(v) for v in out["heldout"].values())}))


# ------------------------------------------------------------------------------------------------------------- selection
def _segments(prefix):
    out = {}
    for o in TRAIN_OBJECTS:
        for s in seeds("train", o):
            f = TRACES / "collect" / prefix / f"{o}_{s}.json"
            if f.exists():
                m = json.loads(f.read_text())
                if m.get("stored") and m["switch_reached"]:
                    out[(o, s)] = m
    return out


def select():
    """Equal budgets. Scenes are taken in a fixed round-robin order over objects; a scene enters both arms when both
    prefixes reached the switch and stored a segment; the lists stop at the frame budget of the smaller arm."""
    f = DOCS / "selection.json"
    assert not f.exists(), "selection.json is frozen"
    P, X = _segments("policy"), _segments("expert")
    order = [(o, seeds("train", o)[i]) for i in range(N_TRAIN) for o in TRAIN_OBJECTS]
    both, n = [k for k in order if k in P and k in X], {"C": 0, "B": 0}
    chosen = []
    for k in both:
        if max(n["C"] + P[k]["n_steps"], n["B"] + X[k]["n_steps"]) > BUDGET_FRAMES:
            break
        chosen.append(k)
        n["C"] += P[k]["n_steps"]
        n["B"] += X[k]["n_steps"]
    rec = {"scenes": [[o, s] for o, s in chosen], "frames": n, "segments": len(chosen), "by_object": dict(Counter(o for o, _ in chosen)), "by_skill": dict(Counter(P[k]["switch"]["skill"] for k in chosen)),
           "by_switch_step": {sk: dict(sorted(Counter(P[k]["switch"]["step"] for k in chosen if P[k]["switch"]["skill"] == sk).items())) for sk in ("reach_to_grasp", "place")},
           "not_selected": {"policy prefix stored, expert prefix not": sum(k in P and k not in X for k in order), "expert prefix stored, policy prefix not": sum(k in X and k not in P for k in order), "neither": sum(k not in P and k not in X for k in order),
                            "beyond the frame budget": len(both) - len(chosen)},
           "frame_difference_fraction": abs(n["C"] - n["B"]) / max(n.values())}
    rec["within_budget_tolerance"] = bool(rec["frame_difference_fraction"] <= BUDGET_TOL)
    f.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "scenes"}, indent=1))


# ------------------------------------------------------------------------------------------------------------ statistics
def paired(x, y):
    """x minus y in points over the scenes present in both: scene mean over its trials, bootstrap over scenes."""
    keys = sorted(set(x) & set(y))
    if not keys:
        return {"scenes": 0}
    d = np.array([np.mean(x[k]) - np.mean(y[k]) for k in keys])
    r = np.random.default_rng(BOOTSTRAP["seed"])
    bs = d[r.integers(0, len(d), size=(BOOTSTRAP["draws"], len(d)))].mean(1)
    return {"scenes": len(keys), "x_percent": float(100 * np.mean([np.mean(x[k]) for k in keys])), "y_percent": float(100 * np.mean([np.mean(y[k]) for k in keys])), "difference_points": float(100 * d.mean()),
            "low": float(100 * np.percentile(bs, 2.5)), "high": float(100 * np.percentile(bs, 97.5)), "scenes_x_better": int((d > 0).sum()), "scenes_y_better": int((d < 0).sum())}


def _jsonl(pattern):
    return [json.loads(x) for f in sorted(TRACES.glob(pattern)) for x in f.read_text().splitlines() if x.strip()]


# -------------------------------------------------------------------------------------------------------------- protocol
RETENTION = {"f028_A_seen": "F028 reach-to-grasp, seen scenes (50)", "f028_C_heldout_goal": "F028 reach-to-grasp, held-out goals (50)", "f035_B1": "F035 transport-and-place, held-out scenes (50)",
             "f035_B2": "F035 transport-and-place, held-out destination zone (50)", "stack_e1": "F031 Stack reach-to-grasp scenes (F035's retention run)", "drawer_e1": "F032 drawer reach-to-grasp scenes (F035's retention run)"}
END_TO_END = {"tasks": "traces/v2/f064/tasks/new.json (63 tasks, seeds 600000 and above; never used for training or selection)", "conditions": ["contained_sym@clean", "contained_sym@nominal"], "repetitions": 2,
              "controller": "F063 (v2_f065_evaluator.compose: v2_f064_worker.run, condition contained, evaluator v2-sym), unchanged; only the policy checkpoint differs"}
CODE = ["v2_f066_worker.py", "v2_f066_study.py", "v2_f066_train.py", "tests/test_v2_f066.py", "v2_f065_evaluator.py", "v2_f046_worker.py", "v2_f045_worker.py", "v2_f035_worker.py", "v2_f035_skill.py", "v2_f028_skill.py", "v2_f028_worker.py",
        "v2_f035_train.py", "v2_f028_goal.py", "v2_f063_observer.py", "v2_f064_worker.py", "v2_f057_worker.py", "v2_f058_worker.py"]


def freeze():
    f = DOCS / "protocol.json"
    assert not f.exists(), "protocol.json is frozen"
    assert not list(TRACES.glob("heldout/*/*.jsonl")) and not list(TRACES.glob("e2e/*/*.jsonl")) and not list(TRACES.glob("retention/*")), "held-out episodes exist"
    out = {"feature": "V2-F066", "frozen_before": "any held-out, retention or end-to-end episode of a fine-tuned checkpoint",
           "hypothesis": "fine-tuning on expert corrections from policy-reached states (C) improves held-out manipulation over the frozen policy (A) and over equal-budget fine-tuning on expert segments from expert-reached states (B)",
           "baselines": {"controller": "F063 (1f97ff8)", "evaluator": "v2-sym (9d0ecf0)", "policy": INIT}, "arms": ARMS, "runs": RUN,
           "splits_sha256": sha(DOCS / "splits.json"), "selection_sha256": sha(DOCS / "selection.json"), "training": TRAINING,
           "chunk_labels": "a segment is stored as an episode of consecutive expert steps from the switch state; a frame's target is the expert's own next actions; steps beyond the segment are padding and excluded from the loss",
           "checkpoint_selection": {"candidates": CHECKPOINTS, "scenes": "development scenes of the training objects (splits.json), one trial", "rule": "highest completion of grasp-then-place under v2-sym; ties: the later checkpoint", "same_rule_for": ["B", "C"]},
           "heldout_evaluation": {"scenes": "splits.json heldout: 17 objects x 24 scenes", "trials": TRIALS, "policy_sampling_seed": "scene seed * 10 + trial", "pairing": "identical scene resets in all arms (reset hash compared)",
                                  "order": "one worker process per arm, the three arms run concurrently on the same scene lists; a scene with no grasp candidate or an invalid reset is excluded in all arms",
                                  "primary": "completion of grasp-then-place (stable grasp, then Skill B's verdict under v2-sym)", "stages": ["stable grasp", "transport", "placement", "release", "stable"],
                                  "categories": sorted({category(o, z) for o in ALL_OBJECTS for z in (False, True)})},
           "retention": RETENTION, "end_to_end": END_TO_END, "statistics": {**BOOTSTRAP, "difference": "mean over scenes of the scene's success fraction over its trials"}, "gates": GATES,
           "adoption": "C is recommended for adoption only if gates A to E pass. 'Corrections beat expert-only data' is claimed only if C minus B has a lower bound above 0. B is reported with the same tables",
           "compute_limits": {"training_steps_per_arm": TRAINING["steps"], "no_additional_collection_or_training": True, "policy_workers_on_the_gpu": 3},
           "known_limits_at_freeze": ["one training seed per arm", "exact object poses in the single-object harness (as F045 and F046)", "tall objects are not supported by the F063 controller: the end-to-end check uses the benchmark's low objects only",
                                      "held-out objects were chosen with the frozen policy's results on development seeds"],
           "code_sha256": {c: sha(ROOT / c) for c in CODE}}
    f.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"protocol_sha256": sha(f)}))


def _complete(r):
    return bool((r.get("learned") or {}).get("complete"))


def pick():
    """The frozen rule on the development scenes."""
    f = DOCS / "checkpoints.json"
    assert not f.exists(), "checkpoints.json is frozen"
    out = {"rule": "highest completion on the development scenes; ties: the later checkpoint", "arms": {}}
    for arm in ("B", "C"):
        tab = {}
        for step in CHECKPOINTS:
            rows = [r for r in _jsonl(f"dev/{arm}_{step}/*.jsonl") if r["valid"]]
            assert rows, (arm, step)
            tab[step] = {"valid": len(rows), "complete": sum(map(_complete, rows)), "by_object": {o: [sum(_complete(r) for r in rows if r["object"] == o), sum(r["object"] == o for r in rows)] for o in TRAIN_OBJECTS}}
        best = max(CHECKPOINTS, key=lambda s: (tab[s]["complete"] / tab[s]["valid"], s))
        ck = f"{RUN[arm]}/checkpoints/{best:06d}/pretrained_model"
        out["arms"][arm] = {"development": tab, "chosen_step": best, "checkpoint": ck, "model_sha256": sha(ROOT / ck / "model.safetensors")}
    rows = [r for r in _jsonl("dev/A/*.jsonl") if r["valid"]]
    out["arms"]["A"] = {"development": {"valid": len(rows), "complete": sum(map(_complete, rows))}, "checkpoint": INIT, "model_sha256": sha(ROOT / INIT / "model.safetensors")}
    f.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({a: {"chosen_step": v.get("chosen_step"), "development": ({s: [x["complete"], x["valid"]] for s, x in v["development"].items()} if a != "A" else v["development"])} for a, v in out["arms"].items()}, indent=1))


# --------------------------------------------------------------------------------------------------------------- summary
def _collection():
    out = {}
    for prefix in ("policy", "expert"):
        c, fail, labels, dis = Counter(), Counter(), Counter(), {"reach_to_grasp": [], "place": []}
        for o in TRAIN_OBJECTS:
            for sd in seeds("train", o):
                f = TRACES / "collect" / prefix / f"{o}_{sd}.json"
                if not f.exists():
                    c["missing"] += 1
                    continue
                m = json.loads(f.read_text())
                c["attempts"] += 1
                if not m["valid"]:
                    c["invalid reset or no candidate"] += 1
                    continue
                oc, sk = m["outcome"], m["switch"]["skill"]
                why = str(oc.get("stop") or (oc.get("skill_b") or {}).get("reason") or ("no stable grasp" if not oc["skill_a"]["stable_grasp"] else "?"))
                if not m["switch_reached"]:
                    c["switch not reached"] += 1
                    fail["before the switch: " + ("task completed first" if oc.get("complete") else ("skill ended first" if why == "?" else why))] += 1
                    continue
                c["switch reached"] += 1
                c[f"switch reached: {sk}"] += 1
                c["complete after takeover"] += bool(oc.get("complete"))
                c[f"complete after takeover: {sk}"] += bool(oc.get("complete"))
                c["frames"] += m["n_steps"]
                if not oc.get("complete"):
                    fail[f"after takeover ({sk}, step {m['switch']['step']}, {o}): {why}"] += 1
                for x in m.get("prefix_expert_pairs") or []:
                    dis["reach_to_grasp" if x["label"] in ("align", "descend", "close") else "place"].append(float(np.abs(np.clip(x["policy"][:6], -1, 1) - np.asarray(x["expert"][:6])).mean()))
        out[prefix] = {**dict(c), "takeover_completion": c["complete after takeover"] / max(1, c["switch reached"]), "not_complete": dict(fail),
                       "policy_minus_expert_first_action_abs_mean": {k: (float(np.mean(v)) if v else None) for k, v in dis.items()}, "policy_states_compared": {k: len(v) for k, v in dis.items()}}
    return out


def _episodes(arm):
    """{(object, seed): [row per trial]} of valid held-out episodes."""
    out = {}
    for r in _jsonl(f"heldout/{arm}/*.jsonl"):
        if r["valid"]:
            out.setdefault((r["object"], r["seed"]), []).append(r)
    return out


def _why(e):
    a = e["skill_a"]
    if not a["stable_grasp"]:
        return "grasp: " + str(a["stop"] or "no stable grasp within the step budget")
    b = e["skill_b"]
    return None if b["success"] else "place: " + str(b["reason"])


def _stage_table(eps):
    rows = [r["learned"] for v in eps.values() for r in v]
    g = [e for e in rows if e["skill_a"]["stable_grasp"]]
    med = lambda k: float(np.median([e["skill_b"][k] for e in g if e["skill_b"].get(k) is not None])) if g else None       # noqa: E731
    st = lambda k: sum(bool(e["skill_b"]["stages"][k]) for e in g)      # noqa: E731
    return {"episodes": len(rows), "reach_to_grasp_no_monitor_stop": sum(not e["skill_a"]["stop"] for e in rows), "grasp_acquired": len(g), "grasp_at_goal_pose": sum(bool(e["skill_a"]["at_goal"]) for e in g),
            "transport": st("transport"), "grasp_retained_in_transport": sum(not e["skill_b"].get("grasp_lost") for e in g), "released": sum(bool(e["skill_b"].get("released")) for e in g), "placement": st("placement"),
            "release_and_hand_clear": st("release"), "stable_after_release": st("stable"), "complete": sum(bool(e["complete"]) for e in rows), "monitor_stops": sum(bool(e.get("stop")) for e in rows),
            "skill_b_timeouts": sum(bool(e["skill_b"].get("timeout")) for e in g), "median_final_xy_err_m": med("final_xy_err_m"), "median_final_yaw_err_rad_v2_sym": med("final_yaw_err_rad"),
            "median_steps_complete": float(np.median([e["steps"] for e in rows if e["complete"]])) if any(e["complete"] for e in rows) else None,
            "failures": dict(Counter(_why(e) for e in rows if not e["complete"]).most_common())}


def _succ(eps, keep=lambda o, z: True):
    return {k: [int(bool(r["learned"]["complete"])) for r in v] for k, v in eps.items() if keep(k[0], v[0]["zone"])}


def _retention():
    out = {}
    for arm in ARMS:
        r = {}
        for st in ("A_seen", "C_heldout_goal"):
            rows = _jsonl(f"retention/f028/{arm}/{st}.jsonl")
            r[f"f028_{st}"] = [sum(bool(x.get("success")) for x in rows), len(rows)]
        for st in ("B1", "B2"):
            rows = _jsonl(f"retention/b/{st}_{arm}.jsonl")
            r[f"f035_{st}"] = [sum(bool(x.get("success")) for x in rows), len(rows)]
        rows = [x for x in _jsonl(f"retention/stack/e1/e1_{arm}_*.jsonl") if x.get("kind") == "run"]
        r["stack_e1"] = [sum(bool(x.get("success")) for x in rows), len(rows)]
        rows = [x for x in _jsonl(f"retention/drawer_e1/runs_{arm}_*.jsonl") if x.get("kind") == "run"]
        r["drawer_e1"] = [sum(bool(x.get("stable_grasp")) for x in rows), len(rows)]
        out[arm] = r
    return out


def _e2e():
    out, succ = {}, {}
    for arm in ARMS:
        res = {}
        for lv in ("clean", "nominal"):
            c, ends = Counter(), Counter()
            for rep in range(END_TO_END["repetitions"]):
                for r in _jsonl(f"e2e/{arm}/rep{rep}_*.jsonl"):
                    e = r["conditions"].get(f"contained_sym@{lv}")
                    if not e or not e.get("valid"):
                        continue
                    done = bool(e.get("complete") and e["steps"] <= 750)
                    succ.setdefault((arm, lv), {}).setdefault(r["id"], []).append(int(done))
                    c["episodes"] += 1
                    c["complete"] += done
                    c["moves"] += len(e["moves"])
                    c["failed_accepted_moves"] += sum(not m.get("complete") for m in e["moves"])
                    c["monitor_stops"] += sum(bool(m.get("stop")) for m in e["moves"])
                    c["wrong_object_moves"] += sum(bool(m.get("wrong_object")) for m in e["moves"])
                    c["steps_complete"] += e["steps"] if done else 0
                    ends[str(e.get("end"))] += 1
            res[lv] = {**dict(c), "ends": dict(ends), "mean_steps_complete": c["steps_complete"] / max(1, c["complete"])}
        out[arm] = res
    out["paired"] = {f"{x}_minus_{y}@{lv}": paired(succ.get((x, lv), {}), succ.get((y, lv), {})) for x, y in (("C", "A"), ("B", "A"), ("C", "B")) for lv in ("clean", "nominal")}
    return out


def summary():
    col, eps = _collection(), {a: _episodes(a) for a in ARMS}
    common = set(eps["A"]) & set(eps["B"]) & set(eps["C"])
    eps = {a: {k: v for k, v in e.items() if k in common} for a, e in eps.items()}
    cats = sorted({category(o, z) for o in ALL_OBJECTS for z in (False, True)})
    groups = {"all held-out scenes": lambda o, z: True, **{c: (lambda o, z, c=c: category(o, z) == c) for c in cats},
              "held-out object geometries (categories 3 and 4)": lambda o, z: category(o, z)[0] in "34", "familiar low objects": lambda o, z: o in FAMILIAR_LOW,
              "tall or mid training objects": lambda o, z: o in TRAIN_OBJECTS and o not in FAMILIAR_LOW}
    comp = {g: {f"{x}_minus_{y}": paired(_succ(eps[x], keep), _succ(eps[y], keep)) for x, y in (("C", "A"), ("B", "A"), ("C", "B"))} for g, keep in groups.items()}
    by_obj = {o: {a: [sum(sum(v) for k, v in _succ(eps[a]).items() if k[0] == o), sum(len(v) for k, v in _succ(eps[a]).items() if k[0] == o)] for a in ARMS} for o in ALL_OBJECTS}
    hashes = {k: len({r["learned"]["reset_hash"] for a in ARMS for r in eps[a][k]}) == 1 for k in common}
    agree = {a: float(np.mean([len(set(v)) == 1 for v in _succ(eps[a]).values() if len(v) > 1])) for a in ARMS}
    sc = {a: {k: float(np.mean(v)) for k, v in _succ(eps[a]).items()} for a in ARMS}
    moves = {f"{x}_vs_{y}": {"gained_in_every_trial": sum(sc[x][k] == 1 and sc[y][k] == 0 for k in common), "lost_in_every_trial": sum(sc[x][k] == 0 and sc[y][k] == 1 for k in common),
                             "mixed": sum(sc[x][k] != sc[y][k] and not {sc[x][k], sc[y][k]} <= {0.0, 1.0} for k in common)} for x, y in (("C", "A"), ("B", "A"), ("C", "B"))}
    stages = {a: {g: _stage_table({k: v for k, v in eps[a].items() if keep(k[0], v[0]["zone"])}) for g, keep in groups.items()} for a in ARMS}
    lat = {a: float(np.mean([r["inference_s_mean"] for v in eps[a].values() for r in v if r.get("inference_s_mean")])) for a in ARMS}
    ret, e2e = _retention(), _e2e()
    stop = {a: 100 * stages[a]["all held-out scenes"]["monitor_stops"] / max(1, stages[a]["all held-out scenes"]["episodes"]) for a in ARMS}
    G, allc, geo, low = GATES, comp["all held-out scenes"], comp["held-out object geometries (categories 3 and 4)"], comp["familiar low objects"]
    gates = {
        "A data validity": {"takeover_completion_from_policy_states": col["policy"]["takeover_completion"], "from_expert_states": col["expert"]["takeover_completion"],
                            "pass": bool(col["policy"]["takeover_completion"] >= G["A"]["takeover_completion_from_policy_states_min"])},
        "B held-out manipulation": {"C_minus_A": allc["C_minus_A"], "C_minus_B": allc["C_minus_B"], "B_minus_A": allc["B_minus_A"],
                                    "pass": bool(allc["C_minus_A"]["difference_points"] >= G["B"]["C_minus_A_min_points"] and allc["C_minus_A"]["low"] > 0), "corrections_beat_expert_only_data": bool(allc["C_minus_B"]["low"] > 0)},
        "C generalization": {"C_minus_A": geo["C_minus_A"], "B_minus_A": geo["B_minus_A"], "pass": bool(geo["C_minus_A"]["difference_points"] >= G["C"]["C_minus_A_min_points"] and geo["C_minus_A"]["low"] > 0)},
        "D safety and retention": {"familiar_low_C_minus_A": low["C_minus_A"], "retention": ret, "monitor_stop_percent": stop,
                                   "pass": bool(low["C_minus_A"]["difference_points"] >= G["D"]["familiar_low_objects_C_minus_A_min_points"] and stop["C"] - stop["A"] <= G["D"]["monitor_stop_rate_C_minus_A_max_points"]
                                                and all(ret["C"][k][1] > 0 and ret["C"][k][0] >= ret["A"][k][0] - G["D"]["retention_sets_max_loss_episodes"] for k in RETENTION))},
        "E end-to-end compatibility": {"paired": e2e["paired"], "wrong_object_moves_C": sum(e2e["C"][lv].get("wrong_object_moves", 0) for lv in ("clean", "nominal")),
                                       "pass": bool(all(e2e["paired"][f"C_minus_A@{lv}"].get("difference_points", -100) >= G["E"]["C_minus_A_min_points_each_level"] for lv in ("clean", "nominal"))
                                                    and sum(e2e["C"][lv].get("wrong_object_moves", 0) for lv in ("clean", "nominal")) == 0)},
    }
    for arm in ("B",):                                                  # the same gates read for the expert-only arm (reported, not the hypothesis)
        gates["B arm, same thresholds"] = {"held-out": bool(allc["B_minus_A"]["difference_points"] >= G["B"]["C_minus_A_min_points"] and allc["B_minus_A"]["low"] > 0),
                                           "geometries": bool(geo["B_minus_A"]["difference_points"] >= G["C"]["C_minus_A_min_points"] and geo["B_minus_A"]["low"] > 0),
                                           "retention": bool(all(ret["B"][k][1] > 0 and ret["B"][k][0] >= ret["A"][k][0] - G["D"]["retention_sets_max_loss_episodes"] for k in RETENTION)),
                                           "familiar_low_B_minus_A": low["B_minus_A"], "monitor_stop_percent": stop["B"],
                                           "end_to_end": {lv: e2e["paired"][f"B_minus_A@{lv}"] for lv in ("clean", "nominal")}}
    out = {"feature": "V2-F066", "protocol_sha256": sha(DOCS / "protocol.json"), "checkpoints": json.loads((DOCS / "checkpoints.json").read_text()), "collection": col, "selection": {k: v for k, v in json.loads((DOCS / "selection.json").read_text()).items() if k != "scenes"},
           "heldout": {"scenes_valid_in_all_arms": len(common), "resets_identical_across_arms_and_trials": sum(hashes.values()), "episodes_per_arm": {a: sum(len(v) for v in eps[a].values()) for a in ARMS}, "by_object": by_obj, "paired": comp,
                       "stages": stages, "trial_agreement": agree, "scene_changes": moves, "mean_inference_s": lat},
           "retention": ret, "end_to_end": e2e, "gates": gates, "all_gates_pass": bool(all(g["pass"] for k, g in gates.items() if "pass" in g))}
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"by_object": by_obj, "paired": {g: {k: [round(v.get("difference_points", 0), 1), round(v.get("low", 0), 1), round(v.get("high", 0), 1), v.get("scenes")] for k, v in d.items()} for g, d in comp.items()},
                      "retention": ret, "e2e": {a: {lv: [e2e[a][lv].get("complete"), e2e[a][lv].get("episodes")] for lv in ("clean", "nominal")} for a in ARMS}, "gates": {k: g.get("pass") for k, g in gates.items()}}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "splits":
        splits()
    elif cmd == "select":
        select()
    elif cmd == "freeze":
        freeze()
    elif cmd == "pick":
        pick()
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
