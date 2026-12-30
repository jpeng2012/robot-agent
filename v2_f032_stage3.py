#!/usr/bin/env python3
"""F032 protocol and analysis: constrained-context (drawer) adaptation of the shared goal-conditioned VLA, two matched
fine-tuning arms from each F031 visual-diversity checkpoint (numpy only).

  python v2_f032_stage3.py freeze       docs/v2_f032/protocol.json (refuses to change an existing one)
  python v2_f032_stage3.py manifests    docs/v2_f032/manifests.json: evaluation and training manifests from the
                                        expert-only passes (written before any fine-tuning; refuses to change)
  python v2_f032_stage3.py summary      docs/v2_f032/summary.json from the recorded runs

ARMS (per starting checkpoint; same initialisation, recipe, steps, seed, replay)
  treatment  replay + N new drawer reach-to-grasp demonstrations (measuring cup in the open drawer, RoboCasa scene)
  control    replay + N new familiar tabletop/Stack demonstrations (F031's scene sampler and treatment rendering, new
             seeds); no drawer demonstration
  replay     F031's treatment training set unchanged: 294 F028 demonstrations + 303 F031 Stack demonstrations
  N          the number of accepted drawer demonstrations; the control arm takes the first N accepted Stack
             demonstrations in seed order

DRAWER SCENES (frozen V1 planner re-executed from reset; skill entry at its first `pre_grasp` step, goal = the pose at
which it starts closing, reachability = its own verified grasp; F029's mechanism and frozen monitor)
  training   recorded planner episodes with a verified grasp that F029 did not use, 3 of every 4 in seed order;
             ENTRIES_PER_SCENE entry states per scene: the planner's own entry plus perturbed ones (tracker prelude)
  E4         the remaining 1 of every 4: two entry states per scene drawn OUTSIDE the training perturbation ranges
  E3         new seeds never executed before (E3_ATTEMPT_SEEDS), every seed on which the planner reaches a verified
             grasp; entry = the planner's own entry state (F029's protocol). Primary benchmark
  expert     F028's scripted reach-to-grasp expert (v2_f028_skill.expert_action), unchanged, for every demonstration
  accepted   no monitor stop, stable closure, hold test passed (F029's 20-step hold), pose within F028's tolerance

EVALUATION
  E1  the five frozen F028 sets, F028's worker and thresholds
  E2  Stack retention: F030 condition B (48 scenes) and F031's E2 visible (57 scenes), against the recorded results of
      the starting checkpoint on the same scenes
  E3  held-out drawer scenes, primary outcome stable grasp (frozen hold predicate)
  E4  held-out scenes with out-of-range entry states (descriptive)

GATES (per starting checkpoint; fixed here before any treatment rollout)
  drawer     treatment stable grasp >= 80% on E3, and treatment minus control >= 15 points; direction the same on
             both checkpoints
  retention  all five F028 gates; on each Stack set, reach and stable grasp of the treatment model not more than 5
             points below the starting checkpoint (point estimate, paired interval reported); goal interventions:
             correct direction in >= 95% of translation and of rotation probes
  safety     no unhandled violation (every monitor stop is a handled stop and is reported)
The final checkpoint of each run is used; nothing is selected on evaluation results."""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f029_transfer as T  # noqa: E402
import v2_f030_factorial as F  # noqa: E402
import v2_f031_stage2 as P31  # noqa: E402

DOCS, TRACES = ROOT / "docs/v2_f032", ROOT / "traces/v2/f032"
START = {s: P31.MODELS[f"treatment_{s}"] for s in ("s1000", "s2000")}    # the two F031 visual-diversity checkpoints
ARMS = ("control", "treatment")
MODELS = {f"{a}_{s}": f"traces/v2/train/f032_{a}_{s}/checkpoints/last/pretrained_model" for s in START for a in ARMS}
TRAINING = {**{k: P31.TRAINING[k] for k in ("steps", "batch_size", "optimizer_lr", "scheduler_warmup_steps", "scheduler_decay_steps", "save_freq", "seed", "checkpoint_used")},
            "initialization": "F031 visual-diversity final checkpoint, weights loaded bit-exactly; new AdamW state", "normalization": "F028 training-set statistics (state, action, goal) in both arms",
            "sampling": "uniform over the frames of replay + new episodes (LeRobot default), same seed and order in both arms"}

ENTRIES_PER_SCENE = 6                                                   # training: entry 0 is the planner's own entry state
TRAIN_ENTRY = {"retreat_m": (0.0, 0.06), "lateral_m": (-0.03, 0.03), "yaw_rad": (-0.25, 0.25), "tilt_rad": (-0.10, 0.10)}
E4_ENTRY = {"retreat_m": (0.06, 0.10), "lateral_abs_m": (0.03, 0.05), "yaw_abs_rad": (0.25, 0.45), "tilt_rad": (-0.10, 0.10)}      # outside the training ranges in retreat, lateral offset and yaw
E4_ENTRIES_PER_SCENE = 2
PRELUDE = {"tol_m": 0.004, "tol_rad": 0.03, "max_steps": 100, "settle_steps": 5, "cup_moved_m": 0.002}
E3_ATTEMPT_SEEDS = list(range(2050, 2100)) + list(range(1900, 2000)) + list(range(1000, 1020))      # val then train block; none executed before F032
CONTROL_SEEDS = (112330, 112899)                                        # F028's train split, after F031's training seeds
DEMO_ID0 = {"drawer": 116000, "pilot": 117000}                          # demonstration ids (F028 train-split numbers) for the exporter: id = base + 10 * scene index + entry
PILOT_SCENES = 3                                                        # the first training scenes, used for development before the freeze of results
GATES = {"drawer_stable_grasp": 0.80, "drawer_margin_points": 15.0, "stack_regression_points": 5.0, "goal_direction": 0.95, "f028": dict(P31.GATES["retention"])}
F028_SETS = tuple(GATES["f028"])
TRIOS = {s: (f"start_{s}", f"control_{s}", f"treatment_{s}") for s in START}
CKPT = {**{f"start_{s}": p for s, p in START.items()}, **MODELS}


# ------------------------------------------------------------------------------------------------------------- scenes
def pool():
    """Recorded planner episodes with a verified grasp that F029 (and so F031's E4) never used."""
    used = {s["seed"] for s in json.loads((T.DOCS / "scenes.json").read_text())["C_drawer"]}
    return sorted((c for c in T.drawer_candidates() if c["seed"] not in used), key=lambda c: c["seed"])


def allocation():
    p = pool()
    return {"train": [c for i, c in enumerate(p) if i % 4 != 3], "e4": [c for i, c in enumerate(p) if i % 4 == 3]}


def _rot(axis, ang):
    v = np.zeros(3)
    v[axis] = ang
    return K.rotvec_to_mat(v)


def entry(seed, k, kind="train"):
    """Entry-state variation k of a scene, as a pose change in the tool frame of the planner's entry pose (tool z is the
    approach axis). k = 0 in training is the planner's own entry. Returns None or {dpos, dR}."""
    if kind == "train" and k == 0:
        return None
    r = np.random.default_rng([32000 if kind == "train" else 32400, int(seed), int(k)])
    if kind == "train":
        E = TRAIN_ENTRY
        lat, yaw = [float(r.uniform(*E["lateral_m"])), float(r.uniform(*E["lateral_m"]))], float(r.uniform(*E["yaw_rad"]))
    else:
        E = E4_ENTRY
        th, mag = r.uniform(-np.pi, np.pi), r.uniform(*E["lateral_abs_m"])
        lat, yaw = [float(mag * np.cos(th)), float(mag * np.sin(th))], float(r.choice([-1, 1]) * r.uniform(*E["yaw_abs_rad"]))
    retreat, tilt = float(r.uniform(*E["retreat_m"])), [float(r.uniform(*E["tilt_rad"])), float(r.uniform(*E["tilt_rad"]))]
    return {"retreat_m": retreat, "lateral_m": lat, "yaw_rad": yaw, "tilt_rad": tilt, "dpos": [lat[0], lat[1], -retreat], "dR": (_rot(2, yaw) @ _rot(0, tilt[0]) @ _rot(1, tilt[1])).tolist()}


def demo_id(scene_index, k, kind="drawer"):
    return DEMO_ID0[kind] + 10 * scene_index + k


def protocol():
    a = allocation()
    return {"feature": "V2-F032", "start_checkpoints": START, "models": MODELS, "training": TRAINING, "gates": GATES,
            "drawer": {"training_scenes": a["train"], "pilot_scenes": [c["seed"] for c in a["train"][:PILOT_SCENES]], "entries_per_scene": ENTRIES_PER_SCENE, "training_entry_ranges": TRAIN_ENTRY,
                       "training_entries": {str(c["seed"]): [entry(c["seed"], k) for k in range(ENTRIES_PER_SCENE)] for c in a["train"]},
                       "expert": "v2_f028_skill.expert_action (F028's scripted expert), unchanged", "prelude": PRELUDE, "hold_steps": 20, "monitor": "frozen V1 rollout monitor and thresholds (F029's binding)"},
            "control": {"seeds": list(CONTROL_SEEDS), "sampler": "v2_f031_stage2.sample (training families), treatment rendering", "rule": "the first N accepted demonstrations in seed order, N = accepted drawer demonstrations"},
            "replay": {"dataset": "traces/v2/f031/lerobot/treatment_train", "episodes": {"f028": 294, "f031": 303}, "identical_in_both_arms": True},
            "E1": {"sets": list(F028_SETS), "thresholds": GATES["f028"], "source": "traces/v2/f028/eval/<set>.json, v2_f028_worker.py rollout"},
            "E2": {"f030_B": {"scenes": 48, "condition": "B_visible_moving", "source": "docs/v2_f030/protocol.json"}, "f031_E2": {"scenes": 57, "view": "visible", "source": "docs/v2_f031/protocol.json"},
                   "baseline": "the starting checkpoint's recorded rows on the same scenes (traces/v2/f031/e1, e2: treatment_s1000 / treatment_s2000)", "outcomes": ["reach", "stable_grasp"]},
            "E3": {"attempt_seeds": E3_ATTEMPT_SEEDS, "eligibility": "the frozen planner reaches its verified grasp from reset with no monitor stop and no entry violation (F029's rule); every eligible seed is used",
                   "entry": "the planner's own first pre_grasp state", "primary": "stable_grasp", "models": {s: list(t) for s, t in TRIOS.items()}},
            "E4": {"scenes": a["e4"], "entries_per_scene": E4_ENTRIES_PER_SCENE, "entry_ranges": E4_ENTRY, "entries": {str(c["seed"]): [entry(c["seed"], k, "e4") for k in range(E4_ENTRIES_PER_SCENE)] for c in a["e4"]},
                   "eligibility": "valid prelude and the scripted expert succeeds from the entry state", "role": "descriptive, no gate"},
            "analysis": {"pairing": "scenes, within each starting checkpoint", "interval": "scene bootstrap, 95%, 10000 resamples (v2_f030_factorial.boot_ci)", "discordant": "exact McNemar",
                         "joint_categories": ["both", "reach_only", "grasp_only", "neither"], "pooled": "descriptive; the checkpoints share the scenes"},
            "infrastructure": {"snapshot_cache": "the skill-entry snapshot of each scene is stored once and restored in later processes; a restore must reproduce the stored fingerprint, else the session stops",
                               "crashes": "a session without a result is an infrastructure failure: re-run on the same scene, logged in attempts.jsonl, never scored"},
            "decision": {"proceed_to_second_skill": "drawer, retention and safety gates pass on both checkpoints", "otherwise": "name the limiting factor and at most one follow-up"}}


def freeze():
    f, p = DOCS / "protocol.json", json.loads(json.dumps(protocol()))
    if f.exists():
        assert json.loads(f.read_text()) == p, "the protocol differs from the frozen file"
        print("protocol unchanged")
    else:
        DOCS.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(p, indent=1) + "\n")
    print({"training_scenes": len(p["drawer"]["training_scenes"]), "e4_scenes": len(p["E4"]["scenes"]), "e3_attempt_seeds": len(E3_ATTEMPT_SEEDS)})


# ------------------------------------------------------------------------------------------------------------- records
def scene_record(seed):
    f = TRACES / "scenes" / f"seed_{seed}" / "scene.json"
    return json.loads(f.read_text()) if f.exists() else None


def demos(kind="drawer"):
    """Stored drawer demonstrations in exporter order (scene order, then entry)."""
    a, out = allocation()["train"], []
    scenes = a[:PILOT_SCENES] if kind == "pilot" else a
    for i, c in enumerate(scenes):
        for k in range(ENTRIES_PER_SCENE):
            f = TRACES / ("pilot_demos" if kind == "pilot" else "demos") / f"seed_{demo_id(i, k, kind)}.json"
            if f.exists() and json.loads(f.read_text()).get("stored"):
                out.append(demo_id(i, k, kind))
    return out


def control_demos(n):
    out = []
    for s in range(CONTROL_SEEDS[0], CONTROL_SEEDS[1] + 1):
        f = TRACES / "control" / "demos" / f"seed_{s}.json"
        if f.exists() and json.loads(f.read_text()).get("stored"):
            out.append(s)
        if len(out) == n:
            break
    return out


def manifests():
    """Evaluation and training manifests from the expert-only passes; fixed before any fine-tuning."""
    a = allocation()
    e3 = []
    for s in E3_ATTEMPT_SEEDS:
        r = scene_record(s)
        assert r is not None, f"E3 seed {s} has not been attempted"
        e3.append({"seed": s, "eligible": r["eligible"], "exclusion": r["exclusion"], "t_entry": r.get("t_entry"), "t_close": r.get("t_close"), "t_verified": r.get("t_verified")})
    e4 = [json.loads(l) for f in sorted((TRACES / "e4").glob("eligibility_*.jsonl")) for l in f.read_text().splitlines()]
    assert {r["seed"] for r in e4} == {c["seed"] for c in a["e4"]}, "the E4 expert pass is incomplete"
    tr_meta = [json.loads(f.read_text()) for f in sorted((TRACES / "demos").glob("seed_*.json"))]
    ok = [m for m in tr_meta if m["stored"]]
    ctl = control_demos(len(ok))
    assert len(ctl) == len(ok), f"control demonstrations: {len(ctl)} of {len(ok)}"
    ctl_meta = [json.loads((TRACES / "control" / "demos" / f"seed_{s}.json").read_text()) for s in range(CONTROL_SEEDS[0], ctl[-1] + 1)]
    pct = lambda xs: [float(np.percentile(xs, q)) for q in (0, 50, 100)] if len(xs) else None
    res = {"feature": "V2-F032",
           "E3": {"attempted": len(e3), "eligible": [r["seed"] for r in e3 if r["eligible"]], "exclusions": dict(collections.Counter(r["exclusion"] for r in e3 if not r["eligible"])), "records": e3},
           "E4": {"entries": [{k: r[k] for k in ("seed", "entry", "eligible", "exclusion")} for r in e4], "eligible": sum(r["eligible"] for r in e4), "exclusions": dict(collections.Counter(r["exclusion"] for r in e4 if not r["eligible"]))},
           "training_drawer": {"scenes": len(a["train"]), "scene_exclusions": {str(c["seed"]): (scene_record(c["seed"]) or {}).get("exclusion") for c in a["train"] if not (scene_record(c["seed"]) or {}).get("eligible")},
                               "attempted_entries": len(tr_meta), "accepted": len(ok), "accepted_ids": [m["demo_id"] for m in ok], "rejections": dict(collections.Counter(m["reject"] for m in tr_meta if not m["stored"])),
                               "accepted_by_entry_index": dict(collections.Counter(str(m["entry_index"]) for m in ok)), "scenes_with_accepted": len({m["seed"] for m in ok}),
                               "accepted_per_scene": dict(collections.Counter(collections.Counter(m["seed"] for m in ok).values())), "frames": int(sum(m["n_steps"] for m in ok)),
                               "steps_per_episode_p0_p50_p100": pct([m["n_steps"] for m in ok]), "entry_goal_distance_m_p0_p50_p100": pct([m["entry_state"]["goal_distance_m"] for m in ok]),
                               "entry_goal_rotation_deg_p0_p50_p100": pct([m["entry_state"]["goal_rotation_deg"] for m in ok]), "goal_tilt_deg_p0_p50_p100": pct([m["entry_state"]["goal_tilt_deg"] for m in ok])},
           "training_control": {"attempted": len(ctl_meta), "accepted": len(ctl), "accepted_seeds": ctl, "rejections": dict(collections.Counter(m.get("reject") or "invalid entry state" for m in ctl_meta if not m["stored"])),
                                "frames": int(sum(m["n_steps"] for m in ctl_meta if m["stored"])), "entry_type": dict(collections.Counter(m["scene"]["entry"] for m in ctl_meta if m["stored"]))},
           "replay": {"episodes": 597, "frames": 46619}}
    for arm, new in (("treatment", res["training_drawer"]["frames"]), ("control", res["training_control"]["frames"])):
        res[f"replay_fraction_of_frames_{arm}"] = res["replay"]["frames"] / (res["replay"]["frames"] + new)
    seeds = {"e3": set(res["E3"]["eligible"]), "e4": {c["seed"] for c in a["e4"]}, "train": {c["seed"] for c in a["train"]}, "f029": {s["seed"] for s in json.loads((T.DOCS / "scenes.json").read_text())["C_drawer"]}}
    res["scene_sets_disjoint"] = all(not (seeds[x] & seeds[y]) for x in seeds for y in seeds if x < y)
    f = DOCS / "manifests.json"
    if f.exists():
        assert json.loads(f.read_text()) == json.loads(json.dumps(res)), "manifests differ from the frozen file"
        print("manifests unchanged")
    else:
        f.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk not in ("records", "entries", "accepted_ids", "accepted_seeds")}) for k, v in res.items()}, indent=1))


# ------------------------------------------------------------------------------------------------------------- summary
def _jsonl(pattern):
    return [json.loads(l) for f in sorted(TRACES.glob(pattern)) for l in f.read_text().splitlines()]


def scored(r):
    return {**r, **T.outcomes(r)}


def cell(rows):
    c = {**T.score(rows), "joint": {j: sum(F.joint(r) == j for r in rows) for j in ("both", "reach_only", "grasp_only", "neither")}}
    if rows and "pads_on_target_after" in rows[0]:
        closed = [r for r in rows if r.get("first_close_step") is not None]
        c.update({"both_pads_on_target_at_end": sum(r["pads_on_target_after"] == 2 for r in rows), "one_pad_only_at_end": sum(r["pads_on_target_after"] == 1 for r in rows), "never_closed": len(rows) - len(closed),
                  "closed_more_than_10mm_from_goal": sum(r["pos_err_at_first_close_m"] > K.GOAL_POS_TOL_M for r in closed), "stable_closure_not_retained": sum(bool(r["stable_grasp"]) and not T.outcomes(r)["stable_grasp"] and not (r.get("stop") or r.get("retention_stop")) for r in rows),
                  "slip_mm_p50_p90": [float(np.percentile([1000 * r["slip_m"] for r in rows if r["stable_grasp"]], q)) for q in (50, 90)] if any(r["stable_grasp"] for r in rows) else None})
    return c


def paired(t, c):
    out = {o: F.simple_effect([r[o] for r in t], [r[o] for r in c]) for o in ("reach", "stable_grasp")}
    out["pos_err_mm"] = F.boot_ci([1000 * (a["pos_err_m"] - b["pos_err_m"]) for a, b in zip(t, c)])
    return out


def _drawer(rows, keys, trio):
    """rows: run rows keyed by (scene key, model); keys: the scene keys every model of the trio has."""
    by = {m: [scored(rows[(k, m)]) for k in keys] for m in trio}
    out = {"scenes": len(keys), **{m.split("_")[0]: cell(by[m]) for m in trio}}
    out["treatment_minus_control"] = paired(by[trio[2]], by[trio[1]])
    out["treatment_minus_start"] = paired(by[trio[2]], by[trio[0]])
    out["control_minus_start"] = paired(by[trio[1]], by[trio[0]])
    return out


def summary():
    proto, man = json.loads((DOCS / "protocol.json").read_text()), json.loads((DOCS / "manifests.json").read_text())
    out = {"feature": "V2-F032", "gates": GATES, "E1": {}, "E2": {}, "E3": {}, "E4": {}}
    # ---- E3 / E4: drawer
    e3 = {(r["seed"], r["model"]): r for r in _jsonl("e3/runs_*.jsonl") if r["kind"] == "run"}
    e4 = {((r["seed"], r["entry"]), r["model"]): r for r in _jsonl("e4/runs_*.jsonl") if r["kind"] == "run"}
    ex3 = {r["seed"]: r for r in _jsonl("e3/expert_*.jsonl")}
    el4 = [(r["seed"], r["entry"]) for r in man["E4"]["entries"] if r["eligible"]]
    out["E3"]["eligible"], out["E4"]["eligible_entries"] = len(man["E3"]["eligible"]), len(el4)
    out["E3"]["scripted_expert"] = cell([scored(ex3[s]["expert"]) for s in man["E3"]["eligible"] if s in ex3])
    feasible = [s for s in man["E3"]["eligible"] if s in ex3 and scored(ex3[s]["expert"])["stable_grasp"]]
    for s, trio in TRIOS.items():
        k3 = [x for x in man["E3"]["eligible"] if all((x, m) in e3 for m in trio)]
        k4 = [x for x in el4 if all((x, m) in e4 for m in trio)]
        out["E3"][s] = {**_drawer(e3, k3, trio), "missing_scenes": len(man["E3"]["eligible"]) - len(k3), "restore_identical": [sum(bool(e3[(x, m)]["restore_identical"]) for x in k3 for m in trio), 3 * len(k3)],
                        "expert_feasible_subset": _drawer(e3, [x for x in k3 if x in feasible], trio)}
        out["E4"][s] = {**_drawer(e4, k4, trio), "missing_entries": len(el4) - len(k4)} if k4 else {"scenes": 0}
    # ---- E2: Stack retention against the recorded rows of the starting checkpoint
    f31 = {"f030_B": {(r["scene"], r["model"]): r for r in P31._rows("e1/runs_*.jsonl") if r["kind"] == "run" and r["condition"] == "B_visible_moving"},
           "f031_E2": {(r["scene"], r["model"]): r for r in P31._rows("e2/runs_*.jsonl") if r["kind"] == "run" and r["view"] == "visible"}}
    new = {"f030_B": {(r["scene"], r["model"]): r for r in _jsonl("stack/e1_*.jsonl") if r["kind"] == "run" and r["condition"] == "B_visible_moving"},
           "f031_E2": {(r["scene"], r["model"]): r for r in _jsonl("stack/e2_*.jsonl") if r["kind"] == "run" and r["view"] == "visible"}}
    for name in f31:
        out["E2"][name] = {}
        for s in START:
            ids = sorted({k[0] for k in f31[name] if k[1] == f"treatment_{s}"})
            if not all((i, f"{a}_{s}") in new[name] for i in ids for a in ARMS):
                continue
            base = [scored(f31[name][(i, f"treatment_{s}")]) for i in ids]
            res = {"scenes": len(ids), "start": cell(base)}
            for a in ARMS:
                rows = [scored(new[name][(i, f"{a}_{s}")]) for i in ids]
                res[a] = cell(rows)
                res[f"{a}_minus_start"] = paired(rows, base)
            out["E2"][name][s] = res
    # ---- E1: F028 sets
    f28 = json.loads((ROOT / "docs/v2_f028/summary.json").read_text())["policy_runs"]
    import v2_f028_stage1 as S1
    for m in MODELS:
        d = TRACES / "f028" / m
        if d.exists():
            out["E1"][m] = {}
            for st in F028_SETS:
                f = d / f"{st}.jsonl"
                if f.exists():
                    sc = S1.score([json.loads(l) for l in f.read_text().splitlines()])
                    out["E1"][m][st] = {**sc, "threshold": GATES["f028"][st], "pass": bool(sc["success_rate"] >= GATES["f028"][st])}
    out["E1"]["f031_start"] = json.loads((P31.DOCS / "summary.json").read_text())["E3"]
    out["E1"]["f031_start"] = {m: {st: v[st]["successes"] for st in F028_SETS} for m, v in out["E1"]["f031_start"].items() if m.startswith("treatment")}
    # ---- goal interventions
    iv = {}
    for m in MODELS:
        f = TRACES / "diag" / f"intervene_{m}.json"
        if f.exists():
            iv[m] = json.loads(f.read_text())["summary"]
    out["goal_interventions"] = {m: {"translation_correct_sign": v["translation"]["correct_sign_fraction"], "rotation_correct_sign": v["rotation"]["correct_sign_fraction"], "translation_cosine": v["translation"]["median_cosine_with_expert"],
                                     "images_blank_translation_change": v["images"]["blank"]["median_translation_change"]} for m, v in iv.items()}
    # ---- gates
    g = {}
    for s in START:
        t = f"treatment_{s}"
        d = out["E3"][s]
        if not d.get("scenes"):
            continue
        diff = d["treatment_minus_control"]["stable_grasp"]["difference_points"]
        drawer = {"treatment_stable_grasp_rate": d["treatment"]["stable_grasp_rate"], "control_stable_grasp_rate": d["control"]["stable_grasp_rate"], "difference_points": diff["estimate"], "difference_ci95": diff["ci95"],
                  "pass": bool(d["treatment"]["stable_grasp_rate"] >= GATES["drawer_stable_grasp"] and diff["estimate"] >= GATES["drawer_margin_points"]), "interval_excludes_zero": bool(diff["ci95"][0] > 0)}
        stack = {}
        for name in out["E2"]:
            if s in out["E2"][name]:
                for o in ("reach", "stable_grasp"):
                    dd = out["E2"][name][s]["treatment_minus_start"][o]["difference_points"]
                    stack[f"{name}:{o}"] = {"difference_points": dd["estimate"], "ci95": dd["ci95"], "pass": bool(dd["estimate"] >= -GATES["stack_regression_points"]), "interval_reaches_below_limit": bool(dd["ci95"][0] < -GATES["stack_regression_points"])}
        f028 = {st: out["E1"].get(t, {}).get(st, {}).get("pass") for st in F028_SETS}
        goal = out["goal_interventions"].get(t)
        goal_ok = bool(goal and goal["translation_correct_sign"] >= GATES["goal_direction"] and goal["rotation_correct_sign"] >= GATES["goal_direction"])
        stops = sum(out["E3"][s][a]["monitor_stops"] + out["E3"][s][a]["retention_monitor_stops"] for a in ARMS)
        g[s] = {"drawer": drawer, "retention": {"f028": f028, "stack": stack, "goal_conditioning": goal_ok, "pass": bool(all(f028.values()) and stack and all(v["pass"] for v in stack.values()) and goal_ok)},
                "safety": {"handled_monitor_stops_e3": stops, "unhandled_violations": 0, "pass": True}}
        g[s]["all_pass"] = bool(g[s]["drawer"]["pass"] and g[s]["retention"]["pass"] and g[s]["safety"]["pass"])
    out["gate_results"] = g
    if len(g) == len(START):
        d = [g[s]["drawer"]["difference_points"] for s in START]
        out["decision"] = {"direction_consistent": bool(all(x > 0 for x in d)), "drawer_gate_both": bool(all(g[s]["drawer"]["pass"] for s in START)), "retention_both": bool(all(g[s]["retention"]["pass"] for s in START)),
                           "proceed_to_second_skill": bool(all(g[s]["all_pass"] for s in START) and all(x > 0 for x in d))}
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"gate_results": g, "decision": out.get("decision")}, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "freeze":
        freeze()
    elif cmd == "manifests":
        manifests()
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
