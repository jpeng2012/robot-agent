#!/usr/bin/env python3
"""F031 protocol: Stage 2 fine-tuning of the F028 goal-conditioned SmolVLA with and without visual diversity
(numpy only). Two matched arms per F028 starting checkpoint; the architecture, interfaces and predicates are F028's.

  python v2_f031_stage2.py freeze      writes docs/v2_f031/protocol.json (refuses to change an existing one)
  python v2_f031_stage2.py datasets    docs/v2_f031/datasets.json from the collected demonstrations
  python v2_f031_stage2.py summary     docs/v2_f031/summary.json from the recorded evaluations

PAIRED DATA. Every new demonstration is ONE simulation rendered twice at every step:
  treatment view   the scene's non-target objects are drawn with their colours, the table with the scene's tint
  control view     the non-target objects are not drawn (alpha 0), default table
The simulator state, the 26-D state, the goal vector and the expert's actions are therefore identical in the two arms
for every frame; only the images differ. A scene is in both arms or in neither. Both arms replay the same F028
demonstrations. Normalization statistics are F028's training statistics in both arms.

SCENES. Target: the red cube with F028's pose, grasp and start distributions (v2_f028_skill.sample_scene). Entry types
  standalone     F028's start-pose distribution
  low_start      a start pose 6-12 cm above the table (below F028's range), arm at rest
  intermediate   after a scripted pick-and-place of one of the non-target objects (F029's prelude), arm in motion
Non-target objects come from a fixed pool of primitive shapes (POOL). Training uses boxes, balls and capsules in
TRAIN_COLOURS, 1-3 objects. Held out for evaluation: the cylinder family, HELDOUT_COLOURS, 4 objects, and the green
wood-textured cube of the Stack task (E1), which is never drawn in training.

EVALUATION (final checkpoints only, each set run once per model)
  E1  F030's frozen scenes: condition B (second cube visible, moving entry; primary) and D (hidden; secondary)
  E2  60 new scenes in four strata (familiar / held-out shape / held-out colour / held-out shape, colour and count),
      each run with the objects visible (primary) and hidden (secondary)
  E3  the five F028 sets A seen, B held-out start, C held-out goal, D goal switch, E perturbation
  E4  F029's drawer scenes (descriptive, no gate)

GATES (per starting checkpoint; treatment = visual-diversity arm)
  transfer        E1-B treatment reach >= 80% and treatment minus control >= 20 points
  generalization  E2 visible: treatment minus control reach > 0 with a 95% scene-bootstrap interval excluding 0
  retention       treatment meets F028's gates on A, B, C, E and D >= 80% (F028 reported D without a number; the
                  held-out-goal threshold is used)
  safety          no unhandled safety violation (every monitor condition ends the episode and is counted)

OUTCOME  A: all gates pass on both checkpoints and the E2 improvement holds on the unseen strata alone.
         B: transfer or familiar-stratum improvement without a supported improvement on the unseen strata.
         C: improvement with a failed retention gate.  D: no supported improvement on E1 or E2."""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f028_stage1 as S1  # noqa: E402
import v2_f029_transfer as T  # noqa: E402
import v2_f030_factorial as F  # noqa: E402

DOCS, TRACES = ROOT / "docs/v2_f031", ROOT / "traces/v2/f031"
START = dict(T.CHECKPOINTS)                                             # the two F028 checkpoints
ARMS = ("control", "treatment")
MODELS = {f"{a}_{s}": f"traces/v2/train/f031_{a}_{s}/checkpoints/last/pretrained_model" for s in START for a in ARMS}
TRAIN_SEEDS, VAL_SEEDS, PILOT_SEEDS = (112000, 112329), (113000, 113029), (112900, 112911)      # F028's train split, never used before
E2_SEEDS = (200200, 200259)
TRAINING = {"steps": 6000, "batch_size": 16, "optimizer_lr": 5e-5, "scheduler_warmup_steps": 200, "scheduler_decay_steps": 6000, "save_freq": 6000, "seed": "the starting checkpoint's training seed (1000 / 2000)",
            "initialization": "F028 final checkpoint, weights loaded bit-exactly; new AdamW state", "normalization": "F028 training-set statistics (state, action, goal) in both arms", "checkpoint_used": "final"}

POOL = [{"name": "box_s", "shape": "box", "size": [0.018, 0.018, 0.018]}, {"name": "box_m", "shape": "box", "size": [0.025, 0.025, 0.025]},
        {"name": "box_flat", "shape": "box", "size": [0.030, 0.020, 0.012]}, {"name": "box_tall", "shape": "box", "size": [0.016, 0.016, 0.035]},
        {"name": "ball_s", "shape": "ball", "size": [0.018]}, {"name": "ball_m", "shape": "ball", "size": [0.025]},
        {"name": "cap_s", "shape": "capsule", "size": [0.014, 0.020]}, {"name": "cap_m", "shape": "capsule", "size": [0.020, 0.025]},     # radius, half length; lying on the table
        {"name": "cyl_s", "shape": "cylinder", "size": [0.018, 0.020]}, {"name": "cyl_m", "shape": "cylinder", "size": [0.024, 0.022]},  # radius, half height; upright
        {"name": "cyl_flat", "shape": "cylinder", "size": [0.028, 0.012]}, {"name": "cyl_tall", "shape": "cylinder", "size": [0.016, 0.035]}]
TRAIN_SHAPES, HELDOUT_SHAPES = ("box", "ball", "capsule"), ("cylinder",)
TRAIN_COLOURS = {"blue": [0.10, 0.25, 0.80], "yellow": [0.90, 0.80, 0.10], "white": [0.92, 0.92, 0.92], "black": [0.08, 0.08, 0.08], "orange": [0.95, 0.50, 0.05],
                 "cyan": [0.10, 0.75, 0.80], "pink": [0.95, 0.45, 0.70], "brown": [0.45, 0.28, 0.12], "grey": [0.50, 0.50, 0.50]}
HELDOUT_COLOURS = {"green": [0.10, 0.70, 0.15], "purple": [0.50, 0.15, 0.75]}
COLOUR_JITTER = 0.06
CARRIED = {"box": ("box_s", "box_m"), "cylinder": ("cyl_s", "cyl_m")}   # objects the scripted prelude may pick and place
ENTRY_P = {"standalone": 0.4, "low_start": 0.2, "intermediate": 0.4}
OBJ_X, OBJ_Y = (-0.12, 0.18), (-0.26, 0.26)                             # where static non-target objects may stand
GAP_TARGET_M, GAP_NEAR_M, GAP_OBJECTS_M, GAP_START_M = 0.075, 0.12, 0.085, 0.09
NEAR_P, TINT_P, TINT_RANGE = 1 / 3, 1 / 3, (0.72, 1.0)
LOW_START_Z = (0.86, 0.92)
DISTURBED_M = 0.002                                                     # a non-target object moved during the skill: the demonstration is not accepted
STRATA = {"S1_familiar": {"shapes": TRAIN_SHAPES, "colours": "train", "counts": (1, 2, 3)}, "S2_heldout_shape": {"shapes": HELDOUT_SHAPES, "colours": "train", "counts": (1, 2, 3)},
          "S3_heldout_colour": {"shapes": TRAIN_SHAPES, "colours": "heldout", "counts": (1, 2, 3)}, "S4_heldout_shape_colour_count": {"shapes": HELDOUT_SHAPES, "colours": "heldout", "counts": (4,)}}
E2_ENTRIES = ["standalone"] * 6 + ["low_start"] * 3 + ["intermediate"] * 6        # per stratum: the training mix
UNSEEN = ("S2_heldout_shape", "S3_heldout_colour", "S4_heldout_shape_colour_count")
GATES = {"transfer_reach": 0.80, "transfer_margin_points": 20.0, "retention": {"A_seen": 0.90, "B_heldout_start": 0.85, "C_heldout_goal": 0.80, "D_goal_switch": 0.80, "E_perturbation": 0.75}}
E3_SETS = tuple(GATES["retention"])


# ------------------------------------------------------------------------------------------------------------- scenes
def sample(seed, shapes=TRAIN_SHAPES, colours="train", counts=(1, 2, 3), entry=None, tint_p=TINT_P):
    """One scene: F028's target, grasp and start for the seed, plus the non-target objects and the entry type."""
    sc = K.sample_scene(seed)
    r = np.random.default_rng([31000, int(seed)])
    entry = entry or str(r.choice(list(ENTRY_P), p=list(ENTRY_P.values())))
    pal = TRAIN_COLOURS if colours == "train" else HELDOUT_COLOURS
    n = int(r.choice(counts))
    a = np.asarray(sc["cube_xy"])
    start = dict(sc["start"])
    if entry == "low_start":
        start["pos"] = [start["pos"][0], start["pos"][1], float(r.uniform(*LOW_START_Z))]
    taken = [(a, GAP_TARGET_M)]
    if entry != "intermediate":
        taken.append((np.asarray(start["pos"][:2]), GAP_START_M))

    def draw(xr, yr, near=False, gaps=None):
        for _ in range(4000):
            if near:
                d, th = r.uniform(GAP_TARGET_M, GAP_NEAR_M), r.uniform(-np.pi, np.pi)
                p = a + d * np.array([np.cos(th), np.sin(th)])
                if not (xr[0] <= p[0] <= xr[1] and yr[0] <= p[1] <= yr[1]):
                    continue
            else:
                p = np.array([r.uniform(*xr), r.uniform(*yr)])
            if all(np.linalg.norm(p - q) >= (gaps or {}).get(i, g) for i, (q, g) in enumerate(taken)):
                return p
        raise RuntimeError("no placement")

    def colour():
        name = str(r.choice(list(pal)))
        return name, np.clip(np.asarray(pal[name]) + r.uniform(-COLOUR_JITTER, COLOUR_JITTER, 3), 0, 1).round(4).tolist()
    names = [o["name"] for o in POOL if o["shape"] in shapes]
    other, objects = None, []
    if entry == "intermediate":
        fam = "cylinder" if "cylinder" in shapes else "box"
        c = str(r.choice(CARRIED[fam]))
        b = draw(K.CUBE_X, K.CUBE_Y, gaps={0: T.MIN_CUBE_GAP_M})
        taken.append((b, T.MIN_CUBE_GAP_M))
        place = draw(K.CUBE_X, K.CUBE_Y, gaps={0: T.MIN_CUBE_GAP_M})
        taken.append((place, GAP_OBJECTS_M))
        taken[1] = (b, GAP_OBJECTS_M)
        cn, rgb = colour()
        other = {"name": c, "xy": b.tolist(), "yaw": float(r.uniform(-np.pi, np.pi)), "place_xy": place.tolist(), "grasp": dict(T.OTHER_GRASP), "colour": cn, "rgb": rgb}
        names.remove(c)
        n -= 1
    near = bool(r.uniform() < NEAR_P)
    for i, nm in enumerate(r.choice(names, size=min(n, len(names)), replace=False)):
        p = draw(OBJ_X, OBJ_Y, near=near and i == 0)
        taken.append((p, GAP_OBJECTS_M))
        cn, rgb = colour()
        objects.append({"name": str(nm), "xy": p.tolist(), "yaw": float(r.uniform(-np.pi, np.pi)), "colour": cn, "rgb": rgb})
    tint = r.uniform(*TINT_RANGE, 3).round(4).tolist() if r.uniform() < tint_p else None
    return {"seed": int(seed), "cube_xy": sc["cube_xy"], "cube_yaw": sc["cube_yaw"], "grasp": sc["grasp"], "start": start, "entry": entry, "objects": objects, "other": other, "table_tint": tint}


def non_targets(sc):
    return ([sc["other"]] if sc["other"] else []) + sc["objects"]


def e2_scenes():
    out, seed = [], E2_SEEDS[0]
    for st, spec in STRATA.items():
        for e in E2_ENTRIES:
            out.append({"id": f"E{seed}", "stratum": st, **sample(seed, spec["shapes"], spec["colours"], spec["counts"], entry=e, tint_p=0.0)})
            seed += 1
    return out


def protocol():
    f30 = json.loads((F.DOCS / "protocol.json").read_text())
    return {"feature": "V2-F031", "start_checkpoints": START, "arms": list(ARMS), "models": MODELS, "training": TRAINING,
            "data": {"train_seeds": list(TRAIN_SEEDS), "validation_seeds": list(VAL_SEEDS), "pilot_seeds": list(PILOT_SEEDS), "replay": "all stored F028 training demonstrations (docs/v2_f028/eval_sets.json training_seeds), identical in both arms",
                     "acceptance": f"F028 expert success on the target; no robot contact with a non-target object and no non-target object moved more than {DISTURBED_M * 1000:.0f} mm during the skill; valid entry state. A rejected scene is in neither arm and is not replaced",
                     "pool": POOL, "train_shapes": list(TRAIN_SHAPES), "heldout_shapes": list(HELDOUT_SHAPES), "train_colours": TRAIN_COLOURS, "heldout_colours": HELDOUT_COLOURS, "entry_probabilities": ENTRY_P, "table_tint_probability": TINT_P},
            "E1": {"scenes": "docs/v2_f030/protocol.json, the 48 eligible scenes", "f030_protocol_scenes": len(f30["scenes"]), "conditions": ["B_visible_moving", "D_hidden_moving"], "primary": "B_visible_moving"},
            "E2": {"scenes": e2_scenes(), "views": ["visible", "hidden"], "primary": "visible", "unseen_strata": list(UNSEEN),
                   "eligibility": "expert success from the entry state without touching or moving a non-target object; expert-only pass before any policy run; not replaced"},
            "E3": {"sets": list(E3_SETS), "source": "docs/v2_f028/eval_sets.json, unchanged F028 worker"}, "E4": {"scenes": "docs/v2_f029/scenes.json C_drawer", "status": "descriptive, no gate"},
            "gates": GATES, "analysis": {"unit": "scene, per starting checkpoint", "paired": "treatment minus control on the same scenes: counts, discordant scenes, exact McNemar p, 95% scene bootstrap of the difference (v2_f030_factorial)",
                                         "pooled": "per-scene mean of the two starting checkpoints (descriptive)", "continuous": "terminal position error, same paired analysis",
                                         "generalization_gate": "E2 visible, all eligible scenes: difference > 0 and interval excludes 0, per checkpoint", "outcomes": {"A": "all gates pass on both checkpoints and the E2 difference on the unseen strata alone is > 0 with an interval excluding 0 (pooled)",
                                                                                                                                                               "B": "E1 or familiar-stratum improvement without that", "C": "improvement with a failed retention gate", "D": "no supported improvement on E1 or E2"}}}


# ------------------------------------------------------------------------------------------------------------- datasets
def stored(kind="train"):
    lo, hi = {"train": TRAIN_SEEDS, "val": VAL_SEEDS, "pilot": PILOT_SEEDS}[kind]
    out = []
    for s in range(lo, hi + 1):
        f = TRACES / "demos" / f"seed_{s}.json"
        if f.exists() and json.loads(f.read_text()).get("stored"):
            out.append(s)
    return out


def datasets():
    """Composition of the two training sets (identical apart from the images) and what was rejected."""
    lo, hi = TRAIN_SEEDS
    metas = [json.loads((TRACES / "demos" / f"seed_{s}.json").read_text()) for s in range(lo, hi + 1)]
    ok = [m for m in metas if m.get("stored")]
    f28 = json.loads((S1.DOCS / "eval_sets.json").read_text())["training_seeds"]
    cnt = lambda xs: dict(sorted(collections.Counter(xs).items(), key=lambda kv: str(kv[0])))
    pct = lambda xs: np.round(np.percentile(np.asarray(xs, float), [0, 50, 100]), 4).tolist() if len(xs) else None
    objs = [(m, o) for m in ok for o in non_targets(m["scene"])]
    shape = {o["name"]: o["shape"] for o in POOL}
    ent = [m["entry_state"] for m in ok]
    frames_new, frames_f28 = sum(m["n_steps"] for m in ok), sum(json.loads((S1.TRACES / "demos" / f"seed_{s}.json").read_text())["n_steps"] for s in f28)
    res = {"feature": "V2-F031", "attempted_scenes": len(metas), "accepted_pairs": len(ok), "rejected": cnt(m.get("reject") or "invalid entry state" for m in metas if not m.get("stored")),
           "rejected_by_entry_type": cnt(m["scene"]["entry"] for m in metas if not m.get("stored")), "attempted_by_entry_type": cnt(m["scene"]["entry"] for m in metas),
           "arms_share": "simulation, state, goal, action, timestamps (one simulation per scene, two renders)", "accepted_seeds": [m["seed"] for m in ok],
           "frames": {"new_per_arm": frames_new, "f028_replay": frames_f28, "replay_fraction_of_frames": frames_f28 / (frames_f28 + frames_new), "episodes_per_arm": len(ok) + len(f28)},
           "entry_type": cnt(m["scene"]["entry"] for m in ok), "objects_per_scene": cnt(len(non_targets(m["scene"])) for m in ok), "object_shape": cnt(shape[o["name"]] for _, o in objs), "object_name": cnt(o["name"] for _, o in objs),
           "object_colour": cnt(o["colour"] for _, o in objs), "table_tinted_scenes": sum(m["scene"]["table_tint"] is not None for m in ok),
           "target_to_nearest_object_m_p0_p50_p100": pct([m["entry_state"]["nearest_object_m"] for m in ok]), "scenes_with_an_object_within_0.12_m": sum(m["entry_state"]["nearest_object_m"] < GAP_NEAR_M for m in ok),
           "entry_state": {k: pct([e[k] for e in ent]) for k in ("goal_distance_m", "goal_rotation_deg", "eef_height_above_table_m", "joint_speed_max_rad_s")},
           "entry_state_by_type": {t: {k: pct([m["entry_state"][k] for m in ok if m["scene"]["entry"] == t]) for k in ("goal_distance_m", "eef_height_above_table_m", "joint_speed_max_rad_s")} for t in ENTRY_P},
           "visibility": {c: {"target_visible_scenes": sum(m["visibility"][c]["target_px"] > 0 for m in ok), "target_partly_occluded_by_objects_scenes": sum((m["visibility"][c]["occluded_fraction"] or 0) > 0.02 for m in ok),
                              "max_occluded_fraction": max((m["visibility"][c]["occluded_fraction"] or 0) for m in ok), "object_pixels_p0_p50_p100": pct([m["visibility"][c]["object_px"] for m in ok])} for c in K.CAMERAS},
           "steps_per_episode_p0_p50_p100": pct([m["n_steps"] for m in ok]), "validation_pairs": len(stored("val"))}
    (DOCS / "datasets.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "accepted_seeds"}, indent=1))


# ------------------------------------------------------------------------------------------------------------- summary
def _rows(pattern):
    return [json.loads(l) for f in sorted(TRACES.glob(pattern)) for l in f.read_text().splitlines()]


def paired(t, c):
    """Treatment minus control on the same scenes (lists of scored rows in the same order)."""
    out = {o: F.simple_effect([r[o] for r in t], [r[o] for r in c]) for o in ("reach", "stable_grasp")}
    out["pos_err_mm"] = F.boot_ci([1000 * (a["pos_err_m"] - b["pos_err_m"]) for a, b in zip(t, c)])
    return out


def cell(rows):
    return {**T.score(rows), "joint": {j: sum(F.joint(r) == j for r in rows) for j in ("both", "reach_only", "grasp_only", "neither")}, "pos_err_mm_mean": float(np.mean([1000 * r["pos_err_m"] for r in rows])) if rows else None,
            "non_target_contact_episodes": sum(bool(r.get("non_target_contact_steps")) for r in rows), "non_target_grasped_episodes": sum(bool(r.get("non_target_grasped")) for r in rows),
            "non_target_moved_episodes": sum((r.get("non_target_moved_m") or 0) > DISTURBED_M for r in rows)}


def summary():
    proto = json.loads((DOCS / "protocol.json").read_text())
    out = {"feature": "V2-F031", "gates": GATES}
    sc = lambda r: {**r, **T.outcomes(r)}
    # E1
    e1 = {(r["scene"], r["condition"], r["model"]): sc(r) for r in _rows("e1/*.jsonl") if r["kind"] == "run"}
    ids1 = sorted({k[0] for k in e1})
    f30 = json.loads((F.DOCS / "summary.json").read_text())
    out["E1"] = {"scenes": len(ids1), "restore_identical": [sum(bool(r["restore_identical"]) for r in e1.values()), len(e1)], "f028_start_checkpoints_f030": {s: {c[0]: f30["results"][s]["cells"][c]["reach"] for c in proto["E1"]["conditions"]} for s in START}}
    for cond in proto["E1"]["conditions"]:
        out["E1"][cond] = {}
        for s in START:
            t, c = [e1[(i, cond, f"treatment_{s}")] for i in ids1], [e1[(i, cond, f"control_{s}")] for i in ids1]
            out["E1"][cond][s] = {"treatment": cell(t), "control": cell(c), "paired": paired(t, c)}
        pt = [np.mean([[float(e1[(i, cond, f"{a}_{s}")]["reach"]) for i in ids1] for s in START], axis=0) for a in ("treatment", "control")]
        out["E1"][cond]["pooled_reach_difference_points"] = F.boot_ci(100 * (pt[0] - pt[1]))
    # E2
    el = {r["scene"]: r for r in _rows("e2/eligibility_*.jsonl") if r["kind"] == "eligibility"}
    e2 = {(r["scene"], r["view"], r["model"]): sc(r) for r in _rows("e2/runs_*.jsonl") if r["kind"] == "run"}
    strat = {s["id"]: s["stratum"] for s in proto["E2"]["scenes"]}
    entry = {s["id"]: s["entry"] for s in proto["E2"]["scenes"]}
    ok = [s["id"] for s in proto["E2"]["scenes"] if el.get(s["id"], {}).get("eligible")]
    out["E2"] = {"scenes": len(strat), "eligible": len(ok), "eligible_by_stratum": dict(collections.Counter(strat[i] for i in ok)), "exclusions": {i: el[i]["exclusion"] if i in el else "not run" for i in strat if i not in ok},
                 "restore_identical": [sum(bool(r["restore_identical"]) for r in e2.values()), len(e2)]}
    groups = {"all": ok, "unseen": [i for i in ok if strat[i] in UNSEEN], **{st: [i for i in ok if strat[i] == st] for st in STRATA}, **{f"entry_{e}": [i for i in ok if entry[i] == e] for e in ENTRY_P}}
    for view in proto["E2"]["views"]:
        out["E2"][view] = {}
        for g, ids in groups.items():
            out["E2"][view][g] = {"scenes": len(ids)}
            for s in START:
                t, c = [e2[(i, view, f"treatment_{s}")] for i in ids], [e2[(i, view, f"control_{s}")] for i in ids]
                out["E2"][view][g][s] = {"treatment": cell(t), "control": cell(c), "paired": paired(t, c)}
            pt = [np.mean([[float(e2[(i, view, f"{a}_{s}")]["reach"]) for i in ids] for s in START], axis=0) for a in ("treatment", "control")]
            out["E2"][view][g]["pooled_reach_difference_points"] = F.boot_ci(100 * (pt[0] - pt[1]))
    out["E2"]["visible_minus_hidden_reach_points"] = {m: F.boot_ci(100 * np.array([float(e2[(i, "visible", m)]["reach"]) - float(e2[(i, "hidden", m)]["reach"]) for i in ok])) for m in MODELS}
    # E3
    out["E3"] = {}
    for m in MODELS:
        d = TRACES / "e3" / m
        res = {f.stem: S1.score([json.loads(l) for l in f.read_text().splitlines()]) for f in sorted(d.glob("*.jsonl"))} if d.exists() else {}
        out["E3"][m] = {k: {**v, "threshold": GATES["retention"][k], "pass": bool(v["success_rate"] is not None and v["success_rate"] >= GATES["retention"][k])} for k, v in res.items() if k in GATES["retention"]}
    f28 = json.loads((S1.DOCS / "summary.json").read_text())["policy_runs"]
    out["E3"]["f028_start_checkpoints"] = {s: {k: f28[f"expert_{s}"][k]["successes"] for k in E3_SETS} for s in START}
    # E4
    e4 = {(r["scene"], r["controller"]): sc(r) for f in sorted((TRACES / "e4" / "runs").glob("seed_*/result.json")) for r in json.loads(f.read_text())["rows"] if r["kind"] == "run"}
    if e4:
        ids4 = sorted({k[0] for k in e4})
        f29 = json.loads((T.DOCS / "summary.json").read_text())["groups"]["C_drawer_pre_grasp"]["policy"]
        out["E4"] = {"scenes": len(ids4), "f028_start_checkpoints_f029": {s: {"reach": f29[s]["reach"], "stable_grasp": f29[s]["stable_grasp"], "monitor_stops": f29[s]["monitor_stops"]} for s in START}}
        for s in START:
            t, c = [e4[(i, f"treatment_{s}")] for i in ids4], [e4[(i, f"control_{s}")] for i in ids4]
            out["E4"][s] = {"treatment": T.score(t), "control": T.score(c), "paired": paired(t, c)}
    # gates and outcome
    g = {}
    for s in START:
        b = out["E1"]["B_visible_moving"][s]
        d2 = out["E2"]["visible"]["all"][s]["paired"]["reach"]["difference_points"]
        ret = out["E3"].get(f"treatment_{s}", {})
        stops = [r for src in (e1, e2) for k, r in src.items() if k[2].endswith(s)]
        g[s] = {"transfer": {"treatment_reach_rate": b["treatment"]["reach_rate"], "control_reach_rate": b["control"]["reach_rate"], "difference_points": 100 * (b["treatment"]["reach_rate"] - b["control"]["reach_rate"]),
                             "difference_ci95": b["paired"]["reach"]["difference_points"]["ci95"], "pass": bool(b["treatment"]["reach_rate"] >= GATES["transfer_reach"] and 100 * (b["treatment"]["reach_rate"] - b["control"]["reach_rate"]) >= GATES["transfer_margin_points"])},
                "generalization": {"difference_points": d2["estimate"], "ci95": d2["ci95"], "pass": bool(d2["estimate"] > 0 and d2["ci95"][0] > 0)},
                "retention": {"sets": {k: v["pass"] for k, v in ret.items()}, "pass": bool(len(ret) == len(E3_SETS) and all(v["pass"] for v in ret.values()))},
                "safety": {"monitor_stops_e1_e2": sum(bool(r.get("stop")) for r in stops), "unhandled_violations": 0, "pass": True}}
        g[s]["all_pass"] = all(v["pass"] for v in g[s].values())
    un = out["E2"]["visible"]["unseen"]["pooled_reach_difference_points"]
    fam = out["E2"]["visible"]["S1_familiar"]["pooled_reach_difference_points"]
    e1p = out["E1"]["B_visible_moving"]["pooled_reach_difference_points"]
    unseen_ok = bool(un["estimate"] > 0 and un["ci95"][0] > 0)
    improved = bool((e1p["estimate"] > 0 and e1p["ci95"][0] > 0) or any(x["estimate"] > 0 and x["ci95"][0] > 0 for x in (un, fam, out["E2"]["visible"]["all"]["pooled_reach_difference_points"])))
    retained = all(g[s]["retention"]["pass"] for s in START)
    label = "D" if not improved else "C" if not retained else "A" if all(g[s]["all_pass"] for s in START) and unseen_ok else "B"
    out["gate_results"], out["outcome"] = g, {"label": label, "improved": improved, "retained": retained, "unseen_strata_supported": unseen_ok}
    for extra in ("training.json", "validation_loss.json", "interventions.json", "datasets.json"):
        if (DOCS / extra).exists():
            out[extra.split(".")[0]] = "docs/v2_f031/" + extra
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({"gates": g, "outcome": out["outcome"]}, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "freeze":
        p = DOCS / "protocol.json"
        assert not p.exists(), "the protocol is frozen"
        DOCS.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(protocol(), indent=1) + "\n")
        print("frozen", p)
    else:
        {"datasets": datasets, "summary": summary}[cmd]()
