#!/usr/bin/env python3
"""SCALE001-M3-P2 declaration: freezes the detect_object_rgbd contract, the data plan (seeds, strata, partitions,
scenario kinds, recording), the scorer definitions, the development / confirmation gate with denominators and sample-
adequacy rules, the acquisition-only candidate-selection rule and the resource limits BEFORE any P2 evaluation data
exist and before any detector is written (the pilot run `pilot1` on seeds 9814, 9831 and place_empty_cup /
stack_bowls_two 9800 is feasibility only and excluded from every partition).

  python3 scale001_p2_declare.py      -> docs/scale001/p2/frozen_p2.json, docs/scale001/p2/plans/<partition>_<dist>.json

Seed assignment. P2 uses the unused 9800-9999 range (no SCALE001 record uses 98xx/99xx; D1's reserved fresh-dev seeds
9550-9579 stay unused). Within a task, seeds are ranked by sha256('scale001-p2|scene|<task>|<seed>'). hanging_mug
scenes carry an appearance stratum from the SEED PROBE (evaluation-only mug model id recorded at scene setup, before any
detector exists): dark = models {0, 1}, dim = {2, 6, 8}, bright = {3, 4, 5, 7, 9} (median head-camera V of mug pixels
48 / 55 for 0 / 1; 81-126 dim; 211-230 bright; measured on acquisition / D1 / pilot frames only). Partitions are filled
in the order acquisition_supplement, dev, confirmation; each slot takes the next unused seed in rank order (from the
slot's stratum when it names one). No provider output is ever used to choose, drop or re-assign a scene."""
import hashlib
import json
from pathlib import Path

R = Path(__file__).resolve().parent
D = R / "docs/scale001/p2"
EXT = Path("/home/user/workspace/robot_policy/external/scale001/out/p2")
POOL = range(9800, 10000)
PILOT = {"hanging_mug": [9814, 9831], "place_empty_cup": [9800], "stack_bowls_two": [9800]}
STRATA = {"dark": [0, 1], "dim": [2, 6, 8], "bright": [3, 4, 5, 7, 9]}
AIR = [[0.0, 0.10, -0.05], [0.06, -0.10, 0.0]]
KIND = {   # D1 scenario kinds (unchanged parameters) + the task expert
    "expert": {"kind": "expert", "dwell_kf": 2},
    "C_tipped_air": {"kind": "place_tipped", "arm": "left", "lift": 0.10, "transport": [0.08, -0.04], "tilt_deg": 75, "tilt_axis": [1, 0, 0], "lower": 0.06, "air_moves": AIR, "air_n": 1, "dwell_kf": 3},
    "C_drop": {"kind": "grasp_drop", "arm": "left", "lift": 0.15, "transport": [0.10, -0.05], "dwell_kf": 4},
    "C_carry": {"kind": "grasp_transport_hold", "arm": "left", "lift": 0.08, "transport": [0.10, -0.05], "hold_kf": 3, "dwell_kf": 2},
    "C_air_after_release": {"kind": "release_then_air_grasps", "arm": "left", "lift": 0.08, "transport": [0.10, -0.05], "air_moves": AIR, "air_n": 2, "dwell_kf": 2},
    "C_occlude": {"kind": "occlude_reappear", "arm": "left", "offsets": [], "toward_camera": [[0.09, 0.04], [0.10, 0.05], [0.12, 0.06]], "hold_kf": 4, "dwell_kf": 2},
}
# (task, scenario, stratum or None, n) per partition and distribution
LAYOUT = {
    "acquisition_supplement": {
        "natural": [("hanging_mug", "expert", "dark", 1), ("place_empty_cup", "expert", None, 1), ("stack_bowls_two", "expert", None, 1)],
        "challenge": [("hanging_mug", "C_tipped_air", "dark", 2), ("hanging_mug", "C_drop", "dark", 1), ("hanging_mug", "C_carry", "dark", 1), ("hanging_mug", "C_air_after_release", "dark", 1)]},
    "dev": {
        "natural": [("hanging_mug", "expert", None, 8), ("stack_blocks_three", "expert", None, 2), ("turn_switch", "expert", None, 2), ("place_empty_cup", "expert", None, 1), ("stack_bowls_two", "expert", None, 1)],
        "challenge": [("hanging_mug", "C_tipped_air", "dark", 2), ("hanging_mug", "C_tipped_air", None, 2), ("hanging_mug", "C_drop", "dark", 1), ("hanging_mug", "C_drop", None, 1),
                      ("hanging_mug", "C_carry", "dark", 1), ("hanging_mug", "C_occlude", None, 1)]},
}
LAYOUT["confirmation"] = LAYOUT["dev"]
RECORDING = {"natural": {"cadence_physics_steps": 500, "max_keyframes": 20}, "natural_mugfree": {"cadence_physics_steps": 500, "max_keyframes": 10},
             "challenge": {"cadence_physics_steps": 300, "max_keyframes": 20}}
RESERVE = {"max_scenes_per_partition": 3, "rule": "if, after collection and BEFORE any provider is run on the partition, a gated subgroup fails the adequacy rule on labels alone, the next unused seeds of the same (task, scenario, stratum) slot are collected in rank order, at most 3 scenes per partition and only within the disk and GPU limits"}


def rank(task, seeds):
    return sorted(seeds, key=lambda s: hashlib.sha256(f"scale001-p2|scene|{task}|{s}".encode()).hexdigest())


def stratum(mid):
    return next(k for k, v in STRATA.items() if mid in v)


def assign(model_of):
    used = {t: set(v) for t, v in PILOT.items()}
    plans = {}
    for part in ("acquisition_supplement", "dev", "confirmation"):
        for dist in ("natural", "challenge"):
            eps = []
            for task, scen, strat, n in LAYOUT[part][dist]:
                for _ in range(n):
                    cand = [s for s in rank(task, POOL) if s not in used.setdefault(task, set()) and (strat is None or stratum(model_of[s]) == strat)]
                    s = cand[0]
                    used[task].add(s)
                    ep = {"task": task, "seed": s, "scenario": scen, **KIND[scen], "partition": f"p2_{part}", "distribution": dist, "slot_stratum": strat}
                    if task == "hanging_mug":
                        ep["stratum_eval_only"] = stratum(model_of[s])
                    eps.append(ep)
            plans[(part, dist)] = eps
    return plans


def main():
    model_of = {}
    for f in ("probe_hm_a", "probe_hm_b"):
        for l in open(EXT / f / "probe.jsonl"):
            r = json.loads(l)
            if "mug_model_id" in r and r.get("mug_model_id") is not None:
                model_of[r["seed"]] = r["mug_model_id"]
    assert sorted(model_of) == list(POOL), "seed probe incomplete"
    plans = assign(model_of)
    (D / "plans").mkdir(parents=True, exist_ok=True)
    files = {}
    for (part, dist), eps in plans.items():
        for sub, sel in (("", lambda e: True),) if dist == "challenge" else (("", lambda e: e["task"] == "hanging_mug"), ("_mugfree", lambda e: e["task"] != "hanging_mug")):
            chosen = [e for e in eps if sel(e)]
            if not chosen:
                continue
            rec = RECORDING[dist + sub]
            name = f"{part}_{dist}{sub}"
            p = {"purpose": f"SCALE001-M3-P2 {part} / {dist}{sub} (frozen by scale001_p2_declare.py)", **rec, "episodes": chosen}
            (D / "plans" / f"{name}.json").write_text(json.dumps(p, indent=1))
            files[name] = {"episodes": len(chosen), **rec}
    frozen = {
        "declared": "SCALE001-M3-P2, before any P2 evaluation data and before any detector; pilot1 excluded",
        "capability": {
            "family": "detect_object_rgbd", "interface": "detect_object_rgbd/1",
            "class": "ObjectDetector with CAPABILITIES = {'interface': 'detect_object_rgbd/1', 'objects': [...], 'outputs': ['bbox'] or ['bbox', 'mask'], 'confidence': bool, 'modalities': [...]} and detect(observation, query) -> dict",
            "observation": {"camera": "name of the camera (head_camera in every P2 evaluation)", "rgb": "240x320x3 uint8", "depth": "240x320 float32 metres (optical-axis depth, 0 = no measurement) or None (rgb condition)",
                            "K": "3x3 OpenCV intrinsics", "E": "3x4 OpenCV world->camera [R|t] (legitimate camera calibration; world z up, metres)"},
            "query": {"description": "object name, 'mug' in P2"},
            "output": {"status": "detected | not_found | uncertain (not_found and uncertain are abstentions)", "bbox": "[x0, y0, x1, y1] inclusive pixel coordinates; required when detected",
                       "mask": "optional 240x320 boolean array (required if CAPABILITIES outputs include 'mask')", "confidence": "optional float in [0, 1]", "note": "optional string"},
            "stateless": "the runner executes the provider module afresh for EVERY item (new globals, new instance): no previous outputs, positions or observations are available; a determinism check re-runs a frozen sample in reverse order",
            "forbidden_inputs": "previous detections, historical positions, future frames, proprioception, attachment hypotheses, any ground truth (identity, masks, poses, model ids), simulator state",
            "applicability_if_validated": "query 'mug' (RoboTwin 039_mug models 0-9), fixed head camera of the RoboTwin aloha-agilex embodiment at 320x240, tabletop scenes of the declared tasks; no general-purpose detection claim",
        },
        "data": {
            "unit": "one head-camera image (item); items of one scene are correlated observations, never independent samples",
            "seed_rule": __doc__.split("Seed assignment.")[1].strip(),
            "strata": STRATA, "pilot_excluded": PILOT, "scenario_kinds": KIND, "layout": {p: {d: [list(x) for x in v] for d, v in L.items()} for p, L in LAYOUT.items()},
            "recording": RECORDING, "plans": files, "reserve": RESERVE,
            "natural_distribution": "scripted task experts (RoboTwin play_once) at rank-ordered seeds, mug appearance at its natural rate; NOT pi0.5 rollouts (declared limitation); mug-free natural scenes: stack_blocks_three, turn_switch (gated absent rejection), place_empty_cup (cup without handle) and stack_bowls_two (bowls) as geometrically plausible distractors (reported; their wrong detections count in the confident-wrong criterion)",
            "challenge_distribution": "D1 controlled-transition kinds (tipped release + air grasp, drop, carry, occlusion) with dark mugs over-represented by the slot strata; reported separately; an ENRICHED distribution, not a natural rate",
            "acquisition_pool": {"p1": "out/p1/views/acquisition (P1 acquisition partition: acquisition_r2 + absent_stack_blocks_three + absent_turn_switch), head camera",
                                 "d1": "out/p1d1/views/d1_acquisition (D1 acquisition partition incl. its stack_blocks_three scene), head camera",
                                 "p2": "out/p2/acq_* collections (acquisition_supplement partition)"},
            "never_used": "P1 dev_validation and internal_confirmation, D1 diagnostic (not agent-visible; not used for P2 selection or gates), M3 confirmation pool, held-out 8000-8029, D1 reserved fresh-dev seeds 9550-9579",
        },
        "scoring": {
            "visibility": "the frozen P1 rule (scale001_p1_scorer.visibility, rho0 0.389, VIS_PX 150, VIS_FRAC 0.6, PART_PX 20) applied to the head camera alone: visible / partial / unobservable / absent (no mug in the scene)",
            "truth_mask": "head-camera simulator segmentation == mug entity (P2: labels/seg_*; P1 / D1: the existing packed mug masks); never a runtime input",
            "predicted_region": "the mask if returned (mask contract), else the bbox (box contract)",
            "correct": "status detected AND IoU(predicted region, truth) >= 0.5 (mask contract: mask IoU; box contract: box IoU with the truth mask's bounding box)",
            "wrong_object": "status detected AND fewer than 50% of the predicted region's pixels lie on the mug (dilated 2 px); category = majority segmentation category of its off-mug pixels (robot, rack, table, object, scene; 'non_mug' where only the mug mask exists, P1 / D1)",
            "imprecise": "status detected, on the mug (>= 50% on mug) but IoU < 0.5",
            "multiple_regions": "only the single returned detection is scored; extra fields are ignored",
            "subgroups": {"dark": "stratum dark (mug model 0 or 1)", "tipped": "|mug axis z| < 0.5 (D1 rule)", "carried": "D1 event-rule phase 'attached' (measured opening + TCP distance + lift)",
                          "partial": "visibility class partial", "appearance": "dark / dim / bright", "distractor scenes": "place_empty_cup, stack_bowls_two"},
            "latency": "host wall clock of the item's sandbox cell (loading the image + executing the module + detect), CPU",
            "calibration": "detections binned by confidence (0-0.5, 0.5-0.8, 0.8-0.95, 0.95-1): fraction correct per bin; expected calibration error reported, not gated",
        },
        "gate": {
            "applies_to": "dev partition (natural + challenge pooled) once; confirmation only if dev passes; each criterion with its denominator",
            "criteria": {
                "visible_recall": {"op": ">=", "value": 0.90, "num": "correct", "den": "visible items"},
                "absent_rejection": {"op": ">=", "value": 0.95, "num": "non-detected", "den": "items of stack_blocks_three and turn_switch scenes"},
                "correct_instance_localization": {"op": ">=", "value": 0.90, "num": "correct", "den": "detected visible items"},
                "dark_recall": {"op": ">=", "value": 0.80, "num": "correct", "den": "visible items of dark-stratum scenes"},
                "tipped_recall": {"op": ">=", "value": 0.80, "num": "correct", "den": "visible items with a tipped mug"},
                "confident_wrong_rate": {"op": "<=", "value": 0.05, "num": "wrong_object detections", "den": "all detected outputs of the partition (incl. absent and distractor scenes)"},
                "median_region_iou": {"op": ">=", "value": 0.60, "num": "median IoU (mask contract if masks are declared, else box)", "den": "detected visible items"},
                "latency_p95_s": {"op": "<=", "value": 0.10, "num": "95th percentile item latency", "den": "all items"},
                "runner_error_rate": {"op": "<=", "value": 0.02, "num": "runner errors", "den": "all items"},
                "privileged_violations": {"op": "==", "value": 0},
                "stateless_determinism": {"op": "==", "value": True, "num": "identical status and bbox when 24 frozen items are re-run in reverse order"},
            },
            "adequacy": {"visible_recall": {"scenes": 10, "items": 150}, "correct_instance_localization": {"scenes": 10, "items": 100}, "dark_recall": {"scenes": 3, "items": 30},
                         "tipped_recall": {"scenes": 3, "items": 20}, "absent_rejection": {"scenes": 3, "items": 30}, "median_region_iou": {"scenes": 10, "items": 100}},
            "outcome": "PASS only if every criterion is adequately sampled and met; an inadequately sampled criterion is 'insufficiently evaluated' and the outcome is NOT ESTABLISHED (never pass); thresholds and denominators are never changed after a candidate result is seen",
            "separate_from": "the frozen localize_object gate; a detector pass is not a localization pass",
            "reported_not_gated": ["natural vs challenge split", "partial-visibility recall", "carried recall", "dim / bright recall", "wrong-object categories (robot, rack, ...)", "distractor-scene false detections", "scene-level failure frequency (scenes with visible recall < 0.5)", "calibration", "depth_edges / depth_noise / depth_holes / rgb robustness", "memory"],
        },
        "selection": {
            "data": "acquisition pool only (P1 + D1 acquisition head-camera items + P2 acquisition_supplement)",
            "eligible": "statically valid, runner_error_rate <= 0.02, latency_p95_s <= 0.10, 0 privileged violations",
            "score": "D = max over the gate criteria visible_recall, absent_rejection, correct_instance_localization, dark_recall, tipped_recall, median_region_iou (shortfall (thr - v) / thr, 0 if met) and confident_wrong_rate (excess (v - thr) / (1 - thr)); lower is better",
            "tie": "within 0.01 in D: higher visible_recall, then lower confident_wrong_rate, then the later version",
            "rule": "the version with the lowest D among the agent's saved versions that were scored by the harness after the session (every saved version is scored once on the acquisition pool, rgbd); the agent's own score calls do not decide selection",
        },
        "session": {"max_cost_usd": 3.0, "max_turns": 60, "max_score_calls": 12, "max_sessions": 1, "reserve_usd": 5.0, "min_verified_balance_usd": 8.0,
                    "no": ["second session", "paid repair", "automatic resumption after December 10"]},
        "resources": {"gpu_cap_h": 2.0, "gpu_ledger": "external/scale001/out/p2/gpu_wall_ledger.jsonl (probes and pilot included)",
                      "disk": "SCALE001 footprint (du -sb external/scale001 + 17.1 GB image) <= 40 decimal GB with a 0.1 GB margin; P2 data recorded once in compact form (head camera; no raw copy)",
                      "cpu": "candidate scoring and evaluation on CPU in the M3 sandbox", "no": ["model downloads", "fine-tuning or RL", "push", "access to protected pools"]},
        "registry": {"family": "detect_object_rgbd (own lineage)", "if_pass": "validated alternative with the declared applicability (AG007-R alternative; AG006 active registry unchanged)",
                     "if_fail": "rejected candidate", "localize_object": "unchanged (rejected); dependency documented as a proposal: localize_object requires detect_object_rgbd, estimate_object_center; may require track_object"},
    }
    (D / "frozen_p2.json").write_text(json.dumps(frozen, indent=1))
    print(json.dumps({k: v for k, v in files.items()}, indent=1))


if __name__ == "__main__":
    main()
