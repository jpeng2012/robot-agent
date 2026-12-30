#!/usr/bin/env python3
"""SCALE001-M3-P1-D1 declaration: freezes the controlled-transition design, scene seeds, partitions, event rules,
diagnostic metrics and budgets BEFORE any main D1 data exists (the pilots on seeds 9587-9599 are excluded).

  python3 scale001_d1_declare.py        -> docs/scale001/p1d1/frozen_d1.json, d1_scenes.json, plans/main_controlled.json

Seeds. D1 uses the unused 9500-9579 range (no SCALE001 record or output uses 95xx). Controlled scenes come from
9500-9549, the fresh natural-rollout development candidates from 9550-9569 (hanging_mug) and 9570-9579 (mug-free).
Within a pool, seeds are ranked by sha256('scale001-d1|scene|<task>|<seed>') and assigned in rank order to the episode
list below (never by any provider's performance). A scene whose setup raises is replaced by the next unused seed in
rank order, once, in a separately logged reserve run."""
import hashlib
import json
from pathlib import Path

R = Path(__file__).resolve().parent
D = R / "docs/scale001/p1d1"
EXT = Path("/home/user/workspace/robot_policy/external/scale001/out/p1d1")
PROTECTED = {"m3_confirmation_pool": [3118, 3106, 3117, 3110, 3111, 3100, 3115, 3101], "heldout": "8000-8029",
             "m3_validation_scenes": [3116, 3112, 3104, 3113, 3103, 3102, 3105],
             "p1_dev_validation": [9300, 9305, 9312, 9310, 9309, 9307, 9342, 9340], "p1_internal_confirmation": [9302, 9308, 9306, 9301, 9303, 9304, 9341, 9342],
             "p1_acquisition": [3107, 3108, 3109, 3114, 3119, 9340, 9341], "p1_unused_with_instruction": [9311], "d1_pilots": "9587-9599"}

AIR = [[0.0, 0.10, -0.05], [0.06, -0.10, 0.0]]
KINDS = [  # (scenario, kind, n scenes, parameters); the target category in brackets, the physical outcome is LABELLED, not assumed
    ("S01_empty_close_away", "empty_close_away", 3, {"offsets": [[0, 0.10, 0], [0, -0.10, 0], [0.10, 0, 0], [-0.08, 0, 0]], "dwell_kf": 8}),      # [empty grasp, gripper away]
    ("S02_grasp_contact_fail", "grasp_contact_fail", 2, {"offsets": [[0, 0.035, 0], [0, -0.035, 0], [0.035, 0, 0], [-0.035, 0, 0]], "dwell_kf": 8}),  # [unsuccessful grasp, mug stays]
    ("S03_grasp_transport_hold", "grasp_transport_hold", 2, {"lift": 0.08, "transport": [0.10, -0.05], "hold_kf": 3, "dwell_kf": 4}),               # [grasp, stable transport]
    ("S04_grasp_place_release", "grasp_place_release", 2, {"lift": 0.08, "transport": [0.10, -0.05], "dwell_kf": 12}),                             # [normal release, gripper away, long post-release]
    ("S05_grasp_drop", "grasp_drop", 3, {"lift": 0.15, "transport": [0.10, -0.05], "dwell_kf": 8}),                                                # [drop / slip, tip]
    ("S06_release_then_moved", "release_then_moved", 3, {"lift": 0.08, "transport": [0.12, -0.04], "move_b": [0.08, 0.0], "dwell_kf": 6}),          # [released mug changes position]
    ("S07_occlude_reappear", "occlude_reappear", 2, {"offsets": [], "toward_camera": [[0.09, 0.04], [0.10, 0.05], [0.12, 0.06]], "hold_kf": 4, "dwell_kf": 4}),  # [occlusion + reappearance]
    ("S08_tipped_release_air_grasps", "place_tipped", 3, {"lift": 0.10, "transport": [0.08, -0.04], "tilt_deg": 75, "tilt_axis": [1, 0, 0], "lower": 0.06,
                                                          "air_moves": AIR, "air_n": 2, "dwell_kf": 12}),                                             # [tipped mug, empty grasps after release, long post-release]
    ("S09_release_air_grasps", "release_then_air_grasps", 3, {"lift": 0.08, "transport": [0.10, -0.05], "air_moves": AIR, "air_n": 2, "dwell_kf": 12}),  # [empty grasps after an upright release]
]
MUGFREE = [("S10_mugfree_stack_blocks_three", "stack_blocks_three"), ("S10_mugfree_turn_switch", "turn_switch")]
CADENCE, MAX_KF = 100, 60


def rank(task, seeds, tag="scene"):
    return sorted(seeds, key=lambda s: hashlib.sha256(f"scale001-d1|{tag}|{task}|{s}".encode()).hexdigest())


def main():
    D.mkdir(parents=True, exist_ok=True)
    (EXT / "plans").mkdir(parents=True, exist_ok=True)
    hm = rank("hanging_mug", range(9500, 9550))
    mf = {t: rank(t, range(9500, 9550)) for _, t in MUGFREE}
    eps, parts, used = [], {"d1_acquisition": [], "d1_diagnostic": []}, set()
    i = 0
    for scen, kind, n, prm in KINDS:
        for j in range(n):
            seed = hm[i]
            i += 1
            part = "d1_acquisition" if j < (n + 1) // 2 else "d1_diagnostic"
            eps.append({"task": "hanging_mug", "seed": seed, "scenario": scen, "kind": kind, "arm": "left", "partition": part, **prm})
            parts[part].append(f"hanging_mug|{seed}")
            used.add(seed)
    reserve_hm = [s for s in hm if s not in used]
    for (scen, task), part in zip(MUGFREE, ("d1_acquisition", "d1_diagnostic")):
        seed = next(s for s in mf[task] if s not in used)
        used.add(seed)
        eps.append({"task": task, "seed": seed, "scenario": scen, "kind": "mugfree_expert", "partition": part, "dwell_kf": 4})
        parts[part].append(f"{task}|{seed}")
    fresh = {"hanging_mug": rank("hanging_mug", range(9550, 9570), "fresh"), "stack_blocks_three": rank("stack_blocks_three", range(9570, 9580), "fresh"),
             "turn_switch": rank("turn_switch", range(9570, 9580), "fresh")}
    plan = {"purpose": "SCALE001-M3-P1-D1 main controlled-transition collection (frozen by scale001_d1_declare.py)", "cadence_physics_steps": CADENCE, "max_keyframes": MAX_KF,
            "episodes": eps}
    (EXT / "plans/main_controlled.json").write_text(json.dumps(plan, indent=1))
    scenes = json.loads((D / "d1_scenes.json").read_text()) if (D / "d1_scenes.json").exists() else {"partitions": {}}
    scenes["declared"] = "2026-12-03, before any main D1 collection (pilot seeds 9587-9599 excluded); scale001_d1_declare.py"
    scenes["partitions"].update(parts)
    scenes["partitions"]["d1_fresh_dev"] = []                     # filled only by the natural-rollout rule below, if collected
    scenes["reserve_hanging_mug_in_rank_order"] = reserve_hm[:8]
    (D / "d1_scenes.json").write_text(json.dumps(scenes, indent=1))
    import scale001_d1_events as EV
    frozen = {
        "declared": "2026-12-03 (SCALE001-M3-P1-D1), before any main D1 data; zero paid API; v3 and v6 unchanged",
        "objective": "targeted diagnostic experience for post-release / empty-grasp / tipped-mug temporal localization failures; diagnostic data generation only",
        "construction": {
            "procedure": "scale001_d1_scenarios.py inside the unchanged simulator image: lerobot RoboTwinEnv.reset(seed) (= setup_demo(seed, is_test=True), OptiX), then RoboTwin's generic motion primitives per scenario kind; physics decides every outcome",
            "privileged_state_use": "RoboTwin's grasp/place planners read the mug's simulator pose to compute grasp and place poses (scenario construction only). No teleporting, no object-state writes. The provider-input stream is written by the unchanged P1 recorders and contains only RGB-D of the 3 policy cameras, calibration, measured joints / finger opening and TCP poses. Excluded from any manipulation-success claim and from any scored recovery experiment",
            "planner_flag": "RoboTwin's sticky plan_success flag is set True before each segment; each segment's execution is logged (evaluation-only scenario log)",
            "fallbacks": "offsets are tried in the declared order; the first plannable is used; nothing is chosen by provider performance"},
        "scenarios": [{"scenario": s, "kind": k, "scenes": n, "params": p} for s, k, n, p in KINDS] + [{"scenario": s, "kind": "mugfree_expert", "task": t, "scenes": 1} for s, t in MUGFREE],
        "recording": {"cadence_physics_steps": CADENCE, "max_keyframes_per_episode": MAX_KF, "step_field": "10 x keyframe index (providers do not read it)",
                      "calibration": "pilot: 5.7 mm TCP motion per 10 physics steps when moving -> about 5.7 cm per keyframe (P1 policy keyframes: median 4.4 cm, p90 13 cm)",
                      "observation_interface": "exactly the P1 provider inputs (scale001_p1_runner): rgb_/depth_/K_/E_<head,left,right camera>, step, qpos, gripper (measured, normalized), tcp_left, tcp_right; condition rgbd and the declared perturbations",
                      "evaluation_labels": "P1 label stream (mug pose, model id, rack pose, functional points, per-camera mug pixels, masks) + the scenario log (segments, planner outcome, gripper-mug contact counts); never mounted into a provider sandbox"},
        "seeds": {"range": "9500-9579 (unused anywhere in SCALE001)", "rule": __doc__.split("Seeds.")[1].strip(), "protected_pools_never_used": PROTECTED},
        "partitions": {"d1_acquisition": "per scenario kind the first ceil(n/2) scenes in rank order + the stack_blocks_three mug-free scene: agent-visible in a future authorized repair",
                       "d1_diagnostic": "the remaining scenes + the turn_switch mug-free scene: diagnostic evaluation only",
                       "d1_fresh_dev": "natural pi0.5 rollouts (P1 procedure, cadence 20 policy steps) on the first 5 hanging_mug seeds of the 9550-9569 rank that receive an instruction and 1 mug-free scene per task from 9570-9579; collected only if the GPU and disk budgets permit after the controlled collection; never selected by provider performance",
                       "pilot": "seeds 9587-9599; feasibility only; never evaluated",
                       "status": "D1 controlled data is a deliberately ENRICHED challenge distribution, reported separately from natural-rollout samples"},
        "fresh_dev_candidates_in_rank_order": fresh,
        "event_rules": {"code": "scale001_d1_events.py", "thresholds": {k: getattr(EV, k) for k in ("CLOSE", "OPEN", "ATTACH_M", "LIFT", "MOVE_M", "SLIP_M", "DROP_M", "DISPLACE_M", "AWAY_M", "TABLE_Z")},
                        "types": list(EV.TYPES), "unit": "events, episodes and scenes are counted separately; adjacent keyframes of one event are one event"},
        "diagnostic_metrics": {
            "code": "scale001_d1_metrics.py (written before any provider is evaluated on D1 data)",
            "unchanged_gate": "P1 frozen scorer, rho0 and gate (median <= 10 mm, p90 <= 25 mm, coverage >= 0.8, absent abstention >= 0.9, 0 privileged violations); reported on D1 data as a diagnostic, never as validation",
            "phases": "per keyframe from evaluation-only labels: static_before_grasp, attached (lifted within ATTACH_M of a closed TCP), post_release_static (after a release, mug not moving), moving_unattached (mug moves > MOVE_M with no attachment: drop, push), absent",
            "wrong_report": "a report (localized/partially_localized) with error > 50 mm",
            "stale_interval": "maximal run of consecutive keyframes with a wrong report; reported: number, max and median duration (keyframes), fraction of visible+partial keyframes affected, whether it ends by reacquisition (next report within 25 mm) or by a switch to an abstaining status or by the episode end; reported jointly with coverage",
            "false_attachment_on_empty_grasp": "fraction of grasp_empty / grasp_contact events after which the provider's estimate moves > 3 cm with the closing TCP while the mug moves < 1 cm (within the closure)",
            "reacquisition": "after each release / drop / displacement / reappear event: keyframes until the first report within 25 mm (delay), success if within 5 keyframes; abstentions in between counted",
            "loss_of_attachment": "wrong-report rate in the 5 keyframes after a release, drop or slip",
            "large_error_among_reports": "fraction of reports with error > 50 mm",
            "coverage_and_abstention_by_phase": "visible-item report rate and abstention per phase",
            "scene_balanced": "per-scene median / p90, averaged over scenes; worst scene",
            "robustness": "the P1 depth perturbations (depth_noise, depth_edges, depth_holes) and head_rgbd, rgb",
            "timing": "keyframe is the time unit; events at keyframe resolution; providers receive causal observations only (keyframes in order, reset per episode); labels and future frames are used only for evaluation"},
        "collection_success_criteria": "each scenario kind executed on its declared scenes without a setup error; each targeted category observed (as a LABELLED physical event) in >= 2 distinct scenes across D1, else reported as not achieved; no re-collection to chase a category except the declared one-time reserve run for setup errors",
        "resources": {"gpu_cap_h": 3.0, "gpu_ledger": "external/scale001/out/p1d1/gpu_wall_ledger.jsonl (pilots included)",
                      "disk": "SCALE001 footprint (du -sb external/scale001 + image 17.1 GB) <= 40 decimal GB with a 0.1 GB margin; D1 raw sensor copies are pruned after verified staging",
                      "api_usd": 0, "no": ["paid API", "fine-tuning or RL", "model downloads", "push", "access to internal_confirmation, the M3 confirmation pool or held-out scenes"]},
        "providers_evaluated": {"v3": "docs/scale001/p1/session/programs/v3.py (sha b08ea484...)", "v6": "docs/scale001/p1r1/session/programs/v6.py (sha f23f5ecf...)",
                                "reference": "docs/scale001/p1/baselines/baseline_rgbd.py", "rule": "unmodified; no promotion from D1 results"},
    }
    (D / "frozen_d1.json").write_text(json.dumps(frozen, indent=1))
    print(json.dumps({"episodes": len(eps), "partitions": {k: len(v) for k, v in parts.items()}, "seeds": [e["seed"] for e in eps]}))


if __name__ == "__main__":
    main()
