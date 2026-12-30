#!/usr/bin/env python3
"""F029 protocol: zero-shot transfer of the frozen F028 reach_to_grasp checkpoints to intermediate states of
multi-stage tasks (numpy only). Evaluation only: nothing is trained and no F028 file is changed.

  python v2_f029_transfer.py sets       freezes docs/v2_f029/scenes.json (refuses to change an existing one)
  python v2_f029_transfer.py summary    docs/v2_f029/summary.json from the recorded runs

Groups
  A   reference          the first REFERENCE_N episodes of F028's held-out-goal set, re-run with the unchanged F028 worker
  B1  stack, task start  robosuite Stack (the F028 table arena, two cubes): reach-to-grasp of the red cube from the
                         task's reset state. Supplementary: new task context, no preceding stage
  B2  stack, mid-task    the same scenes after a scripted pick-and-place of the other cube: entry right after the
                         release, arm still moving. The pick-and-place intermediate-state context
  C   drawer pre-grasp   RoboCasa PickPlaceDrawerToCounter (measuring cup): the frozen V1 planner is re-executed from
                         reset and stopped at its first `pre_grasp` step; the goal is the pose at which the planner
                         starts closing the gripper in that scene

SKILL BOUNDARY (the same in every group; F028's harness code runs it unchanged)
  entry       gripper open and empty; the harness supplies the end-effector goal pose and the skill identifier
  goal        exact end-effector pose in the base frame, privileged (built by the harness), F028's 24-D vector
  budget      K.MAX_STEPS = 200 environment steps (10 s), 10 executed actions per inference
  terminal    stable closure (both pads on the object, gripper commanded closed, 10 consecutive steps), a monitor stop,
              or the step budget. Nothing runs after a failed skill: no expert stage follows the policy
  retention   B: F028's harness lift test after a stable closure (0.06 m, hold 10 steps). C: the lift is not applicable
              (it fails on the frozen expert's own grasp: the cup meets the cabinet above the drawer), so the harness
              holds the closed grasp for 20 steps until the frozen monitor's 25-step grasp confirmation; fixed from
              expert-only runs before any policy run in C
  monitor     B: F028's monitor unchanged (same arena). C: the frozen V1 rollout monitor with the frozen thresholds

OUTCOMES (reported separately; the tolerances are F028's)
  reach          no monitor stop and the end-effector within 10 mm and 10 degrees of the goal at termination
  stable_grasp   no monitor stop, stable closure, and the retention test passed (B: rise >= 0.04 m, pads on, slip <= 10 mm;
                 C: pads on and the frozen monitor's grasp confirmation after the hold, slip <= 10 mm)
  f028_success   F028's predicate: stable_grasp with the pose tolerance met at closure (B only; it needs the lift)

GATES (predeclared for B2 and C, per checkpoint): reach >= 80%, stable_grasp >= 70%, no unhandled safety violation,
correct direction of the response to goal interventions."""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402

DOCS, TRACES = ROOT / "docs/v2_f029", ROOT / "traces/v2/f029"
CHECKPOINTS = {"s1000": "traces/v2/train/f028_expert_s1000/checkpoints/012000/pretrained_model", "s2000": "traces/v2/train/f028_expert_s2000/checkpoints/012000/pretrained_model"}
GATES = {"reach": 0.80, "stable_grasp": 0.70}
GATED_GROUPS = ("B2_stack_mid_task", "C_drawer_pre_grasp")
REFERENCE_N, STACK_N, DRAWER_N, DIAG_N = 20, 50, 50, 15
STACK_SEEDS = (200000, 200000 + STACK_N - 1)                           # outside every F028 split
MIN_CUBE_GAP_M = 0.12                                                   # centre distance between the two cubes, and between the target and the place location
OTHER_GRASP = {"face": 0, "offset_m": 0.0, "height_m": 0.007, "tilt_rad": 0.0}      # the scripted pick of the other cube
PLACE_LIFT_M, RELEASE_STEPS, RETREAT_M, RETREAT_STEPS, PLACED_TOL_M = 0.10, 8, 0.05, 6, 0.02      # RELEASE_STEPS is a minimum: the harness holds until the fingers are open
DRAWER_CAMERAS = {"agentview": "robot0_agentview_left", "sideview": "robot0_agentview_right", "robot0_eye_in_hand": "robot0_eye_in_hand"}      # F028 camera slot -> RoboCasa camera
DRAWER_SOURCES = ("traces/v2/f004_val_planner", "traces/v2/f004_extract")
GOAL_SHIFTS_M = ([0.05, 0, 0], [-0.05, 0, 0], [0, 0.05, 0], [0, -0.05, 0], [0, 0, 0.05])
GOAL_YAWS_RAD = (np.pi / 4, -np.pi / 4)
SWAP_FRAME = "traces/v2/f028/demos/seed_110100.npz"                    # an F028 training frame, for the image-swap probe


# ------------------------------------------------------------------------------------------------------------- scenes
def stack_scene(seed):
    """Stack scene for a seed: the target (red) cube and its grasp goal from F028's distribution, plus the other
    cube's initial pose and the location the scripted pick-and-place moves it to."""
    sc = K.sample_scene(seed)
    r = np.random.default_rng([29000, int(seed)])
    a = np.asarray(sc["cube_xy"])

    def draw(avoid):
        for _ in range(1000):
            p = np.array([r.uniform(*K.CUBE_X), r.uniform(*K.CUBE_Y)])
            if all(np.linalg.norm(p - q) >= MIN_CUBE_GAP_M for q in avoid):
                return p
        raise RuntimeError("no placement")
    b = draw([a])
    place = draw([a, b])
    return {"seed": int(seed), "cube_xy": sc["cube_xy"], "cube_yaw": sc["cube_yaw"], "grasp": sc["grasp"],
            "other": {"xy": b.tolist(), "yaw": float(r.uniform(-np.pi, np.pi)), "place_xy": place.tolist(), "grasp": dict(OTHER_GRASP)}}


def drawer_candidates():
    """Recorded frozen-planner episodes in which the planner closed on the cup and passed its own grasp verification
    (a `lift_off` phase exists). Selection uses the expert recordings only."""
    import v2_dataset as DS
    out = []
    for src in DRAWER_SOURCES:
        for f in sorted((ROOT / src).glob("seed_*")):
            if not (f / "episode.json").exists():
                continue
            meta, S = DS.load_episode(f)
            names = [meta["phases"][int(i)] for i in S["label.phase"]]
            if "lift_off" in names and "pre_grasp" in names and "close" in names:
                out.append({"id": f"C{meta['seed']}", "seed": int(meta["seed"]), "expert_dir": str(f.relative_to(ROOT)), "t_entry": names.index("pre_grasp"), "t_close": names.index("close"),
                            "t_verified": names.index("lift_off"), "split": DS.split_of(meta["seed"])})
    return out


def sets():
    f28 = json.loads((ROOT / "docs/v2_f028/eval_sets.json").read_text())
    cand = drawer_candidates()
    val, train = [c for c in cand if c["split"] == "val"], [c for c in cand if c["split"] == "train"]
    drawer = val + train[:DRAWER_N - len(val)]                          # every validation scene, then training scenes in seed order
    stack = [{"id": f"B{s}", **stack_scene(s)} for s in range(STACK_SEEDS[0], STACK_SEEDS[1] + 1)]
    rec = {"feature": "V2-F029", "checkpoints": CHECKPOINTS, "gates": GATES, "gated_groups": list(GATED_GROUPS),
           "A_reference": f28["sets"]["C_heldout_goal"][:REFERENCE_N], "B_stack": stack, "C_drawer": drawer,
           "diagnostic_subset": {"B_stack": [s["id"] for s in stack[:DIAG_N]], "C_drawer": [s["id"] for s in drawer[:DIAG_N]]},
           "selection": {"A_reference": f"first {REFERENCE_N} episodes of F028 C_heldout_goal", "B_stack": f"seeds {STACK_SEEDS[0]}-{STACK_SEEDS[1]}, sampled before any rollout",
                         "C_drawer": f"all {len(val)} validation scenes with a verified expert grasp, then the first {DRAWER_N - len(val)} such training scenes in seed order ({len(cand)} candidates)",
                         "diagnostic_subset": f"first {DIAG_N} scenes of each list"}}
    f = DOCS / "scenes.json"
    if f.exists():
        assert json.loads(f.read_text()) == json.loads(json.dumps(rec)), "scene lists differ from the frozen file"
        print("scene lists unchanged")
    else:
        DOCS.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rec, indent=1))
    (TRACES / "reference").mkdir(parents=True, exist_ok=True)
    (TRACES / "reference/episodes.json").write_text(json.dumps(rec["A_reference"]))
    print({k: len(rec[k]) for k in ("A_reference", "B_stack", "C_drawer")})


# ------------------------------------------------------------------------------------------------------------- outcomes
def outcomes(r):
    """Reach and stable-grasp outcomes of one skill execution (harness measurements only), and the observed failure class."""
    stop = r.get("stop") or r.get("retention_stop")
    reach = bool(not r.get("stop") and r["pos_err_m"] <= K.GOAL_POS_TOL_M and r["rot_err_rad"] <= K.GOAL_ROT_TOL_RAD)
    lifted = r.get("retention_mode") == "hold" or r["rise_m"] >= K.RETENTION_MIN_RISE_M      # drawer: hold test, no lift (see the worker)
    grasp = bool(not stop and r["stable_grasp"] and r["retained"] and lifted and r["slip_m"] <= K.SLIP_M)
    ever = bool(r.get("min_pos_err_m") is not None and r["min_pos_err_m"] <= K.GOAL_POS_TOL_M and r.get("rot_err_at_min_pos_rad", 9) <= K.GOAL_ROT_TOL_RAD)
    if reach and grasp:
        cls = None
    elif stop:
        cls = "5 safety stop"
    elif reach or ever:
        cls = "6 grasp or contact failure after reaching the goal"
    else:
        cls = "4 control failure: reachable goal not reached"
    return {"reach": reach, "stable_grasp": grasp, "ever_within_tolerance": ever, "failure_class": cls}


def score(rows):
    v = [{**r, **outcomes(r)} for r in rows]
    n = len(v)
    if not n:
        return {"scored": 0}
    pct = lambda xs, q: np.percentile(xs, q).tolist() if len(xs) else None
    k_r, k_g, k_f = sum(r["reach"] for r in v), sum(r["stable_grasp"] for r in v), sum(bool(r.get("success")) for r in v)
    closed = [r for r in v if r.get("first_close_step") is not None]
    return {"scored": n, "reach": int(k_r), "reach_rate": k_r / n, "reach_wilson_95": K.wilson(k_r, n), "stable_grasp": int(k_g), "stable_grasp_rate": k_g / n, "stable_grasp_wilson_95": K.wilson(k_g, n),
            "f028_success": int(k_f), "ever_within_tolerance": int(sum(r["ever_within_tolerance"] for r in v)), "stable_closure": int(sum(r["stable_grasp"] for r in v)),
            "retained_after_closure": int(sum(bool(r["retained"]) for r in v)), "monitor_stops": int(sum(bool(r.get("stop")) for r in v)), "retention_monitor_stops": int(sum(bool(r.get("retention_stop")) for r in v)),
            "stop_reasons": dict(collections.Counter(_short(r.get("stop") or r.get("retention_stop")) for r in v if r.get("stop") or r.get("retention_stop"))),
            "failure_classes": dict(collections.Counter(r["failure_class"] for r in v if r["failure_class"])),
            "pos_err_mm_at_termination_p50_p90": pct([1000 * r["pos_err_m"] for r in v], [50, 90]), "rot_err_deg_at_termination_p50_p90": pct(np.degrees([r["rot_err_rad"] for r in v]), [50, 90]),
            "min_pos_err_mm_p50_p90": pct([1000 * r["min_pos_err_m"] for r in v if r.get("min_pos_err_m") is not None], [50, 90]),
            "steps_p50_p90": pct([r["steps"] for r in v], [50, 90]), "first_close_step_p50": pct([r["first_close_step"] for r in closed], 50), "episodes_that_closed": len(closed),
            "pos_err_mm_at_first_close_p50_p90": pct([1000 * r["pos_err_at_first_close_m"] for r in closed], [50, 90]),
            "inference_s_mean": float(np.mean([r["inference_s_mean"] for r in v if r.get("inference_s_mean")])) if any(r.get("inference_s_mean") for r in v) else None}


def _short(s):
    s = str(s)
    if s.startswith("clearance"):
        return "arm clearance < 0.018 m: " + ("gripper" if "gripper0" in s.split(",")[0] else "arm link")
    for key in ("joint margin", "arm clearance", "cup moved", "robot-fixture", "robot contact", "cup contact", "object disturbed", "workspace", "slip", "pad contact", "base drift"):
        if key in s:
            return key
    return s[:40]


def load_runs():
    rows = []
    for f in sorted((TRACES / "stack").glob("*.jsonl")):
        rows += [json.loads(l) for l in f.read_text().splitlines()]
    for f in sorted((TRACES / "drawer").glob("seed_*/result.json")):
        rows += json.loads(f.read_text())["rows"]
    return rows


def probe_summary(ps):
    """Open-loop interventions at the entry observation (everything else held fixed, including the sampling noise)."""
    tr = [x for p in ps for x in p["translation"]]
    ro = [x for p in ps for x in p["rotation"]]
    med = lambda xs: float(np.median(xs)) if len(xs) else None
    return {"entries": len(ps), "translation_response_along_shift_positive": float(np.mean([x["change_along"] > 0 for x in tr])) if tr else None, "translation_response_along_shift_median": med([x["change_along"] for x in tr]),
            "yaw_response_same_sign": float(np.mean([x["change_about_z"] * x["yaw_rad"] > 0 for x in ro])) if ro else None, "yaw_response_median_abs": med([abs(x["change_about_z"]) for x in ro]),
            "images_blank_translation_change_median": med([p["images"]["blank"]["translation_change_norm"] for p in ps]), "images_swap_translation_change_median": med([p["images"]["swap"]["translation_change_norm"] for p in ps]),
            "noise_seed_only_translation_change_median": med([p["noise_seed_only_translation_change_norm"] for p in ps]),
            "base_command_toward_goal_cosine_median": med([p["base_cosine_to_goal"] for p in ps]), "units": "arm action units (1 = 0.05 m or 0.5 rad per step), mean over the executed chunk"}


def f028_probe_reference():
    """The same quantities from F028's recorded interventions (held-out tabletop observations)."""
    out = {}
    for name in CHECKPOINTS:
        f = ROOT / f"docs/v2_f028/interventions_expert_{name}.json"
        if f.exists():
            rows = json.loads(f.read_text())["rows"]
            tr, ro = [x for r in rows for x in r["translation"]], [x for r in rows for x in r["rotation"]]
            out[name] = {"entries": len(rows), "translation_response_along_shift_positive": float(np.mean([x["policy_change_along"] > 0 for x in tr])), "translation_response_along_shift_median": float(np.median([x["policy_change_along"] for x in tr])),
                         "yaw_response_same_sign": float(np.mean([x["policy_change_about_z"] * x["yaw_rad"] > 0 for x in ro])), "yaw_response_median_abs": float(np.median([abs(x["policy_change_about_z"]) for x in ro])),
                         "images_blank_translation_change_median": float(np.median([r["images"]["blank"]["translation_change_norm"] for r in rows])), "images_swap_translation_change_median": float(np.median([r["images"]["swap"]["translation_change_norm"] for r in rows])),
                         "noise_seed_only_translation_change_median": float(np.median([r["same_inputs_other_noise_seed_change_norm"] for r in rows]))}
    return out


# ------------------------------------------------------------------------------------------------------------- shift
def f028_training_reference(max_episodes=294):
    """F028 training distribution: the first observation of every demonstration and every frame's state."""
    first, allst, goals = [], [], []
    for f in sorted((ROOT / "traces/v2/f028/demos").glob("seed_*.npz"))[:max_episodes]:
        z = np.load(f)
        first.append(np.r_[z["state"][0], z["goal"][0]])
        allst.append(z["state"])
        goals.append(z["goal"])
    return np.array(first), np.concatenate(allst), np.concatenate(goals)


def tilt_deg(state, goal):
    """Angle between the goal's approach axis and straight down, from the 26-D state quaternion and the relative rotation."""
    w, x, y, z = state[17:21]
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    Rg = K.rotvec_to_mat(goal[4:7]) @ R
    return float(np.degrees(np.arccos(np.clip(-Rg[2, 2], -1, 1))))


def shift(entries, ref_first, ref_all, ref_goal):
    """Entry states and goals of one group against the F028 training ranges."""
    S, G = np.array([e["state"] for e in entries]), np.array([e["goal"] for e in entries])
    lo, hi = ref_all.min(0), ref_all.max(0)
    span = np.maximum(hi - lo, 1e-9)
    out_frac = ((S < lo - 1e-6) | (S > hi + 1e-6)).mean(0)
    excess = np.maximum(np.maximum(lo - S, S - hi), 0) / span
    q = lambda v: np.percentile(v, [0, 50, 100]).round(4).tolist()
    ref_tilt = [tilt_deg(r[:26], r[26:]) for r in ref_first]
    names = K.DS.BASE_STATE_NAMES
    return {"entries": len(entries),
            "goal_distance_m_p0_p50_p100": q(np.linalg.norm(G[:, 1:4], axis=1)), "f028_goal_distance_m_p0_p50_p100": q(np.linalg.norm(ref_first[:, 27:30], axis=1)),
            "goal_rotation_deg_p0_p50_p100": q(np.degrees(np.linalg.norm(G[:, 4:7], axis=1))), "f028_goal_rotation_deg_p0_p50_p100": q(np.degrees(np.linalg.norm(ref_first[:, 30:33], axis=1))),
            "goal_tilt_from_vertical_deg_p0_p50_p100": q([tilt_deg(s, g) for s, g in zip(S, G)]), "f028_goal_tilt_from_vertical_deg_p0_p50_p100": q(ref_tilt),
            "goal_dz_m_p0_p50_p100": q(G[:, 3]), "f028_goal_dz_m_p0_p50_p100": q(ref_first[:, 29]),
            "joint_speed_max_rad_s_p0_p50_p100": q(np.abs(S[:, 7:14]).max(1)), "f028_entry_joint_speed_max_rad_s_p0_p50_p100": q(np.abs(ref_first[:, 7:14]).max(1)),
            "eef_height_m_p0_p50_p100": q(S[:, 16]), "f028_eef_height_m_all_frames_min_max": [float(lo[16]), float(hi[16])],
            "finger_opening_m_p0_p50_p100": q(np.abs(S[:, 21:23]).mean(1)),
            "state_dims_outside_f028_range_per_entry_p0_p50_p100": q(((S < lo - 1e-6) | (S > hi + 1e-6))[:, :23].sum(1)),
            "fraction_of_entries_outside_f028_range_by_dim": {names[i]: float(out_frac[i]) for i in range(23) if out_frac[i] > 0},
            "largest_excess_in_units_of_f028_range_by_dim": {names[i]: float(excess[:, i].max()) for i in range(23) if excess[:, i].max() > 0}}


def image_shift(frames, ref):
    """Distance of each entry frame to the nearest F028 training first frame, per camera, on 32 x 32 grey thumbnails
    (0-1 intensity, root mean square). A coarse appearance statistic, not a perceptual metric."""
    out = {}
    for c in K.CAMERAS:
        a, b = np.array([f[c] for f in frames], float).reshape(len(frames), -1), np.array([f[c] for f in ref], float).reshape(len(ref), -1)
        d = np.sqrt(((a[:, None] - b[None]) ** 2).mean(2))
        out[c] = {"nearest_training_frame_rms_p50": float(np.median(d.min(1))), "mean_intensity": float(a.mean())}
    return out


def thumb(img):
    g = np.asarray(img, float).mean(2) / 255.0
    h, w = g.shape
    return g.reshape(32, h // 32, 32, w // 32).mean((1, 3)).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------- summary
def summary():
    sc = json.loads((DOCS / "scenes.json").read_text())
    rows = load_runs()
    res = {"feature": "V2-F029", "gates": GATES, "gated_groups": list(GATED_GROUPS), "tolerances": {"pos_m": K.GOAL_POS_TOL_M, "rot_deg": float(np.degrees(K.GOAL_ROT_TOL_RAD)), "max_steps": K.MAX_STEPS}}
    # ---- A: reference
    ref28 = {n: {r["id"]: r for r in map(json.loads, (ROOT / f"traces/v2/f028/rollouts/expert_{n}/C_heldout_goal.jsonl").read_text().splitlines())} for n in CHECKPOINTS}
    A = {}
    for n in CHECKPOINTS:
        f = TRACES / f"reference/{n}.jsonl"
        if not f.exists():
            continue
        now = [json.loads(l) for l in f.read_text().splitlines()]
        same = [r for r in now if r["success"] == ref28[n][r["id"]]["success"] and r["steps"] == ref28[n][r["id"]]["steps"]]
        A[n] = {"episodes": len(now), "success": int(sum(r["success"] for r in now)), "f028_recorded_success_same_episodes": int(sum(ref28[n][r["id"]]["success"] for r in now)),
                "same_outcome_and_step_count": len(same), "max_abs_pos_err_difference_mm": float(max(abs(r["pos_err_m"] - ref28[n][r["id"]]["pos_err_m"]) for r in now) * 1000),
                "differing_episodes": [r["id"] for r in now if r not in same]}
    res["A_reference"] = A
    # ---- eligibility
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    res["groups"] = {}
    ent_by_group = collections.defaultdict(list)
    for g, rs in sorted(groups.items()):
        scenes = sorted({r["scene"] for r in rs})
        elig_rows = [r for r in rs if r["kind"] == "eligibility"]
        eligible = {r["scene"] for r in elig_rows if r["eligible"]}
        excl = collections.Counter(r["exclusion"] for r in elig_rows if not r["eligible"])
        G = {"scenes": len(scenes), "eligible": len(eligible), "exclusions": dict(excl), "restoration": {"runs_checked": int(sum(r.get("restore_checked", 0) for r in elig_rows)), "runs_identical": int(sum(r.get("restore_identical", 0) for r in elig_rows))},
             "expert": score([r for r in rs if r["kind"] == "run" and r["controller"] == "expert" and r["scene"] in eligible]) if g.startswith("B") else
             {"scored": len(eligible), "note": "the frozen planner's own continuation from the entry state closed on the cup and passed its grasp verification in every eligible scene (eligibility rule)"},
             "policy": {}, "policy_image_diagnostics_subset": {}, "probes": {}}
        for n in CHECKPOINTS:
            pr = [r for r in rs if r["kind"] == "run" and r["controller"] == n and r["scene"] in eligible]
            G["policy"][n] = score([r for r in pr if r["mode"] == "normal"])
            for mode in sorted({r["mode"] for r in pr} - {"normal"}):       # image diagnostics on the predefined subset
                bl = [r for r in pr if r["mode"] == mode]
                ids = {r["scene"] for r in bl}
                G["policy_image_diagnostics_subset"].setdefault(n, {})[mode] = score(bl)
                G["policy_image_diagnostics_subset"][n]["normal_same_scenes"] = score([r for r in pr if r["mode"] == "normal" and r["scene"] in ids])
            ps = [r["probe"] for r in rs if r["kind"] == "probe" and r["controller"] == n and r["scene"] in eligible]
            G["probes"][n] = probe_summary(ps) if ps else None
        nm = {n: {r["scene"]: outcomes(r) for r in rs if r["kind"] == "run" and r["controller"] == n and r["mode"] == "normal" and r["scene"] in eligible} for n in CHECKPOINTS}
        common = sorted(set.intersection(*[set(v) for v in nm.values()])) if all(nm.values()) else []
        G["seed_agreement"] = {"scenes": len(common), **{k: int(sum(nm["s1000"][s][k] == nm["s2000"][s][k] for s in common)) for k in ("reach", "stable_grasp")}} if common else None
        if g in GATED_GROUPS:
            G["gates"] = {n: {k: {"rate": G["policy"][n].get(f"{k}_rate"), "threshold": t, "pass": bool(G["policy"][n].get(f"{k}_rate") is not None and G["policy"][n][f"{k}_rate"] >= t)} for k, t in GATES.items()} for n in CHECKPOINTS}
        G["per_scene"] = [{"scene": s, **{n: {**{k: nm[n][s][k] for k in ("reach", "stable_grasp", "failure_class")}, **{k: next(r for r in rs if r["kind"] == "run" and r["controller"] == n and r["mode"] == "normal" and r["scene"] == s).get(k)
                                                                                                                  for k in ("stop", "retention_stop", "steps", "pos_err_m", "rot_err_rad", "min_pos_err_m", "first_close_step", "stable_grasp")}}
                                                   for n in CHECKPOINTS if s in nm[n]}} for s in sorted(eligible)]
        res["groups"][g] = G
        ent_by_group[g] = [r for r in rs if r["kind"] == "entry" and r["scene"] in eligible]
    # ---- distribution shift
    if (ROOT / "traces/v2/f028/demos").exists() and ent_by_group:
        first, allst, goals = f028_training_reference()
        ref_frames = []
        for f in sorted((ROOT / "traces/v2/f028/demos").glob("seed_*.npz"))[:294:3]:
            z = np.load(f)
            ref_frames.append({c: thumb(z[f"image.{c}"][0]) for c in K.CAMERAS})
        held = []
        for f in sorted((ROOT / "traces/v2/f028/demos_heldout").glob("seed_*.npz")):
            z = np.load(f)
            held.append({c: thumb(z[f"image.{c}"][0]) for c in K.CAMERAS})
        res["distribution_shift"] = {"f028_training": {"demonstrations": len(first), "frames": len(allst)}, "image_reference_f028_heldout_scenes": image_shift(held, ref_frames) if held else None, "groups": {}}
        for g, ents in ent_by_group.items():
            frames = []
            for e in ents:
                z = np.load(ROOT / e["entry_file"])
                frames.append({c: thumb(z[f"image.{c}"]) for c in K.CAMERAS})
            res["distribution_shift"]["groups"][g] = {**shift(ents, first, allst, goals), "images": image_shift(frames, ref_frames), "context": {k: np.percentile([e["context"][k] for e in ents if e["context"].get(k) is not None], [0, 50, 100]).round(4).tolist()
                                                                                                                                              for k in sorted({k for e in ents for k in e["context"]}) if any(e["context"].get(k) is not None for e in ents)}}
    res["f028_probe_reference"] = f028_probe_reference()
    (DOCS / "summary.json").write_text(json.dumps(res, indent=1))
    for g, G in res["groups"].items():
        print(g, "eligible", G["eligible"], "/", G["scenes"], G["exclusions"], {n: (v.get("reach"), v.get("stable_grasp"), v.get("scored")) for n, v in G["policy"].items()})
    print("A", {n: (v["success"], v["episodes"], v["same_outcome_and_step_count"]) for n, v in A.items()})


if __name__ == "__main__":
    if sys.argv[1:] == ["sets"]:
        sets()
    elif sys.argv[1:] == ["summary"]:
        summary()
    else:
        sys.exit(__doc__)
