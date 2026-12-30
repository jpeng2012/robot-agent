#!/usr/bin/env python3
"""F030 protocol: paired 2x2 factorial diagnosis of the F029 Stack mid-task transfer failure (numpy only).
Evaluation only: the frozen F028 checkpoints, F028's harness code and F029's Stack context are used unchanged.

  python v2_f030_factorial.py freeze     writes docs/v2_f030/protocol.json (refuses to change an existing one)
  python v2_f030_factorial.py summary    docs/v2_f030/summary.json from the recorded runs

FACTORS (same scene, same scripted pick-and-place prelude, same goal, same sampling seed in all four conditions)
  second cube   visible | hidden      hidden = the alpha of the other cube's geoms is 0 for the renderer during the
                                      skill; the cube stays in the simulation (pose, contacts, monitor unchanged)
  entry state   moving | settled      moving = the F029 B2 entry (RETREAT_STEPS after the release, arm in motion);
                                      settled = the same simulator state with the robot's joint velocities set to 0

  A visible/settled   B visible/moving   C hidden/settled   D hidden/moving

OUTCOMES (F029's Stack definitions, F028's tolerances and budget; v2_f029_transfer.outcomes)
  reach          no monitor stop and the end-effector within 10 mm and 10 degrees of the goal at termination
  stable_grasp   no monitor stop, stable closure, F028's retention lift passed
  f028_success   F028's own success predicate
  pos_err_mm     end-effector position error at termination (continuous)

ANALYSIS (fixed before any policy run; the scene is the unit, per checkpoint; y = per-scene outcome)
  visual effect   mean[(yA + yB)/2 - (yC + yD)/2]      visible minus hidden, averaged over the entry states
  motion effect   mean[(yB + yD)/2 - (yA + yC)/2]      moving minus settled, averaged over the visual conditions
  interaction     mean[(yB - yD) - (yA - yC)]          visual effect at a moving entry minus at a settled entry
  simple effects  A-C, B-D, B-A, D-C with discordant scene counts and the exact McNemar p value
  intervals       95% percentile bootstrap over scenes (BOOT_N resamples, fixed generator seed)
  pooled          the two checkpoints' outcomes averaged within a scene, then the same analysis (descriptive)

DECISION (primary outcome: reach). An effect is SUPPORTED when its 95% interval excludes 0 with the same sign on both
checkpoints and the pooled estimate is at least MEANINGFUL_PP. A: only the visual effect is supported. B: only the
motion effect. C: both, or the interaction. D: none. A residual gap is reported when condition C (hidden, settled)
is below F029's 80% reach gate on either checkpoint."""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f029_transfer as T  # noqa: E402

DOCS, TRACES = ROOT / "docs/v2_f030", ROOT / "traces/v2/f030"
SEEDS = (200100, 200149)                                                # new Stack scenes: outside every F028 split and F029's 200000-200049
CONDITIONS = {"A_visible_settled": {"hidden": False, "settled": True}, "B_visible_moving": {"hidden": False, "settled": False},
              "C_hidden_settled": {"hidden": True, "settled": True}, "D_hidden_moving": {"hidden": True, "settled": False}}
DIAG_N = 15                                                             # goal-conditioning probes: the first DIAG_N scenes
BOOT_N, BOOT_SEED = 10000, 30
MEANINGFUL_PP = 10.0
REACH_GATE = T.GATES["reach"]
OUTCOMES = ("reach", "stable_grasp", "f028_success", "pos_err_mm")
SIMPLE = (("A_visible_settled", "C_hidden_settled"), ("B_visible_moving", "D_hidden_moving"), ("B_visible_moving", "A_visible_settled"), ("D_hidden_moving", "C_hidden_settled"))
SETTLED_STATE_DIMS = tuple(range(7, 14))                                # the only state entries the settled entry may change: the 7 arm joint velocities


def protocol():
    seeds = list(range(SEEDS[0], SEEDS[1] + 1))
    scenes = [{"id": f"F{s}", **T.stack_scene(s)} for s in seeds]
    return {"feature": "V2-F030", "checkpoints": T.CHECKPOINTS, "scenes": scenes, "conditions": CONDITIONS, "condition_order": list(CONDITIONS),
            "diagnostic_subset": [s["id"] for s in scenes[:DIAG_N]],
            "budget": {"max_steps": K.MAX_STEPS, "executed_actions_per_inference": K.EXEC_CHUNK, "sampling_seed": "the scene seed, identical in the four conditions"},
            "predicates": {"reach": f"no monitor stop, <= {K.GOAL_POS_TOL_M * 1000:.0f} mm and <= {np.degrees(K.GOAL_ROT_TOL_RAD):.0f} deg at termination", "stable_grasp": "no monitor stop, stable closure, F028 retention lift",
                           "f028_success": "v2_f028_skill.skill_outcome", "monitor": "v2_f028_worker.Sim.monitor, unchanged"},
            "eligibility": "the scripted prelude is valid, F028's scripted expert succeeds from the moving and from the settled entry state, and the settled entry differs from the moving one only in the joint velocities; decided from expert-only runs before any policy run; excluded scenes are not replaced",
            "analysis": {"unit": "scene", "primary_outcome": "reach", "outcomes": list(OUTCOMES), "visual": "mean[(A+B)/2-(C+D)/2]", "motion": "mean[(B+D)/2-(A+C)/2]", "interaction": "mean[(B-D)-(A-C)]",
                         "simple_effects": [list(p) for p in SIMPLE], "interval": f"95% percentile bootstrap over scenes, {BOOT_N} resamples, generator seed {BOOT_SEED}", "pooled": "per-scene mean of the two checkpoints (descriptive)",
                         "decision": {"supported": f"interval excludes 0 with the same sign on both checkpoints and |pooled estimate| >= {MEANINGFUL_PP} points", "A": "visual only", "B": "motion only", "C": "both or interaction", "D": "none",
                                      "residual_gap": f"condition C reach below {REACH_GATE:.0%} on either checkpoint"}}}


# ------------------------------------------------------------------------------------------------------------- statistics
def contrasts(y):
    """Per-scene contrast values from {condition: array over scenes}."""
    A, B, C, D = (np.asarray(y[c], float) for c in CONDITIONS)
    return {"visual": (A + B) / 2 - (C + D) / 2, "motion": (B + D) / 2 - (A + C) / 2, "interaction": (B - D) - (A - C)}


def boot_ci(v, n=BOOT_N, seed=BOOT_SEED):
    """Mean of per-scene values with a 95% percentile bootstrap interval over scenes."""
    v = np.asarray(v, float)
    if not len(v):
        return {"estimate": None, "ci95": [None, None]}
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n, len(v)))
    m = v[idx].mean(1)
    return {"estimate": float(v.mean()), "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n))


def simple_effect(y1, y2):
    """Paired binary comparison: y1 minus y2 over scenes."""
    y1, y2 = np.asarray(y1, bool), np.asarray(y2, bool)
    b, c = int(np.sum(y1 & ~y2)), int(np.sum(~y1 & y2))
    return {"first": int(y1.sum()), "second": int(y2.sum()), "n": int(len(y1)), "only_first": b, "only_second": c, "both": int(np.sum(y1 & y2)), "neither": int(np.sum(~y1 & ~y2)),
            "difference_points": boot_ci(100.0 * (y1.astype(float) - y2.astype(float))), "mcnemar_exact_p": mcnemar_exact(b, c)}


def effects(y, scale=100.0):
    return {k: boot_ci(scale * v) for k, v in contrasts(y).items()}


def decide(per_ckpt, pooled, cell_reach_rate):
    """The predeclared decision from the reach effects (points)."""
    def supported(name):
        cis = [per_ckpt[c][name]["ci95"] for c in per_ckpt]
        same = all(ci[1] < 0 for ci in cis) or all(ci[0] > 0 for ci in cis)
        return bool(same and abs(pooled[name]["estimate"]) >= MEANINGFUL_PP)
    s = {k: supported(k) for k in ("visual", "motion", "interaction")}
    label = "C" if (s["visual"] and s["motion"]) or s["interaction"] else "A" if s["visual"] else "B" if s["motion"] else "D"
    return {"supported": s, "explanation": label, "residual_gap": bool(any(r < REACH_GATE for r in cell_reach_rate.values())), "hidden_settled_reach_rate": cell_reach_rate}


def joint(o):
    return ("both" if o["stable_grasp"] else "reach_only") if o["reach"] else ("grasp_only" if o["stable_grasp"] else "neither")


# ------------------------------------------------------------------------------------------------------------- summary
def load(pattern):
    return [json.loads(l) for f in sorted(TRACES.glob(pattern)) for l in f.read_text().splitlines()]


def _pct(x, q=(0, 50, 100)):
    return np.round(np.percentile(np.asarray(x, float), q, axis=0), 5).tolist() if len(x) else None


def summary():
    proto = json.loads((DOCS / "protocol.json").read_text())
    ids = [s["id"] for s in proto["scenes"]]
    el = {r["scene"]: r for r in load("eligibility_*.jsonl") if r["kind"] == "eligibility"}
    rows = load("runs_*.jsonl")
    runs = {(r["scene"], r["condition"], r["controller"]): {**r, **T.outcomes(r)} for r in rows if r["kind"] == "run"}
    ok = [i for i in ids if el.get(i, {}).get("eligible")]
    out = {"feature": "V2-F030", "scenes": len(ids), "eligible": len(ok), "exclusions": {i: el[i]["exclusion"] if i in el else "not run" for i in ids if i not in ok},
           "restoration": {"runs_checked": sum(1 for r in runs.values()), "runs_identical": sum(bool(r["restore_identical"]) for r in runs.values())}}
    ex = [r for r in load("eligibility_*.jsonl") if r["kind"] == "expert" and r["scene"] in ok]
    out["expert"] = {e: T.score([r for r in ex if r["entry"] == e]) for e in ("moving", "settled")}
    inv = [el[i]["invariance"] for i in ok]
    out["invariance"] = {"settled_changes_only_joint_velocity_state_dims": int(sum(v["state_dims_changed"] is not None and set(v["state_dims_changed"]) <= set(SETTLED_STATE_DIMS) for v in inv)),
                         "goal_identical_settled_vs_moving": int(sum(v["goal_identical"] for v in inv)), "images_identical_settled_vs_moving": int(sum(v["images_identical"] for v in inv)),
                         "qpos_identical_settled_vs_moving": int(sum(v["qpos_identical"] for v in inv)), "state_and_goal_identical_hidden_vs_visible": int(sum(v["hidden_state_goal_identical"] for v in inv)),
                         "simulator_state_identical_hidden_vs_visible": int(sum(v["hidden_sim_hash_identical"] for v in inv)), "of": len(inv),
                         "render": {c: {"other_cube_pixels_p0_p50_p100": _pct([v["render"][c]["other_px"] for v in inv]), "other_cube_pixels_when_hidden_max": int(max(v["render"][c]["other_px_hidden"] for v in inv)),
                                        "changed_pixels_p50_p100": _pct([v["render"][c]["changed_px"] for v in inv], (50, 100)), "changed_pixels_far_from_the_cube_p50_p100": _pct([v["render"][c]["changed_px_far"] for v in inv], (50, 100)),
                                        "target_pixels_changed_max": int(max(v["render"][c]["target_px_changed"] for v in inv)), "target_visible_scenes": int(sum(v["render"][c]["target_px_hidden"] > 0 for v in inv)),
                                        "target_occluded_fraction_max": float(max(v["render"][c]["target_occluded_fraction"] or 0 for v in inv))} for c in K.CAMERAS}}
    ent = [el[i]["entry"] for i in ok]
    out["entry"] = {k: _pct([e[k] for e in ent]) for k in ("joint_speed_max_rad_s", "eef_speed_m_s", "eef_angular_speed_rad_s", "goal_distance_m", "goal_rotation_deg", "goal_yaw_deg", "eef_height_above_table_m", "eef_to_other_cube_m", "distance_to_other_cube_m",
                                                           "finger_speed_max_m_s", "cube_speed_max_m_s", "eef_travel_last_6_steps_m", "natural_settle_steps", "natural_settle_drift_m", "zeroed_hold_drift_m")}
    out["entry"]["settled_joint_speed_max_rad_s"] = _pct([e["settled_joint_speed_max_rad_s"] for e in ent])
    out["entry"]["controller_goal_update_mode"] = sorted({str(e["controller_goal_update_mode"]) for e in ent})

    def cell(c, k):
        return [runs[(i, c, k)] for i in ok]
    res = {}
    for k in list(proto["checkpoints"]) + ["pooled"]:
        ks = list(proto["checkpoints"]) if k == "pooled" else [k]
        y = {o: {c: np.mean([[1000 * r["pos_err_m"] if o == "pos_err_mm" else float(bool(r["success"])) if o == "f028_success" else float(r[o]) for r in cell(c, kk)] for kk in ks], axis=0) for c in CONDITIONS} for o in OUTCOMES}
        e = {"effects": {o: effects(y[o], 1.0 if o == "pos_err_mm" else 100.0) for o in OUTCOMES}}
        if k != "pooled":
            e["cells"] = {c: {**T.score(cell(c, k)), "joint": {j: sum(joint(r) == j for r in cell(c, k)) for j in ("both", "reach_only", "grasp_only", "neither")},
                              "pos_err_mm_mean": float(np.mean(y["pos_err_mm"][c])), "first_close_pos_err_mm_p50": _pct([1000 * r["pos_err_at_first_close_m"] for r in cell(c, k) if r.get("pos_err_at_first_close_m") is not None], 50),
                              "pos_err_mm_by_chunk_p50": [float(np.median([r["pos_err_mm_by_chunk"][j] for r in cell(c, k) if len(r["pos_err_mm_by_chunk"]) > j])) for j in range(8)]} for c in CONDITIONS}
            e["simple"] = {o: {f"{a[0]}-{b[0]}": simple_effect([bool(r["success"]) if o == "f028_success" else r[o] for r in cell(a, k)], [bool(r["success"]) if o == "f028_success" else r[o] for r in cell(b, k)]) for a, b in SIMPLE} for o in OUTCOMES[:3]}
            e["pos_err_mm_median_of_paired_differences"] = {f"{a[0]}-{b[0]}": float(np.median(y["pos_err_mm"][a] - y["pos_err_mm"][b])) for a, b in SIMPLE}
        else:
            e["cells"] = {c: {o: float(np.mean(y[o][c])) for o in OUTCOMES} for c in CONDITIONS}
        res[k] = e
    out["results"] = res
    cks = list(proto["checkpoints"])
    out["decision"] = decide({k: res[k]["effects"]["reach"] for k in cks}, res["pooled"]["effects"]["reach"], {k: res[k]["cells"]["C_hidden_settled"]["reach_rate"] for k in cks})
    out["seed_agreement"] = {c: {o: int(sum((bool(a["success"]) if o == "f028_success" else a[o]) == (bool(b["success"]) if o == "f028_success" else b[o]) for a, b in zip(cell(c, cks[0]), cell(c, cks[1])))) for o in OUTCOMES[:3]} for c in CONDITIONS}
    pr = [r for r in rows if r["kind"] == "probe" and r["scene"] in ok]
    out["probes"] = {k: {c: T.probe_summary([r["probe"] for r in pr if r["controller"] == k and r["condition"] == c]) for c in CONDITIONS} for k in cks}
    out["per_scene"] = [{"scene": i, "entry": {k: el[i]["entry"][k] for k in ("joint_speed_max_rad_s", "eef_speed_m_s", "goal_distance_m", "goal_yaw_deg", "eef_to_other_cube_m", "distance_to_other_cube_m")}, "image": el[i]["image"],
                         **{k: {c[0]: {"reach": runs[(i, c, k)]["reach"], "stable_grasp": runs[(i, c, k)]["stable_grasp"], "pos_err_mm": round(1000 * runs[(i, c, k)]["pos_err_m"], 2), "stop": runs[(i, c, k)]["stop"], "steps": runs[(i, c, k)]["steps"],
                                       "first_close_step": runs[(i, c, k)]["first_close_step"], "failure_class": runs[(i, c, k)]["failure_class"]} for c in CONDITIONS} for k in cks}} for i in ok]
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for k in cks:
        print(k, {c[0]: (res[k]["cells"][c]["reach"], res[k]["cells"][c]["stable_grasp"], res[k]["cells"][c]["scored"]) for c in CONDITIONS}, {n: (round(v["estimate"], 1), np.round(v["ci95"], 1).tolist()) for n, v in res[k]["effects"]["reach"].items()})
    print("pooled", {n: (round(v["estimate"], 1), np.round(v["ci95"], 1).tolist()) for n, v in res["pooled"]["effects"]["reach"].items()}, out["decision"])


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        p = DOCS / "protocol.json"
        assert not p.exists(), "the protocol is frozen"
        DOCS.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(protocol(), indent=1) + "\n")
        print("frozen", p)
    elif sys.argv[1] == "summary":
        summary()
