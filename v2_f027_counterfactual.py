#!/usr/bin/env python3
"""F027: counterfactual grasp-candidate evaluation with the frozen planner (scratch only; training scenes only).

  python v2_f027_counterfactual.py scenes            freeze the scene list (docs/v2_f027/scenes.json); refuses to change it
  python v2_f027_counterfactual.py run <seed> [rerun]  evaluate every planned candidate of one scene (rerun: determinism subset)
  python v2_f027_counterfactual.py summary           integrity checks, headroom, margins, ranking diagnostics -> docs/v2_f027/

Definitions (fixed before the campaign):
  evaluated candidate   has a frozen predictive rollout;  predicted success = accepted by the frozen rule (completed, in-hand
                        motion <= 80% of the slip limits, no pad loss)
  preflight-rejected    the frozen joint-path preflight failed, so the planner never rolls it out (reported separately)
  default (primary)     the frozen planner's own procedure: the first accepted candidate within its 8-rollout cap, else failure
  default (first-rank)  the first evaluated candidate in the planner's order
  rescue headroom       scenes where the default fails and another evaluated candidate succeeds / scenes with >= 2 evaluated
  margin improvement    default and alternative both succeed; the alternative's limiting clearance margin (min of arm and
                        carried-cup clearance minus 18 mm) is >= 2 mm larger and its slip utilisation is not more than 0.05 higher"""
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

DOCS = ROOT / "docs/v2_f027"
SCENES = DOCS / "scenes.json"
OUT = ROOT / "traces/v2/f027"
TRAIN = ROOT / "traces/v2/f004_extract"
RERUN_N = 5
PLANNER_ROLLOUT_CAP = 8
CLEAR_M, SLIP_RAD, SLIP_M = 0.018, 0.15, 0.01                          # frozen monitor limits (v2_dataset.MONITOR_LIMITS)
MARGIN_GAIN_MM, UTIL_TOL = 2.0, 0.05
HEADROOM_THRESHOLD = 0.10
EXTRACTED = ("task_complete_native_success", "extraction_complete_placement_not_started", "stopped_during_placement")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def scenes():
    c = json.loads((ROOT / "docs/v2_f026/candidates.json").read_text())["per_scene"]
    rows = [{"seed": r["seed"], "recorded_outcome": r["outcome"], "recorded_plans": r["plans"], "recorded_rollouts": r["rollouts"], "retention_plausible": r["retention_plausible"],
             "recorded_chosen": r.get("chosen")} for r in c if r["split"] == "train" and (r["plans"] or 0) >= 2]
    other = {"one_plan": sorted(r["seed"] for r in c if r["split"] == "train" and r["plans"] == 1), "no_plan": sorted(r["seed"] for r in c if r["split"] == "train" and r["plans"] == 0)}
    rec = {"feature": "V2-F027", "rule": "training scenes (traces/v2/f004_extract) with >= 2 complete extraction plans recorded (docs/v2_f026/candidates.json)", "scenes": rows,
           "determinism_subset": [r["seed"] for r in rows[:RERUN_N]], "not_evaluated": {k: len(v) for k, v in other.items()}, "not_evaluated_seeds": other}
    if SCENES.exists():
        assert json.loads(SCENES.read_text()) == json.loads(json.dumps(rec)), "scene list differs from the frozen one"
        print("scene list unchanged:", len(rows))
        return
    DOCS.mkdir(parents=True, exist_ok=True)
    SCENES.write_text(json.dumps(rec, indent=1))
    print(len(rows), "scenes;", rec["not_evaluated"], "rerun", rec["determinism_subset"])


def run(seed, rerun=False):
    import v1_task
    import v2_collect
    sc = json.loads(SCENES.read_text())
    if seed not in [r["seed"] for r in sc["scenes"]] or (rerun and seed not in sc["determinism_subset"]):
        sys.exit("refused: seed not in the frozen scene list / determinism subset")
    if not (1000 <= seed <= 1999):
        sys.exit("refused: training seeds only")
    reg = json.loads((ROOT / "docs/v1_task/registrations/reg_registration.json").read_text())
    pinned = {**v1_task.frozen(), "v1_task_worker.py": reg["sha256"]["v1_task_worker.py"]}
    bad = [p for p, h in pinned.items() if v2_collect.sha(ROOT / p) != h]
    rel = f"traces/v2/f027/{'rerun' if rerun else 'run'}/seed_{seed}"
    out = ROOT / rel
    if bad or (out / "result.json").exists():
        sys.exit(f"refused: frozen mismatch {bad}, result exists {(out / 'result.json').exists()}")
    out.mkdir(parents=True, exist_ok=True)
    v1_task.WORKER = ROOT / "v2_f027_worker.py"
    t0 = time.time()
    r = v1_task.call(seed, "counterfactual", {"grasp_dir": f"{rel}/grasps", "registered_grasps": f"traces/v2/f004_extract/seed_{seed}/grasps/seed_{seed}.json"}, out / "unused.json", out / "worker.log")
    if r is None or "error" in r:
        (out / "error.json").write_text(json.dumps(r, indent=1, default=str))      # a technical failure, never a candidate failure
        sys.exit(f"technical failure: {(r or {}).get('error', '')[-800:]}")
    r["wall_s"] = round(time.time() - t0, 1)
    r["provenance"] = {"sha256": {p: sha(ROOT / p) for p in ("v2_f027_counterfactual.py", "v2_f027_worker.py", "v1_task_worker.py", "f045_worker.py", "f046_worker.py")}}
    (out / "result.json").write_text(json.dumps(r, indent=1, default=float))
    print(seed, len(r["candidates"]), "candidates", sum(c["rollout"] is not None for c in r["candidates"]), "rollouts", sum(c["accepted_by_frozen_rule"] for c in r["candidates"]), "accepted", r["wall_s"], "s")


# ---------------------------------------------------------------------------------------------------------------------- analysis
def cand_metrics(c):
    ro = c["rollout"]
    if ro is None:
        return None
    arm, cup = ro.get("min_arm_clear_m"), ro.get("min_cup_clear_m")
    lim = min(x for x in (arm, cup) if x is not None) - CLEAR_M if (arm is not None or cup is not None) else None
    util = max((ro.get("max_drift_rad") or 0) / SLIP_RAD, (ro.get("max_drift_m") or 0) / SLIP_M)
    return {"success": bool(c["accepted_by_frozen_rule"]), "limiting_margin_mm": None if lim is None else 1000 * lim, "arm_clear_mm": None if arm is None else 1000 * arm, "cup_clear_mm": None if cup is None else 1000 * cup,
            "slip_utilisation": util, "carried_steps": ro.get("carried_steps"), "stop": ro.get("stop"), "stop_phase": ro.get("stop_phase"), "skew_deg": ro.get("skew_deg")}


def scene_analysis(r):
    """Per-scene counterfactual summary from one worker result (pure function; see module docstring for the definitions)."""
    ev = [(c, cand_metrics(c)) for c in r["candidates"] if c["rollout"] is not None]
    succ = [m["success"] for _, m in ev]
    cap = ev[:PLANNER_ROLLOUT_CAP]
    d_idx = next((i for i, (_, m) in enumerate(cap) if m["success"]), None)
    out = {"candidates": len(r["candidates"]), "evaluated": len(ev), "preflight_rejected": len(r["candidates"]) - len(ev), "successes": int(sum(succ)),
           "planner_default_index": d_idx, "planner_default_succeeds": d_idx is not None, "first_rank_succeeds": bool(succ[0]) if succ else None,
           "any_success": bool(any(succ)), "mixed_outcomes": bool(any(succ) and not all(succ)), "first_success_index": next((i for i, s in enumerate(succ) if s), None)}
    out["rescuable_vs_planner_default"] = bool(d_idx is None and any(succ))
    out["rescuable_vs_first_rank"] = bool(succ and not succ[0] and any(succ))
    if d_idx is not None:
        dm = ev[d_idx][1]
        alts = [(i, m) for i, (_, m) in enumerate(ev) if i != d_idx and m["success"]]
        better = [(i, m) for i, m in alts if m["limiting_margin_mm"] is not None and dm["limiting_margin_mm"] is not None and m["limiting_margin_mm"] - dm["limiting_margin_mm"] >= MARGIN_GAIN_MM
                  and m["slip_utilisation"] - dm["slip_utilisation"] <= UTIL_TOL]
        out.update({"default_limiting_margin_mm": dm["limiting_margin_mm"], "default_slip_utilisation": dm["slip_utilisation"], "default_carried_steps": dm["carried_steps"], "successful_alternatives": len(alts),
                    "alternatives_that_fail": int(sum(not m["success"] for i, (_, m) in enumerate(ev) if i != d_idx)), "margin_improving_alternative": bool(better),
                    "best_margin_gain_mm": max((m["limiting_margin_mm"] - dm["limiting_margin_mm"] for _, m in better), default=None),
                    "best_successful_margin_mm": max([m["limiting_margin_mm"] for _, m in alts if m["limiting_margin_mm"] is not None] + [dm["limiting_margin_mm"] or -9]),
                    "fastest_successful_alternative_steps_saved": max((dm["carried_steps"] - m["carried_steps"] for _, m in alts if m["carried_steps"] and dm["carried_steps"]), default=None)})
    return out


def candidate_difference(new_file, reg_file):
    """Regenerated vs registered candidate sets: exact equality, or (after a scratch retreat) how far they differ."""
    A_, B_ = json.loads(Path(new_file).read_text())["grasps"], json.loads(Path(reg_file).read_text())["grasps"]
    key = lambda g: (g["tilt_deg"], g["azimuth_deg"], g["roll"], g["depth_m"], g["kind"], g["axis"])
    exact = json.dumps(A_, sort_keys=True) == json.dumps(B_, sort_keys=True)
    same = len(A_) == len(B_) and [key(g) for g in A_] == [key(g) for g in B_]
    dmax = float(max((np.linalg.norm(np.array(x["grasp_site"]) - np.array(y["grasp_site"])) for x, y in zip(A_, B_)), default=0.0) * 1000) if same else None
    return {"exact": bool(exact), "same_count": len(A_) == len(B_), "same_discrete_lineage": bool(same), "max_grasp_site_difference_mm": dmax, "regenerated": len(A_), "registered": len(B_)}


def summary():
    sc = json.loads(SCENES.read_text())
    rows, tech, integ = [], [], collections.Counter()
    feats = []
    for s in sc["scenes"]:
        d = OUT / "run" / f"seed_{s['seed']}"
        if not (d / "result.json").exists():
            tech.append({"seed": s["seed"], "error": (json.loads((d / "error.json").read_text()) or {}).get("error", "")[-300:] if (d / "error.json").exists() else "no result"})
            continue
        r = json.loads((d / "result.json").read_text())
        a = scene_analysis(r)
        a.update({"seed": s["seed"], "recorded_outcome": s["recorded_outcome"]})
        # integrity
        ch = s["recorded_chosen"]
        ev = [c for c in r["candidates"] if c["rollout"] is not None]
        first = next((c for c in ev[:PLANNER_ROLLOUT_CAP] if c["accepted_by_frozen_rule"]), None)
        retreat = (r.get("retreat") or {}).get("outcome") == "recovered"       # the frozen scratch path then plans from its scratch-settled state (the registered run retreated for real)
        gdiff = candidate_difference(d / "grasps" / f"seed_{s['seed']}.json", TRAIN / f"seed_{s['seed']}" / "grasps" / f"seed_{s['seed']}.json")
        a.update({"scratch_retreat": retreat, "candidate_geometry_vs_registered": gdiff})
        chk = {"environment_not_stepped": r["environment_stepped"] is False and all(c["env_timestep"] == 0 for c in r["candidates"]),
               "live_state_constant_across_candidates": len({c["live_state_hash"] for c in r["candidates"]} | {r["live_state_hash_after"]}) == 1 and (retreat or r["live_state_hash_before"] == r["live_state_hash_after"]),
               "same_rollout_start_state": len(set(r["rollout_reset_hashes"])) <= 1, "candidates_match_registered": bool(gdiff["exact"] or (retreat and gdiff["same_discrete_lineage"] and gdiff["max_grasp_site_difference_mm"] <= 0.5)),
               "plans_equal_recorded": r["kept"]["plans"] == s["recorded_plans"], "all_plans_reached": len(r["candidates"]) == r["kept"]["plans"]}
        if not retreat:
            chk["candidates_exactly_equal_registered_no_retreat_scenes"] = bool(gdiff["exact"])
        if ch:
            g = first["grasp"] if first else {}
            chk["default_equals_recorded_choice"] = bool(first and all(g.get(k) == ch.get(k) for k in ("tilt_deg", "azimuth_deg", "roll", "depth_m", "kind")) and first["plan"]["final_yaw_deg"] == ch["final_yaw_deg"])
            chk["rollouts_to_default_equal_recorded"] = bool(first and ev.index(first) + 1 == s["recorded_rollouts"])
        elif s["recorded_outcome"] == "predicted_unstable_not_attempted":
            chk["default_equals_recorded_choice"] = first is None
            chk["rollouts_to_default_equal_recorded"] = min(len(ev), PLANNER_ROLLOUT_CAP) == s["recorded_rollouts"]
        a["integrity"] = chk
        for k, v in chk.items():
            integ[k] += int(v)
            integ[k + "_of"] += 1
        a["candidates_detail"] = [{"order": c["order"], "gi": c["gi"], "tilt_deg": c["grasp"]["tilt_deg"], "azimuth_deg": c["grasp"]["azimuth_deg"], "roll": c["grasp"]["roll"], "depth_m": c["grasp"]["depth_m"], "kind": c["grasp"]["kind"],
                                   "plan_margin_mm": 1000 * (c["plan"]["margin_m"] or 0), "final_yaw_deg": c["plan"]["final_yaw_deg"], "family_dx_m": (c["plan"].get("family_path") or {}).get("dx_m"),
                                   "preflight_continuous": c["preflight"]["continuous"], **(cand_metrics(c) or {"success": None})} for c in r["candidates"]]
        rows.append(a)
        for i, c in enumerate(ev):
            m = cand_metrics(c)
            feats.append({"seed": s["seed"], "rank": i, "y": int(m["success"]), "x": [c["grasp"]["tilt_deg"], abs(((c["grasp"]["azimuth_deg"] + 180) % 360) - 180), int(c["grasp"]["roll"] == "roll_b"), 1000 * c["grasp"]["depth_m"],
                                                                                 1000 * c["grasp"]["route_min_arm_clear_m"], 1000 * (c["plan"]["margin_m"] or 0), c["plan"]["pinch_torque_mNm"], m["skew_deg"] or 0.0,
                                                                                 1000 * c["plan"]["recorded"]["min_cup_clear_m"], 1000 * c["plan"]["path_m"], abs((c["plan"].get("family_path") or {}).get("dx_m") or 0) * 1000],
                          "names": ["tilt_deg", "abs_azimuth_deg", "roll_b", "depth_mm", "route_arm_clear_mm", "plan_margin_mm", "pinch_torque_mNm", "skew_deg", "planned_cup_clear_mm", "path_mm", "abs_shift_mm"]})
    multi = [a for a in rows if a["evaluated"] >= 2]
    n = len(multi)
    pct = lambda k: {"count": int(k), "of": n, "fraction": (k / n) if n else None}
    dfail = [a for a in multi if not a["planner_default_succeeds"]]
    ffail = [a for a in multi if a["first_rank_succeeds"] is False]
    dsucc = [a for a in multi if a["planner_default_succeeds"]]
    H = sum(a["rescuable_vs_planner_default"] for a in multi) / n if n else None
    res = {"feature": "V2-F027", "kind": "PREDICTIVE-ROLLOUT headroom (frozen scratch rollouts); not independently executed",
           "coverage": {"frozen_scenes": len(sc["scenes"]), "evaluated_scenes": len(rows), "technical_failures": tech, "scenes_with_at_least_2_evaluated": n, "scenes_with_fewer_than_2_evaluated": len(rows) - n,
                        "planned_candidates": int(sum(a["candidates"] for a in rows)), "evaluated_candidates": int(sum(a["evaluated"] for a in rows)), "preflight_rejected_candidates": int(sum(a["preflight_rejected"] for a in rows)),
                        "scenes_with_incomplete_candidate_coverage": int(sum(not a["integrity"]["all_plans_reached"] for a in rows))},
           "integrity": {k: f"{integ[k]}/{integ[k + '_of']}" for k in sorted(integ) if not k.endswith("_of")},
           "candidate_outcomes": {"predicted_success": int(sum(a["successes"] for a in rows)), "predicted_failure": int(sum(a["evaluated"] - a["successes"] for a in rows)),
                                  "failure_reasons": dict(collections.Counter((" ".join((c["stop"] or "not completed / drift over 80% of limit").split()[:3])) for a in rows for c in a["candidates_detail"] if c["success"] is False).most_common(8))},
           "primary_default_planner_procedure": {"rescue_headroom": pct(sum(a["rescuable_vs_planner_default"] for a in multi)), "default_failures": len(dfail),
                                                 "conditional_rescue_rate_among_default_failures": (sum(a["rescuable_vs_planner_default"] for a in dfail) / len(dfail)) if dfail else None,
                                                 "default_succeeds": pct(len(dsucc)), "default_succeeds_and_some_alternative_fails": pct(sum(a["alternatives_that_fail"] > 0 for a in dsucc)),
                                                 "multiple_candidates_succeed": pct(sum(a["successes"] >= 2 for a in multi)), "every_candidate_fails": pct(sum(not a["any_success"] for a in multi))},
           "secondary_default_first_ranked_candidate": {"rescue_headroom": pct(sum(a["rescuable_vs_first_rank"] for a in multi)), "first_rank_failures": len(ffail),
                                                        "conditional_rescue_rate": (sum(a["rescuable_vs_first_rank"] for a in ffail) / len(ffail)) if ffail else None},
           "margin": {"definition": {"gain_mm": MARGIN_GAIN_MM, "slip_utilisation_tolerance": UTIL_TOL}, "scenes_default_succeeds_with_a_successful_alternative": int(sum(a["successful_alternatives"] > 0 for a in dsucc)),
                      "scenes_with_margin_improving_alternative": pct(sum(a["margin_improving_alternative"] for a in dsucc)),
                      "default_limiting_margin_mm_p10_p50_p90": np.percentile([a["default_limiting_margin_mm"] for a in dsucc], [10, 50, 90]).tolist() if dsucc else None,
                      "best_gain_mm_p50_p90_max_where_improving": np.percentile([a["best_margin_gain_mm"] for a in dsucc if a["margin_improving_alternative"]], [50, 90, 100]).tolist() if any(a["margin_improving_alternative"] for a in dsucc) else None,
                      "default_slip_utilisation_p50_p90": np.percentile([a["default_slip_utilisation"] for a in dsucc], [50, 90]).tolist() if dsucc else None,
                      "steps_saved_by_fastest_successful_alternative_p50_p90": np.percentile([a["fastest_successful_alternative_steps_saved"] for a in dsucc if a["fastest_successful_alternative_steps_saved"] is not None], [50, 90]).tolist() if dsucc else None},
           "decision": {"threshold": HEADROOM_THRESHOLD, "rescue_headroom": H, "candidate_ranking_worthwhile_for_extraction_success": bool(H is not None and H >= HEADROOM_THRESHOLD)}}
    # ranking diagnostics (training scenes only)
    by_rank = collections.defaultdict(list)
    for f in feats:
        by_rank[min(f["rank"], 8)].append(f["y"])
    res["ranking"] = {"success_rate_by_planner_rank": {("8+" if k == 8 else str(k)): {"n": len(v), "success_rate": float(np.mean(v))} for k, v in sorted(by_rank.items())},
                      "scenes_with_mixed_outcomes": pct(sum(a["mixed_outcomes"] for a in multi)), "scenes_with_multiple_successes_and_margin_spread_over_2mm": pct(sum(
                          1 for a in multi if len([c for c in a["candidates_detail"] if c["success"] and c.get("limiting_margin_mm") is not None]) >= 2 and
                          np.ptp([c["limiting_margin_mm"] for c in a["candidates_detail"] if c["success"] and c.get("limiting_margin_mm") is not None]) >= 2.0))}
    if feats:
        names = feats[0]["names"]
        seeds = np.array([f["seed"] for f in feats])
        X, y = np.array([f["x"] for f in feats], float), np.array([f["y"] for f in feats])
        mseeds = {a["seed"] for a in multi}
        def top1(score):                                                # top-1 predicted success of a fixed rule over scenes with >= 2 evaluated candidates
            ok = []
            for s_ in sorted(mseeds):
                m = seeds == s_
                ok.append(int(y[m][int(np.argmax(score[m]))]))
            return float(np.mean(ok))
        rules = {"planner_order_first": -np.array([f["rank"] for f in feats], float)}
        for j, nm in enumerate(names):
            rules[f"max_{nm}"], rules[f"min_{nm}"] = X[:, j], -X[:, j]
        rk = {k: top1(v) for k, v in rules.items()}
        # scene-grouped 5-fold logistic regression on candidate geometry
        us = np.array(sorted(set(seeds)))
        fold = {s_: i % 5 for i, s_ in enumerate(np.random.default_rng(0).permutation(us))}
        pred_score, acc = np.zeros(len(y)), []
        for f_ in range(5):
            te = np.array([fold[s_] == f_ for s_ in seeds])
            mu, sd = X[~te].mean(0), X[~te].std(0) + 1e-9
            Z = np.c_[(X - mu) / sd, np.ones(len(X))]
            w = np.zeros(Z.shape[1])
            for _ in range(50):
                p = 1 / (1 + np.exp(-Z[~te] @ w))
                w -= np.linalg.solve(Z[~te].T @ (Z[~te] * (p * (1 - p))[:, None]) + np.eye(Z.shape[1]), Z[~te].T @ (p - y[~te]) + w)
            pred_score[te] = Z[te] @ w
            acc.append(float(((pred_score[te] > 0) == y[te]).mean()))
        res["ranking"].update({"top1_predicted_success_fixed_rules": dict(sorted(rk.items(), key=lambda kv: -kv[1])[:8]) | {"planner_order_first": rk["planner_order_first"]},
                               "random_candidate_expected_success": float(np.mean([y[seeds == s_].mean() for s_ in mseeds])), "oracle_best_candidate": float(np.mean([y[seeds == s_].max() for s_ in mseeds])),
                               "logistic_on_candidate_geometry_scene_grouped_cv": {"per_candidate_accuracy": float(np.mean(acc)), "majority_baseline": float(max(y.mean(), 1 - y.mean())), "top1_predicted_success": top1(pred_score)},
                               "per_candidate_success_rate": float(y.mean())})
    # determinism subset
    det = {}
    for s_ in sc["determinism_subset"]:
        a_, b_ = OUT / "run" / f"seed_{s_}" / "result.json", OUT / "rerun" / f"seed_{s_}" / "result.json"
        if a_.exists() and b_.exists():
            strip = lambda r_: json.dumps([{k: v for k, v in c.items() if k != "rollout"} | {"rollout": {k: v for k, v in (c["rollout"] or {}).items() if k != "wall_s"}} for c in json.loads(r_.read_text())["candidates"]], sort_keys=True)
            det[str(s_)] = strip(a_) == strip(b_)
    res["integrity"]["deterministic_rerun_identical"] = f"{sum(det.values())}/{len(det)} (subset {sc['determinism_subset']})"
    resc = sorted(a["seed"] for a in multi if a["rescuable_vs_planner_default"])
    res["confirmation_subset_for_later_independent_execution"] = {"rule": "the 10 lowest-seed scenes rescuable against the planner's default", "seeds": resc[:10], "all_rescuable": resc}
    # sensitivity and search cost
    same = [a for a in multi if a["integrity"]["candidates_match_registered"]]
    res["sensitivity_scenes_whose_candidates_match_registered"] = {"scenes": len(same), "rescuable_vs_planner_default": int(sum(a["rescuable_vs_planner_default"] for a in same)),
                                                                   "rescuable_vs_first_rank": int(sum(a["rescuable_vs_first_rank"] for a in same)), "default_succeeds": int(sum(a["planner_default_succeeds"] for a in same)),
                                                                   "margin_improving_alternative": int(sum(bool(a.get("margin_improving_alternative")) for a in same))}
    res["search"] = {"rollouts_to_first_acceptance_histogram": dict(sorted(collections.Counter(a["planner_default_index"] + 1 for a in dsucc).items())),
                     "scenes_with_more_than_cap_evaluated": int(sum(a["evaluated"] > PLANNER_ROLLOUT_CAP for a in multi)),
                     "default_failures_with_more_than_cap_evaluated": int(sum(a["evaluated"] > PLANNER_ROLLOUT_CAP for a in dfail)),
                     "default_predicted_outcome_agrees_with_recorded_acceptance": f"{sum(a['planner_default_succeeds'] == (a['recorded_outcome'] not in ('predicted_unstable_not_attempted', 'no_extraction_plan')) for a in rows)}/{len(rows)}",
                     "default_failures_by_all_candidates_same_stop_family": dict(collections.Counter(
                         "/".join(sorted({" ".join((c["stop"] or "drift over 80% of limit").split()[:2]) for c in a["candidates_detail"] if c["success"] is False})) for a in dfail).most_common(6))}
    res["per_scene"] = rows
    (DOCS / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "per_scene"}, indent=1, default=float))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 1 and a[1] == "scenes":
        scenes()
    elif len(a) > 2 and a[1] == "run":
        run(int(a[2]), len(a) > 3 and a[3] == "rerun")
    elif len(a) > 1 and a[1] == "summary":
        summary()
    else:
        sys.exit(__doc__)
