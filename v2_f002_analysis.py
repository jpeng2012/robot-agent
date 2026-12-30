#!/usr/bin/env python3
"""F002: demonstration-yield pilot analysis (train seeds 1000-1019, one frozen-planner attempt each). Reads the
episodes under traces/v2/<name>/ only; runs no simulation. Needs numpy, scipy and imageio.
  python v2_f002_analysis.py [<name>=f002_yield] -> docs/v2_f002/summary.json, docs/v2_f002/episodes.json"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_dataset as DS  # noqa: E402

ROOT = Path(__file__).resolve().parent
NAME = sys.argv[1] if len(sys.argv) > 1 else "f002_yield"
SEEDS = list(range(1000, 1020))


def interval(k, n, conf=0.95):
    """Clopper-Pearson interval for a binomial proportion."""
    a = (1 - conf) / 2
    return [0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))]


def videos(ep, meta):
    out = {}
    for cam in meta["cameras"]:
        n, flat, dup, prev, err = 0, 0, 0, None, None
        try:
            for f in DS.video_frames(ep / cam["file"]):
                g = f[::4, ::4].astype(np.int16)
                flat += int(g.std() < 2.0)                              # blank or single-colour frame
                dup += int(prev is not None and np.abs(g - prev).max() == 0)
                prev, n = g, n + 1
        except Exception as e:                                          # decoding failure counts as corruption
            err = repr(e)
        out[cam["id"]] = {"frames": n, "expected": meta["n_steps"] + 1, "blank_frames": flat, "identical_to_previous": dup, "decode_error": err, "shape": list(f.shape) if n else None,
                          "bytes": (ep / cam["file"]).stat().st_size}
    return out


def cup_model(ep, seed):
    g = ep / "grasps" / f"seed_{seed}.json"                             # written by the frozen grasp generator, also when nothing is executed
    return json.loads(g.read_text()).get("model", "").split("/")[0] or None if g.exists() else None


def decline_reasons(res):
    """Why each lateral placement offset was rejected by the frozen clearance-aware placement check."""
    out = {}
    for c in (((res.get("handover") or {}).get("clearance_plan") or {}).get("candidates") or []):
        if not c.get("feasible"):
            f = c.get("fail") or {}
            r = str(f.get("reason", "")).split(" ")[0]
            other = c.get("cup_pair", ["", ""])[1] if r == "cup_clearance" else ""
            k = f"{f.get('leg')}: {r}" + (f" vs {'distractor' if other.startswith('distr') else 'counter top' if other.startswith('counter') else other.split('_main')[0]}" if other else "")
            out[k] = out.get(k, 0) + 1
    return out or None


def episode(seed):
    ep = ROOT / "traces/v2" / NAME / f"seed_{seed}"
    col = json.loads((ep / "collection.json").read_text())
    res = col.get("v1_result") or {}
    oc = col.get("outcome") or {}
    row = {"seed": seed, "split": DS.split_of(seed), "worker_error": col.get("error"), "wall_s": col.get("wall_s"), "n_steps": col.get("n_steps"), "outcome": oc.get("label"), "complete_task_success": bool(oc.get("success")),
           "native_checker_final": (res.get("native_environment_checker_at_end") or {}).get("_check_success"), "integration_outcome": oc.get("integration_outcome") or (res.get("integration") or {}).get("outcome"),
           "stages": oc.get("stages") or res.get("skills"), "extraction_complete": bool((res.get("extraction") or {}).get("complete")), "failure_stage": oc.get("failure_stage"), "monitor_stop": oc.get("stop"),
           "placement_offset_m": oc.get("placement_offset_m"), "placement_plan_declined": (res.get("handover") or {}).get("declined"),
           "planning_s": ((res.get("integration") or {}).get("phases") or {}).get("planning", {}).get("planning_s") if isinstance(((res.get("integration") or {}).get("phases") or {}).get("planning"), dict) else None,
           "retreat_preflight": ((((res.get("integration") or {}).get("phases") or {}).get("retreat") or {}).get("preflight") or {}).get("status"),
           "placement_decline_reasons": decline_reasons(res), "cup_model": cup_model(ep, seed),
           "episode_written": (ep / "episode.json").exists(), "bytes_total": sum(f.stat().st_size for f in ep.rglob("*") if f.is_file())}
    if not row["episode_written"]:
        row.update({"valid": None, "fully_usable_for_training": False})
        return row
    meta, S, P = DS.load_episode(ep, privileged=True)
    arm_steps = int((S["action"][:, 11] < 0).sum())                    # the video statistic needs hand motion: not applied to retreat-only episodes
    v = DS.validate_episode(ep, video_sync="robot0_eye_in_hand" if arm_steps > 50 else None)
    vid = videos(ep, meta)
    vid_ok = all(x["frames"] == x["expected"] and x["blank_frames"] == 0 and x["decode_error"] is None for x in vid.values())
    A, arm = S["action"], S["action"][:, 11] < 0
    px = P.get("priv.obj_pixels")
    grasp_t = next((t for t in range(len(A)) if A[t, 6] > 0), len(A))
    row.update({"valid": v["ok"], "failed_checks": [k for k, x in v["checks"].items() if not x], "state_rows_valid": int(S["obs.state_valid"].sum()), "state_complete": bool(S["obs.state_valid"].all() and np.isfinite(DS.state_vector(S)).all()),
                "action_complete": bool(np.isfinite(A).all()), "timestamps_complete": bool(len(S["timestamp"]) == meta["n_steps"] and v["checks"]["timestamps_uniform"]), "videos": vid, "videos_ok": vid_ok,
                "gripper_switch_onsets": v["info"].get("gripper_switch_onsets"), "video_sync_best_lag": v["info"].get("video_sync_best_lag"),
                "objects": json.loads((ep / "privileged.json").read_text())["object"].get("models"), "phases": meta["phases"],
                "object_visible_fraction": None if px is None else {c["id"]: {"all_steps": float((px[:, i] >= 20).mean()), "before_grasp": float((px[:grasp_t, i] >= 20).mean()) if grasp_t else None,
                                                                             "median_pixels_before_grasp": float(np.median(px[:grasp_t, i])) if grasp_t else None} for i, c in enumerate(meta["cameras"])},
                "action": {"abs_max": np.abs(A).max(0).round(4).tolist(), "arm_steps": int(arm.sum()), "base_steps": int((~arm).sum()), "arm_translation_saturated_fraction": float((np.abs(A[arm, :3]) > 0.99).any(1).mean()) if arm.any() else None,
                           "near_idle_arm_steps_fraction": float((np.abs(A[arm, :6]).max(1) < 0.02).mean()) if arm.any() else None, "gripper_switches": int((np.diff(A[:, 6]) != 0).sum())},
                "bytes_episode": sum((ep / f).stat().st_size for f in ("steps.npz", "privileged.npz", "privileged.json", "episode.json")) + sum(x["bytes"] for x in vid.values())})
    row["data_complete"] = bool(row["valid"] and vid_ok and row["state_complete"] and row["action_complete"] and row["timestamps_complete"])
    row["usable_extraction_segment"] = bool(row["extraction_complete"] and row["data_complete"])      # reported separately; never counted as task success
    row["fully_usable_for_training"] = bool(row["complete_task_success"] and row["valid"] and vid_ok and row["state_complete"] and row["action_complete"] and row["timestamps_complete"])
    return row


def main():
    rows = [episode(s) for s in SEEDS]
    n = len(rows)
    succ = [r for r in rows if r["complete_task_success"]]
    usable = [r for r in rows if r["fully_usable_for_training"]]
    ext = [r for r in rows if r["extraction_complete"]]
    stages = {}
    for r in rows:
        k = r["failure_stage"] or "none (complete task)"
        stages[k] = stages.get(k, 0) + 1
    k = len(usable)
    ci = interval(k, n)
    wall = [r["wall_s"] for r in rows if r["wall_s"]]
    need = {}
    for target in (100, 150):
        need[str(target)] = {"attempts_at_point_estimate": None if k == 0 else int(np.ceil(target * n / k)), "attempts_range_95": [int(np.ceil(target / ci[1])) if ci[1] > 0 else None, int(np.ceil(target / ci[0])) if ci[0] > 0 else None]}
        for key in ("attempts_at_point_estimate",):
            a = need[str(target)][key]
            need[str(target)]["process_hours_at_point_estimate"] = None if a is None else round(a * float(np.mean(wall)) / 3600, 1)
        lo, hi = need[str(target)]["attempts_range_95"]
        need[str(target)]["process_hours_range_95"] = [None if x is None else round(x * float(np.mean(wall)) / 3600, 1) for x in (lo, hi)]
        need[str(target)]["storage_gb_at_point_estimate"] = None if k == 0 else round(need[str(target)]["attempts_at_point_estimate"] * float(np.mean([r["bytes_total"] for r in rows])) / 1e9, 2)
    cups = {}
    for r in rows:
        m = r["cup_model"] or "not recorded (declined before grasp generation)"
        c = cups.setdefault(m, {"attempts": 0, "complete_task": 0, "extraction": 0})
        c["attempts"] += 1
        c["complete_task"] += int(r["complete_task_success"])
        c["extraction"] += int(r["extraction_complete"])
    kx = sum(bool(r.get("usable_extraction_segment")) for r in rows)
    cix = interval(kx, n)
    decl = {}
    for r in rows:
        if r["failure_stage"] == "placement_handover":
            for key in (r["placement_decline_reasons"] or {}):
                decl[key] = decl.get(key, 0) + 1                        # scenes in which at least one offset failed for this reason
    funnel = {"attempts": n, "blocked_at_reset": sum(r["retreat_preflight"] in ("ready", "declined") for r in rows), "retreat_recovered": sum((r["stages"] or {}).get("retreat") == "recovered" or (r["retreat_preflight"] == "ready") for r in rows),
              "extraction_plan_executed": sum(bool(r["stages"]) for r in rows), "grasp": sum(bool((r["stages"] or {}).get("grasp")) for r in rows), "lift": sum(bool((r["stages"] or {}).get("lift")) for r in rows),
              "extraction": len(ext), "placement_started": sum((r["stages"] or {}).get("placement_handover") == "started" for r in rows), "placement_sequence_completed": sum(bool((r["stages"] or {}).get("placement")) for r in rows),
              "released": sum(bool((r["stages"] or {}).get("release")) for r in rows), "native_success_verified": len(succ)}
    written = [r for r in rows if r["episode_written"]]
    vis = {c: {"mean_fraction_of_steps_object_visible": float(np.mean([r["object_visible_fraction"][c]["all_steps"] for r in written])),
               "mean_fraction_before_grasp": float(np.mean([r["object_visible_fraction"][c]["before_grasp"] for r in written if r["object_visible_fraction"][c]["before_grasp"] is not None])),
               "median_pixels_before_grasp_per_episode": sorted(r["object_visible_fraction"][c]["median_pixels_before_grasp"] for r in written if r["object_visible_fraction"][c]["median_pixels_before_grasp"] is not None)}
           for c in (written[0]["object_visible_fraction"] if written else {})}
    arm_eps = [r for r in written if r["action"]["arm_steps"] > 0]
    act = {"abs_max_over_all_episodes": np.max([r["action"]["abs_max"] for r in written], axis=0).round(4).tolist() if written else None,
           "near_idle_arm_step_fraction_per_episode": sorted(round(r["action"]["near_idle_arm_steps_fraction"], 3) for r in arm_eps),
           "arm_translation_saturated_fraction_max": max((r["action"]["arm_translation_saturated_fraction"] for r in arm_eps), default=None),
           "gripper_switches_per_episode": sorted(r["action"]["gripper_switches"] for r in arm_eps)}
    summary = {"feature": "V2-F002", "dataset": f"traces/v2/{NAME}", "seeds": [SEEDS[0], SEEDS[-1]], "attempts": n, "one_attempt_per_seed_no_retry": True, "horizon_steps": 1050,
               "complete_task_success": len(succ), "extraction_complete": len(ext), "extraction_only_not_counted_as_success": len(ext) - len(succ), "failure_stage_distribution": stages,
               "monitor_stops": [{"seed": r["seed"], **(r["monitor_stop"] or {})} for r in rows if r["monitor_stop"]], "successful_lengths_steps": sorted(r["n_steps"] for r in succ),
               "successful_within_official_750": sum(r["n_steps"] <= 750 for r in succ), "stage_funnel": funnel, "placement_decline_reasons_scenes": decl,
               "extraction_segments_usable_not_task_success": {"count": kx, "yield": kx / n, "interval_95": cix, "episode_lengths_steps": sorted(r["n_steps"] for r in rows if r.get("usable_extraction_segment")),
                                                               "attempts_for_100": [int(np.ceil(100 / cix[1])), int(np.ceil(100 * n / kx)) if kx else None, int(np.ceil(100 / cix[0])) if cix[0] > 0 else None]},
               "object_visibility_by_camera": vis, "action_statistics": act, "collection_parallelism": 4,
               "fully_usable_training_episodes": k, "usable_yield": k / n, "usable_yield_95_interval_clopper_pearson": ci,
               "episodes_written": sum(r["episode_written"] for r in rows), "episodes_valid": sum(bool(r["valid"]) for r in rows), "episodes_invalid": [r["seed"] for r in rows if r["valid"] is False],
               "wall_s": {"mean": float(np.mean(wall)), "median": float(np.median(wall)), "min": float(np.min(wall)), "max": float(np.max(wall)), "sum_process_hours": float(np.sum(wall) / 3600)},
               "storage_bytes": {"total": sum(r["bytes_total"] for r in rows), "mean_per_attempt": float(np.mean([r["bytes_total"] for r in rows])), "mean_training_files_per_usable_episode": float(np.mean([r["bytes_episode"] for r in usable])) if usable else None},
               "frames_in_usable_episodes": sum(r["n_steps"] for r in usable), "required_for_target_successes": need, "cup_models": cups, "distractors": sorted({(r.get("objects") or {}).get("distr", "").split("/")[-2] for r in rows if (r.get("objects") or {}).get("distr")}),
               "video_problems": [{"seed": r["seed"], "videos": r["videos"]} for r in rows if r.get("videos") and not r["videos_ok"]],
               "alignment_problems": [r["seed"] for r in rows if r.get("failed_checks")], "worker_errors": [r["seed"] for r in rows if r["worker_error"]]}
    out = ROOT / "docs/v2_f002"
    out.mkdir(parents=True, exist_ok=True)
    (out / "episodes.json").write_text(json.dumps(rows, indent=1, default=float))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
