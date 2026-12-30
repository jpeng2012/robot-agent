#!/usr/bin/env python3
"""F004 analysis (simulator environment's Python; reads recorded results only, runs no simulation).
  python v2_f004_analysis.py collection <name> <first_seed> <last_seed> <out.json>       expert collection: yield and coverage
  python v2_f004_analysis.py evaluation <planner_name> <rollout_name> <first_seed> <last_seed> <out.json>
Extraction success is the skill outcome; it is never reported as complete-task success."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_dataset as DS  # noqa: E402

ROOT = Path(__file__).resolve().parent
END_PHASE = "cp_extraction"


def interval(k, n, conf=0.95):
    a = (1 - conf) / 2
    return [0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1)), 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))]


def rate(k, n):
    return {"count": k, "of": n, "rate": (k / n) if n else None, "interval_95": interval(k, n) if n else None}


def expert(name, seed):
    """One frozen-planner attempt recorded by the collector."""
    ep = ROOT / "traces/v2" / name / f"seed_{seed}"
    col = json.loads((ep / "collection.json").read_text())
    res, oc = col.get("v1_result") or {}, col.get("outcome") or {}
    g = ep / "grasps" / f"seed_{seed}.json"
    row = {"seed": seed, "split": DS.split_of(seed), "worker_error": col.get("error"), "wall_s": col.get("wall_s"), "n_steps": col.get("n_steps"), "outcome": oc.get("label"), "failure_stage": oc.get("failure_stage"),
           "attempted": bool(oc.get("stages")), "grasp": bool((oc.get("stages") or {}).get("grasp")), "extraction_complete": bool((res.get("extraction") or {}).get("complete")), "complete_task_success": bool(oc.get("success")),
           "monitor_stop": oc.get("stop"), "cup_model": (json.loads(g.read_text()).get("model", "").split("/")[0] or None) if g.exists() else None,
           "retreat_preflight": ((((res.get("integration") or {}).get("phases") or {}).get("retreat") or {}).get("preflight") or {}).get("status"), "episode_written": (ep / "episode.json").exists(),
           "bytes": sum(f.stat().st_size for f in ep.rglob("*") if f.is_file())}
    if not row["episode_written"]:
        return row
    meta, S = DS.load_episode(ep)
    v = DS.validate_episode(ep, check_videos=False)
    row.update({"valid": v["ok"], "failed_checks": [k for k, x in v["checks"].items() if not x], "drawer_location": "A (base x < 2 m)" if S["obs.base_pose"][0, 0] < 2.0 else "B (base x > 2 m)",
                "base_retreat_steps": int((S["action"][:, 11] > 0).sum()), "image_size": meta["cameras"][0]["width"], "frames_recorded": [c["frames"] for c in meta["cameras"]],
                "distractor": (json.loads((ep / "privileged.json").read_text())["object"].get("models") or {}).get("distr", "").split("/")[-2:-1]})
    if row["extraction_complete"]:
        tr = json.loads((ep / "v1_trace.json").read_text())["extraction_trace"]
        cut = max(i for i, r in enumerate(tr) if r["phase"] == END_PHASE) + 1
        mon, ev, stop = DS.RolloutMonitor(), DS.ExtractionEvaluator(tr[0]["cup_low_z"]), None
        for r in tr[:cut]:
            why, _ = mon.update(r, r["grip"])
            stop = stop or why
            ev.update(r)
        n = int(np.max(np.nonzero(S["label.phase"] == meta["phases"].index(END_PHASE))[0])) + 1
        row.update({"segment_steps": n, "evaluator_accepts_expert": ev.success_step is not None, "rollout_monitor_stop_on_expert": stop, "expert_min_carried_cup_clear_m": mon.diag["min_carried_cup_clear_m"],
                    "expert_max_grasp_drift_m": mon.diag["max_grasp_drift_m"], "frames_complete": all(f == meta["n_steps"] + 1 for f in row["frames_recorded"])})
        row["usable_extraction_segment"] = bool(row["valid"] and row["frames_complete"] and S["obs.state_valid"].all() and meta["split"] in DS.TRAINABLE)
    return row


def collection(name, first, last, out):
    rows = [expert(name, s) for s in range(first, last + 1) if (ROOT / "traces/v2" / name / f"seed_{s}" / "collection.json").exists()]
    n = len(rows)
    use = [r for r in rows if r.get("usable_extraction_segment")]
    stage = {}
    for r in rows:
        k = "extraction complete" if r["extraction_complete"] else (r["failure_stage"] or "unknown")
        stage[k] = stage.get(k, 0) + 1
    loc = {}
    for r in rows:
        if r.get("drawer_location"):
            L = loc.setdefault(r["drawer_location"], {"episodes_with_a_step": 0, "usable_segments": 0, "usable_with_base_retreat": 0})
            L["episodes_with_a_step"] += 1
            L["usable_segments"] += int(bool(r.get("usable_extraction_segment")))
            L["usable_with_base_retreat"] += int(bool(r.get("usable_extraction_segment")) and r["base_retreat_steps"] > 0)
    cups = {}
    for r in rows:
        c = cups.setdefault(r["cup_model"] or "not recorded", {"attempts": 0, "usable_segments": 0})
        c["attempts"] += 1
        c["usable_segments"] += int(bool(r.get("usable_extraction_segment")))
    wall = [r["wall_s"] for r in rows if r["wall_s"]]
    k = len(use)
    s = {"feature": "V2-F004", "dataset": f"traces/v2/{name}", "seeds": [first, last], "attempts": n, "extraction_complete": rate(sum(r["extraction_complete"] for r in rows), n), "usable_extraction_segments": rate(k, n),
         "complete_task_success_not_the_target": sum(r["complete_task_success"] for r in rows), "outcome_distribution": stage, "drawer_location": loc,
         "segments_with_base_retreat": sum(r["base_retreat_steps"] > 0 for r in use), "base_mode_steps_in_segments": int(sum(r["base_retreat_steps"] for r in use)),
         "segment_steps": {"total": int(sum(r["segment_steps"] for r in use)), "min": min((r["segment_steps"] for r in use), default=None), "max": max((r["segment_steps"] for r in use), default=None),
                           "over_750": sum(r["segment_steps"] > 750 for r in use)},
         "evaluator_accepts_expert_segments": rate(sum(bool(r.get("evaluator_accepts_expert")) for r in use), k), "rollout_monitor_stops_on_expert_segments": [[r["seed"], r["rollout_monitor_stop_on_expert"]] for r in use if r["rollout_monitor_stop_on_expert"]],
         "cup_models": cups, "invalid_episodes": [r["seed"] for r in rows if r.get("valid") is False], "worker_errors": [r["seed"] for r in rows if r["worker_error"]],
         "wall_s_mean": float(np.mean(wall)) if wall else None, "process_hours": float(np.sum(wall) / 3600) if wall else None, "bytes_total": int(sum(r["bytes"] for r in rows)), "usable_seeds": [r["seed"] for r in use]}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"summary": s, "attempts": rows}, indent=1, default=float))
    print(json.dumps(s, indent=1, default=float))


def category(r):
    """Failure category of one policy rollout."""
    if r["extraction_success"]:
        return "extraction success"
    why = (r.get("stop") or {}).get("reason", "")
    if r["ended_by"] == "monitor_stop":
        for key, name in (("non-target contact", "robot-fixture contact"), ("clearance", "arm or cup clearance"), ("carried cup", "arm or cup clearance"), ("before the grasp", "cup disturbed before the grasp"), ("slip", "in-hand slip"),
                          ("pad contact", "pad loss"), ("cup contact", "cup collision"), ("joint margin", "joint margin"), ("base drift", "base drift"), ("robot-cup", "non-gripper cup contact"), ("policy server", "policy server error")):
            if key in why:
                return "monitor stop: " + name
        return "monitor stop: other"
    return "step limit: " + ("carried, goal not reached" if r["carried"] else "grasped, not carried" if r["grasp_success"] else "no grasp")


def evaluation(planner_name, rollout_name, first, last, out):
    rows = []
    for s in range(first, last + 1):
        e = expert(planner_name, s)
        r = json.loads((ROOT / "traces/v2/rollouts" / rollout_name / f"seed_{s}" / "rollout.json").read_text())
        pol = None if "error" in r else {"extraction_success": bool(r["extraction_success"]), "ended_by": r["ended_by"], "steps": r["steps"], "grasp_success": bool(r["grasp_success"]), "lifted": bool(r["lifted"]), "carried": bool(r["carried"]),
                                         "stop": r["stop"], "category": category(r), "cup_rise_max_m": r["cup_rise_max_m"], "min_arm_clear_m": r["min_arm_clear_m"], "diagnostics": r["diagnostics"], "base_mode_steps": r["base_mode_steps"],
                                         "robot_fixture_contact_steps": r["robot_fixture_contact_steps"], "adapter": r["adapter"], "wall_s": r.get("wall_s")}
        rows.append({"seed": s, "planner": {k: e.get(k) for k in ("outcome", "failure_stage", "attempted", "grasp", "extraction_complete", "evaluator_accepts_expert", "monitor_stop", "segment_steps", "drawer_location", "cup_model", "retreat_preflight", "wall_s")},
                     "policy": pol, "policy_error": r.get("error", "")[-500:] if "error" in r else None})
    ok = [x for x in rows if x["policy"]]
    n = len(ok)
    P = lambda sel: rate(sum(x["policy"]["extraction_success"] for x in sel), len(sel))
    E = lambda sel: rate(sum(x["planner"]["extraction_complete"] for x in sel), len(sel))
    att, solved = [x for x in ok if x["planner"]["attempted"]], [x for x in ok if x["planner"]["extraction_complete"]]
    cats, stops = {}, {}
    for x in ok:
        cats[x["policy"]["category"]] = cats.get(x["policy"]["category"], 0) + 1
    pcat = {}
    for x in ok:
        k = "extraction complete" if x["planner"]["extraction_complete"] else (x["planner"]["failure_stage"] or "unknown")
        pcat[k] = pcat.get(k, 0) + 1
    s = {"feature": "V2-F004", "split": "val", "seeds": [first, last], "scenes": n, "policy_errors": [x["seed"] for x in rows if not x["policy"]],
         "unconditional_extraction_success": {"policy": P(ok), "frozen_planner": E(ok)},
         "on_scenes_the_planner_attempted": {"scenes": len(att), "policy": P(att), "frozen_planner": E(att)},
         "on_scenes_the_planner_extracted": {"scenes": len(solved), "policy": P(solved)},
         "on_scenes_the_planner_did_not_extract": {"scenes": n - len(solved), "policy": P([x for x in ok if not x["planner"]["extraction_complete"]])},
         "paired": {"both": sum(x["policy"]["extraction_success"] and x["planner"]["extraction_complete"] for x in ok), "planner_only": sum((not x["policy"]["extraction_success"]) and x["planner"]["extraction_complete"] for x in ok),
                    "policy_only": sum(x["policy"]["extraction_success"] and not x["planner"]["extraction_complete"] for x in ok), "neither": sum((not x["policy"]["extraction_success"]) and not x["planner"]["extraction_complete"] for x in ok)},
         "grasp_success": {"policy": rate(sum(x["policy"]["grasp_success"] for x in ok), n), "frozen_planner": rate(sum(bool(x["planner"]["grasp"]) for x in ok), n)},
         "policy_cup_lifted": rate(sum(x["policy"]["lifted"] for x in ok), n), "policy_cup_carried_clear": rate(sum(x["policy"]["carried"] for x in ok), n),
         "safety_stops": {"policy": rate(sum(x["policy"]["ended_by"] == "monitor_stop" for x in ok), n), "frozen_planner_monitor_stops": rate(sum(bool(x["planner"]["monitor_stop"]) for x in ok), n),
                          "policy_robot_fixture_contact_episodes": sum(x["policy"]["robot_fixture_contact_steps"] > 0 for x in ok)},
         "policy_outcome_categories": dict(sorted(cats.items(), key=lambda kv: -kv[1])), "planner_outcome_categories": pcat,
         "policy_by_drawer_location": {L: P([x for x in ok if x["planner"]["drawer_location"] == L]) for L in sorted({x["planner"]["drawer_location"] for x in ok if x["planner"]["drawer_location"]})},
         "policy_base_mode_used_episodes": sum(x["policy"]["base_mode_steps"] > 0 for x in ok), "policy_steps_mean": float(np.mean([x["policy"]["steps"] for x in ok])) if ok else None,
         "policy_min_binary_margin": min((x["policy"]["adapter"]["min_binary_margin"] for x in ok if x["policy"]["adapter"]["min_binary_margin"] is not None), default=None)}
    Path(out).write_text(json.dumps({"summary": s, "scenes": rows}, indent=1, default=float))
    print(json.dumps(s, indent=1, default=float))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 5 and a[1] == "collection":
        collection(a[2], int(a[3]), int(a[4]), a[5])
    elif len(a) > 6 and a[1] == "evaluation":
        evaluation(a[2], a[3], int(a[4]), int(a[5]), a[6])
    else:
        sys.exit(__doc__)
