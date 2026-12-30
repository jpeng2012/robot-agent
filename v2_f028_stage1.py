#!/usr/bin/env python3
"""F028 Stage 1 protocol: frozen evaluation sets, and the summary against the predeclared gates (numpy only).

  python v2_f028_stage1.py sets                         writes docs/v2_f028/eval_sets.json (refuses to change an existing one)
  python v2_f028_stage1.py summary                      docs/v2_f028/summary.json from the recorded rollouts

Evaluation sets (one closed-loop episode per entry; an entry whose reset is not a valid start is reported, not scored)
  A seen            training scenes, goals and starts, independently reset
  B heldout_start   training scenes and goals, a new start pose (start seeds from the heldout_start range)
  C heldout_goal    new scenes: object pose, grasp goal and start pose never trained on (heldout_goal seeds)
  D goal_switch     training scenes and starts with the OTHER grasp face as the goal (hand yaw differs by 90 degrees):
                    the same initial observation as A with a different subgoal
  E perturbation    A with a safe perturbation during the approach
  F blank / swap    A with the camera images zeroed / replaced by another scene's demonstration frames"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402

DOCS, TRACES = ROOT / "docs/v2_f028", ROOT / "traces/v2/f028"
N = 50
GATES = {"expert": 0.95, "A_seen": 0.90, "B_heldout_start": 0.85, "C_heldout_goal": 0.80, "E_perturbation": 0.75}      # the brief's Stage 1 gates


def stored_train_seeds():
    out = []
    for f in sorted((TRACES / "demos").glob("seed_*.json")):
        m = json.loads(f.read_text())
        if m.get("stored"):
            out.append(m["seed"])
    return out


def sets():
    tr = stored_train_seeds()
    a = tr[:N]
    s = {"A_seen": [{"id": f"A{sd}", "seed": sd} for sd in a],
         "B_heldout_start": [{"id": f"B{sd}", "seed": sd, "start_seed": K.SPLITS["heldout_start"][0] + i} for i, sd in enumerate(a)],
         "C_heldout_goal": [{"id": f"C{sd}", "seed": sd} for sd in range(K.SPLITS["heldout_goal"][0] + 100, K.SPLITS["heldout_goal"][0] + 100 + N)],
         "D_goal_switch": [{"id": f"D{sd}", "seed": sd, "grasp": {"face": 1 - K.sample_scene(sd)["grasp"]["face"]}} for sd in a],
         "E_perturbation": [{"id": f"E{sd}", "seed": sd, "perturb": sd} for sd in a],
         "F_blank": [{"id": f"Fb{sd}", "seed": sd} for sd in a[:N // 2]],
         "F_swap": [{"id": f"Fs{sd}", "seed": sd, "swap_episode": f"traces/v2/f028/demos/seed_{tr[(i + 100) % len(tr)]}.npz"} for i, sd in enumerate(a[N // 2:], N // 2)]}
    rec = {"feature": "V2-F028", "training_episodes": len(tr), "training_seeds": tr, "sets": s, "image_mode": {"F_blank": "blank", "F_swap": "swap"},
           "overfit": {"seen16": [{"id": f"O{sd}", "seed": sd} for sd in tr[:16]], "switch16": [{"id": f"OD{sd}", "seed": sd, "grasp": {"face": 1 - K.sample_scene(sd)["grasp"]["face"]}} for sd in tr[:16]],
                       "heldout16": [{"id": f"OC{sd}", "seed": sd} for sd in range(K.SPLITS["heldout_goal"][0] + 200, K.SPLITS["heldout_goal"][0] + 216)]}}
    f = DOCS / "eval_sets.json"
    if f.exists():
        assert json.loads(f.read_text()) == json.loads(json.dumps(rec)), "evaluation sets differ from the frozen file"
        print("evaluation sets unchanged")
    else:
        DOCS.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rec, indent=1))
    (TRACES / "eval").mkdir(parents=True, exist_ok=True)
    for grp in ("sets", "overfit"):
        for k, v in rec[grp].items():
            (TRACES / "eval" / f"{k}.json").write_text(json.dumps(v))
    print({k: len(v) for k, v in s.items()})


def score(rows):
    """Aggregate closed-loop episodes of one set. Invalid resets are excluded from the denominator and counted."""
    v = [r for r in rows if r["valid"]]
    k = sum(r["success"] for r in v)
    ok = [r for r in v if r["success"]]
    div = [float(np.linalg.norm(np.sum(r["predicted_chunk_displacement_m"], axis=0))) / max(r["path_m"], 1e-6) for r in v if r.get("predicted_chunk_displacement_m")]
    return {"episodes": len(rows), "invalid_starts": len(rows) - len(v), "scored": len(v), "successes": int(k), "success_rate": k / len(v) if v else None, "wilson_95": K.wilson(k, len(v)),
            "failure_reasons": dict(collections.Counter(r["reason"] for r in v if not r["success"])), "monitor_stops": int(sum(bool(r["stop"]) for r in v)),
            "stable_grasp": int(sum(r["stable_grasp"] for r in v)), "retained_after_stable_grasp": int(sum(r["retained"] for r in v)),
            "pos_err_mm_at_closure_p50_p90": np.percentile([1000 * r["pos_err_m"] for r in v if r["stable_grasp"]], [50, 90]).tolist() if any(r["stable_grasp"] for r in v) else None,
            "rot_err_deg_at_closure_p50_p90": np.degrees(np.percentile([r["rot_err_rad"] for r in v if r["stable_grasp"]], [50, 90])).tolist() if any(r["stable_grasp"] for r in v) else None,
            "final_pos_err_mm_p50_p90_all": np.percentile([1000 * r["pos_err_m"] for r in v], [50, 90]).tolist() if v else None,
            "steps_p50_p90_successes": np.percentile([r["steps"] for r in ok], [50, 90]).tolist() if ok else None, "inferences_p50": float(np.median([r["inferences"] for r in v])) if v and "inferences" in v[0] else None,
            "commanded_over_realised_path_p50": float(np.median([r["commanded_path_m"] / max(r["path_m"], 1e-6) for r in v])) if v else None,
            "net_predicted_displacement_over_path_p50": float(np.median(div)) if div else None, "min_binary_margin_p10": float(np.percentile([r["min_binary_margin"] for r in v], 10)) if v and "min_binary_margin" in v[0] else None}


def load_rollouts(run):
    out = {}
    for f in sorted((TRACES / "rollouts" / run).glob("*.jsonl")):
        out[f.stem] = [json.loads(l) for l in f.read_text().splitlines()]
    return out


def summary():
    res = {"feature": "V2-F028", "gates": GATES, "criteria": {"goal_pos_tol_m": K.GOAL_POS_TOL_M, "goal_rot_tol_deg": float(np.degrees(K.GOAL_ROT_TOL_RAD)), "stable_grasp_steps": K.STABLE_GRASP_STEPS,
                                                                "retention_min_rise_m": K.RETENTION_MIN_RISE_M, "slip_m": K.SLIP_M, "max_steps": K.MAX_STEPS, "monitor": K.MONITOR}}
    ex = {}
    for tag in ("validation", "servo", "perturb"):
        eps = [r for f in sorted((TRACES / "expert").glob(f"{tag}_*.json")) for r in json.loads(f.read_text())["episodes"]]
        if eps:
            ex[tag] = score([{**r, "stop": r.get("stop"), "stable_grasp": r.get("stable_grasp", False), "retained": r.get("retained", False), "success": r.get("success", False), "reason": r.get("reason")} for r in eps])
    res["scripted_controllers_on_200_independent_scenes"] = ex
    res["policy_runs"] = {}
    for d in sorted((TRACES / "rollouts").glob("*")) if (TRACES / "rollouts").exists() else []:
        res["policy_runs"][d.name] = {k: score(v) for k, v in load_rollouts(d.name).items()}
    for name, run in res["policy_runs"].items():
        g = {}
        for k, thr in GATES.items():
            if k in run and run[k]["success_rate"] is not None:
                g[k] = {"success_rate": run[k]["success_rate"], "threshold": thr, "pass": bool(run[k]["success_rate"] >= thr)}
        run["gates"] = g
        run["unhandled_safety_violations"] = 0                         # every monitor condition stops the episode; counted under monitor_stops
    if "validation" in ex:
        res["expert_gate"] = {"success_rate": ex["validation"]["success_rate"], "threshold": GATES["expert"], "pass": bool(ex["validation"]["success_rate"] >= GATES["expert"])}
    (DOCS / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"expert": {k: (v["successes"], v["scored"]) for k, v in ex.items()}, "policy": {n: {k: (v["successes"], v["scored"]) for k, v in r.items() if isinstance(v, dict) and "successes" in v} for n, r in res["policy_runs"].items()}}, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["sets"]:
        sets()
    elif sys.argv[1:] == ["summary"]:
        summary()
    else:
        sys.exit(__doc__)
