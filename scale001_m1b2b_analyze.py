#!/usr/bin/env python3
"""SCALE001-M1-B2b rollout-variability analysis. Task-seed pairs are the statistical unit; the three rollouts of a pair
are NOT independent scenes. The M1-B2a / 76-of-120 baseline is unchanged and never replaced by repeats.

  python scale001_m1b2b_analyze.py <m1c_queries.json> <out.json>

Rollout 1 = the M1-B2a episode; rollouts 2-3 = M1-B2b. First failed subgoal = the earliest post-event query (M1-C
query set, privileged evaluation-only ground truth) whose state at q1 is 'violated'; turn_switch uses the
oracle-event articulation query."""
import glob
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import beta

S = "/home/user/workspace/robot_policy/external/scale001/out"
R = "/home/user/workspace/robot_policy/robot-agent"
TASKS = ("hanging_mug", "handover_block", "turn_switch", "place_empty_cup", "stack_blocks_three", "stamp_seal")
SEEDS = (3111, 3113, 3116, 3118)


def cp(k, n):
    return [round(float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0, 3), round(float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0, 3)]


def main(qpath, out):
    D = json.load(open(qpath))
    EP = {(e["task"], e["seed"], e["rollout"]): e for e in D["episodes"]}
    Q = defaultdict(list)
    for q in D["queries"]:
        Q[q["episode_id"]].append(q)
    pairs, summary = {}, defaultdict(list)
    for t in TASKS:
        for s in SEEDS:
            rows = []
            for k in (1, 2, 3):
                e = EP.get((t, s, k))
                if e is None:
                    rows.append({"rollout": k, "missing": True})
                    continue
                steps = [json.loads(l) for l in open(f"{e['rec']}/steps.jsonl")]
                St = np.array([x["state"] for x in steps])
                P = [json.loads(l) for l in open(e["priv"])]
                rec0 = next(x for x in P[1:] if x.get("step") == 0)
                qs = sorted([q for q in Q[e["episode_id"]] if q["boundaries_after_event"] == 1 and q["gt"].get("state") == "violated"], key=lambda q: (q["event_step"], q["qid"]))
                ff = qs[0] if qs else None
                ge = e["grip_events"]
                rows.append({"rollout": k, "source": e["source"], "success": e["success"], "steps": e["steps"], "policy_seed": e.get("policy_seed"),
                             "first_failed_subgoal": None if ff is None else {"category": ff["category"], "relation": ff["relation"], "event_step": ff["event_step"], "event": f"{ff['event_arm']} {ff['event_kind']}"},
                             "first_close": next((g["step"] for g in ge if g["kind"] == "close"), None), "first_open": next((g["step"] for g in ge if g["kind"] == "open"), None),
                             "n_gripper_events": len(ge), "_St": St, "_obj0": rec0["objects"], "_art0": rec0["articulations"],
                             "layer1_relations_at_end": {r: v["at_end"] for r, v in e["layer1_relations"].items()}, "contacts_available": e["contacts_available"]})
            ok = [r for r in rows if not r.get("missing")]
            base = ok[0] if ok and ok[0]["rollout"] == 1 else None
            for r in ok:                                     # scene identity and trajectory divergence vs rollout 1
                if base is not None and r is not base:
                    r["scene_identical_to_rollout1"] = r["_obj0"] == base["_obj0"] and r["_art0"] == base["_art0"]
                    n = min(len(r["_St"]), len(base["_St"]))
                    d = np.abs(r["_St"][:n] - base["_St"][:n]).max(1)
                    r["state_step0_identical"] = bool(d[0] == 0)
                    r["first_step_commanded_state_differs"] = int(np.argmax(d > 0)) if (d > 0).any() else None
                    r["first_step_divergence_gt_0p05rad"] = int(np.argmax(d > 0.05)) if (d > 0.05).any() else None
                    r["max_abs_commanded_state_diff_first_200"] = round(float(d[:200].max()), 4)
            for r in ok:
                for k_ in ("_St", "_obj0", "_art0"):
                    r.pop(k_, None)
            succ = [r["success"] for r in ok]
            ffs = [None if r["first_failed_subgoal"] is None else (r["first_failed_subgoal"]["category"], r["first_failed_subgoal"]["relation"]) for r in ok if not r["success"]]
            fsteps = [r["first_failed_subgoal"]["event_step"] for r in ok if not r["success"] and r["first_failed_subgoal"]]
            sst = [r["steps"] for r in ok if r["success"]]
            p = {"task": t, "seed": s, "rollouts": rows, "n": len(ok), "successes": sum(succ), "unanimous": len(set(succ)) == 1 and len(ok) == 3,
                 "baseline_outcome_rollout1": base["success"] if base else None,
                 "first_failed_subgoal_same_across_failed_rollouts": (len(set(ffs)) == 1) if len(ffs) >= 2 else None,
                 "first_failure_event_step_spread": (max(fsteps) - min(fsteps)) if len(fsteps) >= 2 else None,
                 "success_step_spread": (max(sst) - min(sst)) if len(sst) >= 2 else None,
                 "first_close_spread": (lambda v: max(v) - min(v) if len(v) >= 2 else None)([r["first_close"] for r in ok if r["first_close"] is not None]),
                 "first_open_spread": (lambda v: max(v) - min(v) if len(v) >= 2 else None)([r["first_open"] for r in ok if r["first_open"] is not None])}
            pairs[f"{t}|{s}"] = p
            summary[t].append(p)
    per_task, allp = {}, []
    for t, ps in summary.items():
        full = [p for p in ps if p["n"] == 3]
        allp += full
        ks = [p["successes"] for p in full]
        pi = np.array([k / 3 for k in ks])
        per_task[t] = {"pairs_with_3_rollouts": len(full), "rollout_successes": f"{sum(ks)}/{3 * len(full)}", "unanimous_pairs": sum(p["unanimous"] for p in full),
                       "unanimous_share_ci95_exact": cp(sum(p["unanimous"] for p in full), len(full)) if full else None,
                       "k_of_3": [p["successes"] for p in full], "between_pair_var_of_pair_rate": round(float(pi.var()), 3) if len(pi) else None,
                       "mean_within_pair_bernoulli_var": round(float(np.mean(pi * (1 - pi))), 3) if len(pi) else None,
                       "rollout1_outcomes": [p["baseline_outcome_rollout1"] for p in full],
                       "repeat_success_rate_rollouts_2_3": f"{sum(r['success'] for p in full for r in p['rollouts'] if r['rollout'] > 1)}/{2 * len(full)}"}
    # pairwise discordance between two rollouts of the same pair (null flip rate for single-rollout paired comparisons)
    disc = []
    for p in allp:
        o = [r["success"] for r in p["rollouts"]]
        disc.append(np.mean([o[a] != o[b] for a, b in ((0, 1), (0, 2), (1, 2))]))
    d = float(np.mean(disc)) if disc else None
    k_un = sum(p["unanimous"] for p in allp)
    overall = {"pairs_with_3_rollouts": len(allp), "unanimous_pairs": k_un, "mixed_pairs": len(allp) - k_un, "unanimous_share_ci95_exact": cp(k_un, len(allp)) if allp else None,
               "all_success_pairs": sum(p["successes"] == 3 for p in allp), "all_failure_pairs": sum(p["successes"] == 0 for p in allp),
               "rollout_successes_all_72": f"{sum(p['successes'] for p in allp)}/{3 * len(allp)}",
               "rollout1_successes_these_pairs": sum(bool(p["baseline_outcome_rollout1"]) for p in allp),
               "repeat_rollouts_2_3_successes": sum(r["success"] for p in allp for r in p["rollouts"] if r["rollout"] > 1),
               "mean_pairwise_discordance_same_policy": round(d, 3) if d is not None else None,
               "single_rollout_agrees_with_pair_majority": round(float(np.mean([r["success"] == (p["successes"] >= 2) for p in allp for r in p["rollouts"]])), 3) if allp else None,
               "scene_identical_to_rollout1_all": all(r.get("scene_identical_to_rollout1", True) for p in allp for r in p["rollouts"]),
               "first_failed_subgoal_consistent_pairs": sum(p["first_failed_subgoal_same_across_failed_rollouts"] is True for p in allp),
               "first_failed_subgoal_inconsistent_pairs": sum(p["first_failed_subgoal_same_across_failed_rollouts"] is False for p in allp)}
    if d is not None:                                        # McNemar-style implication for a 60-pair single-rollout comparison
        n = 60
        exp_disc = n * d
        overall["single_rollout_paired_comparison_note"] = (f"two identical policies disagree on a pair with probability ~{d:.2f}; on {n} pairs ~{exp_disc:.0f} discordant pairs are expected under no effect "
                                                            f"(split evenly); an arm comparison on single rollouts must therefore exceed this flip noise")
    json.dump({"note": "task-seed pairs are the unit; repeats reported separately; baseline 76/120 unchanged", "overall": overall, "per_task": per_task, "pairs": pairs}, open(out, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(overall, indent=1))
    for t, v in per_task.items():
        print(t, v["k_of_3"], v["rollout1_outcomes"], v["unanimous_pairs"])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
