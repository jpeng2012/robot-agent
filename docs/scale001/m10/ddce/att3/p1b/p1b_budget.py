#!/usr/bin/env python3
"""ATT3-P1b resource estimate from archived P1a attempt-2 timings (CPU; no simulator; prints JSON).

  python3 p1b_budget.py         the GPU-worker-hour and API estimates of the proposed plan and the reduced options

Basis (all measured in P1a attempt 2 on the RTX 4090, one worker):
  overhead per refusal  = row seconds - executed branch seconds (regeneration of the episode to S, capture, the frozen
                          deferred diagnosis, decision checks); scaled to the unexposed cases by their archived episode
                          seconds (overhead / episode seconds, P1a median ratio)
  executed branch run   = mean (and max) of the executed (non-alias) P1a branch runs' own seconds
  startup               = (RUN.json wall - sum of row seconds) / rows
  early-site arm        = one full deployed episode (startup + the archived episode seconds) per arm and repeat
  G decision planning    = per artifact and case, the decision check's planning (sandbox run + p1b_apply searches
                          + the deployed planner): not measured for G. Anchor: P1a's library decisions at S took
                          planning_s mean 3.2 s (B1) / 3.8 s (B13), max 15.2 / 26.0 s (repeat-1 decisions, 20 refusals);
                          G adds the sandbox and the p1b_apply searches, so G_PLAN_S = 10 s expected, 60 s upper per
                          artifact-case (an assumption; the hard bound is two 60 s planner timeouts = 120 s)
Executed fraction: expected = P1a's executed share of arm runs (aliases, unavailable plans cost about nothing);
upper = every arm run executes. API: the session caps are hard limits (cold-bound guard), so the cap is the bound.

Remediation (R-10, F11): the caps come from the session configuration (core attempt 2: $16.20 per session, $64.80 stage); the final
round adds the two host-search controls (K_HS, K_HX: two more planning arms); every early episode is counted in full
(an artifact that declines still runs the whole deployed episode: no executed-fraction discount) and adds its own
generated decision at the episode's first plan (G_PLAN_S per episode, since every early repeat decides afresh); the estimate is
split into A (core: export, development rounds, final refusal-time round) and B (the separate early phase)."""
import glob
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1A_OUT = HERE.parent / "p1a" / "attempt2" / "outputs"
sys.path.insert(0, str(HERE))

REPEATS = 3
SESSIONS = 4                                                            # 2 per condition (B, C), decision D3
ROUNDS = 4                                                              # development submission rounds per session
LIBRARY_ARMS = 5                                                        # C1, C2, B1, B3, B13
EARLY_CONTROLS = 3                                                      # C0e, B3e, TOLe
HOST_CONTROLS = 2                                                       # K_HS, K_HX (final round only; R-07)
PREDECESSORS = SESSIONS                                                 # at most one changed predecessor per session: per revision round (2..4) and per pinned artifact
DEAD_ENDS = ("distinct_crowded_570205@clean", "similar_crowded_561207@nominal", "similar_swap_571002@clean",
             "distinct_cycle_560108@clean", "twin_crowded_572205@nominal", "distinct_cycle_560102@nominal")
G_PLAN_S = {"expected": 10.0, "upper": 60.0}                          # assumption anchored on P1a's library planning_s
CAP_GPU_H = 12.0                                                        # hard cap, one worker (approved 2026-12-21; planning target 8.95 h)
import p1b_session as _SE  # noqa: E402
CAP_SESSION_USD, CAP_STAGE_USD = _SE.CFG["max_cost_usd"], _SE.D18["stage_usd"]   # D18 (never restated here)


STARTUP_FIXED_S = 13.0                                                  # a fixed per-process allowance when no development process is recorded


def p1a():
    rows = [json.loads(line) for f in sorted(glob.glob(str(P1A_OUT / "w*_P1A.jsonl"))) for line in open(f) if line.strip()]
    run = json.loads((P1A_OUT / "RUN.json").read_text()) if (P1A_OUT / "RUN.json").exists() else {}
    execd, total, over, ratio = [], 0, {}, []
    for r in rows:
        b = 0.0
        for arm, reps in r["branches"]["refusal"]["runs"].items():
            for x in reps.values():
                total += 1
                if x.get("executed") and not x.get("alias_of"):
                    s = float((x.get("cost") or {}).get("seconds") or 0.0)
                    execd.append(s)
                    b += s
        over[r["key"]] = float(r["seconds"]) - b
    return rows, run, execd, total, over


def estimate(panel_independent=False, pan=None):
    """`panel_independent` (Codex D4/D5, the pre-pin forecast): read nothing case-specific outside the development
    panel. The P1a rows, the overhead ratio and every per-case time come from development cases only; the final
    round's regression and unexposed cases are costed as their FIXED counts times the mean development case. Hidden
    case identities and archived durations then cannot change the estimate (tested). `pan`: the panels (tests)."""
    import p1b_panels as PN
    rows, run, execd, total, over = p1a()
    pan = pan or PN.load()["panels"]
    if panel_independent:
        devk = {e["key"] for e in pan["development"]}
        rows = [r for r in rows if r["key"] in devk]
        over = {k: v for k, v in over.items() if k in devk}
        execd = [float((x.get("cost") or {}).get("seconds") or 0.0) for r in rows for reps in r["branches"]["refusal"]["runs"].values()
                 for x in reps.values() if x.get("executed") and not x.get("alias_of")]
        total = sum(len(reps) for r in rows for reps in r["branches"]["refusal"]["runs"].values())
        ep = {e["key"]: float(e["archived"]["episode_seconds"]) for e in pan["development"]}
    else:
        ep = {e["key"]: float(e["archived"]["episode_seconds"]) for v in pan.values() for e in v}
    ratio = statistics.median(over[k] / ep[k] for k in over if k in ep)
    if panel_independent:                                               # per development PROCESS: its seconds less its row's (Neon C1,
        sec = {r["list_index"]: float(r["seconds"]) for r in rows}     # Codex D4): no aggregate over hidden cases is read
        per = [float(p["seconds"]) - sec[p["first"]] for p in run.get("processes") or []
               if p.get("first") in sec and int(p.get("n") or 1) == 1 and isinstance(p.get("seconds"), (int, float))]
        startup = max(0.0, statistics.mean(per)) if per else STARTUP_FIXED_S
    else:
        wall = None
        for k in ("worker_seconds", "wall_s"):
            if isinstance(run.get(k), (int, float)):
                wall = float(run[k])
        startup = max(0.0, (wall - sum(float(r["seconds"]) for r in rows)) / len(rows)) if wall else STARTUP_FIXED_S
    mean_x, max_x = statistics.mean(execd), max(execd)
    frac = len(execd) / total

    def ov(k):
        if panel_independent and k not in ep:                          # a non-development case: the mean development case
            return statistics.mean(ov(d) for d in ep)
        return over.get(k, ratio * ep[k])

    def refusal_round(keys, arms, executed_fraction, g_arms=0, g_plan=0.0):
        return sum(startup + ov(k) + REPEATS * (1 + arms * executed_fraction) * mean_x + g_arms * g_plan for k in keys)

    def early(keys, arms, g_plan=0.0):
        return sum(arms * REPEATS * (startup + ep[k] + g_plan) for k in keys)   # each episode decides at its own first plan
    dev = [e["key"] for e in pan["development"]]
    if panel_independent:                                               # fixed counts only (no identities)
        allk = dev + [f"regression#{i}" for i in range(len(pan["regression"]))] + [f"unexposed#{i}" for i in range(len(pan["unexposed"]))]
    else:
        allk = dev + [e["key"] for e in pan["regression"]] + [e["key"] for e in pan["unexposed"]]
    parts = {}
    for name, f in (("expected", frac), ("upper", 1.0)):
        p = {"round0_export_h": sum(startup + ov(k) for k in dev) / 3600,
             "development_round_h": refusal_round(dev, SESSIONS, f, SESSIONS, G_PLAN_S[name]) / 3600,
             "final_h": refusal_round(allk, LIBRARY_ARMS + SESSIONS + HOST_CONTROLS, f, SESSIONS + HOST_CONTROLS, G_PLAN_S[name]) / 3600,
             # same-row predecessor re-execution: one more generated arm per revision on a capture that is already paid
             # for (no episode, start-up or overhead of its own); a maximum (round 1, an unrevised or identical
             # resubmission and a gap report add none)
             "predecessor_round_h": sum(PREDECESSORS * (REPEATS * f * mean_x + G_PLAN_S[name]) for _ in dev) / 3600,
             "predecessor_final_h": sum(PREDECESSORS * (REPEATS * f * mean_x + G_PLAN_S[name]) for _ in allk) / 3600,
             "early_controls_h": early([k for k in DEAD_ENDS if k in ep], EARLY_CONTROLS) / 3600,
             "early_g_h": early([k for k in DEAD_ENDS if k in ep], SESSIONS, G_PLAN_S[name]) / 3600}   # every G episode in full (F11), plus its generated decision
        p["dev_rounds_h"] = ROUNDS * p["development_round_h"] + (ROUNDS - 1) * p["predecessor_round_h"]
        p["early_h"] = p["early_controls_h"] + p["early_g_h"]
        parts[name] = {k: round(v, 3) for k, v in p.items()}
    split = {}
    for name, p in parts.items():
        a = p["round0_export_h"] + p["dev_rounds_h"] + p["final_h"] + p["predecessor_final_h"]
        split[name] = {"A_core_h": round(a, 2), "B_early_h": round(p["early_h"], 2), "A_plus_B_h": round(a + p["early_h"], 2),
                       "A_fits_cap": a <= CAP_GPU_H, "A_plus_B_fits_cap": a + p["early_h"] <= CAP_GPU_H}
    up = split["upper"]
    rec = ("core only (2026-12-20 scope): A is the experiment; B (earlier intervention) is DEFERRED, reported for "
           "information only and outside the core GO, completion conditions and resource accounting")
    del up
    return {"basis": {"p1a_rows": len(rows), "executed_branch_runs": len(execd), "arm_runs": total, "executed_fraction": round(frac, 3),
                      "executed_branch_mean_s": round(mean_x, 2), "executed_branch_max_s": round(max_x, 2), "startup_s": round(startup, 1),
                      "overhead_per_p1a_refusal_s": {"median": round(statistics.median(over.values()), 1), "max": round(max(over.values()), 1)},
                      "overhead_to_episode_seconds_ratio_median": round(ratio, 3),
                      "early_episode_seconds": {k: ep[k] for k in DEAD_ENDS if k in ep}, "g_decision_planning_s_assumed": G_PLAN_S,
                      "panel_independent": panel_independent,
                      "early_episodes": len(DEAD_ENDS) * REPEATS * (EARLY_CONTROLS + SESSIONS)},
            "components": parts, "split_gpu_worker_hours": split, "recommendation": rec,
            "rounds": {"development_round_h": parts["expected"]["development_round_h"],
                       "predecessor_round_h": parts["expected"]["predecessor_round_h"],
                       "final_h": round(parts["expected"]["final_h"] + parts["expected"]["predecessor_final_h"], 3),
                       "early_h": parts["expected"]["early_h"]},
            "options_gpu_worker_hours": {n: {"A_core": s["A_core_h"], "B_early": s["B_early_h"], "A_plus_B": s["A_plus_B_h"]} for n, s in split.items()},
            "cap_gpu_worker_hours": CAP_GPU_H,
            "api": {"sessions": SESSIONS, "cap_per_session_usd": CAP_SESSION_USD, "cap_total_usd": SESSIONS * CAP_SESSION_USD, "stage_cap_usd": CAP_STAGE_USD,
                    "note": "the per-session cap is enforced before every request with the cold bound (no cache assumed, full max_tokens); "
                            "see p1b_api_budget for the simulated spend"},
            "not_counted": ["CPU plan_check calls (local, no GPU)", "reviewer and analysis time", "a re-run after an infrastructure incident"]}


if __name__ == "__main__":
    print(json.dumps(estimate(), indent=1))
