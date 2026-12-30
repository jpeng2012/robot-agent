#!/usr/bin/env python3
"""ARL000 study side: the summary of the feasibility runs. FEASIBILITY ONLY; nothing is trained or adopted.

  python arl000_study.py summary     docs/agent_rl/arl000/summary.json (and scenarios.json, a copy of the suite)

Inputs (traces/agent_rl/arl000): plan/*.jsonl (plan-level analysis in the planner's model), compose/b2_*.jsonl and
compose/expert_*.jsonl (closed loop, conditions once and replan on identical resets and information), bench/ (the
unchanged F063/B2 system at one and two workers), and F067's recorded end-to-end job of B2 (three workers)."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT, TR = ROOT / "docs" / "agent_rl" / "arl000", ROOT / "traces" / "agent_rl" / "arl000"
BOOT, SEED = 10000, 1000
BUDGETS = [10000, 50000, 100000]                                        # high-level decisions


def _rows(pattern):
    return [json.loads(x) for f in sorted(TR.glob(pattern)) for x in f.read_text().splitlines() if x.strip()]


def done(e, t=None):
    return bool(e.get("valid") and e.get("complete") and e.get("within_budget", True))


def paired(x, y, rng=None):
    """Mean difference in points of two 0/1 vectors over the same scenarios, scenario bootstrap."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = np.random.default_rng(SEED)
    idx = r.integers(0, len(x), (BOOT, len(x)))
    d = (x[idx] - y[idx]).mean(1) * 100
    return {"n": int(len(x)), "x_percent": float(x.mean() * 100), "y_percent": float(y.mean() * 100), "difference_points": float((x - y).mean() * 100), "low": float(np.percentile(d, 2.5)), "high": float(np.percentile(d, 97.5)),
            "x_only": int(((x == 1) & (y == 0)).sum()), "y_only": int(((x == 0) & (y == 1)).sum())}


def plan_level(rows):
    v = [r for r in rows if r.get("valid")]
    out = {"scenarios": len(rows), "valid": len(v)}
    for key in ("f047", "reference"):
        s = [r for r in v if r[key]["action"] == "SELECT"]
        out[key] = {"solved": len(s), "abstained": Counter(r[key].get("reason") for r in v if r[key]["action"] != "SELECT"), "median_nodes": float(np.median([r[key]["nodes"] for r in v])), "max_nodes": int(max(r[key]["nodes"] for r in v)),
                    "median_planning_s": float(np.median([r[key]["planning_s"] for r in v])), "max_planning_s": float(max(r[key]["planning_s"] for r in v)),
                    "moves_minus_structure_bound": Counter(int(r[key]["moves"] - r["min_moves_structure"]) for r in s)}
    out["same_length_when_both_solve"] = int(sum(r["f047"]["moves"] == r["reference"]["moves"] for r in v if r["f047"]["action"] == r["reference"]["action"] == "SELECT"))
    dec = [d for r in v for d in r.get("decisions", [])]
    frac = lambda d, k: d[k] / max(1, d["feasible_actions"])            # noqa: E731
    out["decisions"] = {"per_scenario_mean": float(np.mean([len(r.get("decisions", [])) for r in v])), "total": len(dec),
                        "feasible_actions_median": float(np.median([d["feasible_actions"] for d in dec])), "all_actions_median": float(np.median([d["all_actions"] for d in dec])),
                        "mean_fraction_of_feasible_actions": {k: float(np.mean([frac(d, k) for d in dec])) for k in ("shortest", "longer", "dead end within the budget")},
                        "with_a_dead_end": int(sum(d["dead end within the budget"] > 0 for d in dec)), "with_exactly_one_shortest_action": int(sum(d["shortest"] == 1 for d in dec)),
                        "first_decision_fraction_shortest": float(np.mean([frac(r["decisions"][0], "shortest") for r in v if r.get("decisions")])),
                        "goal_move_available_and_shortest": int(sum(any(k.endswith(":goal") and "shortest" in c for k, c in d["object_choices"].items()) for d in dec)),
                        "goal_move_available": int(sum(any(k.endswith(":goal") for k in d["object_choices"]) for d in dec)), "unresolved_searches": int(sum(d["unresolved"] for d in dec))}
    for name in ("random", "greedy"):
        s = [r[name] for r in v if name in r]
        out[name] = {"scenarios": len(s), "mean_solved_percent": float(np.mean([x["solved"] / x["rollouts"] for x in s]) * 100), "scenarios_solved_in_at_least_90_percent": int(sum(x["solved"] >= 0.9 * x["rollouts"] for x in s)),
                     "scenarios_never_solved": int(sum(x["solved"] == 0 for x in s)), "mean_moves_when_solved": float(np.mean([x["mean_moves_when_solved"] for x in s if x["mean_moves_when_solved"]])) if any(x["mean_moves_when_solved"] for x in s) else None}
    out["by_kind"] = {f"{k}{n}": {"greedy_solved_percent": float(np.mean([r["greedy"]["solved"] for r in v if r["kind"] == k and r["n"] == n and "greedy" in r])) if any(r["kind"] == k and r["n"] == n and "greedy" in r for r in v) else None,
                                  "reference_moves": sorted({r["reference"]["moves"] for r in v if r["kind"] == k and r["n"] == n})}
                      for k, n in sorted({(r["kind"], r["n"]) for r in v})}
    out["model_speed"] = {"move_checks_per_s_median": float(np.median([r["move_checks"] / max(1e-9, r["analysis_s"]) for r in v])), "reset_s_median": float(np.median([r["reset_s"] for r in v]))}
    return out


def closed_loop(rows, ref_moves):
    ok = [r for r in rows if all(e.get("valid") and e.get("reset_identical", True) for e in r["conditions"].values())]
    out = {"scenarios": len(rows), "valid_in_both": len(ok)}
    for c in ("once", "replan"):
        E = [r["conditions"][c] for r in ok]
        mv = [m for e in E for m in e["moves"]]
        out[c] = {"complete_within_budget": int(sum(done(e) for e in E)), "ends": Counter(e.get("end") for e in E), "moves_mean": float(np.mean([len(e["moves"]) for e in E])), "steps_mean": float(np.mean([e["steps"] for e in E])),
                  "replans": int(sum(e["replans"] for e in E)), "episodes_with_a_replan": int(sum(e["replans"] > 0 for e in E)), "replans_that_found_a_sequence": int(sum(d.get("found", False) for e in E for d in e["decisions"] if d["kind"] == "replan")),
                  "decisions_per_episode_mean": float(np.mean([len(e["plans"]) + len(e["moves"]) for e in E])),
                  "moves_executed": len(mv), "moves_completed": int(sum(bool(m["complete"]) for m in mv)), "monitor_stops": int(sum(bool(m["stop"]) for m in mv)),
                  "move_failures": Counter(((m.get("skill_b") or {}).get("reason") or m.get("stop") or "no stable grasp") for m in mv if not m["complete"]),
                  "extra_moves_when_complete": Counter(int(len(e["moves"]) - ref_moves[r["id"]]) for r, e in zip(ok, E) if done(e) and ref_moves.get(r["id"])),
                  "steps_per_move_mean": float(np.mean([m["steps"] for m in mv])) if mv else None, "steps_per_move_sd": float(np.std([m["steps"] for m in mv])) if mv else None,
                  "placement_xy_err_mm_median": float(np.median([m["skill_b"]["final_xy_err_m"] for m in mv if m.get("skill_b") and m["skill_b"].get("final_xy_err_m") is not None]) * 1000) if mv else None}
    x, y = [done(r["conditions"]["replan"]) for r in ok], [done(r["conditions"]["once"]) for r in ok]
    out["replan_minus_once"] = paired(x, y)
    out["by_n"] = {str(n): {"scenarios": int(sum(r["n"] == n for r in ok)), "once": int(sum(done(r["conditions"]["once"]) for r in ok if r["n"] == n)), "replan": int(sum(done(r["conditions"]["replan"]) for r in ok if r["n"] == n))} for n in (4, 5)}
    out["by_kind"] = {k: {"scenarios": int(sum(r["kind"] == k for r in ok)), "once": int(sum(done(r["conditions"]["once"]) for r in ok if r["kind"] == k)), "replan": int(sum(done(r["conditions"]["replan"]) for r in ok if r["kind"] == k))} for k in sorted({r["kind"] for r in ok})}
    # the first point at which the two conditions can differ: the once episode's end
    out["once_failures_by_end_and_replan_outcome"] = Counter(f"{r['conditions']['once'].get('end')} -> replan {'complete' if done(r['conditions']['replan']) else r['conditions']['replan'].get('end')}" for r in ok if not done(r["conditions"]["once"]))
    return out, ok


def timing(b2, ex):
    out = {}
    for name, rows in (("b2", b2), ("scripted", ex)):
        E = [e for r in rows for e in r["conditions"].values() if e.get("valid")]
        mv = [m for e in E for m in e["moves"]]
        if not mv:
            continue
        out[name] = {"episodes": len(E), "moves": len(mv), "wall_s_per_move_median": float(np.median([m["wall_s"] for m in mv])), "control_steps_per_s_in_moves": float(sum(m["steps"] for m in mv) / sum(m["wall_s"] for m in mv)),
                     "wall_s_per_episode_mean": float(np.mean([e["wall_s"] for e in E])), "reset_s_median": float(np.median([e["reset_s"] for e in E])), "planning_s_per_episode_mean": float(np.mean([e["planning_s"] for e in E])),
                     "moves_s_per_episode_mean": float(np.mean([sum(m["wall_s"] for m in e["moves"]) for e in E])),
                     "decisions_per_episode_mean": float(np.mean([len(e["plans"]) + len(e["moves"]) for e in E])),
                     "wall_s_per_decision": float(sum(e["wall_s"] for e in E) / sum(len(e["plans"]) + len(e["moves"]) for e in E)),
                     "inference_s_share_of_move_time": (float(sum(e.get("inference_s", 0.0) for e in E) / sum(m["wall_s"] for m in mv)) if name == "b2" else None),
                     "inference_s_per_call_mean": (float(sum(e.get("inference_s", 0.0) for e in E) / max(1, sum(e.get("inference_calls", 0) for e in E))) if name == "b2" else None)}
    if "b2" in out and "scripted" in out:
        a, s = out["b2"], out["scripted"]
        per_step_b2, per_step_sc = 1 / a["control_steps_per_s_in_moves"], 1 / s["control_steps_per_s_in_moves"]
        inf = a["inference_s_share_of_move_time"] * per_step_b2
        out["per_control_step_ms"] = {"learned_policy_total": per_step_b2 * 1000, "scripted_no_rendering (physics and control)": per_step_sc * 1000, "policy_inference": inf * 1000,
                                      "rendering_and_transfer (remainder)": (per_step_b2 - per_step_sc - inf) * 1000}
    return out


def bench():
    b = TR / "bench"
    if not (b / "done").exists():
        return None
    ph = {}
    for line in (b / "phases.txt").read_text().splitlines():
        p = line.split()
        if p[0] == "idle":
            ph["idle_gpu_mib"] = float(p[1])
        else:
            ph.setdefault(p[0], {})[p[1]] = float(p[2])
    S = [x.split(",") for x in (b / "samples.csv").read_text().splitlines() if x.strip()]
    out = {"idle_gpu_mib": ph.get("idle_gpu_mib")}
    for name, files in (("one", ["w1"]), ("two", ["w2a", "w2b"])):
        E = [e for f in files for x in (b / f"{f}.jsonl").read_text().splitlines() if x.strip() for e in json.loads(x)["conditions"].values()]
        wall = ph[name]["end"] - ph[name]["start"]
        s = [x for x in S if x[1] == name]
        dec = [len(e["plans"]) + len(e["moves"]) + len(next(iter(e["looks"].values()), [])) for e in E if e.get("valid")]
        out[name] = {"workers": len(files), "episodes": len(E), "valid": int(sum(bool(e.get("valid")) for e in E)), "wall_s": wall, "episodes_per_hour": len(E) / wall * 3600, "wall_s_per_episode_per_worker": wall * len(files) / len(E),
                     "control_steps": int(sum(e.get("steps", 0) for e in E)), "control_steps_per_s_total": float(sum(e.get("steps", 0) for e in E) / wall), "decisions": int(sum(dec)), "decisions_per_hour": float(sum(dec) / wall * 3600),
                     "moves_per_hour": float(sum(len(e["moves"]) for e in E) / wall * 3600), "gpu_mib_peak": float(max(float(x[2]) for x in s)), "gpu_mib_median": float(np.median([float(x[2]) for x in s])), "gpu_util_percent_median": float(np.median([float(x[3]) for x in s])),
                     "cpu_percent_of_all_cores_median": float(np.median([float(x[4]) for x in s])), "load_average_median": float(np.median([float(x[5]) for x in s])),
                     "includes": "process start, policy server load, scene build, both noise levels of each task"}
    return out


def estimates(rate_per_hour, decisions_per_episode, label):
    return {"basis": label, "decisions_per_hour": rate_per_hour, **{str(b): {"hours": b / rate_per_hour, "episodes": b / decisions_per_episode} for b in BUDGETS}}


def summary():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = json.loads((TR / "tasks.json").read_text())
    (OUT / "scenarios.json").write_text(json.dumps(tasks, indent=1) + "\n")
    plan = _rows("plan/*.jsonl")
    ref_moves = {r["id"]: (r.get("reference") or {}).get("moves") for r in plan}
    b2, ex = _rows("compose/b2_*.jsonl"), _rows("compose/expert_*.jsonl")
    tb, te = _rows("timing/b2_*.jsonl"), _rows("timing/expert_*.jsonl")           # one worker on an idle machine: the timing reference
    s = {"feature": "ARL000", "kind": "feasibility; nothing trained, nothing adopted", "suite": {"scenarios": len(tasks), "by_kind_and_n": Counter(f"{t['kind']}{t['n']}" for t in tasks), "information": "exact object poses for every planner and condition"},
         "plan_level": plan_level(plan) if plan else None}
    for name, rows in (("b2", b2), ("scripted", ex)):
        if rows:
            s[f"closed_loop_{name}"], _ = closed_loop(rows, ref_moves)
    s["timing"] = {"clean_one_worker_idle_machine": timing(tb, te), "suite_run_two_workers_with_cpu_shards (contended; not a timing reference)": timing(b2, ex)}
    s["bench_unchanged_system"] = bench()
    (OUT / "summary.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    print(json.dumps(s, indent=1, default=float))


if __name__ == "__main__":
    {"summary": summary}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
