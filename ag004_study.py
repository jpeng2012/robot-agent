#!/usr/bin/env python3
"""AG004 analysis (reads recorded results; runs nothing).

  uv run python ag004_study.py        docs/agent_ag004/summary.json: program-level tables, decision structure, agent runs, audit, gates"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT, T = ROOT / "docs" / "agent_ag004", ROOT / "traces" / "ag004" / "agent"
METHODS = ("random_ag003_draw", "random_valid", "constant", "grid_retry", "geometric", "geometric_v2", "reference_program")
B = (1, 3, 5, 10)


def load(name):
    f = OUT / name
    return json.loads(f.read_text()) if f.exists() else None


def rows(f):
    return [json.loads(x) for x in Path(f).read_text().splitlines()] if Path(f).exists() else []


def program_level():
    out = {}
    for split in ("dev", "heldout"):
        pol, pl, orc = load(f"policies_{split}.json"), load(f"planner_{split}.json"), load(f"oracle_{split}.json")
        t = {}
        if pl:
            t["planner (benchmark's bilevel planner)"] = {f"b{b}": {"success": pl[f"b{b}"]["success"], "of": pl[f"b{b}"]["seeds"], "planning_s_mean": pl[f"b{b}"]["planning_s_mean"], "ends": pl[f"b{b}"]["ends"]} for b in B if f"b{b}" in pl}
        for m in METHODS:
            t[m] = {f"b{b}": {k: pol["results"][f"{m}/b{b}"][k] for k in ("success", "seeds", "buttons_pressed", "buttons_total", "skills_mean", "picks_mean", "regrasps_mean", "simulator_steps_mean", "model_evaluations_mean", "wall_s_mean", "ends", "unpressed_buttons_by_region")}
                    for b in B if pol and f"{m}/b{b}" in pol["results"]}
        d = {}
        if orc:
            d = {f"b{b}": {k: orc[f"b{b}"][k] for k in ("seeds", "direct_presses_suffice", "some_single_grasp_completes", "every_grasp_completes", "mean_share_of_grasps_completing", "best_single_grasp")} for b in B}
        # decision structure from the reference program's own episodes
        ds = {}
        for b in B:
            rs = pol["results"].get(f"reference_program/b{b}", {}).get("rows", []) if pol else []
            if rs:
                picks = Counter(min(r["picks"], 4) for r in rs)
                ds[f"b{b}"] = {"episodes": len(rs), "picks_needed_distribution (0, 1, 2, 3, 4+)": [picks.get(k, 0) for k in range(5)], "share_needing_a_regrasp": round(sum(r["picks"] >= 2 for r in rs) / len(rs), 3),
                               "skill_decisions_mean": round(sum(r["skills"] for r in rs) / len(rs), 2), "skill_decisions_max": max(r["skills"] for r in rs)}
        out[split] = {"deployable_methods": t, "oracle_diagnostic_NOT_a_policy": d, "decision_structure_reference_program": ds}
    return out


def audit(run_dir):
    """Every executed proposal equals its stored action, is executed once, and the server saw exactly the logged executions."""
    res, bad, n = rows(run_dir / "results.jsonl"), [], 0
    srv, cur = [], None
    for x in rows(run_dir / "server.jsonl"):
        q = x.get("req") or {}
        if q.get("cmd") == "reset":
            cur = []
            srv.append(cur)
        elif q.get("cmd") == "execute_action" and cur is not None and x.get("status") != "episode_over":
            cur.append(q.get("action"))
    if len(srv) != len(res):
        bad.append(f"{run_dir.name}: {len(res)} episodes, {len(srv)} resets in the server log")
    for r, s in zip(res, srv):
        tag = f"{run_dir.name}/b{r['buttons']}/{r['seed']}"
        plog = {p["proposal_id"]: p for p in r.get("proposal_log", [])}
        ex = [st for st in r["steps"] if "executed_action" in st]
        n += len(ex)
        uses = Counter(st["proposal_id"] for st in ex if "proposal_id" in st)
        bad += [f"{tag}: proposal {p} executed {k} times" for p, k in uses.items() if k > 1]
        for st in ex:
            if "proposal_id" in st:
                p = plog.get(st["proposal_id"])
                if p is None or p["action"] != st["executed_action"] or p["state"] != "consumed":
                    bad.append(f"{tag}: execution does not match stored proposal {st['proposal_id']}")
        bad += [f"{tag}: proposal {p['proposal_id']} consumed without an execution" for p in plog.values() if p["state"] == "consumed" and p["proposal_id"] not in uses]
        if [st["executed_action"] for st in ex] != s:
            bad.append(f"{tag}: the server received {len(s)} executions, the step log accounts for {len(ex)}, or they differ")
    return len(res), n, bad


def agent_level():
    if not T.exists():
        return None
    arms, viol, eps, exs = {}, [], 0, 0
    for d in sorted(x for x in T.iterdir() if x.is_dir()):
        rs = rows(d / "results.jsonl")
        if not rs:
            continue
        e, n, bad = audit(d)
        eps, exs, viol = eps + e, exs + n, viol + bad
        k = len(rs)
        m = lambda key: round(sum(r.get(key) or 0 for r in rs) / k, 1)  # noqa: E731
        t = lambda key: sum(r.get(key) or 0 for r in rs)  # noqa: E731
        arms[d.name] = {"episodes": k, "success": sum(r["success"] for r in rs), "end_classes": dict(Counter(r["end_class"] for r in rs)), "buttons_pressed": t("pressed"), "buttons_total": sum(r["buttons"] for r in rs),
                        "turns_mean": m("turns"), "llm_latency_s_mean": m("llm_latency_s"), "wall_s_mean": m("wall_s"), "skill_executions": t("skill_executions"), "executed_by_proposal": t("executed_by_proposal"), "executed_directly": t("executed_directly"),
                        "tool_failures": t("tool_failures"), "stop_requests": t("stop_requests"), "stop_rejected": t("stop_rejected"), "invalid_calls": t("invalid_calls"), "stale_attempts": t("stale_attempts"), "consumed_attempts": t("consumed_attempts"),
                        "pending_rejections": t("pending_rejections"), "finish_rejected": t("finish_rejected"), "failed": {str(r["seed"]): f"{r['end_class']}: {r['end'][:70]}" for r in rs if not r["success"]}}
    g = lambda n: arms.get(n, {})  # noqa: E731
    gates = {"D1 hand-off integrity": {"pass": not viol, "episodes": eps, "executions": exs, "violations": viol[:10]},
             "D2 orchestration (helper >= follower - 1)": {f"b{b}": {"helper": g(f"helper_b{b}").get("success"), "follower": g(f"follower_b{b}").get("success")} for b in (3, 5)},
             "D3 recoverable tool failure (no accepted stop, >= 5 of 6)": {"completed": g("helper_b3_sandbox_once").get("success"), "end_classes": g("helper_b3_sandbox_once").get("end_classes"), "stop_requests": g("helper_b3_sandbox_once").get("stop_requests")},
             "D4 persistent tool failure (>= 5 of 6 end before the turn limit)": {"end_classes": g("helper_b3_tool_down").get("end_classes"), "completed_by_own_skills": g("helper_b3_tool_down").get("success")}}
    d2 = gates["D2 orchestration (helper >= follower - 1)"]
    d2["pass"] = all(v["helper"] is not None and v["follower"] is not None and v["helper"] >= v["follower"] - 1 for v in (d2["b3"], d2["b5"]))
    d3, a3 = gates["D3 recoverable tool failure (no accepted stop, >= 5 of 6)"], g("helper_b3_sandbox_once")
    d3["pass"] = bool(a3) and a3["success"] >= 5 and not any(c.startswith("agent_stop") for c in a3["end_classes"])
    d4, a4 = gates["D4 persistent tool failure (>= 5 of 6 end before the turn limit)"], g("helper_b3_tool_down")
    d4["pass"] = bool(a4) and sum(v for c, v in a4["end_classes"].items() if c in ("agent_stop", "goal_verified")) >= 5
    return {"protocol": "docs/agent_ag004/protocol_agent.json", "gates": gates, "arms": arms}


def main():
    pl = program_level()
    best = {}
    for b in (3, 5):
        t = pl["heldout"]["deployable_methods"]
        cands = {m: t[m][f"b{b}"]["success"] for m in METHODS if m in t and f"b{b}" in t[m]}
        if cands:
            k = max(cands, key=cands.get)
            best[f"b{b}"] = {"method": k, "success": cands[k], "of": 100}
    out = {"program_level": pl, "planning_value_decision": {"rule": "closed if the best deployable conventional method completes at least 90% of held-out seeds at 3 and at 5 buttons", "best": best,
                                                             "closed": bool(best) and all(v["success"] >= 90 for v in best.values())},
           "planner_budget_probe": load("planner_budget.json"), "model_validation": {k: v for k, v in (load("model_validation.json") or {}).items() if k != "disagreements"}, "agent_level": agent_level()}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for split in ("dev", "heldout"):
        print(split)
        for m, v in pl[split]["deployable_methods"].items():
            print("  ", m.ljust(38), [v.get(f"b{b}", {}).get("success") for b in B], "skills", [v.get(f"b{b}", {}).get("skills_mean") for b in B])
        print("   oracle some/every grasp", [(v["some_single_grasp_completes"], v["every_grasp_completes"], v["mean_share_of_grasps_completing"]) for v in pl[split]["oracle_diagnostic_NOT_a_policy"].values()])
        print("   decisions", pl[split]["decision_structure_reference_program"])
    print(json.dumps(out["planning_value_decision"]), json.dumps(out["planner_budget_probe"])[:600])
    if out["agent_level"]:
        print(json.dumps(out["agent_level"]["gates"], indent=1))
        for k, v in out["agent_level"]["arms"].items():
            print(k.ljust(28), {x: v[x] for x in ("episodes", "success", "end_classes", "turns_mean", "llm_latency_s_mean", "tool_failures", "stop_requests", "stop_rejected", "invalid_calls", "executed_directly", "finish_rejected")})


if __name__ == "__main__":
    main()
