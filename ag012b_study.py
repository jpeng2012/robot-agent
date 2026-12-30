#!/usr/bin/env python3
"""AG012-B: the reply-budget sensitivity run beside the original AG012 pilot, paired by configuration (no model call).

  uv run python ag012b_study.py      writes docs/agent_ag012b/results.json and prints the tables

Needs traces/ag012b/pilot/rows.jsonl and the replayed states of both runs (ag012_replay.py, ag012_progress.py).
A paired sensitivity study on the same ten configurations: not a new sample, not AMP1."""
import json
from pathlib import Path

import ag012_study as S

ROOT = Path(__file__).resolve().parent
A_ROWS, B_ROWS = ROOT / "traces/ag012/pilot/rows.jsonl", ROOT / "traces/ag012b/pilot/rows.jsonl"
A_PROG, B_PROG = ROOT / "docs/agent_ag012/progress.json", ROOT / "docs/agent_ag012b/progress.json"


def lat(rs):
    ex = [r for r in rs if r.get("executed")]
    ok = [r for r in ex if r["success"]]
    tot = lambda k: round(sum(r[k] for r in ex), 1)  # noqa: E731
    return {"executed": len(ex), "completed": len(ok), "model_s_per_attempt": S.mean([r["model_s"] for r in ex]), "physical_s_per_attempt": S.mean([r["physical_s"] for r in ex]), "wall_s_per_attempt": S.mean([r["wall_s"] for r in ex]),
            "wall_s_total": tot("wall_s"), "wall_s_per_success_including_failures": round(tot("wall_s") / len(ok), 1) if ok else None, "wall_s_successful_episodes_only": S.mean([r["wall_s"] for r in ok]),
            "model_s_successful_only": S.mean([r["model_s"] for r in ok]), "physical_s_successful_only": S.mean([r["physical_s"] for r in ok])}


def end_of(r):
    if not r.get("executed"):
        return "not executed (budget)"
    return "goal" if r["success"] else r["end"].split(":")[0]


def main():
    a, b = S.rows(A_ROWS), S.rows(B_ROWS)
    pa = {(e["size"], e["seed"]): e for e in json.loads(A_PROG.read_text())["episodes"]}
    pb = {(e["size"], e["seed"]): e for e in json.loads(B_PROG.read_text())["episodes"]} if B_PROG.exists() else {}
    prom, inc = S.old("promoted"), S.old("incumbent")
    bk = {(r["size"], r["seed"]): r for r in b}
    paired, trans = [], {}
    for r in a:
        k = (r["size"], r["seed"])
        x = bk[k]
        t = f"{'success' if r['success'] else 'failure'} -> {'success' if x.get('success') else ('not executed' if not x.get('executed') else 'failure')}"
        trans[t] = trans.get(t, 0) + 1
        row = {"size": k[0], "seed": k[1], "transition": t}
        for name, y, p in (("A", r, pa.get(k)), ("B", x, pb.get(k))):
            row[name] = {"success": y.get("success"), "end": end_of(y), "replies": y.get("turns"), "requests": y.get("decisions"), "decision_limit": y.get("decision_limit"), "steps": y.get("simulator_steps"), "cost_usd": y.get("estimated_cost_usd"),
                         "model_s": y.get("model_s"), "physical_s": y.get("physical_s"), "wall_s": y.get("wall_s"), "stored_end": y.get("blocks_in_shelf"), "failed_skills": y.get("failed_skills"),
                         **({k2: p[k2] for k2 in ("stored_start", "stored_max", "stored_min", "picks_completed", "picks_held", "picks_empty", "places_completed", "places_moved_block", "places_no_effect", "completed_block_moved",
                                                   "completed_no_block_moved", "productive", "regressive", "repeats_of_ineffective", "request_of_first_net_gain", "blocks_never_moved", "invalid")} if p else {})}
        paired.append(row)
    res = {"label": "exploratory AMP-inspired paired sensitivity study on AG012's ten configurations; one controlled change (36 replies instead of 12); not a new sample, not AMP1",
           "AG012": {k: S.d1_summary([r for r in a if k == "all" or r["size"] == int(k)]) for k in ("3", "7", "all")},
           "AG012B": {k: S.d1_summary([r for r in b if k == "all" or r["size"] == int(k)]) for k in ("3", "7", "all")},
           "latency": {"AG012": {k: lat([r for r in a if k == "all" or r["size"] == int(k)]) for k in ("3", "7", "all")}, "AG012B": {k: lat([r for r in b if k == "all" or r["size"] == int(k)]) for k in ("3", "7", "all")}},
           "transitions": trans, "paired": paired}
    if pb:
        keys = ("requests", "invalid", "failed", "completed", "completed_block_moved", "completed_no_block_moved", "picks_completed", "picks_held", "picks_empty", "places_completed", "places_moved_block", "places_no_effect", "productive", "regressive", "repeats_of_ineffective")
        res["physical_effect_totals"] = {name: {k: {q: sum(e[q] for e in p.values() if k == "all" or e["size"] == int(k)) for q in keys} for k in ("3", "7", "all")} for name, p in (("AG012", pa), ("AG012B", pb))}
    limits = {}
    for name, rs in (("AG012", a), ("AG012B", b)):
        ex = [r for r in rs if r.get("executed")]
        limits[name] = {"at_reply_limit": sum(1 for r in ex if not r["success"] and r["turns"] >= (12 if name == "AG012" else 36)), "at_decision_limit": sum(1 for r in ex if r["decisions"] >= r["decision_limit"]),
                        "at_cost_cap": sum(1 for r in ex if r["end"] == "cost cap"), "at_conversation_deadline": sum(1 for r in ex if r["end"] == "conversation deadline"),
                        "at_step_budget": sum(1 for r in ex if r["end"] == "step budget"), "share_of_decision_allowance_used_mean": round(sum(r["decisions"] / r["decision_limit"] for r in ex) / len(ex), 3) if ex else None}
    res["limits_reached"] = limits
    be = {}
    for name in ("AG012", "AG012B"):
        d = res[name]["all"]
        if not d["executed"]:
            continue
        c_d, p_d = d["cost_per_attempted_usd"], d["completed"] / d["executed"]
        p_prom, p_inc = sum(r["success"] for r in prom if r["size"] in S.SIZES) / 200, sum(r["success"] for r in inc if r["size"] in S.SIZES) / 200
        be[name] = {"c_D_usd": c_d, "p_D": round(p_d, 3), "cost_per_success_usd": d["cost_per_success_usd"],
                    "original_acquisition": {"A_usd": S.COST["original_acquisition"], "provider": "incumbent", "p_P_full_reserve": round(p_inc, 3), "N_star_attempted_tasks": S.break_even(S.COST["original_acquisition"], c_d, p_d, p_inc), "N_star_with_matched_ten_rate_0.7": S.break_even(S.COST["original_acquisition"], c_d, p_d, 0.7)},
                    "complete_lineage": {"A_usd": S.COST["complete_lineage"], "provider": "promoted", "p_P_full_reserve": round(p_prom, 3), "N_star_attempted_tasks": S.break_even(S.COST["complete_lineage"], c_d, p_d, p_prom), "N_star_with_matched_ten_rate_1.0": S.break_even(S.COST["complete_lineage"], c_d, p_d, 1.0)},
                    "by_size": {str(n): {"c_D_usd": res[name][str(n)]["cost_per_attempted_usd"], "p_D": res[name][str(n)]["completed"] / max(1, res[name][str(n)]["executed"]),
                                         "original_acquisition_N_star": S.break_even(S.COST["original_acquisition"], res[name][str(n)]["cost_per_attempted_usd"], res[name][str(n)]["completed"] / max(1, res[name][str(n)]["executed"]), sum(r["success"] for r in inc if r["size"] == n) / 100),
                                         "complete_lineage_N_star": S.break_even(S.COST["complete_lineage"], res[name][str(n)]["cost_per_attempted_usd"], res[name][str(n)]["completed"] / max(1, res[name][str(n)]["executed"]), sum(r["success"] for r in prom if r["size"] == n) / 100)} for n in S.SIZES},
                    "sensitivity_complete_lineage": {"p_D": [0.25, 0.5, 0.75, 1.0], "c_D_multiplier": [0.5, 1.0, 2.0], "N_star": [[S.break_even(S.COST["complete_lineage"], c_d * m, p, p_prom) for m in (0.5, 1.0, 2.0)] for p in (0.25, 0.5, 0.75, 1.0)]},
                    "sensitivity_acquisition_cost": {str(A): S.break_even(A, c_d, p_d, p_prom) for A in (3.53, 4.32, 5.0, 8.18, 10.0)} if p_d else None}
    res["break_even"] = be
    led = json.loads((ROOT / "traces/campaign/ledger.json").read_text())
    res["ledger"] = {"campaign_total_usd": led["total_estimated_usd"], "AG012_usd": round(sum(e["estimated_cost_usd"] for e in led["entries"] if e["what"].startswith("AG012 ")), 4), "AG012B_usd": round(sum(e["estimated_cost_usd"] for e in led["entries"] if e["what"].startswith("AG012B ")), 4)}
    (ROOT / "docs/agent_ag012b/results.json").write_text(json.dumps(res, indent=1) + "\n")
    for name in ("AG012", "AG012B"):
        for k in ("3", "7", "all"):
            print(name, k, res[name][k])
            print("   latency", res["latency"][name][k])
    print(res["transitions"], res["limits_reached"])
    for p in paired:
        print(p["size"], p["seed"], p["transition"], "| A", {k: p["A"].get(k) for k in ("end", "replies", "requests", "cost_usd", "stored_end", "stored_max", "picks_held", "picks_completed")}, "| B", {k: p["B"].get(k) for k in ("end", "replies", "requests", "cost_usd", "stored_end", "stored_max", "picks_held", "picks_completed")})
    print(json.dumps(res.get("physical_effect_totals")))
    print(json.dumps(be, indent=1)[:3000])
    print(res["ledger"])


if __name__ == "__main__":
    main()
