#!/usr/bin/env python3
"""AG012: tables of the D1 pilot against the frozen provider's existing records (no model call, no simulator).

  uv run python ag012_study.py      writes docs/agent_ag012/results.json and prints the tables

Exploratory AMP-inspired comparison. Ten configurations, one trial each: every derived number is an estimate from few
episodes, and break-even is reported over ranges, not as one value."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PILOT, OLD = ROOT / "traces/ag012/pilot/rows.jsonl", ROOT / "traces/ag011q/reserve"
SEEDS, SIZES = range(7300, 7305), (3, 7)
COST = {"original_acquisition": 4.3221, "incremental_repair": 3.8591, "complete_lineage": 8.1812}      # docs/agent_ag012/protocol.json


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def old(name):
    return [r for f in sorted(OLD.glob(f"{name}_73*.jsonl")) if "server" not in f.name for r in rows(f)]


def mean(v):
    v = [x for x in v if x is not None]
    return round(sum(v) / len(v), 4) if v else None


def d1_summary(rs):
    ex = [r for r in rs if r.get("executed")]
    ok = [r for r in ex if r["success"]]
    ends = {}
    for r in ex:
        k = "goal" if r["success"] else r["end"].split(":")[0]
        ends[k] = ends.get(k, 0) + 1
    cost = sum(r["estimated_cost_usd"] for r in ex)
    return {"planned": len(rs), "executed": len(ex), "not_executed_budget": len(rs) - len(ex), "completed": len(ok), "ends": ends, "cost_usd": round(cost, 4),
            "cost_per_attempted_usd": round(cost / len(ex), 4) if ex else None, "cost_per_success_usd": round(cost / len(ok), 4) if ok else None,
            "turns_mean": mean([r["turns"] for r in ex]), "skills_mean": mean([r["skills"] for r in ex]), "skills_mean_completed": mean([r["skills"] for r in ok]), "decisions_mean": mean([r["decisions"] for r in ex]),
            "invalid_actions": sum(r["invalid_actions"] for r in ex), "failed_skills": sum(r["failed_skills"] for r in ex), "simulator_steps_mean": mean([r["simulator_steps"] for r in ex]),
            "model_s_mean": mean([r["model_s"] for r in ex]), "physical_s_mean": mean([r["physical_s"] for r in ex]), "wall_s_mean": mean([r["wall_s"] for r in ex]),
            "tokens": {k: sum(r["usage"][k] for r in ex) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")},
            "blocks_in_shelf_of": [sum(r["blocks_in_shelf"] or 0 for r in ex), sum(r["size"] for r in ex)]}


def p_summary(rs):
    ok = [r for r in rs if r["success"]]
    return {"episodes": len(rs), "completed": len(ok), "skills_mean": mean([r["skills"] for r in rs]), "skills_mean_completed": mean([r["skills"] for r in ok]),
            "simulator_steps_mean": mean([r.get("simulator_steps") for r in rs]), "wall_s_mean": mean([r.get("wall_s") for r in rs]), "act_s_mean": mean([r.get("act_s_total") for r in rs]), "api_cost_usd": 0.0}


def break_even(A, c_d, p_d, p_p, c_p=0.0):
    """Smallest N with (A + N c_p) / (N p_p) <= c_d / p_d, i.e. N >= A / (c_d p_p / p_d - c_p); None if never."""
    if not p_d or not p_p:
        return None
    gain = c_d * p_p / p_d - c_p
    return None if gain <= 0 else round(A / gain, 1)


def main():
    d1 = rows(PILOT)
    prom, inc = old("promoted"), old("incumbent")
    on = lambda rs, n=None: [r for r in rs if r["seed"] in SEEDS and r["size"] in ((n,) if n else SIZES)]  # noqa: E731
    res = {"label": "exploratory AMP-inspired comparison; not a reproduction of AMP1; ten configurations, one trial each", "lineage_costs_usd": COST,
           "D1": {"3": d1_summary([r for r in d1 if r["size"] == 3]), "7": d1_summary([r for r in d1 if r["size"] == 7]), "all": d1_summary(d1)},
           "P_promoted_same_configurations": {"3": p_summary(on(prom, 3)), "7": p_summary(on(prom, 7)), "all": p_summary(on(prom))},
           "P_incumbent_same_configurations": {"3": p_summary(on(inc, 3)), "7": p_summary(on(inc, 7)), "all": p_summary(on(inc))},
           "P_promoted_full_reserve_100_per_size": {str(n): p_summary([r for r in prom if r["size"] == n]) for n in SIZES},
           "P_incumbent_full_reserve_100_per_size": {str(n): p_summary([r for r in inc if r["size"] == n]) for n in SIZES}}
    pm, im = {(r["size"], r["seed"]): r for r in on(prom)}, {(r["size"], r["seed"]): r for r in on(inc)}
    res["paired"] = [{"size": r["size"], "seed": r["seed"], "D1_executed": bool(r.get("executed")), "D1": r.get("success"), "D1_end": r.get("end") or r.get("not_executed_because"), "D1_turns": r.get("turns"), "D1_skills": r.get("skills"),
                      "D1_steps": r.get("simulator_steps"), "D1_cost_usd": r.get("estimated_cost_usd"), "D1_model_s": r.get("model_s"), "D1_physical_s": r.get("physical_s"), "D1_blocks": r.get("blocks_in_shelf"),
                      "promoted": pm[(r["size"], r["seed"])]["success"], "promoted_skills": pm[(r["size"], r["seed"])]["skills"], "promoted_steps": pm[(r["size"], r["seed"])]["simulator_steps"],
                      "incumbent": im[(r["size"], r["seed"])]["success"], "incumbent_skills": im[(r["size"], r["seed"])]["skills"]} for r in d1]
    cum, c, s = [], 0.0, 0
    for r in d1:
        if r.get("executed"):
            c += r["estimated_cost_usd"]
            s += bool(r["success"])
            cum.append({"after": f"{r['size']}_{r['seed']}", "cumulative_cost_usd": round(c, 4), "cumulative_successes": s})
    res["cumulative"] = cum
    be = {}
    for key in ("3", "7", "all"):
        d = res["D1"][key]
        if not d["executed"]:
            continue
        c_d, p_d = d["cost_per_attempted_usd"], d["completed"] / d["executed"]
        sizes = SIZES if key == "all" else (int(key),)
        full_p = [r for r in prom if r["size"] in sizes]
        full_i = [r for r in inc if r["size"] in sizes]
        p_prom, p_inc = sum(r["success"] for r in full_p) / len(full_p), sum(r["success"] for r in full_i) / len(full_i)
        be[key] = {"c_D_usd": c_d, "p_D": round(p_d, 3), "p_promoted_full_reserve": round(p_prom, 3), "p_incumbent_full_reserve": round(p_inc, 3),
                   "fresh_acquisition_accounting": {"A_usd": COST["original_acquisition"], "provider": "incumbent", "N_star": break_even(COST["original_acquisition"], c_d, p_d, p_inc)},
                   "complete_lineage_accounting": {"A_usd": COST["complete_lineage"], "provider": "promoted", "N_star": break_even(COST["complete_lineage"], c_d, p_d, p_prom)},
                   "repair_increment_only_NOT_an_acquisition_cost": {"A_usd": COST["incremental_repair"], "note": "the extra executions that pay for the repair given the incumbent already exists, comparing promoted against direct", "N_star": break_even(COST["incremental_repair"], c_d, p_d, p_prom)}}
    res["break_even"] = be
    d = res["D1"]["all"]
    if d["executed"]:
        c0, p0 = d["cost_per_attempted_usd"], d["completed"] / d["executed"]
        p_prom = sum(r["success"] for r in prom if r["size"] in SIZES) / 200
        res["sensitivity_complete_lineage"] = {"rows_p_D": [0.25, 0.5, 0.75, 1.0], "cols_c_D_multiplier": [0.5, 1.0, 2.0], "measured": {"c_D_usd": c0, "p_D": round(p0, 3)},
                                               "N_star": [[break_even(COST["complete_lineage"], c0 * m, p, p_prom) for m in (0.5, 1.0, 2.0)] for p in (0.25, 0.5, 0.75, 1.0)],
                                               "acquisition_cost_range": {str(A): break_even(A, c0, p0, p_prom) for A in (3.53, 4.32, 5.0, 8.18, 10.0)} if p0 else None}
    (ROOT / "docs/agent_ag012/results.json").write_text(json.dumps(res, indent=1) + "\n")
    for k in ("3", "7", "all"):
        print("D1", k, res["D1"][k])
    for x in res["paired"]:
        print(x)
    print(json.dumps(res["break_even"], indent=1))
    print(json.dumps(res.get("sensitivity_complete_lineage"), indent=1))
    led = json.loads((ROOT / "traces/campaign/ledger.json").read_text())
    print("ledger total", led["total_estimated_usd"], "AG012", round(sum(e["estimated_cost_usd"] for e in led["entries"] if e["what"].startswith("AG012 ")), 4))


if __name__ == "__main__":
    main()
