#!/usr/bin/env python3
"""AG010: tables from the eight acquisition runs (no model call, no simulator).

  uv run python ag010_study.py      writes docs/agent_ag010/summary.json"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T = ROOT / "traces/ag010"
FAMILIES, RUNS = ("retrieval", "dynobstruction"), ("p0_a", "p0_b", "p1_a", "p1_b")


def run(fam, tag):
    d = T / f"{fam}_{tag}"
    if not (d / "synthesis.json").exists():
        return {"run": f"{fam} {tag}", "procedure": tag[:2].upper(), "missing": True}
    s = json.loads((d / "synthesis.json").read_text())
    a = json.loads((d / "archive.json").read_text()) if (d / "archive.json").exists() else {"candidates": [], "selected": None}
    c = a["candidates"]
    res = s.get("reserve") or {}
    reg = bool(s.get("registrable"))
    mean = round(sum(100 * v["success"] / v["of"] for v in res.values()) / len(res), 1) if res and reg else 0.0
    T_ = [json.loads(x) for x in open(d / "transcript.jsonl")]
    fin = next((tc.get("input") or tc.get("args") or {} for e in T_ for tc in (e.get("tool_calls") or []) if tc.get("name") == "finish"), {})
    regress = [v.get("regression") for v in s.get("versions", [])]
    return {"run": f"{fam} {tag}", "family": fam, "procedure": tag[:2].upper(), "end": s["end"], "turns": s["turns"], "estimated_cost_usd": s["estimated_cost_usd"], "wall_s": s["wall_s"], "development_simulator_requests": s.get("simulator_requests"),
            "tool_calls": s["tool_calls"], "versions": len(c), "first_version": c[0] and {"turn": c[0]["turn"], "cost_usd": c[0]["cost_usd_at_save"], "simulator_requests": c[0]["simulator_requests_at_save"], "private_selection": f"{c[0]['validation']['completed']} of {c[0]['validation']['of']}"} if c else None,
            "private_selection_by_version": [x["validation"]["completed"] for x in c], "revisions_that_lost_against_their_parent": sum(1 for x in c if x["paired_with_parent"] and len(x["paired_with_parent"]["lost"]) > len(x["paired_with_parent"]["gained"])),
            "development_regression_by_version": [r and r["completed"] for r in regress] if any(regress) else None, "selected": a["selected"], "selected_is_last": bool(c) and a["selected"] == c[-1]["version"], "registrable": reg, "acquisition": "succeeded" if reg else "failed",
            "reserve": res, "reserve_mean_percent": mean, "reserve_contract_violations": s.get("reserve_contract_violations"), "isolation": s.get("isolation") and {"development_requests_outside_role": s["isolation"]["development_requests_outside_role"], "frozen_candidates": len(s["isolation"]["frozen"] or {})},
            "experience_given": s.get("experience_given"), "own_summary": str(fin.get("summary", ""))[:1500]}


def main():
    rows = [run(f, t) for f in FAMILIES for t in RUNS]
    out = {"runs": rows, "by_cell": {}}
    for f in FAMILIES:
        for p in ("P0", "P1"):
            rs = [r for r in rows if r.get("family") == f and r["procedure"] == p]
            out["by_cell"][f"{f} {p}"] = {"reserve_mean_percent": [r["reserve_mean_percent"] for r in rs], "mean": round(sum(r["reserve_mean_percent"] for r in rs) / max(1, len(rs)), 1), "acquired": sum(r["registrable"] for r in rs), "cost_usd": [r["estimated_cost_usd"] for r in rs],
                                          "development_simulator_requests": [r["development_simulator_requests"] for r in rs], "versions": [r["versions"] for r in rs]}
    ok = all(len([r for r in rows if r.get("family") == f]) == 4 for f in FAMILIES)
    if ok:
        c = out["by_cell"]
        better = all(c[f"{f} P1"]["mean"] > c[f"{f} P0"]["mean"] + 10 and min(c[f"{f} P1"]["reserve_mean_percent"]) >= min(c[f"{f} P0"]["reserve_mean_percent"]) - 5 for f in FAMILIES)
        harm = any(c[f"{f} P1"]["mean"] < c[f"{f} P0"]["mean"] - 10 for f in FAMILIES)
        out["frozen_rules"] = {"procedure_improvement_supported": better, "procedure_harm_observed": harm, "verdict": "supported" if better else "harm observed" if harm else "not established",
                               "differences_P1_minus_P0_points": {f: round(c[f"{f} P1"]["mean"] - c[f"{f} P0"]["mean"], 1) for f in FAMILIES}}
    ledger = json.loads((ROOT / "traces/campaign/ledger.json").read_text())["entries"]
    out["ag010_estimated_spend_usd"] = round(sum(e["estimated_cost_usd"] for e in ledger if e["what"].startswith("AG010 ")), 4)
    (ROOT / "docs/agent_ag010/summary.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    for r in rows:
        print({k: r.get(k) for k in ("run", "end", "turns", "estimated_cost_usd", "development_simulator_requests", "versions", "private_selection_by_version", "development_regression_by_version", "selected", "registrable", "reserve", "reserve_mean_percent", "isolation")})
    print(json.dumps(out["by_cell"]), out.get("frozen_rules"), out["ag010_estimated_spend_usd"])


if __name__ == "__main__":
    main()
