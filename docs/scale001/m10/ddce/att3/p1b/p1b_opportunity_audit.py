#!/usr/bin/env python3
"""ATT3-P1b opportunity-analysis audit (CPU, read-only; designer-only: reads archived task names, never agent-facing).

Joins, per development case, the offline geometric opportunity category (p1b_opportunity.json: E1 a Type I sequence
passes the deployed GEOMETRIC checks; E2 none in the searched space; E3 the library's own space passes them) with what
P1a attempt 2 actually executed (frozen p1a_outcome.category / recovery per arm, C0 control) and P1a's
earliest-limiting-mechanism rule (addendum_report.json). Geometric feasibility is never counted as a recovery: the
`executed_recovery` column is P1a's executed outcome only.

  python p1b_opportunity_audit.py           print the table
  python p1b_opportunity_audit.py write     also write p1b_opportunity_audit.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "p1a", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1a_outcome as PO  # noqa: E402
import p1b_gap_analysis as GA  # noqa: E402

ADDENDUM = HERE.parent / "p1a" / "attempt2" / "outputs" / "addendum_report.json"


def audit():
    rows = GA.rows()
    add = json.loads(ADDENDUM.read_text())["earliest_limiting_mechanism"]["per_refusal"]
    opp = json.loads((HERE / "p1b_opportunity.json").read_text())
    out = {}
    for case, v in opp["cases"].items():
        rc = rows[v["key"]]["branches"]["refusal"]
        runs = {b: {int(k): x for k, x in xs.items()} for b, xs in rc["runs"].items()}
        arms = {}
        for b in runs:
            if b != "C0":
                cat, det = PO.category(runs[b], runs["C0"])
                arms[b] = {"category": cat, "recovery": PO.recovery(cat, det)}
        lib = {b: arms[b] for b in PO.LIBRARY}
        out[case] = {"category": v["category"], "why": v["why"], "elements": v.get("elements"), "min_clearance_m": v.get("min_clearance_m"),
                     "relaxed_min_clearance_m": v.get("relaxed_min_clearance_m"), "fragile": v.get("fragile"),
                     "search_budget_stopped": v["budget_stopped"], "refused_move_joint_blocked": v["refused_joint_blocked"],
                     "joint_margin": "not evaluated (CPU geometry only)",
                     "p1a_mechanism": add[v["key"]]["mechanism"], "p1a_rule": add[v["key"]]["rule"],
                     "p1a_library": lib, "p1a_arms": arms,
                     "executed_recovery": "full" if any(a["recovery"] == "full" for a in lib.values()) else
                                          "partial" if any(a["recovery"] == "partial" for a in lib.values()) else "none"}
    return {"schema": "att3.p1b.opportunity_audit.v1", "access": "designer only", "counts": opp["counts"],
            "rule": "geometric feasibility (E1/E3) is a hypothesis about a decision; only an executed matched run is a recovery",
            "cases": out}


def main(argv):
    a = audit()
    for c, v in a["cases"].items():
        lib = ", ".join(f"{b} {x['category']}/{x['recovery']}" for b, x in v["p1a_library"].items())
        print(f"{c} {v['category']} | P1a {v['p1a_mechanism']} | library {lib} | executed {v['executed_recovery']} | min clr {v['min_clearance_m']} "
              f"relaxed {v['relaxed_min_clearance_m']} | budget-stopped {v['search_budget_stopped']} | joint-blocked {v['refused_move_joint_blocked']}")
    if argv[:1] == ["write"]:
        (HERE / "p1b_opportunity_audit.json").write_text(json.dumps(a, indent=1) + "\n")
        print("wrote p1b_opportunity_audit.json")


if __name__ == "__main__":
    main(sys.argv[1:])
