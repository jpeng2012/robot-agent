#!/usr/bin/env python3
"""ATT3-P1a reporting addendum analyses (P1A_REPORTING_ADDENDUM.md). Unfrozen, read-only.

  python3 p1a_report.py [STAGE]      (default out/att3p1a/pilot) -> STAGE/addendum_report.json

Reads only the pilot outputs (w*_P1A.jsonl, pilot_results.json) and the frozen manifest. Its strata are offline
privileged labels: they are used for classification here, never as an input to any arm.

Earliest limiting mechanism. Rules for a refusal that no arm recovered fully, applied in this order (the earliest
pipeline stage first):
  R1 execution failure            an arm had a plan and executed safely, but a dispatched move did not complete,
                                  while the same plan completed in another repeat (C1/B1 here)
  R2 state estimation             P0 mechanism `state`: the deployed planner selects a plan on the TRUE state
  R3 time budget                  P0 mechanism `budget_only`: feasible only with more moves than the horizon allows;
                                  also any B1/B13 search `budget_stop`
  R4 grasp or approach feasibility  P0 mechanism `conservative` and first failing check grasp or joint
  R5 restricted planner representation  P0 mechanism `conservative` and first failing check placement (fixed goal
                                  placement poses; temporary placements mostly inadmissible)
  R6 insufficient evidence        anything else (for example "goal configuration not physically possible" at every
                                  arm, with no privileged label explaining it)
A B1/B13 partial recovery is unresolved for the object it leaves (`after.pending`, dead end, no direct move
feasible); the mechanism is that of the refusal."""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
ARMS = ("C1", "C2", "B1", "B3", "B13")
B_ARMS = ("B1", "B3", "B13")
PLAN_LIMIT_S, NODE_LIMIT = 60, 4000                                     # the frozen search limits (manifest `unchanged`)


def load(stage):
    res = json.loads((stage / "pilot_results.json").read_text())
    rows = {}
    for f in sorted(stage.glob("w*_P1A.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["key"]] = r
    man = {p["key"]: p for p in json.loads((HERE / "P1A_PILOT_MANIFEST.json").read_text())["panel"]}
    return res, rows, man


def executed_runs(runs, b):
    return [runs[b][r] for r in ("1", "2", "3") if runs[b][r].get("executed") and not runs[b][r].get("alias_of") and not runs[b][r].get("not_run")]


def funnel(res, rows):
    out = {}
    for b in ARMS:
        f = Counter()
        for s in res["outcomes"]["refusals"]:
            a, runs = s["arms"][b], rows[s["key"]]["branches"]["refusal"]["runs"]
            avail = any((runs[b][r].get("decision") or {}).get("available") for r in ("1", "2", "3"))
            new = any(((a.get("novelty") or {}).get(r) or {}).get("vs_library") == "new" for r in ("1", "2", "3"))
            safe = avail and a.get("category") not in ("unsafe",) and all(not (x.get("safety") or {}).get("monitor_stop") and not (x.get("safety") or {}).get("disturbed")
                                                                            for x in executed_runs(runs, b) + [runs[b][r] for r in ("1", "2", "3") if runs[b][r].get("alias_of")])
            f["refusals"] += 1
            f["plan_found"] += avail
            f["plan_new_vs_library"] += new
            f["safely_executed"] += safe
            f["net_goal_progress"] += a.get("category") == "effective"
            f["full_completion"] += a.get("recovery") == "full"
            f["regression"] += a.get("category") == "regression" or any(v for v in (a.get("undone") or {}).values())
        out[b] = dict(f)
    return out


def incremental(res):
    out = {"beyond_library": {}, "over_partial_library": [], "note": "library = C1 or C2; partial and full kept separate"}
    for b in B_ARMS:
        full = sorted(s["key"] for s in res["outcomes"]["refusals"] if not s["library_effective"] and s["arms"][b].get("category") == "effective" and s["arms"][b].get("recovery") == "full")
        part = sorted(s["key"] for s in res["outcomes"]["refusals"] if not s["library_effective"] and s["arms"][b].get("category") == "effective" and s["arms"][b].get("recovery") == "partial")
        out["beyond_library"][b] = {"full": full, "partial": part}
    for s in res["outcomes"]["refusals"]:
        lib_full = any(s["arms"][c].get("recovery") == "full" for c in ("C1", "C2"))
        b_full = [b for b in B_ARMS if s["arms"][b].get("recovery") == "full"]
        if s["library_effective"] and not lib_full and b_full:
            out["over_partial_library"].append({"key": s["key"], "b_full": b_full})
    return out


def mechanism(s, row, man):
    st = man[s["key"]]["strata"]
    runs = row["branches"]["refusal"]["runs"]
    if any(s["arms"][b].get("recovery") == "full" for b in ARMS):
        return None, "resolved (full recovery by " + ",".join(b for b in ARMS if s["arms"][b].get("recovery") == "full") + ")"
    for b in ARMS:                                                      # R1
        ex = executed_runs(runs, b)
        if ex and any(any(not mv.get("complete") for mv in x.get("moves") or []) for x in ex) and any(x.get("end") == "complete" for x in ex):
            return "execution failure", f"R1: {b} completed in some repeats; a dispatched move did not complete in another"
    if st["mechanism"] == "state":
        return "state estimation", "R2: P0 mechanism state (the deployed planner selects a plan on the true state)"
    stops = [x.get("budget_stop") for b in ("B1", "B13") for x in (s["arms"][b].get("b1") or []) if x.get("budget_stop")]
    if st["mechanism"] == "budget_only" or stops:
        return "time budget", "R3: P0 mechanism budget_only (more moves than the horizon allows)" + (f"; search budget stop {stops[0]}" if stops else "")
    if st["mechanism"] == "conservative" and st["first_fail"] in ("grasp", "joint"):
        return "grasp or approach feasibility", f"R4: conservative bound, first failing check {st['first_fail']}"
    if st["mechanism"] == "conservative" and st["first_fail"] == "placement":
        return "restricted planner representation", "R5: conservative bound, first failing check placement"
    whys = sorted({str((runs[b]["1"].get("decision") or {}).get("why")) for b in ARMS if not (runs[b]["1"].get("decision") or {}).get("available")})
    return "insufficient evidence", f"R6: P0 mechanism {st['mechanism']}, first fail {st['first_fail']}; no-plan reasons {whys}"


def search_truncation(res, rows):
    """CPU-dependent search truncation: any B1/B13 budget stop, any decision near the 60 s / 4,000-node limits."""
    worst = {"planning_s": 0.0, "nodes": 0}
    stops, near = [], []
    for s in res["outcomes"]["refusals"]:
        runs = rows[s["key"]]["branches"]["refusal"]["runs"]
        for b in ARMS:
            for r in ("1", "2", "3"):
                d = runs[b][r].get("decision") or {}
                ps, nd = d.get("planning_s") or 0.0, d.get("nodes") or 0
                worst["planning_s"], worst["nodes"] = max(worst["planning_s"], ps), max(worst["nodes"], nd)
                if ps >= 0.8 * PLAN_LIMIT_S or nd >= 0.8 * NODE_LIMIT:
                    near.append((s["key"], b, r, ps, nd))
        for b in ("B1", "B13"):
            stops += [(s["key"], b, x["budget_stop"]) for x in (s["arms"][b].get("b1") or []) if x.get("budget_stop")]
    return {"budget_stops": stops, "decisions_at_or_above_80pct_of_a_limit": near, "max_planning_s": round(worst["planning_s"], 2), "max_nodes": worst["nodes"],
            "limits": {"plan_s": PLAN_LIMIT_S, "nodes": NODE_LIMIT}}


def f061(res):
    """Whether extra planning opportunities became execution success: B-arm moves dispatched vs completed, and how
    each B-arm run ended."""
    out = {}
    for b in ARMS:
        a = res["outcomes"]["arms"][b]
        out[b] = {"moves_dispatched": a["moves_dispatched"], "completed": a["kept_completed"] + a["reselected_completed"],
                  "reselected": a["reselected"], "regressions": a["regressions"]}
    return out


def ends(res, rows):
    c = {b: Counter() for b in ARMS}
    for s in res["outcomes"]["refusals"]:
        runs = rows[s["key"]]["branches"]["refusal"]["runs"]
        for b in ARMS:
            for x in executed_runs(runs, b):
                c[b][x.get("end")] += 1
    return {b: dict(v) for b, v in c.items()}


def main(stage):
    res, rows, man = load(stage)
    mech = {}
    for s in res["outcomes"]["refusals"]:
        m, why = mechanism(s, rows[s["key"]], man)
        mech[s["key"]] = {"mechanism": m, "rule": why, "p0": man[s["key"]]["strata"]["mechanism"], "first_fail": man[s["key"]]["strata"]["first_fail"],
                          "pending_after_b13": ((rows[s["key"]]["branches"]["refusal"]["runs"]["B13"]["1"].get("decision") or {}).get("b1") or {}).get("after")}
    unresolved = {k: v for k, v in mech.items() if v["mechanism"]}
    rep = {"schema": "att3.p1a.addendum_report.v1", "stage": str(stage), "funnel": funnel(res, rows), "incremental": incremental(res),
           "earliest_limiting_mechanism": {"counts": dict(Counter(v["mechanism"] for v in unresolved.values())), "per_refusal": mech},
           "search_truncation": search_truncation(res, rows), "f061": {"moves": f061(res), "run_ends": ends(res, rows)}}
    (stage / "addendum_report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    return rep


if __name__ == "__main__":
    st = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out/att3p1a/pilot"
    r = main(st)
    print(json.dumps({k: r[k] for k in ("funnel", "incremental", "search_truncation")}, indent=1, default=str))
    print(json.dumps(r["earliest_limiting_mechanism"]["counts"], indent=1))
    print(json.dumps(r["f061"], indent=1))
