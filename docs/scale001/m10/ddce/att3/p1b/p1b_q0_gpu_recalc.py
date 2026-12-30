#!/usr/bin/env python3
"""ATT3-P1b core GPU forecast recalculated from the Q0 attempt-5 measurements (CPU; reads evidence only; prints JSON).

  python3 p1b_q0_gpu_recalc.py [EVIDENCE_DIR] [write]     default evidence: q0_evidence/run5_pass

The formulas and counts are p1b_budget.estimate's (same rounds, arms, repeats, predecessors); only the basis changes:
  process seconds   = a Q0 process's wall seconds less its executed branch seconds (start-up, regeneration to S, the
                      capture or its replay, the deferred diagnosis, decision checks); export = fresh capture (round 0),
                      execute = replay of a round-0 reference (rounds 1-4 and the final round's development cases)
  executed run      = the seconds of the executed generated or host runs of the two execution cases (C0 apart)
  generated planning = the decision's planning_s of those runs
The executed fraction is not measured by Q0 (its arms are witnesses and controls, not agent artifacts): expected keeps
P1a's, upper is 1. The final round's regression and unexposed cases are costed as fixed counts times the mean fresh
capture (no identity, no archived duration: the pre-pin rule). Two execution cases only: a forecast, not a bound."""
import glob
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p1b_budget as B  # noqa: E402
import p1b_panels as PN  # noqa: E402


def measured(ev):
    out = {}
    for rd, name in (("roundq0e", "export"), ("roundq0x", "execute")):
        run = json.loads((ev / rd / "RUN.json").read_text())
        rows = {}
        for f in sorted(glob.glob(str(ev / rd / "w*_P1A.jsonl"))):
            for line in open(f):
                if line.strip():
                    r = json.loads(line)
                    rows[r["list_index"]] = r
        proc, ex, c0, plan = [], [], [], []
        for p in run["processes"]:
            r = rows[p["first"]]
            b = 0.0
            for arm, reps in ((r["branches"].get("refusal") or {}).get("runs") or {}).items():
                for x in reps.values():
                    if x.get("executed") and not x.get("alias_of"):
                        s = float((x.get("cost") or {}).get("seconds") or 0.0)
                        b += s
                        (c0 if arm == "C0" else ex).append(s)
                        if arm != "C0" and isinstance((x.get("decision") or {}).get("planning_s"), (int, float)):
                            plan.append(float(x["decision"]["planning_s"]))
            proc.append(float(p["seconds"]) - b)
        out[name] = {"processes": len(proc), "process_s": {"mean": round(st.mean(proc), 1), "max": round(max(proc), 1)},
                     "gpu_worker_hours": round(run["gpu_worker_hours"], 3), "peak_gpu_used_mb": run.get("peak_gpu_used_mb")}
        if ex:
            out[name].update({"executed_runs": len(ex), "executed_run_s": {"mean": round(st.mean(ex), 2), "max": round(max(ex), 2)},
                              "c0_run_s_max": round(max(c0), 2), "planning_s": {"mean": round(st.mean(plan), 2), "max": round(max(plan), 2)}})
    return out


def recalc(ev):
    m = measured(ev)
    old = B.estimate(panel_independent=True)
    pan = PN.load()["panels"]
    n_dev, n_all = len(pan["development"]), sum(len(v) for v in pan.values())
    frac = old["basis"]["executed_fraction"]
    S, R = B.SESSIONS, B.REPEATS
    parts = {}
    for name, f, key, gp in (("expected", frac, "mean", B.G_PLAN_S["expected"]), ("upper", 1.0, "max", B.G_PLAN_S["upper"])):
        x = m["execute"]["executed_run_s"][key]
        fresh, replay = m["export"]["process_s"][key], m["execute"]["process_s"][key]

        def rnd(n, proc, arms, g):
            return n * (proc + R * (1 + arms * f) * x + g * gp)
        pred = S * (R * f * x + gp)
        p = {"round0_export_h": n_dev * fresh,
             "development_round_h": rnd(n_dev, replay, S, S),
             "final_h": (rnd(n_dev, replay, B.LIBRARY_ARMS + S + B.HOST_CONTROLS, S + B.HOST_CONTROLS)
                         + rnd(n_all - n_dev, fresh, B.LIBRARY_ARMS + S + B.HOST_CONTROLS, S + B.HOST_CONTROLS)),
             "predecessor_round_h": n_dev * pred, "predecessor_final_h": n_all * pred}
        p = {k: v / 3600 for k, v in p.items()}
        core = (p["round0_export_h"] + B.ROUNDS * p["development_round_h"] + (B.ROUNDS - 1) * p["predecessor_round_h"]
                + p["final_h"] + p["predecessor_final_h"])
        parts[name] = {**{k: round(v, 3) for k, v in p.items()}, "A_core_h": round(core, 2), "fits_cap": core <= B.CAP_GPU_H}
    return {"evidence": ev.name, "measured": m, "executed_fraction_expected_from_p1a": frac,
            "g_decision_planning_s_assumed": B.G_PLAN_S, "cases": {"development": n_dev, "final": n_all},
            "components": parts, "cap_gpu_worker_hours": B.CAP_GPU_H,
            "p1a_basis_forecast": {n: old["split_gpu_worker_hours"][n]["A_core_h"] for n in ("expected", "upper")},
            "p1a_basis": {k: old["basis"][k] for k in ("executed_branch_mean_s", "executed_branch_max_s", "startup_s", "overhead_per_p1a_refusal_s")}}


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "write"]
    res = recalc(Path(a[0]) if a else HERE / "q0_evidence" / "run5_pass")
    if "write" in sys.argv:
        (HERE / "p1b_q0_gpu_recalc.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
