"""ATT4-P1 results (CPU): gates, matched verdicts and safety evidence from the frozen bench's own functions, plus descriptive
tables. Nothing here changes a gate or a verdict. Writes p1_results.json."""
import json
import statistics as S
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p1_bench as BN  # noqa: E402
import p1_record as RC  # noqa: E402


def med(v):
    v = [x for x in v if x is not None]
    return round(S.median(v), 5) if v else None


def opening_table(step):
    out, rows = {}, [r for r in BN.rows_of(step) if r.get("valid")]
    for o, v in BN.cells(step):
        for obj in (None, *BN.OBJECTS):
            rs = [r for r in rows if (r["opening"], r.get("view")) == (o, v) and obj in (None, r["object"])]
            mv = [r["move"] for r in rs]
            ap = [m.get("aperture") or {} for m in mv]
            out[f"{o}/{v}/{obj or 'all'}"] = {
                "n": len(rs), "complete": sum(r["stage"] == "complete" for r in rs), "grasped": sum(bool(m.get("grasped")) for m in mv), "stages": {s: sum(r["stage"] == s for r in rs) for s in BN.ORDER},
                "complete_exact_aim": sum(r["stage"] == "complete" for r in rs if r["aim_error_m"] == 0), "n_exact_aim": sum(r["aim_error_m"] == 0 for r in rs),
                "w_mm": med([1000 * r["w_m"] for r in rs if r["w_m"]]), "stops": [m["stop"] for m in mv if m.get("stop")], "reasons": [(m.get("skill_b") or {}).get("reason") for m, r in zip(mv, rs) if r["stage"] != "complete"],
                "steps": med([m["steps"] for m in mv]), "xy_err_mm": med([1000 * m["xy_err_m"] for m in mv if m.get("xy_err_m") is not None]),
                "contact_before_close": sum(bool(a.get("contact_before_close")) for a in ap), "preshape_steps": med([a.get("preshape_steps") for a in ap]), "reopen_steps": med([a.get("reopen_steps") for a in ap]),
                "first_close_err_mm": med([1000 * a["first_close_pos_err_m"] for a in ap if a.get("first_close_pos_err_m") is not None])}
    return out


def main():
    import p1a_pilot as PP
    run = json.loads((BN.OUT / "RUN.json").read_text())
    rows = {r["key"]: r for r in PP.rows(BN.OUT / "roundfinal")} if (BN.OUT / "roundfinal").exists() else {}
    cases, detail = {}, {}
    for c, key in BN.CASES.items():
        r = rows.get(key)
        br = (r or {}).get("branches") or {}
        runs = (br.get("refusal") or {}).get("runs") or {}
        cases[c] = {a: BN.matched_verdict(runs, a) for a in ("RT", "PA") if a in runs} if runs else None
        detail[c] = {"key": key, "seconds": r and round(r["seconds"], 1), "safety_stop": r and r.get("safety_stop"), "infrastructure": r and r.get("infrastructure"), "capture": br.get("capture"), "replay": br.get("replay"),
                     "arms": {a: [{"goals": sum(x["goals_end"]), "goals_S": sum(x["goals_S"]), "steps": x["steps"], "end": x["end"], "executed": x["executed"], "unsafe": x["safety"]["monitor_stop"] or x["safety"]["disturbed"],
                                   "disturbed_max_mm": round(1000 * x["safety"]["disturbed_max_m"], 2), "moves": x["moves"], "apertures": x.get("apertures"), "retreat": (x.get("decision") or {}).get("retreat"), "why": (x.get("decision") or {}).get("why"),
                                   "plan": ((x.get("decision") or {}).get("plan") or {}).get("steps")} for x in v.values()] for a, v in runs.items()}}
    pol = [json.loads(x) for x in (BN.OUT / "policy_checkpoints.jsonl").read_text().splitlines()] if (BN.OUT / "policy_checkpoints.jsonl").exists() else []
    res = [json.loads(x) for x in (BN.OUT / "resources.jsonl").read_text().splitlines()] if (BN.OUT / "resources.jsonl").exists() else []
    g = [[float(v) for v in x["gpu"].split(",")] for x in res if x["gpu"].count(",") == 3]
    out = {"end": run["end"], "finished": run["finished"], "gpu_worker_hours": round(sum(p["seconds"] for p in run["processes"]) / 3600, 3), "processes": run["processes"], "gates": run["gates"], "openings_for_m": run["openings_for_m"],
           "a1": opening_table("a1"), "a2": opening_table("a2"), "cases": cases, "detail": detail, "conclusion": BN.conclusion(run["gates"], cases), "recording": RC.completeness(BN.OUT / "paths"), "policy": pol,
           "resources": {"samples": len(res), "gpu_peak_mb": max((x[0] for x in g), default=None), "gpu_peak_c": max((x[2] for x in g), default=None), "ac_always": all(x["ac"] for x in res), "ram_min_mb": min((x["ram_available_mb"] for x in res), default=None)}}
    (HERE / "p1_results.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: out[k] for k in ("end", "gpu_worker_hours", "openings_for_m", "cases", "conclusion", "recording", "resources")}, indent=1, default=float))


if __name__ == "__main__":
    main()
