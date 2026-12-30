"""Retrospective check of the archive-equivalence criterion (p1b_equiv) on every historical capture (CPU only):
P1a's archived refusals (each against itself), both ATT3-P1b-REP captures of the 15 development cases (against the
archive and against each other), the export rows of Q0 attempts 1, 2 and 3, and the ten D09 diagnostic captures.
Writes p1b_equiv_retro_att4.json (the criterion without the refusal-margin difference gate, with the three separate
classifications of `p1b_equiv.report`). p1b_equiv_retro.json is attempt 3's record under attempt 3's criterion: it is
preserved and never rewritten.

    python p1b_equiv_retro.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "p1a", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1b_equiv as EQ  # noqa: E402
import p1b_gap_analysis as GA  # noqa: E402
import p1b_q0 as Q  # noqa: E402
import p1b_rep_analysis as RA  # noqa: E402


OUT_NAME = "p1b_equiv_retro_att4.json"                                  # never attempt 3's p1b_equiv_retro.json


def three(v, archive_row, row):
    """The three separate classifications, with the opportunity when the capture recomputed the library decisions."""
    av = EQ.availability(row, "export") if row is not None else {}
    opp = EQ.opportunity(EQ.availability(archive_row, "archive"), av) if any(x is not None for x in av.values()) else None
    r = EQ.report(v, opp)
    return {"identity_same": r["A_failure_identity"]["same"], "variation": (r["B_variation"] or {}).get("level"),
            "beyond_envelope": (r["B_variation"] or {}).get("beyond_envelope"),
            "opportunity_consistent": None if opp is None else opp["consistent"], "opportunity_changed": None if opp is None else opp["changed"]}


def brief(v):
    m = v.get("metrics") or {}
    return {"class": v["class"], "why": v["why"], "beyond_envelope": v["beyond_envelope"], "binding": v.get("binding"),
            "unmatched_obstacles": len(v.get("unmatched_obstacles") or []),
            "metrics": {k: m.get(k) for k in ("est_pos_m", "est_yaw_rad", "obstacle_pos_m", "refusal_margin_m", "steps_spent")} if m else None}


def main():
    dev = Q.dev_panel()
    key = {e["case"]: e["key"] for e in dev}
    case = {k: c for c, k in key.items()}
    archive = GA.rows()
    arch = {c: EQ.record(archive[k], "archive") for c, k in key.items()}
    rep = RA.load(out_dir=HERE / "rep_evidence")
    rec = lambda r: None if r is None else {"e0": r["runtime"]["e0"], "episode": r["episode"]}   # noqa: E731
    out = {"criterion": {"ENVELOPE": EQ.ENVELOPE, "OUTER": EQ.OUTER, "VARIANT_TIE_M": EQ.VARIANT_TIE_M, "STEPS_SPENT_MAX": EQ.STEPS_SPENT_MAX,
                         "UNMATCHED_OBSTACLES_MAX": EQ.UNMATCHED_OBSTACLES_MAX},
           "sets": {}}
    S = out["sets"]
    S["p1a_archive_vs_itself"] = {c: brief(EQ.classify(arch[c], arch[c])) for c in key}
    for name, x, y in (("rep_A_vs_archive", "archive", "A"), ("rep_B_vs_archive", "archive", "B"), ("rep_B_vs_rep_A", "A", "B")):
        S[name] = {c: brief(EQ.classify(rec(rep[c][x]), rec(rep[c][y]))) for c in key}
    T = out["three_classifications"] = {}
    for name, d in (("q0_attempt1_export_vs_archive", "run1_export_stopped"), ("q0_attempt2_export_vs_archive", "run2_export_stopped"),
                    ("q0_attempt3_export_vs_archive", "run3_export_stopped")):
        rows = [json.loads(l) for f in sorted((HERE / "q0_evidence" / d / "roundq0e").glob("w*_P1A.jsonl")) for l in f.read_text().splitlines() if l.strip()]
        S[name] = {case[r["key"]]: brief(EQ.classify(arch[case[r["key"]]], EQ.record(r, "export"))) for r in rows}
        T[name] = {case[r["key"]]: three(EQ.classify(arch[case[r["key"]]], EQ.record(r, "export")), archive[r["key"]], r) for r in rows}
    rows = [json.loads(f.read_text().splitlines()[0]) for f in sorted((HERE / "d09_evidence").glob("roundd09_*/w00_P1A.jsonl"))]
    S["d09_diagnostic_vs_archive"] = {f"D09#{n:02d}": brief(EQ.classify(arch["D09"], EQ.record(r, "export"))) for n, r in enumerate(rows)}
    T["d09_diagnostic_vs_archive"] = {f"D09#{n:02d}": three(EQ.classify(arch["D09"], EQ.record(r, "export")), archive[key["D09"]], r) for n, r in enumerate(rows)}
    out["classes"] = {n: {c: v["class"] for c, v in sorted(s.items())} for n, s in S.items()}
    out["counts"] = {n: {k: sum(v["class"] == k for v in s.values()) for k in "ABCD"} for n, s in S.items()}
    out["tied_variant_cases"] = {n: sorted(c for c, v in s.items() if (v["binding"] or {}).get("relation") == "tied variant") for n, s in S.items()}
    (HERE / OUT_NAME).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for n in S:
        print(n, out["counts"][n], "not A:", {c: k for c, k in out["classes"][n].items() if k != "A"}, "tied variant:", out["tied_variant_cases"][n])


if __name__ == "__main__":
    main()
