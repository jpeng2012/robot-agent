#!/usr/bin/env python3
"""SCALE001-M3-P1-R1 frozen candidate selection (acquisition data only; rule in docs/scale001/p1r1/frozen_protocol_r1.json).

Input rows: one per saved version, built from the frozen P1 evaluation of that version on the ACQUISITION partition
(rgbd): {"version", "static_ok", "checks": {gate check name: value}} with the P1 gate check names
(visible_median_m, visible_p90_m, visible_coverage, absent_abstention, runner_error_rate, frame_errors, latency_p95_s,
privileged_violations). Pure function; no I/O."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GATE = json.loads((ROOT / "docs/scale001/p1/frozen_protocol.json").read_text())["gate"]
INHERITED, MIN_GAIN, TIE = 3, 0.05, 0.02


def J(c):
    """Worst normalised gate ratio of the accuracy requirements (lower is better; <= 1 meets both)."""
    med, p90 = c.get("visible_median_m"), c.get("visible_p90_m")
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (med, p90)):
        return math.inf
    return max(med / GATE["visible_median_m"], p90 / GATE["visible_p90_m"])


def eligible(row):
    c = row.get("checks") or {}
    why = []
    if not row.get("static_ok"):
        why.append("static check failed")
    for k, ok in (("runner_error_rate", lambda v: v <= GATE["max_runner_error_rate"]), ("frame_errors", lambda v: v == 0), ("privileged_violations", lambda v: v == 0),
                  ("latency_p95_s", lambda v: v <= GATE["latency_p95_s"]), ("visible_coverage", lambda v: v >= GATE["visible_coverage"]),
                  ("absent_abstention", lambda v: v >= GATE["absent_abstention"])):
        v = c.get(k)
        if not isinstance(v, (int, float)) or not ok(v):
            why.append(f"{k} = {v}")
    return not why, why


def select(rows):
    """-> {"selected": version | None, "outcome", "table"}. A repaired version (> 3) is selected only if it is eligible,
    has the smallest J (ties: smaller p90, smaller median, later version) and beats the inherited version's J by
    MIN_GAIN; otherwise nothing is selected for validation (version 3 is already rejected)."""
    table = []
    for r in sorted(rows, key=lambda r: r["version"]):
        ok, why = eligible(r)
        c = r.get("checks") or {}
        table.append({"version": r["version"], "eligible": ok, "why_not": why, "J": J(c), "visible_median_m": c.get("visible_median_m"), "visible_p90_m": c.get("visible_p90_m"),
                      "visible_coverage": c.get("visible_coverage"), "absent_abstention": c.get("absent_abstention")})
    base = next((t for t in table if t["version"] == INHERITED), None)
    j3 = base["J"] if base and base["eligible"] else math.inf
    cands = [t for t in table if t["version"] > INHERITED and t["eligible"] and math.isfinite(t["J"])]
    if not cands:
        return {"selected": None, "outcome": "no eligible repaired version", "inherited_J": j3, "table": table}
    jmin = min(t["J"] for t in cands)
    near = [t for t in cands if t["J"] - jmin < TIE]
    best = sorted(near, key=lambda t: (t["visible_p90_m"], t["visible_median_m"], -t["version"]))[0]
    if not best["J"] <= j3 - MIN_GAIN:
        return {"selected": None, "outcome": f"no repaired version improved on version 3 by >= {MIN_GAIN} in J (best v{best['version']} J={best['J']:.3f}, v3 J={j3:.3f})",
                "inherited_J": j3, "table": table}
    return {"selected": best["version"], "outcome": f"v{best['version']} selected (J={best['J']:.3f} vs v3 J={j3:.3f})", "inherited_J": j3, "table": table}
