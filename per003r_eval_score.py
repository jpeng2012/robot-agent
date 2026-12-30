#!/usr/bin/env python3
"""PER003-R protected ring-validity evaluation, scoring side (reads the truth). Criteria with their denominators and
exact intervals; frozen with the protocol (docs/per003r_evaluation_protocol.md) before any protected set is rendered.

  <VABAR python> per003r_eval_score.py <render_dir> <estimates.json> <summary.json>

Definitions
  observation    one wrench in one camera frame of one scene. Observations of a scene are NOT independent samples
  unit           a (scene, wrench) pair: the independent configuration
  inaccurate     ring centre error above 2 mm, or normal error above 5 degrees;  catastrophic: above 5 mm or 15 degrees
  accurate       an estimate of the unchanged estimator (S0) that is not inaccurate
  valid          an S0 estimate that passes the truth-free checks of per003r_ring.py (S1)
  Q1  among valid estimates: no catastrophic one and at most 5% inaccurate
  Q2  at least 70% of the accurate S0 estimates are valid
  Q3  at least 90% of the units that have any S0 estimate have a valid estimate from at least one camera
  Q4  valid estimates: centre error median below 0.5 mm and 95th percentile below 2 mm (linear interpolation)
  Q5  (unknown thickness only) no valid estimate is more than 4 mm off along the ring's axis
A criterion with an empty denominator is not evaluable and counts as not met. Conditions are never pooled; sets are never pooled."""
import json
import sys
from pathlib import Path

from scipy import stats

import per003r_score as D


def cp(k, n, level=0.95):
    if n == 0:
        return None
    a = (1 - level) / 2
    return [round(0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1)), 4), round(1.0 if k == n else float(stats.beta.ppf(1 - a, k + 1, n - k)), 4)]


def prop(k, n):
    return {"count": int(k), "of": int(n), "share": round(k / n, 4) if n else None, "interval_95": cp(k, n)}


def criteria(rows, known):
    av = [r for r in rows if r["available"]]
    ok = [r for r in av if r["valid"]]
    acc = [r for r in av if not r["inaccurate"]]
    units = {}
    for r in rows:
        u = units.setdefault((r["scene"], r["wrench"]), [0, 0])
        u[0] += r["available"]
        u[1] += r["valid"]
    with_any = [u for u in units.values() if u[0]]
    cat, bad, kept = sum(r["catastrophic"] for r in ok), sum(r["inaccurate"] for r in ok), sum(r["valid"] for r in acc)
    ctr = D.dist([r["ctr"] for r in ok])
    c = {"Q1": {"valid_estimates": len(ok), "catastrophic": prop(cat, len(ok)), "inaccurate": prop(bad, len(ok)), "scenes_with_a_valid_estimate": len({r["scene"] for r in ok}), "units_with_a_valid_estimate": sum(1 for u in units.values() if u[1]),
                "cameras_with_a_valid_estimate": len({r["camera"] for r in ok}), "met": bool(ok and cat == 0 and bad / len(ok) <= 0.05)},
         "Q2": {"accurate_estimates_kept": prop(kept, len(acc)), "met": bool(acc and kept / len(acc) >= 0.70)},
         "Q3": {"units_with_any_estimate_that_keep_a_valid_one": prop(sum(1 for u in with_any if u[1]), len(with_any)), "of_all_units": prop(sum(1 for u in units.values() if u[1]), len(units)),
                "met": bool(with_any and sum(1 for u in with_any if u[1]) / len(with_any) >= 0.90)},
         "Q4": {"valid_center_error_mm": ctr, "met": bool(ctr and ctr["median"] < 0.5 and ctr["p95"] < 2.0)}}
    if not known:
        worst = max([r["along"] for r in ok], default=None)
        c["Q5"] = {"largest_along_axis_error_of_a_valid_estimate_mm": worst, "valid_estimates_above_4mm_along_the_axis": sum(r["along"] > 4 for r in ok), "met": bool(ok and all(r["along"] <= 4 for r in ok))}
    c["applicable"] = sorted(k for k in c if k.startswith("Q"))
    c["failed"] = sorted(k for k in c["applicable"] if not c[k]["met"])
    return c


def main(render_dir, est_path, out_path):
    meta = json.loads((Path(render_dir) / "meta.json").read_text())
    E = json.loads(Path(est_path).read_text())
    out = {"set": meta["set"], "task": meta["task"], "thresholds": E["thresholds"], "scenes": len(meta["scenes"]), "cameras": len(meta["cameras"]), "wrenches": meta["wrenches"], "units": len(meta["scenes"]) * len(meta["wrenches"]),
           "primary_condition": "unknown", "render_s_total": round(sum(meta["render_s"]), 3), "gpu_mib_max": max([x for x in meta["gpu_mib"] if x is not None], default=None), "conditions": {}}
    for cond in ("unknown", "known"):
        rows = D.rows_of([(render_dir, est_path)], cond)
        out["conditions"][cond] = {"criteria": criteria(rows, cond == "known"), "summary": D.summary(rows, cond == "known")}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    for cond in ("unknown", "known"):
        c = out["conditions"][cond]
        print("=====", meta["set"], cond, "FAILED:", c["criteria"]["failed"], "of", c["criteria"]["applicable"])
        print(json.dumps({k: v for k, v in c["criteria"].items() if k.startswith("Q")}))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
