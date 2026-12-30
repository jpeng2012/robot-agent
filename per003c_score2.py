#!/usr/bin/env python3
"""PER003-C scoring for T0 to T3 (reads a sequence's truth). As per003c_score.py, with the errors kept apart by WHEN they
are served: during occlusion (steps in which the stateless condition T0 has no valid estimate) and after visibility has
returned (steps in which T0 has one). A later recovery never removes an earlier stale estimate from the count.

  <VABAR python> per003c_score2.py <sequence_dir> <run.json> <summary.json>

  recovery after visibility returns   for an event, the steps from the first step at or after it in which T0 has an
                                      accurate estimate until the condition serves an accurate one"""
import json
import sys
from pathlib import Path

from per003c_score import dist, err

CONDITIONS = ("T0", "T1", "T2", "T3")


def main(seq_dir, run_path, out_path):
    truth = json.loads((Path(seq_dir) / "truth.json").read_text())["steps"]
    meta = json.loads((Path(seq_dir) / "meta.json").read_text())
    run = json.loads(Path(run_path).read_text())
    out = {"sequence": run["sequence"], "steps": len(truth), "phases": [s["phase"] for s in truth], "render_s_total": round(sum(meta["render_s"]), 3), "conditions": {}}
    for cond, idents in run["conditions"].items():
        out["conditions"][cond] = {}
        for ident, r in idents.items():
            state = [(s["labels"][ident], tuple(s["hook_shift_m"][s["labels"][ident]])) for s in truth]
            events = [{"t": i, "what": ("label changed" if state[i][0] != state[i - 1][0] else "hook displaced")} for i in range(1, len(state)) if state[i] != state[i - 1]]
            scored = {}
            for name in CONDITIONS:
                rows = []
                for x, s in zip(r[name], truth):
                    row = {"t": x["t"], "available": x["served"] is not None, "source": x["source"], "calls": x["calls"], "seconds": x["seconds"], "basis": x.get("basis"), "reestimation": x.get("reestimation")}
                    if row["available"]:
                        row.update(err(x["served"], s, s["labels"][ident]))
                        row["stale"] = bool(x["source"] == "cache" and state[x["observed_time"]] != state[x["t"]])
                    rows.append(row)
                scored[name] = rows
            occl = [not q["available"] for q in scored["T0"]]
            t0_ok = [q["available"] and not q["inaccurate"] for q in scored["T0"]]
            for ev in events:
                ev["during_occlusion"] = bool(occl[ev["t"]])
                ev["T0_first_accurate_at"] = next((i for i in range(ev["t"], len(truth)) if t0_ok[i]), None)
            res = {"events": events, "occlusion_steps": int(sum(occl)), "visible_steps": int(len(occl) - sum(occl))}
            for name in CONDITIONS:
                rows = scored[name]
                av = [q for q in rows if q["available"]]
                part = lambda sel: {"steps": sum(sel), "served": sum(q["available"] for q, o in zip(rows, sel) if o), "accurate": sum(q["available"] and not q["inaccurate"] for q, o in zip(rows, sel) if o),   # noqa: E731
                                    "inaccurate": sum(bool(q.get("inaccurate")) for q, o in zip(rows, sel) if o), "catastrophic": sum(bool(q.get("catastrophic")) for q, o in zip(rows, sel) if o),
                                    "stale_served": sum(bool(q.get("stale")) for q, o in zip(rows, sel) if o), "stale_inaccurate": sum(bool(q.get("stale") and q.get("inaccurate")) for q, o in zip(rows, sel) if o),
                                    "largest_stale_tip_error_mm": max([q["tip"] for q, o in zip(rows, sel) if o and q.get("stale")], default=None), "tip_error_mm": dist([q["tip"] for q, o in zip(rows, sel) if o and q["available"]])}
                lat = []
                for ev in events:
                    t0 = ev["t"]
                    det = next((q["t"] - t0 for q, x in zip(rows[t0:], r[name][t0:]) if not (x["source"] == "cache" and x.get("observed_time", t0) < t0)), None)
                    rec = next((q["t"] - t0 for q in rows[t0:] if q["available"] and not q["inaccurate"]), None)
                    fa = ev["T0_first_accurate_at"]
                    rec_vis = None if fa is None else next((q["t"] - fa for q in rows[fa:] if q["available"] and not q["inaccurate"]), None)
                    lat.append({"t": t0, "what": ev["what"], "during_occlusion": ev["during_occlusion"], "detection_latency_steps": det, "recovery_latency_steps": rec, "recovery_latency_after_visibility_returns_steps": rec_vis})
                basis = {}
                for q in rows:
                    if q["basis"]:
                        b = basis.setdefault(q["basis"], {"steps": 0, "inaccurate": 0})
                        b["steps"] += 1
                        b["inaccurate"] += bool(q.get("inaccurate"))
                swapped = [(x, t_) for x, t_ in zip(r[name], truth) if t_["labels"][ident] != ident and x["served"] is not None]
                res[name] = {"served": len(av), "of": len(rows), "accurate": sum(not q["inaccurate"] for q in av), "inaccurate": sum(q["inaccurate"] for q in av), "catastrophic": sum(q["catastrophic"] for q in av),
                             "during_occlusion": part(occl), "after_visibility_returns": part([not o for o in occl]), "tip_error_mm": dist([q["tip"] for q in av]), "axis_direction_deg": dist([q["ang"] for q in av]),
                             "estimator_calls": sum(q["calls"] for q in rows), "reestimations": sum(1 for q in rows if q["reestimation"]), "reestimation_calls": sum(q["calls"] for q in rows if q["reestimation"]),
                             "reestimation_reasons": {k: sum(1 for q in rows if q["reestimation"] == k) for k in sorted({q["reestimation"] for q in rows if q["reestimation"]})},
                             "perception_seconds": round(sum(q["seconds"] for q in rows), 3), "events": lat, "basis": basis,
                             "identity_ambiguity": {"served": len(swapped), "tip_error_against_the_label_mm": dist([err(x["served"], t_, t_["labels"][ident])["tip"] for x, t_ in swapped]),
                                                    "tip_error_against_the_physical_object_mm": dist([err(x["served"], t_, ident)["tip"] for x, t_ in swapped])},
                             "per_step": "".join(("X" if q["catastrophic"] else "x" if q["inaccurate"] else ("c" if q["source"] == "cache" else "n")) if q["available"] else "-" for q in rows)}
            out["conditions"][cond][ident] = res
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    for cond in ("unknown",):
        for ident, res in out["conditions"][cond].items():
            print("=====", out["sequence"], cond, ident, "events", [(e["t"], e["what"], "occluded" if e["during_occlusion"] else "visible") for e in res["events"]], "occlusion steps", res["occlusion_steps"])
            for n in CONDITIONS:
                x = res[n]
                print(" ", n, x["per_step"], "| served", x["served"], "inacc", x["inaccurate"], "cat", x["catastrophic"], "| occl: served", x["during_occlusion"]["served"], "accurate", x["during_occlusion"]["accurate"], "stale-inacc", x["during_occlusion"]["stale_inaccurate"],
                      "| visible: stale-inacc", x["after_visibility_returns"]["stale_inaccurate"], "| calls", x["estimator_calls"], "re-est", x["reestimations"], x["reestimation_calls"], "| s", x["perception_seconds"],
                      "| lat", [(e["t"], e["detection_latency_steps"], e["recovery_latency_steps"], e["recovery_latency_after_visibility_returns_steps"]) for e in x["events"]])
            print("   T3 basis", res["T3"]["basis"], res["T3"]["reestimation_reasons"])


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
