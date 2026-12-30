#!/usr/bin/env python3
"""PER003-C scoring side: the only place a sequence's truth is read. Per identity and condition, the estimate served at
each step is compared with the shank's geometry AT THAT STEP.

  <VABAR python> per003c_score.py <sequence_dir> <run.json> <summary.json>

Definitions (fixed before the development sequence was scored):
  catastrophic / inaccurate   as in PER003: above 10 mm or 20 degrees / above 4 mm or 10 degrees, against the declared feature
  stale                       a served CACHED estimate whose feature has moved, or whose label has changed, since it was observed
  event                       a step at which the truth changes for an identity: the hook is displaced, or its label is swapped or restored
  detection latency           steps from an event until the condition stops serving geometry observed before the event
  recovery latency            steps from an event until the condition serves an estimate that is not inaccurate
  occlusion steps             steps in which the stateless condition T0 has no valid estimate"""
import json
import sys
from pathlib import Path

import numpy as np

import per002_score as S


def dist(x):
    x = np.abs(np.asarray([v for v in x if v is not None], dtype=np.float64))
    return None if len(x) == 0 else {"n": int(len(x)), "median": round(float(np.median(x)), 3), "p95": round(float(np.percentile(x, 95)), 3), "max": round(float(x.max()), 3)}


def err(served, truth_step, entity):
    sh = truth_step["shanks"][entity]["declared"]
    e = {"axis_point": served["axis_point"], "axis_direction": served["axis_direction"], "radius": served["radius"], "tip": served["tip"]}
    d = S.hook_score(e, sh)
    return {"tip": d["tip_error_mm"], "pos": d["axis_position_error_mm"], "ang": d["axis_angle_error_deg"], "catastrophic": bool(d["tip_error_mm"] > 10 or d["axis_position_error_mm"] > 10 or d["axis_angle_error_deg"] > 20),
            "inaccurate": bool(d["tip_error_mm"] > 4 or d["axis_position_error_mm"] > 4 or d["axis_angle_error_deg"] > 10)}


def main(seq_dir, run_path, out_path):
    truth = json.loads((Path(seq_dir) / "truth.json").read_text())["steps"]
    meta = json.loads((Path(seq_dir) / "meta.json").read_text())
    run = json.loads(Path(run_path).read_text())
    out = {"sequence": run["sequence"], "steps": len(truth), "phases": [s["phase"] for s in truth], "conditions": {}, "render_s_per_step_all_cameras": dist(meta["render_s"]), "gpu_mib_max": max([x for x in meta["gpu_mib"] if x is not None], default=None),
           "estimating_every_camera_every_step": run["all_cameras_cost"]}
    for cond, idents in run["conditions"].items():
        out["conditions"][cond] = {}
        for ident, r in idents.items():
            # what this identity's label really points at, and where that thing is, per step
            state = [(s["labels"][ident], tuple(s["hook_shift_m"][s["labels"][ident]])) for s in truth]
            events = [{"t": i, "what": ("label changed" if state[i][0] != state[i - 1][0] else "hook displaced"), "visible_to_T0": None} for i in range(1, len(state)) if state[i] != state[i - 1]]
            occl = [x["served"] is None for x in r["T0"]]
            res = {"events": events, "occlusion_steps_T0_has_no_estimate": int(sum(occl))}
            for ev in events:
                ev["visible_to_T0"] = not occl[ev["t"]]
            for name in ("T0", "T1", "T2"):
                rows = []
                for x, s in zip(r[name], truth):
                    row = {"t": x["t"], "phase": s["phase"], "available": x["served"] is not None, "source": x["source"], "calls": x["calls"], "seconds": x["seconds"], "evidence": x.get("evidence")}
                    if x["served"] is not None:
                        row.update(err(x["served"], s, s["labels"][ident]))
                        row["stale"] = bool(x["source"] == "cache" and state[x["observed_time"]] != state[x["t"]])
                    rows.append(row)
                av = [q for q in rows if q["available"]]
                lat = []
                for ev in events:
                    t0 = ev["t"]
                    det = next((q["t"] - t0 for q, x in zip(rows[t0:], r[name][t0:]) if not (x["source"] == "cache" and x.get("observed_time", t0) < t0)), None)
                    rec = next((q["t"] - t0 for q in rows[t0:] if q["available"] and not q["inaccurate"]), None)
                    lat.append({"t": t0, "what": ev["what"], "visible_to_T0": ev["visible_to_T0"], "detection_latency_steps": det, "recovery_latency_steps": rec})
                swapped = [(x, t_) for x, t_ in zip(r[name], truth) if t_["labels"][ident] != ident and x["served"] is not None]
                ambiguity = {"steps_with_swapped_labels": sum(t_["labels"][ident] != ident for t_ in truth), "served": len(swapped),
                             "tip_error_against_what_the_label_points_at_mm": dist([err(x["served"], t_, t_["labels"][ident])["tip"] for x, t_ in swapped]),
                             "tip_error_against_the_physical_object_mm": dist([err(x["served"], t_, ident)["tip"] for x, t_ in swapped])}
                by_phase = {}
                for q in rows:
                    p = by_phase.setdefault(q["phase"], {"steps": 0, "available": 0, "inaccurate": 0})
                    p["steps"] += 1
                    p["available"] += q["available"]
                    p["inaccurate"] += bool(q.get("inaccurate"))
                res[name] = {"available": len(av), "of": len(rows), "available_in_occlusion_steps": sum(q["available"] for q, o in zip(rows, occl) if o), "tip_error_mm": dist([q["tip"] for q in av]), "axis_position_mm": dist([q["pos"] for q in av]),
                             "axis_direction_deg": dist([q["ang"] for q in av]), "catastrophic": sum(q["catastrophic"] for q in av), "inaccurate": sum(q["inaccurate"] for q in av), "accurate_steps": sum(not q["inaccurate"] for q in av),
                             "stale_served": sum(q.get("stale", False) for q in av), "stale_tip_error_mm": dist([q["tip"] for q in av if q.get("stale")]), "served_from_cache": sum(q["source"] == "cache" for q in av),
                             "estimator_calls": sum(q["calls"] for q in rows), "perception_seconds": round(sum(q["seconds"] for q in rows), 3), "unverifiable_steps": sum(q["evidence"] == "unverifiable" for q in rows),
                             "contradicted_steps": sum(q["evidence"] == "contradicted" for q in rows), "supported_steps": sum(q["evidence"] == "supported" for q in rows), "events": lat, "by_phase": by_phase, "identity_ambiguity": ambiguity,
                             "per_step": "".join(("X" if q["catastrophic"] else "x" if q["inaccurate"] else ("s" if q.get("stale") else "c" if q["source"] == "cache" else "n")) if q["available"] else "-" for q in rows)}
            out["conditions"][cond][ident] = res
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    print("legend per step: n current estimate, c cached, s stale cached but still accurate, x inaccurate, X catastrophic, - unavailable")
    for cond, idents in out["conditions"].items():
        for ident, res in idents.items():
            print("=====", cond, ident, "events", [(e["t"], e["what"], "visible" if e["visible_to_T0"] else "occluded") for e in res["events"]], "occlusion steps", res["occlusion_steps_T0_has_no_estimate"])
            for n in ("T0", "T1", "T2"):
                x = res[n]
                print(" ", n, x["per_step"], "avail", x["available"], "in occl", x["available_in_occlusion_steps"], "accurate", x["accurate_steps"], "inacc", x["inaccurate"], "cat", x["catastrophic"], "stale", x["stale_served"], x["stale_tip_error_mm"] and x["stale_tip_error_mm"]["max"],
                      "tip", x["tip_error_mm"] and (x["tip_error_mm"]["median"], x["tip_error_mm"]["max"]), "calls", x["estimator_calls"], "s", x["perception_seconds"], "unverif", x["unverifiable_steps"], "lat", [(e["t"], e["detection_latency_steps"], e["recovery_latency_steps"]) for e in x["events"]])


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
