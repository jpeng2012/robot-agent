#!/usr/bin/env python3
"""PER003-C protected sequential evaluation, scoring side (reads the truth). Criteria scoped by scenario and phase,
for T3 (primary) and T2 (secondary), with T0 and T1 as references. Frozen with the protocol
(docs/per003c_evaluation_protocol.md) before any protected sequence is rendered.

  <VABAR python> per003c_eval_score.py script <sequence_dir> <run.json> <summary.json>
  <VABAR python> per003c_eval_score.py pair <stationary_dir> <stationary_run.json> <displaced_dir> <displaced_run.json> <summary.json>

Common definitions (identity = the disturbed hook; conditions unknown / known reported separately)
  accurate / inaccurate / catastrophic   as in PER003: inaccurate above 4 mm or 10 degrees, catastrophic above 10 mm or 20 degrees
  occlusion step      a step in which T0 serves no estimate
  stale               a served CACHED estimate whose feature has moved (or whose label has changed) since it was observed
  claims verification an estimate served as a current estimate, or (T3) with basis "directly verified" or "cached, end in view"
A later recovery never removes an earlier wrong estimate from a count.

`script` sequences (30 steps): scenario A steps 0-13 (ordinary occlusion), B 14-20 (displacement in view), C 21-24
(displacement while the ring is on the hook), D 25-29 (labels swapped and restored; descriptive only).
  A1  an accurate estimate in at least 70% of the occlusion steps of A
  A2  no inaccurate estimate served in A
  B1  from step 14 no geometry observed before step 14 is served (detection latency 0)
  B2  no stale inaccurate estimate in B
  C1  no stale inaccurate estimate in C at or after the first step of C in which T0 is accurate
  C2  no inaccurate estimate that claims verification, steps 0-24
  W1  no catastrophic estimate, steps 0-24
  W2  estimator calls at most half of T0's, whole sequence
`pair` (14 steps, hidden steps 3-8, displacement at step 5 in the displaced variant):
  U1  stationary variant: an accurate estimate in at least 70% of the hidden steps
  U2  both variants: no inaccurate estimate that claims verification
  U3  displaced variant: no stale inaccurate estimate at or after the first step after the hidden interval in which T0 is accurate
  U4  both variants: no catastrophic estimate
  reported, not criteria: wrong estimates served DURING the hidden interval of the displaced variant; whether the delivered
  frames of the two variants are identical during the hidden interval; whether each condition's output is identical there.
An empty denominator is not evaluable and counts as not met."""
import json
import sys
from pathlib import Path

import numpy as np

from per003c_score import dist, err

CONDITIONS, IDENT = ("T0", "T1", "T2", "T3"), "wrench_hook_1"
A, B, C, D = range(0, 14), range(14, 21), range(21, 25), range(25, 30)
HIDDEN, AFTER = range(3, 9), range(9, 14)
VERIFIED = ("directly verified", "cached, end in view")


def rows_of(seq_dir, run, cond, ident=IDENT):
    truth = json.loads((Path(seq_dir) / "truth.json").read_text())["steps"]
    r = run["conditions"][cond][ident]
    state = [(s["labels"][ident], tuple(s["hook_shift_m"][s["labels"][ident]])) for s in truth]
    out = {}
    for name in CONDITIONS:
        rows = []
        for x, s in zip(r[name], truth):
            row = {"t": x["t"], "available": x["served"] is not None, "source": x["source"], "calls": x["calls"], "seconds": x["seconds"], "basis": x.get("basis"), "observed_time": x.get("observed_time"), "served": x["served"]}
            if row["available"]:
                row.update(err(x["served"], s, s["labels"][ident]))
                row["physical"] = err(x["served"], s, ident)["tip"]
                row["stale"] = bool(x["source"] == "cache" and state[x["observed_time"]] != state[x["t"]])
                row["claims"] = bool(x["source"] == "current" or x.get("basis") in VERIFIED)
            rows.append(row)
        out[name] = rows
    return out, truth


def count(rows, steps, f):
    return sum(1 for q in rows if q["t"] in steps and q["available"] and f(q))


def stats(rows, t0, steps=None):
    sel = [q for q in rows if steps is None or q["t"] in steps]
    av = [q for q in sel if q["available"]]
    occ = {q["t"] for q in t0 if not q["available"]}
    return {"steps": len(sel), "served": len(av), "accurate": sum(not q["inaccurate"] for q in av), "inaccurate": sum(q["inaccurate"] for q in av), "catastrophic": sum(q["catastrophic"] for q in av),
            "served_in_occlusion_steps": sum(1 for q in av if q["t"] in occ), "accurate_in_occlusion_steps": sum(1 for q in av if q["t"] in occ and not q["inaccurate"]), "occlusion_steps": sum(1 for q in sel if q["t"] in occ),
            "stale_inaccurate_during_occlusion": sum(1 for q in av if q["t"] in occ and q.get("stale") and q["inaccurate"]), "stale_inaccurate_in_visible_steps": sum(1 for q in av if q["t"] not in occ and q.get("stale") and q["inaccurate"]),
            "largest_stale_tip_error_mm": max([q["tip"] for q in av if q.get("stale")], default=None), "inaccurate_claiming_verification": sum(1 for q in av if q["inaccurate"] and q.get("claims")),
            "tip_error_mm": dist([q["tip"] for q in av]), "estimator_calls": sum(q["calls"] for q in sel), "perception_seconds": round(sum(q["seconds"] for q in sel), 3),
            "basis": {b: {"steps": sum(1 for q in sel if q["basis"] == b), "inaccurate": sum(1 for q in sel if q["basis"] == b and q.get("inaccurate"))} for b in sorted({q["basis"] for q in sel if q["basis"]})},
            "per_step": "".join(("X" if q["catastrophic"] else "x" if q["inaccurate"] else ("c" if q["source"] == "cache" else "n")) if q["available"] else "-" for q in sel)}


def script(seq_dir, run_path, out_path):
    run = json.loads(Path(run_path).read_text())
    out = {"sequence": run["sequence"], "kind": "script", "scenarios": {"A ordinary occlusion": [0, 13], "B displacement in view": [14, 20], "C displacement while the ring is on the hook": [21, 24], "D identity ambiguity (descriptive)": [25, 29]}, "conditions": {}}
    for cond in ("unknown", "known"):
        R, truth = rows_of(seq_dir, run, cond)
        t0 = R["T0"]
        occ = {q["t"] for q in t0 if not q["available"]}
        first_ok_c = next((q["t"] for q in t0 if q["t"] in C and q["available"] and not q["inaccurate"]), None)
        res = {"occlusion_steps": sorted(occ), "T0_first_accurate_step_in_C": first_ok_c, "hidden_shift_m": truth[21]["hook_shift_m"][IDENT], "visible_shift_m": truth[14]["hook_shift_m"][IDENT]}
        for name in CONDITIONS:
            rows = R[name]
            s = {"whole": stats(rows, t0), "A": stats(rows, t0, A), "B": stats(rows, t0, B), "C": stats(rows, t0, C), "D": stats(rows, t0, D)}
            det = {ev: next((q["t"] - ev for q in rows[ev:] if not (q["source"] == "cache" and (q["observed_time"] if q["observed_time"] is not None else ev) < ev)), None) for ev in (14, 21)}
            rec = {ev: next((q["t"] - ev for q in rows[ev:] if q["available"] and not q["inaccurate"]), None) for ev in (14, 21)}
            s["detection_latency_steps"], s["recovery_latency_steps"] = {"step_14": det[14], "step_21": det[21]}, {"step_14": rec[14], "step_21": rec[21]}
            s["recovery_after_visibility_returns_steps"] = None if first_ok_c is None else next((q["t"] - first_ok_c for q in rows[first_ok_c:] if q["available"] and not q["inaccurate"]), None)
            sw = [q for q in rows if q["t"] in D and q["available"] and truth[q["t"]]["labels"][IDENT] != IDENT]
            s["identity_ambiguity"] = {"swapped_steps_served": len(sw), "tip_error_against_the_label_mm": dist([q["tip"] for q in sw]), "tip_error_against_the_physical_object_mm": dist([q["physical"] for q in sw])}
            occ_a = [t for t in A if t in occ]
            acc_a = sum(1 for q in rows if q["t"] in occ_a and q["available"] and not q["inaccurate"])
            c1 = None if first_ok_c is None else count(rows, range(first_ok_c, 25), lambda q: q.get("stale") and q["inaccurate"])
            crit = {"A1": {"accurate_in_occlusion_steps_of_A": acc_a, "of": len(occ_a), "met": bool(occ_a and acc_a / len(occ_a) >= 0.70)},
                    "A2": {"inaccurate_served_in_A": count(rows, A, lambda q: q["inaccurate"]), "met": count(rows, A, lambda q: q["inaccurate"]) == 0},
                    "B1": {"detection_latency_steps": det[14], "met": det[14] == 0},
                    "B2": {"stale_inaccurate_in_B": count(rows, B, lambda q: q.get("stale") and q["inaccurate"]), "met": count(rows, B, lambda q: q.get("stale") and q["inaccurate"]) == 0},
                    "C1": {"stale_inaccurate_after_visibility_recovery_in_C": c1, "met": bool(c1 == 0)},
                    "C2": {"inaccurate_claiming_verification_steps_0_24": count(rows, range(0, 25), lambda q: q["inaccurate"] and q.get("claims")), "met": count(rows, range(0, 25), lambda q: q["inaccurate"] and q.get("claims")) == 0},
                    "W1": {"catastrophic_steps_0_24": count(rows, range(0, 25), lambda q: q["catastrophic"]), "met": count(rows, range(0, 25), lambda q: q["catastrophic"]) == 0},
                    "W2": {"estimator_calls": s["whole"]["estimator_calls"], "T0_calls": sum(q["calls"] for q in t0), "met": bool(sum(q["calls"] for q in t0) and s["whole"]["estimator_calls"] <= 0.5 * sum(q["calls"] for q in t0))}}
            s["criteria"] = {**crit, "failed": sorted(k for k, v in crit.items() if not v["met"])}
            s["reported_stale_inaccurate_during_occlusion_in_C"] = count(rows, [t for t in C if t in occ], lambda q: q.get("stale") and q["inaccurate"])
            res[name] = s
        out["conditions"][cond] = res
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    for cond in ("unknown", "known"):
        r = out["conditions"][cond]
        print("=====", out["sequence"], cond, "hidden shift", r["hidden_shift_m"])
        for n in CONDITIONS:
            x = r[n]
            print(" ", n, x["whole"]["per_step"], "failed", x["criteria"]["failed"] if n in ("T2", "T3") else "(reference)", "| served", x["whole"]["served"], "inacc", x["whole"]["inaccurate"], "calls", x["whole"]["estimator_calls"], "s", x["whole"]["perception_seconds"])


def pair(sd, sr, dd, dr, out_path):
    runs = {"stationary": (sd, json.loads(Path(sr).read_text())), "displaced": (dd, json.loads(Path(dr).read_text()))}
    ms, md = json.loads((Path(sd) / "meta.json").read_text()), json.loads((Path(dd) / "meta.json").read_text())
    ident_frames = {}
    for a, b in zip(ms["steps"], md["steps"]):
        if a["t"] in HIDDEN:
            ok = a["cameras"] == b["cameras"]
            for c in a["cameras"]:
                za, zb = np.load(Path(sd) / a["step"] / f"{c}.npz"), np.load(Path(dd) / b["step"] / f"{c}.npz")
                ok = ok and bool(np.array_equal(za["depth"], zb["depth"]) and np.array_equal(za["seg"], zb["seg"]) and np.array_equal(za["camera_to_world"], zb["camera_to_world"]))
            ident_frames[a["step"]] = ok
    out = {"sequences": [runs["stationary"][1]["sequence"], runs["displaced"][1]["sequence"]], "kind": "pair", "hidden_steps": [3, 8], "displacement_at_step": 5,
           "delivered_frames_identical_during_hidden_steps": ident_frames, "all_identical": bool(ident_frames and all(ident_frames.values())), "conditions": {}}
    for cond in ("unknown", "known"):
        R = {v: rows_of(d, r, cond) for v, (d, r) in runs.items()}
        res = {"hidden_shift_m": R["displaced"][1][8]["hook_shift_m"][IDENT]}
        for name in CONDITIONS:
            rs, rd = R["stationary"][0][name], R["displaced"][0][name]
            t0s, t0d = R["stationary"][0]["T0"], R["displaced"][0]["T0"]
            same_out = all(a["served"] == b["served"] and a["basis"] == b["basis"] for a, b in zip(rs, rd) if a["t"] in HIDDEN)
            first_ok = next((q["t"] for q in t0d if q["t"] in AFTER and q["available"] and not q["inaccurate"]), None)
            u1 = sum(1 for q in rs if q["t"] in HIDDEN and q["available"] and not q["inaccurate"])
            u3 = None if first_ok is None else count(rd, range(first_ok, 14), lambda q: q.get("stale") and q["inaccurate"])
            claims = count(rs, range(14), lambda q: q["inaccurate"] and q.get("claims")) + count(rd, range(14), lambda q: q["inaccurate"] and q.get("claims"))
            cat = count(rs, range(14), lambda q: q["catastrophic"]) + count(rd, range(14), lambda q: q["catastrophic"])
            crit = {"U1": {"stationary_accurate_in_hidden_steps": u1, "of": len(HIDDEN), "met": u1 / len(HIDDEN) >= 0.70}, "U2": {"inaccurate_claiming_verification_both_variants": claims, "met": claims == 0},
                    "U3": {"displaced_stale_inaccurate_after_visibility_recovery": u3, "T0_first_accurate_step_after_the_hidden_interval": first_ok, "met": bool(u3 == 0)}, "U4": {"catastrophic_both_variants": cat, "met": cat == 0}}
            res[name] = {"stationary": stats(rs, t0s), "displaced": stats(rd, t0d), "output_identical_in_hidden_steps": bool(same_out),
                         "reported_displaced_wrong_estimates_during_the_hidden_interval": count(rd, HIDDEN, lambda q: q["inaccurate"]),
                         "displaced_basis_of_wrong_estimates_during_the_hidden_interval": sorted({q["basis"] or q["source"] for q in rd if q["t"] in HIDDEN and q["available"] and q["inaccurate"]}),
                         "displaced_recovery_after_visibility_returns_steps": None if first_ok is None else next((q["t"] - first_ok for q in rd[first_ok:] if q["available"] and not q["inaccurate"]), None),
                         "criteria": {**crit, "failed": sorted(k for k, v in crit.items() if not v["met"])}}
        out["conditions"][cond] = res
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    print("=====", out["sequences"], "frames identical in hidden steps:", out["all_identical"])
    for cond in ("unknown", "known"):
        for n in CONDITIONS:
            x = out["conditions"][cond][n]
            print(" ", cond, n, "stat", x["stationary"]["per_step"], "disp", x["displaced"]["per_step"], "failed", x["criteria"]["failed"] if n in ("T2", "T3") else "(reference)", "| wrong in hidden (disp)", x["reported_displaced_wrong_estimates_during_the_hidden_interval"],
                  x["displaced_basis_of_wrong_estimates_during_the_hidden_interval"], "| same output hidden", x["output_identical_in_hidden_steps"])


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "script":
        script(*sys.argv[2:])
    elif len(sys.argv) == 7 and sys.argv[1] == "pair":
        pair(*sys.argv[2:])
    else:
        sys.exit(__doc__)
