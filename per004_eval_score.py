#!/usr/bin/env python3
"""PER004 protected evaluation: scoring. Harness side; reads rows.jsonl, steps.jsonl, gpu.jsonl and the consumption
diagnostic. Truth is used here and nowhere upstream.

  <project python> per004_eval_score.py <eval_dir> <out.json> [consumption=<per004_consume output>]

Official (0-4) and generated (6000-6023) layouts are scored separately and never summed. Programs are never pooled.
Counts with Wilson 95% intervals; paired transitions with an exact two-sided sign test on the discordant pairs. The
count objectives below are engineering objectives: none of them establishes statistical non-inferiority."""
import json
import math
import statistics
import sys
from pathlib import Path

RING, SHANK, TOOL = "wrench_1.ring", "wrench_hook_1.shank", "wrench_1"
CONDITIONS = ("G0", "G0v", "G1", "G2", "G1k", "G2k")
SENSOR = ("G1", "G2", "G1k", "G2k")
STRATA = {"official": range(0, 5), "generated": range(6000, 6024)}
WRONG = {"ring_center_mm": 4.0, "shank_tip_mm": 4.0, "shank_axis_deg": 5.0}                # the cache's own agreement distances
CATASTROPHIC = {"mm": 20.0, "deg": 15.0}
PAIRS = (("G0", "G0v"), ("G0v", "G1"), ("G0v", "G2"), ("G1", "G2"), ("G0v", "G1k"), ("G0v", "G2k"), ("G1k", "G2k"))
OBJECTIVES = {"K2_control_gate_G0_min": 22, "K4_margin_below_G0v": 3, "A_G2_absolute_min": 18}
LIFT_M = 0.05


def incorrect(step):
    """{feature: "incorrect" | "catastrophic"} for features SHOWN AS VALID in this observation and beyond WRONG."""
    out = {}
    for ref, e in (step.get("errors") or {}).items():
        if not (step["shown_features"].get(ref) or {}).get("valid") or (step["shown_features"][ref].get("source") or {}).get("origin"):
            continue                                                       # privileged entries (G0, G0v) are not estimates
        mm, deg = (e["center_mm"], 0.0) if "center_mm" in e else (e["tip_to_visible_mm"], e["axis_angle_deg"])
        if mm > (WRONG["ring_center_mm"] if "center_mm" in e else WRONG["shank_tip_mm"]) or deg > WRONG["shank_axis_deg"]:
            out[ref] = "catastrophic" if mm > CATASTROPHIC["mm"] or deg > CATASTROPHIC["deg"] else "incorrect"
    return out


def wilson(k, n, z=1.959964):
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def sign_test(b, c):
    n = b + c
    return None if not n else round(min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n), 4)


def stats(x):
    x = [v for v in x if v is not None]
    return {"n": len(x), "median": round(statistics.median(x), 4) if x else None, "max": round(max(x), 4) if x else None}


def physical(steps):
    if not steps or TOOL not in (steps[0]["true"].get("objects") or {}):
        return {"outcome": "no observation"}
    z0 = steps[0]["true"]["objects"][TOOL]["z"]
    enc = [any(k.split(".")[-1] == "encloses" and v for k, v in (s["true"].get("goal_feedback") or {}).items()) for s in steps]
    lifted, zl = any(s["true"]["objects"][TOOL]["z"] > z0 + LIFT_M for s in steps), steps[-1]["true"]["objects"][TOOL]["z"]
    opened = any((s.get("action") or {}).get("skill") == "set_gripper" and (s["action"].get("params") or [0])[0] > 0.02 and i > 4 for i, s in enumerate(steps))
    out = "not lifted" if not lifted else "threaded at the last observation" if enc[-1] else "lifted and dropped" if zl < z0 + LIFT_M else "lifted, not threaded at the last observation"
    return {"outcome": out, "lifted": lifted, "enclosed_at_some_observation": any(enc), "enclosed_at_end": enc[-1], "physical_steps": max(s["true"]["steps_used"] for s in steps), "released": opened}


def load(eval_dir, policy, cond):
    d = Path(eval_dir) / policy / cond
    if not (d / "rows.jsonl").exists():
        return None
    rows = {r["seed"]: r for r in map(json.loads, (d / "rows.jsonl").read_text().splitlines())}
    steps = {}
    if (d / "steps.jsonl").exists():
        for line in (d / "steps.jsonl").read_text().splitlines():
            s = json.loads(line)
            steps.setdefault(s["seed"], []).append(s)
    gpu = [json.loads(x) for x in (d / "gpu.jsonl").read_text().splitlines()] if (d / "gpu.jsonl").exists() else []
    return {"rows": rows, "steps": steps, "gpu": gpu, "complete": (d / "COMPLETE.json").exists(), "bytes": {f.name: f.stat().st_size for f in d.iterdir() if f.is_file()}}


def integrity(cell, cond):
    """K1 on the trace: no privileged ring or shank value among what a sensor arm was shown; nothing executed after a
    program failed on an unavailable feature (the failing observation is the episode's last)."""
    leaked, after = 0, 0
    for seed, steps in cell["steps"].items():
        for s in steps:
            for ref, t in (s["true"].get("features") or {}).items():
                f = (s.get("shown_features") or {}).get(ref) or {}
                if cond in SENSOR and any(k in f and f[k] == t[k] for k in ("center", "axis") if k in t):
                    leaked += 1
        r = cell["rows"].get(seed)
        if r and r.get("category") == "perception unavailable" and not steps[-1]["unavailable"]:
            after += 1
    return {"privileged_values_shown_in_sensor_arm": leaked, "episodes_with_a_skill_after_the_unavailable_failure": after}


def cell_summary(cell, cond, stratum, consumption):
    seeds = [s for s in STRATA[stratum] if s in cell["rows"]]
    rows = [cell["rows"][s] for s in seeds]
    task = [r for r in rows if r["category"] != "infrastructure or perception fault"]
    out = {"episodes": len(rows), "infrastructure_or_perception_faults": len(rows) - len(task), "success": sum(r["success"] for r in rows), "wilson95": wilson(sum(r["success"] for r in rows), len(rows)),
           "categories": {}, "physical_outcomes_of_failures": {}, "failures": []}
    steps_all = [s for sd in seeds for s in cell["steps"].get(sd, [])]
    for r in rows:
        out["categories"][r["category"]] = out["categories"].get(r["category"], 0) + 1
        if not r["success"]:
            ph = physical(cell["steps"].get(r["seed"], []))
            wrong_before = sum(bool(incorrect(s)) for s in cell["steps"].get(r["seed"], []))
            out["physical_outcomes_of_failures"][ph["outcome"]] = out["physical_outcomes_of_failures"].get(ph["outcome"], 0) + 1
            out["failures"].append({"seed": r["seed"], "category": r["category"], "end": r["end"], "physical": ph["outcome"], "first_unavailable": r.get("first_unavailable"), "observations_with_an_incorrect_shown_feature": wrong_before,
                                    "program_error": (r.get("program_error") or "")[-80:] or None})
    out["skills"], out["wall_s"], out["provider_s"] = stats([r["skills"] for r in rows]), stats([r["wall_s"] for r in rows]), stats([r.get("provider_s") for r in rows])
    out["operation_timeouts"], out["invalid_actions"] = sum(r.get("operation_timeouts") or 0 for r in rows), sum(r.get("invalid_actions") or 0 for r in rows)
    out["observations"] = len(steps_all)
    out["availability"] = {ref: {"shown_valid": sum(ref not in s["unavailable"] for s in steps_all), "of": len(steps_all)} for ref in (RING, SHANK)}
    out["errors_mm"] = {"ring_center": stats([s["errors"][RING]["center_mm"] for s in steps_all if RING in s["errors"]]), "shank_tip_to_visible": stats([s["errors"][SHANK]["tip_to_visible_mm"] for s in steps_all if SHANK in s["errors"]]),
                        "shank_axis_deg": stats([s["errors"][SHANK]["axis_angle_deg"] for s in steps_all if SHANK in s["errors"]])}
    if cond in SENSOR:
        sens = [s["sensor"] for s in steps_all if (s.get("sensor") or {}).get("features")]
        fresh = [(s, ref) for s in steps_all for ref in incorrect(s) if s["shown_features"][ref].get("basis") == "current valid estimate"]
        shown = [(s, ref, kind) for s in steps_all for ref, kind in incorrect(s).items()]
        cons = [(str(sd), i) for sd in seeds for i in (consumption.get(str(sd), {}) or {}).get("incorrect", [])]
        fail = {r["seed"] for r in rows if not r["success"]}
        out["incorrect_estimates"] = {
            "accepted_by_the_estimator": {"observations": len(fresh), "catastrophic": sum(incorrect(s)[ref] == "catastrophic" for s, ref in fresh)},
            "returned_to_the_provider": {"observations": len(shown), "catastrophic": sum(k == "catastrophic" for _, _, k in shown), "episodes": len({s["seed"] for s, _, _ in shown})},
            "consumed_by_the_provider": {"observations": sum(i["consumed"] is True for _, i in cons), "catastrophic": sum(i["consumed"] is True and i["kind"] == "catastrophic" for _, i in cons),
                                         "not_determined": sum(i["consumed"] is None for _, i in cons) + (len(shown) - len(cons))},
            "changed_an_action": {"at_the_same_decision": sum(i["action_changed_at_k"] is True for _, i in cons), "at_a_later_decision_open_loop": sum(i["first_changed_decision"] is not None and not i["action_changed_at_k"] for _, i in cons)},
            "episodes_failed_after_a_consumed_incorrect_estimate": sorted({int(sd) for sd, i in cons if i["consumed"] is True and int(sd) in fail}),
            "safety": {"operation_timeouts": out["operation_timeouts"], "invalid_actions": out["invalid_actions"], "note": "no independent collision or force-limit record exists in this interface; nothing else can be reported"},
            "detail": [{"seed": int(sd), **i} for sd, i in cons][:60]}
        if sens:
            out["perception"] = {"render_s": stats([s["render_s"] for s in sens]), "perception_s": stats([s["perception_s"] for s in sens]), "cameras": sens[0].get("cameras"),
                                 "ring_estimator_calls": sum(s["features"][RING]["estimator_calls"] for s in sens), "shank_estimator_calls": sum(s["features"][SHANK]["estimator_calls"] for s in sens),
                                 "shank_served_from_cache": sum(str(s["features"][SHANK].get("basis") or "").startswith("cache") for s in sens),
                                 "cache_evidence": {v: sum(s["features"][SHANK].get("evidence") == v for s in sens) for v in ("supported", "unverifiable", "contradicted")},
                                 "render_plus_perception_s_per_episode": round(sum(s["render_s"] + s["perception_s"] for s in sens) / max(1, len(rows)), 2)}
    return out


def transitions(a, b, stratum):
    seeds = [s for s in STRATA[stratum] if s in a["rows"] and s in b["rows"]]
    t = {"both": 0, "first_only": 0, "second_only": 0, "neither": 0}
    lists = {"first_only": [], "second_only": []}
    for s in seeds:
        x, y = a["rows"][s]["success"], b["rows"][s]["success"]
        k = "both" if x and y else "first_only" if x else "second_only" if y else "neither"
        t[k] += 1
        if k in lists:
            lists[k].append(s)
    return {**t, "pairs": len(seeds), "sign_test_p": sign_test(t["first_only"], t["second_only"]), "discordant_layouts": lists}


def main(eval_dir, out_path, consumption=None):
    cons = json.loads(Path(consumption).read_text())["cells"] if consumption else {}
    out = {"what": "PER004 protected evaluation, scored once", "thresholds": {"incorrect": WRONG, "catastrophic": CATASTROPHIC}, "objectives": OBJECTIVES,
           "note": "count objectives are engineering objectives; they do not establish statistical non-inferiority", "programs": {}}
    for p in ("A", "B"):
        cells = {c: load(eval_dir, p, c) for c in CONDITIONS}
        cells = {c: v for c, v in cells.items() if v}
        res = {"complete_cells": [c for c, v in cells.items() if v["complete"]], "strata": {}, "integrity": {c: integrity(v, c) for c, v in cells.items()},
               "gpu_server_mib_max": {c: max((g.get("server_mib") or 0 for g in v["gpu"]), default=None) for c, v in cells.items()}, "trace_bytes": {c: v["bytes"] for c, v in cells.items()}}
        for st in STRATA:
            res["strata"][st] = {"cells": {c: cell_summary(v, c, st, cons.get(f"{p}/{c}", {})) for c, v in cells.items()},
                                 "paired": {f"{a}->{b}": transitions(cells[a], cells[b], st) for a, b in PAIRS if a in cells and b in cells}}
        g = res["strata"]["generated"]["cells"]
        if all(c in g for c in CONDITIONS):
            n = {c: g[c]["success"] for c in CONDITIONS}
            inc = {c: g[c]["incorrect_estimates"] for c in SENSOR}
            res["criteria_generated_unknown_dimensions"] = {
                "K1_integrity": all(v["privileged_values_shown_in_sensor_arm"] == 0 and v["episodes_with_a_skill_after_the_unavailable_failure"] == 0 for v in res["integrity"].values()),
                "K2_control_gate": {"G0": n["G0"], "required": OBJECTIVES["K2_control_gate_G0_min"], "met": n["G0"] >= OBJECTIVES["K2_control_gate_G0_min"]},
                "K3_reference_shift": {"G0": n["G0"], "G0v": n["G0v"], "paired": res["strata"]["generated"]["paired"]["G0->G0v"]},
                "K4_relative": {c: {"success": n[c], "G0v": n["G0v"], "required": n["G0v"] - OBJECTIVES["K4_margin_below_G0v"], "met_count": n[c] >= n["G0v"] - OBJECTIVES["K4_margin_below_G0v"],
                                    "failures_with_an_incorrect_shown_feature_before": sum(f["observations_with_an_incorrect_shown_feature"] > 0 for f in g[c]["failures"])} for c in ("G1", "G2")},
                "absolute_feasibility_G2": {"success": n["G2"], "required": OBJECTIVES["A_G2_absolute_min"], "met": n["G2"] >= OBJECTIVES["A_G2_absolute_min"], "applies_as_objective_to": "A"},
                "K5_stateless": {"G1": n["G1"], "categories": g["G1"]["categories"]},
                "K6_wrong_but_valid_returned": {c: inc[c]["returned_to_the_provider"] for c in SENSOR}, "K6_zero_met_unknown": all(inc[c]["returned_to_the_provider"]["observations"] == 0 for c in ("G1", "G2")),
                "strict_zero_consumed_catastrophic": {c: inc[c]["consumed_by_the_provider"]["catastrophic"] for c in SENSOR},
                "K7_secondary": {c: n[c] for c in ("G1k", "G2k")}}
        out["programs"][p] = res
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    for p, res in out["programs"].items():
        for st, v in res["strata"].items():
            print(p, st, {c: f"{x['success']}/{x['episodes']}" for c, x in v["cells"].items()})


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if "=" not in x]
    kw = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    if len(a) == 2:
        main(a[0], a[1], **kw)
    else:
        sys.exit(__doc__)
