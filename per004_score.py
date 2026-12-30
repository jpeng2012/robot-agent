#!/usr/bin/env python3
"""PER004 development feasibility: summary of traces/per004/dev (harness side; reads rows.jsonl and steps.jsonl only).

  uv run python per004_score.py <out.json>

Ground truth (true features, the wrench's true height, the evaluator's `encloses`) is used HERE and nowhere upstream:
it is diagnostics about what the programs were shown and what happened physically."""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEV = ROOT / "traces/per004/dev"
RING, SHANK, TOOL = "wrench_1.ring", "wrench_hook_1.shank", "wrench_1"
ORDER = ("G0", "G0v", "G1", "G2", "G1k", "G2k")
LIFT_M = 0.05
WRONG_MM = 4.0          # reporting threshold for "shown as valid but wrong": the cache's own agreement distance (per003c_cache.AGREE_TIP_M)


def med(x):
    return round(statistics.median(x), 4) if x else None


def stats(x):
    return {"n": len(x), "median": med(x), "max": round(max(x), 4) if x else None}


def episode(steps):
    z0 = steps[0]["true"]["objects"][TOOL]["z"]
    enc = [any(k.split(".")[-1] == "encloses" and v for k, v in (s["true"].get("goal_feedback") or {}).items()) for s in steps]
    lifted = any(s["true"]["objects"][TOOL]["z"] > z0 + LIFT_M for s in steps)
    return {"grasped_lifted": lifted, "ring_enclosed_hook_at_some_observation": any(enc), "ring_enclosed_hook_at_end": enc[-1],
            "wrench_dropped": bool(lifted and not enc[-1] and steps[-1]["true"]["objects"][TOOL]["z"] < z0 + LIFT_M),
            "physical_steps": max(s["true"]["steps_used"] for s in steps), "operation_s": round(sum(s["wall_s"] or 0.0 for s in steps), 2)}


def cell(d):
    rows = [json.loads(x) for x in (d / "rows.jsonl").read_text().splitlines()]
    steps = [json.loads(x) for x in (d / "steps.jsonl").read_text().splitlines()]
    by_seed = {r["seed"]: [s for s in steps if s["seed"] == r["seed"]] for r in rows}
    sens = [s["sensor"] for s in steps if (s["sensor"] or {}).get("features")]
    out = {"episodes": len(rows), "success": sum(r["success"] for r in rows), "categories": {}, "per_layout": {}}
    for r in rows:
        out["categories"][r["category"]] = out["categories"].get(r["category"], 0) + 1
        e = episode(by_seed[r["seed"]])
        out["per_layout"][str(r["seed"])] = {"success": r["success"], "category": r["category"], "end": r["end"], "skills": r["skills"], "observations": r["observations"], "first_unavailable": r["first_unavailable"],
                                             "wall_s": r["wall_s"], "provider_s": r["provider_s"], **e}
    out["grasped_lifted"] = sum(v["grasped_lifted"] for v in out["per_layout"].values())
    out["ring_enclosed_hook_at_some_observation"] = sum(v["ring_enclosed_hook_at_some_observation"] for v in out["per_layout"].values())
    out["skills"] = stats([r["skills"] for r in rows])
    out["physical_steps"] = stats([v["physical_steps"] for v in out["per_layout"].values()])
    out["wall_s"] = stats([r["wall_s"] for r in rows])
    out["provider_s"] = stats([r["provider_s"] for r in rows])
    out["observations"] = len(steps)
    out["availability"] = {ref: {"shown_valid": sum(ref not in s["unavailable"] for s in steps), "of": len(steps)} for ref in (RING, SHANK)}
    out["errors_at_decision_mm"] = {"ring_center": stats([s["errors"][RING]["center_mm"] for s in steps if RING in s["errors"]]), "ring_world_z_abs": stats([abs(s["errors"][RING]["world_z_mm"]) for s in steps if RING in s["errors"]]),
                                    "shank_tip_to_visible": stats([s["errors"][SHANK]["tip_to_visible_mm"] for s in steps if SHANK in s["errors"]]), "shank_tip_to_declared": stats([s["errors"][SHANK]["tip_to_declared_mm"] for s in steps if SHANK in s["errors"]]),
                                    "shank_axis_angle_deg": stats([s["errors"][SHANK]["axis_angle_deg"] for s in steps if SHANK in s["errors"]])}
    out["shown_valid_but_wrong"] = {"threshold_mm": WRONG_MM, "shank_tip": sum(s["errors"][SHANK]["tip_to_visible_mm"] > WRONG_MM for s in steps if SHANK in s["errors"]),
                                    "ring_center": sum(s["errors"][RING]["center_mm"] > WRONG_MM for s in steps if RING in s["errors"])}
    out["wrench_dropped"] = sum(v["wrench_dropped"] for v in out["per_layout"].values())
    if sens:
        out["perception"] = {"observations": len(sens), "cameras": sens[0].get("cameras"), "render_s": stats([s["render_s"] for s in sens]), "perception_s": stats([s["perception_s"] for s in sens]),
                             "ring_estimator_s": stats([s["features"][RING]["estimator_s"] for s in sens]), "shank_estimator_s": stats([s["features"][SHANK]["estimator_s"] for s in sens]),
                             "ring_estimator_calls": sum(s["features"][RING]["estimator_calls"] for s in sens), "shank_estimator_calls": sum(s["features"][SHANK]["estimator_calls"] for s in sens),
                             "shank_served_from_cache": sum(str(s["features"][SHANK].get("basis") or "").startswith("cache") for s in sens),
                             "cache_evidence": {v: sum(s["features"][SHANK].get("evidence") == v for s in sens) for v in ("supported", "unverifiable", "contradicted")},
                             "shank_age_max_observations": max((s["features"][SHANK].get("age") or 0) for s in sens),
                             "render_plus_perception_s_per_episode": round(sum(s["render_s"] + s["perception_s"] for s in sens) / len(rows), 2)}
    out["trace_bytes"] = {"steps": (d / "steps.jsonl").stat().st_size, "rows": (d / "rows.jsonl").stat().st_size, "server_log": (d / "server.jsonl").stat().st_size, "frames_stored": 0}
    return out


def main(out_path):
    out = {"what": "development feasibility on four generated level-1 layouts (5000-5003); NOT an evaluation; one run per cell", "programs": {}}
    for p in ("A", "B"):
        out["programs"][p] = {c: cell(DEV / p / c) for c in ORDER if (DEV / p / c / "rows.jsonl").exists()}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    for p, cs in out["programs"].items():
        for c, v in cs.items():
            e, pc = v["errors_at_decision_mm"], v.get("perception") or {}
            print(p, c, f"success {v['success']}/{v['episodes']}", "lift", v["grasped_lifted"], "encl", v["ring_enclosed_hook_at_some_observation"], "| skills med", v["skills"]["median"], "steps med", v["physical_steps"]["median"], "wall med", v["wall_s"]["median"],
                  "| ring avail", v["availability"][RING]["shown_valid"], "/", v["availability"][RING]["of"], "shank", v["availability"][SHANK]["shown_valid"], "| ring err med/max", e["ring_center"]["median"], e["ring_center"]["max"],
                  "tip->vis", e["shank_tip_to_visible"]["median"], e["shank_tip_to_visible"]["max"], "| render", (pc.get("render_s") or {}).get("median"), "perc", (pc.get("perception_s") or {}).get("median"), "cache", pc.get("shank_served_from_cache"), v["categories"])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
