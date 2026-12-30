#!/usr/bin/env python3
"""PER004-D scoring: success, repeat-run variation and execution geometry by vertical reference offset. Harness side;
reads traces/per004d only. Truth is used here and nowhere upstream.

  uv run python per004d_score.py <out.json>

Geometry is expressed along the true shank: u points from the free end towards the board; `depth` is the ring centre's
distance past the VISIBLE free end along u (negative: short of the tip); `height` is the ring centre's world z minus the
visible axis height. "Release" is the first gripper opening after the grasp; values "at release" are from the
observation on which the program decided to open."""
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces/per004d"
RING, SHANK, TOOL, ARM = "wrench_1.ring", "wrench_hook_1.shank", "wrench_1", "arm0"
VIS = (0.000008, -0.000003, -0.001721)
LIFT_M, OPEN_M = 0.05, 0.02


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def enc(s):
    return any(k.split(".")[-1] == "encloses" and v for k, v in (s["true"].get("goal_feedback") or {}).items())


def episode(steps, success):
    t0 = steps[0]["true"]
    tip, far = ([c + d for c, d in zip(p, VIS)] for p in t0["features"][SHANK]["axis"])
    n = math.dist(tip, far)
    u = [(b - a) / n for a, b in zip(tip, far)]
    z0 = t0["objects"][TOOL]["z"]

    def ring(s):
        c = s["true"]["features"][RING]["center"]
        return {"depth_mm": round(sum((a - b) * w for a, b, w in zip(c, tip, u)) * 1e3, 3), "height_mm": round((c[2] - tip[2]) * 1e3, 3), "lateral_y_mm": round((c[1] - tip[1]) * 1e3, 3)}
    closed = next((i for i, s in enumerate(steps) if (s.get("action") or {}).get("skill") == "set_gripper" and s["action"]["params"][0] < 0.001), None)
    rel = next((i for i, s in enumerate(steps) if closed is not None and i > closed and (s.get("action") or {}).get("skill") == "set_gripper" and s["action"]["params"][0] > OPEN_M), None)
    lifted = any(s["true"]["objects"][TOOL]["z"] > z0 + LIFT_M for s in steps)
    out = {"lifted": lifted, "released": rel is not None, "physical_steps": max(s["true"]["steps_used"] for s in steps), "operation_s": round(sum(s["wall_s"] or 0.0 for s in steps), 2),
           "max_depth_mm": max(ring(s)["depth_mm"] for s in steps), "enclosed_at_end": enc(steps[-1])}
    hold = [s for i, s in enumerate(steps) if closed is not None and i > closed + 1 and (rel is None or i < rel) and (s.get("action") or {}).get("skill", "").startswith("move_arm")]
    if hold:
        err = [[s["true"]["objects"][ARM][a] - c for a, c in zip("xyz", s["action"]["params"][:3])] for s in hold]
        out["holding_moves"] = len(hold)
        out["vertical_tracking_error_mm"] = {"median": round(statistics.median(e[2] for e in err) * 1e3, 3), "last": round(err[-1][2] * 1e3, 3)}
        out["last_command_before_release"] = {"commanded_xyz": [round(v, 5) for v in hold[-1]["action"]["params"][:3]], "achieved_xyz": [round(hold[-1]["true"]["objects"][ARM][a], 5) for a in "xyz"],
                                              "position_error_mm": round(math.sqrt(sum(v * v for v in err[-1])) * 1e3, 3)}
    if rel is not None:
        out["ring_at_release"], out["enclosed_at_release"], out["ring_after_release"] = ring(steps[rel - 1]), enc(steps[rel - 1]), ring(steps[rel])
        out["shown_axis_z_minus_ring_z_mm"] = round((steps[rel - 1]["shown_axis"][0][2] - steps[rel - 1]["true"]["features"][RING]["center"][2]) * 1e3, 3)
    dropped = lifted and not enc(steps[-1]) and steps[-1]["true"]["objects"][TOOL]["z"] < z0 + LIFT_M
    out["category"] = ("success" if success else "not lifted" if not lifted else "no release" if rel is None else
                       ("not threaded at release, dropped" if dropped else "not threaded at release, not dropped at the last observation") if not out["enclosed_at_release"] else
                       ("threaded at release, lost afterwards" if not enc(steps[-1]) else "threaded and released, goal not met"))
    return out


def med(x):
    return round(statistics.median(x), 3) if x else None


def main(out_path):
    rows = [json.loads(x) for x in (OUT / "rows.jsonl").read_text().splitlines()]
    by = {}
    for line in (OUT / "steps.jsonl").read_text().splitlines():
        s = json.loads(line)
        by.setdefault(s["position"], []).append(s)
    eps = []
    for r in rows:
        if r.get("fault") or r["position"] not in by:
            eps.append({**{k: r.get(k) for k in ("position", "layout", "offset_mm", "rep", "success", "end")}, "fault": True, "category": "infrastructure fault"})
            continue
        eps.append({**{k: r.get(k) for k in ("position", "layout", "offset_mm", "rep", "success", "end", "skills", "wall_s")}, "fault": False, **episode(by[r["position"]], r["success"])})
    offsets, layouts = sorted({e["offset_mm"] for e in eps}, reverse=True), sorted({e["layout"] for e in eps})
    res = {"what": "PER004-D diagnostic; privileged only; not an evaluation", "episodes": len(eps), "faults": sum(e["fault"] for e in eps), "by_offset": {}, "by_layout_and_offset": {}, "episodes_detail": eps}
    for mm in offsets:
        E = [e for e in eps if e["offset_mm"] == mm and not e["fault"]]
        rel = [e for e in E if e.get("released")]
        cats = {}
        for e in E:
            cats[e["category"]] = cats.get(e["category"], 0) + 1
        res["by_offset"][str(mm)] = {"episodes": len(E), "success": sum(e["success"] for e in E), "wilson95": wilson(sum(e["success"] for e in E), len(E)) if E else None, "categories": cats,
                                     "depth_at_release_mm": {"median": med([e["ring_at_release"]["depth_mm"] for e in rel]), "min": min((e["ring_at_release"]["depth_mm"] for e in rel), default=None), "max": max((e["ring_at_release"]["depth_mm"] for e in rel), default=None)},
                                     "height_at_release_mm": {"median": med([e["ring_at_release"]["height_mm"] for e in rel])}, "enclosed_at_release": sum(e["enclosed_at_release"] for e in rel),
                                     "vertical_tracking_error_last_mm": {"median": med([e["vertical_tracking_error_mm"]["last"] for e in E if "vertical_tracking_error_mm" in e])},
                                     "position_error_last_command_mm": {"median": med([e["last_command_before_release"]["position_error_mm"] for e in E if "last_command_before_release" in e])},
                                     "commanded_z_last_m": {"median": med([e["last_command_before_release"]["commanded_xyz"][2] for e in E if "last_command_before_release" in e])},
                                     "skills": {"median": med([e["skills"] for e in E])}, "physical_steps": {"median": med([e["physical_steps"] for e in E])}, "wall_s": {"median": med([e["wall_s"] for e in E])}}
        for layout in layouts:
            C = [e for e in E if e["layout"] == layout]
            d = [e["ring_at_release"]["depth_mm"] for e in C if e.get("released")]
            res["by_layout_and_offset"][f"{layout}/{mm}"] = {"success": sum(e["success"] for e in C), "of": len(C), "mixed": 0 < sum(e["success"] for e in C) < len(C), "depth_at_release_range_mm": round(max(d) - min(d), 3) if d else None,
                                                             "categories": sorted({e["category"] for e in C})}
    cells = res["by_layout_and_offset"].values()
    res["repeat_variation"] = {"cells": len(cells), "cells_with_mixed_outcomes": sum(c["mixed"] for c in cells), "depth_range_within_cell_mm": {"median": med([c["depth_at_release_range_mm"] for c in cells if c["depth_at_release_range_mm"] is not None]),
                                                                                                                                         "max": max((c["depth_at_release_range_mm"] for c in cells if c["depth_at_release_range_mm"] is not None), default=None)}}
    a, b = res["by_offset"].get("-0.8"), res["by_offset"].get("-1.721")
    if a and b and a["episodes"] and b["episodes"]:
        deeper = (a["depth_at_release_mm"]["median"] or -1e9) > (b["depth_at_release_mm"]["median"] or -1e9)
        res["O4_reading"] = {"success_at_-0.8": a["success"], "success_at_-1.721": b["success"], "median_depth_at_-0.8_mm": a["depth_at_release_mm"]["median"], "median_depth_at_-1.721_mm": b["depth_at_release_mm"]["median"],
                             "verdict": "SUPPORTED IN DIRECTION" if a["success"] - b["success"] >= 4 and deeper else "NOT SUPPORTED" if a["success"] <= b["success"] + 1 else "INCONCLUSIVE"}
    Path(out_path).write_text(json.dumps(res, indent=1) + "\n")
    for mm, v in res["by_offset"].items():
        print(mm, f"{v['success']}/{v['episodes']}", v["wilson95"], "depth", v["depth_at_release_mm"], "height", v["height_at_release_mm"]["median"], "enc@rel", v["enclosed_at_release"], v["categories"])
    print(res["repeat_variation"], res.get("O4_reading"))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
