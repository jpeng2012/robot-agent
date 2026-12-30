#!/usr/bin/env python3
"""VABAR-003: tables from the recorded episodes (no simulator, no model). The definitions are those frozen in
docs/vabar_003/protocol.json ("measures"); every geometric quantity here is computed from the TRUE state in the
harness-side trace, never from what a program was shown.

  uv run python vabar003_report.py [smoke]        writes docs/vabar_003/results.json (or prints only, for smoke)"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import vabar003_eval as E  # noqa: E402

LIFT_M, CLOSE_W, OPEN_W = 0.05, 0.01, 0.05


def feature(true, key):
    return next((f[key] for f in (true.get("features") or {}).values() if key in f), None)


def axis_coords(c, tip, base):
    """A point relative to the hook's shank: distance along it from the free end (positive = on the shank) and distance from its line."""
    n = math.dist(tip, base)
    u = [(b - t) / n for t, b in zip(tip, base)]
    d = [a - t for a, t in zip(c, tip)]
    s = sum(a * b for a, b in zip(d, u))
    return s, math.sqrt(max(0.0, sum(a * a for a in d) - s * s))


def fb(true, name):
    g = true.get("goal_feedback") or {}
    return next((v for k, v in g.items() if k.split(".")[-1] == name), None)


def episode(row, steps):
    """The measures of one episode from its row and its trace records."""
    first, last = steps[0]["true"], next(s["true"] for s in reversed(steps) if s["true"].get("features"))
    ring0, axis = feature(first, "center"), feature(first, "axis")
    tip, base = sorted(axis, key=lambda p: math.dist(p, ring0))                     # the free end is the one nearer the wrench at the start
    rings = [feature(s["true"], "center") for s in steps if s["true"].get("features")]
    lifted = max(r[2] for r in rings) - ring0[2] >= LIFT_M
    closed = release = None
    for i, s in enumerate(steps):
        a = s.get("action") or {}
        if a.get("skill") == "set_gripper":
            if a["params"][0] <= CLOSE_W:
                closed = i
            elif closed is not None and a["params"][0] >= OPEN_W and feature(steps[i - 1]["true"], "center")[2] - ring0[2] >= LIFT_M:
                release = i                                                          # the last opening of a closed hand with the ring off the table
    out = {"success": row["success"], "end": row["end"].split(":")[0], "skills": row["skills"], "decisions": row["decisions"], "wall_s": row["wall_s"], "sim_steps": last.get("steps_used"),
           "operation_timeouts": row["operation_timeouts"], "max_operation_s": max(row["operation_s"], default=0.0), "lifted": lifted, "released": release is not None}
    if release is not None:
        s, rho = axis_coords(feature(steps[release - 1]["true"], "center"), tip, base)
        out.update(release_along_mm=round(1000 * s, 1), release_radial_mm=round(1000 * rho, 1))
    s, rho = axis_coords(feature(last, "center"), tip, base)
    out.update(final_along_mm=round(1000 * s, 1), final_radial_mm=round(1000 * rho, 1), final_encloses=fb(last, "encloses"))
    if row["success"]:
        out["failure"] = None
    elif row["end"].startswith(("program error", "infrastructure")) or row["operation_timeouts"]:
        out["failure"] = "operation timeout" if row["operation_timeouts"] else out["end"]
    elif not lifted:
        out["failure"] = "not grasped"
    elif fb(last, "encloses") is not True:
        out["failure"] = "not threaded (wrench dropped)" if feature(last, "center")[2] - ring0[2] < LIFT_M else "not threaded (wrench still up)"
    else:
        force, speed, dist = fb(last, "force"), fb(last, "speed"), fb(last, "distance")
        out["failure"] = "threaded, " + ("no load on the hook" if (force or 0) < 0.2 else "hand not clear" if (dist or 0) <= 0.21 else "moving" if (speed or 0) > 0.15 else "hold not completed")
    return out


def load(policy, smoke=False):
    d = E.OUT / ("smoke" if smoke else "") / policy
    rows = [json.loads(x) for x in (d / "rows.jsonl").read_text().splitlines()]
    by = {}
    for x in (d / "steps.jsonl").read_text().splitlines():
        s = json.loads(x)
        by.setdefault((tuple(s["cell"]), s["seed"]), [])
        if s["cmd"] == "reset":
            by[(tuple(s["cell"]), s["seed"])] = []                                    # an episode starts at its reset
        by[(tuple(s["cell"]), s["seed"])].append(s)
    return {(tuple(r["cell"]), r["seed"]): episode(r, by[(tuple(r["cell"]), r["seed"])]) for r in rows}


def mean(v):
    v = [x for x in v if x is not None]
    return round(sum(v) / len(v), 2) if v else None


def summarize(eps):
    base = {seed: e for (cell, seed), e in eps.items() if cell == ("none", "none", 0)}
    out = {}
    for cell in sorted({c for c, _ in eps}, key=lambda c: (c[0] != "none", c[0], c[1], c[2])):
        es = {seed: e for (c, seed), e in eps.items() if c == cell}
        fails = {}
        for e in es.values():
            if e["failure"]:
                fails[e["failure"]] = fails.get(e["failure"], 0) + 1
        out["/".join(str(x) for x in cell)] = {
            "episodes": len(es), "completed": sum(e["success"] for e in es.values()), "skills_mean": mean([e["skills"] for e in es.values()]),
            "skills_mean_completed": mean([e["skills"] for e in es.values() if e["success"]]),
            "episodes_with_more_skills_than_unperturbed": sum(e["skills"] > base[s]["skills"] for s, e in es.items() if s in base),
            "release_radial_mm_mean": mean([e.get("release_radial_mm") for e in es.values()]), "release_radial_mm_max": max([e["release_radial_mm"] for e in es.values() if "release_radial_mm" in e], default=None),
            "release_along_mm_mean": mean([e.get("release_along_mm") for e in es.values()]), "released": sum(e["released"] for e in es.values()), "failures": fails,
            "sim_steps_mean": mean([e["sim_steps"] for e in es.values()]), "wall_s_mean": mean([e["wall_s"] for e in es.values()]), "operation_timeouts": sum(e["operation_timeouts"] for e in es.values()),
            "max_operation_s": max(e["max_operation_s"] for e in es.values())}
    return out


def tolerated(summary, target, kind):
    """The largest tested level such that it and every lower level completed all episodes (0 if the unperturbed cell did, else None)."""
    ok = summary.get("none/none/0", {})
    if not ok or ok["completed"] != ok["episodes"]:
        return None
    best = 0
    for mm in E.LEVELS_MM:
        c = summary.get(f"{target}/{kind}/{mm}")
        if not c or c["completed"] != c["episodes"]:
            break
        best = mm
    return best


if __name__ == "__main__":
    smoke = sys.argv[1:] == ["smoke"]
    res = {}
    for p in E.POLICIES:
        if (E.OUT / ("smoke" if smoke else "") / p / "rows.jsonl").exists():
            s = summarize(load(p, smoke))
            res[p] = {"cells": s, "tolerated_mm": {f"{t}/{k}": tolerated(s, t, k) for t, k in E.CONDITIONS}}
    if smoke:
        print(json.dumps(res, indent=1))
    else:
        (ROOT / "docs/vabar_003/results.json").write_text(json.dumps(res, indent=1) + "\n")
        for p, r in res.items():
            print(p, r["tolerated_mm"])
            for c, v in r["cells"].items():
                print(f"  {c:16s} {v['completed']:2d}/{v['episodes']:2d} skills {v['skills_mean']} more {v['episodes_with_more_skills_than_unperturbed']} radial {v['release_radial_mm_mean']} fails {v['failures']}")
