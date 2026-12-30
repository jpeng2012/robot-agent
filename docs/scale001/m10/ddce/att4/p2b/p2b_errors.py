"""ATT4-P2B: how wrong are the system's own estimates? (CPU, archived records only)

Every look of the F060 and F061 runs was logged beside the simulator's truth by the harness (v2_f052_worker.errors). This reads those rows and writes
p2b_errors.json: how often an accepted look lies inside the error range contract H was calibrated for, and up to N rows per object from inside it.
P2B's planners are told true values plus one such row. `all_rows` is the same sample from ALL accepted looks, large errors included: for the offline stress test only.

  python p2b_errors.py <traces/v2 folder of the main checkout>"""
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
XY_M, YAW_RAD, SIZE_M, N = 0.005, 0.10, 0.002, 400                      # contract H's calibration


def rows(x):
    if isinstance(x, dict):
        for r in x["error"] if isinstance(x.get("error"), list) else []:
            if isinstance(r, dict) and r.get("status") == "accepted" and r.get("estimated") and r.get("half_error_m") and "xy_m" in r:
                yield r["object"], r["xy_m"], r.get("yaw_rad_modulo_symmetry") or 0.0, r["half_error_m"][0], r["half_error_m"][2]
        for v in x.values():
            yield from rows(v)
    elif isinstance(x, list):
        for v in x:
            yield from rows(v)


def main(folder):
    seen = collections.defaultdict(set)
    for d in ("f060", "f061"):
        for f in sorted(Path(folder, d).rglob("*.json*")):
            for line in open(f, errors="replace"):
                if '"half_error_m"' in line:
                    for o, *v in rows(json.loads(line)):
                        seen[o].add(tuple(round(float(a), 6) for a in v))      # one look can be logged in several places
    out = {"schema": "att4.p2b.errors.v1", "source": "traces/v2/f060, f061: accepted looks, estimate against simulator truth", "bounds": {"xy_m": XY_M, "yaw_rad": YAW_RAD, "size_m": SIZE_M}, "objects": {}, "rows": {}, "all_rows": {}}
    for o, s in sorted(seen.items()):
        s = sorted(s)
        q = lambda v, p: round(1000 * sorted(v)[int(p * (len(v) - 1))], 2)                                       # noqa: E731
        inside = [r for r in s if r[0] <= XY_M and r[1] <= YAW_RAD and abs(r[2]) <= SIZE_M and abs(r[3]) <= SIZE_M]
        out["objects"][o] = {"looks": len(s), "inside_all_bounds": round(len(inside) / len(s), 3), "position_above_5_mm": round(sum(r[0] > XY_M for r in s) / len(s), 3), "yaw_above_0.10": round(sum(r[1] > YAW_RAD for r in s) / len(s), 3),
                             "half_width_seen_too_large_by_over_2_mm": round(sum(r[2] > SIZE_M for r in s) / len(s), 3), "half_width_seen_too_small_by_over_2_mm": round(sum(r[2] < -SIZE_M for r in s) / len(s), 3),
                             "half_height_off_by_over_2_mm": round(sum(abs(r[3]) > SIZE_M for r in s) / len(s), 3), "position_mm_p50_p95": [q([r[0] for r in s], .5), q([r[0] for r in s], .95)], "half_width_mm_p5_p50_p95": [q([r[2] for r in s], p) for p in (.05, .5, .95)]}
        out["rows"][o] = random.Random(4242).sample(inside, min(N, len(inside)))
        out["all_rows"][o] = random.Random(4243).sample(s, min(2 * N, len(s)))
        toward = [r[0] + max(0.0, -r[2]) for r in s]                    # how much nearer than told the object's side can really be
        out["objects"][o].update({"largest_half_width_seen_too_small_mm": round(-1000 * min(r[2] for r in s), 1), "nearer_than_told_mm_p95_p99_max": [q(toward, .95), q(toward, .99), round(1000 * max(toward), 1)], "nearer_than_told_by_over_10_mm": round(sum(t > 0.010 for t in toward) / len(s), 4)})
    (HERE / "p2b_errors.json").write_text(json.dumps(out) + "\n")
    print(json.dumps(out["objects"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
