#!/usr/bin/env python3
"""PER004: the layout pools, checked by SAMPLING ONLY (nothing is simulated or rendered here).

  cd ../external/vabar_study/VABAR && uv run python <this file> <out.json>

Level-1 layouts come from the benchmark's own generator (make_episode / sample_level1_layout): the wrench's table
position is drawn in a 4 cm x 4 cm square, the hook is fixed, nothing is rotated. Indices beyond the task document's 5
official episodes are OUR generated extension, not benchmark instances. Coordinates of the protected pool are computed
for the distinctness check and are not written out."""
import itertools
import json
import sys
from pathlib import Path

TASK = "tool_hanging/wrenches_level1"
OFFICIAL = range(0, 5)
DEVELOPMENT = range(5000, 5004)          # four new layouts for the development feasibility run
PROTECTED = range(6000, 6024)            # twenty-four generated layouts of the PROPOSED protected evaluation: not run, not rendered
EARLIER = {"benchmark_0_29": range(0, 30), "vabar002_development": range(1000, 1012), "vabar002_selection": range(2000, 2006), "vabar002_reserve": range(3000, 3012), "vabar003_sensitivity": range(4000, 4012)}


def main(out_path):
    import numpy as np
    import vabar
    vabar.install()
    from robosimstudio_bench.envs.env import get_task
    from robosimstudio_bench.taskbuild.episodes import make_episode
    task = get_task(TASK)
    pools = {**EARLIER, "per004_development": DEVELOPMENT, "per004_protected": PROTECTED}
    xy, seed = {}, {}
    for r in pools.values():
        for i in r:
            e = make_episode(task, i)
            x = next(iter(dict(e.overrides).get("object_xforms", {}).values()), None)
            xy[i], seed[i] = (None if x is None else np.array(x[:2], dtype=float)), int(e.seed)
    pts = {i: p for i, p in xy.items() if p is not None}
    new = [i for i in pts if i in DEVELOPMENT or i in PROTECTED]

    def nearest(a_set, b_set):
        return round(min(float(np.linalg.norm(pts[a] - pts[b])) for a in a_set for b in b_set if a != b), 5)
    out = {"task": TASK, "declared_official_episodes": int(task.episodes.count), "pools": {n: f"{r.start}-{r.stop - 1}" for n, r in pools.items()},
           "distinct_seeds": len(set(seed.values())) == len(seed), "distinct_layouts": len({tuple(p.round(6)) for p in pts.values()}) == len(pts),
           "nominal_only_episode_0": [i for i, p in xy.items() if p is None] == [0],
           "min_distance_m": {"among_new": nearest(new, new), "new_to_every_earlier_index": nearest(new, [i for i in pts if i not in new]),
                              "development_to_protected": nearest(list(DEVELOPMENT), list(PROTECTED)), "all_pairs": round(min(float(np.linalg.norm(pts[a] - pts[b])) for a, b in itertools.combinations(pts, 2)), 5)},
           "development_layout_xy_m": {str(i): pts[i].round(5).tolist() for i in DEVELOPMENT},
           "note": "sampling only; protected coordinates are not recorded; the square is 4 cm x 4 cm, so layouts are distinct but close"}
    prot, hist = [pts[i] for i in PROTECTED], [pts[i] for i in pts if i not in PROTECTED]
    pair = sorted(float(np.linalg.norm(a - b)) for a, b in itertools.combinations(prot, 2))
    near = sorted(min(float(np.linalg.norm(a - h)) for h in hist) for a in prot)
    off = [pts[i] for i in OFFICIAL if i in pts]
    q = lambda v, f: round(v[min(len(v) - 1, int(f * len(v)))], 5)          # noqa: E731
    out["protected_pool_diversity"] = {
        "n": len(prot), "what_varies": "the wrench's table position only (uniform in a 4 cm x 4 cm square); the hook, the wrench model, its orientation, the cameras and the robot are identical in every layout",
        "extent_m": {"x": round(float(max(p[0] for p in prot) - min(p[0] for p in prot)), 5), "y": round(float(max(p[1] for p in prot) - min(p[1] for p in prot)), 5)},
        "pairwise_distance_m": {"min": q(pair, 0), "median": q(pair, 0.5), "max": q(pair, 1.0)},
        "distance_to_nearest_historical_layout_m": {"min": q(near, 0), "median": q(near, 0.5), "max": q(near, 1.0), "within_1mm": sum(d < 0.001 for d in near), "within_2mm": sum(d < 0.002 for d in near), "historical_layouts": len(hist)},
        "official_non_nominal_offsets_from_nominal_m": [round(float(np.linalg.norm(p)), 5) for p in off],
        "statement": "local placement jitter of one scene: independently seeded, not independent scenes; no scene-family generalization can be claimed"}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out), file=sys.__stdout__)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
