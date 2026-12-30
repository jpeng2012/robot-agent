#!/usr/bin/env python3
"""PER002 independent evaluation, estimation side. Calls the committed estimators of per002_estimate.py UNCHANGED on
every rendered frame of a stratum. Reads only estimator inputs (depth, masks, calibration, entity names); the scoring
file is never opened here.

  <VABAR python> per002_eval_estimate.py <render_root> <out.json> [stratum ...]      default: A B

Two conditions, kept under separate keys and never mixed:
  unknown dimension   ring_M0, ring_M1, hook_M1                          nothing about the object is supplied
  known dimension     ring_M1_declared_thickness, hook_M1_declared_radius  the caller DECLARES the ring's thickness and the rod's radius
The declared values below are the asset records' stated dimensions. They reach only the two known-dimension calls."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import per002_estimate as E

DECLARED_THICKNESS_M = {"wrench_1": 0.0182, "ring_spanner_19": 0.012, "ring_spanner_17": 0.014}   # 14 mm x 1.30; 12 mm; 14 mm
DECLARED_HOOK_RADIUS_M = 0.00249
NOT_VISIBLE = {"available": False, "rejected": "not visible"}


def frame(npz, ids, wrenches, hooks):
    depth, seg, K, T = npz["depth"], npz["seg"], npz["K"], npz["camera_to_world"]
    bm, out = seg == ids[E.BOARD], {"rings": {}, "hooks": {}}
    t0 = time.perf_counter()
    for w in wrenches:
        wm = seg == ids[w]
        px = int(wm.sum())
        r = {"px": px, "object_mm_per_px": round(float(np.median(depth[wm & (depth > 0)])) / K[0, 0] * 1e3, 4) if (wm & (depth > 0)).any() else None}
        r["ring_M0"] = E.ring_m0(depth, wm, K, T) if px else dict(NOT_VISIBLE)
        r["ring_M1"] = E.ring_m1(depth, wm, K, T) if px else dict(NOT_VISIBLE)
        r["ring_M1_declared_thickness"] = E.ring_m1(depth, wm, K, T, known_thickness=DECLARED_THICKNESS_M[w]) if px else dict(NOT_VISIBLE)
        out["rings"][w] = r
    for h in hooks:
        hm = seg == ids[h]
        px = int(hm.sum())
        r = {"px": px, "object_mm_per_px": round(float(np.median(depth[hm & (depth > 0)])) / K[0, 0] * 1e3, 4) if (hm & (depth > 0)).any() else None,
             "observation_digest": hashlib.sha1(np.packbits(hm).tobytes() + depth[hm].tobytes()).hexdigest()[:16] if px else None}   # identical hook images across scenes are one observation
        r["hook_M1"] = E.hook_m1(depth, hm, bm, K, T) if px else dict(NOT_VISIBLE)
        r["hook_M1_declared_radius"] = E.hook_m1(depth, hm, bm, K, T, known_radius=DECLARED_HOOK_RADIUS_M) if px else dict(NOT_VISIBLE)
        out["hooks"][h] = r
    out["runtime_s"] = round(time.perf_counter() - t0, 4)
    return out


def main(render_root, out_path, strata):
    out = {"inputs": "depth, seg, K, camera_to_world per camera; entity label names", "estimator": "per002_estimate.py, unchanged",
           "declared_dimensions_known_dimension_condition_only": {"ring_thickness_m": DECLARED_THICKNESS_M, "hook_radius_m": DECLARED_HOOK_RADIUS_M}, "strata": {}}
    for s in strata:
        d = Path(render_root) / s
        meta = json.loads((d / "meta.json").read_text())
        ids = {n: int(i) for i, n in meta["segmentation_names"].items()}
        out["strata"][s] = {scene: {cam: frame(np.load(d / scene / f"{cam}.npz"), ids, meta["wrenches"], meta["hooks"]) for cam in meta["cameras"]} for scene in meta["scenes"]}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ["A", "B"])
