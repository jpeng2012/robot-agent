#!/usr/bin/env python3
"""PER003-R estimation side: the frozen ring estimator, the truth-free ring diagnostics and validity decision, on every
frame of a rendered set. Reads estimator inputs only; the scoring file is never opened here.

  <VABAR python> per003r_estimate.py <render_dir> <out.json>

`unknown`: no dimension supplied. `known`: the caller declares the ring's thickness (asset records' values), used only there."""
import json
import sys
import time
from pathlib import Path

import numpy as np

import per003_reliable as R
import per003r_ring as G

DECLARED_THICKNESS_M = {"wrench_1": 0.0182, "wrench_2": 0.0182, "ring_spanner_19": 0.012, "ring_spanner_17": 0.014}


def frame(npz, ids, wrenches):
    depth, seg, K, T = npz["depth"], npz["seg"], npz["K"], npz["camera_to_world"]
    out = {}
    for w in wrenches:
        cv = R.ring_cheap_view(depth, seg, ids[w], K)
        no = {"available": False, "rejected": "not visible", "valid": False, "invalid_because": ["not visible"], "face_only": False}
        r = {"cheap": cv, "seconds": {}}
        for cond, t in (("unknown", None), ("known", DECLARED_THICKNESS_M[w])):
            t0 = time.perf_counter()
            r[cond] = G.checked_ring(depth, seg, ids[w], K, T, known_thickness=t) if cv["px"] else dict(no)
            r["seconds"][cond] = round(time.perf_counter() - t0, 5)
        out[w] = r
    return out


def main(render_dir, out_path):
    d = Path(render_dir)
    meta = json.loads((d / "meta.json").read_text())
    ids = {n: int(i) for i, n in meta["segmentation_names"].items()}
    out = {"inputs": "depth, seg, K, camera_to_world per camera; entity label names", "estimator": "per002_estimate.py, unchanged", "thresholds": G.THRESHOLDS,
           "declared_thickness_known_condition_only": DECLARED_THICKNESS_M,
           "scenes": {s: {c: frame(np.load(d / s / f"{c}.npz"), ids, meta["wrenches"]) for c in meta["cameras"]} for s in meta["scenes"]}}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
