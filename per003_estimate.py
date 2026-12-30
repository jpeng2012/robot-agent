#!/usr/bin/env python3
"""PER003 estimation side: on every frame of a rendered set, the frozen estimators (per002_estimate.py), the
truth-free shank diagnostics and validity decision, and the cheap per-view observables used for camera selection.
Reads estimator inputs only; the scoring file is never opened here.

  <VABAR python> per003_estimate.py <render_dir> <out.json>

Conditions kept under separate keys: `unknown` (no dimension supplied) and `known` (the caller declares the ring's
thickness and the rod's radius; values from the asset records, used only in the `known` calls)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

import per002_estimate as E
import per003_reliable as R

DECLARED_THICKNESS_M = {"wrench_1": 0.0182, "wrench_2": 0.0182}
DECLARED_HOOK_RADIUS_M = 0.00249


def frame(npz, ids, wrenches, hooks):
    depth, seg, K, T = npz["depth"], npz["seg"], npz["K"], npz["camera_to_world"]
    out = {"rings": {}, "hooks": {}, "pixels": int(depth.size)}
    for w in wrenches:
        t0 = time.perf_counter()
        cv = R.ring_cheap_view(depth, seg, ids[w], K)
        t1 = time.perf_counter()
        wm = seg == ids[w]
        no = {"available": False, "rejected": "not visible"}
        r = {"cheap": cv, "cheap_s": round(t1 - t0, 5), "unknown": E.ring_m1(depth, wm, K, T) if cv["px"] else dict(no)}
        t2 = time.perf_counter()
        r["known"] = E.ring_m1(depth, wm, K, T, known_thickness=DECLARED_THICKNESS_M[w]) if cv["px"] else dict(no)
        t3 = time.perf_counter()
        r["M0"] = E.ring_m0(depth, wm, K, T) if cv["px"] else dict(no)
        r["estimate_s"] = round(t2 - t1, 5)
        r["seconds"] = {"unknown": round(t2 - t1, 5), "known": round(t3 - t2, 5)}
        out["rings"][w] = r
    for h in hooks:
        t0 = time.perf_counter()
        cv = R.cheap_view(depth, seg, ids[h], K)
        t1 = time.perf_counter()
        no = {"available": False, "rejected": "not visible", "valid": False, "invalid_because": ["not visible"]}
        r = {"cheap": cv, "cheap_s": round(t1 - t0, 5), "unknown": R.checked_shank(depth, seg, ids[h], ids[E.BOARD], K, T) if cv["px"] else dict(no)}
        t2 = time.perf_counter()
        r["known"] = R.checked_shank(depth, seg, ids[h], ids[E.BOARD], K, T, declared_radius=DECLARED_HOOK_RADIUS_M) if cv["px"] else dict(no)
        r["estimate_and_check_s"] = round(t2 - t1, 5)
        r["seconds"] = {"unknown": round(t2 - t1, 5), "known": round(time.perf_counter() - t2, 5)}   # estimate and checks, per condition
        if r["unknown"].get("available"):                                  # cost of the checks alone
            t3 = time.perf_counter()
            R.shank_diagnostics(depth, seg, ids[h], ids[E.BOARD], K, T, r["unknown"])
            r["check_s"] = round(time.perf_counter() - t3, 5)
        out["hooks"][h] = r
    return out


def main(render_dir, out_path):
    d = Path(render_dir)
    meta = json.loads((d / "meta.json").read_text())
    ids = {n: int(i) for i, n in meta["segmentation_names"].items()}
    out = {"inputs": "depth, seg, K, camera_to_world per camera; entity label names", "estimator": "per002_estimate.py, unchanged", "thresholds": R.THRESHOLDS,
           "declared_dimensions_known_condition_only": {"ring_thickness_m": DECLARED_THICKNESS_M, "hook_radius_m": DECLARED_HOOK_RADIUS_M},
           "scenes": {s: {c: frame(np.load(d / s / f"{c}.npz"), ids, meta["wrenches"], meta["hooks"]) for c in meta["cameras"]} for s in meta["scenes"]}}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
