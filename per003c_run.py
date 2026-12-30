#!/usr/bin/env python3
"""PER003-C estimation side: the three perception conditions on one rendered observation sequence, matched step for step.
Reads frames, calibration and labels only; the scoring file is never opened here.

  <VABAR python> per003c_run.py <sequence_dir> <out.json>

  T0  stateless checked estimation: at every step the ranked cameras are tried until one gives a VALID shank estimate
  T1  T0 with a persistent static-fixture cache: once a valid estimate exists it is served; the estimator is not called again
  T2  T1 with event-triggered revalidation: at every step the cached geometry is compared with the current images (a cheap
      test, no estimator call); if the images contradict it, the entry is dropped and the cameras are searched again
The ranking, the estimator and the validity checks are the frozen ones (per003_reliable.py, per002_estimate.py), unchanged.
No simulator state is used: T2's only trigger here is image evidence. Disturbance notifications are supported by the
cache but are not issued, because a staged displacement produces no observable contact."""
import json
import sys
import time
from pathlib import Path

import numpy as np

import per002_estimate as E
import per003_reliable as R
import per003c_cache as C

DECLARED_HOOK_RADIUS_M = 0.00249
NEARER_M, SAMPLE_M = 0.003, 0.001


def axis_view(geom, depth, seg, label_id, K, T):
    """Shares of samples along a cached axis that show the feature, something nearer, or something else, in one frame."""
    far, tip = np.array(geom["far_end"]), np.array(geom["tip"])
    L = float(np.linalg.norm(tip - far))
    X = far[None, :] + np.outer(np.arange(0.0, L + 1e-9, SAMPLE_M), (tip - far) / L)
    u, v, z = R.project(X, K, T)
    H, W = depth.shape
    n = {"hook": 0, "occluder": 0, "open": 0}
    for a, c, zz in zip(u, v, z):
        if not (np.isfinite(a) and np.isfinite(c)) or zz <= 0 or not (0 <= round(a) < W and 0 <= round(c) < H):
            continue
        i, j = int(round(c)), int(round(a))
        n["hook" if seg[i, j] == label_id else "occluder" if (depth[i, j] > 0 and depth[i, j] < zz - NEARER_M) else "open"] += 1
    s = sum(n.values())
    return {"samples": s, **{k: (n[k] / s if s else 0.0) for k in n}}


def observe(seq_dir, meta):
    """Every delivered frame's checked shank estimate per identity (both conditions), with timing. Computed once; the three
    conditions then differ only in which of these estimates they ask for, which is what the number of calls counts."""
    obs = {}
    for st in meta["steps"]:
        obs[st["step"]] = {}
        for cam in st["cameras"]:
            z = np.load(Path(seq_dir) / st["step"] / f"{cam}.npz")
            depth, seg, K, T = z["depth"], z["seg"], z["K"], z["camera_to_world"]
            board = {n: int(i) for i, n in meta["segmentation_names"].items()}[E.BOARD]
            f = {}
            for ident, lid in st["label_ids"].items():
                cv = R.cheap_view(depth, seg, lid, K)
                r = {"cheap": cv, "seconds": {}}
                for cond, rad in (("unknown", None), ("known", DECLARED_HOOK_RADIUS_M)):
                    t0 = time.perf_counter()
                    r[cond] = R.checked_shank(depth, seg, lid, board, K, T, declared_radius=rad) if cv["px"] else {"available": False, "valid": False, "invalid_because": ["not visible"]}
                    r["seconds"][cond] = round(time.perf_counter() - t0, 5)
                f[ident] = r
            obs[st["step"]][cam] = f
    return obs


def search(frames, ident, cond):
    """Ranked cameras, first valid estimate. Returns (estimate or None, camera, calls, seconds)."""
    calls, secs = 0, 0.0
    for cam in R.rank({c: f[ident]["cheap"] for c, f in frames.items()}):
        calls += 1
        secs += frames[cam][ident]["seconds"][cond]
        e = frames[cam][ident][cond]
        if e.get("available") and e.get("valid"):
            return e, cam, calls, secs
    return None, None, calls, secs


def run(seq_dir, meta, obs, cond):
    out = {}
    for ident in meta["hooks"]:
        res = {"T0": [], "T1": [], "T2": []}
        caches = {"T1": C.FeatureCache(), "T2": C.FeatureCache()}
        for st in meta["steps"]:
            t, frames = st["t"], obs[st["step"]]
            row = lambda est, src, calls, secs, **kw: {"t": t, "served": None if est is None else {k: est[k] for k in ("axis_point", "axis_direction", "tip", "far_end", "radius")}, "source": src, "calls": calls, "seconds": round(secs, 5), **kw}   # noqa: E731
            e, cam, calls, secs = search(frames, ident, cond)
            res["T0"].append(row(e, "current" if e else None, calls, secs, camera=cam))
            for name in ("T1", "T2"):
                cache, extra, calls2, secs2 = caches[name], {}, 0, 0.0
                ent = cache.get(ident)
                if ent is not None and name == "T2":
                    t0 = time.perf_counter()
                    views = {}
                    for c in st["cameras"]:
                        z = np.load(Path(seq_dir) / st["step"] / f"{c}.npz")
                        views[c] = axis_view(ent["geometry"], z["depth"], z["seg"], st["label_ids"][ident], z["K"], z["camera_to_world"])
                    verdict = cache.evidence(ident, "shank", t, views)
                    secs2 += time.perf_counter() - t0
                    extra["evidence"] = verdict
                    ent = cache.get(ident)
                if ent is not None:
                    res[name].append(row(ent["geometry"], "cache", 0, secs2, observed_time=ent["observed_time"], last_verified_time=ent["last_verified_time"], unverifiable_steps=ent["unverifiable_steps"], **extra))
                    continue
                cache.offer(ident, "shank", t, e, camera=cam, calibration_id=st["calibration_id"])
                new = cache.get(ident)
                rep = (new or {}).get("replaced")
                res[name].append(row(e, "current" if e else None, calls, secs + secs2, camera=cam, **extra, **({"reestablished_after": rep["invalidation_reason"]} if rep else {})))
        out[ident] = {**res, "cache_log": {n: caches[n].log for n in caches}}
    return out


def main(seq_dir, out_path):
    meta = json.loads((Path(seq_dir) / "meta.json").read_text())
    obs = observe(seq_dir, meta)
    out = {"sequence": meta["sequence"], "inputs": "frames, calibration and labels per step; no simulator state", "thresholds": R.THRESHOLDS,
           "cache_constants": {k: getattr(C, k) for k in ("AGREE_TIP_M", "AGREE_DEG", "CONTRADICT_OPEN", "SUPPORT_HOOK", "MIN_SAMPLES")},
           "conditions": {cond: run(seq_dir, meta, obs, cond) for cond in ("unknown", "known")},
           "all_cameras_cost": {cond: {"calls": sum(1 for f in obs.values() for c in f.values() for r in c.values() if r["cheap"]["px"] > 0), "seconds": round(sum(r["seconds"][cond] for f in obs.values() for c in f.values() for r in c.values()), 3)} for cond in ("unknown", "known")}}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    for cond in ("unknown",):
        for ident, r in out["conditions"][cond].items():
            for n in ("T0", "T1", "T2"):
                print(cond, ident, n, "served", sum(x["served"] is not None for x in r[n]), "of", len(r[n]), "calls", sum(x["calls"] for x in r[n]), "seconds", round(sum(x["seconds"] for x in r[n]), 2), "sources", "".join("c" if x["source"] == "cache" else "n" if x["source"] else "-" for x in r[n]))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
