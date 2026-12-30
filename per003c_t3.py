#!/usr/bin/env python3
"""PER003-C, variant T3: T2 plus re-estimation when a previously occluded feature first becomes sufficiently observable
again. Estimation side: frames, calibration and labels only. T0, T1 and T2 are computed by per003c_run.py, unchanged;
the cache (per003c_cache.py) is used through its existing interface, unchanged.

  <VABAR python> per003c_t3.py <sequence_dir> <out.json>

T3, at each step, for a cached feature:
  1. the T2 test: the whole cached axis against the current frames. Contradicted -> drop and search.
  2. the END of the cached feature (its last 10 mm, and 3 to 8 mm beyond its tip) against the current frames, per camera:
       in view     the end shows the feature and nothing of it continues beyond the tip
       hidden      something nearer covers the end
       absent      the end is in view and the feature is not there, or the feature continues beyond the cached tip
     "absent" is evidence against the cached endpoint -> drop and search.
  3. first clear view: the end was not in view at the previous step and is in view now -> the ranked cameras are searched
     once; a valid estimate verifies or replaces the entry.
What a served estimate rests on is recorded at every step (`basis`):
  directly verified         a valid estimate of this step
  cached, end in view       cached; the current frames show the feature along the cached axis including its end
  cached, partly supported  cached; the frames support part of the axis but the END IS NOT IN VIEW: the endpoint is not verified
  predicted                 cached; no camera can confirm or contradict it (static-fixture assumption only)
  insufficiently observable nothing is served: no valid estimate and no usable entry
  invalid                   the entry was dropped at this step and no valid estimate replaced it
A partly supported axis says nothing about where the feature ends. A displacement along the feature's own axis while
its end is hidden is therefore NOT detectable here; T3 only bounds how long such an estimate is served: until the end is
next in view. The constants below were set by design before the development sequences were run and were not tuned.

One correction was made during the development cycle, after the first run on Q3: a surface at the feature's own depth
(the ring around the rod) now counts as hiding the end; before, it counted as the end being absent, and T3 dropped its
entry during ordinary occlusion. That turned out not to be the cause. A second and last correction followed, from T3's
own log on Q3: a camera that looks along the feature's axis (sine of the viewing angle below 0.4) no longer judges the
end, because points beyond the tip project onto the rod's own end face from there. No change was made after Q4 and Q5
were run. The first version's Q3 record is kept (docs/per003c/development_Q3_first_version_summary.json)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

import per003_reliable as R
import per003c_cache as C
import per003c_run as X

END_M, BEYOND_M, STEP_M = 0.010, (0.003, 0.008), 0.0005
END_IN_VIEW, END_HIDDEN, END_ABSENT, CONTINUES, MIN_END_SAMPLES = 0.8, 0.5, 0.3, 0.5, 8
MIN_SIN_VIEW = 0.4                                                       # the frozen shank checks' not-end-on limit (per003_reliable.THRESHOLDS["min_sin_view"])


def classify(points, depth, seg, label_id, K, T):
    u, v, z = R.project(points, K, T)
    H, W = depth.shape
    n = {"hook": 0, "occluder": 0, "open": 0}
    for a, c, zz in zip(u, v, z):
        if not (np.isfinite(a) and np.isfinite(c)) or zz <= 0 or not (0 <= round(a) < W and 0 <= round(c) < H):
            continue
        i, j = int(round(c)), int(round(a))
        # "occluder": another surface AT or in front of where the feature would be (a ring around the rod sits at the rod's own depth);
        # "open": the frame shows something farther away, or nothing, where the feature would be
        n["hook" if seg[i, j] == label_id else "occluder" if (depth[i, j] > 0 and depth[i, j] < zz + X.NEARER_M) else "open"] += 1
    s = sum(n.values())
    return {"samples": s, **{k: (n[k] / s if s else 0.0) for k in n}}


def end_view(geom, depth, seg, label_id, K, T):
    """The cached feature's end in one frame: its last 10 mm, and the stretch 3 to 8 mm beyond its tip."""
    far, tip = np.array(geom["far_end"]), np.array(geom["tip"])
    d = (tip - far) / np.linalg.norm(tip - far)
    end = classify(tip[None, :] - np.outer(np.arange(0.0, END_M + 1e-9, STEP_M), d), depth, seg, label_id, K, T)
    beyond = classify(tip[None, :] + np.outer(np.arange(BEYOND_M[0], BEYOND_M[1] + 1e-9, STEP_M), d), depth, seg, label_id, K, T)
    los = tip - T[:3, 3]
    return {"end": end, "beyond": beyond, "sin_view": float(np.linalg.norm(np.cross(d, los / np.linalg.norm(los))))}


def end_status(views):
    """in view | hidden | absent | not in any frame, from every camera's view of the cached end."""
    usable = {c: v for c, v in views.items() if v["end"]["samples"] >= MIN_END_SAMPLES and v["sin_view"] >= MIN_SIN_VIEW}    # a camera looking along the axis cannot judge where it ends
    if not usable:
        return "not in any frame", []
    cont = sorted(c for c, v in usable.items() if v["end"]["hook"] >= END_IN_VIEW and v["beyond"]["samples"] >= MIN_END_SAMPLES and v["beyond"]["hook"] >= CONTINUES)
    seen = sorted(c for c, v in usable.items() if v["end"]["hook"] >= END_IN_VIEW and c not in cont)
    gone = sorted(c for c, v in usable.items() if v["end"]["open"] >= END_ABSENT and v["end"]["occluder"] < END_HIDDEN)
    if cont and not seen:
        return "absent", cont                                             # the feature runs on past the cached tip
    if seen:
        return "in view", seen
    if gone:
        return "absent", gone
    return "hidden", sorted(c for c, v in usable.items() if v["end"]["occluder"] >= END_HIDDEN)


def run_t3(seq_dir, meta, obs, cond):
    out = {}
    for ident in meta["hooks"]:
        cache, rows, prev_end = C.FeatureCache(), [], None
        for st in meta["steps"]:
            t, frames = st["t"], obs[st["step"]]
            geo = lambda e: {k: e[k] for k in ("axis_point", "axis_direction", "tip", "far_end", "radius")}   # noqa: E731
            row = {"t": t, "served": None, "source": None, "calls": 0, "seconds": 0.0, "basis": "insufficiently observable", "reestimation": None}
            ent, searched = cache.get(ident), False

            def do_search(why):
                e, cam, calls, secs = X.search(frames, ident, cond)
                row["calls"] += calls
                row["seconds"] += secs
                row["reestimation"] = why
                return e, cam
            if ent is not None:
                t0 = time.perf_counter()
                axis, ends = {}, {}
                for c in st["cameras"]:
                    z = np.load(Path(seq_dir) / st["step"] / f"{c}.npz")
                    axis[c] = X.axis_view(ent["geometry"], z["depth"], z["seg"], st["label_ids"][ident], z["K"], z["camera_to_world"])
                    ends[c] = end_view(ent["geometry"], z["depth"], z["seg"], st["label_ids"][ident], z["K"], z["camera_to_world"])
                verdict = cache.evidence(ident, "shank", t, axis)
                status, cams_ = end_status(ends)
                row["seconds"] += time.perf_counter() - t0
                row.update(evidence=verdict, end=status)
                if verdict == "contradicted":
                    e, cam = do_search("the cached axis is contradicted")
                    searched = True
                elif status == "absent":
                    cache.evidence(ident, "shank", t, {c: {"samples": C.MIN_SAMPLES, "hook": 0.0, "occluder": 0.0, "open": 1.0} for c in cams_})   # stated as evidence against, with the cameras that show it
                    e, cam = do_search("the cached end is not where the cache puts it")
                    searched = True
                elif status == "in view" and prev_end in ("hidden", "not in any frame"):
                    e, cam = do_search("first clear view of the end after it was hidden")
                    searched = True
                if searched:
                    if e is not None:
                        cache.offer(ident, "shank", t, e, camera=cam, calibration_id=st["calibration_id"])
                    new = cache.get(ident)
                    if new is not None and e is not None:
                        row.update(served=new["geometry"], source="current", basis="directly verified", observed_time=new["observed_time"], camera=cam)
                    elif new is not None:                                  # a first-clear-view search that found no valid estimate: the entry stands
                        row.update(served=new["geometry"], source="cache", basis="cached, end in view", observed_time=new["observed_time"])
                    else:
                        row["basis"] = "invalid"
                    prev_end = "in view" if e is not None else status
                else:
                    basis = "predicted" if verdict == "unverifiable" else "cached, end in view" if status == "in view" else "cached, partly supported"
                    row.update(served=ent["geometry"], source="cache", basis=basis, observed_time=ent["observed_time"])
                    prev_end = status
            else:
                e, cam = do_search("no usable entry")
                row["reestimation"] = None                                # an ordinary search, not a re-estimation
                cache.offer(ident, "shank", t, e, camera=cam, calibration_id=st["calibration_id"])
                if e is not None:
                    row.update(served=geo(e), source="current", basis="directly verified", observed_time=t, camera=cam)
                    prev_end = "in view"
            row["seconds"] = round(row["seconds"], 5)
            rows.append(row)
        out[ident] = {"T3": rows, "cache_log": cache.log}
    return out


def main(seq_dir, out_path):
    meta = json.loads((Path(seq_dir) / "meta.json").read_text())
    obs = X.observe(seq_dir, meta)
    out = {"sequence": meta["sequence"], "inputs": "frames, calibration and labels per step; no simulator state", "thresholds": R.THRESHOLDS,
           "t3_constants": {"END_M": END_M, "BEYOND_M": list(BEYOND_M), "END_IN_VIEW": END_IN_VIEW, "END_HIDDEN": END_HIDDEN, "END_ABSENT": END_ABSENT, "CONTINUES": CONTINUES, "MIN_END_SAMPLES": MIN_END_SAMPLES, "MIN_SIN_VIEW": MIN_SIN_VIEW}, "conditions": {}}
    for cond in ("unknown", "known"):
        base, t3 = X.run(seq_dir, meta, obs, cond), run_t3(seq_dir, meta, obs, cond)
        out["conditions"][cond] = {ident: {**{k: base[ident][k] for k in ("T0", "T1", "T2")}, "T3": t3[ident]["T3"], "cache_log": {**base[ident]["cache_log"], "T3": t3[ident]["cache_log"]}} for ident in meta["hooks"]}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    for ident, r in out["conditions"]["unknown"].items():
        for n in ("T0", "T1", "T2", "T3"):
            print(ident, n, "served", sum(x["served"] is not None for x in r[n]), "calls", sum(x["calls"] for x in r[n]), "".join("c" if x["source"] == "cache" else "n" if x["source"] else "-" for x in r[n]))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
