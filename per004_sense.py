#!/usr/bin/env python3
"""PER004: sensor-derived functional geometry for one observation. FRAMES ONLY.

Inputs: per camera a depth image, an entity-label image, intrinsics and the camera pose; the label ids of the wrench,
the hook and the hook's support. Nothing else: no simulator state, no object pose, no feature query, no evaluator
output is read or reachable from here. (Entity labels and calibration are simulator-provided: remaining oracle
information, named as such in every record.)

The frozen estimators and checks are used UNCHANGED: per002_estimate (ring M1, shank), per003r_ring.checked_ring,
per003_reliable.checked_shank, the camera ranking of per003_reliable.rank, and for G2 the cache of per003c_cache with
the image-evidence test of per003c_run.axis_view (condition T2 of PER003-C, selected provisionally).

  G1  stateless: at every observation the ranked cameras are tried until one gives a VALID estimate
  G2  G1, with the shank served from the static-fixture cache while the images do not contradict it (T2)
The ring is a moving feature and is never cached. Bounds: every camera is tried at most once per feature per
observation; there is no retry, no fallback and no substitute value. A feature without a valid estimate is returned
as unavailable with the reasons."""
import time

import per003_reliable as R
import per003c_cache as C
import per003c_run as T2
import per003r_ring as G

MODES = ("G1", "G2")
DECLARED = {"ring_thickness_m": 0.0182, "hook_radius_m": 0.00249}        # the known-dimension secondary condition only (asset records)


class Perception:
    def __init__(self, mode, known=False):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode, self.known = mode, bool(known)
        self.reset()

    def reset(self):
        self.t, self.cache = 0, C.FeatureCache()

    def _status(self, identity, kind, est, basis, camera, calls, secs, tried, **kw):
        ok = est is not None
        out = {"identity": identity, "feature_type": kind, "available": ok, "valid": ok, "basis": basis if ok else None,
               "source": {"estimator": "per002_estimate + " + ("per003r_ring" if kind == "ring" else "per003_reliable") + " checks", "camera": camera,
                          "dimension": "declared" if self.known else "unknown", "masks": "simulator entity labels (oracle)", "calibration": "exact (oracle)"} if ok else None,
               "observed_at": self.t, "age": 0, "estimator_calls": calls, "estimator_s": round(secs, 4), "cameras_tried": tried, **kw}
        if not ok:
            out["unavailable_because"] = "no camera gave a valid estimate" if tried else "the feature is in no camera's image"
        return out

    def _ring(self, frames, ident, wid):
        views = {c: R.ring_cheap_view(d, s, wid, K) for c, (d, s, K, T) in frames.items()}
        tried, secs = {}, 0.0
        for cam in R.rank(views, require=lambda v: v["hole_px"] > R.RING_MIN_HOLE_PX):
            d, s, K, T = frames[cam]
            t0 = time.perf_counter()
            e = G.checked_ring(d, s, wid, K, T, known_thickness=DECLARED["ring_thickness_m"] if self.known else None)
            secs += time.perf_counter() - t0
            if e.get("available") and e.get("valid"):
                tried[cam] = "valid"
                return self._status(ident, "ring", e, "current valid estimate", cam, len(tried), secs, tried,
                                    geometry={"center": [float(x) for x in e["center"]], "normal": [float(x) for x in e["normal"]], "inner_r": float(e["inner_r"])}, thickness_source=e.get("thickness_source"))
            tried[cam] = e.get("invalid_because") or [e.get("rejected")]
        return self._status(ident, "ring", None, None, None, len(tried), secs, tried)

    def _search_shank(self, frames, hid, bid):
        views = {c: R.cheap_view(d, s, hid, K) for c, (d, s, K, T) in frames.items()}
        tried, secs = {}, 0.0
        for cam in R.rank(views):
            d, s, K, T = frames[cam]
            t0 = time.perf_counter()
            e = R.checked_shank(d, s, hid, bid, K, T, declared_radius=DECLARED["hook_radius_m"] if self.known else None)
            secs += time.perf_counter() - t0
            if e.get("available") and e.get("valid"):
                tried[cam] = "valid"
                return e, cam, tried, secs
            tried[cam] = e.get("invalid_because") or [e.get("rejected")]
        return None, None, tried, secs

    @staticmethod
    def _shank_geometry(g):
        return {"axis": [[float(x) for x in g["tip"]], [float(x) for x in g["far_end"]]], "radius": float(g["radius"])}      # free end first

    def _shank(self, frames, ident, hid, bid):
        extra, secs0 = {}, 0.0
        if self.mode == "G2":
            ent = self.cache.get(ident)
            if ent is not None:                                           # T2: compare the cached geometry with the current images; no estimator call
                t0 = time.perf_counter()
                verdict = self.cache.evidence(ident, "shank", self.t, {c: T2.axis_view(ent["geometry"], d, s, hid, K, T) for c, (d, s, K, T) in frames.items()})
                secs0 = time.perf_counter() - t0
                extra = {"evidence": verdict, "evidence_s": round(secs0, 4)}
                ent = self.cache.get(ident)
            if ent is not None:
                out = self._status(ident, "shank", ent["geometry"], f"cache, images {verdict}", ent["source"]["camera"], 0, 0.0, {}, geometry=self._shank_geometry(ent["geometry"]), **extra)
                out.update(observed_at=ent["observed_time"], age=self.t - ent["observed_time"], last_verified_at=ent["last_verified_time"], unverifiable_observations=ent["unverifiable_steps"])
                return out
        e, cam, tried, secs = self._search_shank(frames, hid, bid)
        if self.mode == "G2":
            self.cache.offer(ident, "shank", self.t, e, camera=cam, calibration_id="cal_0")
        if e is None:
            return self._status(ident, "shank", None, None, None, len(tried), secs, tried, **extra)
        return self._status(ident, "shank", e, "current valid estimate", cam, len(tried), secs, tried, geometry=self._shank_geometry(e), **extra)

    def sense(self, frames, ids, ring_ref, shank_ref):
        """frames: camera -> (depth, seg, K, camera_to_world). ids: {"wrench", "hook", "board"} label ids."""
        t0 = time.perf_counter()
        out = {ring_ref: self._ring(frames, ring_ref, ids["wrench"]), shank_ref: self._shank(frames, shank_ref, ids["hook"], ids["board"])}
        rec = {"mode": self.mode, "dimension": "declared" if self.known else "unknown", "observation": self.t, "features": out, "perception_s": round(time.perf_counter() - t0, 4)}
        self.t += 1
        return rec
