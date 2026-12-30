#!/usr/bin/env python3
"""PER003-C: a minimal, deterministic cache of static-fixture geometry (no filter, no graph). Pure Python.

A cached feature is an estimate that passed the truth-free validity checks, kept with what is needed to decide later
whether it may still be used. Two things are kept apart throughout:
  visibility   was the feature observed (validly) at this step?
  validity     may the cached geometry be used at this step?
A step in which the feature cannot be observed (occlusion, a failed estimate) changes visibility only. Validity changes
only on evidence: a valid observation that disagrees, image evidence that the feature is not where the cache puts it,
or a notified event (calibration change, identity change, physical disturbance, observed movement).

Nothing here reads simulator state. Every input is an estimate, an image-derived consistency summary, or an event the
caller states it observed. When no camera can confirm or contradict a cached feature, that is recorded
(`unverifiable_steps`): movement during such a period cannot be detected by this cache.

States: "valid" (served), "needs_revalidation" (not served; a new valid observation is required), "invalid" (replaced)."""
import math

AGREE_TIP_M, AGREE_DEG = 0.004, 5.0            # a new valid observation agrees with the cache within these
CONTRADICT_OPEN, SUPPORT_HOOK, MIN_SAMPLES = 0.3, 0.6, 15   # image evidence along the cached axis (shares of samples)
EVENTS = ("calibration_changed", "identity_changed", "physical_disturbance", "fixture_moved")


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _norm(a):
    return math.sqrt(sum(x * x for x in a))


def disagreement(g1, g2):
    """(tip distance [m], axis angle [deg]) between two shank geometries in the same frame."""
    d1, d2 = g1["axis_direction"], g2["axis_direction"]
    c = abs(sum(x * y for x, y in zip(d1, d2))) / (_norm(d1) * _norm(d2))
    return _norm(_sub(g1["tip"], g2["tip"])), math.degrees(math.acos(min(1.0, c)))


def make_entry(identity, feature_type, t, est, camera, calibration_id, frame="world"):
    return {"identity": identity, "feature_type": feature_type, "frame": frame,
            "geometry": {k: est[k] for k in ("axis_point", "axis_direction", "tip", "far_end", "radius")},
            "observed_time": t, "last_verified_time": t, "quality": {k: est.get("diagnostics", {}).get(k) for k in ("m_per_px", "width_px", "rod_points", "occupied_fraction", "sin_view")},
            "motion_model": "static fixture: assumed not to move between observations", "source": {"camera": camera, "calibration_id": calibration_id, "radius_source": est.get("radius_source")},
            "state": "valid", "invalidation_reason": None, "currently_visible": True, "unverifiable_steps": 0}


class FeatureCache:
    def __init__(self):
        self.entries, self.log = {}, []

    def _event(self, t, key, what, **kw):
        self.log.append({"t": t, "identity": key[0], "feature_type": key[1], "event": what, **kw})

    def get(self, identity, feature_type="shank"):
        """The entry when it may be used, else None. An entry that needs revalidation is not served."""
        e = self.entries.get((identity, feature_type))
        return e if e is not None and e["state"] == "valid" else None

    def peek(self, identity, feature_type="shank"):
        return self.entries.get((identity, feature_type))

    def offer(self, identity, feature_type, t, est, camera=None, calibration_id=None):
        """One step's observation: a VALID checked estimate, or None when there is none (occluded, refused, invalid).
        None never invalidates and never replaces: it only says the feature was not seen."""
        key, e = (identity, feature_type), self.entries.get((identity, feature_type))
        if est is None:
            if e is not None:
                e["currently_visible"] = False
            return e
        if e is None or e["state"] != "valid":
            self.entries[key] = make_entry(identity, feature_type, t, est, camera, calibration_id)
            self._event(t, key, "established" if e is None else "re-established", camera=camera)
            return self.entries[key]
        tip, ang = disagreement(e["geometry"], est)
        if tip <= AGREE_TIP_M and ang <= AGREE_DEG:
            e.update(last_verified_time=t, currently_visible=True, unverifiable_steps=0)
            self._event(t, key, "verified by a valid observation", camera=camera)
            return e
        old = dict(e, state="invalid", invalidation_reason=f"contradicted by a valid observation: tip {tip * 1e3:.1f} mm, axis {ang:.1f} deg away")
        self._event(t, key, "invalidated", reason=old["invalidation_reason"], camera=camera)
        self.entries[key] = make_entry(identity, feature_type, t, est, camera, calibration_id)
        self.entries[key]["replaced"] = {k: old[k] for k in ("observed_time", "last_verified_time", "invalidation_reason")}
        self._event(t, key, "re-established", camera=camera)
        return self.entries[key]

    def evidence(self, identity, feature_type, t, views):
        """Image evidence about a cached feature WITHOUT a new estimate. `views`: per camera, the shares of samples along the
        cached axis that show the feature ("hook"), something nearer ("occluder") or something else ("open"), and the sample count.
        Returns "supported", "contradicted" or "unverifiable"."""
        key, e = (identity, feature_type), self.entries.get((identity, feature_type))
        if e is None or e["state"] != "valid":
            return None
        usable = {c: v for c, v in views.items() if v["samples"] >= MIN_SAMPLES}
        against = sorted(c for c, v in usable.items() if v["open"] >= CONTRADICT_OPEN)
        support = sorted(c for c, v in usable.items() if v["hook"] >= SUPPORT_HOOK)
        if against and not support:
            e.update(state="needs_revalidation", invalidation_reason=f"the feature is not where the cache puts it (cameras: {', '.join(against[:3])})", currently_visible=False)
            self._event(t, key, "needs revalidation", reason=e["invalidation_reason"])
            return "contradicted"
        if against and support:                                           # cameras disagree: do not keep serving on a split verdict
            e.update(state="needs_revalidation", invalidation_reason="cameras disagree about the cached feature", currently_visible=False)
            self._event(t, key, "needs revalidation", reason=e["invalidation_reason"])
            return "contradicted"
        if support:
            e.update(last_verified_time=t, unverifiable_steps=0)
            return "supported"
        e["unverifiable_steps"] += 1
        self._event(t, key, "unverifiable: no camera can confirm or contradict the cached feature", steps=e["unverifiable_steps"])
        return "unverifiable"

    def notify(self, event, t, identity=None, camera=None, calibration_id=None):
        """An event the caller observed. Affected entries need revalidation; nothing is assumed about where the feature went."""
        if event not in EVENTS:
            raise ValueError(event)
        hit = []
        for key, e in self.entries.items():
            if e["state"] != "valid":
                continue
            if event == "calibration_changed":
                affected = (camera is not None and e["source"]["camera"] == camera) or (calibration_id is not None and e["source"]["calibration_id"] == calibration_id)
            else:
                affected = identity is None or key[0] == identity
            if affected:
                e.update(state="needs_revalidation", invalidation_reason=event.replace("_", " "), currently_visible=False)
                self._event(t, key, "needs revalidation", reason=e["invalidation_reason"])
                hit.append(key)
        return hit
