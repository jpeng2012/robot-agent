#!/usr/bin/env python3
"""V2-F053: calibration correction beyond F052's, and an overview look. (V1 has unrelated files named f053*; this
milestone is v2_f053_*.)

F052's robust observer (v2_f052_observer.RobustObserver) is the unchanged baseline; `CalibratedObserver` differs from
it only in how one camera's frames become points:
  sub-pixel registration  F052 slides the robot's predicted silhouette over the depth image in steps of 2 pixels (about
                          7 mm on the counter at 1 m). Here the search is at every pixel and the best shift is refined
                          by a parabola through the agreement counts on either side
  range                   where the registered silhouette agrees with the image, the median difference between the
                          measured depth and the depth the robot model predicts is the camera's error ALONG its line of
                          sight; it is taken off every depth. (F052's plane correction moves points vertically only: a
                          range error also slides them along the counter.)
  hand camera             its own fingers are too close to register a counter several times further away. Instead, an
                          object that the fixed cameras (now registered) and the hand camera both see whole gives the
                          hand camera's lateral offset; the median of the offsets measured so far in the episode is
                          taken off the hand camera's points
The references are the robot's own geometry (its model at the measured joint positions) and the counter plane. The
calibration error that the simulator injected is never read.

`overview_state`: estimates from the hand camera ALONE, for a look taken from above the task region (see
v2_f053_worker). Objects measured in one image share that camera's calibration error; the differences between their
positions, which is what a clearance depends on, do not contain it."""
import numpy as np
from scipy import ndimage

import v2_f051_vision as V
import v2_f051_worker as W
import v2_f052_observer as O

TABLE_Z, AREA = W.TABLE_Z, W.AREA
REG_MAX_PX, REG_MIN_PIXELS = 14, 400
NEAR, NEAR_MAX_M, NEAR_MATCH_M, NEAR_MAX_PIXELS, NEAR_MIN_GAIN = True, 0.008, 0.004, 4000, 1.05
PAIR_M, WHOLE_SIZE_M, OFFSET_MIN_MEASUREMENTS, OFFSET_MAX_M = 0.015, 0.002, 2, 0.012


def register(depth, own):
    """Sub-pixel shift (dv, du) that brings the robot's predicted depth image onto the depth image, the number of
    pixels that agree there, and the camera's range error (median measured minus predicted depth over those pixels).
    (0, 0), 0, 0.0 with too little robot in view."""
    rv, ru = np.nonzero(np.isfinite(own))
    if len(rv) < REG_MIN_PIXELS:
        return (0.0, 0.0), 0, 0.0
    z, (h, w), k = own[rv, ru], depth.shape, REG_MAX_PX
    score = np.full((2 * k + 1, 2 * k + 1), -1, int)

    def count(dv, du):
        if score[dv + k, du + k] < 0:
            v, u = rv + dv, ru + du
            ok = (v >= 0) & (v < h) & (u >= 0) & (u < w)
            with np.errstate(invalid="ignore"):
                score[dv + k, du + k] = int((np.abs(depth[v[ok], u[ok]] - z[ok]) < O.REG_MATCH_M).sum())
        return score[dv + k, du + k]
    for dv in range(-k, k + 1, 2):                                      # F052's grid: every second pixel
        for du in range(-k, k + 1, 2):
            count(dv, du)
    a0, b0 = np.unravel_index(int(np.argmax(score)), score.shape)
    for dv in range(max(-k, a0 - k - 2), min(k, a0 - k + 2) + 1):       # then every pixel around its best
        for du in range(max(-k, b0 - k - 2), min(k, b0 - k + 2) + 1):
            count(dv, du)
    a, b = np.unravel_index(int(np.argmax(score)), score.shape)

    def peak(m1, m0, p1):                                               # vertex of the parabola through three neighbouring counts
        den = m1 - 2 * m0 + p1
        return 0.0 if den >= 0 else float(np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5))
    fv = peak(count(a - k - 1, b - k), score[a, b], count(a - k + 1, b - k)) if 0 < a < 2 * k else 0.0
    fu = peak(count(a - k, b - k - 1), score[a, b], count(a - k, b - k + 1)) if 0 < b < 2 * k else 0.0
    dv, du = a - k, b - k
    v, u = rv + dv, ru + du
    ok = (v >= 0) & (v < h) & (u >= 0) & (u < w)
    with np.errstate(invalid="ignore"):
        diff = depth[v[ok], u[ok]] - z[ok]
    diff = diff[np.abs(diff) < O.REG_MATCH_M]
    return (dv + fv, du + fu), int(score[a, b]), float(np.median(diff)) if len(diff) else 0.0


def near_translation(depth, own, f):
    """For a camera that sees the robot much nearer than the scene (the hand camera and its own fingers): the sideways
    camera translation (tx, ty, camera frame, metres) that best lays the predicted robot pixels on the image. A
    translation moves a pixel by f t / z: tens of pixels on fingers a few centimetres away, a few on the counter, so
    the fingers measure it well; a small rotation moves every pixel alike and is not separated here (on the fingers it
    is a small part of the shift). (0, 0) when no translation beats none by NEAR_MIN_GAIN."""
    rv, ru = np.nonzero(np.isfinite(own))
    if len(rv) < REG_MIN_PIXELS:
        return (0.0, 0.0), 0
    if len(rv) > NEAR_MAX_PIXELS:
        pick = np.random.default_rng(0).choice(len(rv), NEAR_MAX_PIXELS, replace=False)
        rv, ru = rv[pick], ru[pick]
    z, (h, w) = own[rv, ru], depth.shape

    def count(tx, ty):
        u, v = np.round(ru + f * tx / z).astype(int), np.round(rv - f * ty / z).astype(int)
        ok = (v >= 0) & (v < h) & (u >= 0) & (u < w)
        with np.errstate(invalid="ignore"):
            return int((np.abs(depth[v[ok], u[ok]] - z[ok]) < NEAR_MATCH_M).sum())
    base, best = count(0.0, 0.0), (0, (0.0, 0.0))
    for step, span in ((0.001, NEAR_MAX_M), (0.00025, 0.001)):
        c0 = best[1]
        for tx in np.arange(c0[0] - span, c0[0] + span + 1e-9, step):
            for ty in np.arange(c0[1] - span, c0[1] + span + 1e-9, step):
                n = count(tx, ty)
                if n > best[0]:
                    best = (n, (float(tx), float(ty)))
    return (best[1] if best[0] >= NEAR_MIN_GAIN * max(base, 1) else (0.0, 0.0)), best[0]


def camera_points(c):
    """Points of one camera after fusion, sub-pixel registration, range correction and the self-filter."""
    d = O.fuse(c["depth"])
    (dv, du), support, rng = register(d, c["own"])
    own = O._shift(c["own"], int(round(dv)), int(round(du)), np.inf)
    with np.errstate(invalid="ignore"):
        mask = ndimage.binary_dilation(own <= d + O.SELF_MARGIN_M, iterations=O.SELF_DILATE_PX)
    far = bool(np.isfinite(c["own"]).any() and np.median(c["own"][np.isfinite(c["own"])]) >= O.REG_RANGE_RATIO * np.nanmedian(d))
    h, w = d.shape
    f = 0.5 * h / np.tan(np.radians(c["fovy"]) / 2)
    tx = ty = 0.0
    if not far:
        dv = du = rng = 0.0
        if NEAR:
            (tx, ty), support = near_translation(d, c["own"], f)
            if tx or ty:                                                # the self-filter follows the fingers to where they are seen
                rv, ru = np.nonzero(np.isfinite(c["own"]))
                zz = c["own"][rv, ru]
                uu, vv = np.round(ru + f * tx / zz).astype(int), np.round(rv - f * ty / zz).astype(int)
                ok = (vv >= 0) & (vv < h) & (uu >= 0) & (uu < w)
                moved = np.full(d.shape, np.inf)
                np.minimum.at(moved, (vv[ok], uu[ok]), zz[ok])
                with np.errstate(invalid="ignore"):
                    mask = mask | ndimage.binary_dilation(ndimage.minimum_filter(moved, 3) <= d + O.SELF_MARGIN_M, iterations=O.SELF_DILATE_PX)
    bad = V.flying(np.where(np.isfinite(d), d, 1e3)) | mask | ~np.isfinite(d)
    v, u = np.nonzero(~bad)
    z = d[v, u] - rng
    pc = np.stack([((u - du) - (w - 1) / 2) / f * z - tx, -((v - dv) - (h - 1) / 2) / f * z - ty, -z], 1)
    return pc @ np.asarray(c["R"], float).T + np.asarray(c["pos"], float), np.stack([v, u], 1), z / f, {"shift_px": [float(dv), float(du)], "range_m": float(rng), "near_translation_m": [float(tx), float(ty)], "robot_pixels_agreeing": int(support), "fixed_camera": far}


def views(captured):
    out, info = [], []
    for c in captured:
        P, px, pw, rec = camera_points(c)
        P, plane = O.level(P)
        rec["plane"] = plane
        out.append((P, px, pw, c["depth"][0].shape))
        info.append(rec)
    return out, info


def _centre(d):
    return np.asarray(d["rect_centre"], float)


class _Extras:
    """Added to an observer without changing its estimates: the corrected points of the last look (for the harness's
    calibration-accuracy record), the cross-view spread, and the overview look."""
    last_views, spread_m = None, None

    def _note(self, vs, info):
        """Cross-view spread: the largest distance, over the objects that the fixed cameras and the hand camera both
        see whole, between the two groups' centres. It is what the observer can itself see of its calibration
        mismatch; the clearance logic uses it as the uncertainty of a relative position."""
        self.last_views = [(P, px) for P, px, _, _ in vs]
        far = [v for v, i in zip(vs, info) if i["fixed_camera"]]
        near = [v for v, i in zip(vs, info) if not i["fixed_camera"]]
        gaps = []
        if far and near:
            df, dn = V.detect(far, TABLE_Z, AREA)[0], V.detect(near, TABLE_Z, AREA)[0]
            for n in dn:
                f = min(df, key=lambda x: np.hypot(*(_centre(x) - _centre(n))), default=None)
                if f is None or np.hypot(*(_centre(f) - _centre(n))) > PAIR_M or any(n["cut_by_image"]) or min(f["points"], n["points"]) < W.MIN_QUALITY_POINTS:
                    continue
                if max(abs(a - b) for a, b in zip(sorted(f["rect_half"]), sorted(n["rect_half"]))) <= WHOLE_SIZE_M:
                    gaps.append(_centre(n) - _centre(f))
        if gaps:
            self.spread_m = float(max(np.hypot(*g) for g in gaps))
        return gaps

    def overview(self):
        """A look with the hand camera ALONE (taken from above the task region): the task objects it shows whole, at
        their expected places and with the first look's footprint, get that image's estimate. Returns (state, record)."""
        rec = {"overview": True, "index": len(self.looks)}
        vs, info = self._views()
        near = [v for v, i in zip(vs, info) if not i["fixed_camera"]]
        dets = [d for d in V.detect(near, TABLE_Z, AREA)[0] if d["height"] < V.BAND_M[1] - O.BAND_TOP_MARGIN_M] if near else []
        pred = [e[:2] for e in self.est]
        task = self._split_obstacles(dets, pred)[0] if self.obstacles else dets
        ident, objs = V.match(task, pred, W.MATCH_MAX_M), []
        for i in range(self.n):
            k = ident.get(i)
            ok = k is not None and not any(task[k]["cut_by_image"]) and not [w for w in self._quality(i, task[k]) if w != "moved without being moved"]
            if ok:
                self.est[i], self.moved[i] = self._state(i, task[k])[0], False
            objs.append({"status": "accepted" if ok else "not in the overview", "cluster": task[k] if ok else None})
        rec.update({"objects": objs, "clusters": len(dets), "corrections": info, "abstain": False})
        self.looks.append(rec)
        return tuple(self.est), rec


class F052Observer(_Extras, O.RobustObserver):
    """F052's robust observer, estimates unchanged; only the records and the overview look are added."""

    def _views(self):
        return O.views(self.cam.capture(self.frames))

    def _detect(self):
        vs, info = self._views()
        self._note(vs, info)
        dets, scene = V.detect(vs, TABLE_Z, AREA)
        return [d for d in dets if d["height"] < V.BAND_M[1] - O.BAND_TOP_MARGIN_M], scene, info


class CalibratedObserver(_Extras, O.RobustObserver):
    """F052's observer on views corrected as in the module text. `align`: None, or which camera group is shifted onto
    the other by the median offset measured on objects both see whole ("hand" onto the fixed cameras, or "fixed" onto
    the hand camera)."""

    def __init__(self, cam, t, frames=O.FRAMES, align=None):
        super().__init__(cam, t, frames)
        self.align, self.offsets = align, []

    def _apply(self, vs, info):
        off = np.median(self.offsets, axis=0) if len(self.offsets) >= OFFSET_MIN_MEASUREMENTS else np.zeros(2)
        vs = list(vs)
        if self.align and 0 < np.hypot(*off) <= OFFSET_MAX_M:
            for k, i in enumerate(info):
                if i["fixed_camera"] == (self.align == "fixed"):
                    P, px, pw, shape = vs[k]
                    P = P.copy()
                    P[:, :2] += -off if self.align == "hand" else off
                    vs[k] = (P, px, pw, shape)
        for i in info:
            i["hand_minus_fixed_offset_m"], i["offset_measurements"] = [float(off[0]), float(off[1])], len(self.offsets)
        return vs

    def _views(self):
        vs, info = views(self.cam.capture(self.frames))
        return self._apply(vs, info), info

    def _detect(self):
        vs, info = views(self.cam.capture(self.frames))
        self.offsets += self._note(vs, info)                            # the offset is measured on the views before it is applied
        vs = self._apply(vs, info)
        self.last_views = [(P, px) for P, px, _, _ in vs]
        dets, scene = V.detect(vs, TABLE_Z, AREA)
        return [d for d in dets if d["height"] < V.BAND_M[1] - O.BAND_TOP_MARGIN_M], scene, info
