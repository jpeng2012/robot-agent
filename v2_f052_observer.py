#!/usr/bin/env python3
"""V2-F052: a visual observer hardened against sensor noise, calibration error, clutter and look-alike objects.
(V1 has unrelated files named f052*; this milestone is v2_f052_*.)

It is given a Camera (v2_f052_worker): depth frames, the robot's own model rendered alone, and the camera poses it is
told. F051's estimator (v2_f051_vision: clustering, footprint, mid-height circle) and F051's quality checks are reused
unchanged; what is added, each for a failure measured in development:
  fusion        the per-pixel median of FRAMES frames, then a 3 x 3 median: depth noise of 2 mm at 1 m left F051 without a
                usable first look (the counter itself rises above the 6 mm band)
  registration  the robot's own silhouette, predicted from its model at the TOLD camera pose, is slid over the depth image
                to where the image shows the robot; the same pixel shift is applied when back-projecting. This removes
                the pan and tilt part of a calibration error, which at 1 m is most of it
  plane         each camera's counter points are fitted with a plane and its points shifted so that the counter is at
                its known height: the residual tilt and height error
  region        only clusters that begin inside the task's region are candidates for the task's objects; anything else
                on the counter is an obstacle for the planner, not a task object (F051 refuses any scene with a
                different number of clusters than the task has objects)
  ambiguity     the first look abstains unless the task's objects are told apart with a margin: the roundest cluster
                rounder than the next by FILL_GAP, boxes of adjacent size rank different by SIZE_GAP. F051 always ranks.
No simulator pose, size or segmentation is read: see tests/test_v2_f052.py."""
import numpy as np
from scipy import ndimage

import v2_f051_vision as V
import v2_f051_worker as W

R41, M = W.R41, W.M
TABLE_Z, AREA = W.TABLE_Z, W.AREA
FRAMES = 5
REG_MAX_PX, REG_STRIDE, REG_MATCH_M, REG_MIN_PIXELS = 14, 2, 0.010, 400   # search range of the silhouette shift; pixels subsampled; a pixel agrees when the predicted robot depth is this close to the image; fewer robot pixels: no shift
SELF_MARGIN_M, SELF_DILATE_PX = 0.006, 3
REG_RANGE_RATIO = 0.5
BAND_TOP_MARGIN_M = 0.004
PLANE_BAND_M, PLANE_TRIM_M, PLANE_MIN_POINTS = 0.030, 0.004, 500
REGION_MARGIN_M = 0.02                                                  # a task object's first estimate lies inside the task's region widened by this
FILL_GAP, SIZE_GAP_M = 0.03, 0.0012
OBSTACLE_MATCH_M = 0.03


def fuse(frames):
    """One depth image from several: per-pixel median over the frames that returned a value, then a 3 x 3 median."""
    d = np.nanmedian(np.stack(frames), axis=0) if len(frames) > 1 else np.array(frames[0], float)
    pad = np.pad(d, 1, mode="edge")
    win = np.stack([pad[i:i + d.shape[0], j:j + d.shape[1]] for i in range(3) for j in range(3)])
    with np.errstate(all="ignore"):
        sm = np.nanmedian(win, axis=0)
    jump = np.nanmax(win, axis=0) - np.nanmin(win, axis=0)
    return np.where(np.isfinite(d) & (jump < 0.02), sm, d)              # at a depth step the pixel keeps its own value: smoothing must not move an edge


def register(depth, own):
    """Pixel shift (dv, du) that brings the robot's predicted depth image `own` (inf where the model shows no robot)
    onto the depth image: the shift with the most pixels where the two agree. (0, 0) with too little robot in view."""
    s = REG_STRIDE
    d, o = depth[::s, ::s], own[::s, ::s]
    rv, ru = np.nonzero(np.isfinite(o))
    if len(rv) < REG_MIN_PIXELS / (s * s):
        return (0, 0), 0
    z, best, h, w = o[rv, ru], ((0, 0), -1), d.shape[0], d.shape[1]
    k = REG_MAX_PX // s
    for dv in range(-k, k + 1):
        for du in range(-k, k + 1):
            v, u = rv + dv, ru + du
            ok = (v >= 0) & (v < h) & (u >= 0) & (u < w)
            with np.errstate(invalid="ignore"):
                n = int((np.abs(d[v[ok], u[ok]] - z[ok]) < REG_MATCH_M).sum())
            if n > best[1] or (n == best[1] and abs(dv) + abs(du) < abs(best[0][0]) + abs(best[0][1])):
                best = ((dv, du), n)
    return (best[0][0] * s, best[0][1] * s), best[1]


def _shift(img, dv, du, fill):
    out = np.full(img.shape, fill, img.dtype)
    h, w = img.shape
    out[max(dv, 0):h + min(dv, 0), max(du, 0):w + min(du, 0)] = img[max(-dv, 0):h + min(-dv, 0), max(-du, 0):w + min(-du, 0)]
    return out


def camera_points(c, frames=None):
    """Points of one camera after fusion, registration and the self-filter (not yet plane-corrected). The shift always
    places the self-filter. It corrects the back-projection only when the robot is seen at about the range of the scene
    (the fixed cameras): for the hand camera, which sees its own fingers at a few centimetres, a shift found on the
    fingers says nothing about a counter several times further away."""
    d = fuse(c["depth"] if frames is None else c["depth"][:frames])
    (dv, du), support = register(d, c["own"])
    own = _shift(c["own"], dv, du, np.inf)
    with np.errstate(invalid="ignore"):
        mask = ndimage.binary_dilation(own <= d + SELF_MARGIN_M, iterations=SELF_DILATE_PX)
    far = bool(np.isfinite(c["own"]).any() and np.median(c["own"][np.isfinite(c["own"])]) >= REG_RANGE_RATIO * np.nanmedian(d))
    if not far:
        dv = du = 0
    bad = V.flying(np.where(np.isfinite(d), d, 1e3)) | mask | ~np.isfinite(d)
    h, w = d.shape
    f = 0.5 * h / np.tan(np.radians(c["fovy"]) / 2)
    v, u = np.nonzero(~bad)
    z = d[v, u]
    pc = np.stack([((u - du) - (w - 1) / 2) / f * z, -((v - dv) - (h - 1) / 2) / f * z, -z], 1)     # the pixel the TOLD camera would have seen this point at
    return pc @ np.asarray(c["R"], float).T + np.asarray(c["pos"], float), np.stack([v, u], 1), z / f, {"shift_px": [int(dv), int(du)], "robot_pixels_agreeing": int(support), "fixed_camera": far}


def level(P):
    """Shift the points so that the counter they contain lies at its known height. The counter is the most populated
    millimetre of height among the points near the expected counter inside the work area; a plane z = a x + b y + c is
    fitted to the points within PLANE_TRIM_M of it (twice) and subtracted. Unchanged with too few counter points."""
    near = (np.abs(P[:, 2] - TABLE_Z) < PLANE_BAND_M) & (P[:, 0] >= AREA[0][0]) & (P[:, 0] <= AREA[0][1]) & (P[:, 1] >= AREA[1][0]) & (P[:, 1] <= AREA[1][1])
    Q = P[near]
    if len(Q) < PLANE_MIN_POINTS:
        return P, None
    hist, edges = np.histogram(Q[:, 2], bins=np.arange(TABLE_Z - PLANE_BAND_M, TABLE_Z + PLANE_BAND_M + 1e-9, 0.001))
    hist = np.convolve(hist, np.ones(3), mode="same")
    z0 = float(edges[int(np.argmax(hist))] + 0.0005)
    coef = np.array([0.0, 0.0, z0])
    for _ in range(2):
        A = np.c_[Q[:, :2], np.ones(len(Q))]
        S = np.abs(A @ coef - Q[:, 2]) < PLANE_TRIM_M
        if S.sum() < PLANE_MIN_POINTS:
            return P, None
        coef = np.linalg.lstsq(A[S], Q[S, 2], rcond=None)[0]
    out = P.copy()
    out[:, 2] = P[:, 2] - (P[:, :2] @ coef[:2] + coef[2]) + TABLE_Z
    return out, [float(x) for x in coef]


def views(captured, frames=None):
    """F051's view format from a Camera capture, with the corrections above; and the per-camera correction record."""
    out, info = [], []
    for c in captured:
        P, px, pw, rec = camera_points(c, frames)
        P, plane = level(P)
        rec["plane"] = plane
        out.append((P, px, pw, c["depth"][0].shape))
        info.append(rec)
    return out, info


class RobustObserver:
    """F051's checked observer on corrected views, with region-based candidates, obstacles and an ambiguity test.
    Statuses per object as in F051 (accepted, held, predicted; a re-observation takes NEW frames). look() returns
    (state or None, record); None is an explicit abstention, and the record says why."""

    def __init__(self, cam, t, frames=FRAMES):
        self.cam, self.t, self.objs, self.n, self.frames = cam, t, t["objects"], len(t["objects"]), frames
        self.meta = [W.META[o] for o in self.objs]
        self.goal_yaw = [float(t["yaw"][i] + t["dest"][i]["yaw"]) for i in range(self.n)]
        self.yaw = [self.goal_yaw[i] - float(t["dest"][i]["yaw"]) for i in range(self.n)]
        a = t.get("area") or [list(M.BOX[0]), list(M.BOX[1])]
        self.region = [[a[0][0] - REGION_MARGIN_M, a[0][1] + REGION_MARGIN_M], [a[1][0] - REGION_MARGIN_M, a[1][1] + REGION_MARGIN_M]]
        self.sigma, self.geometry, self.period, self.rest_z = (0.0, 0.0), None, None, None
        self.est, self.moved, self.looks, self.obstacles, self.gave_up = [None] * self.n, [False] * self.n, [], [], None

    note_move = W.VisualObserver.note_move
    _state = W.VisualObserver._state
    _quality = W.VisualObserver._quality

    def _detect(self):
        """Clusters of all cameras together on the corrected views. A cluster that reaches the top of the height band
        is not an object standing on the counter (in development: part of the hand, where a calibration error had
        moved the self-filter off it) and is left out."""
        vs, info = views(self.cam.capture(self.frames))
        dets, scene = V.detect(vs, TABLE_Z, AREA)
        return [d for d in dets if d["height"] < V.BAND_M[1] - BAND_TOP_MARGIN_M], scene, info

    def _inside(self, d):
        c = d["rect_centre"]
        return self.region[0][0] <= c[0] <= self.region[0][1] and self.region[1][0] <= c[1] <= self.region[1][1]

    def _first(self, dets, rec):
        cand = [k for k, d in enumerate(dets) if self._inside(d) and d["points"] >= W.MIN_QUALITY_POINTS]
        rec["candidates"], rec["outside_the_region"] = len(cand), len(dets) - len(cand)
        if len(cand) != self.n:
            rec["why_abstain"] = f"{len(cand)} clusters inside the task's region for {self.n} task objects"
            return False
        sub = [dets[k] for k in cand]
        ident = V.identify(sub, self.meta)
        n_round = sum(c == "round" for c, _ in self.meta)
        fills = sorted(d["fill"] for d in sub)
        if 0 < n_round < self.n and fills[n_round] - fills[n_round - 1] < FILL_GAP:
            rec["why_abstain"] = "round and box-shaped clusters are not told apart with a margin"
            return False
        for cls in ("round", "box"):
            same = sorted((self.meta[i][1], i) for i in range(self.n) if (self.meta[i][0] == "round") == (cls == "round"))
            sizes = [V._size(sub[ident[i]], cls == "round") for _, i in same]
            if any(b - a < SIZE_GAP_M for a, b in zip(sizes, sizes[1:])):
                rec["why_abstain"] = "two objects of one class are too close in size to rank"
                return False
        geo, period = {}, []
        for i, o in enumerate(self.objs):
            _, (hx, hy, hz) = self._state(i, sub[ident[i]])
            geo[o] = {"half": [hx, hy, hz], "rest_z": TABLE_Z + hz}
            order = R41.symmetry_order(M.SHAPE[o], [hx, hy, hz])
            period.append(2 * np.pi / order if order else None)
        self.geometry, self.period, self.rest_z = geo, period, [geo[o]["rest_z"] for o in self.objs]
        for i in range(self.n):
            self.est[i] = self._state(i, sub[ident[i]])[0]
        rec["objects"] = [{"status": "accepted", "cluster": sub[ident[i]]} for i in range(self.n)]
        self.obstacles = [self._obstacle(d) for k, d in enumerate(dets) if k not in cand]
        rec["obstacles"] = len(self.obstacles)
        return True

    @staticmethod
    def _obstacle(d):
        return (float(d["rect_centre"][0]), float(d["rect_centre"][1]), float(np.hypot(*d["rect_half"])))

    def _split_obstacles(self, dets, pred):
        """Clusters that are known obstacles (near where one was seen) are set aside; the rest may be task objects."""
        rest, obst = [], []
        for d in dets:
            c = d["rect_centre"]
            near_obst = any(np.hypot(c[0] - x, c[1] - y) <= OBSTACLE_MATCH_M for x, y, _ in self.obstacles)
            near_task = any(np.hypot(c[0] - p[0], c[1] - p[1]) <= W.MATCH_MAX_M for p in pred)
            (obst if near_obst and not (near_task and not self._nearer_obstacle(c, pred)) else rest).append(d)
        return rest, obst

    def _nearer_obstacle(self, c, pred):
        do = min(np.hypot(c[0] - x, c[1] - y) for x, y, _ in self.obstacles)
        dt = min(np.hypot(c[0] - p[0], c[1] - p[1]) for p in pred)
        return do <= dt

    def look(self, need=()):
        rec = {"index": len(self.looks), "first": self.geometry is None}
        if self.gave_up:                                                # no identity was established at the first look: nothing later can be attributed to a task object
            rec.update({"abstain": True, "why_abstain": self.gave_up, "clusters": 0})
            self.looks.append(rec)
            return None, rec
        dets, scene, info = self._detect()
        rec.update({"clusters": len(dets), "corrections": info})
        if self.geometry is None:
            ok = self._first(dets, rec)
            if not ok:                                                  # once more on new frames before abstaining
                rec["reobserved"] = True
                dets, scene, info = self._detect()
                ok = self._first(dets, rec)
                if ok:
                    rec.pop("why_abstain", None)
            rec["abstain"] = not ok
            if not ok:
                self.gave_up = rec["why_abstain"]
            self.looks.append(rec)
            return (tuple(self.est) if ok else None), rec
        pred = [e[:2] for e in self.est]
        task, obst = self._split_obstacles(dets, pred) if self.obstacles else (dets, [])
        ident = V.match(task, pred, W.MATCH_MAX_M)
        objs, new, abstain, again = [], list(self.est), False, None
        for i in range(self.n):
            k = ident.get(i)
            o = {"status": "missing" if k is None else "accepted", "cluster": None if k is None else task[k]}
            if k is not None:
                o["why"] = self._quality(i, task[k])
                if o["why"]:
                    o["status"] = "request"
            if o["status"] != "accepted":
                o["first_status"] = o["status"]
                if again is None:                                       # one re-observation per look: NEW frames, the objects looked for where they are expected
                    d2, s2, _ = self._detect()
                    t2, _ = self._split_obstacles(d2, pred) if self.obstacles else (d2, [])
                    again = (t2, V.match(t2, pred, W.MATCH_MAX_M), V.split(s2, pred, range(self.n), W.MATCH_MAX_M))
                t2, m2, parts = again
                c2 = t2[m2[i]] if i in m2 else parts.get(i)
                if c2 is not None and not self._quality(i, c2):
                    o.update({"status": "accepted", "cluster": c2, "reobserved": True})
                elif not self.moved[i]:
                    o["status"] = "held"
                else:
                    o["status"] = "predicted"
                    abstain = abstain or i in need
            if o["status"] == "accepted":
                new[i] = self._state(i, o["cluster"])[0]
            objs.append(o)
        if obst:
            self.obstacles = [self._obstacle(d) for d in obst] + [ob for ob in self.obstacles if not any(np.hypot(ob[0] - d["rect_centre"][0], ob[1] - d["rect_centre"][1]) <= OBSTACLE_MATCH_M for d in obst)]
        rec.update({"objects": objs, "abstain": bool(abstain), "obstacles": len(self.obstacles)})
        if abstain:
            rec["why_abstain"] = "the object to grasp has no accepted estimate since the robot last carried it"
        self.looks.append(rec)
        if abstain:
            return None, rec
        for i in range(self.n):
            if new[i] is not self.est[i]:
                self.est[i], self.moved[i] = new[i], False
        return tuple(self.est), rec
