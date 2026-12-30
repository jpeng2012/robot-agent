"""V2-F061: the footprint size of a box-shaped cluster seen by several cameras whose calibration is not exact.

F051's description (v2_f051_vision.describe) takes the outline of ALL cameras' points together. Each camera's points
are displaced by that camera's calibration error, so the outline of the union is larger than the object by the
displacement between the cameras: under F052's nominal setting a median 2.5 mm per half side, at clean 0.6 mm
(F061's diagnosis). `extent` measures, along each side of F051's rectangle,

  union            the extent of all points (F051's value),
  largest_camera   the largest extent any single camera sees (not affected by the displacement between cameras, but
                   too small when no camera sees the whole side),
  registered       the union extent minus the displacement measured on this object: the spread of the mid-points of
                   the cameras that see the full side (an extent within FULL_TOL_PX pixels of the largest). Never
                   below largest_camera, never above union; equal to union when fewer than two cameras see the full
                   side, i.e. when the displacement cannot be measured. Two cameras that each see only a part of a
                   side look like displaced cameras; a displacement is therefore removed only up to
                   MAX_HALF_CORRECTION_M per half side (the footprint difference the observer already accepts as
                   "the same object", v2_f051_worker.SIZE_TOL_M); a larger apparent displacement leaves the union.

Nothing here uses a known size, a learned correction or a constant offset. `detect` is F051's detect with these
extents added to each cluster as `size_half` (the registered value; F051's own value for a cluster cut by an image
border). The rectangle's centre, yaw and every other field are F051's, unchanged."""
import numpy as np

import v2_f051_vision as V

MIN_CAMERA_POINTS = 30                                                  # a camera with fewer points of the cluster does not measure a side
FULL_TOL_PX = 2.0                                                       # a camera sees the full side when its extent is within one pixel per end of the largest
MAX_HALF_CORRECTION_M = 0.004                                           # = v2_f051_worker.SIZE_TOL_M (tests/test_v2_f061.py); a larger correction is not applied


def extent(P, C, W, yaw, tol_px=FULL_TOL_PX):
    """Half sides (long, short) of the cluster's rectangle of yaw `yaw`: {"union", "largest_camera", "registered"}.
    P: the cluster's points as given to describe; C: camera index per point; W: pixel width per point."""
    P, C, W = np.asarray(P, float), np.asarray(C), np.asarray(W, float)
    keep = P[:, 2] <= float(np.percentile(P[:, 2], V.TOP_PCT)) + V.ABOVE_TOP_M     # describe's own selection
    P, C, W = P[keep], C[keep], W[keep]
    px = float(np.median(W))
    u = np.array([np.cos(yaw), np.sin(yaw)])
    out = {"union": [], "largest_camera": [], "registered": []}
    for axis in (u, np.array([-u[1], u[0]])):
        x = P[:, :2] @ axis
        whole = float(x.max() - x.min())
        iv = [(float(x[C == k].min()), float(x[C == k].max())) for k in np.unique(C) if int((C == k).sum()) >= MIN_CAMERA_POINTS]
        if not iv:
            best = reg = whole
        else:
            best = max(h - lo for lo, h in iv)
            mid = [(lo + h) / 2 for lo, h in iv if h - lo >= best - tol_px * px]
            off = max(mid) - min(mid)
            reg = whole if off > 2 * MAX_HALF_CORRECTION_M else max(best, whole - off)
        for k, v in (("union", whole), ("largest_camera", best), ("registered", reg)):
            out[k].append(v / 2 + px / 2)
    return out


def detect(views, table_z, area):
    """v2_f051_vision.detect, each cluster with `size_half` added."""
    P, C, W, E = V.candidates(views, table_z, area)
    out, large = [], []
    for idx in V.clusters(P):
        if len(idx) < V.MIN_POINTS:
            continue
        d = V.describe(P[idx], W[idx], table_z)
        if d is None or d["extent"] < V.MIN_EXTENT_M:
            continue
        if d["extent"] > V.MAX_EXTENT_M:
            large.append(idx)
            continue
        d = V._support(d, C, E, idx, len(views))
        e = extent(P[idx], C[idx], W[idx], d["rect_yaw"])
        d["size_half"] = [float(x) for x in (d["rect_half"] if any(d["cut_by_image"]) else e["registered"])]
        d["size_parts"] = {k: [float(x) for x in v] for k, v in e.items()}
        out.append(d)
    return out, {"P": P, "C": C, "W": W, "E": E, "large": large, "views": len(views), "table_z": table_z}
