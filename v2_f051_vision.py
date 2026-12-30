#!/usr/bin/env python3
"""V2-F051: object states from depth images without simulator annotations. Pure geometry (numpy, scipy); no simulator
is imported here, and nothing in this file can read an object pose, a segmentation id or an object size.

Inputs (what a calibrated robot has): depth images of its cameras, each camera's intrinsics and pose (calibration and
forward kinematics), the height of the counter, the work area, the hand position (proprioception), and the task's
object list with, per object, a coarse class and a size rank taken from its NAME ('cookie dough ball': round;
'ice cube, medium' before 'ice cube, large'). Outputs per object: position, yaw where the footprint has one,
footprint size, height, and a quality record.

Method: points above the counter inside the work area, clustered on a horizontal grid; each cluster's footprint is the
convex hull of ALL its points seen from above (side faces project onto the outline), described by its minimum-area
rectangle and by a circle through its extent in 8 directions; its height is the top of its points. Hull extents grow by
half a pixel's footprint on each side (a sampled surface ends, on average, half a pixel short of the true edge).
A round object (a ball or an upright cylinder) is located by a least-squares circle through its side points at mid
height: an oblique camera sees only the near half of a ball's outline, which the hull would take for the whole."""
import itertools

import numpy as np
from scipy import ndimage

BAND_M = (0.006, 0.090)                                                 # points this far above the counter are object candidates (below: the counter itself; above: the arm)
CELL_M = 0.003                                                          # clustering grid
MIN_POINTS, MIN_EXTENT_M, MAX_EXTENT_M = 30, 0.015, 0.060               # a cluster with fewer points or a shorter side is noise; one with a longer side is more than one graspable object (see `split`)
TOP_PCT = 97.0
FLYING_JUMP_M = 0.006
RING_BAND, RING_MIN_POINTS = (0.35, 0.65), 12                           # a round object's outline: the points between these fractions of its height (a ball is widest there; a cylinder is the same at any height)
ABOVE_TOP_M = 0.002                                                     # points higher than this above a cluster's top are not part of its footprint
BORDER_PX = 2
SQUARE_TOL_M = 0.004                                                    # sides closer than this are not told apart (F041's symmetry tolerance)


def flying(depth, jump=FLYING_JUMP_M):
    """Pixels whose depth belongs to neither neighbouring surface: on a silhouette the renderer (as a real depth
    camera) returns a value between the near and the far surface, which back-projects to a point in mid-air. A pixel
    is dropped when, along a row or a column, it differs from BOTH its neighbours by more than `jump`."""
    d = np.asarray(depth, float)
    out = np.zeros(d.shape, bool)
    out[:, 1:-1] |= (np.abs(d[:, 1:-1] - d[:, :-2]) > jump) & (np.abs(d[:, 1:-1] - d[:, 2:]) > jump)
    out[1:-1, :] |= (np.abs(d[1:-1, :] - d[:-2, :]) > jump) & (np.abs(d[1:-1, :] - d[2:, :]) > jump)
    return out


def backproject(depth, fovy_deg, cam_pos, cam_R, drop=None):
    """Points (N, 3) of a depth image in the frame cam_pos / cam_R are given in (MuJoCo camera: x right, y up, looking
    along -z), and for each point its pixel (row, col) and the width of one pixel at its depth. `drop`: pixels to
    leave out (the robot's own); flying pixels are always left out."""
    h, w = depth.shape
    f = 0.5 * h / np.tan(np.radians(fovy_deg) / 2)
    bad = flying(depth) if drop is None else (flying(depth) | drop)
    v, u = np.nonzero(~bad)
    z = depth[v, u]
    pc = np.stack([(u - (w - 1) / 2) / f * z, -(v - (h - 1) / 2) / f * z, -z], 1)
    return pc @ np.asarray(cam_R, float).T + np.asarray(cam_pos, float), np.stack([v, u], 1), z / f


def candidates(views, table_z, area):
    """Object-candidate points of all cameras: above the counter and inside the work area. `views`: list of (points,
    pixels, pixel_width, image_shape), the robot's own pixels already removed. Returns points, camera index, pixel
    width, on-image-border flag."""
    P, C, W, E = [], [], [], []
    for k, (pts, px, pw, shape) in enumerate(views):
        keep = (pts[:, 2] >= table_z + BAND_M[0]) & (pts[:, 2] <= table_z + BAND_M[1]) & (pts[:, 0] >= area[0][0]) & (pts[:, 0] <= area[0][1]) & (pts[:, 1] >= area[1][0]) & (pts[:, 1] <= area[1][1])
        edge = (px[:, 0] < BORDER_PX) | (px[:, 1] < BORDER_PX) | (px[:, 0] >= shape[0] - BORDER_PX) | (px[:, 1] >= shape[1] - BORDER_PX)
        P.append(pts[keep]), C.append(np.full(int(keep.sum()), k)), W.append(pw[keep]), E.append(edge[keep])
    return np.concatenate(P), np.concatenate(C), np.concatenate(W), np.concatenate(E)


def clusters(P, cell=CELL_M):
    """Index arrays of the connected groups of points on a horizontal grid (8-connected, one cell of closing)."""
    if len(P) == 0:
        return []
    ij = np.floor((P[:, :2] - P[:, :2].min(0)) / cell).astype(int) + 1
    grid = np.zeros(ij.max(0) + 2, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(ndimage.binary_dilation(grid, np.ones((3, 3), bool)), np.ones((3, 3), int))
    of = lab[ij[:, 0], ij[:, 1]]
    return [np.nonzero(of == k)[0] for k in range(1, n + 1)]


def hull(P):
    """Convex hull (monotone chain), counter-clockwise."""
    P = np.unique(np.round(np.asarray(P, float), 6), axis=0)
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    if len(P) < 3:
        return P
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])   # noqa: E731
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in P[::-1]:
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def _area(h):
    x, y = h[:, 0], h[:, 1]
    return 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1)))


def describe(P, W, table_z):
    """Footprint and height of one cluster (points P, pixel widths W). None if it has no area."""
    top = float(np.percentile(P[:, 2], TOP_PCT))
    keep = P[:, 2] <= top + ABOVE_TOP_M
    P, W = P[keep], W[keep]
    h = hull(P[:, :2])
    if len(h) < 3:
        return None
    pad = float(np.median(W)) / 2
    best = None
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]
        if np.linalg.norm(e) < 1e-9:
            continue
        u = e / np.linalg.norm(e)
        v = np.array([-u[1], u[0]])
        a, b = h @ u, h @ v
        area = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or area < best[0]:
            best = (area, u, v, (a.max() + a.min()) / 2, (b.max() + b.min()) / 2, a.max() - a.min(), b.max() - b.min())
    area, u, v, ca, cb, la, lb = best
    if area <= 0:
        return None
    if lb > la:                                                         # x axis along the longer side
        u, v, la, lb = v, -u, lb, la
    dirs = [np.array([np.cos(t), np.sin(t)]) for t in np.arange(8) * np.pi / 8]
    c = h.mean(0)
    for _ in range(3):
        c = c + sum(d * (((h - c) @ d).max() + ((h - c) @ d).min()) / 2 for d in dirs) / (len(dirs) / 2)
    radius = float(np.mean([(((h - c) @ d).max() - ((h - c) @ d).min()) / 2 for d in dirs]))
    height = top - table_z
    ring = P[(P[:, 2] >= table_z + RING_BAND[0] * height) & (P[:, 2] <= table_z + RING_BAND[1] * height)][:, :2]
    rc, rr = (None, None)
    if len(ring) >= RING_MIN_POINTS:                                    # least-squares circle through the side points at mid height
        x = np.linalg.lstsq(np.c_[2 * ring, np.ones(len(ring))], (ring ** 2).sum(1), rcond=None)[0]
        rc, rr = x[:2].tolist(), float(np.sqrt(max(x[2] + x[:2] @ x[:2], 0.0)))
    return {"ring_centre": rc, "ring_radius": rr, "ring_points": int(len(ring)), "rect_centre": (ca * best[1] + cb * best[2]).tolist(), "rect_half": [la / 2 + pad, lb / 2 + pad], "rect_yaw": float(np.arctan2(u[1], u[0])), "circle_centre": c.tolist(), "circle_radius": radius + pad,
            "fill": _area(h) / area, "height": height, "extent": float(max(la, lb)), "points": int(len(P)), "pixel_m": 2 * pad}


def _support(d, C, E, idx, n_views):
    d["per_camera"] = [int((C[idx] == k).sum()) for k in range(n_views)]
    d["cut_by_image"] = [bool(E[idx][C[idx] == k].any()) for k in range(n_views)]
    return d


def detect(views, table_z, area):
    """Every object-sized cluster of the scene with its description and per-camera support, and the scene's points
    with the clusters too large to be one object (for `split`)."""
    P, C, W, E = candidates(views, table_z, area)
    out, large = [], []
    for idx in clusters(P):
        if len(idx) < MIN_POINTS:
            continue
        d = describe(P[idx], W[idx], table_z)
        if d is None or d["extent"] < MIN_EXTENT_M:
            continue
        if d["extent"] > MAX_EXTENT_M:
            large.append(idx)
            continue
        out.append(_support(d, C, E, idx, len(views)))
    return out, {"P": P, "C": C, "W": W, "E": E, "large": large, "views": len(views), "table_z": table_z}


def split(scene, centres, want, max_m):
    """Objects standing closer than the clustering resolves form one large cluster. Each large cluster's points are
    divided among the expected object positions `centres` (nearest centre); the parts belonging to the objects `want`
    are described. Returns {object index: description}; an object further than max_m from every large cluster has none."""
    out, c = {}, np.asarray(centres, float)
    for idx in scene["large"]:
        Q = scene["P"][idx]
        own = np.argmin(np.linalg.norm(Q[:, None, :2] - c[None], axis=2), axis=1)
        for i in want:
            part = idx[own == i]
            if i in out or len(part) < MIN_POINTS or np.linalg.norm(scene["P"][part][:, :2] - c[i], axis=1).min() > max_m:
                continue
            d = describe(scene["P"][part], scene["W"][part], scene["table_z"])
            if d is not None and MIN_EXTENT_M <= d["extent"] <= MAX_EXTENT_M:
                out[i] = {**_support(d, scene["C"], scene["E"], part, scene["views"]), "split": True}
    return out


def pose(d, cls):
    """(x, y, yaw or None, half_x, half_y, half_z) of a described cluster read as an object of class `cls`."""
    if cls == "round":
        c, r = (d["ring_centre"], d["ring_radius"]) if d["ring_centre"] is not None else (d["circle_centre"], d["circle_radius"])
        return float(c[0]), float(c[1]), None, r, r, d["height"] / 2
    c, hx, hy = d["rect_centre"], *d["rect_half"]
    return float(c[0]), float(c[1]), d["rect_yaw"], hx, hy, d["height"] / 2


def _size(d, round_):
    return (d["ring_radius"] or d["circle_radius"]) if round_ else float(np.sqrt(d["rect_half"][0] * d["rect_half"][1]))


def identify(dets, meta):
    """First look: which cluster is which object, from shape and size alone. `meta`: per object (class, size rank
    among the objects of its class). Returns {object index: cluster index}, or None when the clusters do not match the
    task's object list (a different number of clusters): then nothing is identified."""
    want_r = sorted((i for i, (c, _) in enumerate(meta) if c == "round"), key=lambda i: meta[i][1])
    want_b = sorted((i for i, (c, _) in enumerate(meta) if c != "round"), key=lambda i: meta[i][1])
    if len(dets) != len(meta):
        return None
    by_fill = sorted(range(len(dets)), key=lambda k: dets[k]["fill"])  # the roundest clusters are the round objects: a comparison between clusters, not a threshold
    rounds = sorted(by_fill[:len(want_r)], key=lambda k: _size(dets[k], True))
    boxes = sorted(by_fill[len(want_r):], key=lambda k: _size(dets[k], False))
    return {**dict(zip(want_r, rounds)), **dict(zip(want_b, boxes))}


def match(dets, predicted, max_m):
    """Later looks: clusters assigned to the objects' predicted positions (least total distance, each within max_m).
    Returns {object index: cluster index} for the objects that have a cluster."""
    n, best = len(predicted), ({}, np.inf)
    ks = list(range(len(dets))) + [None] * n
    for perm in set(itertools.permutations(ks, n)):
        cost, m = 0.0, {}
        for i, k in enumerate(perm):
            if k is None:
                cost += max_m
                continue
            c = dets[k]["rect_centre"]
            dist = float(np.hypot(c[0] - predicted[i][0], c[1] - predicted[i][1]))
            if dist > max_m:
                cost = np.inf
                break
            cost, m[i] = cost + dist, k
        if cost < best[1]:
            best = (m, cost)
    return best[0]


def nearest_branch(yaw, target, period):
    return float(target + (yaw - target + period / 2) % period - period / 2)
