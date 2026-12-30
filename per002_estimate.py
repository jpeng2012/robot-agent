#!/usr/bin/env python3
"""PER002-A: geometric estimation of the wrench ring and the hook shank from ONE camera's ideal depth image, its
calibration and the simulator's ENTITY masks (wrench, hook, pegboard). Nothing else is read: no ground-truth feature,
no part mask, no object dimension, no pose. `truth.json` is never opened here (per002_score.py does the scoring).

  <VABAR python> per002_estimate.py <render_dir> <out.json>

Camera model (settled by the two-resolution test in docs/per002/pixel_convention.json): the ray of pixel (u, v) passes
through the integer coordinate (u, v); depth is distance along the optical axis in metres; +z forward, +x right, +y down.

Methods
  M0 ring   centroid of the hole visible in the wrench mask, placed at the depth of the wrench pixels around it (PER001's baseline)
  M1 ring   face plane (RANSAC) -> rim points where the hole meets the face, intersected with the plane at pixel edges,
            plus inner-wall points projected onto the plane -> circle (RANSAC start, then the INSCRIBED circle of the
            inner profile, which need not be round) -> centre, radius;
            thickness from the visible depth of the inner wall; centre = circle centre moved half the thickness into the part
  M1 hook   straight thin segments of the hook's point set (sequential RANSAC lines) -> the one protruding farthest
            from the support (pegboard plane) -> cylinder fit: axis and radius (radius free, or fixed when the caller
            DECLARES a known radius)
Hyper-parameters are fixed constants below, chosen on the development set; none is an object dimension."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize

WRENCH, HOOK, BOARD = "wrench_1", "wrench_hook_1", "pegboard"
RNG_SEED, PLANE_ITERS, CIRCLE_ITERS, LINE_ITERS = 0, 300, 500, 400
ROD_BAND_M = 0.008            # a rod candidate collects hook points within this distance of a line (an upper bound on rod radius, not a measured radius)
MIN_RING_POINTS, MIN_ARC_DEG, MIN_ROD_POINTS, MIN_ROD_LENGTH_M = 12, 150.0, 25, 0.02
INSCRIBED_Q = 0.15            # share of inner-profile points allowed inside the fitted circle (lower-envelope fit)
MAX_ROD_ANGLE_FROM_SUPPORT_NORMAL_DEG = 60.0   # a rod lying along its support is not the protruding one


def rays(u, v, K):
    return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, dtype=np.float64)], axis=-1)


def to_world(cam_pts, T):
    return cam_pts @ T[:3, :3].T + T[:3, 3]


def backproject(depth, K, T, mask):
    v, u = np.nonzero(mask & (depth > 0))
    return to_world(rays(u.astype(np.float64), v.astype(np.float64), K) * depth[v, u].astype(np.float64)[:, None], T), u, v


def footprint(depth_m, K):
    return depth_m / K[0, 0]                                              # metres per pixel at that depth


def fit_plane(P):
    c = P.mean(0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][2]
    return c, n


def ransac_plane(P, tol, rng):
    best, mask = 0, None
    for _ in range(PLANE_ITERS):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        m = np.abs((P - a) @ n) < tol
        if m.sum() > best:
            best, mask = int(m.sum()), m
    if mask is None:
        return None
    c, n = fit_plane(P[mask])
    return c, n, np.abs((P - c) @ n) < tol


def circle_lsq(xy):
    """Algebraic fit, then geometric refinement."""
    A = np.c_[2 * xy, np.ones(len(xy))]
    sol = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)[0]
    c0, r0 = sol[:2], np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 1e-12))
    res = optimize.least_squares(lambda p: np.linalg.norm(xy - p[:2], axis=1) - p[2], [*c0, r0])
    return res.x[:2], abs(res.x[2])


def ransac_circle(xy, tol, rng, accept=None):
    best, mask = 0, None
    for _ in range(CIRCLE_ITERS):
        p = xy[rng.choice(len(xy), 3, replace=False)]
        A = np.c_[2 * p, np.ones(3)]
        if abs(np.linalg.det(A)) < 1e-14:
            continue
        s = np.linalg.solve(A, (p ** 2).sum(1))
        c, r2 = s[:2], s[2] + s[:2] @ s[:2]
        if r2 <= 0 or (accept is not None and not accept(c, np.sqrt(r2))):
            continue
        m = np.abs(np.linalg.norm(xy - c, axis=1) - np.sqrt(r2)) < tol
        if m.sum() > best:
            best, mask = int(m.sum()), m
    if mask is None or best < 3:
        return None
    c, r = circle_lsq(xy[mask])
    m = np.abs(np.linalg.norm(xy - c, axis=1) - r) < tol
    if m.sum() >= 3:
        c, r = circle_lsq(xy[m])
    return c, r, np.abs(np.linalg.norm(xy - c, axis=1) - r) < tol


def inscribed_circle(xy, c0, r0, tol):
    """The circle the inner profile touches from outside (its inscribed circle): a lower-envelope fit. A ring's inner
    profile need not be round (the development wrench's is hexagonal), so an ordinary circle fit through all profile
    points is too large and, on a partial arc, displaced. Pinball loss: a point inside the circle costs (1 - Q) per
    metre, a point outside costs Q, so about a share Q of the profile ends up inside."""
    c, r = np.asarray(c0, dtype=np.float64), float(r0)
    for window in (0.35, 0.25, 0.25):
        d = np.linalg.norm(xy - c, axis=1)
        sel = xy[(d > (1 - window) * r) & (d < (1 + window) * r)]
        if len(sel) < MIN_RING_POINTS:
            return None

        def loss(p):
            e = np.linalg.norm(sel - p[:2], axis=1) - p[2]
            return float(np.where(e >= 0, INSCRIBED_Q * e, (INSCRIBED_Q - 1) * e).sum())
        res = optimize.minimize(loss, [*c, r * 0.95], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})
        c, r = res.x[:2], abs(float(res.x[2]))
    d = np.linalg.norm(xy - c, axis=1)
    return c, r, (d > r - tol) & (d < (1 + window) * r), np.abs(d - r) < tol


def hole_of(wm):
    """The largest region enclosed by the wrench mask, or None."""
    holes, k = ndimage.label(ndimage.binary_fill_holes(wm) & ~wm)
    if not k:
        return None
    sizes = ndimage.sum(np.ones_like(holes), holes, range(1, k + 1))
    return holes == (1 + int(np.argmax(sizes)))


def ring_m0(depth, seg_wrench, K, T):
    hole = hole_of(seg_wrench)
    if hole is None:
        return {"available": False, "rejected": "no enclosed region in the wrench mask"}
    rim = ndimage.binary_dilation(hole, iterations=2) & seg_wrench & (depth > 0)
    if rim.sum() < 5:
        return {"available": False, "rejected": "too few wrench pixels around the hole"}
    vv, uu = np.nonzero(hole)
    z = float(np.median(depth[rim]))
    c = to_world(rays(np.array([uu.mean()]), np.array([vv.mean()]), K) * z, T)[0]
    return {"available": True, "center": c.tolist(), "inner_r": float(np.sqrt(hole.sum() / np.pi) * footprint(z, K)), "hole_px": int(hole.sum())}


def ring_m1(depth, seg_wrench, K, T, known_thickness=None, rng=None):
    rng = rng or np.random.default_rng(RNG_SEED)
    hole = hole_of(seg_wrench)
    if hole is None:
        return {"available": False, "rejected": "no enclosed region in the wrench mask"}
    eq_r = np.sqrt(hole.sum() / np.pi)
    near = ndimage.binary_dilation(hole, iterations=int(np.ceil(1.6 * eq_r)) + 3) & seg_wrench & (depth > 0)
    P, u, v = backproject(depth, K, T, near)
    if len(P) < 30:
        return {"available": False, "rejected": "too few wrench points around the hole"}
    fp = footprint(float(np.median(depth[near])), K)
    tol = max(0.0004, 0.5 * fp)
    pl = ransac_plane(P, tol, rng)
    if pl is None:
        return {"available": False, "rejected": "no face plane"}
    pc, n, on_face = pl
    cam = T[:3, 3]
    if (cam - pc) @ n < 0:
        n = -n                                                            # the face normal points towards the camera
    below = (P - pc) @ n < -2.5 * tol                                     # behind the face: inner wall, outer wall, other faces
    # rim: the pixel edge between a hole pixel and a neighbouring face pixel, intersected with the face plane
    face_img = np.zeros_like(hole)
    face_img[v[on_face], u[on_face]] = True
    edges = []
    for dv, du in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nb = np.roll(face_img, (-dv, -du), axis=(0, 1))                  # nb[v, u] = face_img[v + dv, u + du]
        vv, uu = np.nonzero(hole & nb)
        edges.append(np.stack([uu + 0.5 * du, vv + 0.5 * dv], axis=1))
    e = np.concatenate(edges) if edges else np.zeros((0, 2))
    d = rays(e[:, 0], e[:, 1], K) @ T[:3, :3].T                          # world directions of the edge rays
    s = ((pc - cam) @ n) / (d @ n)
    rim_pts = cam + d * s[:, None]
    # inner wall: surface behind the face that is connected, in the image, to the hole. The ring's OUTER wall is also
    # behind the face, on the side towards the camera, but the face lies between it and the hole.
    below_img = np.zeros_like(hole)
    below_img[v[below], u[below]] = True
    lab, k = ndimage.label(below_img | hole, structure=np.ones((3, 3)))
    inner = below_img & np.isin(lab, np.unique(lab[hole]))
    wall_pts = P[inner[v, u]]
    # plane coordinates
    ax1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    ax1 /= np.linalg.norm(ax1)
    ax2 = np.cross(n, ax1)
    xy = lambda Q: np.stack([(Q - pc) @ ax1, (Q - pc) @ ax2], axis=1)     # noqa: E731
    cand = np.concatenate([xy(rim_pts), xy(wall_pts)])
    is_rim = np.r_[np.ones(len(rim_pts), bool), np.zeros(len(wall_pts), bool)]
    if len(cand) < MIN_RING_POINTS:
        return {"available": False, "rejected": f"{len(cand)} rim and wall points", "rim_points": int(len(rim_pts)), "wall_points": int(len(wall_pts))}
    # the hole's own image region bounds where the centre may be: its back-projection onto the face plane
    hv, hu = np.nonzero(hole)
    dh = rays(hu.astype(float), hv.astype(float), K) @ T[:3, :3].T
    hole_xy = xy(cam + dh * (((pc - cam) @ n) / (dh @ n))[:, None])
    lo, hi = hole_xy.min(0) - 2 * fp, hole_xy.max(0) + 2 * fp
    span = float(np.linalg.norm(hi - lo))
    fit = ransac_circle(cand, tol * 1.5, rng, accept=lambda c, r: bool((c >= lo).all() and (c <= hi).all() and r < 1.5 * span))
    if fit is None:
        return {"available": False, "rejected": "no circle", "rim_points": int(len(rim_pts)), "wall_points": int(len(wall_pts))}
    ins = inscribed_circle(cand, fit[0], fit[1], tol * 1.5)
    if ins is None:
        return {"available": False, "rejected": "too few profile points", "rim_points": int(len(rim_pts)), "wall_points": int(len(wall_pts))}
    c2, r, inl, touching = ins                                            # inl: the inner profile; touching: its points on the circle
    ang = np.degrees(np.arctan2(*(cand[inl] - c2).T[::-1]))
    arc = 15.0 * len(set(np.floor(ang / 15.0).astype(int)))
    res = np.abs(np.linalg.norm(cand[touching] - c2, axis=1) - r) if touching.any() else np.zeros(1)
    out = {"rim_points": int(len(rim_pts)), "wall_points": int(len(wall_pts)), "rim_inliers": int((inl & is_rim).sum()), "wall_inliers": int((inl & ~is_rim).sum()), "arc_coverage_deg": arc,
           "touching_points": int(touching.sum()), "ordinary_circle_radius_mm": round(float(fit[1]) * 1e3, 3),
           "circle_residual_rms_mm": round(float(np.sqrt((res ** 2).mean())) * 1e3, 4), "face_points": int(on_face.sum()), "hole_px": int(hole.sum()), "mm_per_px": round(fp * 1e3, 3)}
    if inl.sum() < MIN_RING_POINTS or arc < MIN_ARC_DEG:
        return {"available": False, "rejected": f"inner profile seen over {arc:.0f} degrees ({int(inl.sum())} points)", **out}
    centre_face = pc + c2[0] * ax1 + c2[1] * ax2
    wall_in = wall_pts[inl[len(rim_pts):]]
    visible_wall = float(np.percentile(-(wall_in - pc) @ n, 98)) if len(wall_in) >= 5 else 0.0
    t = float(known_thickness) if known_thickness is not None else visible_wall
    return {"available": True, "center": (centre_face - n * t / 2).tolist(), "center_on_face": centre_face.tolist(), "normal": n.tolist(), "inner_r": float(r), "thickness_used": t, "visible_wall_depth": visible_wall,
            "thickness_source": "declared" if known_thickness is not None else "visible inner wall", **out}


def line_inliers(P, a, d, band):
    rel = P - a
    return np.linalg.norm(rel - np.outer(rel @ d, d), axis=1) < band


def rod_candidates(P, rng, k=3):
    """Up to k straight thin segments: (point on line, direction, inlier mask over P), by sequential RANSAC."""
    out, left = [], np.ones(len(P), bool)
    for _ in range(k):
        idx = np.nonzero(left)[0]
        if len(idx) < MIN_ROD_POINTS:
            break
        best, bm = 0, None
        for _ in range(LINE_ITERS):
            a, b = P[rng.choice(idx, 2, replace=False)]
            d = b - a
            if np.linalg.norm(d) < 0.01:
                continue
            d /= np.linalg.norm(d)
            m = line_inliers(P[idx], a, d, ROD_BAND_M / 2)
            if m.sum() > best:
                best, bm = int(m.sum()), m
        if bm is None or best < MIN_ROD_POINTS:
            break
        Q = P[idx][bm]
        c = Q.mean(0)
        d = np.linalg.svd(Q - c, full_matrices=False)[2][0]
        m = np.zeros(len(P), bool)
        m[idx[line_inliers(P[idx], c, d, ROD_BAND_M / 2)]] = True
        mm = m
        out.append((c, d, mm))
        left &= ~m
    return out


def cylinder_fit(Q, c, d, cam, radius=None):
    """Axis (through c0 + offsets, direction d perturbed) and radius, from surface points Q. Returns (point, direction, radius, rms)."""
    e1 = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    away = c - cam
    away -= (away @ d) * d
    away /= np.linalg.norm(away)                                          # the axis lies behind the visible surface, as seen from the camera
    r0 = radius if radius is not None else max(0.001, float(np.median(np.linalg.norm((Q - c) - np.outer((Q - c) @ d, d), axis=1))) * 1.5)
    c0 = c + away * r0 * 0.7

    def unpack(p):
        dd = d + p[2] * e1 + p[3] * e2
        return c0 + p[0] * e1 + p[1] * e2, dd / np.linalg.norm(dd), (radius if radius is not None else abs(p[4]))

    def resid(p):
        a, dd, r = unpack(p)
        rel = Q - a
        return np.linalg.norm(rel - np.outer(rel @ dd, dd), axis=1) - r
    res = optimize.least_squares(resid, [0, 0, 0, 0] + ([] if radius is not None else [r0]), loss="soft_l1", f_scale=0.0005)
    a, dd, r = unpack(res.x)
    return a, dd, float(r), float(np.sqrt((resid(res.x) ** 2).mean()))


def hook_m1(depth, seg_hook, seg_board, K, T, known_radius=None, rng=None):
    rng = rng or np.random.default_rng(RNG_SEED)
    P = backproject(depth, K, T, seg_hook)[0]
    if len(P) < MIN_ROD_POINTS:
        return {"available": False, "rejected": f"{len(P)} hook points"}
    cands = rod_candidates(P, rng)
    if not cands:
        return {"available": False, "rejected": "no straight segment"}
    cam, board = T[:3, 3], None
    B = backproject(depth, K, T, seg_board)[0]
    if len(B) >= 200:
        pl = ransac_plane(B[rng.choice(len(B), min(len(B), 4000), replace=False)], 0.002, rng)
        if pl is not None:
            board = (pl[0], pl[1] if (cam - pl[0]) @ pl[1] > 0 else -pl[1])    # normal towards the camera side of the board
    scored = []
    for c, d, m in cands:
        s = (P[m] - c) @ d
        length = 0.002 * len(set(np.floor(s / 0.002).astype(int)))        # occupied length: an occluder may split the rod in two
        reach = float(((P[m] - board[0]) @ board[1]).max()) if board is not None else None
        scored.append((reach if reach is not None else length, length, c, d, m))
    scored = [x for x in scored if x[1] >= MIN_ROD_LENGTH_M]
    if not scored:
        return {"available": False, "rejected": "no segment long enough", "candidates": len(cands)}
    _, length, c, d, m = max(scored, key=lambda x: x[0])
    if board is not None and np.degrees(np.arccos(min(1.0, abs(float(d @ board[1]))))) > MAX_ROD_ANGLE_FROM_SUPPORT_NORMAL_DEG:
        return {"available": False, "rejected": "the best segment lies along the support; the protruding rod is not visible", "candidates": len(cands)}
    a, dd, r, rms = cylinder_fit(P[m], c, d, cam, known_radius)
    s = (P[m] - a) @ dd
    ends = [a + dd * s.min(), a + dd * s.max()]
    if board is not None:                                                 # the free end is the one farther from the support
        ends.sort(key=lambda e: -((e - board[0]) @ board[1]))
    return {"available": True, "axis_point": a.tolist(), "axis_direction": dd.tolist(), "radius": r, "radius_source": "declared" if known_radius is not None else "estimated", "tip": ends[0].tolist(), "far_end": ends[1].tolist(),
            "segment_length": length, "rod_points": int(m.sum()), "hook_points": int(len(P)), "candidates": len(cands), "selected_by": "reach from the support plane" if board is not None else "length (support not visible)",
            "cylinder_residual_rms_mm": round(rms * 1e3, 4), "mm_per_px": round(footprint(float(np.median(depth[seg_hook & (depth > 0)])), K) * 1e3, 3)}


def estimate_camera(npz, ids, declared=None):
    """All estimates from one camera's frame. `declared` may hold dimensions the CALLER declares as known (reported as such)."""
    declared = declared or {}
    depth, seg, K, T = npz["depth"], npz["seg"], npz["K"], npz["camera_to_world"]
    wm, hm, bm = seg == ids[WRENCH], seg == ids[HOOK], seg == ids[BOARD]
    t0, out = time.perf_counter(), {"wrench_px": int(wm.sum()), "hook_px": int(hm.sum())}
    out["ring_M0"] = ring_m0(depth, wm, K, T) if wm.sum() else {"available": False, "rejected": "wrench not visible"}
    out["ring_M1"] = ring_m1(depth, wm, K, T) if wm.sum() else {"available": False, "rejected": "wrench not visible"}
    out["hook_M1"] = hook_m1(depth, hm, bm, K, T) if hm.sum() else {"available": False, "rejected": "hook not visible"}
    if "thickness" in declared and wm.sum():
        out["ring_M1_declared_thickness"] = ring_m1(depth, wm, K, T, known_thickness=declared["thickness"])
    if "hook_radius" in declared and hm.sum():
        out["hook_M1_declared_radius"] = hook_m1(depth, hm, bm, K, T, known_radius=declared["hook_radius"])
    out["runtime_s"] = round(time.perf_counter() - t0, 4)
    return out


def main(render_dir, out_path, declared=None):
    render_dir = Path(render_dir)
    meta = json.loads((render_dir / "meta.json").read_text())
    ids = {n: int(i) for i, n in meta["segmentation_names"].items()}
    out = {"inputs": "depth, seg, K, camera_to_world per camera; entity label names", "declared_dimensions": declared or {}, "scenes": {}}
    for scene in meta["scenes"]:
        out["scenes"][scene] = {cam: estimate_camera(np.load(render_dir / scene / f"{cam}.npz"), ids, declared) for cam in meta["cameras"]}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else None)
