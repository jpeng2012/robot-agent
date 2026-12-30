#!/usr/bin/env python3
"""PER003-A/B: truth-free validity checks for the shank estimate of per002_estimate.py (used UNCHANGED, as the frozen
baseline M1) and a deterministic rule that selects a camera per functional feature.

Everything here reads one camera's depth, masks and calibration and the estimator's own output. No ground-truth
feature, pose or error is read; no object dimension is used except in the functions' explicit known-dimension
arguments. An estimate that fails a check is returned as INVALID with its reasons, not as geometry.

Diagnostics (shank_diagnostics), by the question they answer:
  projected width        how many pixels the rod spans across (resolution on the feature)
  extent and count       rod points, axial length, share of the length that is occupied by points
  fit residual           cylinder residual in pixels
  cross-section          agreement of the fitted radius with the half-width actually seen; wobble of the rod's centre line
  direction conditioning foreshortening (rod seen end-on); angle to the support's normal
  endpoint topology      which end is attached: hook surface continuing around an end; distance of each end to the support
  occlusion              another object in front of the axis, in front of the tip, or the tip at the image border
  contamination          rod points far outside the fitted cylinder

Thresholds were selected on development set D1 only (docs/per003_development.md) and are frozen with the protocol."""
import numpy as np

import per002_estimate as E

BIN_M, END_ZONE_M, BEYOND_M, NEARER_M = 0.002, 0.012, 0.006, 0.003
# ---- validity thresholds, selected on development set D1 only (docs/per003_development.md). None = investigated, not adopted.
THRESHOLDS = {
    "min_width_px": 2.5,                       # projected width: fewer pixels across the rod than this is too coarse
    "min_rod_points": 25,                      # the estimator's own minimum, re-checked against the FINAL axis
    "min_occupied_fraction": 0.7,              # axial extent: share of the rod's length that has points
    "radius_over_halfwidth": (0.5, 1.4),       # cross-section (unknown dimension only): fitted radius against the half-width actually seen
    "min_sin_view": 0.4,                       # direction conditioning: the rod is not seen end-on
    "require_support_plane": True,             # endpoint topology needs the support to be observed
    "require_tip_farther_from_support": True,  # endpoint topology: the free end is the one farther from the support
    "max_far_gap_ratio": 0.4,                  # endpoint topology: the attached end reaches near the support (else the segment is a fragment)
    "forbid_tip_blocked": True,                # occlusion: another object or the image border just beyond the tip
    "max_occluded_fraction": 0.15,             # occlusion: another object in front of the axis
    "max_open_fraction": 0.1,                  # contamination: the axis passes over pixels where no rod is seen
    "max_outside_fraction": 0.1,               # contamination: rod points far outside the fitted cylinder
    "max_residual_px": None, "max_wobble_px": None, "min_attach_ratio": None, "min_cos_axis_support_normal": None, "halfwidth_over_declared_radius": None, "min_length_m": None,
}
RING_MIN_HOLE_PX = 0


def project(X, K, T):
    Xc = (np.atleast_2d(X) - T[:3, 3]) @ T[:3, :3]
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return K[0, 0] * Xc[:, 0] / z + K[0, 2], K[1, 1] * Xc[:, 1] / z + K[1, 2], z


def shank_diagnostics(depth, seg, hook_id, board_id, K, T, est, declared_radius=None):
    """Observable quantities about an available shank estimate `est` (output of per002_estimate.hook_m1)."""
    cam, tip, far = T[:3, 3], np.array(est["tip"]), np.array(est["far_end"])
    L = float(np.linalg.norm(tip - far))
    d = (tip - far) / L
    hm = seg == hook_id
    P, u, v = E.backproject(depth, K, T, hm)
    rel = P - far
    s = rel @ d
    perp = rel - np.outer(s, d)
    rd = np.linalg.norm(perp, axis=1)
    rod = (rd < E.ROD_BAND_M / 2) & (s > -BIN_M) & (s < L + BIN_M)
    fp = float(np.median(depth[v[rod], u[rod]])) / K[0, 0] if rod.any() else float("nan")       # metres per pixel on the rod
    mid = far + d * L / 2
    vdir = (mid - cam) / np.linalg.norm(mid - cam)
    sin_view = float(np.linalg.norm(np.cross(d, vdir)))
    r = float(declared_radius if declared_radius is not None else est["radius"])
    out = {"rod_points": int(rod.sum()), "length_m": L, "m_per_px": fp, "sin_view": sin_view, "radius_px": r / fp}
    nb = max(1, int(np.ceil(L / BIN_M)))
    b = np.clip(np.floor(s[rod] / BIN_M).astype(int), 0, nb - 1)
    counts = np.bincount(b, minlength=nb)
    out["occupied_fraction"] = float((counts > 0).mean())
    width_px = counts[counts > 0] / max(BIN_M * sin_view / fp, 1e-9)                              # pixels across the rod, per axial bin
    out["width_px"] = float(np.median(width_px)) if len(width_px) else 0.0
    half_width_m = out["width_px"] * fp / 2
    out["radius_over_halfwidth"] = r / half_width_m if half_width_m > 0 else float("inf")
    out["residual_px"] = est["cylinder_residual_rms_mm"] * 1e-3 / fp
    w = np.cross(d, vdir)
    w /= max(np.linalg.norm(w), 1e-12)
    side = perp[rod] @ w                                                                          # sideways offset of rod points, in the image plane
    offs = np.array([side[b == i].mean() for i in range(nb) if counts[i] >= 3])
    out["wobble_px"] = float(offs.std() / fp) if len(offs) >= 3 else float("nan")
    out["outside_fraction"] = float((rd[rod] > 1.5 * r).mean()) if rod.any() else 1.0
    # endpoint topology 1: the attached end has hook surface continuing around it; the free end does not
    off = ~rod
    near_tip, near_far = int((off & (np.linalg.norm(P - tip, axis=1) < END_ZONE_M)).sum()), int((off & (np.linalg.norm(P - far, axis=1) < END_ZONE_M)).sum())
    out.update(hook_points_around_tip=near_tip, hook_points_around_far_end=near_far, attach_ratio=(near_far + 1) / (near_tip + 1))
    # endpoint topology 2: distance of each end to the support plane, without assuming which side the camera is on
    bm = seg == board_id
    B = E.backproject(depth, K, T, bm)[0]
    out["board_points"] = int(len(B))
    if len(B) >= 200:
        rng = np.random.default_rng(E.RNG_SEED)
        pl = E.ransac_plane(B[rng.choice(len(B), min(len(B), 4000), replace=False)], 0.002, rng)
        if pl is not None:
            pc, n = pl[0], pl[1]
            dt, df, dc = float((tip - pc) @ n), float((far - pc) @ n), float((cam - pc) @ n)
            out.update(tip_to_support_m=abs(dt), far_end_to_support_m=abs(df), tip_farther_from_support=bool(abs(dt) > abs(df)), camera_on_rod_side_of_support=bool(dc * (dt if abs(dt) > abs(df) else df) > 0),
                       cos_axis_support_normal=float(abs(d @ n)), support_plane_inlier_share=float(pl[2].mean()))
            out["far_gap_ratio"] = abs(df) / max(abs(dt), 1e-9)
    # occlusion: walk along the axis in the image
    H, Wd = depth.shape

    def classify(svals):
        X = far[None, :] + np.outer(svals, d)
        uu, vv, z = project(X, K, T)
        res = []
        for a, c, zz in zip(uu, vv, z):
            if not (np.isfinite(a) and np.isfinite(c)) or zz <= 0 or not (0 <= round(a) < Wd and 0 <= round(c) < H):
                res.append("outside")
                continue
            i, j = int(round(c)), int(round(a))
            res.append("hook" if seg[i, j] == hook_id else "occluder" if (depth[i, j] > 0 and depth[i, j] < zz - NEARER_M) else "open")
        return res
    along = classify(np.arange(0.0, L + 1e-9, 0.001))
    out["occluded_fraction"] = along.count("occluder") / len(along)
    out["open_fraction"] = along.count("open") / len(along)
    beyond_tip, beyond_far = classify(L + np.arange(0.001, BEYOND_M + 1e-9, 0.001)), classify(-np.arange(0.001, BEYOND_M + 1e-9, 0.001))
    first = next((x for x in beyond_tip if x != "hook"), "hook")       # what the rod's end runs into: free space ("open"), or something that may hide its continuation
    out.update(tip_blocked=bool(first in ("occluder", "outside")), occluder_near_tip=bool("occluder" in beyond_tip or "outside" in beyond_tip), far_end_blocked=bool("occluder" in beyond_far or "outside" in beyond_far),
               hook_continues_beyond_tip=bool("hook" in beyond_tip))
    if declared_radius is not None:
        out["halfwidth_over_declared_radius"] = half_width_m / declared_radius
    return {k: (round(x, 6) if isinstance(x, float) else x) for k, x in out.items()}


def shank_validity(diag, known_dimension, th=None):
    """(valid, reasons). Uses observable diagnostics only. `known_dimension` selects the checks that need a declared radius."""
    th, why = th or THRESHOLDS, []

    def low(key, name):
        if th[key] is not None and not (diag.get(name, float("nan")) >= th[key]):
            why.append(f"{name} below {th[key]}")

    def high(key, name):
        if th[key] is not None and not (diag.get(name, float("nan")) <= th[key]):
            why.append(f"{name} above {th[key]}")
    low("min_width_px", "width_px")
    low("min_rod_points", "rod_points")
    low("min_length_m", "length_m")
    low("min_occupied_fraction", "occupied_fraction")
    high("max_residual_px", "residual_px")
    high("max_wobble_px", "wobble_px")
    low("min_sin_view", "sin_view")
    low("min_attach_ratio", "attach_ratio")
    high("max_occluded_fraction", "occluded_fraction")
    high("max_open_fraction", "open_fraction")
    high("max_outside_fraction", "outside_fraction")
    if "tip_farther_from_support" not in diag:
        if th["require_support_plane"]:
            why.append("the support plane is not observed")
    else:
        low("min_cos_axis_support_normal", "cos_axis_support_normal")
        high("max_far_gap_ratio", "far_gap_ratio")
        if th["require_tip_farther_from_support"] and not diag["tip_farther_from_support"]:
            why.append("the tip is nearer to the support than the other end")
    if th["forbid_tip_blocked"] and diag.get("tip_blocked"):
        why.append("the tip is hidden by another object or the image border")
    key = "halfwidth_over_declared_radius" if known_dimension else "radius_over_halfwidth"
    if th[key] is not None and not (th[key][0] <= diag.get(key, float("nan")) <= th[key][1]):
        why.append(f"{key} outside {list(th[key])}")
    return (not why), why


def checked_shank(depth, seg, hook_id, board_id, K, T, declared_radius=None, th=None):
    """The frozen estimator, then the checks. Returns the estimate with `valid`, `invalid_because` and `diagnostics`."""
    est = E.hook_m1(depth, seg == hook_id, seg == board_id, K, T, known_radius=declared_radius)
    if not est["available"]:
        return {**est, "valid": False, "invalid_because": [est["rejected"]]}
    diag = shank_diagnostics(depth, seg, hook_id, board_id, K, T, est, declared_radius)
    ok, why = shank_validity(diag, declared_radius is not None, th)
    return {**est, "valid": ok, "invalid_because": why, "diagnostics": diag}


# ---- selection: cheap observables first, the expensive estimator only on the cameras ranked best
def cheap_view(depth, seg, obj_id, K):
    """What can be known about a feature's view without fitting anything: pixels and sampling on the object."""
    m = (seg == obj_id) & (depth > 0)
    px = int(m.sum())
    return {"px": px, "m_per_px": float(np.median(depth[m])) / K[0, 0] if px else None}


def ring_cheap_view(depth, seg, wrench_id, K):
    out = cheap_view(depth, seg, wrench_id, K)
    hole = E.hole_of(seg == wrench_id) if out["px"] else None
    out["hole_px"] = int(hole.sum()) if hole is not None else 0
    return out


def rank(views, key="m_per_px", require=lambda v: v["px"] > 0):
    """Camera names, finest sampling first; ties by name. `views`: camera -> cheap view."""
    return [c for _, c in sorted((v[key], c) for c, v in views.items() if require(v) and v[key] is not None)]


def select_unit(cams, wrench, hook, condition, checked=True):
    """One ring estimate and one shank estimate for a (scene, wrench), each from its own camera.
    `cams`: camera -> the frame record of per003_estimate.py (cheap views and estimates). The estimates are looked up
    in rank order, which stands for calling the expensive estimator on one camera at a time until one is usable; the
    number of look-ups is the number of expensive calls. Nothing but observable quantities is used.
      ring   cameras in which the mask encloses a hole, finest sampling first; the first available estimate
      shank  cameras that see the hook, finest sampling first; the first VALID estimate (the first available one when checked=False)"""
    ring_order = rank({c: f["rings"][wrench]["cheap"] for c, f in cams.items()}, require=lambda v: v["hole_px"] > RING_MIN_HOLE_PX)
    hook_order = rank({c: f["hooks"][hook]["cheap"] for c, f in cams.items()})
    out = {"ring_camera": None, "hook_camera": None, "ring_calls": 0, "hook_calls": 0, "ring_candidates": len(ring_order), "hook_candidates": len(hook_order)}
    for c in ring_order:
        out["ring_calls"] += 1
        if cams[c]["rings"][wrench][condition]["available"]:
            out["ring_camera"] = c
            break
    for c in hook_order:
        out["hook_calls"] += 1
        e = cams[c]["hooks"][hook][condition]
        if e["available"] and (e["valid"] or not checked):
            out["hook_camera"] = c
            break
    return out
