#!/usr/bin/env python3
"""PER003-R: truth-free validity checks for the ring estimate of per002_estimate.py (used UNCHANGED, the baseline M1).

Everything here reads one camera's depth, masks and calibration and the estimator's own output. No ground-truth
feature, pose or error is read; an object dimension is used only through the explicit known-thickness argument.
An estimate that fails a check is returned as INVALID with its reasons. In the unknown-dimension condition a ring whose
thickness cannot be observed is NOT given a centre: the estimator's fallback of zero thickness is reported as
`thickness not observable`, and only the face-plane quantities (centre on the face, normal, inner radius) are offered,
marked as such.

Diagnostics (ring_diagnostics), by the question they answer:
  inner-wall visibility      wall points, wall width in pixels, visible wall depth
  projected resolution       hole diameter in pixels
  hole topology              number of enclosed regions, share of the largest, arc of the boundary that is covered
  plane and boundary fit     circle residual in pixels; ordinary against inscribed radius; hole area against the fitted circle;
                             where the hole's centroid falls inside the fitted circle
  thickness identifiability  visible wall depth against the geometric limit of what the opening lets the camera see
  conditioning and stability viewing angle; change of the estimate when the estimator's random seed changes

Thresholds are selected on development sets RA1 and RB1 only (docs/per003r_development.md)."""
import numpy as np
from scipy import ndimage

import per002_estimate as E

STABILITY_SEED = 1
# ---- validity thresholds, selected on development sets RA1 and RB1 only (docs/per003r_development.md). None = investigated, not adopted.
THRESHOLDS = {
    "hole_area_ratio": (0.1, 1.3),             # boundary consistency: pixels of the enclosed region against the fitted opening
    "max_centroid_offset_ratio": 0.9,          # boundary consistency: the region's centroid falls inside the fitted opening
    "min_largest_hole_share": 0.9,             # hole topology: one dominant enclosed region
    "require_stable_rerun": True,              # stability: the estimator returns an estimate again with another random seed ...
    "max_stability_deg": 1.5,                  # ... with nearly the same normal ...
    "max_stability_mm": 0.5,                   # ... and nearly the same centre
    "min_wall_width_px": 0.5,                  # thickness identifiability (unknown dimension only): the inner wall spans at least this many pixels
    "min_hole_diameter_px": None, "min_arc_deg": None, "max_residual_px": None, "radius_ratio": None, "min_cos_view": None, "min_wall_points": None, "max_wall_to_limit": None,
}


def ring_diagnostics(depth, seg, wrench_id, K, T, est, known_thickness=None):
    """Observable quantities about an available ring estimate `est` (output of per002_estimate.ring_m1)."""
    wm = seg == wrench_id
    fp = est["mm_per_px"] * 1e-3
    r, n, cf, cam = est["inner_r"], np.array(est["normal"]), np.array(est["center_on_face"]), T[:3, 3]
    v = (cf - cam) / np.linalg.norm(cf - cam)
    cos_view = float(abs(n @ v))
    sin_view = float(np.sqrt(max(0.0, 1 - cos_view ** 2)))
    out = {"m_per_px": fp, "hole_diameter_px": 2 * r / fp, "cos_view": cos_view, "arc_deg": float(est["arc_coverage_deg"]), "residual_px": est["circle_residual_rms_mm"] * 1e-3 / fp,
           "radius_ratio": est["ordinary_circle_radius_mm"] * 1e-3 / r, "rim_inliers": int(est["rim_inliers"]), "wall_points": int(est["wall_inliers"]), "face_points": int(est["face_points"]), "visible_wall_m": float(est["visible_wall_depth"])}
    # hole topology
    lab, k = ndimage.label(ndimage.binary_fill_holes(wm) & ~wm)
    sizes = np.sort(ndimage.sum(np.ones_like(lab), lab, range(1, k + 1)))[::-1] if k else np.zeros(0)
    out.update(enclosed_regions=int(k), largest_hole_share=float(sizes[0] / sizes.sum()) if k else 0.0, hole_px=int(est["hole_px"]))
    # boundary consistency: the hole's pixel area against the fitted opening, and where the hole's centroid falls in it
    out["hole_area_ratio"] = est["hole_px"] / max(np.pi * r * r * cos_view / (fp * fp), 1e-9)
    hole = E.hole_of(wm)
    hv, hu = np.nonzero(hole)
    d = E.rays(np.array([hu.mean()]), np.array([hv.mean()]), K)[0] @ T[:3, :3].T
    s = ((cf - cam) @ n) / (d @ n)
    out["centroid_offset_ratio"] = float(np.linalg.norm(cam + d * s - cf) / r)
    # inner wall and thickness identifiability
    arc_px = max((est["arc_coverage_deg"] / 360.0) * 2 * np.pi * r / fp, 1e-9)
    out["wall_width_px"] = est["wall_inliers"] / arc_px
    limit = 2 * r * cos_view / max(sin_view, 1e-6)                        # how deep into the opening this view can see at all
    out.update(wall_limit_m=float(min(limit, 1.0)), wall_to_limit=float(est["visible_wall_depth"] / limit) if limit > 0 else float("inf"))
    # stability: the same estimator with another random seed
    wmask = wm
    again = E.ring_m1(depth, wmask, K, T, known_thickness=known_thickness, rng=np.random.default_rng(STABILITY_SEED))
    out["stable_rerun_available"] = bool(again["available"])
    if again["available"]:
        out["stability_mm"] = float(np.linalg.norm(np.array(again["center"]) - np.array(est["center"])) * 1e3)
        out["stability_face_mm"] = float(np.linalg.norm(np.array(again["center_on_face"]) - cf) * 1e3)
        out["stability_deg"] = float(np.degrees(np.arccos(min(1.0, abs(float(np.array(again["normal"]) @ n))))))
    return {k_: (round(x, 6) if isinstance(x, float) else x) for k_, x in out.items()}


def ring_validity(diag, known_dimension, th=None):
    """(valid, reasons, thickness_observable). Observable diagnostics only."""
    th, why = th or THRESHOLDS, []

    def low(key, name):
        if th[key] is not None and not (diag.get(name, float("nan")) >= th[key]):
            why.append(f"{name} below {th[key]}")

    def high(key, name):
        if th[key] is not None and not (diag.get(name, float("nan")) <= th[key]):
            why.append(f"{name} above {th[key]}")

    def within(key, name):
        if th[key] is not None and not (th[key][0] <= diag.get(name, float("nan")) <= th[key][1]):
            why.append(f"{name} outside {list(th[key])}")
    low("min_hole_diameter_px", "hole_diameter_px")
    low("min_arc_deg", "arc_deg")
    high("max_residual_px", "residual_px")
    within("radius_ratio", "radius_ratio")
    within("hole_area_ratio", "hole_area_ratio")
    high("max_centroid_offset_ratio", "centroid_offset_ratio")
    low("min_largest_hole_share", "largest_hole_share")
    low("min_cos_view", "cos_view")
    if th["require_stable_rerun"] and not diag.get("stable_rerun_available"):
        why.append("no estimate with another random seed")
    high("max_stability_deg", "stability_deg") if diag.get("stable_rerun_available") else None
    high("max_stability_mm", "stability_face_mm" if not known_dimension else "stability_mm") if diag.get("stable_rerun_available") else None
    thick = True
    if not known_dimension:                                               # the thickness must be seen: enough wall, and its far edge inside what the opening shows
        t_why = []
        if th["min_wall_points"] is not None and not diag["wall_points"] >= th["min_wall_points"]:
            t_why.append(f"wall_points below {th['min_wall_points']}")
        if th["min_wall_width_px"] is not None and not diag["wall_width_px"] >= th["min_wall_width_px"]:
            t_why.append(f"wall_width_px below {th['min_wall_width_px']}")
        if th["max_wall_to_limit"] is not None and not diag["wall_to_limit"] <= th["max_wall_to_limit"]:
            t_why.append(f"wall_to_limit above {th['max_wall_to_limit']}")
        if diag["visible_wall_m"] <= 0.0 and (th["min_wall_points"] is not None or th["min_wall_width_px"] is not None):
            t_why.append("no inner wall is visible")
        if t_why:
            thick = False
            why.append("thickness not observable: " + "; ".join(t_why))
    return (not why), why, thick


def checked_ring(depth, seg, wrench_id, K, T, known_thickness=None, th=None):
    """The frozen estimator, then the checks. `valid` refers to the ring CENTRE. When only the thickness is unobservable,
    `face_only` is True: centre on the face, normal and inner radius passed every other check, and no centre is offered."""
    est = E.ring_m1(depth, seg == wrench_id, K, T, known_thickness=known_thickness)
    if not est["available"]:
        return {**est, "valid": False, "invalid_because": [est["rejected"]], "face_only": False}
    diag = ring_diagnostics(depth, seg, wrench_id, K, T, est, known_thickness)
    ok, why, thick = ring_validity(diag, known_thickness is not None, th)
    face_only = bool((not ok) and (not thick) and all(w.startswith("thickness not observable") for w in why))
    return {**est, "valid": ok, "invalid_because": why, "face_only": face_only, "thickness_observable": thick, "diagnostics": diag}
