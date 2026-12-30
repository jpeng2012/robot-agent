"""OS3 geometric door-state estimator (PREPARED 2026-12-15, turn 134; tested on synthetic images only; parameters not calibrated).

Free-edge position through a one-degree-of-freedom hinge model. Classical OpenCV and numpy; no learned model.

DEPLOYABLE INPUTS ONLY: the reference frame of the head camera at the start of the episode (door closed), the query frame, the
camera's K (3x3) and E (3x4, world -> camera, OpenCV), robot masks of both frames (frozen OS1 robot_mask: the robot's own joint
state and kinematics), the declared category priors PRIORS, and the parameters P (calibrated on calibration scenes only).
NEVER: the object's pose, its joint state, its URDF or any simulator geometry.

How it works:
  1. Reference (start frame): the oven box by the frozen OS1 rule; the front's bottom edge as a line fitted to the box's lowest
     rows; the hinge column = the box's left edge (prior: hinge on the left); the free-edge column = the strongest vertical edge
     in a band of the box width (P["band"]); the free-edge segment = from its bottom corner up P["seg"] box heights.
  2. Up to scale: hinge corner H at depth 1 on its ray; the free-edge bottom corner F on its ray at the same world height
     (prior: vertical hinge axis, so the bottom edge is horizontal; world up comes from E); the segment top on the vertical
     line through F. A projection does not change when the scene is scaled about the camera centre, so no metric size is needed.
  3. For each angle th, rotate F about the hinge axis (sign: the one that brings the free edge toward the camera, prior: the
     door opens outward) and project the segment. Score = mean new-edge evidence (query edges where the reference had none,
     robot excluded) along the projected segment.
  4. Decision: occluded / not_found / uncertain abstentions (PROTOCOL.md §5), else closed when the best score is below
     P["tau"], otherwise the best angle and its class."""
import sys
from pathlib import Path

import cv2
import numpy as np

OS1_DIR = Path(__file__).resolve().parent.parent / "os1"
sys.path.insert(0, str(OS1_DIR))
import estimator as OS1  # noqa: E402  the frozen OS1 file, imported unchanged (oven_region, edges, robot_mask)

OS1.load_params(OS1_DIR / "params.json")

PRIORS = {"axis": "vertical (world z, from the camera calibration)", "hinge_side": "left in the image", "opens": "outward, toward the camera",
          "range_rad": [0.0, 1.57], "closed_at_start": True}
BOUNDS = (0.10, 0.93)                      # class boundaries of OS1 (os1_common.label): closed < 0.10 <= partially open < 0.93 <= open enough
THETAS = np.round(np.arange(0.02, 1.5601, 0.01), 2)
FIXED = {"clear_min": 0.95, "dilate_px": 15, "edge_min": 60.0, "n_points": 12, "valid_min": 0.5, "sep": 0.15}
SEARCH = {"tau": [0.15, 0.2, 0.25, 0.3, 0.4], "rho": [0.8, 0.9, 1.01], "margin": [0.0, 0.02, 0.04],
          "band": [[0.45, 0.85], [0.5, 0.8], [0.55, 0.9]], "seg": [0.4, 0.6]}


def label(angle):
    return "closed" if angle < BOUNDS[0] else ("partially_open" if angle < BOUNDS[1] else "open_enough")


def _rot(k, a):
    k = k / np.linalg.norm(k)
    S = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * S + (1 - np.cos(a)) * S @ S


def _ray(K, u, v):
    return np.linalg.solve(K, np.array([u, v, 1.0]))


def region(box, shape):
    """The oven box plus the OS1 zone in front of it (1.6 box heights deep, 0.3 widths to each side)."""
    x, y, w, h = box
    m = np.zeros(shape, bool)
    m[y:y + h, x:x + w] = True
    y0, y1 = y + h, min(shape[0], int(y + h + OS1.P["zone_depth"] * h))
    m[y0:y1, max(0, int(x - OS1.P["zone_side"] * w)):min(shape[1], int(x + w + OS1.P["zone_side"] * w))] = True
    return m


def reference(img0, K, E, rob0, p):
    """Door geometry up to scale from the start frame, or None (not_found)."""
    ov = OS1.oven_region(img0, rob0)
    if ov is None:
        return None
    x, y, w, h = ov["box"]
    cols = np.arange(x + max(1, int(0.05 * w)), x + int(0.95 * w))
    bot = np.array([np.max(np.where(ov["mask"][:, c])[0]) if ov["mask"][:, c].any() else -1 for c in cols], float)
    ok = bot >= 0
    if ok.sum() < 5:
        return None
    a, b = np.polyfit(cols[ok], bot[ok], 1)
    keep = ok & (np.abs(bot - (a * cols + b)) <= 2)                # one refit without outlying columns (e.g. feet, shadows)
    if keep.sum() < 5:
        return None
    a, b = np.polyfit(cols[keep], bot[keep], 1)
    seg_px = max(3, int(round(p["seg"] * h)))
    up = E[:, :3] @ np.array([0.0, 0.0, 1.0])
    uh = int(cols[keep][0])                                        # hinge: the front's bottom-left corner (prior: hinge on the left)
    H = _ray(K, uh, a * uh + b)                                    # depth 1: the scale is free

    def on_floor(u):                                               # the bottom-edge point of column u, at H's height and scale
        d = _ray(K, u, a * u + b)
        return d * (H @ up) / (d @ up) if abs(d @ up) > 1e-6 else None

    def height(F):                                                 # t with the top of the vertical segment seg_px above F in the image
        v = (K[1] @ F) / (K[2] @ F) - seg_px
        den = K[1] @ up - v * (K[2] @ up)
        return (v * (K[2] @ F) - K[1] @ F) / den if abs(den) > 1e-9 else -1.0

    def vertical(F, t, n):
        X = np.stack([F + l * t * up for l in np.linspace(0, 1, n)])
        u = (K @ X.T).T
        return np.round(u[:, :2] / u[:, 2:3]).astype(int)

    e = OS1.edges(img0)
    gx = np.abs(cv2.Sobel(cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F, 1, 0))
    lo, hi = x + int(p["band"][0] * w), x + int(p["band"][1] * w)
    best = (-1.0, None)
    for c in range(lo, hi):                                        # free edge: the strongest projected vertical edge in the band
        F = on_floor(c)
        if F is None:
            continue
        uv = vertical(F, height(F), 8)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < gx.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < gx.shape[0])
        val = float(gx[uv[ok, 1], uv[ok, 0]].mean()) if ok.all() else -1.0
        if val > best[0]:
            best = (val, c)
    if best[1] is None:
        return None
    uf = best[1]
    F = on_floor(uf)
    t = height(F)
    if t <= 0:
        return None
    toward = [np.linalg.norm(H + _rot(up, s * 0.1) @ (F - H)) for s in (1, -1)]
    s = 1 if toward[0] < toward[1] else -1                          # the sign that brings the free edge toward the camera
    return {"H": H, "F": F, "up": up, "t": float(t), "s": s, "box": (x, y, w, h), "hinge_col": uh, "free_col": int(uf), "bottom_line": (float(a), float(b)), "edges0": e}


def project(ref, K, th, n):
    """Pixels (n x 2) of the free-edge segment with the door at angle th."""
    P0 = ref["H"] + _rot(ref["up"], ref["s"] * th) @ (ref["F"] - ref["H"])
    X = np.stack([P0 + l * ref["t"] * ref["up"] for l in np.linspace(0, 1, n)])
    u = (K @ X.T).T
    return u[:, :2] / u[:, 2:3]


def scores(ref, img, K, rob, p):
    shape = img.shape[:2]
    robd = cv2.dilate(rob.astype(np.uint8), np.ones((p["dilate_px"], p["dilate_px"]), np.uint8)).astype(bool)
    e0 = cv2.dilate(ref["edges0"], np.ones((5, 5), np.uint8))
    new = ((OS1.edges(img) > p["edge_min"]) & (e0 < p["edge_min"]) & ~robd).astype(np.float32)   # the OS1 rule: an edge where the reference had none
    new = cv2.dilate(new, np.ones((3, 3), np.uint8))
    out = []
    for th in THETAS:
        uv = np.round(project(ref, K, th, p["n_points"])).astype(int)
        ins = (uv[:, 0] >= 0) & (uv[:, 0] < shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0])
        valid = ins.copy()
        valid[ins] = ~robd[uv[ins, 1], uv[ins, 0]]
        out.append(float(new[uv[valid, 1], uv[valid, 0]].mean()) if valid.mean() >= p["valid_min"] else np.nan)
    return np.array(out)


def evidence(img0, img, K, E, rob0, rob, p):
    """Everything that depends on the images: (reason or None, evidence dict, scores per THETAS or None). Uses p["band"], p["seg"]."""
    p = {**FIXED, **p}
    ref = reference(img0, K, E, rob0, p)
    if ref is None:
        return "not_found", {}, None
    reg = region(ref["box"], img.shape[:2])
    robd = cv2.dilate(rob.astype(np.uint8), np.ones((p["dilate_px"], p["dilate_px"]), np.uint8)).astype(bool)
    clear = float(1 - (reg & robd).sum() / max(1, reg.sum()))
    ev = {"door_clear": round(clear, 3), "box": list(ref["box"]), "hinge_col": ref["hinge_col"], "free_col": ref["free_col"]}
    if clear < p["clear_min"]:
        return "occluded", ev, None
    return None, ev, scores(ref, img, K, rob, p)


def decide(reason, ev, s, p):
    """The compose-style result from the evidence. Uses p["tau"], p["rho"], p["margin"]."""
    p = {**FIXED, **p}
    if reason is not None:
        return {"value": None, "reliability": "no_answer", "reason": reason, "evidence": ev}
    if np.all(np.isnan(s)):
        return {"value": None, "reliability": "no_answer", "reason": "uncertain", "evidence": {**ev, "why": "segment not visible"}}
    i = int(np.nanargmax(s))
    best, th = float(s[i]), float(THETAS[i])
    far = np.abs(THETAS - th) >= p["sep"]
    second = float(np.nanmax(s[far])) if np.any(far & ~np.isnan(s)) else 0.0
    ev = {**ev, "best_score": round(best, 4), "best_theta": th, "second_score": round(second, 4)}
    if best < p["tau"]:
        th = 0.0
    elif second >= p["rho"] * best:
        return {"value": None, "reliability": "no_answer", "reason": "uncertain", "evidence": {**ev, "why": "two separated peaks"}}
    if any(abs(th - b) < p["margin"] for b in BOUNDS):
        return {"value": None, "reliability": "no_answer", "reason": "uncertain", "evidence": {**ev, "why": "near a class boundary"}}
    return {"value": {"state": "microwave_door", "quantity": label(th), "angle_rad": th, "relative_to": "episode start"}, "reliability": "use", "reason": "", "evidence": ev}


def estimate(img0, img, K, E, rob0, rob, p):
    """The compose-style result: value, reliability (use / no_answer), reason, evidence."""
    return decide(*evidence(img0, img, K, E, rob0, rob, p), p)
