"""OS4 localization feasibility (turn 136, CPU only): candidate localizers of the microwave front in the start frame, and a
reference builder that feeds given pixel geometry into the frozen OS3 hinge model unchanged.

DEPLOYABLE INPUTS ONLY for the localizers: the start frame and the camera K, E. No object pose, joint state or simulator
geometry. The annotations (annotations.json) are diagnostic references and are never passed to a localizer.

Localizers (each returns {"hinge": (x, y), "free": (x, y), "front_h": px, "line": (a, b)} or None):
  os3          the frozen OS3 reference() (darkness mask bottom rows), for comparison
  lowest_long  naive rule: the lowest long horizontal segment under the object (shows the shadow trap)
  structural   the front's left silhouette is a near-vertical segment with the bright background outside; its lower end is
               the hinge corner (the silhouette stops where the front stops; the shadow below is inset and does not continue
               it). Collinear horizontal fragments within 4 px of that corner and between the two silhouettes give the
               bottom line's slope (length-weighted median of their slopes); the line passes through the corner. The
               free edge is the frozen OS3 band rule (strongest projected vertical edge in [0.45, 0.85] of the silhouette
               width) on the corrected line. free_edge_segment is an alternative free-edge rule, measured for localization only.
  Segments come from either OpenCV's LSD (createLineSegmentDetector) or Canny + probabilistic Hough (HoughLinesP)."""
import sys
from pathlib import Path

import cv2
import numpy as np

OS3_DIR = Path(__file__).resolve().parent.parent / "os3"
sys.path.insert(0, str(OS3_DIR))
import os3_geo as G  # noqa: E402  the frozen OS3 estimator, imported unchanged

SEG = 0.4                       # frozen OS3 seg (params_os3.json)
BAND = (0.45, 0.85)             # frozen OS3 band
CONTRAST = 20                   # grey levels: background outside a silhouette is brighter than the object inside


def segments(gray, kind):
    if kind == "lsd":
        s = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
        return np.zeros((0, 4)) if s is None else s.reshape(-1, 4).astype(float)
    e = cv2.Canny(gray, 30, 90)
    s = cv2.HoughLinesP(e, 1, np.pi / 180, 12, minLineLength=8, maxLineGap=2)
    return np.zeros((0, 4)) if s is None else s.reshape(-1, 4).astype(float)


def _side_contrast(g, x1, y1, x2, y2, d=3):
    """Mean intensity d px left minus d px right of a segment."""
    n = max(2, int(np.hypot(x2 - x1, y2 - y1)))
    xs, ys = np.linspace(x1, x2, n), np.linspace(y1, y2, n)
    yi = np.clip(np.round(ys).astype(int), 0, g.shape[0] - 1)
    lft = g[yi, np.clip(np.round(xs - d).astype(int), 0, g.shape[1] - 1)]
    rgt = g[yi, np.clip(np.round(xs + d).astype(int), 0, g.shape[1] - 1)]
    return float(lft.mean() - rgt.mean())


def _down(s):
    x1, y1, x2, y2 = s
    return (x1, y1, x2, y2) if y1 <= y2 else (x2, y2, x1, y1)


def silhouettes(g, segs):
    """Left and right silhouette segments (upper end first), or None. A left silhouette has the brighter side outside on
    the left, a right one on the right. Of the pairs at least 40 px apart that overlap vertically by half the shorter one
    and are at least 0.6 times as wide as the widest pair (this drops handle and frame edges), the lowest pair is the front
    (the top face, when its edges are found, lies above it)."""
    vert = [_down(s) for s in segs if abs(s[3] - s[1]) >= 15 and abs(s[2] - s[0]) <= 0.4 * abs(s[3] - s[1])]
    L = [s for s in vert if _side_contrast(g, *s) >= CONTRAST]
    R = [s for s in vert if -_side_contrast(g, *s) >= CONTRAST]
    pairs = []
    for l in L:
        for r in R:
            ov = min(l[3], r[3]) - max(l[1], r[1])
            sep = (r[0] + r[2]) / 2 - (l[0] + l[2]) / 2
            if sep >= 40 and ov >= 0.5 * min(l[3] - l[1], r[3] - r[1]):
                pairs.append((sep, l, r))
    if not pairs:
        return None
    wide = max(p[0] for p in pairs)
    _, l, r = max((p for p in pairs if p[0] >= 0.6 * wide), key=lambda p: (p[1][3], p[0]))
    return l, r


def _at_y(s, y):
    x1, y1, x2, y2 = s
    return x1 + (x2 - x1) * (y - y1) / (y2 - y1)


def structural(img, K, E, kind):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    segs = segments(g, kind)
    sil = silhouettes(g.astype(float), segs)
    if sil is None:
        return None
    ls, rs = sil
    yc = ls[3]
    xl, xr = _at_y(ls, yc), _at_y(rs, min(yc, rs[3]))
    hor = [s for s in segs if abs(s[3] - s[1]) <= 0.1 * abs(s[2] - s[0]) and abs(s[2] - s[0]) >= 8
           and abs((s[1] + s[3]) / 2 - yc) <= 4 and min(s[0], s[2]) >= xl - 2 and max(s[0], s[2]) <= xr + 2]
    a = 0.0
    if hor:                                                      # slope: length-weighted median of the fragments' slopes; row: the corner
        sl = np.array([(s[3] - s[1]) / (s[2] - s[0]) for s in hor])
        w = np.array([np.hypot(s[2] - s[0], s[3] - s[1]) for s in hor])
        o = np.argsort(sl)
        a = float(sl[o][np.searchsorted(np.cumsum(w[o]), 0.5 * w.sum())])
    b = float(yc - a * xl)
    # hinge: the left silhouette line meets the bottom line
    x1, y1, x2, y2 = ls
    m = (x2 - x1) / (y2 - y1)                                    # x = x1 + m (y - y1);  y = a x + b
    yh = (a * (x1 - m * y1) + b) / (1 - a * m)
    hinge = (x1 + m * (yh - y1), yh)
    front_h = max(8.0, yh - ls[1])
    free = free_edge(img, K, E, hinge, (a, b), (xl, xr), front_h)
    if free is None:
        return None
    return {"hinge": hinge, "free": free, "front_h": front_h, "line": (float(a), float(b)), "sil": (tuple(map(float, ls)), tuple(map(float, rs))), "n_frag": len(hor)}


def free_edge(img, K, E, hinge, line, xrange, front_h):
    """The frozen OS3 band rule on a given bottom line: the strongest projected vertical edge in BAND of the width."""
    a, b = line
    gx = np.abs(cv2.Sobel(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F, 1, 0))
    w = xrange[1] - xrange[0]
    best = (-1.0, None)
    for c in range(int(xrange[0] + BAND[0] * w), int(xrange[0] + BAND[1] * w)):
        ref = build(K, E, hinge, (c, a * c + b), front_h)
        if ref is None:
            continue
        uv = np.round(G.project(ref, K, 0.0, 8)).astype(int)
        if not ((uv[:, 0] >= 0) & (uv[:, 0] < gx.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < gx.shape[0])).all():
            continue
        v = float(gx[uv[:, 1], uv[:, 0]].mean())
        if v > best[0]:
            best = (v, (float(c), float(a * c + b)))
    return best[1]


def free_edge_segment(img, geo, kind="lsd"):
    """Alternative free-edge rule (localization only): the rightmost near-vertical segment at least 0.4 front heights long
    whose lower end lies in BAND of the silhouette width and within 0.6 front heights above the bottom line; None if absent."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    (ls, rs), (a, b), fh = geo["sil"], geo["line"], geo["front_h"]
    yb = geo["hinge"][1]
    xl, xr = _at_y(ls, yb), _at_y(rs, min(yb, rs[3]))
    w = xr - xl
    c = [_down(q) for q in segments(g, kind) if abs(q[3] - q[1]) >= 0.4 * fh and abs(q[2] - q[0]) <= 0.2 * abs(q[3] - q[1])]
    c = [q for q in c if xl + BAND[0] * w <= q[2] <= xl + BAND[1] * w and 0 <= (a * q[2] + b) - q[3] <= 0.6 * fh]
    if not c:
        return None
    q = max(c, key=lambda q: q[2])
    x = q[0] + (q[2] - q[0]) * ((a * q[2] + b) - q[1]) / (q[3] - q[1])   # extended down to the bottom line
    return (float(x), float(a * x + b))


def lowest_long(img, K, E, kind="lsd", min_len=30):
    """Naive: the lowest horizontal segment of at least min_len px under the object's silhouettes; hinge and free as structural."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    segs = segments(g, kind)
    sil = silhouettes(g.astype(float), segs)
    if sil is None:
        return None
    ls, rs = sil
    xl, xr = min(ls[0], ls[2]), max(rs[0], rs[2])
    hor = [s for s in segs if abs(s[3] - s[1]) <= 0.1 * abs(s[2] - s[0]) and abs(s[2] - s[0]) >= min_len
           and min(s[0], s[2]) >= xl - 5 and max(s[0], s[2]) <= xr + 5 and (s[1] + s[3]) / 2 > ls[1] + 20 and (s[1] + s[3]) / 2 < 120]
    if not hor:
        return None
    s = max(hor, key=lambda s: s[1] + s[3])
    y = (s[1] + s[3]) / 2
    x1, y1, x2, y2 = ls
    hinge = (x1 + (x2 - x1) * (y - y1) / (y2 - y1), y)
    front_h = max(8.0, y - ls[1])
    free = free_edge(img, K, E, hinge, (0.0, y), (_at_y(ls, y), _at_y(rs, min(y, rs[3]))), front_h)
    return None if free is None else {"hinge": hinge, "free": free, "front_h": front_h, "line": (0.0, float(y))}


def os3(img, K, E, rob):
    ref = G.reference(img, K, E, rob, {**G.FIXED, "band": list(BAND), "seg": SEG})
    if ref is None:
        return None
    a, b = ref["bottom_line"]
    return {"hinge": (ref["hinge_col"], a * ref["hinge_col"] + b), "free": (ref["free_col"], a * ref["free_col"] + b),
            "front_h": ref["box"][3], "line": (a, b), "ref": ref}


def build(K, E, hinge, free, front_h, edges0=None):
    """The OS3 reference dict from pixel geometry, with the same formulas as os3_geo.reference (scale-free, vertical axis,
    sign toward the camera, segment of SEG front heights). Returns None if the geometry is degenerate."""
    up = E[:, :3] @ np.array([0.0, 0.0, 1.0])
    H = G._ray(K, *hinge)
    d = G._ray(K, *free)
    if abs(d @ up) < 1e-6:
        return None
    F = d * (H @ up) / (d @ up)
    seg_px = max(3, int(round(SEG * front_h)))
    v = (K[1] @ F) / (K[2] @ F) - seg_px
    den = K[1] @ up - v * (K[2] @ up)
    t = (v * (K[2] @ F) - K[1] @ F) / den if abs(den) > 1e-9 else -1.0
    if t <= 0:
        return None
    toward = [np.linalg.norm(H + G._rot(up, s * 0.1) @ (F - H)) for s in (1, -1)]
    return {"H": H, "F": F, "up": up, "t": float(t), "s": 1 if toward[0] < toward[1] else -1, "edges0": edges0}


# ---- turn 137: layout-aware free edge (OS4 continuation E1) ----------------------------------------------------------------
# Declared category layout prior (one for all scenes and models; never per scene): the front is the door on the hinge side
# and, possibly, a fixed control panel on the free side. The door ends at a vertical boundary that runs the full front
# height; panel contents (knobs, buttons, displays) are compact and do not. So the free edge is taken as the rightmost
# full-height vertical boundary between BAND[0] of the width and the right silhouette.
# The constants were set once while inspecting the six calibration scenes (G_MIN, CONT_MIN) and are shared by all scenes.
LAYOUT = {"door_side": "hinge side (left in the image)", "panel_side": "free side; fixed, may be absent",
          "door_boundary": "vertical, full front height", "panel_contents": "compact (knobs, buttons, displays)"}
G_MIN = 12.0                    # |Sobel gx| at a sample point for it to count as on the boundary (about a 3 grey-level step)
CONT_MIN = 0.7                  # fraction of the front height the boundary must cover
SIL_GAP = 3                     # px kept clear of the right silhouette
N_UP = 24                       # sample points along each vertical


def vertical_px(K, E, base, lo, hi, n):
    """Pixels (n x 2) on the image of the world-vertical line through pixel base, from lo to hi px above it."""
    up = E[:, :3] @ np.array([0.0, 0.0, 1.0])
    X = np.linalg.solve(K, np.array([base[0], base[1], 1.0]))
    p = K @ (X + 0.01 * up)
    d = p[:2] / p[2] - np.asarray(base, float)
    d /= np.linalg.norm(d)
    return np.asarray(base, float) + np.outer(np.linspace(lo, hi, n), d)


def free_edge_layout(img, K, E, geo):
    """The layout-aware free edge on the structural bottom line: (x, y), or None if no column qualifies. For each bottom-line
    column, the signed mean and the coverage (|gx| >= G_MIN) of the horizontal gradient along the projected vertical up to
    0.9 front heights; the rightmost run of columns with coverage >= CONT_MIN; within it the strongest column, refined by a
    parabola through its neighbours."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    (ls, rs), (a, b), fh, hinge = geo["sil"], geo["line"], geo["front_h"], geo["hinge"]
    xl, xr = hinge[0], _at_y(rs, min(hinge[1], rs[3]))
    cols = np.arange(int(np.ceil(xl + BAND[0] * (xr - xl))), int(np.floor(xr)) - SIL_GAP + 1)
    mean, cov = {}, {}
    for c in cols:
        uv = np.round(vertical_px(K, E, (c, a * c + b), 2.0, 0.9 * fh, N_UP)).astype(int)
        if not ((uv[:, 0] >= 0) & (uv[:, 0] < g.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < g.shape[0])).all():
            continue
        v = gx[uv[:, 1], uv[:, 0]]
        mean[int(c)], cov[int(c)] = float(np.abs(v.mean())), float(np.mean(np.abs(v) >= G_MIN))
    ok = [c for c in mean if cov[c] >= CONT_MIN]
    if not ok:
        return None
    run = [max(ok)]
    while run[-1] - 1 in ok:
        run.append(run[-1] - 1)
    c = max(run, key=lambda k: mean[k])
    x = float(c)
    if c - 1 in mean and c + 1 in mean:
        l, m, r = mean[c - 1], mean[c], mean[c + 1]
        den = l - 2 * m + r
        if den < 0:
            x = c + 0.5 * (l - r) / den
    return (x, float(a * x + b))


def structural_layout(img, K, E, kind="lsd"):
    """The structural localizer (hinge corner, bottom line, front height) with the layout-aware free edge."""
    st = structural(img, K, E, kind)
    if st is None:
        return None
    free = free_edge_layout(img, K, E, st)
    return None if free is None else {**st, "free": free}
