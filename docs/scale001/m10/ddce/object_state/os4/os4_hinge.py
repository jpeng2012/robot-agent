"""OS4 continuation (turn 137, CPU only): the door-angle model with an optional hinge-axis offset, and a vectorized version of
the frozen OS3 new-edge score.

The frozen OS3 model (os3_geo.reference / project) rotates the free-edge bottom point F about a vertical axis through the
visible hinge corner H. The offset-aware model moves the axis to

    A = H + beta * w * t_hat - alpha * w * n_hat

with w = |F - H| (the door width, scale-free because H sits at depth 1), t_hat the horizontal unit vector from H to F and
n_hat the horizontal unit normal of the front that points toward the camera. alpha > 0 puts the axis behind the tracked
front edge (into the cabinet: door thickness, or a handle or bevel that stands in front of the axis plane); beta > 0 moves
it along the front toward the free edge (a door inset from the case silhouette). alpha = beta = 0 is the frozen model.
Both are dimensionless and shared across scenes; nothing here is fitted per scene.

The offset model needs no new projection code: os3_geo.project rotates ref["F"] about ref["H"], so a reference dict whose
"H" is A gives A + R(th) (F - A). The segment, its height t, the up vector and the sign rule stay those of os3_geo.

DEPLOYABLE INPUTS ONLY: pixel geometry from a localizer, K and E. The trusted side (truth, annotations) is in os4_continuation.py."""
import numpy as np

import os4_localize as L
from os4_localize import G


def build_offset(K, E, hinge, free, front_h, alpha=0.0, beta=0.0, edges0=None):
    """os4_localize.build (frozen OS3 formulas) with the rotation axis moved by (alpha, beta) door widths. None if degenerate."""
    ref = L.build(K, E, hinge, free, front_h, edges0)
    if ref is None or (alpha == 0.0 and beta == 0.0):
        return ref
    H, F, up = ref["H"], ref["F"], ref["up"]
    u = up / np.linalg.norm(up)
    d = (F - H) - ((F - H) @ u) * u                          # horizontal (F and H are at the same height by construction)
    w = float(np.linalg.norm(d))
    t_hat = d / w
    n_hat = np.cross(u, t_hat)
    if n_hat @ (-H) < 0:                                     # toward the camera (the camera centre is the origin)
        n_hat = -n_hat
    A = H + beta * w * t_hat - alpha * w * n_hat
    toward = [np.linalg.norm(A + G._rot(up, s * 0.1) @ (F - A)) for s in (1, -1)]
    return {**ref, "H": A, "hinge_corner": H, "s": 1 if toward[0] < toward[1] else -1, "alpha": alpha, "beta": beta}


def project_all(ref, K, n):
    """Pixels (len(THETAS) x n x 2) of the free-edge segment for every angle in os3_geo.THETAS (same arithmetic as G.project)."""
    up = ref["up"] / np.linalg.norm(ref["up"])
    S = np.array([[0, -up[2], up[1]], [up[2], 0, -up[0]], [-up[1], up[0], 0]])
    v = ref["F"] - ref["H"]
    a = ref["s"] * G.THETAS[:, None]
    P0 = ref["H"] + v + np.sin(a) * (S @ v) + (1 - np.cos(a)) * (S @ S @ v)          # Rodrigues, as G._rot
    X = P0[:, None, :] + np.linspace(0, 1, n)[None, :, None] * ref["t"] * ref["up"][None, None, :]
    u = X @ K.T
    return u[..., :2] / u[..., 2:3]


def scores_fast(ref, K, new, robd, n_points, valid_min):
    """os3_geo.scores for every THETAS, given the frame's new-edge map and dilated robot mask. The projection is vectorized; each
    mean is taken exactly as in os3_geo.scores (same array, same reduction), so ties in the decision break the same way."""
    uv = np.round(project_all(ref, K, n_points)).astype(int)
    h, w = new.shape
    ins = (uv[..., 0] >= 0) & (uv[..., 0] < w) & (uv[..., 1] >= 0) & (uv[..., 1] < h)
    valid = ins.copy()
    valid[ins] = ~robd[uv[..., 1][ins], uv[..., 0][ins]]
    out = []
    for k in range(len(G.THETAS)):
        v = valid[k]
        out.append(float(new[uv[k, v, 1], uv[k, v, 0]].mean()) if v.mean() >= valid_min else np.nan)
    return np.array(out)
