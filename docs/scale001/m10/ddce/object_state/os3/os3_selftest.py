"""OS3 estimator self-test on SYNTHETIC images (turn 134). No simulator data is read. Run with the policy interpreter:
  CUDA_VISIBLE_DEVICES= ../external/scale001/policy-venv/bin/python -B docs/scale001/m10/ddce/object_state/os3/os3_selftest.py
A flat microwave (dark body, door, lighter panel) with a vertical hinge is drawn with the head camera's calibration as stored by
the sidecar in earlier runs (K, E), at known door angles. Prints JSON: per angle, the estimate. Tests check it (tests/test_m10_os3.py).
The synthetic scene is made up here; its sizes are not the simulator's."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import os3_geo as G  # noqa: E402

K = np.array([[358.64, 0, 160.0], [0, 358.64, 120.0], [0, 0, 1]])
E = np.array([[1.0, 0, 0, 0.032], [0, -0.8, -0.6, 0.45], [0, 0.6, -0.8, 1.35]])
SHAPE = (240, 320)
X0, X1, XF = -0.14, 0.12, 0.05          # body left, body right, door free edge (world x, m); hinge at X0
Y0, Z0, HT, DEPTH = 0.07, 0.76, 0.18, 0.25   # front face y, bottom z, height, body depth


def px(P):
    c = E[:, :3] @ np.asarray(P, float) + E[:, 3]
    u = K @ c
    return u[:2] / u[2]


def poly(img, pts, grey):
    cv2.fillConvexPoly(img, np.round(np.array([px(p) for p in pts]) * 16).astype(np.int32), (grey, grey, grey), cv2.LINE_AA, 4)


def scene(theta):
    img = np.full(SHAPE + (3,), 238, np.uint8)
    poly(img, [(X0, Y0, Z0 + HT), (X1, Y0, Z0 + HT), (X1, Y0 + DEPTH, Z0 + HT), (X0, Y0 + DEPTH, Z0 + HT)], 150)   # top
    poly(img, [(X0, Y0, Z0), (X1, Y0, Z0), (X1, Y0, Z0 + HT), (X0, Y0, Z0 + HT)], 175)                             # front (panel)
    poly(img, [(X0, Y0, Z0), (XF, Y0, Z0), (XF, Y0, Z0 + HT), (X0, Y0, Z0 + HT)], 40 if theta > 0 else 120)         # door or cavity
    if theta > 0:
        w = XF - X0
        fx, fy = X0 + w * np.cos(theta), Y0 - w * np.sin(theta)                                                     # opens toward the camera (-y)
        poly(img, [(X0, Y0, Z0), (fx, fy, Z0), (fx, fy, Z0 + HT), (X0, Y0, Z0 + HT)], 120)
    return img


def main():
    p = {"tau": 0.2, "rho": 0.9, "margin": 0.0, "band": [0.45, 0.85], "seg": 0.4}
    rob = np.zeros(SHAPE, bool)
    img0 = scene(0.0)
    out = {}
    for th in (0.0, 0.05, 0.15, 0.3, 0.6, 0.86, 1.0, 1.3):
        r = G.estimate(img0, scene(th), K, E, rob, rob, p)
        out[str(th)] = {"reason": r["reason"], "value": r["value"], "evidence": {k: v for k, v in r["evidence"].items() if k != "box"}}
    occ = np.zeros(SHAPE, bool)
    occ[0:120, 60:260] = True
    out["occluded"] = G.estimate(img0, scene(0.6), K, E, rob, occ, p)["reason"]
    out["blank_reference"] = G.estimate(np.full(SHAPE + (3,), 238, np.uint8), scene(0.6), K, E, rob, rob, p)["reason"]
    print(json.dumps(out))


if __name__ == "__main__":
    main()
