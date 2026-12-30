"""OS4 continuation self-test on SYNTHETIC images (turn 137). No simulator data is read. Run with the policy interpreter:
  CUDA_VISIBLE_DEVICES= ../external/scale001/policy-venv/bin/python -B docs/scale001/m10/ddce/object_state/os4/os4_selftest.py
A flat microwave (top face, front with a door, a handle bar at the door's free edge and a fixed knob panel) is drawn with the
OS3 self-test camera. The door rotates about a vertical axis that may sit behind the front plane. Prints JSON; the tests in
tests/test_m10_os4.py check it. The synthetic sizes are made up and are not the simulator's."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import os4_hinge as Hh  # noqa: E402
import os4_localize as L  # noqa: E402
from os4_localize import G  # noqa: E402

K = np.array([[358.64, 0, 160.0], [0, 358.64, 120.0], [0, 0, 1]])
E = np.array([[1.0, 0, 0, 0.032], [0, -0.8, -0.6, 0.45], [0, 0.6, -0.8, 1.35]])
SHAPE = (240, 320)
X0, X1, XF = -0.14, 0.12, 0.05               # body left (hinge side), body right, door free edge (world x, m)
Y0, Z0, HT, DEPTH = 0.07, 0.76, 0.18, 0.25   # front face y, bottom z, height, body depth
HANDLE = (0.018, 0.009)                      # handle bar on the door: from 18 mm to 9 mm inside the free edge (m)
P = {**G.FIXED, "tau": 0.15, "rho": 0.8, "margin": 0.0, "band": [0.45, 0.85], "seg": 0.4}


def px(p):
    c = E[:, :3] @ np.asarray(p, float) + E[:, 3]
    u = K @ c
    return u[:2] / u[2]


def poly(img, pts, grey):
    cv2.fillConvexPoly(img, np.round(np.array([px(p) for p in pts]) * 16).astype(np.int32), (grey, grey, grey), cv2.LINE_AA, 4)


def scene(theta, axis_back=0.0, door_grey=120):
    """The door turns by theta toward the camera about the vertical axis at (X0, Y0 + axis_back). door_grey 175 (the panel's
    grey) makes the door-panel seam invisible in the closed frame."""
    img = np.full(SHAPE + (3,), 238, np.uint8)
    poly(img, [(X0, Y0, Z0 + HT), (X1, Y0, Z0 + HT), (X1, Y0 + DEPTH, Z0 + HT), (X0, Y0 + DEPTH, Z0 + HT)], 150)
    poly(img, [(XF, Y0, Z0), (X1, Y0, Z0), (X1, Y0, Z0 + HT), (XF, Y0, Z0 + HT)], 175)                  # fixed panel
    for zc in (0.25, 0.6):                                                                               # two compact knobs
        c = px((XF + 0.6 * (X1 - XF), Y0, Z0 + zc * HT))
        cv2.circle(img, tuple(np.round(c).astype(int)), 4, (110, 110, 110), -1, cv2.LINE_AA)
    poly(img, [(X0, Y0, Z0), (XF, Y0, Z0), (XF, Y0, Z0 + HT), (X0, Y0, Z0 + HT)], 40 if theta > 0 else door_grey)
    A = np.array([X0, Y0 + axis_back])

    def turn(x, y):                                                                                      # top view rotation toward -y
        v = np.array([x, y]) - A
        c, s = np.cos(theta), np.sin(theta)
        return A + np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])
    h, f, hl, hr = turn(X0, Y0), turn(XF, Y0), turn(XF - HANDLE[0], Y0), turn(XF - HANDLE[1], Y0)
    poly(img, [(*h, Z0), (*f, Z0), (*f, Z0 + HT), (*h, Z0 + HT)], door_grey)
    poly(img, [(*hl, Z0 + 0.1 * HT), (*hr, Z0 + 0.1 * HT), (*hr, Z0 + 0.9 * HT), (*hl, Z0 + 0.9 * HT)], 215)  # handle bar
    return img


def angle_errors(ref, img0, axis_back):
    out = {}
    for th in (0.3, 0.6, 0.86, 1.0):
        img = scene(th, axis_back)
        rob = np.zeros(SHAPE, bool)
        s = G.scores(ref, img, K, rob, P)
        out[str(th)] = round(float(G.THETAS[int(np.nanargmax(s))]) - th, 3)
    return out


def main():
    hinge, free = tuple(px((X0, Y0, Z0))), tuple(px((XF, Y0, Z0)))
    front_h = hinge[1] - px((X0, Y0, Z0 + HT))[1]
    img0 = scene(0.0)
    e0 = G.OS1.edges(img0)
    out = {"pixel_geometry": {"hinge": [round(v, 2) for v in hinge], "free": [round(v, 2) for v in free], "front_h": round(front_h, 2)}}
    a, b = L.build(K, E, hinge, free, front_h, e0), Hh.build_offset(K, E, hinge, free, front_h, 0.0, 0.0, e0)
    out["offset_zero_is_frozen_build"] = all(np.array_equal(a[k], b[k]) for k in ("H", "F", "up")) and a["t"] == b["t"] and a["s"] == b["s"]
    eq = []
    for ab in ((0.0, 0.0), (0.1, -0.05)):
        ref = Hh.build_offset(K, E, hinge, free, front_h, *ab, e0)
        for th in (0.0, 0.3, 0.86):
            img, rob = scene(th, 0.01), np.zeros(SHAPE, bool)
            robd = cv2.dilate(rob.astype(np.uint8), np.ones((P["dilate_px"], P["dilate_px"]), np.uint8)).astype(bool)
            new = ((G.OS1.edges(img) > P["edge_min"]) & (cv2.dilate(e0, np.ones((5, 5), np.uint8)) < P["edge_min"]) & ~robd).astype(np.float32)
            new = cv2.dilate(new, np.ones((3, 3), np.uint8))
            eq.append(bool(np.array_equal(Hh.scores_fast(ref, K, new, robd, P["n_points"], P["valid_min"]), G.scores(ref, img, K, rob, P), equal_nan=True)))
    out["scores_fast_equals_frozen"] = eq
    w = XF - X0
    for name, back in (("axis_at_corner", 0.0), ("axis_behind_0.1w", 0.1 * w)):
        alpha = back / w
        out[name] = {"original": angle_errors(Hh.build_offset(K, E, hinge, free, front_h, 0.0, 0.0, e0), img0, back),
                     "offset_true_alpha": angle_errors(Hh.build_offset(K, E, hinge, free, front_h, alpha, 0.0, e0), img0, back)}
    st = L.structural_layout(img0, K, E)
    st_h = L.structural_layout(scene(0.0, door_grey=175), K, E)
    out["layout"] = {"seam_x": round(free[0], 2), "handle_right_x": round(px((XF - HANDLE[1], Y0, Z0))[0], 2),
                     "visible_seam": None if st is None else round(st["free"][0], 2),
                     "invisible_seam": None if st_h is None else round(st_h["free"][0], 2),
                     "hinge": None if st is None else [round(v, 2) for v in st["hinge"]]}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
