#!/usr/bin/env python3
"""V2-F052: camera perturbations and a more robust depth estimator. Pure geometry (numpy, scipy); no simulator is
imported here. (V1 has unrelated files named f052*; this milestone is v2_f052_*.)

Perturbations act on what a camera returns, never on the scene:
  depth noise        Gaussian, standard deviation sigma_1m * z^2 (z in metres: the range law of a triangulating sensor)
  missing returns    each pixel lost independently with probability `dropout`, afresh in every frame
  occlusion          `patches` square holes of side `patch_frac` of the image, fixed for all frames of one look
  calibration error  the camera pose the estimator is GIVEN differs from the true one by a rotation of `rot_deg` about a
                     random axis and a shift of `trans_m` in a random direction, fixed per task and camera
  temporal variation every frame draws its own noise and missing returns; a re-observation takes new frames
A missing return is NaN."""
import numpy as np

import v2_f051_vision as V

SETTINGS = {"clean": {}}                                                # filled by the worker (development sweep) and the study (frozen levels)
NONE = {"sigma_1m": 0.0, "dropout": 0.0, "patches": 0, "patch_frac": 0.08, "rot_deg": 0.0, "trans_m": 0.0}


def setting(**kw):
    return {**NONE, **kw}


def _key(name):
    return int.from_bytes(name.encode()[:8].ljust(8, b"\0"), "little") % (2 ** 31)


def calibration_error(name, s, task_seed, cam):
    """(dR, dt) of one camera for one task under setting `s` (identity when the setting has none)."""
    if not s["rot_deg"] and not s["trans_m"]:
        return np.eye(3), np.zeros(3)
    r = np.random.default_rng([52, 1, int(task_seed), _key(name), int(cam)])
    a, t = r.normal(size=3), r.normal(size=3)
    a, t = a / np.linalg.norm(a) * np.radians(s["rot_deg"]), t / np.linalg.norm(t) * s["trans_m"]
    th = np.linalg.norm(a)
    if th < 1e-12:
        return np.eye(3), t
    k = a / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx, t


def perturb(depth, name, s, task_seed, look, cam, frame):
    """One frame of one camera as the sensor returns it under setting `s`."""
    d = np.array(depth, float)
    if s["sigma_1m"] or s["dropout"]:
        r = np.random.default_rng([52, 2, int(task_seed), _key(name), int(look), int(cam), int(frame)])
        if s["sigma_1m"]:
            d = d + r.normal(size=d.shape) * s["sigma_1m"] * d ** 2
        if s["dropout"]:
            d[r.random(d.shape) < s["dropout"]] = np.nan
    if s["patches"]:
        r = np.random.default_rng([52, 3, int(task_seed), _key(name), int(look), int(cam)])     # not the frame: an occluder does not flicker
        side = max(1, int(round(s["patch_frac"] * d.shape[0])))
        for _ in range(int(s["patches"])):
            v, u = r.integers(0, d.shape[0] - side + 1), r.integers(0, d.shape[1] - side + 1)
            d[v:v + side, u:u + side] = np.nan
    return d
