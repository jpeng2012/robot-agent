#!/usr/bin/env python3
"""F040 (numpy only): the perception boundary and uncertainty-aware selection on top of F039's benchmark.

  StateEstimate          what perception hands to candidate generation and transition planning
  proxy_estimate         controlled pose-estimation proxy: the true pose perturbed by truncated Gaussian noise
  fuse / grasp_constrain repeated observations; the proprioceptive correction available once the object is held
  grasp_ok               does a hand goal made for the estimate still grasp an object displaced by a pose error?
  decide / verify        SELECT | ABSTAIN | REQUEST_REOBSERVATION at selection; CONTINUE | STOP at the handoff

Nothing here reads a simulator. F039's objects, candidates, local check and evaluator (v2_f039_bench) are used unchanged."""
from dataclasses import dataclass

import numpy as np

import v2_f028_skill as K
import v2_f035_skill as K35
import v2_f039_bench as B

# ------------------------------------------------------------------------------------------------------------ uncertainty
# Noise levels (sigma of the horizontal position per axis, sigma of the yaw), fixed from the task's geometry before any
# run: pad half-width 8 mm, Skill A goal tolerance 10 mm / 10 deg, obstacle gap 15 mm, destination radius 20 mm, yaw
# tolerance 15 deg. Errors are truncated at TRUNC sigma.
LEVELS = {"L0": (0.0, 0.0), "L1": (0.002, np.radians(2.0)), "L2": (0.005, np.radians(5.0)), "L3": (0.010, np.radians(10.0))}
TRUNC = 2.0
Z_SIGMA_FACTOR = 0.5                                                    # height noise of an object off the table (in the hand), as a fraction of the horizontal sigma
N_SAMPLES = 16                                                          # sampling budget of the uncertainty-aware strategy
TAU = 0.8                                                               # sampled feasibility fraction a candidate needs
MAX_OBSERVATIONS = 3                                                    # the first observation and at most two reobservations
STRATEGIES = ["nominal", "conservative", "sampled", "sampled_reobs"]
FINGER_CLEAR_M = K.FINGER_CLOSING_MARGIN_M                              # free distance an open finger must keep from the object on the way down
CYL_ALONG_FRACTION = 0.5                                                # a cylinder is taken if the pad line passes within this fraction of its radius from the axis
OBS = {"reset": 0, "reobservation": 1, "handoff": 10}                   # observation indices of the noise stream (reobservations: 1, 2)


@dataclass(frozen=True)
class StateEstimate:
    """The only object state candidate generation and online decisions may read."""
    object_id: str
    pos: tuple                      # estimated object centre, world frame (m)
    yaw: float                      # estimated yaw about the vertical (rad); the object is assumed upright
    sigma_xy: float                 # reported standard deviation of the horizontal position, per axis (m)
    sigma_yaw: float                # reported standard deviation of the yaw (rad)
    half_extents: tuple             # known object geometry (m)
    shape: str                      # "cube" | "box" | "cylinder"
    stamp: float                    # simulator time of the observation (s)
    valid: bool
    source: str                     # "proxy:<level>" | "camera" | ...
    n_obs: int = 1

    @property
    def R(self):
        return K.rz(self.yaw)

    def pose(self):
        return np.asarray(self.pos, float), self.R

    def record(self):
        return {"object_id": self.object_id, "pos": list(map(float, self.pos)), "yaw": float(self.yaw), "sigma_xy": float(self.sigma_xy), "sigma_yaw": float(self.sigma_yaw),
                "half_extents": list(map(float, self.half_extents)), "shape": self.shape, "stamp": float(self.stamp), "valid": bool(self.valid), "source": self.source, "n_obs": int(self.n_obs)}


def _unit(rng, n):
    """n standard normal values truncated at TRUNC (resampled)."""
    x = rng.standard_normal(n)
    while (bad := np.abs(x) > TRUNC).any():
        x[bad] = rng.standard_normal(int(bad.sum()))
    return x


def unit_noise(seed, realization, obs_index):
    """Unit pose error (x, y, z, yaw) of one observation. It does not depend on the level, so the same realization is a
    scaled copy of itself across levels, and identical for every method and for both goals of a counterfactual pair."""
    return _unit(np.random.default_rng([40, int(seed), int(realization), int(obs_index)]), 4)


def proxy_estimate(true_pos, true_yaw, obj, level, seed, realization, obs_index, stamp, on_table_z=None, reported_scale=1.0, cube_half=None):
    """T_hat = T (+) eps. on_table_z: the object's centre height when it rests on the table (known geometry; no height
    noise); None for an object off the table. reported_scale: reported sigma / true sigma (calibration tests)."""
    sxy, syaw = LEVELS[level]
    u = unit_noise(seed, realization, obs_index)
    pos = np.asarray(true_pos, float) + np.array([sxy * u[0], sxy * u[1], Z_SIGMA_FACTOR * sxy * u[2]])
    if on_table_z is not None:
        pos[2] = on_table_z
    return StateEstimate(obj, tuple(pos), float(true_yaw + syaw * u[3]), sxy * reported_scale, syaw * reported_scale, tuple(B.half_extents(obj, cube_half)), B.OBJECTS[obj]["shape"], float(stamp), True, f"proxy:{level}")


def fuse(ests):
    """Independent observations of an object that has not moved: the inverse-variance weighted mean (equal weights
    when a sigma is zero)."""
    e0 = ests[0]
    sx, sy = np.array([e.sigma_xy for e in ests]), np.array([e.sigma_yaw for e in ests])
    wx = 1 / sx ** 2 if (sx > 0).all() else np.ones(len(ests))
    wy = 1 / sy ** 2 if (sy > 0).all() else np.ones(len(ests))
    pos = np.average([e.pos for e in ests], axis=0, weights=wx)
    yaw = e0.yaw + float(np.average([(e.yaw - e0.yaw + np.pi) % (2 * np.pi) - np.pi for e in ests], weights=wy))
    return StateEstimate(e0.object_id, tuple(pos), yaw, float(1 / np.sqrt(wx.sum())) if (sx > 0).all() else 0.0, float(1 / np.sqrt(wy.sum())) if (sy > 0).all() else 0.0, e0.half_extents, e0.shape,
                         max(e.stamp for e in ests), all(e.valid for e in ests), e0.source, sum(e.n_obs for e in ests))


def grasp_constrain(est, hand_pos, closing_world):
    """Once both pads hold the object it is centred between them: along the closing axis its position is the hand's
    (proprioception), whatever the observation says. The other components are the observation's."""
    cl = np.asarray(closing_world, float)
    cl = np.array([cl[0], cl[1], 0.0]) / max(np.hypot(cl[0], cl[1]), 1e-12)
    pos = np.asarray(est.pos, float)
    pos = pos + cl * float((np.asarray(hand_pos, float) - pos) @ cl)
    return StateEstimate(est.object_id, tuple(pos), est.yaw, est.sigma_xy, est.sigma_yaw, est.half_extents, est.shape, est.stamp, est.valid, est.source + "+grasp", est.n_obs)


def error_samples(est, n=N_SAMPLES, key=0):
    """n plausible pose errors (dx, dy, dyaw) of `est` under its own reported uncertainty. The stream is fixed (it does
    not depend on any true state)."""
    r = np.random.default_rng([41, int(key)])
    return [np.array([est.sigma_xy * u[0], est.sigma_xy * u[1], est.sigma_yaw * u[2]]) for u in (_unit(r, 3) for _ in range(n))]


def region_errors(est):
    """The bounded uncertainty region's extreme pose errors: TRUNC sigma along +-x and +-y, each with +- TRUNC sigma of yaw."""
    a, b = TRUNC * est.sigma_xy, TRUNC * est.sigma_yaw
    return [np.array([dx, dy, s * b]) for dx, dy in ((a, 0), (-a, 0), (0, a), (0, -a)) for s in (1, -1)]


# ------------------------------------------------------------------------------------------------------------ camera estimate
TOP_BAND_M = 0.004                                                      # depth points this close to the object's known top height count as its top face
CAMERA_MIN_POINTS = 60


def yaw_period(shape, half):
    """The yaw symmetry of an upright object's footprint: a square repeats every 90 degrees, a rectangle every 180, a circle always."""
    if shape == "cylinder":
        return 0.0
    return np.pi / 2 if abs(half[0] - half[1]) < 1e-6 else np.pi


def fit_top(points_xy, shape, half):
    """Centre and yaw of a known footprint from the horizontal positions of its top-face points.
    A cylinder: the centre of the points' bounding circle estimate (mean of the extreme points along 8 directions);
    its yaw is not observable (None). A box: the rectangle of the known side lengths, by the minimum-area bounding
    rectangle over the convex hull's edge directions; yaw is that of the object's x axis, defined up to its period."""
    P = np.asarray(points_xy, float)
    if shape == "cylinder":
        dirs = [np.array([np.cos(a), np.sin(a)]) for a in np.arange(8) * np.pi / 8]
        c = P.mean(0)
        for _ in range(3):
            c = c + sum(d * ((P - c) @ d).max() / 2 + d * ((P - c) @ d).min() / 2 for d in dirs) / (len(dirs) / 2)
        return c, None
    h = _hull(P)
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
    _, u, v, ca, cb, la, lb = best
    x_axis = u if (la >= lb) == (half[0] >= half[1]) else v              # the object's x axis lies along the side of matching length
    return ca * u + cb * v, float(np.arctan2(x_axis[1], x_axis[0]))


def _hull(P):
    """Convex hull (monotone chain), counter-clockwise."""
    P = np.unique(np.round(P, 6), axis=0)
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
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


def nearest_branch(yaw, target, period):
    """The symmetric-equivalent yaw nearest to `target` (period 0: any yaw is equivalent, so `target` itself)."""
    if period == 0:
        return float(target)
    return float(target + (yaw - target + period / 2) % period - period / 2)


# ------------------------------------------------------------------------------------------------------------ grasp tolerance
def grasp_ok(obj, c, err, est_yaw, closing_world, cube_half=None):
    """A hand goal built for candidate `c` on the estimate, executed on an object displaced from the estimate by `err`
    (dx, dy, dyaw: estimate minus truth). Geometric only:
      fingers   the open fingers (K.FINGER_OPEN_M each side) come down clear of the object, FINGER_CLEAR_M to spare
      pads      the pad line still crosses the object (a box: within its length less the pad half-width; a cylinder:
                within CYL_ALONG_FRACTION of its radius from the axis)
    Returns the verdict and the object's in-hand shift it implies: after closing the object is centred between the
    pads, so only the component along the pad line remains."""
    h = B.half_extents(obj, cube_half)
    cl = np.array([closing_world[0], closing_world[1]]) / max(np.hypot(closing_world[0], closing_world[1]), 1e-12)
    w = np.array([-cl[1], cl[0]])
    lateral, along = float(err[:2] @ cl), float(err[:2] @ w)           # hand minus where it should be, in the grasp's own axes
    if B.OBJECTS[obj]["shape"] == "cylinder":
        half_w, reach = h[0], CYL_ALONG_FRACTION * h[0]
        pads = abs(along) <= reach
    else:
        ha, hb = (h[0], h[1]) if abs(np.cos(c["axis"])) > 0.5 else (h[1], h[0])
        half_w = ha * abs(np.cos(err[2])) + hb * abs(np.sin(err[2]))
        pads = abs(c["offset_m"] + along) <= max(hb - B.PAD_HALF_M, 0.0) + 1e-9
    fingers = abs(lateral) + half_w <= K.FINGER_OPEN_M - FINGER_CLEAR_M + 1e-9
    return {"ok": bool(fingers and pads), "fingers": bool(fingers), "pads": bool(pads), "lateral_m": lateral, "along_m": along}


def placement_ok(err, radius_m=K35.REGION_RADIUS_M):
    """The object is put down displaced by the handoff estimate's error: inside the destination radius and yaw tolerance?"""
    return bool(np.hypot(err[0], err[1]) <= radius_m and abs(err[2]) <= K35.PLACE_YAW_TOL_RAD)


# ------------------------------------------------------------------------------------------------------------ decisions
SELECT, ABSTAIN, REOBSERVE = "SELECT", "ABSTAIN", "REQUEST_REOBSERVATION"
NO_NOMINAL = "no candidate is feasible under the nominal estimate"
NO_ROBUST = "no candidate passes under the stated pose uncertainty"
INVALID = "no valid state estimate"


def decide(strategy, cands, default, nominal_ok, score, region_ok=None, p=None, valid=True, n_obs=1, tau=TAU):
    """The selection outcome of one strategy. Inputs per candidate id: nominal_ok (local check and F039's evaluator on
    the estimate as if exact), score (F039's evaluator score), region_ok (passes at every extreme pose of the
    uncertainty region), p (sampled feasibility fraction).
    The default candidate is kept when the strategy accepts it (F039's convention); otherwise the accepted candidate
    with the best score (nominal, conservative) or the largest fraction (sampled). An empty accepted set is never
    turned into an execution: ABSTAIN, or REQUEST_REOBSERVATION when the strategy allows it, the estimate is what
    stands in the way (a candidate passes nominally) and observations remain."""
    ids = [c["id"] for c in cands]
    if not valid:
        return {"action": ABSTAIN, "candidate": None, "reason": INVALID}
    base = strategy.split("_")[0]
    if base == "nominal":
        acc, key = [i for i in ids if nominal_ok[i]], (lambda i: (score[i], -ids.index(i)))
    elif base == "conservative":
        acc, key = [i for i in ids if nominal_ok[i] and region_ok[i]], (lambda i: (score[i], -ids.index(i)))
    elif base == "sampled":
        acc, key = [i for i in ids if nominal_ok[i] and p[i] >= tau - 1e-9], (lambda i: (p[i], score[i], -ids.index(i)))
    else:
        raise ValueError(strategy)
    if acc:
        pick = default if default in acc else max(acc, key=key)
        return {"action": SELECT, "candidate": pick, "reason": "default accepted" if pick == default else "alternative accepted"}
    if not any(nominal_ok[i] for i in ids):
        return {"action": ABSTAIN, "candidate": None, "reason": NO_NOMINAL}
    if strategy.endswith("_reobs") and n_obs < MAX_OBSERVATIONS:
        return {"action": REOBSERVE, "candidate": None, "reason": NO_ROBUST}
    return {"action": ABSTAIN, "candidate": None, "reason": NO_ROBUST}


CONTINUE, STOP = "CONTINUE", "STOP"
FINGER_WIDTH_TOL_M = 0.004                                              # closed finger opening against the object's width across the closing axis


def verify(online, nominal, p=None):
    """Handoff verification from online information only.
      online   {"pad_contact": [l, r], "joint_margin_rad": [...], "joint_speed_max_rad_s", "finger_speed_m_s", "monitor",
                "finger_m", "expected_finger_m", "in_hand_m" (estimated object against where the request would hold it)}
      nominal  F039's evaluator verdict on the estimated handoff state ({"verdicts": {"kinematic", "clearance"}})
      p        sampled feasibility fraction over the handoff estimate's uncertainty (None: the nominal verifier)
    Returns CONTINUE or STOP with every failed check named."""
    checks = {"grasp_contact": bool(all(online["pad_contact"])), "joint_margin": bool(min(online["joint_margin_rad"]) >= K.MONITOR["joint_margin_rad"]), "monitor_clear": online["monitor"] is None,
              "settled": bool(online["joint_speed_max_rad_s"] <= B.SETTLED["joint_speed_max_rad_s"]), "finger_width": bool(abs(online["finger_m"] - online["expected_finger_m"]) <= FINGER_WIDTH_TOL_M),
              "object_in_hand": bool(online["in_hand_m"] <= B.IN_HAND_MAX_M), "kinematic": bool(nominal["verdicts"]["kinematic"]), "clearance": bool(nominal["verdicts"]["clearance"])}
    if p is not None:
        checks["robust"] = bool(p >= TAU - 1e-9)
    failed = [k for k, v in checks.items() if not v]
    return {"action": STOP if failed else CONTINUE, "failed": failed, "checks": checks, "p": p}
