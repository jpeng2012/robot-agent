"""ATT4-P2B: can a fully open hand stand at ANY grasp of the cube? (truth, CPU, a label only; never read by an arm)

DECLARED FAMILY of the existing action: the grip point beside, above or below the cube's centre by any amount that leaves the cube between the fingers;
the hand turned to any direction, both hand yaws; tilted about the closing axis by up to 30 degrees (deployed: 10); rolled about the other horizontal axis by
up to 0.05 rad, the rotation error at which the existing action still closes; hand at its nominal 40 mm per finger.
Not in it: a larger roll (no goal of the existing action asks for one), an opening held on purpose below 40 mm (another action).

  best_open   the largest clearance found: seeded differential evolution (scipy) from several starts, polished by Nelder-Mead. A lower bound of the truth.
  prove       a PROOF, within the accuracy of MuJoCo's convex distance: branch and bound over the family. A rigid shape's distance to a wall changes by at most
              the largest distance any of its points moves, so a box of poses whose centre overlaps by more than that motion holds no better pose.

Values are never rounded before a comparison. Between the threshold and the solver's own uncertainty a scene is undecided, never obstructed."""
import heapq
import math

import numpy as np
from scipy.optimize import differential_evolution, minimize

import p2b_scenes as S

NOMINAL_M, MEASURED_M, SENSOR_M = 0.040, 0.039, 0.037                   # per finger: commanded; least the existing action was ever measured at before closing (39.2 mm in 99 recorded approaches), rounded down; the sensors' "open"
TILT_RAD, ROLL_RAD, HEIGHTS_M = math.radians(30.0), 0.05, (-0.004, 0.018)
LEAST_M, ACROSS_M = 0.001, 0.003                                        # the near finger keeps this off the cube; the hand may stand this far past the cube's side
PAD_M = (-0.0054, 0.0125)                                               # what the finger pads reach below and above the grip point, set from the model in the tests
UNCERTAIN_MM = 0.10                                                     # of the search: two independent sets of starts agree within this, or the scene is undecided


class Family:
    """clear(v): metres, for v = (a, b, yaw, tilt, height, roll): offsets along and across the closing direction, its azimuth (any, so both hand yaws), tilt, height, roll."""

    def __init__(self, real, s, w, high=HEIGHTS_M[1]):
        real.place(s)
        self.real, self.w, (self.x, self.y, self.cube_yaw) = real, w, s["pose"][S.TARGET]
        self.own, self.h = S.ST.HALF[S.TARGET], S.ST.HALF_H[S.TARGET]
        room = w - self.own - LEAST_M
        self.bounds = [(-room, room), (-self.own - ACROSS_M, self.own + ACROSS_M), (0.0, 2 * math.pi), (-TILT_RAD, TILT_RAD), (HEIGHTS_M[0], high), (-ROLL_RAD, ROLL_RAD)]
        self.zero = S.hm.Q.CLOSING_ANGLE
        self.shapes = self._shapes()

    def pose(self, v):
        a, b, yaw, tilt, dz, roll = v
        u, n = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        return np.array([self.x, self.y, S.hm.TABLE_Z + self.h + dz]) + a * u + b * n, S.K.rotvec_to_mat(roll * n) @ S.K.rotvec_to_mat(tilt * u) @ S.K.rz(yaw - self.zero) @ S.hm.Q.R_DOWN

    def side_room(self, a, yaw):
        """What the near finger leaves to the cube, whose half extent along the closing direction depends on how the hand is turned."""
        t = yaw - self.cube_yaw
        return self.w - self.own * (abs(math.cos(t)) + abs(math.sin(t))) - abs(a)

    def clear(self, v):
        if self.side_room(v[0], v[2]) < LEAST_M:
            return -1.0
        return self.real.clear(*self.pose(v), self.w)

    # -------------------------------------------------------------- the bound
    def _shapes(self):
        """Per hand geom: its index, pose in the grip frame, and how far any of its points lies from the vertical axis and from the tilt axis through the grip point."""
        H, out = self.real.hand, []
        for i, p, R in H.local(self.w):
            m = H.m
            if m.geom_type[i] == H.mj.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[i]
                pts = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            else:
                q = m.geom_size[i]
                pts = np.array([[x, y, z] for x in (-q[0], q[0]) for y in (-q[1], q[1]) for z in (-q[2], q[2])])
            w = S.hm.Q.R_DOWN @ ((R @ pts.T).T + p).T                    # at yaw = the reference, tilt 0
            turn = S.K.rz(-self.zero) @ w                                # closing axis along x
            out.append((i, p, R, float(np.linalg.norm(turn[:2], axis=0).max()), float(np.linalg.norm(turn[1:], axis=0).max()), float(np.linalg.norm(turn, axis=0).max())))
        return out

    def box_bound(self, lo, hi):
        """An upper bound of the clearance anywhere in the box, by the first hand part and wall that give one below zero; else the least found."""
        c, d = (lo + hi) / 2, (hi - lo) / 2
        nearest = 0.0 if lo[0] <= 0.0 <= hi[0] else min(abs(lo[0]), abs(hi[0]))
        if self.side_room(nearest, c[2]) + self.own * d[2] < LEAST_M:   # |cos| + |sin| changes by at most 1 per radian: nowhere in the box is there room beside the cube
            return -1.0
        P, R = self.pose(c)
        shift, best, H = float(np.linalg.norm([d[0], d[1], d[4]])), math.inf, self.real.hand
        far = abs(c[0]) + d[0], abs(c[1]) + d[1]
        for i, p, r, _, tilt_arm, reach in self.shapes:
            # yaw turns about the vertical through the CUBE's centre plus offsets: a part's distance from that axis is at most its own reach plus the offsets
            move = shift + 2 * math.sin(min(d[2], math.pi) / 2) * (reach + math.hypot(*far)) + 2 * math.sin(d[3] / 2) * tilt_arm + 2 * math.sin(d[5] / 2) * reach
            H._put(i, P + R @ p, R @ r)
            for _, j in self.real.walls:
                x = H._dist(i, j) + move
                if x < best:
                    best = x
                    if best < 0.0:
                        return best
        return best


def best_open(real, s, w=NOMINAL_M, high=HEIGHTS_M[1], seeds=(1, 2, 3, 4), pop=16, gens=90, box=None):
    """(millimetres, unrounded; the pose; the spread between the two halves of the seeds)."""
    F = Family(real, s, w, high)
    F.bounds = box or F.bounds

    def cost(v):
        return -1000.0 * F.clear(np.clip(v, [b[0] for b in F.bounds], [b[1] for b in F.bounds]))
    found = []
    for k in seeds:
        r = differential_evolution(cost, F.bounds, seed=k, popsize=pop, maxiter=gens, tol=1e-5, polish=False, init="sobol")
        q = minimize(cost, r.x, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-5, "maxiter": 1500, "initial_simplex": np.vstack([r.x] + [r.x + d for d in np.diag([1e-3, 1e-3, 2e-2, 2e-2, -1e-3, 1e-2])])})
        x = q.x if q.fun < r.fun else r.x
        found.append((-min(q.fun, r.fun), np.clip(x, [b[0] for b in F.bounds], [b[1] for b in F.bounds])))
    half = len(found) // 2
    top = max(found, key=lambda f: f[0])
    return float(top[0]), [float(v) for v in top[1]], float(abs(max(f[0] for f in found[:half]) - max(f[0] for f in found[half:]))) if half else 0.0


def _bound(real, s, w, yaws, limit, high=HEIGHTS_M[1]):
    """{"proved": no pose of the family is free of overlap, "boxes": looked at, ...}. Holder scenes only (walls)."""
    F = Family(real, s, w, high)
    lo, hi = np.array([b[0] for b in F.bounds]), np.array([b[1] for b in F.bounds])
    lo[2], hi[2] = yaws
    weight = np.array([1.0, 1.0, 0.09, 0.05, 1.0, 0.08])                      # metres moved per unit: which side of a box to halve
    todo, n = [(-1.0, 0, lo, hi)], 0
    while todo:
        _, _, lo, hi = heapq.heappop(todo)
        k = int(np.argmax((hi - lo) * weight))
        mid = (lo[k] + hi[k]) / 2
        for side in (0, 1):
            l1, h1 = lo.copy(), hi.copy()
            (h1 if side == 0 else l1)[k] = mid
            n += 1
            u = F.box_bound(l1, h1)
            if u >= 0.0:
                if (h1 - l1)[0] < 1e-4 or n > limit:
                    return {"proved": False, "boxes": n, "open_box": [l1.tolist(), h1.tolist()], "bound_mm": 1000 * u}
                heapq.heappush(todo, (-u, n, l1, h1))
    return {"proved": True, "boxes": n}


def _part(a):
    s, w, k, n, limit = a
    return _bound(S.Real(), s, w, (2 * math.pi * k / n, 2 * math.pi * (k + 1) / n), limit)


def prove(s, w=NOMINAL_M, workers=20, parts=60, limit=4_000_000):
    """The proof over the whole family, the hand's directions shared out among processes."""
    from multiprocessing import get_context
    with get_context("fork").Pool(workers) as P:
        out = list(P.imap_unordered(_part, [(s, w, k, parts, limit) for k in range(parts)]))
    return {"proved": all(x["proved"] for x in out), "boxes": sum(x["boxes"] for x in out), "open": [x for x in out if not x["proved"]][:3]}


def excluded(real, s, deployed_only=False, proof=True):
    """("an open hand fits" | "undecided: ..." | "obstructed", record). deployed_only: the grasps of the deployed list alone (a face of the cube, centred, tilt to 10
    degrees, its heights), each with the position and rotation error at which the action still closes."""
    pad = (0.004, 0.05)                                                 # v2_f028_skill.CLOSE_POS_TOL_M, CLOSE_ROT_TOL_RAD (tests)
    boxes = [None] if not deployed_only else [[(-pad[0], pad[0]), (-pad[0], pad[0]), (s["pose"][S.TARGET][2] + k * math.pi / 2 - pad[1], s["pose"][S.TARGET][2] + k * math.pi / 2 + pad[1]),
                                               (-math.radians(10.0) - pad[1], math.radians(10.0) + pad[1]), (0.006 - pad[0], 0.0085 + pad[0]), (-pad[1], pad[1])] for k in range(4)]
    kw = {} if not deployed_only else {"seeds": (1, 2), "pop": 8, "gens": 40}
    quick = max(best_open(real, s, seeds=(9,), pop=6, gens=25, box=b)[0] for b in boxes)      # one short search: enough to drop most seeds
    if quick >= 0.0:
        return "an open hand fits", {"nominal_mm": quick, "search": "short"}
    found = [best_open(real, s, box=b, **kw) for b in boxes]
    top = max(found, key=lambda f: f[0])
    rec = {"nominal_mm": max(top[0], quick), "pose": top[1], "spread_mm": max(f[2] for f in found), "search": "full"}
    if rec["nominal_mm"] >= 0.0:
        return "an open hand fits", rec
    if rec["spread_mm"] > UNCERTAIN_MM or rec["nominal_mm"] > -S.OVERLAP_MM - UNCERTAIN_MM:
        return "undecided: less than 2 mm of overlap, or within the search's uncertainty of it", rec
    if deployed_only:
        return "obstructed", rec
    rec["measured_mm"], rec["sensor_open_mm"] = best_open(real, s, MEASURED_M)[0], best_open(real, s, SENSOR_M)[0]
    if rec["measured_mm"] > -UNCERTAIN_MM:
        return "undecided: at the least opening ever measured a hand might fit", rec
    if proof:
        rec["proof"] = {f"{1000 * w:.0f} mm": prove(s, w) for w in (NOMINAL_M, MEASURED_M)}
        if not all(x["proved"] for x in rec["proof"].values()):
            return "undecided: no overlap-free pose found, but none excluded by proof", rec
    return "obstructed", rec


def purchase_mm(height_m, tilt=0.0):
    """How far down the cube's side the pads reach when the grip point is `height_m` above the cube's centre (upright hand)."""
    return 1000 * (S.ST.HALF_H[S.TARGET] - (height_m + PAD_M[0]))
