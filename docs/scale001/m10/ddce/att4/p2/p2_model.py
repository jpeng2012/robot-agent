"""ATT4-P2A: height-aware clearance of the fully open (or partly open) hand along the path a move REQUEST implies (contract H).

Uses only what the planner has before a move: estimated object poses and sizes, the grasp candidate, the target, the commanded
opening, and (at dispatch) the hand pose and finger widths from the arm's own sensors. No simulator truth and no recorded path.

Method: MuJoCo's convex distance (`mj_geomDistance`), as in the hand-model study (`hm.Hand`, unchanged). The hand is three
boxes that contain its collision hulls: the palm and each finger. Neighbours are boxes or cylinders with a height. The path is the one the executor's own reference control laws produce for the request on an ideal arm: entry, approach, lift, transport, lower,
retreat. Nothing is stepped."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent / "p1", HERE.parent / "hand_model", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402
import hm  # noqa: E402

FULL = hm.FULL
SPARE = (9, 10, 11)                                                     # hm.Hand's box slots used for the palm and the two fingers
MAX_NEIGHBOURS = 8
PHASES = ("entry", "approach", "lift", "transport", "lower", "retreat")


class Boxes(hm.Hand):
    """The hand as three boxes containing its collision hulls, fingers at any width."""

    def __init__(self):
        super().__init__()
        L, self.boxes = {i: (p, R) for i, p, R in self.local(FULL)}, []
        h = self.hand_ids
        for ids in ([h[0]], [h[1], h[3]], [h[2], h[4]]):
            p0, R0 = L[ids[0]]
            pts = np.concatenate([(((L[g][1] @ self._vertices(g).T).T + L[g][0]) - p0) @ R0 for g in ids])
            lo, hi = pts.min(0), pts.max(0)
            self.boxes.append((ids[0], (lo + hi) / 2, (hi - lo) / 2))
        for k, (_, _, half) in zip(SPARE, self.boxes):
            self.m.geom_size[self.box[k]], self.m.geom_rbound[self.box[k]] = half, float(np.linalg.norm(half))

    def _vertices(self, g):
        m = self.m
        if m.geom_type[g] == self.mj.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            return m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        s = m.geom_size[g]
        return np.array([[a, b, c] for a in (-s[0], s[0]) for b in (-s[1], s[1]) for c in (-s[2], s[2])])

    def neighbours(self, solids):
        if len(solids) > MAX_NEIGHBOURS:
            raise ValueError(f"{len(solids)} neighbours: at most {MAX_NEIGHBOURS}")
        return super().neighbours(solids)

    def hand_clear(self, p, R, w, nb):
        """Smallest distance between the hand's boxes and any neighbour: (m, neighbour, part)."""
        L, best = {i: (a, b) for i, a, b in self.local(w)}, (hm.MAXD, None, None)
        for k, (g, c, _) in zip(SPARE, self.boxes):
            a, b = L[g]
            self._put(self.box[k], p + R @ (a + b @ c), R @ b)
            for n, j in nb:
                x = self._dist(self.box[k], j)
                if x < best[0]:
                    best = (x, n, "palm" if k == SPARE[0] else "finger")
        return best


TRACK = 0.28                                                            # share of a commanded step the arm makes in one control step (measured, p2_calibration.py); it sets the sampling, hardly the shape
MAX_LAW_STEPS = 400
GAP_M, GAP_RAD = 0.004, 0.06


def _step(p, R, a):
    K = hm.K
    return p + TRACK * K.ARM_SCALE[0] * a[:3], K.rotvec_to_mat(TRACK * K.ARM_SCALE[3] * a[3:6]) @ R


def _goal(p, R, target):
    """The part of the subgoal vector the two control laws read: position and rotation still to go."""
    return np.concatenate([[1.0], target[0] - p, hm.K.mat_to_rotvec(target[1] @ R.T)])


def path(own, src, tgt, cand, start=None):
    """{phase: [(hand position, hand rotation)]} of the request, and the held object's pose in the hand.
    The executor does not follow straight lines: its reference laws (v2_f028_skill.expert_action, v2_f035_skill.place_action, which the
    learned skill was trained on) clip each axis by itself, so the hand rises early and turns on the way. Those laws are run here
    unchanged on an ideal arm, from the request alone. start: the hand pose now (None: straight above the pre-grasp point)."""
    Q, K, K35, h = hm.Q, hm.K, hm.K35, own[2]
    g = Q.hand_pose(src[:2], src[2], h, cand)
    r = Q.release_pose(g, src, tgt, h)
    held = g[1].T @ (np.array([src[0], src[1], hm.TABLE_Z + h]) - g[0]), g[1].T @ K.rz(src[2])
    p, R = (g[0] - (K.PREGRASP_M + 0.03) * g[1][:, 2], g[1]) if start is None else (np.asarray(start[0], float), np.asarray(start[1], float))
    out, still, wide, shut, n = {k: [] for k in PHASES}, np.zeros(7), np.full(2, FULL), np.full(2, 0.02), 0
    names = {"align": "entry", "descend": "approach", "close": "approach"}

    def go(law, name, end):
        nonlocal p, R, n
        while True:
            a, lab = law()
            out[name(lab)].append((p, R))
            if lab == end:
                return
            p, R = _step(p, R, a)
            n += 1
            if n > MAX_LAW_STEPS:
                raise ValueError("the request's path does not end")
    go(lambda: K.expert_action(_goal(p, R, g), g[1][:, 2], wide, still), lambda x: names[x], "close")
    p, R = g                                                            # closed on the object: the request's own grasp pose
    names2 = {"lift": "lift", "transport": "transport", "descend": "lower", "release": "lower"}
    go(lambda: K35.place_action(_goal(p, R, r), r[1][:, 2], shut, still, 0.02), lambda x: names2[x], "release")
    out["lower"].append(r)                                              # the exact release pose, still holding
    p, R = r
    while float((p - r[0]) @ -r[1][:, 2]) < K35.RETREAT_M - 0.005:
        out["retreat"].append((p, R))
        p, R = _step(p, R, K35.place_action(_goal(p, R, r), r[1][:, 2], wide, still, 0.02)[0])
        n += 1
        if n > MAX_LAW_STEPS:
            raise ValueError("the request's path does not end")
    out["retreat"].append((p, R))
    if start is None:
        out.pop("entry")
    return dense(out), held


def dense(phases):
    """The same path with no two neighbouring poses further apart than GAP_M or GAP_RAD, also across a change of phase."""
    K, out, last = hm.K, {}, None
    for name in PHASES:
        for p, R in phases.get(name) or []:
            pts = out.setdefault(name, [])
            if last is not None:
                w = K.mat_to_rotvec(R @ last[1].T)
                n = int(np.ceil(max(np.linalg.norm(p - last[0]) / GAP_M, np.linalg.norm(w) / GAP_RAD, 1.0)))
                pts += [(last[0] + s * (p - last[0]), K.rotvec_to_mat(s * w) @ last[1]) for s in np.arange(1, n) / n]
            pts.append((p, R))
            last = p, R
    return out


def finite(*xs):
    return all(np.isfinite(np.asarray(x, float)).all() for x in xs)


def held_pose(own, src, cand):
    """The object's pose in the hand, as the request implies."""
    g = hm.Q.hand_pose(src[:2], src[2], own[2], cand)
    return g[1].T @ (np.array([src[0], src[1], hm.TABLE_Z + own[2]]) - g[0]), g[1].T @ hm.K.rz(src[2])


def live_clearance(H, nb, own, held, p, R, fingers, carrying):
    """(metres, neighbour, part) at the sensed hand pose and finger widths; the held object rigid in the hand. Used by the live guard and by its calibration."""
    low = H.hand_clear(p, R, min(FULL, max(fingers)), nb)
    if carrying:
        g = H._solid(0, own, p + R @ held[0], R @ held[1])
        for n, j in nb:
            d = H._dist(g, j)
            if d < low[0]:
                low = (d, n, "object")
    return low


def clearance(H, own, src, tgt, cand, solids, w=FULL, held_w=None, start=None):
    """{phase: (metres, neighbour, part)}: the hand in every phase, and the held object while it is carried. own, solids: as hm.Hand.move."""
    if not finite(own[1:], src[:3], tgt[:3], w, *(s[2:] for s in solids), *(start or ())):
        raise ValueError("an input is not a number")                    # a distance to a NaN pose compares as "far": never let one in
    P, (hp, hR) = path(own, src, tgt, cand, start)
    nb, out, held_w = H.neighbours(solids), {}, min(FULL, own[1] if held_w is None else held_w)
    for ph, poses in P.items():
        carry, best = ph in ("lift", "transport", "lower"), (hm.MAXD, None, None)
        for p, R in poses:
            best = min(best, H.hand_clear(p, R, held_w if carry else w, nb), key=lambda v: v[0])
            if carry:
                g = H._solid(0, own, p + R @ hp, R @ hR)
                for n, j in nb:
                    d = H._dist(g, j)
                    if d < best[0]:
                        best = (d, n, "object")
        out[ph] = best
    return out
