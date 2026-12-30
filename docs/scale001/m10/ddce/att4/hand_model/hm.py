"""ATT4 hand-model safety study: clearance of the REAL gripper collision geometry along the motions a move implies (CPU).

Study only. The deployed check (`v2_f060_worker.clear_slack`: a 58 x 30 mm rectangle, neighbours as circles) is not
changed, and nothing here is used by any run-time decision.

Reuse: MuJoCo's own convex distance (`mj_geomDistance`) between the simulator's collision geoms (hand hull, two finger
hulls, two pads, from robosuite's panda_gripper.xml) and neighbour boxes or cylinders. No distance code is written here.
Nothing is stepped: geom poses are set directly.

A move is checked in phases, from the request's own waypoints (v2_f037_select):
  approach   70 mm back along the approach axis -> the grasp pose, fingers open at `w`
  lift       straight up 30 mm, fingers and object held
  transport  straight line to 70 mm back from the release pose, turning on the way, fingers and object held
  lower      -> the release pose, fingers and object held
  retreat    release pose -> 80 mm back along the approach axis, fingers open at `w`
Clearance = smallest distance (m, negative = overlap) between the hand (or the held object) and any neighbour."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
for _p in (ROOT, HERE.parent / "p1"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402
import p1_kin as Q  # noqa: E402
from p1_kin import K, K35, TABLE_Z  # noqa: E402

FULL = 0.040                                                            # finger travel, one side
MAXD = 0.25
NMAX = 12                                                               # the held object and at most 11 neighbours
APPROACH_S, RETREAT_S, CARRY_S = np.linspace(0, 1, 8), np.linspace(0, 1, 6), np.linspace(0, 1, 9)


class Hand:
    def __init__(self):
        import mujoco
        from robosuite.utils.mjcf_utils import xml_path_completion
        self.mj = mujoco
        sp = mujoco.MjSpec.from_file(xml_path_completion("grippers/panda_gripper.xml"))
        for k in range(NMAX):
            sp.worldbody.add_geom(name=f"box{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[.01, .01, .01])
            sp.worldbody.add_geom(name=f"cyl{k}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[.01, .01, 0])
        self.m = sp.compile()
        self.d = mujoco.MjData(self.m)
        g = lambda n: next(i for i in range(self.m.ngeom) if self.m.geom(i).name == n)                          # noqa: E731
        self.parts = {"palm": [g("hand_collision")], "finger": [g("finger1_collision"), g("finger2_collision"), g("finger1_pad_collision"), g("finger2_pad_collision")]}
        self.hand_ids = self.parts["palm"] + self.parts["finger"]
        self.box, self.cyl = [g(f"box{k}") for k in range(NMAX)], [g(f"cyl{k}") for k in range(NMAX)]
        self.site = next(i for i in range(self.m.nsite) if self.m.site(i).name == "grip_site")
        self.rel = {}

    def local(self, w):
        """Hand geom poses in the grip-site frame with both fingers at `w`."""
        w = round(float(w), 5)
        if w not in self.rel:
            geoms = self.d.geom_xpos.copy(), self.d.geom_xmat.copy()     # mj_kinematics resets every geom, also placed neighbours: put them back
            self.d.qpos[:] = 0
            self.d.qpos[self.m.joint("finger_joint1").qposadr[0]], self.d.qpos[self.m.joint("finger_joint2").qposadr[0]] = w, -w
            self.mj.mj_kinematics(self.m, self.d)
            p0, R0 = self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()
            self.rel[w] = [(i, R0.T @ (self.d.geom_xpos[i] - p0), R0.T @ self.d.geom_xmat[i].reshape(3, 3)) for i in self.hand_ids]
            self.d.geom_xpos[:], self.d.geom_xmat[:] = geoms
        return self.rel[w]

    def _put(self, i, p, R):
        self.d.geom_xpos[i], self.d.geom_xmat[i] = p, np.asarray(R).reshape(9)

    def _solid(self, k, o, pos, R):
        """Geom k as object `o` = (kind, half width or radius, half height)."""
        i = (self.cyl if o[0] == "cylinder" else self.box)[k]
        self.m.geom_size[i] = [o[1], o[2], 0] if o[0] == "cylinder" else [o[1], o[1], o[2]]
        self.m.geom_rbound[i] = float(np.sqrt(2 * o[1] ** 2 + o[2] ** 2))
        self._put(i, pos, R)
        return i

    def _dist(self, a, b):
        return self.mj.mj_geomDistance(self.m, self.d, a, b, MAXD, None)

    def neighbours(self, solids):
        """solids: [(name, kind, half, half height, x, y, yaw)] resting on the table. Geom 0 is kept for the held object."""
        if len(solids) >= NMAX:
            raise ValueError(f"{len(solids)} neighbours: at most {NMAX - 1}")
        return [(s[0], self._solid(k + 1, s[1:4], [s[4], s[5], TABLE_Z + s[3]], K.rz(s[6]))) for k, s in enumerate(solids)]

    def hand_clear(self, p, R, w, nb):
        best = (MAXD, None, None)
        for i, lp, lR in self.local(w):
            self._put(i, p + R @ lp, R @ lR)
            for n, j in nb:
                x = self._dist(i, j)
                if x < best[0]:
                    best = (x, n, "palm" if i in self.parts["palm"] else "finger")
        return best

    def move(self, own, src, tgt, cand, w, solids, held=None, phases=("approach", "lift", "transport", "lower", "retreat")):
        """Per phase: (clearance m, neighbour, part). own = (kind, half, half height); src, tgt = (x, y, yaw)."""
        held = own[1] if held is None else held
        nb, h = self.neighbours(solids), own[2]
        hand = Q.hand_pose(src[:2], src[2], h, cand)
        rel = Q.release_pose(hand, src, tgt, h)
        a, out = hand[1][:, 2], {}

        def low(poses, ww, carry):
            best = (MAXD, None, None)
            for p, R in poses:
                x = self.hand_clear(p, R, ww, nb)
                best = min(best, x, key=lambda v: v[0])
                if carry:
                    lp, lR = hand[1].T @ (np.array([src[0], src[1], TABLE_Z + h]) - hand[0]), hand[1].T @ K.rz(src[2])
                    g = self._solid(0, own, p + R @ lp, R @ lR)
                    for n, j in nb:
                        d = self._dist(g, j)
                        if d < best[0]:
                            best = (d, n, "object")
            return best
        up, dz = np.array([0, 0, K35.LIFT_CLEAR_M]), K.rz
        yaw = (tgt[2] - src[2] + np.pi) % (2 * np.pi) - np.pi
        pre = rel[0] - K35.PRE_M * rel[1][:, 2]
        seq = {"approach": ([(hand[0] - K.PREGRASP_M * (1 - s) * a, hand[1]) for s in APPROACH_S], w, False),
               "lift": ([(hand[0] + s * up, hand[1]) for s in (0, .5, 1)], held, True),
               "transport": ([((1 - s) * (hand[0] + up) + s * pre, dz(s * yaw) @ hand[1]) for s in CARRY_S], held, True),
               "lower": ([(pre + s * (rel[0] - pre), rel[1]) for s in (0, .5, .75, 1)], held, True),
               "retreat": ([(rel[0] - K35.RETREAT_M * s * rel[1][:, 2], rel[1]) for s in RETREAT_S], w, False)}
        for k in phases:
            out[k] = low(*seq[k])
        return out


def outline(H, w=FULL):
    """Outer reach along the closing axis and half width across it, per height above the grip point (from the collision hulls)."""
    out, m = [], H.m
    pts = []
    for i, lp, lR in H.local(w):
        if m.geom_type[i] == H.mj.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[i]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        else:
            s = m.geom_size[i]
            v = np.array([[a, b, c] for a in (-s[0], s[0]) for b in (-s[1], s[1]) for c in (-s[2], s[2])])
        pts.append((i, (lR @ v.T).T + lp))
    return pts
