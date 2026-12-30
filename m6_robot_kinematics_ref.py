"""Reference kinematics of the simulated dual Piper robot (SCALE001-M6-A0 amendment 4; nonprivileged robot description).
numpy and the standard library only, so it can be copied into a capability. It takes the "kinematics" part of
/evidence/robot_description.json (read it in your analysis and embed what you need in your program: a capability
cannot read files). Nothing here knows about the cloth or the goal.

  K = Robot(kinematics)                 kinematics = robot_description["kinematics"]
  R, p = K.fk(K.q16(row))              every body's world rotation (3x3) and position (m) for one 14-number row
  K.tcp(row, "left")                    world position of the left tool point (between the fingertips) for a row
  K.ik_position("left", target_xyz, row0)   joint angles of one arm that put its tool point at target_xyz (damped least
                                        squares from row0, joint limits respected; returns (row, error_m))
Row order (as an action row): l1..l6, l_open, r1..r6, r_open. Angles in rad, openness 0 closed .. 1 open.
Same computation as the trusted safety layer's forward kinematics (checked by tests against it)."""
import math

import numpy as np

REVOLUTE, PRISMATIC, FIXED = 1, 0, 3
ARM = {"left": [0, 1, 2, 3, 4, 5], "right": [7, 8, 9, 10, 11, 12]}


def _quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _axis_R(axis, angle):
    a = np.asarray(axis, dtype=np.float64)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


class Robot:
    def __init__(self, d):
        self.bodies = d["bodies"]
        self.joints = [(j["parent"], j["child"], j["type"], j["q"], np.asarray(j["axis"], dtype=np.float64), _quat_R(j["X_p"][3:]), np.asarray(j["X_p"][:3], dtype=np.float64),
                        _quat_R(j["X_c"][3:]).T, np.asarray(j["X_c"][:3], dtype=np.float64)) for j in d["joints"]]
        self.lower, self.upper = np.asarray(d["arm_lower_rad"], dtype=np.float64), np.asarray(d["arm_upper_rad"], dtype=np.float64)
        self.grip_closed, self.grip_open = np.asarray(d["gripper_closed"], dtype=np.float64), np.asarray(d["gripper_open"], dtype=np.float64)
        self.attach = {("left", "right")[k]: (a["body"], np.asarray(a["position"], dtype=np.float64)) for k, a in enumerate(d["attach"])}

    def q16(self, row):
        r = np.asarray(row, dtype=np.float64)
        q = np.empty(16)
        for k, (a, g) in enumerate(((slice(0, 6), 6), (slice(7, 13), 13))):
            q[8 * k:8 * k + 6] = r[a]
            q[8 * k + 6:8 * k + 8] = self.grip_closed + r[g] * (self.grip_open - self.grip_closed)
        return q

    def fk(self, q):
        R, p = [None] * len(self.bodies), [None] * len(self.bodies)
        for parent, child, typ, qi, axis, Rp, pp, RcT, pc in self.joints:
            Rw, pw = (np.eye(3), np.zeros(3)) if parent < 0 else (R[parent], p[parent])
            Rj, pj = Rw @ Rp, Rw @ pp + pw
            if typ == REVOLUTE:
                Rj = Rj @ _axis_R(axis, q[qi])
            elif typ == PRISMATIC:
                pj = pj + Rj @ (axis * q[qi])
            elif typ != FIXED:
                raise ValueError(f"joint type {typ} is not supported")
            R[child] = Rj @ RcT
            p[child] = pj - R[child] @ pc
        return np.asarray(R), np.asarray(p)

    def tcp(self, row, side):
        b, off = self.attach[side]
        R, p = self.fk(self.q16(row))
        return R[b] @ off + p[b]

    def ik_position(self, side, target, row0, iters=200, damping=1e-2, tol=1e-4):
        """Tool-point position only (orientation free). Numerical Jacobian; joint limits enforced by projection."""
        row = np.asarray(row0, dtype=np.float64).copy()
        idx, lo, hi = ARM[side], self.lower[:6] if side == "left" else self.lower[6:], self.upper[:6] if side == "left" else self.upper[6:]
        target = np.asarray(target, dtype=np.float64)
        err = target - self.tcp(row, side)
        for _ in range(iters):
            if np.linalg.norm(err) < tol:
                break
            J = np.empty((3, 6))
            for k, i in enumerate(idx):
                d = row.copy()
                d[i] += 1e-6
                J[:, k] = (self.tcp(d, side) - (target - err)) / 1e-6
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(3), err)
            row[idx] = np.clip(row[idx] + dq, lo, hi)
            err = target - self.tcp(row, side)
        return row, float(np.linalg.norm(err))
