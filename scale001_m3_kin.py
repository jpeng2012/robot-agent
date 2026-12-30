"""SCALE001-M3 general-purpose robot kinematics for the aloha-agilex dual arm (numpy + stdlib only; also available to
generated capabilities inside the sandbox). Built from the robot's URDF and its base pose only: no scene, object or
simulator access.

  K = Kinematics(urdf_path, base_pose)            base_pose [x y z qw qx qy qz] (runtime header: robot_base_pose)
  K.fk(side, q6)        -> {"link6": 4x4, "tcp": 4x4}   world frame; side "left" | "right"; q6 the six arm joints;
                           "link6" is RoboTwin's end-link (joint-6) frame, "tcp" its TCP frame (both as the robot reports them)
  K.ik(side, T_goal, q_init, ...) -> (q6, info)  damped least squares on the TCP pose (position, optional orientation)
  K.jacobian(side, q6)  -> 6x6 (numerical, world frame, [linear; angular])
  pose7(T) / T_from_pose7(p)  conversions; quaternions are [w x y z].

TCP convention (RoboTwin's own): R_tcp = R_endlink @ G with G = [[1,0,0],[0,-1,0],[0,0,-1]]; p_tcp = p_link6 + R_tcp @ [0.12, 0, 0]
(0.12 m along the gripper's approach axis, between the fingertips). Joint names: fl_joint1..6 (left), fr_joint1..6 (right)."""
import math
import xml.etree.ElementTree as ET

import numpy as np

G = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
TCP_OFFSET = 0.12


def quat_to_R(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
        elif i == 1:
            s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
        else:
            s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q if q[0] >= 0 else -q


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def axis_angle_R(axis, a):
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def T_from_pose7(p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_to_R(p[3:7]), p[:3]
    return T


def pose7(T):
    return np.r_[T[:3, 3], R_to_quat(T[:3, :3])]


def rot_err(Ra, Rb):
    """Angle (rad) of Ra^T Rb."""
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(math.acos(max(-1.0, min(1.0, c))))


class Kinematics:
    def __init__(self, urdf_path, base_pose):
        root = ET.parse(urdf_path).getroot()
        self.joints = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            ax = j.find("axis")
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = rpy_to_R(*rpy), xyz
            self.joints[j.get("name")] = {"type": j.get("type"), "parent": j.find("parent").get("link"), "child": j.find("child").get("link"), "T": T,
                                          "axis": [float(v) for v in ax.get("xyz").split()] if ax is not None else [1, 0, 0]}
        self.by_child = {v["child"]: k for k, v in self.joints.items()}
        self.base = T_from_pose7(np.asarray(base_pose, float))
        self.chain = {s: self._chain(f"f{s[0]}_link6") for s in ("left", "right")}
        self.arm = {s: [f"f{s[0]}_joint{i}" for i in range(1, 7)] for s in ("left", "right")}

    def _chain(self, link):
        out = []
        while link in self.by_child:
            jn = self.by_child[link]
            out.append(jn)
            link = self.joints[jn]["parent"]
        return out[::-1]

    def fk(self, side, q6):
        q = dict(zip(self.arm[side], np.asarray(q6, float)))
        T = self.base.copy()
        for jn in self.chain[side]:
            j = self.joints[jn]
            T = T @ j["T"]
            if j["type"] in ("revolute", "continuous") and jn in q:
                M = np.eye(4)
                M[:3, :3] = axis_angle_R(j["axis"], q[jn])
                T = T @ M
        T = T.copy()
        T[:3, :3] = T[:3, :3] @ G                      # RoboTwin's end-link frame = the fl/fr_joint6 joint frame (pi about the approach axis)
        tcp = np.eye(4)
        tcp[:3, :3] = T[:3, :3] @ G
        tcp[:3, 3] = T[:3, 3] + tcp[:3, :3] @ np.array([TCP_OFFSET, 0, 0])
        return {"link6": T, "tcp": tcp}

    def jacobian(self, side, q6, eps=1e-6):
        q6 = np.asarray(q6, float)
        T0 = self.fk(side, q6)["tcp"]
        J = np.zeros((6, 6))
        for i in range(6):
            dq = q6.copy()
            dq[i] += eps
            T1 = self.fk(side, dq)["tcp"]
            J[:3, i] = (T1[:3, 3] - T0[:3, 3]) / eps
            dR = T1[:3, :3] @ T0[:3, :3].T
            J[3:, i] = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * eps)
        return J

    def ik(self, side, T_goal, q_init, orientation=True, iters=200, tol_pos=1e-4, tol_rot=1e-3, damping=0.05, max_step=0.2, lower=None, upper=None):
        """Damped least squares from q_init. Returns (q6, {"converged", "pos_err_m", "rot_err_rad", "iters"})."""
        q = np.asarray(q_init, float).copy()
        lo = None if lower is None else np.asarray(lower, float)
        hi = None if upper is None else np.asarray(upper, float)
        for it in range(iters):
            T = self.fk(side, q)["tcp"]
            ep = T_goal[:3, 3] - T[:3, 3]
            dR = T_goal[:3, :3] @ T[:3, :3].T
            er = 0.5 * np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
            pe, re = float(np.linalg.norm(ep)), rot_err(T[:3, :3], T_goal[:3, :3])
            if pe < tol_pos and (not orientation or re < tol_rot):
                return q, {"converged": True, "pos_err_m": pe, "rot_err_rad": re, "iters": it}
            J = self.jacobian(side, q)
            if orientation:
                e, Jx = np.r_[ep, er], J
            else:
                e, Jx = ep, J[:3]
            dq = Jx.T @ np.linalg.solve(Jx @ Jx.T + damping ** 2 * np.eye(len(e)), e)
            n = np.linalg.norm(dq)
            if n > max_step:
                dq *= max_step / n
            q = q + dq
            if lo is not None:
                q = np.clip(q, lo, hi)
        T = self.fk(side, q)["tcp"]
        return q, {"converged": False, "pos_err_m": float(np.linalg.norm(T_goal[:3, 3] - T[:3, 3])), "rot_err_rad": rot_err(T[:3, :3], T_goal[:3, :3]), "iters": iters}


def project(K3, extrinsic_cv, p_world):
    """Pixel (u, v) and depth of a world point with OpenCV intrinsics (3x3) and world->camera extrinsics (3x4)."""
    E = np.asarray(extrinsic_cv, float)
    pc = E[:3, :3] @ np.asarray(p_world, float) + E[:3, 3]
    uv = np.asarray(K3, float) @ pc
    return uv[:2] / uv[2], float(pc[2])


def backproject_ray(K3, extrinsic_cv, uv):
    """World-frame (origin, unit direction) of the viewing ray through pixel uv."""
    E = np.asarray(extrinsic_cv, float)
    Rcw, tcw = E[:3, :3], E[:3, 3]
    d_cam = np.linalg.solve(np.asarray(K3, float), np.array([uv[0], uv[1], 1.0]))
    o = -Rcw.T @ tcw
    d = Rcw.T @ d_cam
    return o, d / np.linalg.norm(d)
