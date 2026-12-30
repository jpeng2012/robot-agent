"""ATT4-P1 arm kinematics without a simulator environment (CPU; analysis of archived records; not part of any run).

The PandaOmron model is compiled alone (robot, mobile base, gripper: no scene, no object, no controller). MuJoCo is used
only as a kinematics library: `mj_kinematics`, Jacobians and the mass matrix. Nothing is stepped and nothing is rendered.
The inverse kinematics is the deployed planner's own function (`v2_f037_worker.SimD.ik_chain`), called unchanged on a
small stand-in for its simulator object, with the deployed settings of `v2_f046_worker.MultiSim.chain_margin`.

Frame: the skill frame (v2_f045_worker): table top at z = 0.8, robot base at (-0.56, 0), arm mount 0.10 m above the table.
Check on the model: at the reset joints it reproduces the archived training hand frame TRAIN_R_DOWN (tests)."""
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

import v2_f028_skill as K  # noqa: E402
import v2_f035_skill as K35  # noqa: E402
import v2_f037_select as S37  # noqa: E402
import v2_f039_bench as B  # noqa: E402

TABLE_Z, BASE_XY, MOUNT = 0.8, (-0.56, 0.0), 0.10                        # v2_f045_worker.TRAIN_*
IK_TOL = (0.003, 0.01)                                                  # v2_f046_worker.IK_TOL
CLOSING_ANGLE = -1.5703076854168332                                     # v2_f045_worker.TRAIN_CLOSING_ANGLE
R_DOWN = np.array([[-0.0004886413576628947, 0.991914614573608, 0.12690610160631505], [0.9999998786606135, 0.0004926243561613917, 0.0],
                   [-6.251703659676533e-05, 0.12690608620760666, -0.9919147349319323]])


class Arm:
    """The arm alone. `q`: current joints; `margins(q)`: distance of every joint to its nearer limit."""

    def __init__(self):
        import mujoco
        from robosuite.models.bases import robot_base_factory
        from robosuite.models.grippers import gripper_factory
        from robosuite.models.robots import create_robot
        r = create_robot("PandaOmron", idn=0)
        r.add_base(robot_base_factory(r.default_base, idn=0))
        r.add_gripper(gripper_factory("PandaGripper", idn="0_right"), r.eef_name["right"])
        self.mj, self.m = mujoco, r.get_model()
        self.d = mujoco.MjData(self.m)
        ids = [i for i in range(self.m.njnt) if self.m.joint(i).name.startswith("robot0_joint")]
        self.qadr = np.array([self.m.jnt_qposadr[i] for i in ids])
        self.vadr = np.array([self.m.jnt_dofadr[i] for i in ids])
        self.jrange = self.m.jnt_range[ids].copy()
        self.site = next(i for i in range(self.m.nsite) if self.m.site(i).name.endswith("grip_site"))
        self.q_ref = np.asarray(r.init_qpos, float).copy()
        self.d.qpos[self.qadr] = self.q_ref
        mujoco.mj_kinematics(self.m, self.d)
        self.off = np.array([BASE_XY[0], BASE_XY[1], TABLE_Z + MOUNT - float(self.d.body("robot0_link0").xpos[2])])
        self.env = types.SimpleNamespace(sim=types.SimpleNamespace(model=types.SimpleNamespace(_model=self.m), data=types.SimpleNamespace(_data=self.d)))

    def fk(self, q):
        self.d.qpos[self.qadr] = q
        self.mj.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site] + self.off, self.d.site_xmat[self.site].reshape(3, 3).copy()

    def margins(self, q):
        q = np.asarray(q, float)
        return np.minimum(q - self.jrange[:, 0], self.jrange[:, 1] - q)

    def ik(self, waypoints, q0, iters=None, null=None, tol=None):
        import v2_f037_worker as X37
        self.d.qpos[self.qadr] = q0
        return X37.SimD.ik_chain(self, [(np.asarray(p, float) - self.off, np.asarray(R, float)) for p, R in waypoints], np.asarray(q0, float),
                                 iters=S37.IK_ITERS if iters is None else iters, null=S37.IK_NULL if null is None else null, mass=True, tol=tol or IK_TOL)

    def settle(self, pose, q0):
        """The posture the null-space pull settles to at a hand pose, coming from q0."""
        q = np.asarray(q0, float)
        for _ in range(5):
            q = np.asarray(self.ik([pose], q)["q_end"])
        return q

    def chain_margin(self, q0, hand, release):
        """`v2_f046_worker.MultiSim.chain_margin` from the joints q0: (margin or -1, limiting joint, margin at q0)."""
        r = self.ik(S37.grasp_waypoints(hand), q0)
        r2 = self.ik(S37.place_waypoints(hand, release), np.asarray(r["q_end"]))
        ok, low = r["converged"] and r2["converged"], min((r["min_joint_margin_rad"], r["min_margin_joint"]), (r2["min_joint_margin_rad"], r2["min_margin_joint"]))
        return (low[0] if ok else -1.0), low[1], float(self.margins(q0).min())


def hand_pose(xy, yaw, half_h, c):
    """Hand pose of grasp candidate `c` on an object resting at (xy, yaw)."""
    return B.pose([xy[0], xy[1], TABLE_Z + half_h], yaw, c, R_DOWN, CLOSING_ANGLE)


def release_pose(hand, src, tgt, half_h):
    """v2_f037_worker.SimD.release_pose for an object at src = (x, y, yaw) placed at tgt, held by `hand`."""
    (p, R), D = hand, K.rz(tgt[2] - src[2])
    return np.array([tgt[0], tgt[1], TABLE_Z + half_h]) + D @ (p - np.array([src[0], src[1], TABLE_Z + half_h])), D @ R


def cand_from_id(cid):
    """The candidate dict of an archived id (`a000_f0_o+00_h+06_t+00`; ids are rounded to 1 mm and 1 degree)."""
    a, f, o, h, t = cid.split("_")
    return {"id": cid, "axis": np.radians(float(a[1:])), "flip": int(f[1:]), "offset_m": int(o[1:]) / 1000, "height_m": int(h[1:]) / 1000, "tilt_rad": np.radians(float(t[1:]))}


PLACE_RETREAT_M = K35.RETREAT_DONE_M                                    # a finished placement leaves the hand at least this far above its release pose
