#!/usr/bin/env python3
"""F041 Phase 4: diagnostics-only worker wrapper (evaluation-only, uncommitted).

  F041_DIAG_BASE=v1|v2 python f041_drawer_diag_worker.py      (robocasa env; same JSON-lines protocol as the workers)

Loads the UNCHANGED v1 (f041_drawer_worker.py) or v2 (f041_drawer_worker_v2.py) module by path and runs its main() with
a Backend subclass that only adds logging; no motion, controller, monitor, reach-check or threshold code is overridden:
  _act   wraps the base _act: records the commanded position/rotation delta (world frame) of this policy action, then
         calls the base _act unchanged.
  _log   calls the base _log, then appends to the same trace entry: arm joint positions, per-joint limit margins
         (q - lower, upper - q; negative = inside the soft limit constraint), the commanded delta, the orientation error
         to the grasp frame, the native env.timestep and RoboCasa success, and the minimum distance from ARM/GRIPPER
         collision geoms (mobile-base geoms excluded) to non-robot collision geoms near the hand (target handle separate).
The base trace fields are produced by the base _log first, so the motion (which never reads the trace) is unchanged;
the paired comparison checks that the eef/fraction trace is identical to the original E2 records.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = {"v1": ROOT / "f041_drawer_worker.py", "v2": ROOT / "f041_drawer_worker_v2.py"}[os.environ["F041_DIAG_BASE"]]
spec = importlib.util.spec_from_file_location("f041_base_worker", BASE)
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)
CLEAR_RADIUS, CLEAR_DISTMAX = 0.35, 0.15


class DiagBackend(W.Backend):
    def info(self):
        out = super().info()
        out["diagnostics"] = {"wrapper": "f041_drawer_diag_worker.py", "base_worker": BASE.name,
                              "base_worker_sha256": W._sha256(str(BASE)), "wrapper_sha256": W._sha256(os.path.abspath(__file__))}
        return out

    def _act(self, dpos_w, drot_w, grip):
        self._last_cmd = (np.array(dpos_w, float), np.array(drot_w, float), float(grip))
        return super()._act(dpos_w, drot_w, grip)

    def _diag_init(self):
        m = self.m
        self._dq = [int(m.jnt_qposadr[m.joint(j).id]) for j in W.ARM_JOINTS]
        self._drng = np.array([m.jnt_range[m.joint(j).id] for j in W.ARM_JOINTS])
        self._darm = [g for g in self._robot_geoms if g not in self._base_geoms and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self._denv = np.array([g for g in range(m.ngeom) if g not in self._robot_geoms and (m.geom_contype[g] or m.geom_conaffinity[g])])

    def _log(self, phase):
        super()._log(phase)
        import mujoco
        if not hasattr(self, "_dq"):
            self._diag_init()
        m, d = self.m, self.d
        q = d.qpos[self._dq]
        lo, hi = q - self._drng[:, 0], self._drng[:, 1] - q
        eef = self._eef()
        near = self._denv[np.linalg.norm(d.geom_xpos[self._denv] - eef, axis=1) - m.geom_rbound[self._denv] < CLEAR_RADIUS]
        rnear = [g for g in self._darm if np.linalg.norm(d.geom_xpos[g] - eef) - m.geom_rbound[g] < CLEAR_RADIUS]
        best, bh = (None, None, None), None
        for og in near:
            for rg in rnear:
                dist = float(mujoco.mj_geomDistance(m, d, int(rg), int(og), CLEAR_DISTMAX, None))
                if og in self._handle_geoms:
                    bh = dist if bh is None else min(bh, dist)
                elif best[0] is None or dist < best[0]:
                    best = (dist, self._gname(rg), self._gname(og))
        cmd = getattr(self, "_last_cmd", (np.zeros(3), np.zeros(3), 0.0))
        self.trace[-1].update({
            "q": [round(float(v), 5) for v in q], "margin_lower": [round(float(v), 5) for v in lo], "margin_upper": [round(float(v), 5) for v in hi],
            "cmd_dpos": [round(float(v), 5) for v in cmd[0]], "cmd_drot": [round(float(v), 5) for v in cmd[1]],
            "rot_err_to_grasp_rad": None if not hasattr(self, "_diag_Rt") else round(float(np.linalg.norm(W._axis_angle(self._diag_Rt @ self._eef_R().T))), 5),
            "t_env_diag": int(self.env.timestep), "native_success": bool(self.env._check_success()),
            "arm_env_dist": None if best[0] is None else round(best[0], 5), "arm_env_pair": None if best[0] is None else [best[1], best[2]],
            "arm_handle_dist": None if bh is None else round(bh, 5)})

    def choose_grasp(self):
        roll, res = super().choose_grasp()
        if roll is not None:
            self._diag_Rt = self._grasp_rolls()[roll]
            self._diag_roll = roll
        return roll, res


W.Backend = DiagBackend

if __name__ == "__main__":
    W.main()
