#!/usr/bin/env python3
"""SCALE001-M4-R0 ORACLE-ASSISTED CONTROL-FEASIBILITY PROBE (runs INSIDE the simulator image; GPU for rendering).
DIAGNOSTIC ONLY: no policy, no task-success claim, not a recovery capability, not a candidate, not deployable.

  python scale001_m4r0_scenarios.py run <plan.json> <out_dir>

Question: can ONE generic corrective primitive needed by a stacking correction -- pick a 5 cm block resting on the table
and place it on another block -- be executed through the SAME interface a generated capability has: 14-D absolute
joint targets stepped through the policy wrapper (action_mode="joint"), joint targets from scale001_m3_kin IK (the
sandbox tool), every chunk checked against the frozen M3 action bounds (copied into the plan from
scale001_m3_runtime.BOUNDS; a violation ends the trial), no collision checking, no RoboTwin planner?

ORACLE (declared): the block poses come from the simulator (privileged). They stand in for a perception estimate; the
injected-offset conditions (0 / 10 / 20 mm, direction from sha256 of the seed, applied independently to the pick and
the place target) bound how much perception error the primitive tolerates. Nothing is teleported; physics decides.
One block -> onto one other block is attempted (one relation; pair rule in trial()); the task is never completed by this script.

Per trial (fresh reset of the same seed for each condition; pick arm = side of block2):
  over block2 (+10 cm) -> descend to grasp height (TCP z = block centre) -> close, hold -> lift (+12 cm)
  -> over block1 (+8 cm above stacking height) -> descend (stacking height + 5 mm) -> open, hold -> retreat (+10 cm) -> settle.
Gripper top-down: TCP x axis = world -z, yaw = block yaw modulo 90 deg nearest the current yaw (the orientation pi0.5
itself uses for block grasps, measured from the M1-B2 traces). Joint interpolation <= 0.08 rad per step.
Evaluation-only labels: lifted (block2 z >= 0.795 after the lift), placed (RoboTwin's own stacking tolerance:
|dx|,|dy| < 0.025, |dz - 0.05| < 0.012 after settling), block1 disturbed (xy moved > 1 cm), and the RUNTIME-observable
measured finger opening after closing (for grasp verification)."""
import hashlib
import json
import math
import sys
import time
import traceback

import numpy as np
import sapien
import sapien.render as R

_r = R.set_ray_tracing_denoiser
R.set_ray_tracing_denoiser = sapien.render.set_ray_tracing_denoiser = lambda name: _r("optix")
sys.path.insert(0, "/m4")
from lerobot.sim.integrations import robotwin as RT  # noqa: E402
import scale001_m3_kin as K  # noqa: E402

GRASP_Z, STACK_Z = 0.766, 0.816


def _pose7(p):
    return [float(x) for x in list(p.p) + list(p.q)]


def _yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _R(psi):
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[0, -c, s], [0, s, c], [-1, 0, 0]], float)        # columns: TCP x = -z, y, z (right-handed)


def _offset(seed, cond, which):
    if cond == 0:
        return np.zeros(2)
    a = int(hashlib.sha256(f"scale001-m4r0|offset|{seed}|{which}".encode()).hexdigest()[:8], 16) / 2 ** 32 * 2 * math.pi
    return cond / 1000.0 * np.array([math.cos(a), math.sin(a)])


class Trial:
    def __init__(self, w, kin, bounds, side):
        self.w, self.e, self.kin, self.b, self.side = w, w._env, kin, bounds, side
        r = self.e.robot
        lq, rq = r.get_left_arm_real_jointState(), r.get_right_arm_real_jointState()
        self.cmd = np.array(list(lq[:6]) + [1.0] + list(rq[:6]) + [1.0], float)
        self.sl, self.g = (slice(0, 6), 6) if side == "left" else (slice(7, 13), 13)
        self.steps, self.log = 0, []

    def _validate(self, chunk):
        lo, hi = np.asarray(self.b["lo"]), np.asarray(self.b["hi"])
        prev = self.cmd
        for i, a in enumerate(chunk):
            if not np.all(np.isfinite(a)) or np.any(a < lo - 1e-9) or np.any(a > hi + 1e-9):
                return f"action {i} outside joint bounds"
            d = np.abs(np.r_[a[0:6] - prev[0:6], a[7:13] - prev[7:13]])
            if d.max() > self.b["max_arm_step_rad"] + 1e-9:
                return f"arm step {d.max():.3f} rad"
            for s, sl in (("left", slice(0, 6)), ("right", slice(7, 13))):
                z = self.kin.fk(s, a[sl])["tcp"][2, 3]
                if z < self.b["min_tcp_z_m"]:
                    return f"{s} TCP z {z:.4f} below {self.b['min_tcp_z_m']}"
            prev = a
        return None

    def _run(self, chunk):
        for i in range(0, len(chunk), self.b["max_chunk"]):
            c = chunk[i:i + self.b["max_chunk"]]
            bad = self._validate(c)
            if bad:
                raise RuntimeError("validator: " + bad)
            for a in c:
                self.w.step(a.astype(np.float32))
                self.cmd = a
                self.steps += 1

    def to(self, why, xyz, psi, grip=None, per_step=0.08):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = _R(psi), xyz
        q, info = self.kin.ik(self.side, T, self.cmd[self.sl])
        self.log.append({"segment": why, "ik_converged": bool(info.get("converged")), "ik_pos_err_mm": round(1000 * float(info.get("pos_err_m", float("nan"))), 2)})
        if not info.get("converged"):
            raise RuntimeError(f"ik did not converge: {why}")
        goal = self.cmd.copy()
        goal[self.sl] = q
        if grip is not None:
            goal[self.g] = grip
        n = max(5, int(math.ceil(np.abs(goal[self.sl] - self.cmd[self.sl]).max() / per_step)))
        self._run(np.array([self.cmd + (goal - self.cmd) * (k + 1) / n for k in range(n)]))

    def hold(self, n, grip=None):
        a = self.cmd.copy()
        if grip is not None:
            a[self.g] = grip
        self._run(np.repeat(a[None], n, 0))

    def fingers(self):
        r = self.e.robot
        ent, grip, scale = (r.left_entity, r.left_gripper, r.left_gripper_scale) if self.side == "left" else (r.right_entity, r.right_gripper, r.right_gripper_scale)
        q, act = ent.get_qpos(), ent.get_active_joints()
        v = float(q[act.index(grip[0][0])])
        return round(v, 5), round(float(np.clip((v - scale[0]) / (scale[1] - scale[0]), 0, 1)), 4)


def _nearest_yaw(block_yaw, cur):
    cands = [block_yaw + k * math.pi / 2 for k in range(-4, 5)]
    return min(cands, key=lambda p: abs((p - cur + math.pi) % (2 * math.pi) - math.pi))


PAIRS = [("block2", "block1"), ("block3", "block2"), ("block3", "block1"), ("block1", "block2"), ("block2", "block3"), ("block1", "block3")]


def trial(w, kin, bounds, seed, cond, release_mm=5):
    """AMENDMENT (after the 1-seed smoke run only; before the main run): the smoke run showed the pick arm cannot reach
    a base block across the midline (IK residual 164 mm), whereas a stacking failure leaves the fallen block beside the
    stack. The pair (top -> base) is the first in PAIRS whose two blocks lie on the same side of x = 0 (one always
    exists with three blocks); arm = that side."""
    w.reset(seed=seed)
    e = w._env
    P = {n: _pose7(getattr(e, n).get_pose()) for n in ("block1", "block2", "block3")}
    top, base = next((a, b) for a, b in PAIRS if (P[a][0] < 0) == (P[b][0] < 0))
    bt, bb = P[top], P[base]
    side = "left" if bt[0] < 0 else "right"
    t = Trial(w, kin, bounds, side)
    psi_t = _nearest_yaw(_yaw(bt[3:]), 0.0)
    psi_b = _nearest_yaw(_yaw(bb[3:]), psi_t)
    ot, ob = _offset(seed, cond, "pick"), _offset(seed, cond, "place")
    g = np.r_[np.asarray(bt[:2]) + ot, GRASP_Z]
    p = np.r_[np.asarray(bb[:2]) + ob, STACK_Z]
    A, Bo = getattr(e, top), getattr(e, base)
    rec = {"seed": seed, "offset_mm": cond, "release_mm": release_mm, "arm": side, "top": top, "base": base, "top_start": bt, "base_start": bb, "pick_offset_m": ot.tolist(), "place_offset_m": ob.tolist()}
    err = None
    try:
        t.to("over top block", g + [0, 0, 0.10], psi_t, grip=1.0)
        t.to("descend", g, psi_t)
        t.hold(25, grip=0.0)
        rec["fingers_after_close"] = t.fingers()
        t.to("lift", g + [0, 0, 0.12], psi_t)
        rec["top_z_after_lift"] = round(float(A.get_pose().p[2]), 4)
        rec["fingers_after_lift"] = t.fingers()
        t.to("over base block", p + [0, 0, 0.08], psi_b)
        t.to("descend to stack", p + [0, 0, release_mm / 1000.0], psi_b)
        t.hold(25, grip=1.0)
        t.to("retreat", p + [0, 0, 0.10], psi_b)
        t.hold(40)
    except Exception as ex:  # noqa: BLE001
        err = f"{type(ex).__name__}: {ex}"[:300]
    Bp, Tp = Bo.get_pose().p, A.get_pose().p
    d = np.abs(np.asarray(Tp) - np.r_[Bp[:2], Bp[2] + 0.05])
    rec.update(end=err or "completed", steps=t.steps, segments=t.log, lifted=rec.get("top_z_after_lift", 0) >= 0.795,
               placed=bool(np.all(d < [0.025, 0.025, 0.012])), placed_residual_m=[round(float(x), 4) for x in d],
               base_disturbed_m=round(float(np.linalg.norm(np.asarray(Bp[:2]) - bb[:2])), 4), top_end=_pose7(A.get_pose()))
    return rec


def main(plan_path, out):
    plan = json.load(open(plan_path))
    w = RT.RoboTwinEnv(task_name="stack_blocks_three", episode_index=0, n_envs=1, camera_names=list(RT.ROBOTWIN_CAMERA_NAMES), episode_length=RT.DEFAULT_EPISODE_LENGTH, action_mode="joint")
    kin = None
    with open(f"{out}/scenario_log/trials.jsonl", "a") as f:
        for seed in plan["seeds"]:
            for cond, rel in [(c, r) for c in plan["offsets_mm"] for r in plan.get("release_mm", [5])]:
                t0 = time.time()
                try:
                    if kin is None:
                        w.reset(seed=seed)
                        r = w._env.robot
                        kin = K.Kinematics("/m4/robot.urdf", _pose7(r.left_entity_origion_pose))
                    rec = trial(w, kin, plan["bounds"], seed, cond, rel)
                except Exception:  # noqa: BLE001
                    rec = {"seed": seed, "offset_mm": cond, "release_mm": rel, "end": "harness error", "trace": traceback.format_exc()[-1500:]}
                rec["wall_s"] = round(time.time() - t0, 1)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(json.dumps({k: rec.get(k) for k in ("seed", "offset_mm", "arm", "end", "lifted", "placed", "wall_s")}), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "run":
        main(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
