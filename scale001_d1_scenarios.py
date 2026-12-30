#!/usr/bin/env python3
"""SCALE001-M3-P1-D1 CONTROLLED-TRANSITION DIAGNOSTIC SCENARIOS (runs INSIDE the simulator image; GPU for rendering and
the RoboTwin planner). DIAGNOSTIC DATA GENERATION ONLY: no policy, no task-success claim, not a recovery experiment.

  python scale001_d1_scenarios.py run <plan.json> <out_dir>

Declared use of privileged simulator state (frozen in docs/scale001/p1d1/frozen_d1.json, "construction"):
  the scenario script calls RoboTwin's own generic motion primitives (grasp_actor / choose_grasp_pose / move_to_pose /
  move_by_displacement / place_actor / open_gripper / close_gripper / back_to_origin). Those planners read the mug's
  simulator pose to compute grasp and place poses. Nothing is teleported, no object state is written, and physics
  decides every outcome (a grasp may slip, a drop may tip the mug). Privileged state never enters the provider-input
  stream: the observation records are written by the UNCHANGED P1 recorders (scale001_m3_sidecar.Sidecar: calibration,
  measured joints, measured finger opening, TCP poses; scale001_p1_rgbd_sidecar.RGBD: RGB-D pictures of the three policy
  cameras + the separate evaluation-only label/mask stream). The scenario log (segments, planner success, gripper-mug
  contact counts) is evaluation-only and written to <out>/scenario_log/.

Scene setup is exactly the policy wrapper's: lerobot RoboTwinEnv(...).reset(seed) (setup_demo(seed, is_test=True), the
same camera configuration and the OptiX denoiser of the P1 server). Keyframes: every CADENCE physics steps inside every
primitive (RoboTwin's own save_freq hook), at segment boundaries (deduplicated when nothing changed) and every CADENCE
steps during declared dwell periods. Keyframe k is written as step 10*k (the providers do not read the step)."""
import json
import os
import sys
import time
import traceback

import numpy as np
import sapien
import sapien.render as R

_r = R.set_ray_tracing_denoiser
R.set_ray_tracing_denoiser = sapien.render.set_ray_tracing_denoiser = lambda name: _r("optix")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lerobot.sim.integrations import robotwin as RT  # noqa: E402
import scale001_m3_sidecar as SCAR  # noqa: E402
import scale001_p1_rgbd_sidecar as P1R  # noqa: E402


class Recorder:
    def __init__(self, out, wrapper, cadence, max_kf):
        self.w, self.e, self.cad, self.max_kf = wrapper, wrapper._env, int(cadence), int(max_kf)
        self.sc = SCAR.Sidecar(f"{out}/rt")
        self.rgbd = P1R.RGBD(f"{out}/sensor", f"{out}/labels", every=1)
        self.k, self.last_sig, self.log = 0, None, []
        self.contact_name = None

    def _sig(self):
        r = self.e.robot
        q = list(r.get_left_arm_real_jointState()) + list(r.get_right_arm_real_jointState())
        m = list(self.e.mug.get_pose().p) if getattr(self.e, "mug", None) is not None else []
        return np.round(np.asarray(q + m, float), 4)

    def reset(self, seed):
        self.sc.raw = self.e.get_obs()
        self.sc.on_reset(self.w, seed)
        self.rgbd.on_reset(self.w, seed)                 # records keyframe 0 from the pictures just taken
        self.k, self.last_sig = 0, self._sig()
        self._log("reset")

    def frame(self, why, force=False):
        if self.k + 1 >= self.max_kf:
            return
        sig = self._sig()
        if not force and self.last_sig is not None and np.array_equal(sig, self.last_sig):
            return
        self.sc.raw = self.e.get_obs()                   # renders + captures the pictures of this state once
        self.k += 1
        self.sc.record(self.w, 10 * self.k)
        self.rgbd.record(self.w, 10 * self.k)
        self.last_sig = sig
        self._log(why)

    def _log(self, why):
        rec = {"step": 10 * self.k, "why": why, "plan_success": bool(self.e.plan_success)}
        mug = getattr(self.e, "mug", None)
        if mug is not None:
            try:
                rec["gripper_mug_contacts"] = len(self.e.get_gripper_actor_contact_position(mug.get_name()))
            except Exception as ex:  # noqa: BLE001
                rec["gripper_mug_contacts"] = f"n/a: {type(ex).__name__}"
        self.log.append(rec)

    def dwell(self, n_kf, why="dwell"):
        for _ in range(int(n_kf)):
            for _ in range(self.cad):
                self.e.scene.step()
            self.e._update_render()
            self.frame(why, force=True)

    def close(self):
        self.sc._close()
        self.rgbd._close()


# ------------------------------------------------------------------ scenario segments (generic primitives only)
def _arm(a):
    from envs.utils import ArmTag
    return ArmTag(a)


def _shift(pose, d):
    p = list(pose)
    p[0] += d[0]
    p[1] += d[1]
    p[2] += d[2]
    return p


def seg(e, rec, name, fn):
    """One primitive. RoboTwin's plan_success flag is sticky (a failed plan turns every later primitive into a no-op);
    it is a planner bookkeeping flag, not object state, so it is set True before each segment and its outcome logged."""
    e.plan_success = True
    try:
        fn()
        err = None
    except Exception as ex:  # noqa: BLE001
        err = f"{type(ex).__name__}: {ex}"[:200]
    ok = bool(e.plan_success) and err is None
    rec.frame(name + " end")
    return {"segment": name, "executed": ok, "error": err}


def plannable(e, arm, pose):
    f = e.robot.left_plan_path if str(arm) == "left" else e.robot.right_plan_path
    try:
        return f(pose)["status"] == "Success"
    except Exception:  # noqa: BLE001
        return False


def first_plannable(e, arm, base, offsets):
    for off in offsets:
        if plannable(e, arm, _shift(base, off)):
            return off
    return None


def tilted(e, arm, deg, axis):
    import transforms3d as t3d
    cur = np.asarray(e.robot.get_left_ee_pose() if str(arm) == "left" else e.robot.get_right_ee_pose(), float)
    q = t3d.quaternions.qmult(t3d.quaternions.axangle2quat(axis, np.deg2rad(deg)), cur[3:])
    return [float(x) for x in q]


def air_grasps(e, rec, A, sc, S, out):
    """The gripper closes on air near (not on) the released mug, air_n times: relative moves from the arm's current
    pose (the retreat pose above the release point), the declared displacements [dx, dy, dz] in order; no planner
    target is computed from the mug pose."""
    for i, (dx, dy, dz) in enumerate(sc.get("air_moves", [])[: int(sc.get("air_n", 2))]):
        S(f"air approach {i}", lambda dx=dx, dy=dy, dz=dz: e.move(e.move_by_displacement(A, x=dx, y=dy, z=dz)))
        S(f"air close {i}", lambda: e.move(e.close_gripper(A)))
        S(f"air lift {i}", lambda: e.move(e.move_by_displacement(A, z=0.05)))
        S(f"air open {i}", lambda: e.move(e.open_gripper(A)))


def run_scenario(w, rec, sc):
    e = w._env
    A, B = _arm(sc.get("arm", "left")), _arm("right" if sc.get("arm", "left") == "left" else "left")
    out = []
    S = lambda n, f: out.append(seg(e, rec, n, f))  # noqa: E731
    kind = sc["kind"]
    if kind in ("empty_close_away", "grasp_contact_fail", "occlude_reappear"):
        pre, pose = e.choose_grasp_pose(e.mug, arm_tag=A, pre_dis=0.05)
        offsets = sc["offsets"]
        if kind == "occlude_reappear":                  # toward the head camera (its pose is runtime calibration)
            cam = -np.asarray(e.cameras.get_config()["head_camera"]["extrinsic_cv"])[:, :3].T @ np.asarray(e.cameras.get_config()["head_camera"]["extrinsic_cv"])[:, 3]
            p = np.asarray(e.mug.get_pose().p)
            u = (cam - p)[:2] / max(np.linalg.norm((cam - p)[:2]), 1e-6)
            offsets = [[float(d * u[0]), float(d * u[1]), float(h)] for d, h in sc["toward_camera"]]
        off = first_plannable(e, A, pose if kind != "occlude_reappear" else pre, offsets)
        out.append({"segment": "offset chosen (first plannable of the declared list)", "offset": off})
        if off is None:
            rec.dwell(sc.get("dwell_kf", 8))
            return out
        if kind == "occlude_reappear":
            S("move over the mug", lambda: e.move(e.move_to_pose(A, _shift(pre, off))))
            rec.dwell(sc.get("hold_kf", 4), "hold over the mug")
            S("back to origin", lambda: e.move(e.back_to_origin(A)))
        else:
            S("approach beside the mug", lambda: e.move(e.move_to_pose(A, _shift(pre, off))))
            S("descend", lambda: e.move(e.move_to_pose(A, _shift(pose, off))))
            S("close", lambda: e.move(e.close_gripper(A)))
            S("lift", lambda: e.move(e.move_by_displacement(A, z=0.08)))
            S("back to origin closed", lambda: e.move(e.back_to_origin(A)))
            S("open", lambda: e.move(e.open_gripper(A)))
    elif kind in ("grasp_transport_hold", "grasp_place_release", "grasp_drop", "release_then_moved", "release_then_air_grasps", "place_tipped"):
        S("grasp", lambda: e.move(e.grasp_actor(e.mug, arm_tag=A, pre_grasp_dis=0.05)))
        S("lift", lambda: e.move(e.move_by_displacement(A, z=sc.get("lift", 0.08))))
        dx, dy = sc.get("transport", [0.10, -0.05])
        S("transport", lambda: e.move(e.move_by_displacement(A, x=dx, y=dy)))
        if kind == "grasp_transport_hold":
            rec.dwell(sc.get("hold_kf", 4), "hold while grasped")
            S("transport back", lambda: e.move(e.move_by_displacement(A, x=-dx, y=-dy)))
            rec.dwell(sc.get("hold_kf", 4), "hold while grasped")
        elif kind == "grasp_drop":
            S("open in the air", lambda: e.move(e.open_gripper(A)))
            rec.dwell(3, "after drop")
            S("retreat", lambda: e.move(e.move_by_displacement(A, z=0.06)))
            S("back to origin", lambda: e.move(e.back_to_origin(A)))
        elif kind == "place_tipped":
            q = tilted(e, A, sc.get("tilt_deg", 70), sc.get("tilt_axis", [1, 0, 0]))
            S("tilt", lambda: e.move(e.move_by_displacement(A, quat=q)))
            S("lower", lambda: e.move(e.move_by_displacement(A, z=-sc.get("lower", 0.06))))
            S("open", lambda: e.move(e.open_gripper(A)))
            S("retreat", lambda: e.move(e.move_by_displacement(A, z=0.08)))
            air_grasps(e, rec, A, sc, S, out)
            S("back to origin", lambda: e.move(e.back_to_origin(A)))
        else:
            S("lower", lambda: e.move(e.move_by_displacement(A, z=-sc.get("lift", 0.08) + 0.005)))
            S("open (release on the table)", lambda: e.move(e.open_gripper(A)))
            S("retreat up", lambda: e.move(e.move_by_displacement(A, z=0.08)))
            if kind == "release_then_air_grasps":
                air_grasps(e, rec, A, sc, S, out)
            S("back to origin", lambda: e.move(e.back_to_origin(A)))
            if kind == "release_then_moved":
                rec.dwell(3, "after release")
                S("other arm grasps", lambda: e.move(e.grasp_actor(e.mug, arm_tag=B, pre_grasp_dis=0.05)))
                S("other arm lifts", lambda: e.move(e.move_by_displacement(B, z=0.06)))
                S("other arm moves", lambda: e.move(e.move_by_displacement(B, x=sc.get("move_b", [0.08, 0.0])[0], y=sc.get("move_b", [0.08, 0.0])[1])))
                S("other arm lowers", lambda: e.move(e.move_by_displacement(B, z=-0.055)))
                S("other arm releases", lambda: e.move(e.open_gripper(B)))
                S("other arm retreats", lambda: e.move(e.move_by_displacement(B, z=0.08)))
                S("other arm back to origin", lambda: e.move(e.back_to_origin(B)))
    elif kind == "mugfree_expert":
        S("task expert", lambda: e.play_once())
    else:
        raise ValueError(kind)
    rec.dwell(sc.get("dwell_kf", 8))
    return out


def main(plan_path, out):
    plan = json.load(open(plan_path))
    os.makedirs(f"{out}/scenario_log", exist_ok=True)
    results = []
    w = None
    for i, ep in enumerate(plan["episodes"]):
        t0 = time.time()
        res = {"i": i, "task": ep["task"], "seed": ep["seed"], "scenario": ep["scenario"], "kind": ep["kind"]}
        try:
            if w is None or w.task_name != ep["task"]:
                if w is not None:
                    w.close()
                w = RT.RoboTwinEnv(task_name=ep["task"], episode_index=0, n_envs=1, camera_names=list(RT.ROBOTWIN_CAMERA_NAMES),
                                   episode_length=RT.DEFAULT_EPISODE_LENGTH, action_mode="joint")
            w.reset(seed=ep["seed"])
            res["reset_s"] = round(time.time() - t0, 1)
            e = w._env
            rec = Recorder(out, w, plan["cadence_physics_steps"], plan["max_keyframes"])
            rec.sc.n, rec.rgbd.n = i, i - 1          # episode index in both tags = plan index (unique per run)
            rec.reset(ep["seed"])
            e.save_freq = plan["cadence_physics_steps"]
            e._take_picture = lambda: rec.frame("motion")
            res["segments"] = run_scenario(w, rec, ep)
            res["keyframes"] = rec.k + 1
            res["segments_executed"] = [sum(1 for x in res["segments"] if x.get("executed")), sum(1 for x in res["segments"] if "executed" in x)]
            json.dump(rec.log, open(f"{out}/scenario_log/log_{ep['task']}_seed{ep['seed']}_ep{i:02d}.json", "w"))
            rec.close()
        except Exception as ex:  # noqa: BLE001   recorded, never retried in this run
            res.update(error=f"{type(ex).__name__}: {ex}"[:300], traceback=traceback.format_exc()[-1500:])
            try:
                rec.close()
            except Exception:  # noqa: BLE001
                pass
        res["wall_s"] = round(time.time() - t0, 1)
        results.append(res)
        with open(f"{out}/scenario_log/results.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        print(json.dumps({k: res.get(k) for k in ("i", "task", "seed", "scenario", "keyframes", "segments_executed", "wall_s", "error")}), flush=True)
    if w is not None:
        w.close()


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "run":
        os.chdir(os.environ.get("ROBOTWIN_ROOT", "/opt/robotwin"))
        main(a[1], a[2])
    else:
        sys.exit(__doc__)
