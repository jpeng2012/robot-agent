#!/usr/bin/env python3
"""SCALE001-M3-P2-A1 CONTROLLED TIPPED-MUG DIAGNOSTIC SCENES (runs INSIDE the simulator image; GPU for rendering and the
RoboTwin planner). DATA GENERATION ONLY: no policy, no task-success claim, never described as a pi0.5 rollout.

  python scale001_p2a1_scenarios.py run <plan.json> <out_dir>

Scene = one hanging_mug seed (RoboTwin setup_demo(seed, is_test=True): mug instance, rack pose, table as the task
generates them). Kind "tipped_set" (declared privileged construction, amendment A1): the scene's mug is placed by a
DIRECT POSE WRITE in a series of declared placements, each a lying-on-its-side orientation (mug axis rotated 90 deg
from upright about a horizontal axis with a declared tipping direction, a declared roll about the mug's own axis =
handle direction) released `drop_m` above the table top at a declared table position, velocities zeroed, then
`settle_steps` physics steps (gravity and contacts decide the resting pose; it may roll or come to rest against the
rack). Placement types: "open" (sampled table position), "near_rack" (declared distance / bearing from the rack's
base), "arm" (an "open" placement followed by an arm moved by the RoboTwin planner to a declared offset above / in
front of the settled mug, held, recorded, returned). The arm target is computed from the mug's simulator pose (the
same declared privileged construction as D1's planners); nothing of it enters the provider inputs.

Recording is the UNCHANGED P2 recorder (scale001_p2_scenarios.P2Recorder): provider inputs (head camera rgb / depth /
K / E only) and the separate evaluation-only label stream. Keyframes: reset (task's own initial scene), then exactly one
keyframe per settled placement and one per arm hold; motion is not recorded (no correlated approach frames)."""
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_p2_scenarios as P2S  # noqa: E402  (installs the OptiX denoiser override via D1)

D1S, RT = P2S.D1S, P2S.RT
TABLE_Z = 0.74


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def _axq(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return [float(np.cos(ang / 2))] + [float(v) for v in np.sin(ang / 2) * axis]


UPRIGHT = [0.707, 0.707, 0.0, 0.0]          # hanging_mug's own upright mug orientation (mug axis = local y -> world z)


def tipped_quat(tip_dir_rad, roll_rad, tilt_rad):
    """Upright mug, rolled about its own axis (local y) by roll, then tilted by tilt about the horizontal world axis
    perpendicular to the tipping direction."""
    q = _qmul(UPRIGHT, _axq([0, 1, 0], roll_rad))
    axis = [-np.sin(tip_dir_rad), np.cos(tip_dir_rad), 0.0]
    return _qmul(_axq(axis, tilt_rad), q)


def _zero_vel(actor):
    import sapien
    for c in actor.get_components():
        if isinstance(c, sapien.physx.PhysxRigidDynamicComponent):
            c.set_linear_velocity([0.0, 0.0, 0.0])
            c.set_angular_velocity([0.0, 0.0, 0.0])


def place(e, xy, q, drop_m, settle_steps):
    import sapien
    a = e.mug.actor
    a.set_pose(sapien.Pose([float(xy[0]), float(xy[1]), TABLE_Z + float(drop_m)], q))
    _zero_vel(a)
    for _ in range(int(settle_steps)):
        e.scene.step()
    e._update_render()


def run_tipped(w, rec, ep):
    e = w._env
    out = []
    rack = np.asarray(e.rack.get_pose().p, float)
    for k, pl in enumerate(ep["placements"]):
        xy = pl["xy"] if pl["type"] != "near_rack" else [rack[0] + pl["dist"] * np.cos(pl["bearing"]), rack[1] + pl["dist"] * np.sin(pl["bearing"])]
        q = tipped_quat(pl["tip_dir"], pl["roll"], pl["tilt"])
        t0 = time.time()
        try:
            place(e, xy, q, ep["drop_m"], ep["settle_steps"])
            rec.segment = f"placement {k} {pl['type']}"
            rec.frame(f"placement {k} {pl['type']} settled", force=True)
            r = {"segment": f"placement {k}", "type": pl["type"], "executed": True, "xy_set": [round(float(v), 4) for v in xy], "s": round(time.time() - t0, 1)}
        except Exception as ex:  # noqa: BLE001
            r = {"segment": f"placement {k}", "type": pl["type"], "executed": False, "error": f"{type(ex).__name__}: {ex}"[:200]}
        out.append(r)
        if pl["type"] == "arm" and r["executed"]:
            A = D1S._arm(pl["arm"])
            p = np.asarray(e.mug.get_pose().p, float)
            cur = np.asarray(e.robot.get_left_ee_pose() if pl["arm"] == "left" else e.robot.get_right_ee_pose(), float)
            target = [float(p[0] + pl["arm_offset"][0]), float(p[1] + pl["arm_offset"][1]), float(p[2] + pl["arm_offset"][2])] + [float(v) for v in cur[3:]]
            ok = D1S.plannable(e, A, target)
            out.append({"segment": f"placement {k} arm target", "plannable": ok})
            if ok:
                out.append(D1S.seg(e, _NoRec(), f"arm to mug {k}", lambda: e.move(e.move_to_pose(A, target))))
                rec.frame(f"placement {k} arm held", force=True)
                out.append(D1S.seg(e, _NoRec(), f"arm back {k}", lambda: e.move(e.back_to_origin(A))))
    return out


class _NoRec:
    def frame(self, *a, **k):
        pass


def main(plan_path, out):
    plan = json.load(open(plan_path))
    os.makedirs(f"{out}/scenario_log", exist_ok=True)
    w = None
    for i, ep in enumerate(plan["episodes"]):
        t0 = time.time()
        res = {"i": i, "task": ep["task"], "seed": ep["seed"], "scenario": ep["scenario"], "kind": ep["kind"], "partition": ep.get("partition")}
        rec = None
        try:
            if w is None or w.task_name != ep["task"]:
                if w is not None:
                    w.close()
                w = RT.RoboTwinEnv(task_name=ep["task"], episode_index=0, n_envs=1, camera_names=list(RT.ROBOTWIN_CAMERA_NAMES),
                                   episode_length=RT.DEFAULT_EPISODE_LENGTH, action_mode="joint")
            w.reset(seed=ep["seed"])
            e = w._env
            rec = P2S.P2Recorder(out, w, plan["cadence_physics_steps"], plan["max_keyframes"], f"{ep['task']}_seed{ep['seed']}_ep{i:02d}")
            rec.reset(ep["seed"])
            e._take_picture = lambda: None                # motion is not recorded
            res["segments"] = run_tipped(w, rec, ep)
            res["keyframes"] = rec.k + 1
            json.dump(rec.log, open(f"{out}/scenario_log/log_{rec.tag}.json", "w"))
        except Exception as ex:  # noqa: BLE001   recorded, never retried
            res.update(error=f"{type(ex).__name__}: {ex}"[:300], traceback=traceback.format_exc()[-1500:])
        finally:
            if rec is not None:
                rec.close()
        res["wall_s"] = round(time.time() - t0, 1)
        with open(f"{out}/scenario_log/results.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        print(json.dumps({k: res.get(k) for k in ("i", "task", "seed", "keyframes", "wall_s", "error")}), flush=True)
    if w is not None:
        w.close()


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "run":
        os.chdir(os.environ.get("ROBOTWIN_ROOT", "/opt/robotwin"))
        main(a[1], a[2])
    else:
        sys.exit(__doc__)
