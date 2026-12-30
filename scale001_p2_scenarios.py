#!/usr/bin/env python3
"""SCALE001-M3-P2 DETECTION-DATA RECORDING (runs INSIDE the simulator image; GPU for rendering and the RoboTwin planner).
DATA GENERATION ONLY: no policy, no task-success claim, not a recovery experiment.

  python scale001_p2_scenarios.py run <plan.json> <out_dir>

Scenario construction is the UNCHANGED D1 driver (scale001_d1_scenarios.run_scenario: RoboTwin's own generic motion
primitives; nothing teleported, physics decides every outcome) plus kind "expert" = the task's own scripted expert
(play_once), used for the NATURAL partition. Declared privileged-state use is D1's (planners read object poses to
compute grasp poses) and the evaluation-only label stream below.

Only the recorder differs from D1 (disk ceiling): each keyframe is written ONCE in its retained compact form, as two
separate streams that never share a file:
  inputs/<tag>/s<step>.npz      PROVIDER INPUTS of the fixed head camera only: rgb_head_camera (240x320x3 uint8),
                                depth_head_camera (240x320 float32 metres), K_head_camera, E_head_camera, step
  labels/label_<tag>.jsonl      EVALUATION-ONLY: task, mug presence / pose / model id, head-camera mug pixel count and
                                bbox, measured gripper opening, TCP poses, scenario segment
  labels/seg_<tag>/s<step>.npz  EVALUATION-ONLY: head-camera segmentation (per_scene_id map, uint16)
  labels/entities_<tag>.json    EVALUATION-ONLY: per_scene_id -> {name, category in mug|rack|robot|table|object|scene}
Keyframes: RoboTwin's save_freq hook every CADENCE physics steps inside primitives, segment ends (deduplicated) and
declared dwells, at most MAX_KF per episode; keyframe k is written as step 10*k."""
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_d1_scenarios as D1S  # noqa: E402  (also installs the OptiX denoiser override)
import scale001_m3_sidecar as SCAR  # noqa: E402

RT = D1S.RT
CAM = "head_camera"
SCENE_NAMES = ("ground", "wall", "floor", "background", "camera")


def _l(a):
    return np.asarray(a, dtype=np.float64).round(6).tolist()


def entity_map(e):
    """per_scene_id -> {name, category}: robot links by articulation; mug / rack / table by the task's own attributes;
    every other entity by name (scene structure vs. task object)."""
    m = {}
    for ent in e.scene.entities:
        name = str(getattr(ent, "name", "") or "")
        low = name.lower()
        m[int(ent.per_scene_id)] = {"name": name[:60], "category": "scene" if any(s in low for s in SCENE_NAMES) or not low else "object"}
    for art in (e.robot.left_entity, e.robot.right_entity):
        for link in art.get_links():
            m.setdefault(int(link.entity.per_scene_id), {"name": str(link.name)[:60]})["category"] = "robot"
    for attr, cat in (("table", "table"), ("mug", "mug"), ("rack", "rack")):
        a = getattr(e, attr, None)
        if a is not None:
            ent = getattr(a, "actor", a)
            m.setdefault(int(ent.per_scene_id), {"name": attr})["category"] = cat
    return m


class P2Recorder:
    """Interface of scale001_d1_scenarios.Recorder (reset / frame / dwell / close / k / log), compact output."""

    def __init__(self, out, wrapper, cadence, max_kf, tag):
        self.w, self.e, self.cad, self.max_kf, self.out, self.tag = wrapper, wrapper._env, int(cadence), int(max_kf), out, tag
        self.k, self.last_sig, self.log, self.segment = 0, None, [], "reset"
        os.makedirs(f"{out}/inputs/{tag}", exist_ok=True)
        os.makedirs(f"{out}/labels/seg_{tag}", exist_ok=True)
        self.lf = open(f"{out}/labels/label_{tag}.jsonl", "w")
        self.fingers = SCAR.Sidecar._fingers

    def _sig(self):
        r = self.e.robot
        q = list(r.get_left_arm_real_jointState()) + list(r.get_right_arm_real_jointState())
        m = list(self.e.mug.get_pose().p) if getattr(self.e, "mug", None) is not None else []
        return np.round(np.asarray(q + m, float), 4)

    def _write(self, step):
        e = self.e
        cams = e.cameras
        cfg, rgb, depth = cams.get_config(), cams.get_rgb(), cams.get_depth()
        np.savez_compressed(f"{self.out}/inputs/{self.tag}/s{step:04d}.npz", step=np.asarray(step), rgb_head_camera=np.asarray(rgb[CAM]["rgb"], np.uint8),
                            depth_head_camera=(np.asarray(depth[CAM]["depth"], np.float64) / 1000.0).astype(np.float32),
                            K_head_camera=np.asarray(cfg[CAM]["intrinsic_cv"], np.float64), E_head_camera=np.asarray(cfg[CAM]["extrinsic_cv"], np.float64))
        # ---------------- evaluation-only labels
        cam = next(c for c, n in zip(cams.static_camera_list, cams.static_camera_name) if n == CAM)
        seg = np.asarray(cam.get_picture("Segmentation"))[..., 1].astype(np.uint16)
        np.savez_compressed(f"{self.out}/labels/seg_{self.tag}/s{step:04d}.npz", seg=seg)
        mug = getattr(e, "mug", None)
        pose = lambda a: _l(list(a.get_pose().p) + list(a.get_pose().q)) if a is not None else None  # noqa: E731
        r = e.robot
        fl, fr = self.fingers(None, r)
        mid = int(mug.actor.per_scene_id) if mug is not None else -1
        ys, xs = np.nonzero(seg == mid)
        lab = {"step": step, "task": self.w.task_name, "segment": self.segment, "mug_present": mug is not None, "mug_pose": pose(mug),
               "mug_model_id": int(e.mug_id) if mug is not None else None, "rack_pose": pose(getattr(e, "rack", None)),
               "gripper_measured": _l([fl[1], fr[1]]), "tcp_pose": {"left": _l(r.get_left_tcp_pose()), "right": _l(r.get_right_tcp_pose())},
               "head": {"mug_px": int(len(xs)), "mug_bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None}}
        self.lf.write(json.dumps(lab) + "\n")
        self.lf.flush()

    def reset(self, seed):
        self.e.get_obs()
        json.dump({str(k): v for k, v in sorted(entity_map(self.e).items())}, open(f"{self.out}/labels/entities_{self.tag}.json", "w"))
        self._write(0)
        self.k, self.last_sig = 0, self._sig()
        self._log("reset")

    def frame(self, why, force=False):
        if self.k + 1 >= self.max_kf:
            return
        sig = self._sig()
        if not force and self.last_sig is not None and np.array_equal(sig, self.last_sig):
            return
        self.e.get_obs()                                 # renders the pictures of this state once
        self.k += 1
        self.segment = why
        self._write(10 * self.k)
        self.last_sig = sig
        self._log(why)

    def _log(self, why):
        self.log.append({"step": 10 * self.k, "why": why, "plan_success": bool(self.e.plan_success)})

    def dwell(self, n_kf, why="dwell"):
        for _ in range(int(n_kf)):
            for _ in range(self.cad):
                self.e.scene.step()
            self.e._update_render()
            self.frame(why, force=True)

    def close(self):
        if self.lf is not None:
            self.lf.close()
            self.lf = None


def run_episode(w, rec, ep):
    if ep["kind"] == "expert":
        e = w._env
        out = [D1S.seg(e, rec, "task expert", lambda: e.play_once())]
        rec.dwell(ep.get("dwell_kf", 2))
        return out
    return D1S.run_scenario(w, rec, ep)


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
            rec = P2Recorder(out, w, plan["cadence_physics_steps"], plan["max_keyframes"], f"{ep['task']}_seed{ep['seed']}_ep{i:02d}")
            rec.reset(ep["seed"])
            e.save_freq = plan["cadence_physics_steps"]
            e._take_picture = lambda: rec.frame("motion")
            res["segments"] = run_episode(w, rec, ep)
            res["keyframes"] = rec.k + 1
            res["segments_executed"] = [sum(1 for x in res["segments"] if x.get("executed")), sum(1 for x in res["segments"] if "executed" in x)]
            json.dump(rec.log, open(f"{out}/scenario_log/log_{rec.tag}.json", "w"))
        except Exception as ex:  # noqa: BLE001   recorded, never retried in this run
            res.update(error=f"{type(ex).__name__}: {ex}"[:300], traceback=traceback.format_exc()[-1500:])
        finally:
            if rec is not None:
                rec.close()
        res["wall_s"] = round(time.time() - t0, 1)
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
