#!/usr/bin/env python3
"""SCALE001-M3-P1: RGB-D SENSOR RECORDER (simulator side), installed next to the M3 runtime sidecar and the
evaluation-only privileged recorder. A declared AGENT sensor extension: it never changes what the server replies to
the evaluator (pi0.5 keeps its RGB-only interface) and draws no random numbers.

After every environment step (and after reset) the task's get_obs() has already rendered and captured the pictures of
the three policy cameras. At keyframes this recorder READS those same pictures (no second render, no new
take_picture) and writes two strictly separate record streams:

  P1_SENSOR_DIR  (runtime-legitimate: may be given to a capability)
    sensor_<task>_seed<seed>_ep<NN>/s<step>.npz
      rgb_<cam>    (240, 320, 3) uint8  RoboTwin get_rgb(): exactly the policy's image of this step
      depth_<cam>  (240, 320) float32   METRES, optical-axis depth (camera z, not Euclidean range), from RoboTwin
                                        get_depth() (= -Position.z, mm) / 1000; 0.0 = no measurement (no geometry
                                        under the pixel: RoboTwin multiplies by the colour alpha)
      K_<cam> (3,3), E_<cam> (3,4) world->camera OpenCV, c2w_gl_<cam> (4,4)   RoboTwin get_config() of this step
      step ()

  P1_LABEL_DIR   (EVALUATION ONLY: never mounted into a capability or coding-agent sandbox)
    label_<task>_seed<seed>_ep<NN>.jsonl   one line per keyframe:
      mug pose [x y z qw qx qy qz], mug model id and asset scale/centre, rack pose, mug functional points (handle) and
      rack functional point, per camera: mug / rack pixel counts and mug pixel bounding box from the simulator's actor
      segmentation (Segmentation picture, channel 1 = entity per_scene_id), and the packed mug mask
    mask_<task>_seed<seed>_ep<NN>/s<step>.npz   mug_<cam> packed boolean masks

Keyframes: step 0 and every P1_EVERY steps (default 20). Episodes of the server process listed in P1_RECORD_EPISODES
(comma list of 0-based episode indices within this process; default all) are recorded; others are not touched at all
(used by the integrity test: recorder off vs on)."""
import json
import os

import numpy as np

CAMS = ("head_camera", "left_camera", "right_camera")


def _l(a):
    return np.asarray(a, dtype=np.float64).round(6).tolist()


class RGBD:
    def __init__(self, sensor_dir, label_dir, every=20, episodes=None):
        self.sdir, self.ldir, self.every, self.only = sensor_dir, label_dir, int(every), episodes
        self.n, self.on, self.lf, self.tag = -1, False, None, None
        os.makedirs(sensor_dir, exist_ok=True)
        os.makedirs(label_dir, exist_ok=True)

    def _close(self):
        if self.lf is not None:
            self.lf.close()
            self.lf = None

    def on_reset(self, env, seed):
        self._close()
        self.n += 1
        self.on = self.only is None or self.n in self.only
        if not self.on:
            return
        self.tag = f"{env.task_name}_seed{int(seed)}_ep{self.n:02d}"
        os.makedirs(f"{self.sdir}/sensor_{self.tag}", exist_ok=True)
        os.makedirs(f"{self.ldir}/mask_{self.tag}", exist_ok=True)
        self.lf = open(f"{self.ldir}/label_{self.tag}.jsonl", "w")
        self.record(env, 0)

    def record(self, env, step):
        if not self.on or step % self.every:
            return
        e = env._env
        cams = e.cameras
        cfg, rgb, depth = cams.get_config(), cams.get_rgb(), cams.get_depth()   # read-only accessors of the pictures already taken
        out = {"step": np.asarray(step)}
        for c in CAMS:
            out[f"rgb_{c}"] = np.asarray(rgb[c]["rgb"], np.uint8)
            out[f"depth_{c}"] = (np.asarray(depth[c]["depth"], np.float64) / 1000.0).astype(np.float32)
            out[f"K_{c}"], out[f"E_{c}"], out[f"c2w_gl_{c}"] = (np.asarray(cfg[c][k], np.float64) for k in ("intrinsic_cv", "extrinsic_cv", "cam2world_gl"))
        np.savez_compressed(f"{self.sdir}/sensor_{self.tag}/s{step:04d}.npz", **out)
        # ---------------- evaluation-only labels
        cam_obj = {"head_camera": None, "left_camera": cams.left_camera, "right_camera": cams.right_camera}
        for cam, name in zip(cams.static_camera_list, cams.static_camera_name):
            if name == "head_camera":
                cam_obj[name] = cam
        mug, rack = getattr(e, "mug", None), getattr(e, "rack", None)        # absent in other tasks (absent-object scenes)
        mug_id = mug.actor.per_scene_id if mug is not None else -1
        rack_id = rack.actor.per_scene_id if rack is not None else -1
        pose = lambda a: _l(list(a.get_pose().p) + list(a.get_pose().q)) if a is not None else None  # noqa: E731
        lab = {"step": step, "task": env.task_name, "mug_present": mug is not None, "mug_pose": pose(mug), "rack_pose": pose(rack),
               "mug_model_id": int(e.mug_id) if mug is not None else None, "mug_functional_points": self._fps(mug) if mug is not None else [],
               "rack_functional_points": self._fps(rack) if rack is not None else [], "cams": {}}
        masks = {}
        for c in CAMS:
            seg = np.asarray(cam_obj[c].get_picture("Segmentation"))[..., 1]
            m = seg == mug_id
            ys, xs = np.nonzero(m)
            lab["cams"][c] = {"mug_px": int(m.sum()), "rack_px": int((seg == rack_id).sum()),
                              "mug_bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None}
            masks[f"mug_{c}"] = np.packbits(m)
        np.savez_compressed(f"{self.ldir}/mask_{self.tag}/s{step:04d}.npz", **masks)
        self.lf.write(json.dumps(lab) + "\n")
        self.lf.flush()

    @staticmethod
    def _fps(actor):
        out = []
        for i in range(4):                                   # as scale001_priv_recorder_b2b._functional_points
            try:
                out.append(_l(np.asarray(actor.get_functional_point(i, "pose").p)))
            except Exception:
                break
        return out


def install(RT, sensor_dir, label_dir):
    every = int(os.environ.get("P1_EVERY", "20"))
    eps = os.environ.get("P1_RECORD_EPISODES")
    rec = RGBD(sensor_dir, label_dir, every, None if not eps else {int(x) for x in eps.split(",")})
    _reset, _step, _close = RT.RoboTwinEnv.reset, RT.RoboTwinEnv.step, RT.RoboTwinEnv.close

    def reset(self, seed=None, **kw):
        res = _reset(self, seed=seed, **kw)
        rec.on_reset(self, self.episode_index - self._reset_stride if seed is None else seed)
        return res

    def step(self, action):
        res = _step(self, action)
        rec.record(self, self._step_count)
        return res

    def close(self):
        rec._close()
        return _close(self)

    RT.RoboTwinEnv.reset, RT.RoboTwinEnv.step, RT.RoboTwinEnv.close = reset, step, close
    import atexit
    atexit.register(rec._close)
    return rec
