#!/usr/bin/env python3
"""SCALE001-M0 renderer diagnostic (bounded). Runs INSIDE the isolated simulator image. No policy, no task result.

  python scale001_m0_render_diag.py oidn  <out.json>                         ask the bundled OIDN for its own device error
  python scale001_m0_render_diag.py scene <out_dir> <task> <seed> <mode>     mode: standard | none | optix

scene   Builds the task's scene through the pinned LeRobot wrapper exactly as an evaluation would (same geometry,
        lighting, cameras, resolution, 32 samples per pixel, path depth 8). The ONLY difference between modes is the
        ray-tracing denoiser: `standard` leaves RoboTwin's own call (denoiser "oidn") untouched; `none` and `optix`
        replace the argument of that one call in this process only. Nothing in the image or the pipeline is changed.
        Saves the first observation (three cameras side by side), renders the static scene 20 more times for timing,
        and reports a no-reference noise measure: the mean absolute difference between each image and its 3x3 median
        (higher = grainier), and the mean absolute difference between two consecutive renders of the unchanged scene
        (sampling noise that survives into the output)."""
import ctypes
import glob
import json
import os
import sys
import time


def oidn(out):
    import sapien
    d = os.path.join(os.path.dirname(sapien.__file__), "oidn_library")
    rec = {"sapien": sapien.__version__, "oidn_files": sorted(os.path.basename(p) for p in glob.glob(d + "/*")), "devices": {}}
    ctypes.CDLL(os.path.join(d, "libOpenImageDenoise_core.so.2.0.1"), mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(os.path.join(d, "libOpenImageDenoise.so.2.0.1"), mode=ctypes.RTLD_GLOBAL)
    lib.oidnNewDevice.restype, lib.oidnNewDevice.argtypes = ctypes.c_void_p, [ctypes.c_int]
    lib.oidnCommitDevice.argtypes = [ctypes.c_void_p]
    lib.oidnGetDeviceError.restype, lib.oidnGetDeviceError.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)]
    lib.oidnReleaseDevice.argtypes = [ctypes.c_void_p]
    for name, code in (("default", 0), ("cpu", 1), ("cuda", 3)):               # OIDNDeviceType in OIDN 2.0
        msg = ctypes.c_char_p()
        dev = lib.oidnNewDevice(code)
        if dev:
            lib.oidnCommitDevice(dev)
        err = lib.oidnGetDeviceError(dev, ctypes.byref(msg))
        rec["devices"][name] = {"handle_created": bool(dev), "error_code": int(err), "error_message": (msg.value or b"").decode(errors="replace")}
        if dev:
            lib.oidnReleaseDevice(dev)
    json.dump(rec, open(out, "w"), indent=1)
    print(json.dumps(rec, indent=1))


def scene(out_dir, task, seed, mode):
    import numpy as np
    import sapien
    import sapien.render as R
    import torch
    from PIL import Image
    from scipy.ndimage import median_filter
    os.chdir(os.environ["ROBOTWIN_ROOT"])
    if mode != "standard":                                                  # replace the argument of RoboTwin's one call, in this process only
        real = R.set_ray_tracing_denoiser
        R.set_ray_tracing_denoiser = lambda name: real(mode)
        sapien.render.set_ray_tracing_denoiser = R.set_ray_tracing_denoiser
    from lerobot.sim.integrations import robotwin as RT
    env = RT.RoboTwinEnv(task_name=task, episode_index=0, n_envs=1, camera_names=list(RT.ROBOTWIN_CAMERA_NAMES), observation_height=RT.DEFAULT_CAMERA_H, observation_width=RT.DEFAULT_CAMERA_W,
                         episode_length=RT.DEFAULT_EPISODE_LENGTH, action_mode="joint")
    t0 = time.time()
    obs, _ = env.reset(seed=int(seed))
    rec = {"task": task, "seed": int(seed), "mode": mode, "denoiser_in_effect": R.get_ray_tracing_denoiser(), "samples_per_pixel": R.get_ray_tracing_samples_per_pixel(), "path_depth": R.get_ray_tracing_path_depth(),
           "shader_dir": R.get_camera_shader_dir(), "reset_s": round(time.time() - t0, 2), "sapien": sapien.__version__}
    cams = list(RT.ROBOTWIN_CAMERA_NAMES)
    first = {c: np.asarray(obs["pixels"][c]).astype(np.float32) for c in cams}
    Image.fromarray(np.concatenate([first[c].astype(np.uint8) for c in cams], axis=1)).save(os.path.join(out_dir, f"{task}_{seed}_{mode}.png"))
    np.savez_compressed(os.path.join(out_dir, f"{task}_{seed}_{mode}.npz"), **{c: first[c].astype(np.uint8) for c in cams})
    dt, again = [], None
    for i in range(20):
        t = time.perf_counter()
        o = env._get_obs()
        dt.append(time.perf_counter() - t)
        if i == 0:
            again = {c: np.asarray(o["pixels"][c]).astype(np.float32) for c in cams}
    dt.sort()
    rec["render_three_cameras_s"] = {"median": round(dt[10], 4), "min": round(dt[0], 4), "max": round(dt[-1], 4)}
    rec["grain_vs_3x3_median"] = {c: round(float(np.abs(first[c] - median_filter(first[c], size=(3, 3, 1))).mean()), 3) for c in cams}
    rec["difference_between_two_renders"] = {c: round(float(np.abs(first[c] - again[c]).mean()), 3) for c in cams}
    rec["mean_brightness"] = {c: round(float(first[c].mean()), 1) for c in cams}
    rec["torch_max_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    env.close()
    json.dump(rec, open(os.path.join(out_dir, f"{task}_{seed}_{mode}.json"), "w"), indent=1)
    print(json.dumps(rec))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "oidn":
        oidn(a[1])
    elif len(a) == 5 and a[0] == "scene" and a[4] in ("standard", "none", "optix"):
        scene(*a[1:])
    else:
        sys.exit(__doc__)
