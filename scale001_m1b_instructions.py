#!/usr/bin/env python3
"""SCALE001-M1-B: benchmark-construction tool (evaluator side; never a runtime agent input). Runs INSIDE the simulator image.

  python scale001_m1b_instructions.py instructions <out.json> <task,...> <seed,...>    STATIC: instructions only
  python scale001_m1b_instructions.py eligibility  <out.json> <task,...> <seed,...>    REAL expert run: supplementary metadata

instructions  setup_demo(seed, is_test=True), then the task's own play_once() with the robot's motion call (`move`)
              replaced by a no-op, so NOTHING moves and every value the expert records (object model, colour name, arm
              side) is read from the untouched initial scene. Episode parameters are then filled into RoboTwin's SEEN
              templates by its own generator, Python random seeded with 'scale001|<task>|<seed>', first description.
              Independent of expert success by construction. Each pair in a fresh environment instance; no files written.
eligibility   the official RoboTwin evaluation procedure: setup_demo(seed, is_test=True), real play_once(), kept iff
              plan_success and check_success(). Reported as supplementary metadata, never a filter, never shown to a
              runtime agent."""
import hashlib
import json
import os
import random
import sys
import time

import sapien
import sapien.render as R

_r = R.set_ray_tracing_denoiser
R.set_ray_tracing_denoiser = sapien.render.set_ray_tracing_denoiser = lambda name: _r("optix")


MOTION_CALLS = ("move", "grasp_actor", "place_actor", "move_by_displacement", "move_to_pose", "back_to_origin", "open_gripper", "close_gripper")


def _setup(RT, task, i, seed):
    kwargs = RT._load_robotwin_setup_kwargs(task)
    kwargs.update(render_freq=0)
    env = RT._load_robotwin_task(task)()
    env.setup_demo(now_ep_num=i, seed=seed, is_test=True, **kwargs)
    return env


def instructions(out, tasks, seeds):
    sys.path.insert(0, os.path.join(os.environ["ROBOTWIN_ROOT"], "description", "utils"))
    from generate_episode_instructions import generate_episode_descriptions
    from lerobot.sim.integrations import robotwin as RT
    res = {"kind": "STATIC instruction manifest (no expert motion)", "generator": "RoboTwin generate_episode_descriptions, seen templates", "rng": "random.seed('scale001|<task>|<seed>'); first description", "pairs": {}}
    for task in tasks:
        for i, seed in enumerate(seeds):
            rec, t0 = {"task": task, "seed": seed}, time.time()
            env = _setup(RT, task, i, seed)
            q0 = [round(float(x), 6) for x in env.get_obs()["joint_action"]["vector"]]
            for name in MOTION_CALLS:                            # no motion and no motion-target computation: the scene stays as set up
                setattr(env, name, (lambda *a, **k: None) if name == "move" else (lambda *a, **k: (None, [])))
            try:
                info = env.play_once()
                params = (info or {}).get("info", {}) if isinstance(info, dict) else {}
                q1 = [round(float(x), 6) for x in env.get_obs()["joint_action"]["vector"]]
                rec["robot_unmoved"] = q0 == q1
                rec["episode_params"] = params
                random.seed(f"scale001|{task}|{seed}")
                d = generate_episode_descriptions(task, [params], max_descriptions=1)
                seen = (d[0].get("seen") if d else None) or []
                rec["instruction"] = seen[0] if seen else None
            except Exception as e:  # noqa: BLE001
                rec.update(instruction=None, error=f"{type(e).__name__}: {e}"[:300])
            finally:
                try:
                    env.close_env()
                except Exception:  # noqa: BLE001
                    pass
            rec["wall_s"] = round(time.time() - t0, 1)
            res["pairs"][f"{task}|{seed}"] = rec
            print(task, seed, rec.get("robot_unmoved"), "|", rec.get("instruction"), rec.get("error", ""), flush=True)
    res["sha256_of_instructions"] = hashlib.sha256(json.dumps({k: v["instruction"] for k, v in sorted(res["pairs"].items())}).encode()).hexdigest()
    json.dump(res, open(out, "w"), indent=1)


def eligibility(out, tasks, seeds):
    from envs.utils.create_actor import UnStableError
    from lerobot.sim.integrations import robotwin as RT
    res = {"kind": "expert eligibility (official procedure); supplementary metadata only", "pairs": {}}
    for task in tasks:
        for i, seed in enumerate(seeds):
            rec, t0, env = {"task": task, "seed": seed}, time.time(), None
            try:
                env = _setup(RT, task, i, seed)
                env.play_once()
                rec["plan_success"], rec["check_success"] = bool(env.plan_success), bool(env.check_success())
                rec["class"] = "eligible" if rec["plan_success"] and rec["check_success"] else ("rejected: motion-planning failure" if not rec["plan_success"] else "rejected: task-check failure")
            except UnStableError as e:
                rec.update({"class": "rejected: unstable scene", "error": str(e)[:200]})
            except Exception as e:  # noqa: BLE001
                rec.update({"class": "rejected: other error", "error": f"{type(e).__name__}: {e}"[:300]})
            finally:
                try:
                    env and env.close_env()
                except Exception:  # noqa: BLE001
                    pass
            rec["wall_s"] = round(time.time() - t0, 1)
            res["pairs"][f"{task}|{seed}"] = rec
            print(task, seed, rec["class"], flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    os.chdir(os.environ["ROBOTWIN_ROOT"])
    if len(a) == 4 and a[0] in ("instructions", "eligibility"):
        {"instructions": instructions, "eligibility": eligibility}[a[0]](a[1], a[2].split(","), [int(s) for s in a[3].split(",")])
    else:
        sys.exit(__doc__)
