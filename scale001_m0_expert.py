#!/usr/bin/env python3
"""SCALE001-M0, simulator half: the task's OWN scripted expert on declared development seeds, and a hold-position
probe of simulator step time. Runs INSIDE the isolated simulator image (RoboTwin + the pinned LeRobot integration).
Installation and feasibility check; not a benchmark result.

  python scale001_m0_expert.py expert <out.jsonl> <task,task,...> <seed,seed,...>
  python scale001_m0_expert.py probe  <out.jsonl> <task,task,...> <seed> [steps=50]
  python scale001_m0_expert.py eligibility <out.jsonl> <task,task,...> <seed,seed,...>   official test-mode expert check

expert  the procedure of RoboTwin's script/collect_data.py for one seed: setup_demo(now_ep_num, seed, **args),
        play_once(), success = plan_success and check_success(), close_env(). The setup arguments are those the
        pinned LeRobot integration builds for the demo_clean setting. Each (task, seed) is run once; an exception is
        recorded as a failure with its type, never retried.
probe   the pinned LeRobot gym wrapper (the path a policy uses): reset(seed), then `steps` steps commanding the
        current joint positions. Measures reset time and per-step time (physics, control and camera rendering).
        No policy is involved and the outcome is not a task result."""
import json
import os
import resource
import sys
import time
import traceback


def gpu_mib():
    import torch
    return {"torch_max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1), "torch_reserved_mib": round(torch.cuda.memory_reserved() / 2 ** 20, 1)} if torch.cuda.is_available() else {}


def rss_mib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def expert(out, tasks, seeds):
    from lerobot.sim.integrations import robotwin as RT
    with open(out, "a") as f:
        for task in tasks:
            kwargs = RT._load_robotwin_setup_kwargs(task)
            kwargs.update(need_plan=True, save_data=False, render_freq=0)
            for i, seed in enumerate(seeds):
                env, rec, t0 = RT._load_robotwin_task(task)(), {"mode": "expert", "task": task, "seed": seed}, time.time()
                try:
                    env.setup_demo(now_ep_num=i, seed=seed, **kwargs)
                    rec["setup_s"] = round(time.time() - t0, 2)
                    t1 = time.time()
                    env.play_once()
                    rec["play_s"] = round(time.time() - t1, 2)
                    rec["plan_success"], rec["check_success"] = bool(env.plan_success), bool(env.check_success())
                    rec["success"] = rec["plan_success"] and rec["check_success"]
                except Exception as e:  # noqa: BLE001  recorded, not retried
                    rec.update(success=False, error=f"{type(e).__name__}: {e}"[:300], traceback=traceback.format_exc()[-800:])
                finally:
                    try:
                        env.close_env()
                    except Exception as e:  # noqa: BLE001
                        rec["close_error"] = f"{type(e).__name__}: {e}"[:200]
                rec.update(wall_s=round(time.time() - t0, 2), cpu_rss_max_mib=rss_mib(), **gpu_mib())
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(task, seed, rec.get("success"), rec.get("error", ""), f"{rec['wall_s']}s", flush=True)


def eligibility(out, tasks, seeds):
    """The official expert check of script/eval_policy.py in TEST MODE (is_test=True): kept iff plan_success and
    check_success(); UnStableError and other exceptions are separate rejection classes. Each (task, seed) once."""
    from envs.utils.create_actor import UnStableError
    from lerobot.sim.integrations import robotwin as RT
    with open(out, "a") as f:
        for task in tasks:
            kwargs = RT._load_robotwin_setup_kwargs(task)
            kwargs.update(render_freq=0)
            for i, seed in enumerate(seeds):
                env, rec, t0 = RT._load_robotwin_task(task)(), {"mode": "eligibility_test_mode", "task": task, "seed": seed}, time.time()
                try:
                    env.setup_demo(now_ep_num=i, seed=seed, is_test=True, **kwargs)
                    env.play_once()
                    rec["plan_success"], rec["check_success"] = bool(env.plan_success), bool(env.check_success())
                    rec["class"] = "eligible" if rec["plan_success"] and rec["check_success"] else ("rejected: motion-planning failure" if not rec["plan_success"] else "rejected: task-check failure")
                except UnStableError as e:
                    rec.update({"class": "rejected: unstable scene", "error": str(e)[:200]})
                except Exception as e:  # noqa: BLE001
                    rec.update({"class": "rejected: other error", "error": f"{type(e).__name__}: {e}"[:300]})
                finally:
                    try:
                        env.close_env()
                    except Exception:  # noqa: BLE001
                        pass
                rec["wall_s"] = round(time.time() - t0, 2)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(task, seed, rec["class"], flush=True)


def probe(out, tasks, seed, steps=50, height=None, width=None):
    import numpy as np
    from lerobot.sim.integrations import robotwin as RT
    with open(out, "a") as f:
        for task in tasks:
            rec, t0 = {"mode": "probe", "task": task, "seed": seed, "steps": int(steps), "height": int(height or RT.DEFAULT_CAMERA_H), "width": int(width or RT.DEFAULT_CAMERA_W)}, time.time()
            try:
                env = RT.RoboTwinEnv(task_name=task, episode_index=0, n_envs=1, camera_names=list(RT.ROBOTWIN_CAMERA_NAMES), observation_height=int(height or RT.DEFAULT_CAMERA_H), observation_width=int(width or RT.DEFAULT_CAMERA_W),
                                     episode_length=RT.DEFAULT_EPISODE_LENGTH, action_mode="joint")
                obs, _ = env.reset(seed=seed)
                rec["reset_s"] = round(time.time() - t0, 2)
                rec["observation_keys"] = {k: (list(v.shape) if hasattr(v, "shape") else ({kk: list(vv.shape) for kk, vv in v.items()} if isinstance(v, dict) else type(v).__name__)) for k, v in obs.items()}
                rec["action_space"] = str(env.action_space)[:160]
                state = next(np.asarray(v, dtype=np.float32) for k, v in obs.items() if not isinstance(v, dict) and getattr(v, "ndim", 0) == 1)
                dt = []
                for _ in range(int(steps)):
                    t = time.perf_counter()
                    obs, reward, terminated, truncated, info = env.step(state.copy())
                    dt.append(time.perf_counter() - t)
                    if terminated or truncated:
                        break
                dt.sort()
                rec.update(steps_done=len(dt), step_s_median=round(dt[len(dt) // 2], 4), step_s_p90=round(dt[int(0.9 * (len(dt) - 1))], 4), step_s_max=round(dt[-1], 4), is_success_at_end=bool(info.get("is_success", False)))
                env.close()
            except Exception as e:  # noqa: BLE001
                rec.update(error=f"{type(e).__name__}: {e}"[:300], traceback=traceback.format_exc()[-1200:])
            rec.update(wall_s=round(time.time() - t0, 2), cpu_rss_max_mib=rss_mib(), **gpu_mib())
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print("probe", task, rec.get("step_s_median"), rec.get("error", ""), flush=True)


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if "=" not in x]
    kw = dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x)
    os.chdir(os.environ.get("ROBOTWIN_ROOT", os.getcwd()))
    if len(a) == 4 and a[0] == "expert":
        expert(a[1], a[2].split(","), [int(s) for s in a[3].split(",")])
    elif len(a) == 4 and a[0] == "eligibility":
        eligibility(a[1], a[2].split(","), [int(s) for s in a[3].split(",")])
    elif len(a) == 4 and a[0] == "probe":
        probe(a[1], a[2].split(","), int(a[3]), **kw)
    else:
        sys.exit(__doc__)
