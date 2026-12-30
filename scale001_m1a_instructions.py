#!/usr/bin/env python3
"""SCALE001-M1-A: deterministic training-supported instructions (and expert eligibility) for declared (task, seed) pairs.
Runs INSIDE the simulator image, with OptiX applied as declared.

  python scale001_m1a_instructions.py <out.json> <task,task,...> <seed,seed,...>

Per pair, exactly RoboTwin's own evaluation procedure (script/eval_policy.py): setup_demo(seed, is_test=True),
play_once() -> episode information, plan_success and check_success (eligibility, supplementary metadata only),
close_env(). The instruction is then generated with RoboTwin's generator (description/utils/generate_episode_instructions)
from that episode information, using the SEEN templates and seen object descriptions, which is what every training
episode of these tasks uses. The generator draws with Python's `random`; it is seeded with the string
'scale001|<task>|<seed>' so the instruction is reproducible, and the first generated description is taken. No policy
result is involved. A pair whose expert run raises gets no instruction and is reported, never given a fallback."""
import json
import os
import random
import sys
import time

import sapien
import sapien.render as R

_r = R.set_ray_tracing_denoiser
R.set_ray_tracing_denoiser = sapien.render.set_ray_tracing_denoiser = lambda name: _r("optix")


def main(out, tasks, seeds):
    os.chdir(os.environ["ROBOTWIN_ROOT"])
    sys.path.insert(0, os.path.join(os.environ["ROBOTWIN_ROOT"], "description", "utils"))
    from envs.utils.create_actor import UnStableError
    from generate_episode_instructions import generate_episode_descriptions
    from lerobot.sim.integrations import robotwin as RT
    res = {"generator": "description/utils/generate_episode_instructions.generate_episode_descriptions, 'seen'", "rng": "random.seed('scale001|<task>|<seed>'); first description", "pairs": {}}
    for task in tasks:
        kwargs = RT._load_robotwin_setup_kwargs(task)
        kwargs.update(render_freq=0)
        for i, seed in enumerate(seeds):
            env, rec, t0 = RT._load_robotwin_task(task)(), {"task": task, "seed": seed}, time.time()
            try:
                env.setup_demo(now_ep_num=i, seed=seed, is_test=True, **kwargs)
                info = env.play_once()
                rec["plan_success"], rec["check_success"] = bool(env.plan_success), bool(env.check_success())
                rec["expert_class"] = "eligible" if rec["plan_success"] and rec["check_success"] else ("rejected: motion-planning failure" if not rec["plan_success"] else "rejected: task-check failure")
                params = (info or {}).get("info", {}) if isinstance(info, dict) else {}
                rec["episode_params"] = params
                random.seed(f"scale001|{task}|{seed}")
                d = generate_episode_descriptions(task, [params])
                seen = (d[0].get("seen") if d else None) or []
                rec["candidates"] = len(seen)
                rec["instruction"] = seen[0] if seen else None
            except UnStableError as e:
                rec.update(expert_class="rejected: unstable scene", instruction=None, error=str(e)[:200])
            except Exception as e:  # noqa: BLE001
                rec.update(expert_class="rejected: other error", instruction=None, error=f"{type(e).__name__}: {e}"[:300])
            finally:
                try:
                    env.close_env()
                except Exception:  # noqa: BLE001
                    pass
            rec["wall_s"] = round(time.time() - t0, 1)
            res["pairs"][f"{task}|{seed}"] = rec
            print(task, seed, rec["expert_class"], "|", rec.get("instruction"), flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2].split(","), [int(s) for s in sys.argv[3].split(",")])
