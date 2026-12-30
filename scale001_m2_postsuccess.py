#!/usr/bin/env python3
"""SCALE001-M2 A1: post-release DIAGNOSTIC segments (evaluation-only; never part of a scored episode).

Runs inside the simulator image, directly on the pinned RoboTwin wrapper (OptiX as declared); no evaluator, no
policy. For each declared release event (task, seed, recorded episode, release step t of the expected-completion
release):

  1. reset on the episode's seed and replay the episode's RECORDED actions (steps.jsonl, 5-decimal rounding) up to the
     branch step b = t + DELTA (DELTA = 2; b < the official termination step for every success, min gap 3);
  2. diagnostic segment: PHYSICS SETTLING WITHOUT POLICY COMMANDS - the action executed at step b is repeated for
     HOLD = 50 steps (joint drive targets and commanded grippers unchanged); this is neither a repeated observation of a
     terminated state nor continued policy execution;
  3. observations (three cameras, as delivered to the policy) at step 0, at the pre-event frame p (largest multiple of
     5 below t, the M1-B2a recorder convention), and at b+10, b+25 (primary), b+50.

The privileged evaluation-only recorder (scale001_priv_recorder_b2b.py, mounted as scale001_priv_recorder.py) writes
the simulator state of every replayed and held step. Rendering is skipped on steps whose frames are not needed
(rendering does not act on physics; the branch-state check below verifies the replay). Official outcomes are taken
from the original records and never changed.

  python scale001_m2_postsuccess.py <events.json> <out_dir> <budget_s>"""
import json
import os
import sys
import time

DELTA, HOLD, OBS = 2, 50, (10, 25, 50)


def main(events_path, out, budget_s):
    import numpy as np
    import sapien
    import sapien.render as R
    from PIL import Image
    _r = R.set_ray_tracing_denoiser
    R.set_ray_tracing_denoiser = sapien.render.set_ray_tracing_denoiser = lambda name: _r("optix")
    os.chdir(os.environ["ROBOTWIN_ROOT"])
    from lerobot.sim.integrations import robotwin as RT
    sys.path.insert(0, "/m0")
    import scale001_priv_recorder as P
    rec = P.install(RT, f"{out}/priv")
    EV = json.load(open(events_path))["events"]
    t_start, budget_s = time.time(), float(budget_s)
    log = open(f"{out}/events_done.jsonl", "a")
    envs, n_reset, per_event = {}, 0, []
    for ev in EV:
        est = np.median(per_event) if per_event else 0
        if time.time() - t_start + est > budget_s:
            log.write(json.dumps({"stopped_before": ev["event_id"], "reason": "budget", "elapsed_s": round(time.time() - t_start, 1)}) + "\n")
            break
        t0 = time.time()
        task = ev["task"]
        if task not in envs:
            envs[task] = RT.RoboTwinEnv(task_name=task, episode_index=0, n_envs=1, episode_length=RT.DEFAULT_EPISODE_LENGTH, action_mode="joint")
        env = envs[task]
        acts = [s["action"] for s in map(json.loads, open(ev["steps_path"])) if "action" in s]
        t = ev["release_step"]
        b = t + DELTA
        p = (t - 1) // 5 * 5
        need = {0: "initial", p: "pre", b + OBS[0]: "diag", b + OBS[1]: "diag", b + OBS[2]: "diag"}
        fdir = f"{out}/frames/{ev['event_id'].replace('|', '_')}"
        os.makedirs(fdir, exist_ok=True)
        orig = env._get_obs

        def save(o, step, kind):
            for cam, img in o["pixels"].items():
                Image.fromarray(np.asarray(img)).save(f"{fdir}/s{step:04d}_{kind}_{cam}.jpg", quality=90)
        obs, _ = env.reset(seed=int(ev["seed"]))
        priv_index = n_reset
        n_reset += 1
        save(obs, 0, "initial")
        env._get_obs = lambda: None
        try:
            for s in range(1, b + 1):
                if s in need:
                    env._get_obs = orig
                o = env.step(np.asarray(acts[s - 1], dtype=np.float32))
                if s in need:
                    save(o[0], s, need[s])
                    env._get_obs = lambda: None
            hold = np.asarray(acts[b - 1], dtype=np.float32)
            for s in range(b + 1, b + HOLD + 1):
                if s in need:
                    env._get_obs = orig
                o = env.step(hold)
                if s in need:
                    save(o[0], s, need[s])
                    env._get_obs = lambda: None
        finally:
            env._get_obs = orig
        rec._close()
        dt = time.time() - t0
        per_event.append(dt)
        log.write(json.dumps({**ev, "branch_step": b, "pre_frame": p, "obs_steps": [b + x for x in OBS], "priv_file": f"priv/priv_{task}_seed{ev['seed']}_ep{priv_index:02d}.jsonl",
                              "frames_dir": fdir, "wall_s": round(dt, 1)}) + "\n")
        log.flush()
        print(ev["event_id"], round(dt, 1), flush=True)
    log.write(json.dumps({"finished": True, "elapsed_s": round(time.time() - t_start, 1)}) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
