#!/usr/bin/env python3
"""SCALE001-M1-A: simulator determinism check. Replays a recorded action sequence open-loop on the same seed through the
pinned LeRobot RoboTwin wrapper (OptiX applied as declared) and saves every returned state and a head-camera hash.
Run twice in separate processes; compare with `compare`. No policy is involved.

  python scale001_m1a_replay.py run <steps.jsonl> <task> <seed> <out.json>
  python scale001_m1a_replay.py compare <a.json> <b.json>"""
import hashlib
import json
import os
import sys


def run(steps_path, task, seed, out):
    import numpy as np
    import sapien
    import sapien.render as R
    _r = R.set_ray_tracing_denoiser
    R.set_ray_tracing_denoiser = sapien.render.set_ray_tracing_denoiser = lambda name: _r("optix")
    os.chdir(os.environ["ROBOTWIN_ROOT"])
    from lerobot.sim.integrations import robotwin as RT
    acts = [s["action"] for s in map(json.loads, open(steps_path)) if "action" in s]
    env = RT.RoboTwinEnv(task_name=task, episode_index=0, n_envs=1, episode_length=RT.DEFAULT_EPISODE_LENGTH, action_mode="joint")
    obs, _ = env.reset(seed=int(seed))
    rec = {"task": task, "seed": int(seed), "states": [np.asarray(obs["agent_pos"]).tolist()], "head_sha": [hashlib.sha256(np.asarray(obs["pixels"]["head_camera"]).tobytes()).hexdigest()[:16]], "success": []}
    for a in acts:
        obs, r, term, trunc, info = env.step(np.asarray(a, dtype=np.float32))
        rec["states"].append(np.asarray(obs["agent_pos"]).tolist())
        rec["head_sha"].append(hashlib.sha256(np.asarray(obs["pixels"]["head_camera"]).tobytes()).hexdigest()[:16])
        rec["success"].append(bool(info.get("is_success", False)))
        if term or trunc:
            break
    env.close()
    json.dump(rec, open(out, "w"))
    print("replayed", len(rec["states"]) - 1, "steps; success at end", rec["success"][-1] if rec["success"] else None)


def compare(a, b):
    import numpy as np
    A, B = json.load(open(a)), json.load(open(b))
    n = min(len(A["states"]), len(B["states"]))
    d = [float(np.max(np.abs(np.asarray(A["states"][i]) - np.asarray(B["states"][i])))) for i in range(n)]
    first = next((i for i, x in enumerate(d) if x != 0.0), None)
    print(json.dumps({"steps_compared": n - 1, "state_bitwise_identical_all_steps": first is None, "first_differing_step": first, "max_state_diff": max(d),
                      "head_image_identical_steps": sum(x == y for x, y in zip(A["head_sha"], B["head_sha"])), "of": n, "success_sequences_equal": A["success"] == B["success"]}))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 5 and a[0] == "run":
        run(*a[1:])
    elif len(a) == 3 and a[0] == "compare":
        compare(*a[1:])
    else:
        sys.exit(__doc__)
