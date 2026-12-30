#!/usr/bin/env python3
"""SCALE001-M1-B2a instrumentation integrity: replay one recorded action sequence open-loop on the same seed through
the pinned RoboTwin wrapper (OptiX as declared), with the privileged recorder OFF or ON, in separate processes.
Saves per step the returned 14-D state, SHA-256 of each of the three policy-facing camera images, and the success
flag. `compare` reports bitwise agreement. No policy is involved.

  python scale001_m1b2_replay.py run <steps.jsonl> <task> <seed> <off|on> <out.json> [<priv_dir>]
  python scale001_m1b2_replay.py compare <a.json> <b.json>"""
import hashlib
import json
import os
import sys


def run(steps_path, task, seed, mode, out, priv_dir="/tmp/priv_replay"):
    import numpy as np
    import sapien
    import sapien.render as R
    _r = R.set_ray_tracing_denoiser
    R.set_ray_tracing_denoiser = sapien.render.set_ray_tracing_denoiser = lambda name: _r("optix")
    os.chdir(os.environ["ROBOTWIN_ROOT"])
    from lerobot.sim.integrations import robotwin as RT
    rec_obj = None
    if mode == "on":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import scale001_priv_recorder as P
        rec_obj = P.install(RT, priv_dir)
    acts = [s["action"] for s in map(json.loads, open(steps_path)) if "action" in s]
    env = RT.RoboTwinEnv(task_name=task, episode_index=0, n_envs=1, episode_length=RT.DEFAULT_EPISODE_LENGTH, action_mode="joint")
    obs, _ = env.reset(seed=int(seed))

    def h(o):
        return {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()[:16] for k, v in sorted(o["pixels"].items())}
    rec = {"task": task, "seed": int(seed), "mode": mode, "image_shapes": {k: list(np.asarray(v).shape) for k, v in obs["pixels"].items()},
           "states": [np.asarray(obs["agent_pos"]).tolist()], "img": [h(obs)], "success": []}
    for a in acts:
        obs, r, term, trunc, info = env.step(np.asarray(a, dtype=np.float32))
        rec["states"].append(np.asarray(obs["agent_pos"]).tolist())
        rec["img"].append(h(obs))
        rec["success"].append(bool(info.get("is_success", False)))
        if term or trunc:
            break
    env.close()
    if rec_obj is not None:
        rec["priv_recorder"] = {"errors": rec_obj.errors, "rng_checked_calls": rec_obj.calls, "rng_mismatch": rec_obj.rng_mismatch}
    json.dump(rec, open(out, "w"))
    print("replayed", len(rec["states"]) - 1, "steps; success at end", rec["success"][-1] if rec["success"] else None, rec.get("priv_recorder"))


def compare(a, b):
    import numpy as np
    A, B = json.load(open(a)), json.load(open(b))
    n = min(len(A["states"]), len(B["states"]))
    d = [float(np.max(np.abs(np.asarray(A["states"][i]) - np.asarray(B["states"][i])))) for i in range(n)]
    first = next((i for i, x in enumerate(d) if x != 0.0), None)
    print(json.dumps({"modes": [A["mode"], B["mode"]], "steps": [len(A["states"]) - 1, len(B["states"]) - 1], "state_bitwise_identical_all_steps": first is None, "first_differing_step": first,
                      "images_identical_steps_all_cameras": sum(x == y for x, y in zip(A["img"], B["img"])), "of": n, "success_sequences_equal": A["success"] == B["success"],
                      "image_shapes_equal": A["image_shapes"] == B["image_shapes"], "priv_recorder": B.get("priv_recorder") or A.get("priv_recorder")}))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) in (6, 7) and a[0] == "run":
        run(*a[1:])
    elif len(a) == 3 and a[0] == "compare":
        compare(*a[1:])
    else:
        sys.exit(__doc__)
