#!/usr/bin/env python3
"""SCALE001-M10 OS3 render client (PREPARED 2026-12-15, turn 134; CPU-tested with a stand-in environment, never run).

No policy is loaded and no GPU is used by this process (the launcher empties CUDA_VISIBLE_DEVICES). It connects to the env
server and, for each schedule row in order: resets with the row's seed, saves the head-camera frame and the robot state, then
takes ONE step that holds the robot where it is (the action is the robot's own 14-D state: absolute joint targets and grippers)
and saves that frame and state too. The second frame is a stability check, not an estimator input.

It reads only each row's seed, partition and row number. It never reads a door angle: the schedule rows it writes out keep only
those fields. Frames go to <out>/<partition>/r<row>_s<seed>_<reset|hold>_head_camera.jpg (JPEG quality 90, as the recorder's
full-size frames), states to <out>/<partition>/states.jsonl.

  python m10_os3_client.py <schedule.json> <out_dir> [endpoint]"""
import json
import os
import sys
import time


def split(obs):
    """(head-camera image HxWx3 uint8, 14-D state) from one observation batch of size 1."""
    import numpy as np
    img = next(np.asarray(v)[0] for k, v in obs.items() if k.split(".")[-1] == "head_camera")
    state = next(np.asarray(v, dtype=np.float32)[0] for k, v in obs.items() if np.asarray(v).ndim == 2 and np.asarray(v).shape[-1] == 14)
    return img, state


def run(env, rows, out):
    import numpy as np
    from PIL import Image
    log = []
    for r in rows:
        d = os.path.join(out, r["partition"])
        os.makedirs(d, exist_ok=True)
        t = time.time()
        obs, _ = env.reset(seed=[int(r["env_seed"])])
        img, state = split(obs)
        Image.fromarray(img).save(os.path.join(d, f"r{r['row']:03d}_s{r['env_seed']}_reset_head_camera.jpg"), quality=90)
        obs2, _, term, _, _ = env.step(state[None, :].copy())
        img2, state2 = split(obs2)
        Image.fromarray(img2).save(os.path.join(d, f"r{r['row']:03d}_s{r['env_seed']}_hold_head_camera.jpg"), quality=90)
        rec = {"row": r["row"], "seed": int(r["env_seed"]), "partition": r["partition"], "state_reset": state.tolist(), "state_hold": state2.tolist(),
               "terminated_after_hold": bool(np.asarray(term).any()), "wall_s": round(time.time() - t, 3)}
        with open(os.path.join(d, "states.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        log.append(rec)
        print(f"[os3 client] row {r['row']} seed {r['env_seed']} {rec['wall_s']} s", flush=True)
    return log


def public_rows(schedule):
    """The only fields the client may see."""
    return [{"row": r["row"], "env_seed": r["env_seed"], "partition": r["partition"]} for r in schedule["rows"]]


def main(argv):
    from lerobot.env_server.client import EnvClient, RemoteVectorEnv
    rows = public_rows(json.load(open(argv[0])))
    endpoint = argv[2] if len(argv) > 2 else "tcp/127.0.0.1:7448"
    client = EnvClient(endpoint, "robotwin", timeout_s=120, setup_timeout_s=600)
    env = RemoteVectorEnv(client, num_envs=1)
    try:
        run(env, rows, argv[1])
    finally:
        env.close()


if __name__ == "__main__":
    main(sys.argv[1:])
