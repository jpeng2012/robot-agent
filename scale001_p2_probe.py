#!/usr/bin/env python3
"""SCALE001-M3-P2 SEED PROBE (runs INSIDE the simulator image). Scene SETUP ONLY: for each seed, the same setup as every
SCALE001 collection (lerobot RoboTwinEnv(...).reset(seed)), then records the evaluation-only scene attributes needed to
assign scenes to strata BEFORE any detector exists: hanging_mug's mug model id (`e.mug_id`, drawn by the task's own
np.random.choice after seeding) and, once, which segmentation entities belong to the robot, the table, the mug and the
rack. No picture is stored, no policy or primitive runs, nothing is a provider input.

  python scale001_p2_probe.py <task> <first_seed> <last_seed> <out.jsonl>"""
import json
import os
import sys
import time

import sapien
import sapien.render as R

_r = R.set_ray_tracing_denoiser
R.set_ray_tracing_denoiser = sapien.render.set_ray_tracing_denoiser = lambda name: _r("optix")
from lerobot.sim.integrations import robotwin as RT  # noqa: E402


def entities(e):
    """per_scene_id -> category for the robot links, the table, the mug and the rack (others: 'other_object')."""
    cat = {}
    for art in (getattr(e.robot, "left_entity", None), getattr(e.robot, "right_entity", None)):
        if art is not None:
            for link in art.get_links():
                cat[int(link.entity.per_scene_id)] = "robot"
    for name, c in (("table", "table"), ("mug", "mug"), ("rack", "rack")):
        a = getattr(e, name, None)
        if a is not None:
            ent = getattr(a, "actor", a)
            try:
                cat[int(ent.per_scene_id)] = c
            except Exception:  # noqa: BLE001
                pass
    return cat


def main(task, a, b, out):
    w = RT.RoboTwinEnv(task_name=task, episode_index=0, n_envs=1, camera_names=list(RT.ROBOTWIN_CAMERA_NAMES), episode_length=RT.DEFAULT_EPISODE_LENGTH, action_mode="joint")
    with open(out, "a") as f:
        for s in range(int(a), int(b) + 1):
            t = time.time()
            try:
                w.reset(seed=s)
                e = w._env
                r = {"task": task, "seed": s, "mug_model_id": int(e.mug_id) if hasattr(e, "mug_id") else None}
                if s == int(a):
                    r["entities"] = {str(k): v for k, v in sorted(entities(e).items())}
                    r["robot_attrs"] = sorted(x for x in dir(e.robot) if "entity" in x)[:20]
            except Exception as ex:  # noqa: BLE001
                r = {"task": task, "seed": s, "error": f"{type(ex).__name__}: {ex}"[:300]}
            r["s"] = round(time.time() - t, 2)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(json.dumps({k: v for k, v in r.items() if k != "entities"}), flush=True)
    w.close()


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    os.chdir(os.environ.get("ROBOTWIN_ROOT", "/opt/robotwin"))
    main(*sys.argv[1:])
