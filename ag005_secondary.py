#!/usr/bin/env python3
"""AG005 secondary track: why simple rules fail on ClutteredStorage2D with three or more blocks, and the simplest rule
that the diagnosis justifies (CPU, no model call, development seeds only).

  <isolated python> ag005_secondary.py [seeds=30] [procs=6]        docs/agent_ag005/secondary_clutteredstorage2d.json

AG004's three rules never added a block (0 of 30 at three and seven blocks). The trace in the AG005 findings shows
why: a stored block lies FLAT and fills its share of the shelf; `place_block_on_shelf` cannot re-place a block that is
picked inside the shelf (its motion planner finds no path and the skill lets go where it is). The fix is a sequence,
not a parameter: UNLOAD every flat stored block to the floor, then store all blocks upright in separate slots.

  unload_slots   that sequence, with fixed parameters and one retry per block with the opposite grasp side"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")
OUT = Path(__file__).resolve().parent / "docs" / "agent_ag005"
MAX_STEPS, MAX_SKILL_STEPS = 3000, 600


def episode(b, seed, retries=2):
    import kinder
    from kinder.envs.kinematic2d.utils import get_suctioned_objects, is_inside_shelf
    from kinder_models.kinematic2d.envs.clutteredstorage2d.parameterized_skills import create_lifted_controllers
    kinder.register_all_environments()
    env = kinder.make(f"kinder/ClutteredStorage2D-b{b}-v0")
    lifted = create_lifted_controllers(env.action_space)
    obs, _ = env.reset(seed=seed)
    steps, skills, done, t0, log = 0, 0, False, time.perf_counter(), {"skill_raised": 0, "pick_missed": 0, "place_not_inside": 0, "unload_failed": 0}
    st = lambda: env.observation_space.devectorize(obs)  # noqa: E731

    def run(name, objs, params):
        nonlocal obs, steps, skills, done
        c = lifted[name].ground(objs)
        c.reset(st(), tuple(float(p) for p in params))
        skills += 1
        try:
            n = 0
            while not c.terminated() and n < MAX_SKILL_STEPS and steps < MAX_STEPS and not done:
                obs, _, term, _, _ = env.step(c.step())
                n, steps, done = n + 1, steps + 1, bool(term)
                c.observe(st())
        except KeyboardInterrupt:
            raise
        except BaseException:  # noqa: BLE001  the baseline's TrajectorySamplingFailure is not an Exception
            log["skill_raised"] += 1
    s0 = st()
    robot, shelf = s0.get_object_from_name("robot"), s0.get_object_from_name("shelf")
    blocks = sorted((o for o in s0 if o.name.startswith("block")), key=lambda o: o.name)
    inside = lambda o: is_inside_shelf(st(), o, shelf, {})  # noqa: E731
    upright = lambda o: abs(abs(st().get(o, "theta")) - np.pi / 2) < 0.2  # noqa: E731
    held = lambda: [o for o, _ in get_suctioned_objects(st(), robot)]  # noqa: E731
    arm = 0.5 * (s0.get(robot, "base_radius") + s0.get(robot, "arm_length"))
    stored0 = [o for o in blocks if inside(o)]
    flat0 = [o for o in stored0 if not upright(o)]
    # 1. unload every flat stored block to a free place on the floor
    for k, o in enumerate(flat0):
        for side in (-0.6, 0.6)[:retries]:
            if done or steps >= MAX_STEPS:
                break
            run("pick_block_on_shelf", [robot, o, shelf], (side, arm))
            if o not in held():
                log["pick_missed"] += 1
                continue
            run("place_block_not_on_shelf", [robot, o, shelf], (0.15 + 0.7 * (k + 0.5) / max(1, len(flat0)), 0.25, 0.5))
            if not inside(o):
                break
        else:
            log["unload_failed"] += 1
    # 2. store every block that is not upright inside the shelf, each in its own slot
    for i, o in enumerate(blocks):
        if done or steps >= MAX_STEPS:
            break
        if inside(o) and upright(o):
            continue
        for side in (0.6, -0.6)[:retries]:
            if done or steps >= MAX_STEPS:
                break
            run("pick_block_not_on_shelf", [robot, o, shelf], (side, arm))
            if o not in held():
                log["pick_missed"] += 1
                continue
            run("place_block_on_shelf", [robot, o, shelf], ((i + 0.5) / len(blocks), 0.5))
            if inside(o):
                break
            log["place_not_inside"] += 1
    env.close()
    return {"blocks": b, "seed": seed, "success": done, "inside_at_start": len(stored0), "flat_stored_at_start": len(flat0), "inside_at_end": sum(inside(o) for o in blocks), "skills": skills, "simulator_steps": steps,
            "wall_s": round(time.perf_counter() - t0, 2), **log}


def one(a):
    try:
        return episode(*a)
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001
        return {"blocks": a[0], "seed": a[1], "success": False, "error": f"{type(e).__name__}: {e}"[:200], "skills": 0, "simulator_steps": 0, "wall_s": 0, "inside_at_end": 0, "inside_at_start": 0, "flat_stored_at_start": 0}


def main(seeds=30, procs=6, variants="1,3,7"):
    from multiprocessing import get_context
    out = {"what": "ClutteredStorage2D at skill level, rule `unload_slots`, development seeds 0..%d, one episode each" % (int(seeds) - 1), "results": {}}
    for b in [int(x) for x in str(variants).split(",")]:
        with get_context("spawn").Pool(int(procs)) as p:
            rows = p.map(one, [(b, s) for s in range(int(seeds))], chunksize=1)
        agg = lambda k: sum(r.get(k, 0) for r in rows)  # noqa: E731
        out["results"][f"b{b}"] = {"seeds": len(rows), "success": sum(r["success"] for r in rows), "blocks_inside_at_start": agg("inside_at_start"), "flat_stored_at_start": agg("flat_stored_at_start"), "blocks_inside_at_end": agg("inside_at_end"),
                                   "blocks_total": b * len(rows), "skill_raised": agg("skill_raised"), "pick_missed": agg("pick_missed"), "place_not_inside": agg("place_not_inside"), "unload_failed": agg("unload_failed"), "errors": sum("error" in r for r in rows),
                                   "skills_mean": round(float(np.mean([r["skills"] for r in rows])), 1), "simulator_steps_mean": round(float(np.mean([r["simulator_steps"] for r in rows])), 1), "wall_s_mean": round(float(np.mean([r["wall_s"] for r in rows])), 2), "rows": rows}
        print(f"b{b}", {k: v for k, v in out["results"][f"b{b}"].items() if k != "rows"}, flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "secondary_clutteredstorage2d.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x))
