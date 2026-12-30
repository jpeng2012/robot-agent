#!/usr/bin/env python3
"""AG004 bounded fallback diagnostic: ClutteredStorage2D at the level of the baseline's parameterized skills (CPU, no
model call). Is the planner's collapse there a sign of a hard decision problem, or does a simple rule solve it?

  <isolated python> ag004_secondary.py [seeds=30]        docs/agent_ag004/secondary_clutteredstorage2d.json

Two deployable rules, one episode each, observations only:
  random   every block that is not upright inside the shelf is picked with a random grasp and placed in the shelf at a
           random position (the planner's own samplers, without its search); up to 4 passes
  slots    the same, but the i-th block goes to the i-th of n equal slots along the shelf: one line of geometry
  restack  slots, and a stored block that lies flat is first picked out of the shelf and put back upright in its slot
Development seeds only. A diagnostic, not a comparative experiment."""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")
OUT = Path(__file__).resolve().parent / "docs" / "agent_ag004"
MAX_STEPS, MAX_SKILL_STEPS = 3000, 600


def episode(b, seed, rule):
    import kinder
    from kinder.envs.kinematic2d.utils import is_inside_shelf
    from kinder_models.kinematic2d.envs.clutteredstorage2d.parameterized_skills import create_lifted_controllers
    kinder.register_all_environments()
    env = kinder.make(f"kinder/ClutteredStorage2D-b{b}-v0")
    lifted = create_lifted_controllers(env.action_space)
    obs, _ = env.reset(seed=seed)
    rng, steps, skills, done, t0 = np.random.default_rng(seed), 0, 0, False, time.perf_counter()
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
        except BaseException:  # noqa: BLE001  the baseline's TrajectorySamplingFailure is not an Exception; a skill that cannot make its plan is a failed skill
            return False
        return True
    s0 = st()
    robot, shelf = s0.get_object_from_name("robot"), s0.get_object_from_name("shelf")
    blocks = sorted((o for o in s0 if o.name.startswith("block")), key=lambda o: o.name)
    inside = lambda o: is_inside_shelf(st(), o, shelf, {})  # noqa: E731
    in_shelf_at_start = sum(inside(o) for o in blocks)
    lying_at_start = sum(1 for o in blocks if abs(abs(s0.get(o, "theta")) - np.pi / 2) > 0.3 and s0.get(o, "y") > s0.get(shelf, "y1") - 0.3)
    arm_lo, arm_hi = s0.get(robot, "base_radius") + s0.get(robot, "gripper_width") / 2 + 1e-4, s0.get(robot, "arm_length")
    for _ in range(4):
        if done or steps >= MAX_STEPS:
            break
        for i, o in enumerate(blocks):
            if done or steps >= MAX_STEPS:
                break
            upright = abs(abs(st().get(o, "theta")) - np.pi / 2) < 0.2
            if inside(o) and (rule != "restack" or upright):
                continue                              # "restack" also re-places stored blocks that lie flat and take the shelf's room
            near_shelf = st().get(o, "y") + 0.3 > st().get(shelf, "y1")
            ratio = float(rng.choice([-1, 1]) * rng.uniform(0.2, 1.0))
            run("pick_block_on_shelf" if near_shelf else "pick_block_not_on_shelf", [robot, o, shelf], (ratio, rng.uniform(arm_lo, arm_hi)))
            dx = (i + 0.5) / len(blocks) if rule in ("slots", "restack") else rng.uniform(0.01, 0.99)
            run("place_block_on_shelf", [robot, o, shelf], (min(0.99, max(0.01, dx)), 0.5 if rule in ("slots", "restack") else rng.uniform(0.1, 0.95)))
    env.close()
    return {"buttons_or_blocks": b, "seed": seed, "rule": rule, "success": done, "blocks_inside_at_end": sum(inside(o) for o in blocks), "blocks": len(blocks), "inside_at_start": in_shelf_at_start,
            "lying_near_shelf_at_start": lying_at_start, "skills": skills, "simulator_steps": steps, "wall_s": round(time.perf_counter() - t0, 2)}


def one(a):
    try:
        return episode(*a)
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001
        return {"buttons_or_blocks": a[0], "seed": a[1], "rule": a[2], "success": False, "error": f"{type(e).__name__}: {e}"[:200], "skills": 0, "simulator_steps": 0, "wall_s": 0, "blocks_inside_at_end": 0, "blocks": a[0]}


def main(seeds=30, procs=8):
    from multiprocessing import get_context
    out = {"what": "bounded diagnostic of ClutteredStorage2D at skill level, development seeds 0..%d, one episode each; not a comparative experiment" % (int(seeds) - 1), "results": {}}
    f = OUT / "secondary_clutteredstorage2d.json"
    if f.exists():
        out["results"] = json.loads(f.read_text())["results"]
    for b in (1, 3, 7):
        for rule in [r for r in ("random", "slots", "restack") if f"{r}/b{b}" not in out["results"]]:
            with get_context("spawn").Pool(int(procs)) as p:
                rows = p.map(one, [(b, s, rule) for s in range(int(seeds))], chunksize=1)
            ok = [r for r in rows if r["success"]]
            out["results"][f"{rule}/b{b}"] = {"seeds": len(rows), "success": len(ok), "blocks_inside_at_end": sum(r["blocks_inside_at_end"] for r in rows), "blocks_total": sum(r["blocks"] for r in rows), "errors": sum("error" in r for r in rows),
                                              "skills_mean": round(float(np.mean([r["skills"] for r in rows])), 1), "simulator_steps_mean": round(float(np.mean([r["simulator_steps"] for r in rows])), 1),
                                              "wall_s_mean": round(float(np.mean([r["wall_s"] for r in rows])), 2), "rows": rows}
            print(rule, f"b{b}", {k: v for k, v in out["results"][f"{rule}/b{b}"].items() if k != "rows"}, [r.get("error") for r in rows if "error" in r][:2], flush=True)
            (OUT / "secondary_clutteredstorage2d.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(**dict(x.split("=", 1) for x in sys.argv[1:] if "=" in x))
