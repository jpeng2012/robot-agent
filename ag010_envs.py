#!/usr/bin/env python3
"""AG010 preparation: candidate NEW task families at the level of the baseline's parameterized skills, through one
generic adapter, and the benchmark planner on development seeds (CPU; no model call; isolated KinDER interpreter only;
KinDER and its baselines unmodified). Used to choose acquisition problems with an authentic gap, before any paid run.

  PY=/home/user/workspace/robot_policy/external/ag003/.venv/bin/python
  $PY ag010_envs.py planner <family> <size> <lo> <hi> <out.json> [procs=8]
  $PY ag010_envs.py skills                      print each family's skill signatures and declared ranges"""
import importlib
import json
import sys
import time
import warnings

import numpy as np

warnings.simplefilter("ignore")
MAX_SKILL_STEPS, MAX_EPISODE_STEPS = 600, 3000
PLANNER = {"max_abstract_plans": 10, "samples_per_step": 3, "max_skill_horizon": 100, "heuristic_name": "hff", "planning_timeout": 60.0}
FAMILIES = {"retrieval": {"env": "kinder/ClutteredRetrieval2D-o{n}-v0", "skills": "kinder_models.kinematic2d.envs.clutteredretrieval2d.parameterized_skills", "models": ("clutteredretrieval2d", "num_obstructions"), "sizes": (1, 10, 25)},
            "motion": {"env": "kinder/Motion2D-p{n}-v0", "skills": "kinder_models.kinematic2d.envs.motion2d.parameterized_skills", "models": ("motion2d", "num_passages"), "sizes": (0, 1, 2, 3, 4, 5)},
            "obstruction": {"env": "kinder/Obstruction2D-o{n}-v0", "skills": "kinder_models.kinematic2d.envs.obstruction2d.parameterized_skills", "models": ("obstruction2d", "num_obstructions"), "sizes": (0, 1, 2, 3, 4)},
            "dynobstruction": {"env": "kinder/DynObstruction2D-o{n}-v0", "skills": "kinder_models.dynamic2d.dyn_obstruction2d.parameterized_skills", "models": ("dynobstruction2d", "num_obstructions"), "sizes": (0, 1, 2, 3)}}


class GenericSkillEnv:
    """Any KinDER 2D variant whose baseline package ships lifted controllers: reset / observe / available_actions /
    execute_action / verify_goal, with the environment's own termination as the success predicate."""

    def __init__(self, family, size):
        import kinder
        kinder.register_all_environments()
        f = FAMILIES[family]
        self.env = kinder.make(f["env"].format(n=size))
        self.lifted = importlib.import_module(f["skills"]).create_lifted_controllers(self.env.action_space)
        self.steps, self.done, self.scalar_single = 0, False, "kinematic2d" in f["skills"]

    def reset(self, task_id=None, seed=0):
        self.obs, _ = self.env.reset(seed=seed)
        self.steps, self.done = 0, False
        return self.observe()

    def _state(self):
        return self.env.observation_space.devectorize(self.obs)

    def observe(self):
        st = self._state()
        return {"objects": {o.name: {"type": o.type.name, **{k: round(float(st.get(o, k)), 4) for k in st.type_features[o.type] if not k.startswith("color") and not k.startswith("z_order")}} for o in st}, "goal_met": self.done}

    def available_actions(self):
        return [{"skill": n, "object_types": [v.type.name for v in c.variables], "params": {"low": [round(float(x), 4) for x in c.params_space.low], "high": [round(float(x), 4) for x in c.params_space.high]}} for n, c in self.lifted.items()]

    def check_action(self, action):
        return {"available": False, "reason": "the environment has no feasibility check; outcomes are known only by executing"}

    def verify_goal(self):
        return bool(self.done)

    def execute_action(self, action):
        st, n = self._state(), 0
        try:
            lifted = self.lifted[action["skill"]]
            objs = [st.get_object_from_name(x) for x in action["objects"]]
            params = tuple(float(x) for x in action.get("params", []))
            if len(params) == 1 and self.scalar_single:          # the kinematic controllers take a bare number for a one-parameter skill; the dynamic ones a sequence
                params = params[0]
            if len(objs) != len(lifted.variables) or not all(o.is_instance(v.type) for o, v in zip(objs, lifted.variables)):
                raise ValueError("objects do not match the skill's signature")
            c = lifted.ground(objs)
            c.reset(st, params)
            while n < MAX_SKILL_STEPS and self.steps < MAX_EPISODE_STEPS:
                self.obs, _, term, trunc, _ = self.env.step(c.step())
                n, self.steps = n + 1, self.steps + 1
                st = self._state()
                c.observe(st)
                if term:
                    self.done = True
                if term or trunc or c.terminated():
                    break
            status = "completed" if self.done or c.terminated() else "step_limit"
        except KeyboardInterrupt:
            raise
        except BaseException as e:  # noqa: BLE001  (the baselines raise failures that are not Exceptions)
            return {"status": "failed", "reason": f"{type(e).__name__}: {str(e)[:160]}", "steps": n, "observation": self.observe()}
        return {"status": status, "steps": n, "observation": self.observe()}


def _planner_one(args):
    import logging
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    fam, size, seed = args
    from kinder_bilevel_planning.agent import BilevelPlanningAgent
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models
    cur = GenericSkillEnv(fam, size)
    cur.reset(seed=seed)
    name, kw = FAMILIES[fam]["models"]
    t0, n, status = time.perf_counter(), 0, "plan_failed"
    try:
        agent = BilevelPlanningAgent(create_bilevel_planning_models(name, cur.env.observation_space, cur.env.action_space, **{kw: size}), seed, **PLANNER)
        agent.reset(cur.obs, {})
        planning = round(time.perf_counter() - t0, 2)
        while cur.steps < MAX_EPISODE_STEPS:
            cur.obs, r, term, trunc, info = cur.env.step(agent.step())
            cur.steps, n = cur.steps + 1, n + 1
            agent.update(cur.obs, r, term or trunc, info)
            if term:
                cur.done, status = True, "plan_executed"
                break
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001
        planning = round(time.perf_counter() - t0, 2)
        status = ("no_plan_found" if n == 0 else "plan_failed") + f": {type(e).__name__}"
    return {"family": fam, "size": size, "seed": seed, "success": bool(cur.done), "status": status, "planning_s": planning, "steps": n}


def planner(fam, size, lo, hi, out, procs=8):
    from multiprocessing import get_context
    with get_context("spawn").Pool(int(procs)) as p:
        rows = p.map(_planner_one, [(fam, int(size), s) for s in range(int(lo), int(hi) + 1)], chunksize=1)
    res = {"family": fam, "size": int(size), "seeds": [int(lo), int(hi)], "planner": PLANNER, "success": sum(r["success"] for r in rows), "of": len(rows), "statuses": {k: sum(r["status"] == k for r in rows) for k in sorted({r["status"] for r in rows})},
           "planning_s_mean": round(float(np.mean([r["planning_s"] for r in rows])), 2), "rows": rows}
    with open(out, "w") as f:
        f.write(json.dumps(res, indent=1) + "\n")
    print({k: v for k, v in res.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "planner" and len(a) == 5:
        planner(*a, **kw)
    elif cmd == "skills":
        for fam, f in FAMILIES.items():
            e = GenericSkillEnv(fam, f["sizes"][1])
            o = e.reset(seed=11000)
            print(fam, json.dumps(e.available_actions()), "\n  objects:", {k: v["type"] for k, v in o["objects"].items()})
    else:
        sys.exit(__doc__)
