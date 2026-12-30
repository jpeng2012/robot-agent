#!/usr/bin/env python3
"""AG006: one black-box skill server for two task families (JSON lines; isolated KinDER interpreter only).

  <isolated python> ag006_server.py serve <log.jsonl> <lo-hi>[,<lo-hi>...]
  <isolated python> ag006_server.py planner <family> <size> <lo> <hi> <out.json>

Families:  stickbutton (sizes 1, 3, 5, 10 buttons; ag003_adapter.KinderSkillEnv)     clutter (sizes 1, 3, 7 blocks; ag006_envs.ClutterSkillEnv)
Requests:  reset {family, size, seed} | observe | available_actions | check_action | execute_action {action} | verify_goal
           run_planner     the benchmark's own bilevel planner for the family, default settings, from the current state
Only seeds inside the given ranges are served. Errors carry a type and a message, never a traceback."""
import json
import sys
import time
import warnings

warnings.simplefilter("ignore")
import numpy as np  # noqa: E402

import ag003_adapter as A  # noqa: E402
import ag006_envs as E  # noqa: E402

MAX_EPISODE_STEPS = 3000
PLANNER = {"max_abstract_plans": 10, "samples_per_step": 3, "max_skill_horizon": 100, "heuristic_name": "hff", "planning_timeout": 60.0}
FAMILIES = {"stickbutton": {"sizes": (1, 3, 5, 10), "make": lambda n: A.KinderSkillEnv(f"kinder/StickButton2D-b{n}-v0"), "models": ("stickbutton2d", "num_buttons")},
            "clutter": {"sizes": (1, 3, 7), "make": lambda n: E.ClutterSkillEnv(n), "models": ("clutteredstorage2d", "num_blocks")}}


def run_planner(cur, family, size, seed):
    import logging
    logging.disable(logging.CRITICAL)
    from kinder_bilevel_planning.agent import BilevelPlanningAgent
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models
    name, kw = FAMILIES[family]["models"]
    t0 = time.perf_counter()
    try:
        agent = BilevelPlanningAgent(create_bilevel_planning_models(name, cur.env.observation_space, cur.env.action_space, **{kw: size}), seed, **PLANNER)
        agent.reset(cur.obs, {})
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001
        return {"status": "no_plan_found", "reason": f"{type(e).__name__}: {str(e)[:120]}", "planning_s": round(time.perf_counter() - t0, 2), "steps": 0}
    planning, n = round(time.perf_counter() - t0, 2), 0
    try:
        while cur.steps < MAX_EPISODE_STEPS:
            cur.obs, r, term, trunc, info = cur.env.step(agent.step())
            cur.steps, n = cur.steps + 1, n + 1
            agent.update(cur.obs, r, term or trunc, info)
            if term:
                cur.done = True
                break
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001
        if not cur.done:
            return {"status": "plan_failed", "reason": f"{type(e).__name__}: {str(e)[:120]}", "planning_s": planning, "steps": n}
    return {"status": "plan_executed" if cur.done else "plan_failed", "planning_s": planning, "steps": n}


def serve(log_path, ranges):
    spans = [tuple(int(x) for x in r.split("-")) for r in ranges.split(",")]
    log, out = open(log_path, "a"), sys.stdout
    sys.stdout = sys.stderr
    envs, cur, task = {}, None, None

    def observe():
        o = cur.observe()
        return {**o, "family": task[0], "steps_used": cur.steps, "steps_left": max(0, MAX_EPISODE_STEPS - cur.steps), "done": bool(o["goal_met"] or cur.steps >= MAX_EPISODE_STEPS)}
    out.write(json.dumps({"ready": True, "seeds": spans, "families": {k: list(v["sizes"]) for k, v in FAMILIES.items()}}) + "\n")
    out.flush()
    for line in sys.stdin:
        t0, req = time.time(), None
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "close":
                break
            if cmd == "reset":
                fam, size, seed = str(req["family"]), int(req["size"]), int(req["seed"])
                if fam not in FAMILIES or size not in FAMILIES[fam]["sizes"] or not any(lo <= seed <= hi for lo, hi in spans):
                    raise ValueError("unknown task or seed")
                if (fam, size) not in envs:
                    envs[(fam, size)] = FAMILIES[fam]["make"](size)
                cur = envs[(fam, size)]
                cur.reset(seed=seed)
                task = (fam, size, seed)
                rep = observe()
            elif cur is None:
                raise RuntimeError("no episode: call reset first")
            elif cmd == "observe":
                rep = observe()
            elif cmd == "available_actions":
                rep = {"actions": cur.available_actions()}
            elif cmd == "check_action":
                rep = cur.check_action(req.get("action"))
            elif cmd == "execute_action":
                if cur.verify_goal() or cur.steps >= MAX_EPISODE_STEPS:
                    rep = {"status": "episode_over", "steps": 0, "observation": observe()}
                else:
                    r = cur.execute_action(req.get("action") or {})
                    rep = {**{k: v for k, v in r.items() if k != "observation"}, "observation": observe()}
            elif cmd == "run_planner":
                if cur.verify_goal() or cur.steps >= MAX_EPISODE_STEPS:
                    rep = {"status": "episode_over", "steps": 0, "observation": observe()}
                else:
                    rep = {**run_planner(cur, *task), "observation": observe()}
            elif cmd == "verify_goal":
                rep = {"goal_met": bool(cur.verify_goal())}
            else:
                raise ValueError(f"unknown command {cmd!r}")
        except Exception as e:  # noqa: BLE001
            rep = {"error": f"{type(e).__name__}: {e}"[:300]}
        log.write(json.dumps({"t": round(time.time(), 3), "req": req if isinstance(req, dict) else None, "status": rep.get("status"), "error": rep.get("error"), "wall_s": round(time.time() - t0, 3), "steps": rep.get("steps")}) + "\n")
        log.flush()
        out.write(json.dumps(rep) + "\n")
        out.flush()


def _planner_one(args):
    fam, size, seed = args
    warnings.simplefilter("ignore")
    cur = FAMILIES[fam]["make"](size)
    cur.reset(seed=seed)
    r = run_planner(cur, fam, size, seed)
    return {"family": fam, "size": size, "seed": seed, "success": bool(cur.verify_goal()), "status": r["status"], "planning_s": r["planning_s"], "steps": r["steps"]}


def planner_batch(fam, size, lo, hi, out, procs=6):
    from multiprocessing import get_context
    with get_context("spawn").Pool(int(procs)) as p:
        rows = p.map(_planner_one, [(fam, int(size), s) for s in range(int(lo), int(hi) + 1)], chunksize=1)
    res = {"family": fam, "size": int(size), "seeds": [int(lo), int(hi)], "planner": PLANNER, "success": sum(r["success"] for r in rows), "of": len(rows),
           "statuses": {k: sum(r["status"] == k for r in rows) for k in sorted({r["status"] for r in rows})}, "planning_s_mean": round(float(np.mean([r["planning_s"] for r in rows])), 2), "rows": rows}
    with open(out, "w") as f:
        f.write(json.dumps(res, indent=1) + "\n")
    print({k: v for k, v in res.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "serve":
        serve(sys.argv[2], sys.argv[3])
    elif len(sys.argv) > 6 and sys.argv[1] == "planner":
        planner_batch(*sys.argv[2:7], **dict(x.split("=", 1) for x in sys.argv[7:] if "=" in x))
    else:
        sys.exit(__doc__)
