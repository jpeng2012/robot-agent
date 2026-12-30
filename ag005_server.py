#!/usr/bin/env python3
"""AG005: StickButton2D at skill level as a black-box server, with the benchmark's own planner as one more tool.
JSON lines on stdin/stdout; runs under the isolated KinDER interpreter; the agent side never imports KinDER.
AG004's server (ag004_kinder_server.py) is left as it was; this one adds seed SETS and `run_planner`.

  <isolated python> ag005_server.py serve <log.jsonl> <lo-hi>[,<lo-hi>...]      only seeds in the given ranges are served
  <isolated python> ag005_server.py planner <buttons> <lo> <hi> <out.json>      the shipped planner alone, one episode per seed

Requests:  reset {buttons, seed} | observe | available_actions | check_action {action} | execute_action {action} | verify_goal
           run_planner                 the shipped bilevel planner plans from the CURRENT state with its default settings and,
                                       if it finds a plan, executes it to its end -> {"status": "plan_executed" | "no_plan_found" |
                                       "plan_failed", "planning_s", "steps", "observation"}
`available_actions` returns the baseline's own declared signatures. The declared ranges are the public contract; they are
wider than what the robot can do (AG004: pick_stick declares an arm value in 0..1, the arm reaches 0.1..0.2). A value
outside the declared range is rejected; a declared value the robot cannot realise simply fails, as in the baseline."""
import json
import sys
import time
import warnings

warnings.simplefilter("ignore")
import numpy as np  # noqa: E402

import ag003_adapter as A  # noqa: E402

MAX_EPISODE_STEPS = 3000
PLANNER = {"max_abstract_plans": 10, "samples_per_step": 3, "max_skill_horizon": 100, "heuristic_name": "hff", "planning_timeout": 60.0}      # the baseline's config.yaml


def run_planner(cur, buttons, seed):
    """One call of the shipped planner from the current state. Its plan is a low-level action sequence, executed here step
    by step through the environment (never through an LLM)."""
    import logging
    logging.disable(logging.CRITICAL)
    from kinder_bilevel_planning.agent import BilevelPlanningAgent
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models
    t0 = time.perf_counter()
    try:
        models = create_bilevel_planning_models("stickbutton2d", cur.env.observation_space, cur.env.action_space, num_buttons=buttons)
        agent = BilevelPlanningAgent(models, seed, **PLANNER)
        agent.reset(cur.obs, {})
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001  the baseline's failures are not all Exception subclasses
        return {"status": "no_plan_found", "reason": f"{type(e).__name__}: {str(e)[:120]}", "planning_s": round(time.perf_counter() - t0, 2), "steps": 0}
    planning, n, status = round(time.perf_counter() - t0, 2), 0, "plan_executed"
    try:
        while cur.steps < MAX_EPISODE_STEPS:
            action = agent.step()
            cur.obs, r, term, trunc, info = cur.env.step(action)
            cur.steps, n = cur.steps + 1, n + 1
            agent.update(cur.obs, r, term or trunc, info)
            if term:
                cur.done = True
                break
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001  the plan ran out or a step could not be made
        if not cur.done:
            return {"status": "plan_failed", "reason": f"{type(e).__name__}: {str(e)[:120]}", "planning_s": planning, "steps": n}
    return {"status": status if cur.done else "plan_failed", "planning_s": planning, "steps": n}


def serve(log_path, ranges):
    spans = [tuple(int(x) for x in r.split("-")) for r in ranges.split(",")]
    log, out = open(log_path, "a"), sys.stdout
    sys.stdout = sys.stderr
    envs, cur, task = {}, None, None

    def observe():
        o = cur.observe()
        return {**o, "steps_used": cur.steps, "steps_left": max(0, MAX_EPISODE_STEPS - cur.steps), "done": bool(o["goal_met"] or cur.steps >= MAX_EPISODE_STEPS)}
    out.write(json.dumps({"ready": True, "seeds": spans}) + "\n")
    out.flush()
    for line in sys.stdin:
        t0, req = time.time(), None
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "close":
                break
            if cmd == "reset":
                b, seed = int(req["buttons"]), int(req["seed"])
                if b not in (1, 3, 5, 10) or not any(lo <= seed <= hi for lo, hi in spans):
                    raise ValueError("unknown task or seed")
                cur = envs.setdefault(b, A.KinderSkillEnv(f"kinder/StickButton2D-b{b}-v0"))
                cur.reset(seed=seed)
                task, rep = (b, seed), observe()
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
                    rep = {**r, "observation": observe()}
            elif cmd == "run_planner":
                if cur.verify_goal() or cur.steps >= MAX_EPISODE_STEPS:
                    rep = {"status": "episode_over", "steps": 0, "observation": observe()}
                else:
                    rep = {**run_planner(cur, *task), "observation": observe()}
            elif cmd == "verify_goal":
                rep = {"goal_met": bool(cur.verify_goal())}
            else:
                raise ValueError(f"unknown command {cmd!r}")
        except Exception as e:  # noqa: BLE001  type and message only
            rep = {"error": f"{type(e).__name__}: {e}"[:300]}
        log.write(json.dumps({"t": round(time.time(), 3), "req": req if isinstance(req, dict) else None, "status": rep.get("status"), "error": rep.get("error"), "wall_s": round(time.time() - t0, 3), "steps": rep.get("steps")}) + "\n")
        log.flush()
        out.write(json.dumps(rep) + "\n")
        out.flush()


def _planner_one(args):
    b, seed = args
    warnings.simplefilter("ignore")
    cur = A.KinderSkillEnv(f"kinder/StickButton2D-b{b}-v0")
    cur.reset(seed=seed)
    r = run_planner(cur, b, seed)
    o = cur.observe()["objects"]
    return {"buttons": b, "seed": seed, "success": bool(cur.verify_goal()), "status": r["status"], "planning_s": r["planning_s"], "steps": r["steps"], "pressed": sum(1 for n, x in o.items() if n.startswith("button") and x["pressed"])}


def planner_batch(b, lo, hi, out, procs=6):
    from multiprocessing import get_context
    with get_context("spawn").Pool(int(procs)) as p:
        rows = p.map(_planner_one, [(int(b), s) for s in range(int(lo), int(hi) + 1)], chunksize=1)
    res = {"buttons": int(b), "seeds": [int(lo), int(hi)], "planner": PLANNER, "success": sum(r["success"] for r in rows), "of": len(rows), "statuses": {k: sum(r["status"] == k for r in rows) for k in sorted({r["status"] for r in rows})},
           "planning_s_mean": round(float(np.mean([r["planning_s"] for r in rows])), 2), "rows": rows}
    with open(out, "w") as f:
        f.write(json.dumps(res, indent=1) + "\n")
    print({k: v for k, v in res.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "serve":
        serve(sys.argv[2], sys.argv[3])
    elif len(sys.argv) > 5 and sys.argv[1] == "planner":
        planner_batch(*sys.argv[2:6], **dict(x.split("=", 1) for x in sys.argv[6:] if "=" in x))
    else:
        sys.exit(__doc__)
