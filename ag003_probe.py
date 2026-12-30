#!/usr/bin/env python3
"""AG003 feasibility probes of KinDER environments (CPU; no model call, no training, nothing of V2 is imported).

Runs under the ISOLATED environment that holds KinDER and its baselines, never under the project's or V2's:

  PY=/home/user/workspace/robot_policy/external/ag003/.venv/bin/python
  $PY ag003_probe.py schema                      observation / action schema, determinism, reset and step latency
  $PY ag003_probe.py bp <env key> <n seeds>      the benchmark's own bilevel planner with its hand-written models and skills
  $PY ag003_probe.py transitions                 object-level transition statistics in the dynamic candidates

Outputs: docs/agent_ag003/{schema,bp_<key>,transitions}.json. External code is used unmodified at pinned commits
(docs/agent_ag003/external.json)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "docs" / "agent_ag003"
ENVS = {  # key -> (gym id, bilevel-planning family, model kwargs, planner overrides)
    "clutteredstorage2d-b1": ("kinder/ClutteredStorage2D-b1-v0", "clutteredstorage2d", {"num_blocks": 1}, {}),
    "clutteredstorage2d-b3": ("kinder/ClutteredStorage2D-b3-v0", "clutteredstorage2d", {"num_blocks": 3}, {}),
    "clutteredstorage2d-b7": ("kinder/ClutteredStorage2D-b7-v0", "clutteredstorage2d", {"num_blocks": 7}, {}),
    "clutteredstorage2d-b15": ("kinder/ClutteredStorage2D-b15-v0", "clutteredstorage2d", {"num_blocks": 15}, {}),
    "stickbutton2d-b1": ("kinder/StickButton2D-b1-v0", "stickbutton2d", {"num_buttons": 1}, {}),
    "stickbutton2d-b3": ("kinder/StickButton2D-b3-v0", "stickbutton2d", {"num_buttons": 3}, {}),
    "stickbutton2d-b5": ("kinder/StickButton2D-b5-v0", "stickbutton2d", {"num_buttons": 5}, {}),
    "stickbutton2d-b10": ("kinder/StickButton2D-b10-v0", "stickbutton2d", {"num_buttons": 10}, {}),
    "dynpushpullhook2d-o0": ("kinder/DynPushPullHook2D-o0-v0", "dynpushpullhook2d", {"num_obstructions": 0}, {"samples_per_step": 20, "max_abstract_plans": 5}),
    "dynpushpullhook2d-o1": ("kinder/DynPushPullHook2D-o1-v0", "dynpushpullhook2d", {"num_obstructions": 1}, {"samples_per_step": 20, "max_abstract_plans": 5}),
    "dynpushpullhook2d-o5": ("kinder/DynPushPullHook2D-o5-v0", "dynpushpullhook2d", {"num_obstructions": 5}, {"samples_per_step": 20, "max_abstract_plans": 5}),
    "dynscooppour2d-o10": ("kinder/DynScoopPour2D-o10-v0", None, {}, {}),
    "dynobstruction2d-o3": ("kinder/DynObstruction2D-o3-v0", "dynobstruction2d", {"num_obstructions": 3}, {}),
}
BP_DEFAULTS = {"max_abstract_plans": 10, "samples_per_step": 3, "max_skill_horizon": 100, "heuristic_name": "hff", "planning_timeout": 60}   # the baseline's own config.yaml
MAX_EVAL_STEPS = 3000


def make(key):
    import kinder
    kinder.register_all_environments()
    return kinder.make(ENVS[key][0], render_mode="rgb_array")


def objects_of(env, obs):
    """{object name: {feature: value}} from a flat observation, through the environment's own devectorizer."""
    st = env.observation_space.devectorize(obs)
    return {o.name: {"type": o.type.name, **{f: float(st.get(o, f)) for f in st.type_features[o.type]}} for o in st}


def schema():
    out = {}
    for key in ENVS:
        env = make(key)
        t = time.perf_counter()
        obs, _ = env.reset(seed=0)
        first_reset = time.perf_counter() - t
        objs = objects_of(env, obs)
        types = {}
        for o in objs.values():
            types.setdefault(o["type"], {"count": 0, "features": [f for f in o if f != "type"]})["count"] += 1
        a = env.action_space
        resets = []
        for s in range(1, 11):
            t = time.perf_counter()
            env.reset(seed=s)
            resets.append(time.perf_counter() - t)
        same_reset = bool(np.array_equal(env.reset(seed=7)[0], env.reset(seed=7)[0])) and not np.array_equal(env.reset(seed=7)[0], env.reset(seed=8)[0])
        rng = np.random.default_rng(0)
        acts = [a.sample() * 0 + rng.uniform(a.low, a.high).astype(a.dtype) for _ in range(300)]

        def roll():
            o, _ = env.reset(seed=3)
            trace, steps = [o], []
            for x in acts:
                t = time.perf_counter()
                o, r, term, trunc, _ = env.step(x)
                steps.append(time.perf_counter() - t)
                trace.append(o)
                if term or trunc:
                    break
            return np.array(trace), steps
        t1, steps = roll()
        t2, _ = roll()
        t = time.perf_counter()
        img = env.render()
        render = time.perf_counter() - t
        spec = env.spec
        out[key] = {"id": ENVS[key][0], "observation_dim": int(np.prod(env.observation_space.shape)), "action_low": [round(float(x), 4) for x in a.low], "action_high": [round(float(x), 4) for x in a.high],
                    "max_episode_steps": spec.max_episode_steps if spec else None, "object_types": types, "objects": len(objs),
                    "reset_is_seeded_and_repeatable": same_reset, "replay_of_300_random_actions_identical": bool(t1.shape == t2.shape and np.array_equal(t1, t2)),
                    "first_reset_s": round(first_reset, 4), "reset_s_mean": round(float(np.mean(resets)), 5), "step_ms_mean": round(1000 * float(np.mean(steps)), 4), "step_ms_p95": round(1000 * float(np.percentile(steps, 95)), 4),
                    "steps_per_second": round(1 / float(np.mean(steps))), "render_ms": round(1000 * render, 2), "render_shape": list(np.asarray(img).shape)}
        env.close()
        print(key, {k: out[key][k] for k in ("observation_dim", "objects", "max_episode_steps", "reset_is_seeded_and_repeatable", "replay_of_300_random_actions_identical", "reset_s_mean", "step_ms_mean", "steps_per_second")}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "schema.json").write_text(json.dumps(out, indent=1) + "\n")


def bp_episode(args):
    """One episode of the benchmark's bilevel planner (its models, predicates, operators, samplers and skills), as in
    kinder-bilevel-planning/experiments/run_experiment.py."""
    key, seed, timeout = args
    import logging
    logging.disable(logging.CRITICAL)
    from kinder_bilevel_planning.agent import AgentFailure, BilevelPlanningAgent
    from kinder_bilevel_planning.env_models import create_bilevel_planning_models
    env = make(key)
    _, family, kw, over = ENVS[key]
    cfg = {**BP_DEFAULTS, **over, "planning_timeout": timeout}
    rec = {"env": key, "seed": seed, "success": False, "steps": 0, "end": None}
    try:
        models = create_bilevel_planning_models(family, env.observation_space, env.action_space, **kw)
        agent = BilevelPlanningAgent(models, seed, **cfg)
        obs, info = env.reset(seed=seed)
        t = time.perf_counter()
        try:
            agent.reset(obs, info)
        except (Exception, AgentFailure) as e:  # noqa: BLE001  the baseline's own runner counts any planning error as a failure
            rec.update(end=f"planning failed: {type(e).__name__}: {str(e)[:120]}", planning_s=round(time.perf_counter() - t, 2))
            return rec
        rec["planning_s"] = round(time.perf_counter() - t, 2)
        t = time.perf_counter()
        for _ in range(MAX_EVAL_STEPS):
            try:
                action = agent.step()
            except (Exception, AgentFailure) as e:  # noqa: BLE001
                rec["end"] = f"execution failed: {type(e).__name__}: {str(e)[:120]}"
                break
            obs, reward, term, trunc, info = env.step(action)
            rec["steps"] += 1
            try:
                agent.update(obs, reward, term or trunc, info)
            except (Exception, AgentFailure) as e:  # noqa: BLE001
                rec["end"] = f"execution failed: {type(e).__name__}: {str(e)[:120]}"
                break
            if term:
                rec.update(success=True, end="goal")
                break
            if trunc:
                rec["end"] = "episode step limit"
                break
        else:
            rec["end"] = "evaluation step limit"
        rec["execution_s"] = round(time.perf_counter() - t, 2)
    except Exception as e:  # noqa: BLE001
        rec["end"] = f"setup failed: {type(e).__name__}: {str(e)[:160]}"
    finally:
        env.close()
    return rec


def bp(key, n, timeout=60, procs=6):
    from multiprocessing import get_context
    with get_context("spawn").Pool(int(procs)) as pool:
        rows = pool.map(bp_episode, [(key, s, float(timeout)) for s in range(int(n))], chunksize=1)
    ok = [r for r in rows if r["success"]]
    ends = {}
    for r in rows:
        k = "goal" if r["success"] else (r["end"] or "?").split(":")[0] + (": " + r["end"].split(":")[1].strip() if ":" in (r["end"] or "") else "")
        ends[k] = ends.get(k, 0) + 1
    out = {"env": key, "planner": "kinder_bilevel_planning.BilevelPlanningAgent with kinder_models (hand-written predicates, operators, samplers, skills)", "config": {**BP_DEFAULTS, **ENVS[key][3], "planning_timeout": float(timeout)},
           "seeds": int(n), "success": len(ok), "ends": ends, "steps_mean_when_solved": round(float(np.mean([r["steps"] for r in ok])), 1) if ok else None,
           "planning_s_mean": round(float(np.mean([r.get("planning_s", 0) for r in rows])), 2), "planning_s_max": round(float(np.max([r.get("planning_s", 0) for r in rows])), 2), "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"bp_{key}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


def transitions(n_seeds=10, horizon=400):
    """What moves when the robot acts, in the dynamic candidates and one kinematic control. Per step: which non-robot
    objects changed pose. Actions: the bilevel planner's own skill executions where it has models, else random actions
    biased toward the objects. No model is fitted."""
    out = {}
    for key, mode in (("dynpushpullhook2d-o5", "bp"), ("dynobstruction2d-o3", "bp"), ("dynscooppour2d-o10", "random"), ("dynpushpullhook2d-o5", "random"), ("clutteredstorage2d-b7", "bp")):
        env = make(key)
        moved_counts, per_step_disp, vel_changes, rot_changes, n_steps, repeat_spread, multi = [], [], 0, 0, 0, [], 0
        for seed in range(int(n_seeds)):
            obs, info = env.reset(seed=seed)
            agent = None
            if mode == "bp":
                import logging
                logging.disable(logging.CRITICAL)
                from kinder_bilevel_planning.agent import BilevelPlanningAgent
                from kinder_bilevel_planning.env_models import create_bilevel_planning_models
                _, family, kw, over = ENVS[key]
                try:
                    agent = BilevelPlanningAgent(create_bilevel_planning_models(family, env.observation_space, env.action_space, **kw), seed, **{**BP_DEFAULTS, **over, "planning_timeout": 30.0})
                    agent.reset(obs, info)
                except BaseException:  # noqa: BLE001  no plan: this seed contributes nothing
                    continue
            rng, prev = np.random.default_rng(seed), objects_of(env, obs)
            for _ in range(int(horizon)):
                try:
                    a = agent.step() if agent is not None else rng.uniform(env.action_space.low, env.action_space.high).astype(env.action_space.dtype)
                except BaseException:  # noqa: BLE001
                    break
                obs, r, term, trunc, info = env.step(a)
                if agent is not None:
                    try:
                        agent.update(obs, r, term or trunc, info)
                    except BaseException:  # noqa: BLE001
                        break
                cur = objects_of(env, obs)
                moved = []
                for n, o in cur.items():
                    p = prev.get(n)
                    if p is None or "robot" in o["type"] or o.get("static", 0) == 1:
                        continue
                    d = float(np.hypot(o["x"] - p["x"], o["y"] - p["y"]))
                    if d > 1e-4:
                        moved.append(n)
                        per_step_disp.append(d)
                    rot_changes += abs(o.get("theta", 0) - p.get("theta", 0)) > 1e-3
                    vel_changes += any(abs(o.get(k, 0) - p.get(k, 0)) > 1e-3 for k in ("vx", "vy", "omega"))
                moved_counts.append(len(moved))
                multi += len(moved) >= 2
                n_steps += 1
                prev = cur
                if term or trunc:
                    break
        # stochasticity: the same seed and the same actions twice
        for seed in range(3):
            finals = []
            for _ in range(2):
                o, _ = env.reset(seed=seed)
                rng = np.random.default_rng(100 + seed)
                for _ in range(200):
                    o, *_ = env.step(rng.uniform(env.action_space.low, env.action_space.high).astype(env.action_space.dtype))
                finals.append(o)
            repeat_spread.append(float(np.max(np.abs(finals[0] - finals[1]))))
        mc = np.array(moved_counts) if moved_counts else np.zeros(1)
        out[f"{key} [{mode}]"] = {"steps": n_steps, "steps_with_any_object_moving": int((mc >= 1).sum()), "steps_with_two_or_more_objects_moving": int(multi), "max_objects_moving_in_one_step": int(mc.max()),
                                  "share_of_steps_with_two_or_more_moving": round(float(multi / max(1, n_steps)), 4), "object_step_displacement_m_mean": round(float(np.mean(per_step_disp)), 5) if per_step_disp else 0.0,
                                  "object_step_displacement_m_p95": round(float(np.percentile(per_step_disp, 95)), 5) if per_step_disp else 0.0, "object_steps_with_rotation_change": int(rot_changes), "object_steps_with_velocity_change": int(vel_changes),
                                  "max_abs_state_difference_between_two_identical_replays": max(repeat_spread)}
        env.close()
        print(key, mode, out[f"{key} [{mode}]"], flush=True)
    (OUT / "transitions.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "schema":
        schema()
    elif cmd == "bp":
        bp(a[0], a[1], **kw)
    elif cmd == "transitions":
        transitions(**kw)
    else:
        sys.exit(__doc__)
