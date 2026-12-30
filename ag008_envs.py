#!/usr/bin/env python3
"""AG008: DynPushPullHook2D (PyMunk contact dynamics) at the level of the baseline's parameterized skills: an adapter
with the same six verbs as the other families, and zero-cost diagnostics. CPU; no model call; isolated KinDER
interpreter only; KinDER and its baselines are used unmodified.

  PY=/home/user/workspace/robot_policy/external/ag003/.venv/bin/python
  $PY ag008_envs.py probe [seeds=20]          docs/agent_ag008/hook_probe.json       what the three-skill sequence achieves, by parameter
  $PY ag008_envs.py transitions [seeds=20]    docs/agent_ag008/hook_transitions.json  what moves during a pull; simple predictors of the outcome
  $PY ag008_envs.py run <program.py> <lo> <hi> [sizes=0,1,5] [out=...]

The task: bring the target block from the upper region onto the middle wall (the environment's predicate: the block
touches the middle wall). Skills (declared ranges): grasp_hook(robot, hook; arm 0..1)  prehook(robot, hook, target_block;
hook angle pi/3..2pi/3, dx -0.05..0, dy -0.05..0)  hookdown(robot; one unused number)  move(robot; x, y, theta, arm,
finger gap, each 0..1). A skill whose controller raises is reported as `failed`."""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")
OUT = Path(__file__).resolve().parent / "docs" / "agent_ag008"
MAX_SKILL_STEPS, MAX_EPISODE_STEPS = 600, 3000
SKILLS = ("grasp_hook", "prehook", "hookdown", "move")


class HookSkillEnv:
    def __init__(self, obstructions):
        import kinder
        from kinder_models.dynamic2d.dyn_pushpullhook2d.parameterized_skills import create_lifted_controllers
        kinder.register_all_environments()
        self.env = kinder.make(f"kinder/DynPushPullHook2D-o{obstructions}-v0")
        self.lifted, self.steps, self.done = create_lifted_controllers(self.env.action_space), 0, False

    def reset(self, task_id=None, seed=0):
        self.obs, _ = self.env.reset(seed=seed)
        self.steps, self.done = 0, False
        return self.observe()

    def _state(self):
        return self.env.observation_space.devectorize(self.obs)

    def observe(self):
        st, out = self._state(), {"objects": {}, "goal_met": self.done}
        for o in st:
            out["objects"][o.name] = {"type": o.type.name, **{k: round(float(st.get(o, k)), 4) for k in st.type_features[o.type] if not k.startswith("color") and not k.startswith("z_order")}}
        out["objects"]["target_block"]["on_goal"] = bool(self.done)
        return out

    def available_actions(self):
        return [{"skill": n, "object_types": [v.type.name for v in self.lifted[n].variables], "params": {"low": [round(float(x), 4) for x in self.lifted[n].params_space.low], "high": [round(float(x), 4) for x in self.lifted[n].params_space.high]}} for n in SKILLS]

    def check_action(self, action):
        return {"available": False, "reason": "the environment has no feasibility check; outcomes are known only by executing"}

    def execute_action(self, action):
        st = self._state()
        try:
            lifted = self.lifted[action["skill"]]
            objs = [st.get_object_from_name(n) for n in action["objects"]]
            params = [float(x) for x in action.get("params", [])]
            if len(objs) != len(lifted.variables) or not all(o.is_instance(v.type) for o, v in zip(objs, lifted.variables)):
                raise ValueError("objects do not match the skill's signature")
            lo, hi = lifted.params_space.low, lifted.params_space.high
            if len(params) != len(lo) or any(p < a - 1e-6 or p > b + 1e-6 for p, a, b in zip(params, lo, hi)):
                raise ValueError(f"params must be {len(lo)} numbers within {[round(float(x), 4) for x in lo]} .. {[round(float(x), 4) for x in hi]}")
        except (KeyError, ValueError, TypeError) as e:
            return {"status": "invalid", "reason": str(e), "steps": 0, "observation": self.observe()}
        c = lifted.ground(objs)
        c.reset(st, tuple(params))          # always a sequence: this skill library asserts it (a bare number made every grasp raise in the first probe)
        n, status, reason = 0, "completed", None
        try:
            while not c.terminated():
                if n >= MAX_SKILL_STEPS:
                    status = "step_limit"
                    break
                self.obs, _, term, _, _ = self.env.step(c.step())
                n += 1
                c.observe(self._state())
                if term:
                    self.done = True
                    break
        except KeyboardInterrupt:
            raise
        except BaseException as e:  # noqa: BLE001  the baseline's sampling failures are not Exception subclasses
            status, reason = "failed", f"{type(e).__name__}: {str(e)[:80]}"
        self.steps += n
        return {"status": status, **({"reason": reason} if reason else {}), "steps": n, "observation": self.observe()}

    def verify_goal(self):
        return bool(self.done)


def pull(env, seed, arm, theta, dx, dy, record=False):
    """The baseline's own three-skill sequence with given parameters, from a fresh reset."""
    o0 = env.reset(seed=seed)
    trace = [o0] if record else None
    r1 = env.execute_action({"skill": "grasp_hook", "objects": ["robot", "hook"], "params": [arm]})
    held = r1["observation"]["objects"]["hook"]["held"] > 0.5
    r2 = env.execute_action({"skill": "prehook", "objects": ["robot", "hook", "target_block"], "params": [theta, dx, dy]}) if not env.done else r1
    pre = r2["observation"]
    r3 = env.execute_action({"skill": "hookdown", "objects": ["robot"], "params": [0.0]}) if not env.done else r2
    if record:
        trace += [r1["observation"], pre, r3["observation"]]
    return {"success": bool(env.verify_goal()), "held_after_grasp": bool(held), "statuses": [r1["status"], r2["status"], r3["status"]], "steps": env.steps, "trace": trace}


GRID = [(a, t, dx, dy) for a in (0.1, 0.3, 0.5, 0.7, 0.9) for t in (np.pi / 3, np.pi / 2, 2 * np.pi / 3) for dx in (-0.05, 0.0) for dy in (-0.05, 0.0)]


def _probe_one(args):
    k, seed = args
    env = HookSkillEnv(k)
    return [{"o": k, "seed": seed, "arm": a, "theta": round(float(t), 3), "dx": dx, "dy": dy, **{x: v for x, v in pull(env, seed, a, float(t), dx, dy).items() if x != "trace"}} for a, t, dx, dy in GRID]


def probe(seeds=20, procs=8):
    from multiprocessing import get_context
    with get_context("spawn").Pool(int(procs)) as p:
        rows = [r for rs in p.map(_probe_one, [(k, s) for k in (0, 1, 5) for s in range(int(seeds))], chunksize=1) for r in rs]
    out = {"what": "DynPushPullHook2D: grasp_hook, prehook, hookdown with each of 60 parameter settings from identical resets, development seeds 0..%d. A DIAGNOSTIC of what one attempt achieves, not a policy" % (int(seeds) - 1), "grid": len(GRID)}
    for k in (0, 1, 5):
        rs = [r for r in rows if r["o"] == k]
        per_seed = {}
        for r in rs:
            per_seed.setdefault(r["seed"], []).append(r["success"])

        def by(key):
            t = {}
            for r in rs:
                t.setdefault(str(r[key]), [0, 0])
                t[str(r[key])][0] += r["success"]
                t[str(r[key])][1] += 1
            return t
        best = {}
        for r in rs:
            g = (r["arm"], r["theta"], r["dx"], r["dy"])
            best[g] = best.get(g, 0) + r["success"]
        top = max(best.items(), key=lambda kv: kv[1])
        out[f"o{k}"] = {"seeds": len(per_seed), "attempts": len(rs), "attempts_succeeding": sum(r["success"] for r in rs), "hook_held_after_grasp": sum(r["held_after_grasp"] for r in rs), "seeds_where_some_setting_succeeds": sum(any(v) for v in per_seed.values()),
                        "seeds_where_every_setting_succeeds": sum(all(v) for v in per_seed.values()), "mean_share_of_settings_succeeding": round(float(np.mean([np.mean(v) for v in per_seed.values()])), 3), "best_single_setting": [list(top[0]), top[1]],
                        "by_arm": by("arm"), "by_theta": by("theta"), "by_dx": by("dx"), "by_dy": by("dy"), "statuses": {}}
        for r in rs:
            s = ",".join(r["statuses"])
            out[f"o{k}"]["statuses"][s] = out[f"o{k}"]["statuses"].get(s, 0) + 1
        print(f"o{k}", {x: v for x, v in out[f"o{k}"].items() if x not in ("statuses",)}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hook_probe.json").write_text(json.dumps(out, indent=1) + "\n")


def _trans_one(args):
    k, seed = args
    env, rows = HookSkillEnv(k), []
    rng = np.random.default_rng(seed)
    for _ in range(6):
        a, t, dx, dy = float(rng.uniform(0.2, 0.8)), float(rng.uniform(np.pi / 3, 2 * np.pi / 3)), float(rng.uniform(-0.05, 0)), float(rng.uniform(-0.05, 0))
        r = pull(env, seed, a, t, dx, dy, record=True)
        o0, pre, post = r["trace"][0]["objects"], r["trace"][2]["objects"], r["trace"][3]["objects"]
        others = [n for n in o0 if n.startswith("obstruction")]
        d = lambda x, y, n: float(np.hypot(y[n]["x"] - x[n]["x"], y[n]["y"] - x[n]["y"]))  # noqa: E731
        rows.append({"o": k, "seed": seed, "params": [a, t, dx, dy], "success": r["success"], "held": r["held_after_grasp"], "block_before_pull": [pre["target_block"]["x"], pre["target_block"]["y"], pre["target_block"]["theta"]],
                     "block_after_pull": [post["target_block"]["x"], post["target_block"]["y"], post["target_block"]["theta"]], "block_moved_before_the_pull_m": d(o0, pre, "target_block"), "block_displacement_m": d(pre, post, "target_block"),
                     "block_rotation_rad": abs(float((post["target_block"]["theta"] - pre["target_block"]["theta"] + np.pi) % (2 * np.pi) - np.pi)), "hook_dy": post["hook"]["y"] - pre["hook"]["y"], "robot_dy": post["robot"]["y"] - pre["robot"]["y"],
                     "obstructions_moved_over_1cm": sum(d(o0, post, n) > 0.01 for n in others), "obstructions": len(others), "max_obstruction_displacement_m": max([d(o0, post, n) for n in others] or [0.0]),
                     "block_hook_dx_before": pre["target_block"]["x"] - pre["hook"]["x"], "block_hook_dy_before": pre["target_block"]["y"] - pre["hook"]["y"]})
    return rows


def transitions(seeds=20, procs=8):
    from multiprocessing import get_context
    with get_context("spawn").Pool(int(procs)) as p:
        rows = [r for rs in p.map(_trans_one, [(k, s) for k in (0, 1, 5) for s in range(int(seeds))], chunksize=1) for r in rs]
    out = {"what": "object-centric before/after records of the pull (hookdown) with random parameters; development seeds; 6 attempts per seed", "records": len(rows)}
    for k in (0, 1, 5):
        rs = [r for r in rows if r["o"] == k and r["held"]]
        if not rs:
            continue
        y = np.array([r["success"] for r in rs], float)
        disp = np.array([r["block_displacement_m"] for r in rs])
        # predictors of the block's displacement in the pull
        commanded = np.array([abs(r["robot_dy"]) for r in rs])                       # "the block goes where the hook goes"
        persist = np.zeros(len(rs))                                                 # "nothing moves"
        feats = np.array([[1.0, r["params"][0], r["params"][1], r["params"][2], r["params"][3], r["block_hook_dx_before"], r["block_hook_dy_before"]] for r in rs])
        idx = np.arange(len(rs))
        train, test = idx[[r["seed"] % 2 == 0 for r in rs]], idx[[r["seed"] % 2 == 1 for r in rs]]                    # split by scene, not by attempt
        w = np.linalg.lstsq(feats[train], disp[train], rcond=None)[0] if len(train) > 8 else np.zeros(feats.shape[1])
        lin = feats @ w
        mae = lambda pred: round(float(np.mean(np.abs(pred[test] - disp[test]))), 4) if len(test) else None  # noqa: E731
        base = float(np.mean(y[train])) if len(train) else 0.0
        out[f"o{k}"] = {"attempts_with_the_hook_held": len(rs), "success_rate": round(float(y.mean()), 3), "block_displacement_m_mean": round(float(disp.mean()), 3), "block_displacement_m_sd": round(float(disp.std()), 3),
                        "block_rotation_rad_mean": round(float(np.mean([r["block_rotation_rad"] for r in rs])), 3), "block_already_moved_by_prehook_over_1cm": sum(r["block_moved_before_the_pull_m"] > 0.01 for r in rs),
                        "attempts_with_an_obstruction_moved_over_1cm": sum(r["obstructions_moved_over_1cm"] > 0 for r in rs), "max_obstruction_displacement_m": round(max(r["max_obstruction_displacement_m"] for r in rs), 3),
                        "same_scene_spread_of_outcome": round(float(np.mean([np.std([r["success"] for r in rs if r["seed"] == s]) for s in {r["seed"] for r in rs}])), 3),
                        "displacement_prediction_mae_m_on_other_scenes": {"nothing moves": mae(persist), "block follows the hook (commanded)": mae(commanded), "linear in parameters and relative pose": mae(lin), "mean of training scenes": mae(np.full(len(rs), disp[train].mean() if len(train) else 0.0))},
                        "success_prediction_accuracy_on_other_scenes": {"always the majority class": round(float(np.mean((base > 0.5) == y[test])), 3) if len(test) else None,
                                                                        "commanded pull reaches the goal (hook travel > 0.5 m)": round(float(np.mean((commanded[test] > 0.5) == y[test])), 3) if len(test) else None}}
        print(f"o{k}", out[f"o{k}"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hook_transitions.json").write_text(json.dumps(out, indent=1) + "\n")
    (OUT / "hook_transition_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def run_one(args):
    path, k, seed = args
    ns = {}
    exec(compile(Path(path).read_text(), path, "exec"), ns)        # evaluation harness; reference or frozen source
    env, prog, last, t0 = HookSkillEnv(k), ns["SkillApproach"](), None, time.perf_counter()
    obs = env.reset(seed=seed)
    prog.reset(obs)
    skills, end = 0, None
    while not env.verify_goal() and env.steps < MAX_EPISODE_STEPS and skills < 60:
        a = prog.act({**obs, "steps_left": MAX_EPISODE_STEPS - env.steps}, last)
        if a.get("stop"):
            end = "program stopped"
            break
        r = env.execute_action(a)
        obs, last = r["observation"], {"status": r["status"], "steps": r["steps"], "action": a}
        skills += 1
    return {"o": k, "seed": seed, "success": bool(env.verify_goal()), "skills": skills, "simulator_steps": env.steps, "end": "goal" if env.verify_goal() else end or ("step budget" if env.steps >= MAX_EPISODE_STEPS else "decision limit"), "wall_s": round(time.perf_counter() - t0, 2)}


def run(program, lo, hi, sizes="0,1,5", out=None, procs=8):
    from multiprocessing import get_context
    res = {"program": str(program), "seeds": [int(lo), int(hi)], "results": {}}
    for k in [int(x) for x in str(sizes).split(",")]:
        with get_context("spawn").Pool(int(procs)) as p:
            rows = p.map(run_one, [(str(program), k, s) for s in range(int(lo), int(hi) + 1)], chunksize=1)
        ends = {}
        for r in rows:
            ends[r["end"]] = ends.get(r["end"], 0) + 1
        res["results"][f"o{k}"] = {"seeds": len(rows), "success": sum(r["success"] for r in rows), "skills_mean": round(float(np.mean([r["skills"] for r in rows])), 1), "simulator_steps_mean": round(float(np.mean([r["simulator_steps"] for r in rows])), 1), "ends": ends, "rows": rows}
        print(Path(program).name, f"o{k}", {x: v for x, v in res["results"][f"o{k}"].items() if x != "rows"}, flush=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    fn = {"probe": probe, "transitions": transitions, "run": run}.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    fn(*a, **kw)
