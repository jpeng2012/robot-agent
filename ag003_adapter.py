#!/usr/bin/env python3
"""AG003: a minimal skill-level adapter over one KinDER environment family, as a SMOKE TEST of the interface the
existing agent framework would need. Not an agent, not a framework, no model call. Runs under the isolated KinDER
environment (see ag003_probe.py); V2 is not imported and is unaffected.

  $PY ag003_adapter.py smoke [seeds=20]        docs/agent_ag003/adapter_smoke.json
  $PY ag003_adapter.py grasp_sweep [seeds=20] [buttons=3,5]     docs/agent_ag003/grasp_sweep.json

The interface (the same six verbs as V2's black-box server, so one agent loop could drive either backend):
  reset(task_id, seed) -> observation          observe() -> observation          verify_goal() -> bool
  available_actions()  -> [{skill, object_types, params: {low, high}}]
  check_action(action) -> {"available": False}     KinDER has no feasibility check of its own; none is invented here
  execute_action({"skill", "objects", "params"}) -> {"status", "steps", "observation"}
An action is one PARAMETERIZED SKILL, executed to its end by the benchmark's hand-written controller (bounded number of
simulator steps), never one low-level step. The controllers come from kinder-baselines (kinder_models): they are a
baseline's capability, NOT the environment's. KinDER itself exposes only 5-dimensional low-level actions.

The scripted rule below is the simplest conventional policy at this level: press what the robot can reach, pick the
stick up with a sampled grasp, press the rest with it. It measures how much a rule solves before any search or
synthesis; it is not a proposed method."""
import json
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "docs" / "agent_ag003"
MAX_SKILL_STEPS = 400


class KinderSkillEnv:
    """StickButton2D at the level of the baseline's parameterized skills."""

    SKILLS = {"robot_press_button": "robot_press_button_from_nothing", "pick_stick": "pick_stick_from_nothing", "stick_press_button": "stick_press_button_from_nothing", "place_stick": "robot_place_stick"}

    def __init__(self, env_id):
        import kinder
        from kinder_models.kinematic2d.envs.stickbutton2d.parameterized_skills import create_lifted_controllers
        kinder.register_all_environments()
        self.env = kinder.make(env_id)
        self.lifted = create_lifted_controllers(self.env.action_space)
        self.steps = 0

    def reset(self, task_id=None, seed=0):
        self.obs, _ = self.env.reset(seed=seed)
        self.steps, self.done = 0, False
        return self.observe()

    def _state(self):
        return self.env.observation_space.devectorize(self.obs)

    def observe(self):
        st, out = self._state(), {"objects": {}, "goal_met": self.done}
        for o in st:
            f = {k: round(float(st.get(o, k)), 4) for k in st.type_features[o.type] if not k.startswith("color") and k != "z_order"}
            if o.name.startswith("button"):
                f["pressed"] = bool(st.get(o, "color_g") > 0.5 and st.get(o, "color_r") < 0.5)
            out["objects"][o.name] = {"type": o.type.name, **f}
        return out

    def available_actions(self):
        return [{"skill": name, "object_types": [v.type.name for v in self.lifted[key].variables], "params": {"low": self.lifted[key].params_space.low.tolist(), "high": self.lifted[key].params_space.high.tolist()}} for name, key in self.SKILLS.items()]

    def check_action(self, action):
        return {"available": False, "reason": "the environment has no feasibility check; outcomes are known only by executing"}

    def execute_action(self, action):
        st = self._state()
        try:
            lifted = self.lifted[self.SKILLS[action["skill"]]]
            objs = [st.get_object_from_name(n) for n in action["objects"]]
            params = [float(x) for x in action.get("params", [])]
            if len(objs) != len(lifted.variables) or not all(o.is_instance(v.type) for o, v in zip(objs, lifted.variables)):
                raise ValueError("objects do not match the skill's signature")
            lo, hi = lifted.params_space.low, lifted.params_space.high
            if len(params) != len(lo) or any(p < a or p > b for p, a, b in zip(params, lo, hi)):
                raise ValueError(f"params must be {len(lo)} numbers within {lo.tolist()} .. {hi.tolist()}")
        except (KeyError, ValueError, TypeError) as e:
            return {"status": "invalid", "reason": str(e), "steps": 0, "observation": self.observe()}
        c = lifted.ground(objs)
        c.reset(st, tuple(params) if len(params) > 1 else params[0])
        n, status = 0, "completed"
        try:
            while not c.terminated():
                if n >= MAX_SKILL_STEPS:
                    status = "step_limit"
                    break
                self.obs, _, term, trunc, _ = self.env.step(c.step())
                n += 1
                c.observe(self._state())
                if term:
                    self.done = True
                    break
        except Exception as e:  # noqa: BLE001  a controller that cannot make its plan is a failed skill, reported as such
            status = f"failed: {type(e).__name__}"
        self.steps += n
        return {"status": status, "steps": n, "observation": self.observe()}

    def verify_goal(self):
        return bool(self.done)


def rule_episode(env, seed, tries=6):
    """Press directly what can be pressed; then pick the stick with sampled grasps and press the rest."""
    rng, t0 = np.random.default_rng(seed), time.perf_counter()
    obs, decisions, picks = env.reset(seed=seed), 0, 0
    unpressed = lambda o: sorted(n for n, x in o["objects"].items() if n.startswith("button") and not x["pressed"])  # noqa: E731
    for b in unpressed(obs):
        obs = env.execute_action({"skill": "robot_press_button", "objects": ["robot", b], "params": [0.0]})["observation"]
        decisions += 1
        if env.verify_goal():
            break
    direct_left = len(unpressed(obs))
    while not env.verify_goal() and picks < tries and env.steps < 3000:
        picks += 1
        r = env.execute_action({"skill": "pick_stick", "objects": ["robot", "stick"], "params": [float(rng.uniform(0, 1)), float(rng.uniform(0, 1))]})
        decisions += 1
        for b in unpressed(r["observation"]):
            env.execute_action({"skill": "stick_press_button", "objects": ["robot", "stick", b], "params": [0.0]})
            decisions += 1
            if env.verify_goal():
                break
        if not env.verify_goal():
            env.execute_action({"skill": "place_stick", "objects": ["robot", "stick"], "params": [0.0]})
            decisions += 1
    return {"seed": seed, "success": env.verify_goal(), "skill_decisions": decisions, "stick_picks": picks, "buttons_left_after_direct_presses": direct_left, "simulator_steps": env.steps, "wall_s": round(time.perf_counter() - t0, 3)}


def smoke(seeds=20):
    out = {"what": "interface smoke test and a scripted skill-level rule on StickButton2D; one episode per seed; not a comparative experiment", "max_skill_steps": MAX_SKILL_STEPS}
    for b in (1, 3, 5, 10):
        env = KinderSkillEnv(f"kinder/StickButton2D-b{b}-v0")
        if b == 1:
            first = env.reset(seed=0)
            out["available_actions"] = env.available_actions()
            out["example_observation"] = first
            out["check_action"] = env.check_action({})
            out["invalid_action_reply"] = {k: v for k, v in env.execute_action({"skill": "pick_stick", "objects": ["robot", "button0"], "params": [0.5, 0.5]}).items() if k != "observation"}
        rows = [rule_episode(env, s) for s in range(int(seeds))]
        ok = [r for r in rows if r["success"]]
        out[f"b{b}"] = {"seeds": len(rows), "success": len(ok), "skill_decisions_mean": round(float(np.mean([r["skill_decisions"] for r in rows])), 1), "stick_picks_mean": round(float(np.mean([r["stick_picks"] for r in rows])), 2),
                        "needed_the_stick": sum(r["buttons_left_after_direct_presses"] > 0 for r in rows), "first_grasp_sufficed": sum(r["success"] and r["stick_picks"] <= 1 for r in rows),
                        "simulator_steps_mean": round(float(np.mean([r["simulator_steps"] for r in rows])), 1), "wall_s_mean": round(float(np.mean([r["wall_s"] for r in rows])), 3), "rows": rows}
        print(f"b{b}", {k: v for k, v in out[f"b{b}"].items() if k != "rows"}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "adapter_smoke.json").write_text(json.dumps(out, indent=1) + "\n")


def grasp_sweep(seeds=20, buttons="3,5"):
    """How much the one continuous choice matters: for each seed, every grasp of a fixed 5 x 3 grid (position along the
    stick x arm extension) is tried in its own fresh episode: direct presses, ONE pick with that grasp, stick presses.
    Reports the share of grasps that complete the task and whether any does."""
    grid = [(r, a) for r in (0.03, 0.25, 0.5, 0.75, 0.97) for a in (0.2, 0.6, 1.0)]
    out = {"what": "diagnostic sweep of the pick_stick parameters on StickButton2D; one fresh episode per (seed, grasp); a single pick per episode", "grid": grid}
    for b in [int(x) for x in str(buttons).split(",")]:
        env, rows = KinderSkillEnv(f"kinder/StickButton2D-b{b}-v0"), []
        for seed in range(int(seeds)):
            ok = []
            for r, a in grid:
                obs = env.reset(seed=seed)
                for n in sorted(k for k, x in obs["objects"].items() if k.startswith("button")):
                    env.execute_action({"skill": "robot_press_button", "objects": ["robot", n], "params": [0.0]})
                    if env.verify_goal():
                        break
                if not env.verify_goal():
                    o = env.execute_action({"skill": "pick_stick", "objects": ["robot", "stick"], "params": [r, a]})["observation"]
                    for n in sorted(k for k, x in o["objects"].items() if k.startswith("button") and not x["pressed"]):
                        env.execute_action({"skill": "stick_press_button", "objects": ["robot", "stick", n], "params": [0.0]})
                        if env.verify_goal():
                            break
                ok.append(bool(env.verify_goal()))
            rows.append({"seed": seed, "grasps_completing": sum(ok), "of": len(grid), "which": [g for g, k in zip(grid, ok) if k]})
        share = [r["grasps_completing"] / r["of"] for r in rows]
        per_grasp = {str(g): sum(g in [tuple(w) for w in r["which"]] for r in rows) for g in grid}
        out[f"b{b}"] = {"seeds": len(rows), "seeds_where_some_grasp_completes": sum(r["grasps_completing"] > 0 for r in rows), "seeds_where_every_grasp_completes": sum(r["grasps_completing"] == r["of"] for r in rows),
                        "mean_share_of_grasps_completing": round(float(np.mean(share)), 3), "best_single_fixed_grasp": max(per_grasp.items(), key=lambda kv: kv[1]), "seeds_completed_per_grasp": per_grasp, "rows": rows}
        print(f"b{b}", {k: v for k, v in out[f"b{b}"].items() if k != "rows"}, flush=True)
    (OUT / "grasp_sweep.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[2:] if "=" in x)
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        smoke(**kw)
    elif len(sys.argv) > 1 and sys.argv[1] == "grasp_sweep":
        grasp_sweep(**kw)
    else:
        sys.exit(__doc__)
