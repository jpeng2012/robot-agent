#!/usr/bin/env python3
"""AG004: the StickButton2D decision problem at the level of the baseline's parameterized skills, and cheap
conventional policies for it (CPU; no model call; nothing of V2 or the agent is imported).

Runs under the isolated KinDER interpreter (see ag003_probe.py):
  PY=/home/user/workspace/robot_policy/external/ag003/.venv/bin/python
  $PY ag004_stickbutton.py calibrate                       docs/agent_ag004/calibration.json   (development seeds)
  $PY ag004_stickbutton.py validate                        docs/agent_ag004/model_validation.json
  $PY ag004_stickbutton.py oracle <dev|heldout>            docs/agent_ag004/oracle_<split>.json   DIAGNOSTIC, not a policy
  $PY ag004_stickbutton.py run <dev|heldout> [methods=..]  docs/agent_ag004/policies_<split>.json
  $PY ag004_stickbutton.py planner <dev|heldout>           docs/agent_ag004/planner_<split>.json  the benchmark's bilevel planner

What the environment is (verified in `calibrate` and `validate`, not assumed):
  - the robot base cannot enter the table (upper half of the world); its arm (at most 0.2 long) and a held stick can
  - a button is pressed when the robot or the stick TOUCHES it; buttons collide with nothing
  - the stick is 1.25 long, always vertical; a pick fixes the offset between the robot and the stick's far end
  - the four shipped skills are open-loop straight-line moves; a step that would collide is rejected whole, so a
    blocked skill stops short and still reports "completed"; `stick_press_button` aims the stick's FAR END at the button
  - the stick can be put down and picked again

Deployable policies act in ONE episode from observations only. `oracle` tries every grasp from identical resets and
looks at the outcome afterwards; it is a diagnostic of how much one grasp decides and is never reported as a policy."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import ag003_adapter as A

OUT = Path(__file__).resolve().parent / "docs" / "agent_ag004"
SPLITS = {"dev": range(0, 100), "heldout": range(1000, 1100)}       # disjoint seed ranges; the held-out range is used once, after the freeze
VARIANTS = (1, 3, 5, 10)
MAX_EPISODE_STEPS = 3000                                            # the baseline runner's own max_eval_steps
GRASPS = {f"{side}{int(arm * 100)}": (ratio, arm) for side, ratio in (("left", 0.03), ("bottom", 0.5), ("right", 0.97)) for arm in (0.1, 0.2)}
GRID15 = [(r, a) for r in (0.03, 0.25, 0.5, 0.75, 0.97) for a in (0.1, 0.15, 0.2)]      # AG003's grid with arm values the robot can actually reach
BUTTON_R, BASE_R = 0.05, 0.1


def env_for(b):
    return A.KinderSkillEnv(f"kinder/StickButton2D-b{b}-v0")


def act(env, skill, objects, params=(0.0,)):
    return env.execute_action({"skill": skill, "objects": list(objects), "params": [float(p) for p in params]})


def buttons(obs, pressed=False):
    return sorted(n for n, x in obs["objects"].items() if n.startswith("button") and x["pressed"] == pressed)


def far_end(obs):
    s = obs["objects"]["stick"]
    return s["x"] + s["width"], s["y"] + s["height"]


def offset(obs):
    """Vector from the robot to the stick's far end: fixed while the stick is held."""
    fx, fy = far_end(obs)
    r = obs["objects"]["robot"]
    return fx - r["x"], fy - r["y"]


def is_held(env, obs):
    """Deployable test of a pick: the vacuum is on and the gripper tip is at the stick. Read from the observation."""
    r, s = obs["objects"]["robot"], obs["objects"]["stick"]
    if r["vacuum"] < 0.5:
        return False
    tip = (r["x"] + math.cos(r["theta"]) * (r["arm_joint"] + r["gripper_width"]), r["y"] + math.sin(r["theta"]) * (r["arm_joint"] + r["gripper_width"]))
    dx = max(s["x"] - tip[0], 0.0, tip[0] - (s["x"] + s["width"]))
    dy = max(s["y"] - tip[1], 0.0, tip[1] - (s["y"] + s["height"]))
    return math.hypot(dx, dy) <= r["gripper_width"] + 0.012


# ---------------------------------------------------------------- phase A: calibration and model

def calibrate(seeds=20):
    env = env_for(3)
    out = {"what": "measured on development seeds 0..%d of StickButton2D-b3; constants used by the geometric policy" % (int(seeds) - 1)}

    def drive(a, n=200):
        for scale, k in ((1.0, n), (0.04, 30)):          # full steps, then 2 mm steps up to the obstacle
            for _ in range(k):
                env.obs, *_ = env.env.step(np.array([a[0] * scale, a[1] * scale, 0, 0, a[4]], dtype=np.float32))
        return env.observe()["objects"]["robot"]
    lo_x, hi_x, lo_y, hi_y = [], [], [], []
    for s in range(int(seeds)):
        env.reset(seed=s)
        hi_y.append(drive([0, 0.05, 0, 0, 0])["y"])
        lo_y.append(drive([0, -0.05, 0, 0, 0])["y"])
        lo_x.append(drive([-0.05, 0, 0, 0, 0])["x"])
        hi_x.append(drive([0.05, 0, 0, 0, 0])["x"])
    out["base_region"] = {"x": [round(min(lo_x), 4), round(max(hi_x), 4)], "y": [round(min(lo_y), 4), round(max(hi_y), 4)], "spread": [round(float(np.ptp(v)), 4) for v in (lo_x, hi_x, lo_y, hi_y)],
                          "note": "where the base centre can be: the least obstructed limit over the seeds (in some seeds the stick stops the gripper earlier, hence the spread). The upper limit in y is the table edge. Resolved to 2 mm"}
    out["grasps"] = {}
    for name, (ratio, arm) in GRASPS.items():
        offs, held, steps = [], 0, []
        for s in range(int(seeds)):
            env.reset(seed=s)
            r = act(env, "pick_stick", ["robot", "stick"], (ratio, arm))
            steps.append(r["steps"])
            if is_held(env, r["observation"]):
                held += 1
                offs.append(offset(r["observation"]))
        o = np.array(offs) if offs else np.zeros((1, 2))
        out["grasps"][name] = {"params": [ratio, arm], "held": held, "of": int(seeds), "offset_far_end_minus_robot": [round(float(o[:, 0].mean()), 4), round(float(o[:, 1].mean()), 4)],
                               "offset_spread": [round(float(np.ptp(o[:, 0])), 5), round(float(np.ptp(o[:, 1])), 5)], "skill_steps_mean": round(float(np.mean(steps)), 1)}
    # arm values beyond the arm length: the parameter space allows them, the robot cannot do them
    bad = 0
    for s in range(int(seeds)):
        env.reset(seed=s)
        bad += is_held(env, act(env, "pick_stick", ["robot", "stick"], (0.5, 0.6))["observation"])
    out["arm_parameter_beyond_the_arm_length"] = {"params": [0.5, 0.6], "held": bad, "of": int(seeds), "note": "pick_stick's parameter space is [0, 1] for the arm; the arm reaches 0.1 to 0.2. AG003's sweep and random rule drew values up to 1.0"}
    # does a held-stick check agree with whether the stick then moves with the robot?
    agree = n = 0
    for s in range(int(seeds)):
        for ratio, arm in GRASPS.values():
            env.reset(seed=s)
            o = act(env, "pick_stick", ["robot", "stick"], (ratio, arm))["observation"]
            h, x0 = is_held(env, o), o["objects"]["stick"]["y"]
            drive([0, -0.05, 0, 0, 1.0], 2)
            agree += h == (abs(env.observe()["objects"]["stick"]["y"] - x0) > 1e-6)
            n += 1
    out["held_test_agrees_with_motion"] = {"agree": agree, "of": n}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def load_cal():
    return json.loads((OUT / "calibration.json").read_text())


def press_target(robot, off, b):
    """Where stick_press_button sends the base for button b (far end onto the button centre)."""
    return b["x"] - off[0], b["y"] - off[1]


def stop_point(start, target, region):
    """Where an open-loop straight move ends when steps that leave the base region are rejected whole."""
    (x0, y0), (x1, y1) = start, target
    f = 1.0
    for a0, a1, (lo, hi) in ((x0, x1, region["x"]), (y0, y1, region["y"])):
        if a1 > hi and a1 > a0:
            f = min(f, max(0.0, (hi - a0) / (a1 - a0)))
        if a1 < lo and a1 < a0:
            f = min(f, max(0.0, (lo - a0) / (a1 - a0)))
    return x0 + f * (x1 - x0), y0 + f * (y1 - y0)


def seg_point_dist(p, a, b):
    ax, ay, bx, by = *a, *b
    t = 0.0 if (ax, ay) == (bx, by) else max(0.0, min(1.0, ((p[0] - ax) * (bx - ax) + (p[1] - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)))
    return math.hypot(p[0] - (ax + t * (bx - ax)), p[1] - (ay + t * (by - ay)))


def stick_touches(robot_xy, off, stick_w, stick_h, b, slack=0.0):
    """Does the held stick (far end at robot + off) overlap button b when the base is at robot_xy?"""
    fx, fy = robot_xy[0] + off[0], robot_xy[1] + off[1]
    dx = max((fx - stick_w) - b["x"], 0.0, b["x"] - fx)
    dy = max((fy - stick_h) - b["y"], 0.0, b["y"] - fy)
    return math.hypot(dx, dy) <= BUTTON_R + slack


def predict_stick_press(obs, off, name, region, slack=0.0):
    """Will stick_press_button(name) press it, given the held offset? The base moves straight toward the far-end target
    and stops where it would leave its region; the stick touches the button if it overlaps it at the stopping point."""
    r, s, b = obs["objects"]["robot"], obs["objects"]["stick"], obs["objects"][name]
    end = stop_point((r["x"], r["y"]), press_target(r, off, b), region)
    return stick_touches(end, off, s["width"], s["height"], b, slack)


def predict_direct(obs, name, region):
    """Will robot_press_button(name) press it? The base moves straight toward the button and stops at the table edge."""
    r, b = obs["objects"]["robot"], obs["objects"][name]
    end = stop_point((r["x"], r["y"]), (b["x"], b["y"]), region)
    return math.hypot(end[0] - b["x"], end[1] - b["y"]) <= BASE_R + BUTTON_R - 0.005


def validate(seeds=30, b=5):
    """The reachability model against the simulator, on development seeds: one fresh episode per (seed, grasp, button)."""
    cal, env = load_cal(), env_for(int(b))
    region, tab = cal["base_region"], {"direct": [0, 0, 0, 0], "stick": [0, 0, 0, 0]}      # [predicted and pressed, predicted not pressed, not predicted pressed, neither]
    wrong = []
    for s in range(int(seeds)):
        obs = env.reset(seed=s)
        for n in buttons(obs):
            p = predict_direct(obs, n, region)
            env.reset(seed=s)
            o = act(env, "robot_press_button", ["robot", n])["observation"]
            a = o["objects"][n]["pressed"]
            tab["direct"][(0 if a else 1) if p else (2 if a else 3)] += 1
            if p != a:
                wrong.append({"kind": "direct", "seed": s, "button": n, "predicted": p, "pressed": a, "button_y": obs["objects"][n]["y"]})
        for g, (ratio, arm) in GRASPS.items():
            env.reset(seed=s)
            o = act(env, "pick_stick", ["robot", "stick"], (ratio, arm))["observation"]
            if not is_held(env, o):
                continue
            off, left = offset(o), buttons(o)
            for n in left:
                p = predict_stick_press(o, off, n, region)
                env.reset(seed=s)
                act(env, "pick_stick", ["robot", "stick"], (ratio, arm))
                o2 = act(env, "stick_press_button", ["robot", "stick", n])["observation"]
                a = o2["objects"][n]["pressed"]
                tab["stick"][(0 if a else 1) if p else (2 if a else 3)] += 1
                if p != a:
                    wrong.append({"kind": "stick", "seed": s, "grasp": g, "button": n, "predicted": p, "pressed": a, "button": [o["objects"][n]["x"], o["objects"][n]["y"]]})
    out = {"what": f"reachability model against the simulator, StickButton2D-b{b}, development seeds 0..{int(seeds) - 1}; one fresh episode per case",
           "cells": "[predicted and pressed, predicted but not pressed, not predicted but pressed, neither]", "direct_press": tab["direct"], "stick_press_far_end": tab["stick"],
           "agreement": {k: round((v[0] + v[3]) / max(1, sum(v)), 4) for k, v in tab.items()}, "disagreements": wrong[:60], "disagreement_count": len(wrong)}
    (OUT / "model_validation.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "disagreements"}, indent=1))


# ---------------------------------------------------------------- phase B: deployable policies (one episode, observations only)

class Episode:
    def __init__(self, env, seed):
        self.env, self.seed = env, seed
        self.obs = env.reset(seed=seed)
        self.skills = self.picks = self.places = self.model_evals = 0
        self.total = len(buttons(self.obs)) + len(buttons(self.obs, True))

    def do(self, skill, objects, params=(0.0,)):
        if self.env.verify_goal() or self.env.steps >= MAX_EPISODE_STEPS:
            return self.obs
        self.obs = act(self.env, skill, objects, params)["observation"]
        self.skills += 1
        self.picks += skill == "pick_stick"
        self.places += skill == "place_stick"
        return self.obs

    @property
    def done(self):
        return self.env.verify_goal() or self.env.steps >= MAX_EPISODE_STEPS


def direct_phase(ep, order=sorted):
    for n in order(buttons(ep.obs)):
        ep.do("robot_press_button", ["robot", n])


def stick_phase(ep, grasp, names=None):
    """Pick with `grasp`, then far-end press the given buttons (default: all unpressed). Returns whether the stick was held."""
    ep.do("pick_stick", ["robot", "stick"], grasp)
    held = is_held(ep.env, ep.obs)
    if held:
        for n in (names if names is not None else buttons(ep.obs)):
            if not ep.obs["objects"][n]["pressed"]:
                ep.do("stick_press_button", ["robot", "stick", n])
    return held


def policy_random(ep, rng, cal, arm_hi=0.2, tries=6):
    """AG003's rule: direct presses, then up to six picks with a random grasp. arm_hi=1.0 reproduces AG003's draw."""
    direct_phase(ep)
    for _ in range(tries):
        if ep.done:
            break
        stick_phase(ep, (float(rng.uniform(0, 1)), float(rng.uniform(0.0 if arm_hi > 0.2 else 0.1, arm_hi))))
        ep.do("place_stick", ["robot", "stick"])


def policy_constant(ep, rng, cal, grasp=(0.97, 0.1)):
    """One fixed grasp chosen on development seeds; no regrasp."""
    direct_phase(ep)
    if not ep.done:
        stick_phase(ep, grasp)


def policy_grid_retry(ep, rng, cal):
    """Deployable use of the 15-point grid: in ONE episode, pick with each grasp in turn, try every unpressed button,
    put the stick down, go on. Stops when all are pressed or the step budget is used."""
    direct_phase(ep)
    for g in GRID15:
        if ep.done:
            break
        stick_phase(ep, g)
        ep.do("place_stick", ["robot", "stick"])


def policy_geometric(ep, rng, cal, max_picks=6):
    """Reachability-aware grasp selection with regrasping. From the observation and the calibrated constants: press
    directly what the base can touch; then repeatedly take the grasp whose predicted far-end reach covers the most
    unpressed buttons, press exactly those, put the stick down and choose again for the rest."""
    region, tried = cal["base_region"], set()
    for n in buttons(ep.obs):
        ep.model_evals += 1
        if predict_direct(ep.obs, n, region):
            ep.do("robot_press_button", ["robot", n])
    for n in buttons(ep.obs):                    # a direct press moves the base; a button may be touchable from the new place
        ep.model_evals += 1
        if predict_direct(ep.obs, n, region):
            ep.do("robot_press_button", ["robot", n])
    while not ep.done and ep.picks < max_picks:
        left, best = buttons(ep.obs), None
        for g, c in cal["grasps"].items():
            if g in tried or c["held"] == 0:
                continue
            # after the pick the base stands at stick far end - offset; predict each press from there
            s = ep.obs["objects"]["stick"]
            stand = (s["x"] + s["width"] - c["offset_far_end_minus_robot"][0], s["y"] + s["height"] - c["offset_far_end_minus_robot"][1])
            if not (region["x"][0] - 0.03 <= stand[0] <= region["x"][1] + 0.03):
                continue                          # the base cannot stand there: the pick would not hold
            fake = {"objects": {**ep.obs["objects"], "robot": {**ep.obs["objects"]["robot"], "x": stand[0], "y": stand[1]}}}
            reach = [n for n in left if predict_stick_press(fake, c["offset_far_end_minus_robot"], n, region)]
            ep.model_evals += len(left)
            if best is None or len(reach) > len(best[1]):
                best = (g, reach)
        if best is None or not best[1]:
            break
        g, reach = best
        tried.add(g)
        ep.do("pick_stick", ["robot", "stick"], cal["grasps"][g]["params"])
        if is_held(ep.env, ep.obs):
            off = offset(ep.obs)
            for n in reach:                       # re-predict from the true offset and the base's current place, each time
                if not ep.obs["objects"][n]["pressed"]:
                    ep.do("stick_press_button", ["robot", "stick", n])
            for n in buttons(ep.obs):             # anything else this grasp reaches from where the base now is
                ep.model_evals += 1
                if predict_stick_press(ep.obs, off, n, region):
                    ep.do("stick_press_button", ["robot", "stick", n])
        ep.do("place_stick", ["robot", "stick"])
        if len(buttons(ep.obs)) < len(left):
            tried.clear()                         # progress: every grasp is worth considering again from the new scene
            tried.add(g)


def policy_geometric_v2(ep, rng, cal):
    """The geometric policy, then what its development failures called for: direct presses are tried again once the
    stick has been carried elsewhere (a straight-line press is stopped by the stick lying in the way), and buttons that
    are still unpressed are tried with every calibrated grasp in turn."""
    policy_geometric(ep, rng, cal)
    for _ in range(2):
        if ep.done:
            return
        direct_phase(ep)                          # every unpressed button, whatever the model says: the scene has changed
        for g, c in cal["grasps"].items():
            if ep.done:
                return
            if c["held"]:
                stick_phase(ep, c["params"])
                ep.do("place_stick", ["robot", "stick"])
                direct_phase(ep)


def policy_program(ep, rng, cal, path="ag004_reference_program.py"):
    """A reactive skill program (class SkillApproach: reset, act) driven in-process: program-only evaluation."""
    ns = {}
    exec(compile((Path(__file__).resolve().parent / path).read_text(), path, "exec"), ns)      # evaluation harness; hand-written or frozen source
    prog, last = ns["SkillApproach"](), None
    prog.reset(ep.obs)
    while not ep.done:
        a = prog.act(ep.obs, last)
        if a.get("stop"):
            break
        r = act(ep.env, a["skill"], a["objects"], a["params"])
        ep.obs, last = r["observation"], {"status": r["status"], "steps": r["steps"], "action": a}
        ep.skills += 1
        ep.picks += a["skill"] == "pick_stick"
        ep.places += a["skill"] == "place_stick"


POLICIES = {"reference_program": policy_program, "random_ag003_draw": lambda ep, rng, cal: policy_random(ep, rng, cal, arm_hi=1.0), "random_valid": policy_random, "constant": policy_constant, "grid_retry": policy_grid_retry, "geometric": policy_geometric, "geometric_v2": policy_geometric_v2}


def classify(obs, cal):
    """Where the unpressed buttons are, in terms of the measured geometry."""
    top = cal["base_region"]["y"][1]
    out = {"floor": 0, "table_edge_band": 0, "table_middle": 0, "table_top": 0}
    for n in buttons(obs):
        y = obs["objects"][n]["y"]
        out["floor" if y <= top else "table_edge_band" if y <= top + 0.35 else "table_top" if y >= 2.3 else "table_middle"] += 1
    return {k: v for k, v in out.items() if v}


def run_one(args):
    method, b, seed, cal, const = args
    import warnings
    warnings.simplefilter("ignore")
    env = env_for(b)
    ep, t0 = Episode(env, seed), time.perf_counter()
    rng = np.random.default_rng(seed)
    if method == "constant":
        policy_constant(ep, rng, cal, tuple(const))
    else:
        POLICIES[method](ep, rng, cal)
    left = buttons(ep.obs)
    return {"method": method, "buttons": b, "seed": seed, "success": bool(env.verify_goal()), "pressed": ep.total - len(left), "of": ep.total, "skills": ep.skills, "picks": ep.picks, "places": ep.places,
            "regrasps": max(0, ep.picks - 1), "simulator_steps": env.steps, "model_evaluations": ep.model_evals, "wall_s": round(time.perf_counter() - t0, 3),
            "end": "goal" if env.verify_goal() else "step budget" if env.steps >= MAX_EPISODE_STEPS else "policy stopped", "unpressed_where": classify(ep.obs, cal) if left else {}}


def summarize(rows):
    n = len(rows)
    m = lambda k: round(float(np.mean([r[k] for r in rows])), 2)  # noqa: E731
    where = {}
    for r in rows:
        for k, v in r["unpressed_where"].items():
            where[k] = where.get(k, 0) + v
    ends = {}
    for r in rows:
        ends[r["end"]] = ends.get(r["end"], 0) + 1
    return {"seeds": n, "success": sum(r["success"] for r in rows), "buttons_pressed": sum(r["pressed"] for r in rows), "buttons_total": sum(r["of"] for r in rows), "skills_mean": m("skills"), "picks_mean": m("picks"),
            "regrasps_mean": m("regrasps"), "simulator_steps_mean": m("simulator_steps"), "model_evaluations_mean": m("model_evaluations"), "wall_s_mean": m("wall_s"), "ends": ends, "unpressed_buttons_by_region": where,
            "failed_seeds": [r["seed"] for r in rows if not r["success"]][:40]}


def pool_map(f, jobs, procs=8):
    from multiprocessing import get_context
    with get_context("spawn").Pool(int(procs)) as p:
        return p.map(f, jobs, chunksize=4)


def run(split, methods="random_ag003_draw,random_valid,constant,grid_retry,geometric", variants=None, procs=8):
    cal, seeds = load_cal(), list(SPLITS[split])
    const = json.loads((OUT / "constant_grasp.json").read_text())["grasp"] if (OUT / "constant_grasp.json").exists() else [0.97, 0.1]
    out = {"split": split, "seeds": [seeds[0], seeds[-1]], "constant_grasp": const, "max_episode_steps": MAX_EPISODE_STEPS, "results": {}}
    f = OUT / f"policies_{split}.json"
    if f.exists():
        out["results"] = json.loads(f.read_text())["results"]
    for method in methods.split(","):
        for b in ([int(x) for x in str(variants).split(",")] if variants else VARIANTS):
            rows = pool_map(run_one, [(method, b, s, cal, const) for s in seeds], procs)
            out["results"][f"{method}/b{b}"] = {**summarize(rows), "rows": rows}
            print(split, method, f"b{b}", {k: v for k, v in summarize(rows).items() if k in ("seeds", "success", "buttons_pressed", "buttons_total", "skills_mean", "picks_mean", "simulator_steps_mean", "ends", "unpressed_buttons_by_region")}, flush=True)
            f.write_text(json.dumps(out, indent=1) + "\n")


# ---------------------------------------------------------------- oracle diagnostic (NOT a policy)

def oracle_one(args):
    b, seed = args
    import warnings
    warnings.simplefilter("ignore")
    env, ok = env_for(b), {}
    for g in GRID15:
        ep = Episode(env, seed)
        direct_phase(ep)
        if not ep.done:
            stick_phase(ep, g)
        ok[str(g)] = bool(env.verify_goal())
    ep = Episode(env, seed)
    direct_phase(ep)
    return {"buttons": b, "seed": seed, "grasps_completing": sum(ok.values()), "of": len(GRID15), "which": ok, "direct_presses_suffice": bool(env.verify_goal())}


def oracle(split, procs=8):
    out = {"what": "DIAGNOSTIC, not a policy: every grasp of the 15-point grid is tried from an identical reset, one pick each, and the outcomes are inspected afterwards", "grid": GRID15, "split": split}
    for b in VARIANTS:
        rows = pool_map(oracle_one, [(b, s) for s in SPLITS[split]], procs)
        per = {str(g): sum(r["which"][str(g)] for r in rows) for g in GRID15}
        out[f"b{b}"] = {"seeds": len(rows), "direct_presses_suffice": sum(r["direct_presses_suffice"] for r in rows), "some_single_grasp_completes": sum(r["grasps_completing"] > 0 for r in rows),
                        "every_grasp_completes": sum(r["grasps_completing"] == r["of"] for r in rows), "mean_share_of_grasps_completing": round(float(np.mean([r["grasps_completing"] / r["of"] for r in rows])), 3),
                        "seeds_completed_per_grasp": per, "best_single_grasp": max(per.items(), key=lambda kv: kv[1]), "rows": rows}
        print(split, f"b{b}", {k: v for k, v in out[f"b{b}"].items() if k not in ("rows", "seeds_completed_per_grasp")}, flush=True)
    if split == "dev":                                               # the tuned constant: best total over the four variants, development seeds only
        tot = {str(g): sum(out[f"b{b}"]["seeds_completed_per_grasp"][str(g)] for b in VARIANTS) for g in GRID15}
        best = max(GRID15, key=lambda g: tot[str(g)])
        (OUT / "constant_grasp.json").write_text(json.dumps({"grasp": list(best), "selected_on": "development seeds 0..99, total completions over 1, 3, 5 and 10 buttons, one pick, no regrasp", "totals": tot}, indent=1) + "\n")
        print("constant grasp", best, tot[str(best)])
    (OUT / f"oracle_{split}.json").write_text(json.dumps(out, indent=1) + "\n")


# ---------------------------------------------------------------- the benchmark's planner on the same seeds

def planner(split, procs=6, timeout=60):
    import ag003_probe as P
    out = {"split": split, "planner": "kinder_bilevel_planning with kinder_models, the baseline's default settings", "timeout_s": float(timeout)}
    for b in VARIANTS:
        rows = pool_map(P.bp_episode, [(f"stickbutton2d-b{b}", s, float(timeout)) for s in SPLITS[split]], procs)
        ends = {}
        for r in rows:
            k = "goal" if r["success"] else (r["end"] or "?")[:60]
            ends[k] = ends.get(k, 0) + 1
        out[f"b{b}"] = {"seeds": len(rows), "success": sum(r["success"] for r in rows), "ends": ends, "planning_s_mean": round(float(np.mean([r.get("planning_s", 0) for r in rows])), 2),
                        "steps_mean_when_solved": round(float(np.mean([r["steps"] for r in rows if r["success"]])), 1) if any(r["success"] for r in rows) else None, "rows": rows}
        print(split, f"b{b}", {k: v for k, v in out[f"b{b}"].items() if k != "rows"}, flush=True)
        (OUT / f"planner_{split}.json").write_text(json.dumps(out, indent=1) + "\n")


def _bp_budget(args):
    import ag003_probe as P
    key, seed, timeout, over = args
    P.BP_DEFAULTS.update(over)                     # in this worker process only
    return P.bp_episode((key, seed, timeout))


def planner_budget(b=3, seeds=20, procs=6):
    """Is the planner short of search budget? Development seeds, the baseline's settings against larger ones."""
    out = {"what": f"the benchmark's bilevel planner on StickButton2D-b{b}, development seeds 0..{int(seeds) - 1}, with larger search budgets", "settings": {}}
    for name, over, timeout in (("default: 10 abstract plans, 3 samples per step, 60 s", {}, 60.0), ("50 abstract plans, 10 samples per step, 180 s", {"max_abstract_plans": 50, "samples_per_step": 10}, 180.0),
                                ("200 abstract plans, 20 samples per step, 300 s", {"max_abstract_plans": 200, "samples_per_step": 20}, 300.0)):
        rows = pool_map(_bp_budget, [(f"stickbutton2d-b{b}", s, timeout, over) for s in range(int(seeds))], procs)
        ends = {}
        for r in rows:
            k = "goal" if r["success"] else (r["end"] or "?")[:50]
            ends[k] = ends.get(k, 0) + 1
        out["settings"][name] = {"success": sum(r["success"] for r in rows), "of": len(rows), "ends": ends, "planning_s_mean": round(float(np.mean([r.get("planning_s", 0) for r in rows])), 1)}
        print(name, out["settings"][name], flush=True)
        (OUT / "planner_budget.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    fn = {"calibrate": calibrate, "validate": validate, "oracle": oracle, "run": run, "planner": planner, "planner_budget": planner_budget}.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    fn(*a, **kw)
