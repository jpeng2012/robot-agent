#!/usr/bin/env python3
"""AG006: ClutteredStorage2D at the level of the baseline's parameterized skills, with the same six verbs as the
StickButton2D adapter (ag003_adapter.KinderSkillEnv), plus characterization probes. CPU; no model call; runs under the
isolated KinDER interpreter only. KinDER and its baselines are used unmodified.

  PY=/home/user/workspace/robot_policy/external/ag003/.venv/bin/python
  $PY ag006_envs.py probe [seeds=20]                      docs/agent_ag006/clutter_probe.json     what each skill does, by parameter
  $PY ag006_envs.py run <program.py> <lo> <hi> [blocks=1,3,7] [out=...]     a skill program in-process (development evaluation)

The task: every block completely inside the shelf (the environment's own predicate, per block, exposed as `in_shelf`).
Skills (baseline's, declared ranges):  pick_block_not_on_shelf(robot, block, shelf; side-and-offset in -1..1, arm in 0..1)
  pick_block_on_shelf(robot, block, shelf; same)      place_block_on_shelf(robot, block, shelf; x share 0.01..0.99, depth share 0.1..0.95)
  place_block_not_on_shelf(robot, block, shelf; x, y, heading shares in 0..1)
A skill raises inside the baseline when its motion planner finds no path; here that is the status `failed` and nothing moved."""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.simplefilter("ignore")
OUT = Path(__file__).resolve().parent / "docs" / "agent_ag006"
MAX_SKILL_STEPS, MAX_EPISODE_STEPS = 600, 3000


class ClutterSkillEnv:
    """ClutteredStorage2D at the level of the baseline's four parameterized skills."""

    SKILLS = ("pick_block_not_on_shelf", "pick_block_on_shelf", "place_block_on_shelf", "place_block_not_on_shelf")

    def __init__(self, blocks):
        import kinder
        from kinder.envs.kinematic2d.utils import is_inside_shelf
        from kinder_models.kinematic2d.envs.clutteredstorage2d.parameterized_skills import create_lifted_controllers
        kinder.register_all_environments()
        self.env = kinder.make(f"kinder/ClutteredStorage2D-b{blocks}-v0")
        self.lifted, self._inside, self.steps, self.done = create_lifted_controllers(self.env.action_space), is_inside_shelf, 0, False

    def reset(self, task_id=None, seed=0):
        self.obs, _ = self.env.reset(seed=seed)
        self.steps, self.done, self.angle_repairs = 0, False, 0
        return self.observe()

    def _state(self):
        st = self.env.observation_space.devectorize(self.obs)
        for o in st:                                   # the same repair on the copy the adapter reads (see _wrap_angles)
            if "theta" in st.type_features[o.type]:
                t = float(st.get(o, "theta"))
                if not -np.pi <= t <= np.pi:
                    st.set(o, "theta", float((t + np.pi) % (2 * np.pi) - np.pi))
        return st

    def _wrap_angles(self):
        """Workaround for a simulator defect: a carried block's angle can leave [-pi, pi], and the environment's own
        geometry code (its success predicate included) then raises on every later step. The angle is rewritten to
        the equivalent value in range; positions and everything else are untouched. Counted in `angle_repairs`."""
        oc = self.env.unwrapped._object_centric_env
        st = oc._current_state
        for o in st:
            if "theta" in st.type_features[o.type]:
                t = float(st.get(o, "theta"))
                if not -np.pi <= t <= np.pi:
                    st.set(o, "theta", float((t + np.pi) % (2 * np.pi) - np.pi))
                    self.angle_repairs += 1

    def observe(self):
        st, out = self._state(), {"objects": {}, "goal_met": self.done}
        shelf = st.get_object_from_name("shelf")
        for o in st:
            f = {k: round(float(st.get(o, k)), 4) for k in st.type_features[o.type] if not k.startswith("color") and not k.startswith("z_order")}
            if o.name.startswith("block"):
                f["in_shelf"] = bool(self._inside(st, o, shelf, {}))
            out["objects"][o.name] = {"type": o.type.name, **f}
        return out

    def available_actions(self):
        return [{"skill": n, "object_types": [v.type.name for v in self.lifted[n].variables], "params": {"low": [round(float(x), 4) for x in self.lifted[n].params_space.low], "high": [round(float(x), 4) for x in self.lifted[n].params_space.high]}} for n in self.SKILLS]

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
            if len(params) != len(lo) or any(p < a - 1e-9 or p > b + 1e-9 for p, a, b in zip(params, lo, hi)):
                raise ValueError(f"params must be {len(lo)} numbers within {lo.tolist()} .. {hi.tolist()}")
        except (KeyError, ValueError, TypeError) as e:
            return {"status": "invalid", "reason": str(e), "steps": 0, "observation": self.observe()}
        c = lifted.ground(objs)
        c.reset(st, tuple(params))
        n, status = 0, "completed"
        try:
            while not c.terminated():
                if n >= MAX_SKILL_STEPS:
                    status = "step_limit"
                    break
                self._wrap_angles()
                self.obs, _, term, _, _ = self.env.step(c.step())
                self._wrap_angles()
                n += 1
                c.observe(self._state())
                if term:
                    self.done = True
                    break
        except KeyboardInterrupt:
            raise
        except BaseException as e:  # noqa: BLE001  the baseline's TrajectorySamplingFailure is not an Exception subclass
            status = "failed"
            reason = f"{type(e).__name__}: {str(e)[:80]}"
            self.steps += n
            return {"status": status, "reason": reason, "steps": n, "observation": self.observe()}
        self.steps += n
        return {"status": status, "steps": n, "observation": self.observe()}

    def verify_goal(self):
        return bool(self.done)

    def held(self):
        from kinder.envs.kinematic2d.utils import get_suctioned_objects
        st = self._state()
        return [o.name for o, _ in get_suctioned_objects(st, st.get_object_from_name("robot"))]


# ---------------------------------------------------------------- probes (development seeds)

def _probe_one(args):
    b, seed = args
    env, rows = ClutterSkillEnv(b), []
    o0 = env.reset(seed=seed)
    blocks = sorted(n for n in o0["objects"] if n.startswith("block"))
    outside = [n for n in blocks if not o0["objects"][n]["in_shelf"]]
    stored = [n for n in blocks if o0["objects"][n]["in_shelf"]]
    rows.append({"kind": "scene", "b": b, "seed": seed, "stored": len(stored), "stored_flat": sum(abs(abs(o0["objects"][n]["theta"]) - np.pi / 2) > 0.3 for n in stored),
                 "shelf_width": o0["objects"]["shelf"]["width1"], "block_long": o0["objects"][blocks[0]]["width"], "block_thin": o0["objects"][blocks[0]]["height"]})
    # 1. pick a block lying outside: which parameters hold it?
    for side in (-0.9, -0.5, -0.1, 0.1, 0.5, 0.9):
        for arm in (0.1, 0.25, 0.5, 0.75, 0.95):
            env.reset(seed=seed)
            r = env.execute_action({"skill": "pick_block_not_on_shelf", "objects": ["robot", outside[0], "shelf"], "params": [side, arm]})
            rows.append({"kind": "pick_outside", "b": b, "seed": seed, "side": side, "arm": arm, "status": r["status"], "held": outside[0] in env.held()})
    # 2. pick a stored block where it lies: which parameters hold it?
    if stored:
        for side in (-0.9, -0.5, -0.1, 0.1, 0.5, 0.9):
            for arm in (0.25, 0.5, 0.75):
                env.reset(seed=seed)
                r = env.execute_action({"skill": "pick_block_on_shelf", "objects": ["robot", stored[0], "shelf"], "params": [side, arm]})
                h = stored[0] in env.held()
                row = {"kind": "pick_stored", "b": b, "seed": seed, "side": side, "arm": arm, "status": r["status"], "held": h}
                if h:      # 3. counterfactuals from the SAME held state: put it straight back into the shelf, or take it out first
                    r2 = env.execute_action({"skill": "place_block_on_shelf", "objects": ["robot", stored[0], "shelf"], "params": [0.5, 0.5]})
                    o2 = r2["observation"]["objects"][stored[0]]
                    row["replace_directly"] = {"status": r2["status"], "steps": r2["steps"], "in_shelf": o2["in_shelf"], "upright": bool(abs(abs(o2["theta"]) - np.pi / 2) < 0.2)}
                    env.reset(seed=seed)
                    env.execute_action({"skill": "pick_block_on_shelf", "objects": ["robot", stored[0], "shelf"], "params": [side, arm]})
                    r3 = env.execute_action({"skill": "place_block_not_on_shelf", "objects": ["robot", stored[0], "shelf"], "params": [0.5, 0.3, 0.5]})
                    o3 = r3["observation"]["objects"][stored[0]]
                    row["unload"] = {"status": r3["status"], "steps": r3["steps"], "out_of_shelf": not o3["in_shelf"], "released": stored[0] not in env.held()}
                rows.append(row)
    # 4. place an outside block into the shelf as it is at the start: by position
    env.reset(seed=seed)
    for dx in (0.05, 0.25, 0.5, 0.75, 0.95):
        for dy in (0.1, 0.5, 0.95):
            env.reset(seed=seed)
            env.execute_action({"skill": "pick_block_not_on_shelf", "objects": ["robot", outside[0], "shelf"], "params": [0.5, 0.5]})
            if outside[0] not in env.held():
                env.reset(seed=seed)
                env.execute_action({"skill": "pick_block_not_on_shelf", "objects": ["robot", outside[0], "shelf"], "params": [-0.5, 0.5]})
            if outside[0] not in env.held():
                continue
            r = env.execute_action({"skill": "place_block_on_shelf", "objects": ["robot", outside[0], "shelf"], "params": [dx, dy]})
            rows.append({"kind": "place_initial_shelf", "b": b, "seed": seed, "dx": dx, "dy": dy, "status": r["status"], "steps": r["steps"], "in_shelf": r["observation"]["objects"][outside[0]]["in_shelf"]})
    return rows


def probe(seeds=20, procs=6):
    from multiprocessing import get_context
    with get_context("spawn").Pool(int(procs)) as p:
        rows = [r for rs in p.map(_probe_one, [(b, s) for b in (1, 3, 7) for s in range(int(seeds))], chunksize=1) for r in rs]
    out = {"what": "ClutteredStorage2D skill behaviour by parameter, development seeds 0..%d; each row is one fresh episode" % (int(seeds) - 1)}
    sc = [r for r in rows if r["kind"] == "scene"]
    out["scenes"] = {f"b{b}": {"stored_at_start": sorted({r["stored"] for r in sc if r["b"] == b}), "stored_blocks_lying_flat": [sum(r["stored_flat"] for r in sc if r["b"] == b), sum(r["stored"] for r in sc if r["b"] == b)],
                               "shelf_width": sorted({round(r["shelf_width"], 3) for r in sc if r["b"] == b}), "block_long_thin": [sc[0]["block_long"], sc[0]["block_thin"]]} for b in (1, 3, 7)}

    def table(kind, keys, flag):
        t = {}
        for r in rows:
            if r["kind"] == kind:
                k = f"b{r['b']} " + ", ".join(f"{x}={r[x]}" for x in keys)
                t.setdefault(k, [0, 0])
                t[k][0] += bool(r[flag])
                t[k][1] += 1
        return t
    out["pick_outside_held_by_arm"] = table("pick_outside", ["arm"], "held")
    out["pick_outside_held_by_side"] = table("pick_outside", ["side"], "held")
    out["pick_outside_statuses"] = {}
    for r in rows:
        if r["kind"] == "pick_outside":
            k = f"{r['status']}, held={r['held']}"
            out["pick_outside_statuses"][k] = out["pick_outside_statuses"].get(k, 0) + 1
    out["pick_stored_held_by_side"] = table("pick_stored", ["side"], "held")
    out["pick_stored_held_by_arm"] = table("pick_stored", ["arm"], "held")
    ps = [r for r in rows if r["kind"] == "pick_stored" and r["held"]]
    out["counterfactual_from_a_held_stored_block"] = {"cases": len(ps), "replace_directly_ends_upright_in_shelf": sum(r["replace_directly"]["in_shelf"] and r["replace_directly"]["upright"] for r in ps),
                                                      "replace_directly_skill_steps": sorted({r["replace_directly"]["steps"] for r in ps})[:6], "unload_to_floor_succeeds": sum(r["unload"]["out_of_shelf"] and r["unload"]["released"] for r in ps)}
    out["place_into_initial_shelf_in_shelf_by_b"] = table("place_initial_shelf", [], "in_shelf")
    out["place_into_initial_shelf_b1_by_dy"] = {k: v for k, v in table("place_initial_shelf", ["dy"], "in_shelf").items() if k.startswith("b1")}
    out["place_into_initial_shelf_b1_by_dx"] = {k: v for k, v in table("place_initial_shelf", ["dx"], "in_shelf").items() if k.startswith("b1")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "clutter_probe.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- a skill program in-process (development evaluation)

def run_one(args):
    path, b, seed = args
    ns = {}
    exec(compile(Path(path).read_text(), path, "exec"), ns)        # evaluation harness; reference or frozen source
    env, prog, last, t0 = ClutterSkillEnv(b), ns["SkillApproach"](), None, time.perf_counter()
    obs = env.reset(seed=seed)
    prog.reset(obs)
    skills, kinds, end, n0 = 0, {}, None, sum(x.get("in_shelf", False) for x in obs["objects"].values())
    while not env.verify_goal() and env.steps < MAX_EPISODE_STEPS and skills < 12 * (b + 2):
        a = prog.act({**obs, "steps_left": MAX_EPISODE_STEPS - env.steps}, last)
        if a.get("stop"):
            end = "program stopped: " + str(a.get("reason"))[:60]
            break
        r = env.execute_action(a)
        obs, last = r["observation"], {"status": r["status"], "steps": r["steps"], "action": a}
        skills += 1
        kinds[a.get("skill")] = kinds.get(a.get("skill"), 0) + 1
    o = env.observe()["objects"]
    return {"blocks": b, "seed": seed, "success": bool(env.verify_goal()), "angle_repairs": env.angle_repairs, "in_shelf_start": n0, "in_shelf_end": sum(x.get("in_shelf", False) for x in o.values()), "skills": skills, "by_skill": kinds, "simulator_steps": env.steps,
            "end": "goal" if env.verify_goal() else end or ("step budget" if env.steps >= MAX_EPISODE_STEPS else "decision limit"), "wall_s": round(time.perf_counter() - t0, 2)}


def run(program, lo, hi, blocks="1,3,7", out=None, procs=6):
    from multiprocessing import get_context
    res = {"program": str(program), "seeds": [int(lo), int(hi)], "results": {}}
    for b in [int(x) for x in str(blocks).split(",")]:
        with get_context("spawn").Pool(int(procs)) as p:
            rows = p.map(run_one, [(str(program), b, s) for s in range(int(lo), int(hi) + 1)], chunksize=1)
        ends = {}
        for r in rows:
            ends[r["end"].split(":")[0]] = ends.get(r["end"].split(":")[0], 0) + 1
        res["results"][f"b{b}"] = {"seeds": len(rows), "success": sum(r["success"] for r in rows), "blocks_in_shelf_end": sum(r["in_shelf_end"] for r in rows), "blocks_total": b * len(rows), "skills_mean": round(float(np.mean([r["skills"] for r in rows])), 1),
                                   "unloads_mean": round(float(np.mean([r["by_skill"].get("place_block_not_on_shelf", 0) for r in rows])), 2), "picks_mean": round(float(np.mean([r["by_skill"].get("pick_block_not_on_shelf", 0) + r["by_skill"].get("pick_block_on_shelf", 0) for r in rows])), 2),
                                   "simulator_steps_mean": round(float(np.mean([r["simulator_steps"] for r in rows])), 1), "wall_s_mean": round(float(np.mean([r["wall_s"] for r in rows])), 2), "ends": ends, "episodes_with_an_angle_repair": sum(r["angle_repairs"] > 0 for r in rows), "failed_seeds": [r["seed"] for r in rows if not r["success"]], "rows": rows}
        print(Path(program).name, f"b{b}", {k: v for k, v in res["results"][f"b{b}"].items() if k not in ("rows", "failed_seeds")}, flush=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "probe":
        probe(**kw)
    elif cmd == "run":
        run(*a, **kw)
    else:
        sys.exit(__doc__)
