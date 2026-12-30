#!/usr/bin/env python3
"""VABAR-002: black-box skill server for VABAR Tool Hanging (wrenches, level 1), privileged state, no rendering.
Runs under VABAR's own interpreter (../external/vabar_study/VABAR), never under this project's.

  cd ../external/vabar_study/VABAR && uv run python <this file> serve <log.jsonl> <lo-hi>[,<lo-hi>...] [op_timeout_s=60]

Time: the benchmark's lockstep clock is used, so simulator steps pass only inside an operation and an episode's step
budget does not depend on how long the client thinks. An operation that outlives op_timeout_s is interrupted by ending
the episode (status `operation_timeout`); afterwards every action answers `episode_over` until the next reset.

Same JSON-lines protocol as the KinDER servers:
  reset {family: "wrench", size: 1, seed}   seed is the benchmark's episode index; only indices in the given ranges are served
  observe | available_actions | execute_action {action: {skill, objects, params}} | verify_goal | close

The benchmark's own machinery is reused, not reimplemented: the environment's rollout runs on the main thread and its
goal evaluator alone decides success; requests are served on the thread where a reference graph would run, through the
benchmark's tool registry. The SUITE's tools (the reference routine's pick and place plans, phase trajectories and the
measured grasp-station table behind them) are withheld (`suite_tools=False`); only the generic robot tools and generic
privileged queries are reachable, and only those listed below. Every observation also carries the
live world geometry of the features the task's goal is stated over (the benchmark's generic scene query, `sim.query
geometry`): the same measurement the evaluator uses, with no threshold and no plan. Skills are action tools; queries are zero-step skills
whose answer comes back in `result`."""
import json
import math
import sys
import threading
import time
from pathlib import Path

FAMILY, TASK, MAX_STEPS = "wrench", "tool_hanging/wrenches_level1", 6000
FEATURE_KEYS = ("center", "normal", "inner_r", "axis", "radius", "frame")          # geometry only: the query's evaluator tolerance and reference point are not passed on
IDLE_LIMIT_S = 6 * 3600.0          # how long a client may think between requests before the benchmark's watchdog ends the episode
ARMS = ("arm0", "arm1")
POSE = {"low": [-2.0, -2.0, 0.0, -1.0, -1.0, -1.0, -1.0], "high": [2.0, 2.0, 2.5, 1.0, 1.0, 1.0, 1.0]}
SKILLS = [  # action tools: each runs to its end in the simulator
    {"skill": "move_arm", "object_types": ["arm"], "params": POSE, "tool": "robot.go_to_pose", "doc": "move this arm's end effector to a world pose (x, y, z, qw, qx, qy, qz)"},
    {"skill": "move_arm_linear", "object_types": ["arm"], "params": POSE, "tool": "robot.go_to_pose_cartesian", "doc": "the same along a straight line"},
    {"skill": "set_gripper", "object_types": ["arm"], "params": {"low": [0.0], "high": [0.12]}, "tool": "robot.set_grip", "doc": "drive this arm's jaws to a width in metres"},
    {"skill": "wait", "object_types": [], "params": {"low": [1.0], "high": [240.0]}, "tool": "robot.wait_steps", "doc": "hold position for a number of control steps"},
    {"skill": "go_home", "object_types": ["arm"], "params": {"low": [], "high": []}, "tool": "robot.go_home", "doc": "move this arm to its home configuration"},
    # queries: no simulator step; the answer is in `result`
    {"skill": "query_ik", "object_types": ["arm"], "params": POSE, "tool": "robot.solve_ik", "doc": "whether this arm can reach a world pose (no motion)"},
    {"skill": "query_grasp_candidates", "object_types": ["arm", "tool"], "params": {"low": [], "high": []}, "tool": "sim.grasp_candidates", "doc": "antipodal grasps found on the object's mesh for this arm, best first"},
    {"skill": "query_grasp", "object_types": ["arm", "tool"], "params": {"low": [], "high": []}, "tool": "sim.check_grasp", "doc": "whether this arm is holding the object now"},
    {"skill": "query_grasp_frame", "object_types": ["arm"], "params": {"low": [-180.0], "high": [180.0]}, "tool": "robot.grasp_frame", "doc": "end-effector orientation(s) for a top-down grasp by this arm with the jaws closing along a heading in degrees (0 = world x)"},
    {"skill": "query_fk", "object_types": ["arm"], "params": {"low": [-3.2] * 6, "high": [3.7] * 6}, "tool": "robot.forward_kinematics", "doc": "where this arm's end effector would be for six joint angles, and where the joints are now"},
    {"skill": "query_gripper", "object_types": ["arm"], "params": {"low": [], "high": []}, "tool": "robot.describe_gripper", "doc": "this arm's hand: jaw widths and where the fingertips are relative to the end-effector frame"},
    {"skill": "query_arm", "object_types": ["arm"], "params": {"low": [], "high": []}, "tool": "robot.describe_arm", "doc": "this arm: base, reach and joint limits"},
    {"skill": "query_obb", "object_types": ["tool"], "params": {"low": [], "high": []}, "tool": "sim.get_object_obb", "doc": "the object's oriented bounding box"},
]


def jsonable(x, depth=0):
    import numpy as np
    if isinstance(x, np.ndarray):
        return [round(float(v), 5) for v in x.reshape(-1)[:64]]
    if isinstance(x, (np.floating, np.integer)):
        return round(float(x), 5)
    if isinstance(x, float):
        return round(x, 5)
    if isinstance(x, dict):
        return {str(k): jsonable(v, depth + 1) for k, v in list(x.items())[:60]}
    if isinstance(x, (list, tuple)):
        return [jsonable(v, depth + 1) for v in list(x)[:40]]
    if isinstance(x, (str, int, bool, type(None))):
        return x
    if hasattr(x, "__dict__") and depth < 4:
        return {k: jsonable(v, depth + 1) for k, v in vars(x).items() if not k.startswith("_")}
    for attr in ("_asdict", "to_dict", "model_dump"):
        if hasattr(x, attr) and depth < 4:
            try:
                return jsonable(getattr(x, attr)(), depth + 1)
            except Exception:  # noqa: BLE001
                pass
    return str(x)[:120]


def serve(log_path, ranges, op_timeout_s=60.0):
    import numpy as np
    import vabar
    vabar.install()
    from gap_core.types import make_pose
    from robosimstudio_bench.envs.env import make_env
    from robosimstudio_bench.run.runner import rollout
    from robosimstudio_policy_agent.graph_solution import SolutionGraph

    spans = [tuple(int(x) for x in r.split("-")) for r in ranges.split(",")]
    import os
    log, out = open(log_path, "a"), os.fdopen(os.dup(1), "w")          # the protocol keeps its own descriptor;
    os.dup2(2, 1)                                                       # the simulator's native code prints warnings to descriptor 1
    sys.stdout = sys.stderr
    lock, pending, cut = threading.Lock(), {"req": None}, {"why": None}

    def interrupt(bus, why):
        """An operation outlived its limit: end the episode. The rollout stops stepping and every pending or later
        simulator call of this episode raises, so the interrupted motion cannot go on unseen."""
        cut["why"] = why
        env.request_termination(why)
        bus.close()
    by_skill = {s["skill"]: s for s in SKILLS}

    def send(req, rep, t0):
        rep["wall_s"] = round(time.time() - t0, 3)
        log.write(json.dumps({"t": round(time.time(), 3), "req": req if isinstance(req, dict) else None, "status": rep.get("status"), "error": rep.get("error"), "wall_s": rep["wall_s"], "steps": rep.get("steps")}) + "\n")
        log.flush()
        out.write(json.dumps(rep) + "\n")
        out.flush()

    class Served(SolutionGraph):
        """The thread where a reference graph would run serves the client's requests instead."""

        def _execute_graph(self, generation):
            reg, env = self.connector.tool_registry, self.env

            def pose_of(p):
                q = np.asarray(p[3:7], dtype=float)
                n = float(np.linalg.norm(q))
                if n < 1e-6:
                    raise ValueError("the quaternion has zero length")
                return make_pose(position=[float(v) for v in p[:3]], rotation=[float(v) for v in q / n]) if _kw_pose else make_pose([float(v) for v in p[:3]], [float(v) for v in q / n])

            def refs_of(c):
                return {f"{a.base}.{'.'.join(a.path)}" for a in getattr(c, "args", ()) if getattr(a, "path", ())} | {r for ch in getattr(c, "children", ()) for r in refs_of(ch)}
            goal_refs = sorted(refs_of(env.doc.goal))

            def observe():
                res, objs = env.last_result, {}
                for i, a in enumerate(ARMS):
                    ee = jsonable(reg.invoke("robot.get_ee_pose", arm_id=i))
                    p, r = ee["pose"]["position"], ee["pose"]["rotation"]
                    objs[a] = {"type": "arm", "x": p["x"], "y": p["y"], "z": p["z"], "qw": r["w"], "qx": r["x"], "qy": r["y"], "qz": r["z"], "gripper_position": (jsonable(reg.invoke("robot.get_gripper", arm_id=i)) or {}).get("position")}
                for o in reg.invoke("sim.list_objects")["objects"]:
                    q = jsonable(reg.invoke("sim.get_object_pose", object_name=o["name"]))
                    p, r = q["pose"]["position"], q["pose"]["rotation"]
                    objs[o["name"]] = {"type": "tool", "category": o.get("category"), "x": p["x"], "y": p["y"], "z": p["z"], "qw": r["w"], "qx": r["x"], "qy": r["y"], "qz": r["z"]}
                feats = {}
                for ref in goal_refs:                                    # the features the goal is stated over
                    g = jsonable(reg.invoke("sim.query", atom="geometry", refs=[ref]))
                    if isinstance(g, dict) and "refused" not in g:
                        feats[ref] = {k: v for k, v in g.items() if k in FEATURE_KEYS}
                m = {k: jsonable(v) for k, v in (res.metrics or {}).items() if k.split(".")[-1] in ("encloses", "offset", "clearance", "force", "speed", "distance") or k in ("held_s", "hold_progress")}
                return {"objects": objs, "features": feats, "family": FAMILY, "goal_met": bool(res.success), "goal_feedback": m, "steps_used": int(env.step_count), "steps_left": max(0, MAX_STEPS - int(env.step_count)),
                        "done": bool(res.success) or int(env.step_count) >= MAX_STEPS}

            def execute(action):
                s = by_skill.get(action.get("skill"))
                if s is None:
                    return {"status": "invalid", "reason": "unknown skill", "steps": 0}
                objs, ps = list(action.get("objects") or []), [float(v) for v in (action.get("params") or [])]
                if len(objs) != len(s["object_types"]) or len(ps) != len(s["params"]["low"]) or any(not (lo - 1e-9 <= v <= hi + 1e-9) for v, lo, hi in zip(ps, s["params"]["low"], s["params"]["high"])):
                    return {"status": "invalid", "reason": "objects or params do not match the skill's signature", "steps": 0}
                kinds = ["arm" if o in ARMS else "tool" for o in objs]
                if kinds != s["object_types"]:
                    return {"status": "invalid", "reason": "objects are of the wrong kind for the skill", "steps": 0}
                arm = ARMS.index(objs[0]) if kinds and kinds[0] == "arm" else 0
                step0, t = int(env.step_count), s["tool"]
                timer = threading.Timer(float(op_timeout_s), interrupt, [self.bus, f"operation {s['skill']} exceeded {float(op_timeout_s):g} s"])
                timer.start()
                try:
                    if t in ("robot.go_to_pose", "robot.go_to_pose_cartesian"):
                        r = reg.invoke(t, pose=pose_of(ps), arm_id=arm, **({"max_steps": 400} if t == "robot.go_to_pose" else {}))
                    elif t == "robot.set_grip":
                        r = reg.invoke(t, width_m=ps[0], arm_id=arm)
                    elif t == "robot.wait_steps":
                        r = reg.invoke(t, steps=int(ps[0]))
                    elif t == "robot.go_home":
                        r = reg.invoke(t, arm_id=arm)
                    elif t == "robot.solve_ik":
                        r = reg.invoke(t, pose=pose_of(ps), arm_id=arm)
                    elif t == "sim.grasp_candidates":
                        r = reg.invoke(t, object_name=objs[1], arm_id=arm)
                    elif t == "sim.check_grasp":
                        r = reg.invoke(t, object_name=objs[1], arm=("left", "right")[arm])
                    elif t == "robot.forward_kinematics":
                        r = reg.invoke(t, joint_configs=[ps], arm_id=arm)
                    elif t == "robot.grasp_frame":
                        r = reg.invoke(t, close_heading_deg=ps[0], arm_id=arm)
                    elif t in ("robot.describe_gripper", "robot.describe_arm"):
                        r = reg.invoke(t, arm_id=arm)
                    else:
                        r = reg.invoke(t, object_name=objs[0])
                except BaseException as e:  # noqa: BLE001  (the bus raises its own types when the episode ends)
                    name = type(e).__name__
                    if cut["why"]:                                       # interrupted at its limit: the episode is ended, nothing moves any more
                        return {"status": "operation_timeout", "reason": cut["why"] + "; the episode was ended", "steps": int(env.step_count) - step0}
                    kind = "episode_over" if (name in ("BusClosed", "BusTimeout") or env.last_result.success) else "failed"
                    return {"status": kind, "reason": f"{name}: {str(e)[:160]}", "steps": int(env.step_count) - step0}
                finally:
                    timer.cancel()
                if cut["why"]:                                           # some tools return normally when the bus closes under them
                    return {"status": "operation_timeout", "reason": cut["why"] + "; the episode was ended", "steps": int(env.step_count) - step0}
                return {"status": "completed", "steps": int(env.step_count) - step0, "result": jsonable(r)}

            last_obs = {}

            def safe_observe():
                try:
                    last_obs["o"] = observe()
                except BaseException as e:  # noqa: BLE001  (after the episode ended the bus is closed)
                    res = env.last_result
                    last_obs["o"] = {**last_obs.get("o", {"objects": {}, "family": FAMILY}), "goal_met": bool(res.success), "steps_used": int(env.step_count), "steps_left": max(0, MAX_STEPS - int(env.step_count)), "done": True,
                                     "stale": f"{type(e).__name__}: the episode is over; poses are the last ones read before it ended"}
                return last_obs["o"]
            send(self._first["req"], safe_observe(), self._first["t0"])       # the reply to `reset`
            for line in sys.stdin:
                t0 = time.time()
                try:
                    req = json.loads(line)
                    cmd = req.get("cmd")
                    if cmd in ("reset", "close"):
                        with lock:
                            pending["req"] = req                      # the main thread ends this episode and handles it
                        return
                    if cmd == "observe":
                        rep = safe_observe()
                    elif cmd == "available_actions":
                        rep = {"actions": [{k: s[k] for k in ("skill", "object_types", "params", "doc")} for s in SKILLS]}
                    elif cmd == "verify_goal":
                        rep = {"goal_met": bool(env.last_result.success)}
                    elif cmd == "execute_action":
                        if env.last_result.success or int(env.step_count) >= MAX_STEPS or cut["why"] or self.bus.closed:
                            rep = {"status": "episode_over", "steps": 0, "observation": safe_observe()}
                        else:
                            r = execute(req.get("action") or {})
                            rep = {**r, "observation": safe_observe()}
                    else:
                        raise ValueError(f"unknown command {cmd!r}")
                except BaseException as e:  # noqa: BLE001
                    rep = {"error": f"{type(e).__name__}: {e}"[:300]}
                send(req, rep, t0)
            with lock:
                pending["req"] = {"cmd": "close"}

    _kw_pose = True
    try:
        make_pose(position=[0.0, 0.0, 0.0], rotation=[1.0, 0.0, 0.0, 0.0])
    except TypeError:
        _kw_pose = False
    env = make_env(TASK)
    sol = Served(env, graph="gt", privileged=True, suite_tools=False, settle_steps=0, bus_timeout=IDLE_LIMIT_S)
    sol.configure_runtime(clock="lockstep")        # the simulator advances only inside an operation, never while the client thinks
    out.write(json.dumps({"ready": True, "seeds": spans, "families": {FAMILY: [1]}, "op_timeout_s": float(op_timeout_s), "task": TASK, "suite_tools": False}) + "\n")
    out.flush()
    req = None
    while True:
        if req is None:
            line = sys.stdin.readline()
            if not line:
                break
            req = json.loads(line)
        t0, cmd = time.time(), req.get("cmd")
        if cmd == "close":
            break
        if cmd != "reset":
            send(req, {"error": "RuntimeError: no episode: call reset first"}, t0)
            req = None
            continue
        seed = int(req.get("seed", -1))
        if req.get("family") != FAMILY or int(req.get("size", 0)) != 1 or not any(lo <= seed <= hi for lo, hi in spans):
            send(req, {"error": "ValueError: unknown task or seed"}, t0)
            req = None
            continue
        pending["req"], cut["why"] = None, None
        sol._first = {"req": req, "t0": t0}
        try:
            rollout(env, sol, episode_id=seed, max_steps=MAX_STEPS)            # returns when the serving thread got reset/close, or the episode ended
        except BaseException as e:  # noqa: BLE001
            send(req, {"error": f"{type(e).__name__}: {e}"[:300]}, t0)
            req = None
            continue
        sol.bus.close()                                                        # the episode ended: an operation still waiting for a step is released at once
        th = sol._thread
        if th is not None:
            th.join()                                                          # after the episode ended the thread keeps answering until the next reset or close
        with lock:
            req = pending["req"] or {"cmd": "close"}


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[4:] if "=" in x)
    if len(sys.argv) > 3 and sys.argv[1] == "serve":
        sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
        serve(sys.argv[2], sys.argv[3], **{k: float(v) for k, v in kw.items()})
    else:
        sys.exit(__doc__)
