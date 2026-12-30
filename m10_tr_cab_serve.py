#!/usr/bin/env python3
"""SCALE001-M10 capability transfer, fallback task: TRUSTED-SIDE EVALUATOR ADAPTER for RoboTwin put_object_cabinet. Runs
INSIDE the simulator container in place of the frozen server script, which it then runs unchanged. Same approach as the
laptop adapter m10_tr_serve.py (qualified in T1), whose body() it reuses. Analysis and rules:
docs/scale001/m10/transfer/cabinet/C0_ASSESSMENT.md.

The defect it removes: put_object_cabinet's check_success() reads self.arm_tag and self.origin_z, which the task sets only
inside its scripted expert (play_once). A policy evaluation never runs the expert, so the first step raises. Upstream's own
evaluation runs the expert on the seed first and both values stay on the task object.

What the adapter does, and nothing else:
  1. After every reset it sets both values from the SCENE, as the task computes them before any motion: arm_tag is "right"
     when the object's world x is positive, else "left"; origin_z is the object's world z. The scene is already settled by
     the task's own set-up. The scripted expert is not called, imported or read at run time.
  2. It writes a trusted per-step record beside the privileged record (never to an agent-visible folder): the values it set,
     the object's position, the drawer point the success check uses, the three drawer joints and both gripper values. It
     never computes success, never changes a reply, a threshold or simulator state, and draws no random numbers.
Fails closed at reset: another task, a missing object, or a position that is not three finite numbers raises, so the episode
has no official outcome. A failure while writing a step row is recorded in the row and never changes a reply.

Mounts (docs/scale001/m10/transfer/run_tr_cab.sh): this file as /m0/serve_m1b2.py, the frozen server and the laptop
adapter beside it."""
import json
import math
import os

TASK = "put_object_cabinet"
FUNCTIONAL_POINT = 0                                       # the drawer point check_success measures the object against (recorded, never judged here)
FROZEN = "scale001_serve_m3.py"


def scene_state(p):
    """(arm, origin_z) for the object's settled world position p = [x, y, z]: the two values the task's check reads."""
    if not (isinstance(p, (list, tuple)) and len(p) == 3 and all(type(v) in (int, float) and math.isfinite(v) for v in p)):
        raise ValueError("the object position is not three finite numbers")
    return ("right" if p[0] > 0 else "left"), float(p[2])


def _row(env, step, info):
    """One trusted row: read-only queries through the accessors the task's own check uses."""
    E = env._env
    r3 = lambda v: [round(float(x), 6) for x in list(v)[:3]]  # noqa: E731
    return {"step": int(step), "arm_now": str(getattr(E.arm_tag, "arm", E.arm_tag)), "origin_z_now": round(float(E.origin_z), 6),
            "object": r3(E.object.get_pose().p), "point": r3(E.cabinet.get_functional_point(FUNCTIONAL_POINT)),
            "drawers": [round(float(x), 6) for x in E.cabinet.get_qpos()], "grip_left": round(float(E.robot.get_left_gripper_val()), 6),
            "grip_right": round(float(E.robot.get_right_gripper_val()), 6), "open_left": bool(E.robot.is_left_gripper_open()),
            "open_right": bool(E.robot.is_right_gripper_open()), "is_success": None if info is None else bool(info.get("is_success"))}


def install(RT, out_dir):
    """Wrap RT.RoboTwinEnv.reset/step/close (the already patched versions are wrapped in turn). Returns the state dict."""
    st = {"n": 0, "f": None}
    _reset, _step, _close = RT.RoboTwinEnv.reset, RT.RoboTwinEnv.step, RT.RoboTwinEnv.close
    os.makedirs(out_dir, exist_ok=True)

    def _shut():
        if st["f"] is not None:
            st["f"].close()
            st["f"] = None

    def _write(env, step, info):
        try:
            row = _row(env, step, info)
        except Exception as e:  # noqa: BLE001
            row = {"step": int(step), "error": f"{type(e).__name__}: {e}"[:200]}
        st["f"].write(json.dumps(row) + "\n")
        st["f"].flush()

    def reset(self, seed=None, **kw):
        if self.task_name != TASK:
            raise RuntimeError(f"the evaluator adapter is for {TASK}, not {self.task_name}")
        actual = self.episode_index if seed is None else seed
        res = _reset(self, seed=seed, **kw)
        _shut()
        E = self._env
        prior = (getattr(E, "arm_tag", None), getattr(E, "origin_z", None))   # the task object is reused: values left by the previous scene are replaced
        try:
            p = [float(v) for v in E.object.get_pose().p]
            arm, z0 = scene_state(p)
            name, lim = str(E.object.get_name()), [[round(float(a), 6), round(float(b), 6)] for a, b in E.cabinet.get_qlimits()]
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"evaluator adapter: no scene state for {TASK} seed {actual}: {type(e).__name__}: {e}") from None
        E.arm_tag, E.origin_z = arm, z0
        st["f"] = open(os.path.join(out_dir, f"evalcheck_{TASK}_seed{actual}_ep{st['n']:02d}.jsonl"), "w")
        st["n"] += 1
        st["f"].write(json.dumps({"kind": "header", "trusted": True, "evaluation_only": True, "task": TASK, "seed": int(actual), "arm": arm,
                                  "origin_z": round(z0, 9), "object_position": [round(v, 9) for v in p], "object_name": name,
                                  "object_model": f"{getattr(E, 'selected_modelname', None)}/{getattr(E, 'selected_model_id', None)}",
                                  "drawer_limits": lim, "prior_arm": None if prior[0] is None else str(getattr(prior[0], "arm", prior[0])),
                                  "prior_origin_z": None if prior[1] is None else round(float(prior[1]), 9),
                                  "rule": "arm: right if object x > 0 else left; origin_z: object z; both at reset",
                                  "functional_point": FUNCTIONAL_POINT, "recorder": "m10_tr_cab_serve"}) + "\n")
        _write(self, 0, None)
        print(f"[scale001] {TASK} seed {actual}: object arm {arm}, origin z {z0:.6f}", flush=True)
        return res

    def step(self, action):
        res = _step(self, action)
        if st["f"] is not None:
            _write(self, getattr(self, "_step_count", -1), res[4])
        return res

    def close(self):
        _shut()
        return _close(self)

    RT.RoboTwinEnv.reset, RT.RoboTwinEnv.step, RT.RoboTwinEnv.close = reset, step, close
    return st


if __name__ == "__main__":
    import m10_tr_serve as SV                              # the laptop adapter, mounted beside this file: body() only
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), FROZEN)
    ns = {"__name__": "scale001_serve_m3_body", "__file__": path}
    exec(compile(SV.body(open(path).read()), path, "exec"), ns)   # the frozen server's own set-up, unchanged and in its order
    install(ns["RT"], os.environ["M1B2_PRIV_DIR"])
    ns["main"]()
