#!/usr/bin/env python3
"""SCALE001-M10 capability transfer, stage T0: TRUSTED-SIDE EVALUATOR ADAPTER for RoboTwin open_laptop. Runs INSIDE the
simulator container in place of the frozen server script, which it then runs unchanged. Analysis and rules:
docs/scale001/m10/transfer/t0/T0_EVALUATOR.md.

The defect it removes: open_laptop's check_success() reads self.arm_tag, which the task sets only inside its scripted expert
(play_once). A policy evaluation never runs the expert, so the first step raises. Upstream's own evaluation runs the expert on
the seed first and the value stays on the task object.

What the adapter does, and nothing else:
  1. After every reset it sets arm_tag from the SCENE: the sign of the world-x component of the laptop's local x axis, read
     from the laptop's pose (the root link is fixed, so the pose is a constant of the scene). This is the value upstream's
     evaluation holds for the same scene. The scripted expert is not called, imported or read at run time.
  2. It writes a trusted per-step record beside the privileged record (never to an agent-visible folder): the arm it set, the
     lid joint and its limits, and the distance of each hand to the lid point the success check uses. It never computes
     success, never changes a reply, a threshold or simulator state, and draws no random numbers.
Fails closed at reset: another task, a missing laptop, or a pose that is not four finite numbers of non-zero norm raises, so
the episode has no official outcome. A failure while writing a step row is recorded in the row and never changes a reply.

The server itself: the frozen scale001_serve_m3.py is executed unchanged up to its final main() call (denoiser, instruction
manifest, privileged recorder, runtime sidecar, in their original order); the adapter is then installed outermost and main()
is called. Mounts (docs/scale001/m10/transfer/run_tr.sh): this file as /m0/serve_m1b2.py, the frozen one beside it."""
import json
import math
import os

TASK = "open_laptop"
CONTACT_POINT = 1                                          # the lid point check_success measures the hand against (recorded, never judged here)
MIN_NORM = 1e-6
FROZEN = "scale001_serve_m3.py"
CALL = "\nmain()\n"


def face_prod(q):
    """World-x component of the object's local x axis for the quaternion q = [w, x, y, z]: R(q)[0, 0]. The same number as
    RoboTwin's get_face_prod(q, [1, 0, 0], [1, 0, 0]) (envs/utils/transforms.py), without importing it."""
    if not (isinstance(q, (list, tuple)) and len(q) == 4 and all(type(v) in (int, float) and math.isfinite(v) for v in q)):
        raise ValueError("the laptop pose is not four finite numbers")
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    if n < MIN_NORM:
        raise ValueError("the laptop pose quaternion has no direction")
    return 1.0 - 2.0 * (y * y + z * z) / n


def acting_arm(q):
    """(arm, face_prod): the arm the task assigns to this scene, 'left' when the product is positive, else 'right'."""
    fp = face_prod(q)
    return ("left" if fp > 0 else "right"), fp


def body(src):
    """The frozen server script without its final main() call. Refuses any other shape."""
    head, sep, tail = src.rpartition(CALL)
    if not sep or tail.strip() or "main()" in head.split("import main")[-1]:
        raise ValueError(f"{FROZEN} does not end with exactly one main() call")
    return head


def _row(env, step, info):
    """One trusted row: read-only queries through the accessors the task's own check uses."""
    E = env._env
    lim = E.laptop.get_qlimits()[0]
    tip = E.laptop.get_contact_point(CONTACT_POINT)[:3]
    d = lambda p: math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(p[:3], tip)))  # noqa: E731
    return {"step": int(step), "arm_now": str(getattr(E.arm_tag, "arm", E.arm_tag)), "q": round(float(E.laptop.get_qpos()[0]), 6),
            "lower": round(float(lim[0]), 6), "upper": round(float(lim[1]), 6), "d_left": round(d(E.robot.get_left_tcp_pose()), 6),
            "d_right": round(d(E.robot.get_right_tcp_pose()), 6), "is_success": None if info is None else bool(info.get("is_success"))}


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
        prior = getattr(E, "arm_tag", None)                # the task object is reused: a value left by the previous scene is replaced
        try:
            q = [float(v) for v in E.laptop.get_pose().q]
            arm, fp = acting_arm(q)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"evaluator adapter: no acting arm for {TASK} seed {actual}: {type(e).__name__}: {e}") from None
        E.arm_tag = arm
        st["f"] = open(os.path.join(out_dir, f"evalcheck_{TASK}_seed{actual}_ep{st['n']:02d}.jsonl"), "w")
        st["n"] += 1
        st["f"].write(json.dumps({"kind": "header", "trusted": True, "evaluation_only": True, "task": TASK, "seed": int(actual), "arm": arm,
                                  "face_prod": round(fp, 9), "root_quat_wxyz": [round(v, 9) for v in q],
                                  "prior_arm": None if prior is None else str(getattr(prior, "arm", prior)),
                                  "rule": "left if R(q)[0,0] > 0 else right", "contact_point": CONTACT_POINT, "recorder": "m10_tr_serve"}) + "\n")
        _write(self, 0, None)
        print(f"[scale001] {TASK} seed {actual}: acting arm {arm} (face product {fp:.6f})", flush=True)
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
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), FROZEN)
    ns = {"__name__": "scale001_serve_m3_body", "__file__": path}
    exec(compile(body(open(path).read()), path, "exec"), ns)   # the frozen server's own set-up, unchanged and in its order
    install(ns["RT"], os.environ["M1B2_PRIV_DIR"])
    ns["main"]()
