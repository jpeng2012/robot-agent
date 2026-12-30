#!/usr/bin/env python3
"""PER004: the frozen VABAR-002 skill server with a sensor record added to every observation. Runs under VABAR's interpreter.

  cd ../external/vabar_study/VABAR && PER004_MODE=<off|G1|G2> [PER004_KNOWN=1] uv run python <this file> serve <log.jsonl> <lo-hi> [op_timeout_s=60]

vabar002_server.py is NOT edited and NOT copied. Its source is read, checked against the hash below, and run with
exactly three substitutions, each of which must match once:
  1  the environment is created with cameras and the tiled renderer (mode G1 or G2 only; otherwise unchanged)
  2  the per-episode perception state is reset when an episode's serving thread starts
  3  every observation carries one more key, `per004`: the sensor record of per004_sense.py (frames only)
Skills, limits, step budget, lockstep clock, operation timeout, the privileged fields and the evaluator are that
file's, unchanged. The privileged fields still travel in the observation; which of them a program is shown is decided
by the harness-side adapter (per004_adapter.py), and the perception code never receives them.

Cameras: the task's own, plus the six fixed viewpoints declared for PER002 (per002_eval_render.FIXED), aimed at nominal
places of the scene, never at a measured feature. Nothing is aimed or moved at run time."""
import hashlib
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FROZEN, FROZEN_SHA256 = ROOT / "vabar002_server.py", "fed6ac77206efa58bc133daa2f21a1e204a5fc95d7f5eed48c22a4c6770efae7"
RING_REF, SHANK_REF, WRENCH, HOOK, BOARD = "wrench_1.ring", "wrench_hook_1.shank", "wrench_1", "wrench_hook_1", "pegboard"
SUBSTITUTIONS = (
    ("    env = make_env(TASK)\n", "    env = PER004.make_env(TASK)\n"),
    ("            reg, env = self.connector.tool_registry, self.env\n", "            reg, env = self.connector.tool_registry, self.env\n            PER004.reset()\n"),
    ('return {"objects": objs, "features": feats, "family": FAMILY, ', 'return {"per004": PER004.sense(env), "objects": objs, "features": feats, "family": FAMILY, '),
)


class Glue:
    """The only code that touches both the simulator and the perception: it renders and hands over frames."""

    def __init__(self, mode, known):
        self.mode, self.known, self.p, self.ids = mode, known, None, None
        if mode != "off":
            import per004_sense
            self.p = per004_sense.Perception(mode, known)

    def make_env(self, task_name):
        from robosimstudio_bench.envs.env import get_task, make_env
        if self.p is None:
            return make_env(task_name)
        from per002_eval_render import FIXED, RES
        from robosimstudio.core.cameras import CameraSpec
        task = get_task(task_name)
        specs = [replace(c, channels=("depth", "seg")) for c in task.cameras] + [CameraSpec(name=n, width=RES[0], height=RES[1], near=0.01, far=4.0, channels=("depth", "seg"), **kw) for n, kw in FIXED.items()]
        env = make_env(replace(task, cameras=tuple(specs)), renderer="tiled")
        env.obs_render_enabled = False          # the benchmark's own on-demand mode: frames are rendered when an observation is taken, never per control step
        return env

    def reset(self):
        if self.p is not None:
            self.p.reset()

    def sense(self, env):
        if self.p is None:
            return {"mode": "off"}
        try:
            import numpy as np
            if self.ids is None:
                handles = env.handles if hasattr(env, "handles") else env.scene.handles
                names = {n: int(i) for i, n in handles.segmentation_names().items()}
                self.ids = {"wrench": names[WRENCH], "hook": names[HOOK], "board": names[BOARD]}
            t0 = time.perf_counter()
            q = env.state.body_q.numpy()
            rendered = env.renderer.render(env.state)
            frames = {c.name: (np.asarray(rendered[c.name]["depth"]), np.asarray(rendered[c.name]["seg"]), np.asarray(c.intrinsics, dtype=np.float64), np.asarray(c.pose_on_body(q), dtype=np.float64)) for c in env.cameras}
            render_s = time.perf_counter() - t0
            rec = self.p.sense(frames, self.ids, RING_REF, SHANK_REF)
            return {**rec, "render_s": round(render_s, 4), "cameras": len(frames)}
        except Exception as e:  # noqa: BLE001  a perception fault is reported, never hidden: the adapter ends the episode on it
            import traceback
            return {"mode": self.mode, "error": f"{type(e).__name__}: {e}"[:300], "traceback": traceback.format_exc()[-1500:]}


def load(mode, known):
    src = FROZEN.read_text()
    if hashlib.sha256(src.encode()).hexdigest() != FROZEN_SHA256:
        sys.exit("vabar002_server.py is not the frozen file")
    for old, new in SUBSTITUTIONS:
        if src.count(old) != 1:
            sys.exit(f"substitution anchor not found exactly once: {old!r}")
        src = src.replace(old, new)
    ns = {"__name__": "vabar002_server_per004", "__file__": str(FROZEN), "PER004": Glue(mode, known)}
    exec(compile(src, str(FROZEN), "exec"), ns)
    return ns


if __name__ == "__main__":
    mode, known = os.environ.get("PER004_MODE", "off"), os.environ.get("PER004_KNOWN") == "1"
    kw = dict(x.split("=", 1) for x in sys.argv[4:] if "=" in x)
    if len(sys.argv) > 3 and sys.argv[1] == "serve" and mode in ("off", "G1", "G2"):
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "src"))
        load(mode, known)["serve"](sys.argv[2], sys.argv[3], **{k: float(v) for k, v in kw.items()})
    else:
        sys.exit(__doc__)
