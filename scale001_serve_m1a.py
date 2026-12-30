#!/usr/bin/env python3
"""SCALE001-M1-A: the pinned LeRobot environment server with the two declared interface settings applied, in this process only:
  1. OptiX denoiser (M0 amendment 1);
  2. the corrected instruction: after each reset, the environment's task description is set from a frozen manifest keyed by
     (task, seed) (scale001_m1a_instructions.py). A pair missing from the manifest raises: there is no fallback.
Everything else is `lerobot-env-server`, unchanged. The evaluator reads the description from the server's replies.

  M1A_INSTRUCTIONS=<manifest.json> python scale001_serve_m1a.py --config_path=... --sim.task=<task>"""
import json
import os

import sapien
import sapien.render as R

_r = R.set_ray_tracing_denoiser
R.set_ray_tracing_denoiser = sapien.render.set_ray_tracing_denoiser = lambda name: _r("optix")

MANIFEST = json.load(open(os.environ["M1A_INSTRUCTIONS"]))["pairs"]

from lerobot.sim.integrations import robotwin as RT  # noqa: E402

_reset = RT.RoboTwinEnv.reset


def reset(self, seed=None, **kw):
    actual = self.episode_index if seed is None else seed
    obs, info = _reset(self, seed=seed, **kw)
    rec = MANIFEST.get(f"{self.task_name}|{actual}")
    if not rec or not rec.get("instruction"):
        raise RuntimeError(f"no frozen instruction for {self.task_name}|{actual}")
    self.task_description = rec["instruction"]
    if hasattr(self._env, "set_instruction"):
        self._env.set_instruction(instruction=self.task_description)
    print(f"[scale001] {self.task_name} seed {actual}: instruction {self.task_description!r}", flush=True)
    return obs, info


RT.RoboTwinEnv.reset = reset

from lerobot.scripts.lerobot_env_server import main  # noqa: E402

main()
