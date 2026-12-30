#!/usr/bin/env python3
"""SCALE001-M3-P1 server: scale001_serve_m3.py unchanged plus the declared RGB-D sensor recorder (scale001_p1_rgbd_sidecar.py;
P1_SENSOR_DIR runtime-legitimate camera data, P1_LABEL_DIR evaluation-only labels). Replies to the evaluator are unchanged.
Earlier text follows. SCALE001-M3 server: scale001_serve_m1b2.py (unchanged copy of its behaviour) plus the RUNTIME SIDECAR
(scale001_m3_sidecar.py, writing to M3_RT_DIR): calibration, measured joint state and robot forward kinematics per
step, for the M3 capability interface. Replies to the evaluator are unchanged. Earlier text follows.
SCALE001-M1-B2a server: scale001_serve_m1a.py (unchanged copy of its behaviour) plus the PRIVILEGED, EVALUATION-ONLY
passive recorder (scale001_priv_recorder.py) writing to M1B2_PRIV_DIR; the replies to the evaluator are unchanged.
M1-A text follows. The pinned LeRobot environment server with the two declared interface settings applied, in this process only:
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

import sys  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale001_priv_recorder as P  # noqa: E402
P.install(RT, os.environ["M1B2_PRIV_DIR"])
import scale001_m3_sidecar as SC  # noqa: E402
SC.install(RT, os.environ["M3_RT_DIR"])
import scale001_p1_rgbd_sidecar as P1  # noqa: E402
P1.install(RT, os.environ["P1_SENSOR_DIR"], os.environ["P1_LABEL_DIR"])

from lerobot.scripts.lerobot_env_server import main  # noqa: E402

main()
