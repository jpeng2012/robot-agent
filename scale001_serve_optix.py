#!/usr/bin/env python3
"""SCALE001: the pinned LeRobot environment server with the declared rendering deviation applied.
Runs INSIDE the simulator image. The ONLY change: RoboTwin's one call sapien.render.set_ray_tracing_denoiser("oidn")
(envs/_base_task.py line 217 at 0aeea2d) receives "optix" instead, in this process only
(docs/scale001/m0_declaration_amendment_1.json). Everything else is `lerobot-env-server`, unchanged.

  python scale001_serve_optix.py --config_path=/lerobot/docker/sim/configs/robotwin.yaml --sim.task=<task>"""
import sapien
import sapien.render as R

_real = R.set_ray_tracing_denoiser
_calls = {"n": 0}


def _optix(name):
    _calls["n"] += 1
    if _calls["n"] == 1:
        print(f"[scale001] denoiser requested {name!r}; applied 'optix' (declared deviation)", flush=True)
    _real("optix")


R.set_ray_tracing_denoiser = _optix
sapien.render.set_ray_tracing_denoiser = _optix

from lerobot.scripts.lerobot_env_server import main  # noqa: E402

main()
