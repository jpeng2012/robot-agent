#!/usr/bin/env python3
"""SCALE001-M10 OS3 server variant (PREPARED 2026-12-15, turn 134; CPU-tested with stand-ins only, never run).

The frozen M3 server (scale001_serve_m3.py, mounted unchanged at /m0/serve_m1b2.py) runs as it is, with ONE addition installed
before it: after each reset, the microwave door joint (joint_0, index 0 of the articulation's joint vector, the index RoboTwin's
check_success reads) is set to the angle of the next row of a frozen schedule (OS3_SCHEDULE); the joint velocities are set to
zero; one physics step is taken so the link poses follow the joint; the observation is taken again (RoboTwin's get_obs() updates
the renderer first). A reference row (no angle) leaves the reset untouched. Rows are consumed in order and a reset whose seed is
not the next row's raises: there is no fallback.

The frozen server wraps this reset (instruction from the frozen manifest), then the privileged recorder and the sidecar wrap it
in turn, so their step-0 records describe the set door. The door angle and the object geometry stay on the trusted side (the
privileged recorder); the client never receives them and the server log shows the row number only.

  OS3_SCHEDULE=<schedule.json> python serve_os3.py --config_path=... --sim.task=open_microwave"""
import json
import os
import runpy

FROZEN = os.environ.get("OS3_FROZEN_SERVER", "/m0/serve_m1b2.py")


def install(RT, rows):
    """Wrap RT.RoboTwinEnv.reset (the unpatched integration). Returns the row counter (a one-element list)."""
    import numpy as np
    _reset, done = RT.RoboTwinEnv.reset, [0]

    def reset(self, seed=None, **kw):
        obs, info = _reset(self, seed=seed, **kw)
        i = done[0]
        if i >= len(rows):
            raise RuntimeError("OS3: more resets than schedule rows")
        row = rows[i]
        if seed is None or int(seed) != int(row["env_seed"]):
            raise RuntimeError(f"OS3: reset {i} has seed {seed}, the schedule has {row['env_seed']}")
        done[0] += 1
        if row.get("door_qpos") is not None:
            mw = self._env.microwave
            q = np.asarray(mw.get_qpos(), dtype=np.float64).copy()
            q[0] = float(row["door_qpos"])
            mw.set_qpos(q)
            mw.set_qvel(np.zeros_like(q))
            self._env.scene.step()
            obs = self._get_obs()
        print(f"[os3] row {i} seed {seed} {'set' if row.get('door_qpos') is not None else 'reference'}", flush=True)
        return obs, info

    RT.RoboTwinEnv.reset = reset
    return done


def main():
    from lerobot.sim.integrations import robotwin as RT
    install(RT, json.load(open(os.environ["OS3_SCHEDULE"]))["rows"])
    runpy.run_path(FROZEN, run_name="__main__")


if __name__ == "__main__":
    main()
