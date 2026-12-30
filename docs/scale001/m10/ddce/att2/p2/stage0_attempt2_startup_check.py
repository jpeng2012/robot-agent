#!/usr/bin/env python3
"""ATT2-P2 Stage 0 attempt 2: worker start-up check (CPU only; no simulator, no GPU, no policy server).

Parent (`python3 THIS parent`): builds the worker environment exactly as `att2p2_run.launch` does
({**os.environ, **DEFS["resources"]["env"]}), adds CUDA_VISIBLE_DEVICES="" so the check stays on CPU, and starts
the frozen interpreter on this script, located in p2/ like att2p2_run.py, with cwd at the repository root.
Child: runs the worker's import preamble up to RealBackend() and reports the import path and module origins."""
import json
import os
import subprocess
import sys
from pathlib import Path

if sys.argv[1:] == ["parent"]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import att2p2_run as RUN
    env = {**os.environ, **RUN.DEFS["resources"]["env"]}           # as launch (att2p2_run.py, `env = ...` in launch)
    env["CUDA_VISIBLE_DEVICES"] = ""                                 # this check only: CPU
    py = RUN.DEFS["resources"]["interpreter"]
    r = subprocess.run([py, str(Path(__file__).resolve()), "child"], cwd=RUN.ROOT, env=env, capture_output=True, text=True, timeout=600)
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "")
    if r.returncode:
        print(r.stderr[-2000:])
    sys.exit(r.returncode)

import att2p2_run as RUN                                             # the worker's own module-level path set-up
import att2p2_probe as P
import att2p2_reference as R                                         # noqa: F401
B = P.RealBackend()
mods = {m: sys.modules[m].__file__ for m in ("v2_f052_study", "v2_f053_worker", "v2_f059_worker", "v2_f060_worker", "v2_f058_worker", "mujoco")}
eps = RUN.episodes()[0]
print(json.dumps({"ok": True, "python": sys.executable, "cwd": os.getcwd(), "sys_path0": sys.path[0],
                  "PYTHONPATH": os.environ.get("PYTHONPATH"), "env": {k: os.environ.get(k) for k in RUN.DEFS["resources"]["env"]},
                  "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                  "plan_sites": [c.co_name for c in B.plan_sites], "modules": mods, "episodes": len(eps),
                  "stage0_keys": [f"{e['task']['id']}@{e['level']}" for e in eps[:10]],
                  "torch_cuda_initialized": bool(sys.modules.get("torch") and sys.modules["torch"].cuda.is_initialized())}))
