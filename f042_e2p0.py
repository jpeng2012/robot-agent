#!/usr/bin/env python3
"""F042 E2 Phase 0 client (evaluation-only, uncommitted; scratch simulation only: the worker has no motion operation).

  uv run python f042_e2p0.py <out_dir_name> <op> [<op> ...]     ops: survey, restore, place    (needs F038_ROBOCASA_PYTHON)
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "f042_e2p0_worker.py"

if __name__ == "__main__":
    out = ROOT / "traces" / Path(sys.argv[1]).name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "worker.log", "a") as log:
        p = subprocess.Popen([os.environ["F038_ROBOCASA_PYTHON"], "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                             text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        for op in ["init"] + sys.argv[2:] + ["close"]:
            p.stdin.write(json.dumps({"op": op, "seed": 18}) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                print("E2P0", op, "ERROR", x["error"][-3000:])
                break
            if op not in ("init", "close"):
                b = json.dumps(x["result"], indent=1, default=str).encode()
                (out / f"{op}_seed_18.json").write_bytes(b)
                print("E2P0", op, "wall_s", x["result"].get("wall_s"), "env_timestep", x["result"].get("env_timestep"), "sha256", hashlib.sha256(b).hexdigest(), flush=True)
        p.stdin.close()
        p.wait(timeout=60)
