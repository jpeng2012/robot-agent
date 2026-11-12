#!/usr/bin/env python3
"""F042 E1b client (evaluation-only, uncommitted; scratch preflight only: the worker has no motion operation).

  uv run python f042_e1b.py <out_dir_name>      -> traces/<out>/e1b_seed_18.json     (needs F038_ROBOCASA_PYTHON)
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "f042_e1b_worker.py"

if __name__ == "__main__":
    out = ROOT / "traces" / Path(sys.argv[1]).name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "worker.log", "w") as log:
        p = subprocess.Popen([os.environ["F038_ROBOCASA_PYTHON"], "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                             text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for op in ({"op": "init", "seed": 18}, {"op": "e1b"}, {"op": "close"}):
            p.stdin.write(json.dumps(op) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"error": x["error"][-4000:]}
                break
            if op["op"] == "e1b":
                r = x["result"]
        p.stdin.close()
        p.wait(timeout=60)
    b = json.dumps(r, indent=1, default=str).encode()
    (out / "e1b_seed_18.json").write_bytes(b)
    if "error" in r:
        print("E1B", r["error"][-2500:])
    else:
        print("E1B", json.dumps({"env_timestep": r["env_timestep"], "e1a_worker_unchanged": r["e1a_worker_unchanged"], "validation": r["model_validation_vs_physical"],
                                 "variants": {v: {"steps": x["steps"], "registered_preflight": x["passes_registered_preflight"], "with_target": x["passes_with_target"]}
                                              for v, x in r["variants"].items()}, "wall_s": r["wall_s"], "sha256": hashlib.sha256(b).hexdigest()}, indent=1))
