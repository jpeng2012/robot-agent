#!/usr/bin/env python3
"""F042 E0d client (evaluation-only, uncommitted; no motion, no model calls).

  uv run python f042_e0d.py <out_dir_name> <seed> [<seed> ...]     (needs F038_ROBOCASA_PYTHON)
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "f042_e0d_worker.py"


def rpc(p, op, **kw):
    p.stdin.write(json.dumps({"op": op, **kw}) + "\n")
    p.stdin.flush()
    line = p.stdout.readline()
    if not line:
        raise RuntimeError(f"worker exited during {op}")
    r = json.loads(line)
    if not r["ok"]:
        raise RuntimeError(r["error"])
    return r["result"]


if __name__ == "__main__":
    out = ROOT / "traces" / Path(sys.argv[1]).name
    out.mkdir(parents=True, exist_ok=True)
    for s in sys.argv[2:]:
        log = tempfile.NamedTemporaryFile("w+", prefix="f042_e0d_", suffix=".log", delete=False)
        p = subprocess.Popen([os.environ["F038_ROBOCASA_PYTHON"], "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                             text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        try:
            rpc(p, "init", seed=int(s))
            r = rpc(p, "e0d")
        except Exception as ex:
            r = {"seed": int(s), "error": str(ex)[-2000:]}
        finally:
            try:
                rpc(p, "close")
            except Exception:
                pass
            p.wait(timeout=60)
            log.close()
            os.unlink(log.name)
        b = json.dumps(r, indent=1, default=str).encode()
        (out / f"seed_{s}.json").write_bytes(b)
        print("E0D", s, json.dumps({"error": r["error"][-400:]} if "error" in r else
                                   {"model": r["model"], "l3": r["e0c_v3_l3_grasps"], "stage1": r["stage1_solution"], "stage2": r["stage2_solution"],
                                    "complete": r["complete_solution_exists"], "wall_s": r["wall_s"], "sha256": hashlib.sha256(b).hexdigest()}), flush=True)
