#!/usr/bin/env python3
"""F043 Phase 0 client (evaluation-only, uncommitted; scratch only: the worker has no motion operation).

  uv run python f043_p0.py dev <out_dir_name> 18                 pipeline check on the known F042 scene only
  uv run python f043_p0.py sweep <out_dir_name> <seed> ...       needs traces/<out>/registration.json naming the current
                                                                 worker/client hashes; refuses to overwrite a scene result
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "f043_p0_worker.py"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    seeds = [int(s) for s in sys.argv[3:]]
    assert mode in ("dev", "sweep")
    out.mkdir(parents=True, exist_ok=True)
    if mode == "dev":
        assert seeds == [18], "dev mode is restricted to the known F042 scene"
    else:
        reg = json.loads((out / "registration.json").read_text())
        assert reg["worker_sha256"] == sha(WORKER) and reg["client_sha256"] == sha(__file__), "registration does not match the current files"
        assert all(s in reg["seeds"] for s in seeds)
    for s in seeds:
        dst = out / f"seed_{s}.json"
        if mode == "sweep" and dst.exists():
            print("F043", s, "result exists: skipped", flush=True)
            continue
        with open(out / f"worker_{s}.log", "w") as log:
            p = subprocess.Popen([os.environ["F038_ROBOCASA_PYTHON"], "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                 text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
            r = None
            for op in ({"op": "init", "seed": s}, {"op": "scene", "trace_path": str(out / f"dyn_trace_seed_{s}.json")}, {"op": "close"}):
                p.stdin.write(json.dumps(op) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
                x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
                if not x["ok"]:
                    r = {"seed": s, "error": x["error"][-4000:], "failed_op": op["op"]}
                    break
                if op["op"] == "scene":
                    r = x["result"]
            try:
                p.stdin.close()
                p.wait(timeout=60)
            except Exception:
                p.kill()
        b = json.dumps(r, indent=1, default=str).encode()
        dst.write_bytes(b)
        if "error" in r:
            print("F043", s, "ERROR", r["failed_op"], r["error"][-600:].replace("\n", " | "), flush=True)
        else:
            d = r["dynamic"]
            print("F043", s, json.dumps({"model": r["screen"]["model"], "levels": [int(bool(r["screen"]["levels"][k])) for k in ("L1_pre_grasp", "L2_placement", "L3_closure")],
                                         "complete": r["search"]["complete_solution_exists"], "paths": r["search"]["paths_tested"], "dynamic": [(x["stage"], x.get("completed"), x.get("native_first_true_step"), x.get("steps")) for x in d],
                                         "wall_s": r["wall_s"], "env_timestep": r["env_timestep"], "sha256": hashlib.sha256(b).hexdigest()[:16]}), flush=True)
