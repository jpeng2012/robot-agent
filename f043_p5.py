#!/usr/bin/env python3
"""F043 Phase 5 client (evaluation-only, uncommitted; scratch only: the worker has no registered-episode operation).

  uv run python f043_p5.py dev <out_dir_name> 18a|18b                 development on the seed-18 controls only
  uv run python f043_p5.py run <out_dir_name> <candidate id> ...      needs traces/<out>/registration.json (worker/client/candidates
                                                                      hashes); one attempt per candidate: refuses if a result exists
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "f043_p5_worker.py"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    mode, out, ids = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name, sys.argv[3:]
    assert mode in ("dev", "run")
    cands = json.loads((out / "candidates.json").read_text())["candidates"]
    if mode == "dev":
        assert all(i in ("18a", "18b") for i in ids), "dev mode is restricted to the seed-18 controls"
    else:
        reg = json.loads((out / "registration.json").read_text())
        assert reg["worker_sha256"] == sha(WORKER) and reg["client_sha256"] == sha(__file__) and reg["candidates_sha256"] == sha(out / "candidates.json"), "registration does not match the current files"
    for i in ids:
        c = cands[i]
        dst = out / f"trial_{i}.json"
        if mode == "run" and dst.exists():
            print("F043P5", i, "result exists: one attempt only, skipped", flush=True)
            continue
        with open(out / f"worker_{i}.log", "w") as log:
            p = subprocess.Popen([os.environ["F038_ROBOCASA_PYTHON"], "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                 text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
            r = None
            for op in ({"op": "init", "seed": c["seed"]}, {"op": "trial", "candidate": c, "trace_path": str(out / f"trace_{i}.json")}, {"op": "close"}):
                p.stdin.write(json.dumps(op) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
                x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
                if not x["ok"]:
                    r = {"id": i, "error": x["error"][-4000:], "failed_op": op["op"]}
                    break
                if op["op"] == "trial":
                    r = x["result"]
            try:
                p.stdin.close()
                p.wait(timeout=60)
            except Exception:
                p.kill()
        b = json.dumps(r, indent=1, default=str).encode()
        dst.write_bytes(b)
        if "error" in r:
            print("F043P5", i, "ERROR", r["failed_op"], r["error"][-900:].replace("\n", " | "), flush=True)
        else:
            d = r["dynamic"] or {}
            print("F043P5", i, json.dumps({"outcome": r["outcome"], "preflight": r["preflight"]["passed"], "failed": [k for k, v in r["preflight"]["checks"].items() if not v], "stop": d.get("stop"),
                                           "steps": d.get("steps"), "checkpoints": d.get("checkpoints"), "max_drift": [d.get("max_grasp_drift_m"), d.get("max_grasp_drift_rad")], "wall_s": r["wall_s"],
                                           "sha256": hashlib.sha256(b).hexdigest()[:16]}), flush=True)
