#!/usr/bin/env python3
"""F042 E1a client (evaluation-only, uncommitted; no model calls).

  uv run python f042_e1a.py preflight <out_dir_name>     no motion: preflight only -> traces/<out>/preflight_seed_18.json
  uv run python f042_e1a.py run <out_dir_name>           preflight, then the monitored physical run if it passes
                                                         -> traces/<out>/e1a_seed_18.json   (needs F038_ROBOCASA_PYTHON)

`run` refuses to start unless traces/<out>/registration.json exists, names the current worker/client hashes, and no
result file exists yet (one attempt; no automatic retry).
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "f042_e1a_worker.py"
SEED = 18


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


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
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    assert mode in ("preflight", "run")
    out.mkdir(parents=True, exist_ok=True)
    dst = out / ("preflight_seed_18.json" if mode == "preflight" else "e1a_seed_18.json")
    if mode == "run":
        reg = json.loads((out / "registration.json").read_text())
        assert reg["worker_sha256"] == sha(WORKER) and reg["client_sha256"] == sha(__file__), "registration does not match the current files"
        assert not dst.exists(), "a result already exists: one attempt only"
    with open(out / f"worker_{mode}.log", "w") as log:
        p = subprocess.Popen([os.environ["F038_ROBOCASA_PYTHON"], "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                             text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        try:
            rpc(p, "init", seed=SEED)
            r = rpc(p, mode)
        except Exception as ex:
            r = {"seed": SEED, "error": str(ex)[-4000:]}
        finally:
            try:
                rpc(p, "close")
            except Exception:
                pass
            p.wait(timeout=60)
    b = json.dumps(r, indent=1, default=str).encode()
    dst.write_bytes(b)
    if "error" in r:
        s = {"error": r["error"][-1500:]}
    elif mode == "preflight":
        s = {"passed": r["passed"], "checks": r["checks"], "wall_s": r["wall_s"]}
    else:
        ph = r["physical"]
        s = {"outcome": r["outcome"], "preflight_passed": r["preflight"]["passed"], "executed": r["executed"],
             "stop": None if not ph or not ph["stop"] else {k: ph["stop"][k] for k in ("reason", "phase", "k", "t_env")},
             "checkpoints": None if not ph else {c["checkpoint"]: c["passed"] for c in ph["checkpoints"]}, "steps": None if not ph else ph["steps"]}
    print("E1A", mode, json.dumps({**s, "sha256": hashlib.sha256(b).hexdigest()}, indent=1), flush=True)
