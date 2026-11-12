#!/usr/bin/env python3
"""F046 client (evaluation-only, uncommitted; scratch only, no registered episode, no model calls).

  uv run python f046.py <op> <tag> <seed> ...      runs worker op for each seed -> traces/f046/<tag>/seed_N.json
                                                   optional config: env F046_CFG='{"key": value}'   parallelism: F046_PAR (default 8)

Refuses any seed outside the development set of traces/f046/split_and_baseline.json (the evaluation set stays untouched)
and refuses to run if a frozen F042-F044 source differs from the hashes recorded there.
"""
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces" / "f046"
WORKER = ROOT / os.environ.get("F046_WORKER", "f046_worker.py")
PY = os.environ.get("F038_ROBOCASA_PYTHON", "/home/jonathan/miniconda3/envs/robocasa/bin/python")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def one(op, tag, s, cfg):
    out = OUT / tag
    with open(out / f"worker_{s}.log", "w") as log:
        p = subprocess.Popen([PY, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for req in ({"op": "init", "seed": s}, {"op": op, "config": cfg, "trace_path": str(out / f"trace_{s}.json")}, {"op": "close"}):
            try:
                p.stdin.write(json.dumps(req) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
            except Exception:
                line = ""
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": s, "error": x["error"][-3000:], "failed_op": req["op"]}
                break
            if req["op"] == op:
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    r["worker_sha256"] = sha(WORKER)
    (out / f"seed_{s}.json").write_text(json.dumps(r, indent=1, default=str))
    if "error" in r:
        return s, "ERROR", r["error"][-300:].replace("\n", " | ")
    return s, r.get("brief") or r.get("funnel") or r.get("outcome"), r.get("wall_s")


if __name__ == "__main__":
    op, tag, seeds = sys.argv[1], Path(sys.argv[2]).name, [int(x) for x in sys.argv[3:]]
    reg = json.loads((OUT / "split_and_baseline.json").read_text())
    bad = [s for s in seeds if s not in reg["development_set"]]
    if bad:
        sys.exit(f"{bad} not in the development set: nothing run")
    diff = [p for p, h in reg["frozen_sha256"].items() if sha(ROOT / p) != h]
    if diff:
        sys.exit(f"frozen F042-F044 sources changed: {diff}")
    (OUT / tag).mkdir(parents=True, exist_ok=True)
    cfg = json.loads(os.environ.get("F046_CFG", "{}"))
    with ThreadPoolExecutor(int(os.environ.get("F046_PAR", "8"))) as ex:
        for row in ex.map(lambda s: one(op, tag, s, cfg), seeds):
            print("F046", op, row, flush=True)
