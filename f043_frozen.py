#!/usr/bin/env python3
"""F043 frozen scratch evaluation client (evaluation-only, uncommitted; scratch only, no registered episode).

  uv run python f043_frozen.py <seed> ...      one attempt per scene with the frozen algorithm and its default settings

Refuses to run unless traces/f043_frozen_v1/registration.json matches the current source files, inputs and simulator
revisions, and refuses a second attempt on a scene. Writes traces/f043_frozen_v1/seed_N.json and trace_N.json.
"""
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces" / "f043_frozen_v1"
WORKER = ROOT / "f043_auto_worker.py"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify(reg):
    bad = [p for p, h in {**reg["source_sha256"], **reg["input_sha256"]}.items() if not (ROOT / p).exists() or sha(ROOT / p) != h]
    sims = {k: subprocess.run(["git", "-C", v["path"], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() == v["head"] for k, v in reg["simulator_sources"].items()}
    return {"mismatched": bad, "simulator_sources_match": sims, "ok": not bad and all(sims.values())}


def one(s):
    with open(OUT / f"worker_{s}.log", "w") as log:
        p = subprocess.Popen([os.environ["F038_ROBOCASA_PYTHON"], "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for op in ({"op": "init", "seed": s}, {"op": "auto", "config": {}, "trace_path": str(OUT / f"trace_{s}.json")}, {"op": "close"}):
            p.stdin.write(json.dumps(op) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": s, "error": x["error"][-3000:], "outcome": "error"}
                break
            if op["op"] == "auto":
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    b = json.dumps(r, indent=1, default=str).encode()
    (OUT / f"seed_{s}.json").write_bytes(b)
    d = ((r.get("trial") or {}).get("dynamic")) or {}
    return s, r["outcome"], d.get("steps"), d.get("stop"), hashlib.sha256(b).hexdigest()[:16]


if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[1:]]
    reg = json.loads((OUT / "registration.json").read_text())
    v = verify(reg)
    print("FROZEN verify", json.dumps(v), flush=True)
    if not v["ok"]:
        sys.exit("frozen sources, inputs or simulator revisions differ from the registration: nothing run")
    assert all(s in reg["scenes"] for s in seeds)
    done = [s for s in seeds if (OUT / f"seed_{s}.json").exists()]
    if done:
        sys.exit(f"result already exists for {done}: exactly one attempt per scene")
    with ThreadPoolExecutor(len(seeds)) as ex:
        for row in ex.map(one, seeds):
            print("FROZEN", row, flush=True)
