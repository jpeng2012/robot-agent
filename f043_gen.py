#!/usr/bin/env python3
"""F043 fresh-scene generalisation client (evaluation-only, uncommitted; scratch only).

  uv run python f043_gen.py screen <seed> ...     frozen Phase 1 grasp screen -> traces/f043_gen_v1/phase1/seed_N.json
  uv run python f043_gen.py auto <seed> ...       frozen algorithm, default settings, ONE attempt -> traces/f043_gen_v1/seed_N.json

Both verify traces/f043_gen_v1/registration.json (frozen sources, simulator revisions, this infrastructure) and refuse to
overwrite an existing result. `auto` needs the scene's screen result.
"""
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces" / "f043_gen_v1"
WORKER = ROOT / "f043_gen_worker.py"
PAR = int(os.environ.get("F043_GEN_PAR", "5"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify(reg):
    bad = [p for p, h in reg["source_sha256"].items() if sha(ROOT / p) != h]
    sims = {k: subprocess.run(["git", "-C", v["path"], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() == v["head"] for k, v in reg["simulator_sources"].items()}
    return {"mismatched": bad, "simulator_sources_match": sims, "ok": not bad and all(sims.values())}


def one(mode, s):
    dst = (OUT / "phase1" / f"seed_{s}.json") if mode == "screen" else (OUT / f"seed_{s}.json")
    with open(OUT / f"worker_{mode}_{s}.log", "w") as log:
        p = subprocess.Popen([os.environ["F038_ROBOCASA_PYTHON"], "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for op in ({"op": "init", "seed": s, "mode": mode}, {"op": mode, "trace_path": str(OUT / f"trace_{s}.json")}, {"op": "close"}):
            try:
                p.stdin.write(json.dumps(op) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
            except Exception:
                line = ""
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": s, "error": x["error"][-3000:], "outcome": "error", "failed_op": op["op"]}
                break
            if op["op"] == mode:
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    b = json.dumps(r, indent=1, default=str).encode()
    dst.write_bytes(b)
    if "error" in r:
        return s, "ERROR " + r["failed_op"], r["error"][-200:].replace("\n", " | ")
    if mode == "screen":
        f = lambda x: "%d%d%d" % (x["L1"], x["L2"], x["L3"])
        return s, r["model"].split("/")[0], "A " + f(r["A"]), "B " + f(r["B"]), [r["A"]["n_L3"], r["B"]["n_L3"]], r["wall_s"]["total"]
    d = ((r.get("trial") or {}).get("dynamic")) or {}
    return s, r["outcome"], d.get("steps"), (d.get("stop") or {}).get("reason"), d.get("min_carried_cup_clear_m"), hashlib.sha256(b).hexdigest()[:16]


if __name__ == "__main__":
    mode, seeds = sys.argv[1], [int(x) for x in sys.argv[2:]]
    assert mode in ("screen", "auto")
    reg = json.loads((OUT / "registration.json").read_text())
    v = verify(reg)
    print("GEN verify", json.dumps(v), flush=True)
    if not v["ok"]:
        sys.exit("frozen sources or simulator revisions differ from the registration: nothing run")
    assert all(s in reg["scenes"] for s in seeds)
    done = [s for s in seeds if ((OUT / "phase1" / f"seed_{s}.json") if mode == "screen" else (OUT / f"seed_{s}.json")).exists()]
    if done:
        sys.exit(f"result already exists for {done}: one run per scene")
    if mode == "auto":
        miss = [s for s in seeds if not (OUT / "phase1" / f"seed_{s}.json").exists()]
        if miss:
            sys.exit(f"no screen result for {miss}")
    with ThreadPoolExecutor(PAR) as ex:
        for row in ex.map(lambda s: one(mode, s), seeds):
            print("GEN", mode, row, flush=True)
