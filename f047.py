#!/usr/bin/env python3
"""F047 client (evaluation-only, uncommitted; scratch only, no registered episode, no model calls).

  uv run python f047.py register                   write traces/f047/registration.json (parameters, run plan, hashes); refuses to overwrite
  uv run python f047.py <op> <tag> <seed> ...      worker op (retreat | downstream) per seed -> traces/f047/<tag>/seed_N.json
                                                   optional retreat config: env F047_CFG='{"key": value}'   parallelism: F047_PAR (default 10)

Refuses any seed outside development seeds 0-79, refuses to overwrite a result (one attempt per scene per tag), and refuses to
run if the worker or a frozen F042-F046 source differs from the registration.
"""
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces" / "f047"
WORKER = ROOT / "f047_worker.py"
PY = os.environ.get("F038_ROBOCASA_PYTHON", "/home/jonathan/miniconda3/envs/robocasa/bin/python")
DEV = list(range(80))
BLOCKED = [3, 4, 5, 8, 10, 11, 13, 22, 27, 33, 36, 39, 44, 51, 54, 58, 65, 77, 78, 79]
FROZEN46 = ["f046_worker.py", "f046.py", "f046_eval.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen():
    reg46 = json.loads((ROOT / "traces" / "f046" / "split_and_baseline.json").read_text())
    return {**reg46["frozen_sha256"], **{p: sha(ROOT / p) for p in FROZEN46}}


def register():
    path = OUT / "registration.json"
    if path.exists():
        sys.exit("registration exists: not overwritten")
    import importlib.util, re
    src = WORKER.read_text()
    r47 = re.search(r"^R47 = (\{.*?^\})", src, re.S | re.M).group(1)
    OUT.mkdir(parents=True, exist_ok=True)
    reg = {"experiment": "F047 base-retreat prototype: scratch-only dynamic verification (stages 1-3)",
           "registered_at": subprocess.run(["date", "-Is"], capture_output=True, text=True).stdout.strip(),
           "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
           "development_set": DEV, "reset_blocked": BLOCKED, "held_out_not_used": "80-99",
           "revision": 2, "previous": "registration_v1.json (sign-based friction offset; results under s2_*/s3_*, kept)",
           "bring_up_note": "revised command law developed on development seeds 22, 51, 54, 3, 11 and an isolated base plant identification on seed 22 before this registration; parameters frozen here",
           "worker_sha256": sha(WORKER), "client_sha256": sha(__file__), "R47_source": r47, "frozen_sha256": frozen(),
           "runs": {"r2_nominal": "retreat, 20 blocked scenes, nominal",
                    "r2_dir_m10 / r2_dir_m5 / r2_dir_p5 / r2_dir_p10": "base driven along a line rotated by -10/-5/+5/+10 deg (monitors keep the nominal line)",
                    "r2_fric_090 / r2_fric_110": "simulated base joint friction scaled 0.9 / 1.1",
                    "r2_fric_060": "stress: simulated base joint friction scaled 0.6 (friction saturates inside the command range)",
                    "r2_cmd_090 / r2_cmd_110": "base command gain error: applied command scaled 0.9 / 1.1",
                    "r2_stop15": "stop injected at step 15 (at cruise speed): stopping distance",
                    "r3_accessible": "retreat op on the 60 accessible scenes: must be not_needed with unchanged state",
                    "r3_downstream": "retreat, then unchanged F045 grasp generation and F046 auto46 from the settled state, 20 blocked scenes"},
           "one_attempt_per_scene_per_tag": True, "evidence_kind": "scratch dynamics only; base joints simulated only inside the retreat; no registered episode"}
    path.write_text(json.dumps(reg, indent=1))
    print("registered", path)


def one(op, tag, s, cfg):
    out = OUT / tag
    with open(out / f"worker_{s}.log", "w") as log:
        p = subprocess.Popen([PY, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        wcfg = cfg if op == "retreat" else {"retreat": cfg, "grasp_dir": f"traces/f047/{tag}_grasps"}
        for req in ({"op": "init", "seed": s}, {"op": op, "config": wcfg, "trace_path": str(out / f"trace_{s}.json")}, {"op": "close"}):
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
    rr = r.get("retreat", r)
    return s, rr.get("outcome"), rr.get("stop_reason"), rr.get("steps"), (r.get("auto46") or {}).get("brief")


if __name__ == "__main__":
    if sys.argv[1] == "register":
        register()
        sys.exit()
    op, tag, seeds = sys.argv[1], Path(sys.argv[2]).name, [int(x) for x in sys.argv[3:]]
    if op not in ("retreat", "downstream"):
        sys.exit(f"unknown op {op}")
    bad = [s for s in seeds if s not in DEV]
    if bad:
        sys.exit(f"{bad} not in development seeds 0-79: nothing run")
    reg = json.loads((OUT / "registration.json").read_text())
    if sha(WORKER) != reg["worker_sha256"]:
        sys.exit("worker differs from the registration")
    diff = [p for p, h in reg["frozen_sha256"].items() if sha(ROOT / p) != h]
    if diff:
        sys.exit(f"frozen F042-F046 sources changed: {diff}")
    done = [s for s in seeds if (OUT / tag / f"seed_{s}.json").exists()]
    if done:
        sys.exit(f"results exist for {done} under {tag}: one attempt per scene, nothing run")
    (OUT / tag).mkdir(parents=True, exist_ok=True)
    cfg = json.loads(os.environ.get("F047_CFG", "{}"))
    with ThreadPoolExecutor(int(os.environ.get("F047_PAR", "10"))) as ex:
        for row in ex.map(lambda s: one(op, tag, s, cfg), seeds):
            print("F047", op, tag, row, flush=True)
