#!/usr/bin/env python3
"""F043 autonomous improvement client (evaluation-only, uncommitted; scratch only).

  uv run python f043_auto.py <label> '<config json>' <seed> ...     -> traces/f043_auto/<label>/seed_N.json, appends traces/f043_auto/log.jsonl
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / (os.environ.get("F043_AUTO_WORKER") or "f043_auto_worker.py")


def one(label, cfg, s, out):
    with open(out / f"worker_{s}.log", "w") as log:
        p = subprocess.Popen([os.environ["F038_ROBOCASA_PYTHON"], "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for op in ({"op": "init", "seed": s}, {"op": "auto", "config": cfg, "trace_path": str(out / f"trace_{s}.json")}, {"op": "close"}):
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
    (out / f"seed_{s}.json").write_text(json.dumps(r, indent=1, default=str))
    d = ((r.get("trial") or {}).get("dynamic")) or {}
    ch = r.get("chosen") or {}
    line = {"label": label, "seed": s, "outcome": r["outcome"], "lift_off_m": r.get("lift_off_m"), "grasp": ch.get("grasp"), "path": ch.get("path"), "planned": ch.get("recorded"), "torque_mNm": ch.get("pinch_torque_mNm"),
            "stop": d.get("stop"), "steps": d.get("steps"), "checkpoints": d.get("checkpoints"), "drift": [d.get("max_grasp_drift_m"), d.get("max_grasp_drift_rad")], "pads": d.get("both_pads_maintained"),
            "cup_clear": [d.get("min_carried_cup_clear_m"), d.get("min_carried_cup_clear_phase")], "arm_clear": [d.get("min_arm_clear_m"), d.get("min_arm_clear_phase")], "te_mm": d.get("max_te_mm"), "rot": d.get("max_rot_err_rad"),
            "jm": d.get("min_joint_margin_rad"), "jstep": d.get("max_joint_step_rad"), "error": (r.get("error") or "")[-600:] or None, "search": r.get("search"), "worker_sha": hashlib.sha256(WORKER.read_bytes()).hexdigest()[:12], "config": cfg}
    return line


if __name__ == "__main__":
    label, cfg, seeds = sys.argv[1], json.loads(sys.argv[2]), [int(x) for x in sys.argv[3:]]
    out = ROOT / "traces" / "f043_auto" / label
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(len(seeds)) as ex:
        lines = list(ex.map(lambda s: one(label, cfg, s, out), seeds))
    with open(ROOT / "traces" / "f043_auto" / "log.jsonl", "a") as f:
        for ln in lines:
            f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), **ln}, default=str) + "\n")
            print("AUTO", json.dumps({k: v for k, v in ln.items() if k not in ("config", "search", "worker_sha")}, default=str)[:900], flush=True)
