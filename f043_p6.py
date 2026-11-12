#!/usr/bin/env python3
"""F043 Phase 6 client (evaluation-only, uncommitted; scratch only).

  uv run python f043_p6.py dev <out> <label>            development on control 18b only (labels: 18b_guard, 18b_fault_*, 18b_stageA)
  uv run python f043_p6.py control <out> <label>        registered control / guard-fault runs on 18b
  uv run python f043_p6.py stageA <out> <id> ...        registered Stage A measurement (ids 7, 15, 16); one run per candidate
  uv run python f043_p6.py stageB <out> <id> ...        registered Stage B; refused unless that candidate's Stage A passed; one attempt
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "f043_p6_worker.py"
CONTROL = {"18b_guard": ("B", []), "18b_stageA": ("A", []),
           "18b_fault_tracking": ("B", [["lift_off_settle", 0, "pos_err_m", 0.004]]), "18b_fault_clearance": ("B", [["lift_off_settle", 0, "cup_clear_m", 0.0185]]),
           "18b_fault_arm_clearance": ("B", [["lift_off_settle", 3, "arm_clear_m", 0.017]])}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    mode, out, ids = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name, sys.argv[3:]
    assert mode in ("dev", "control", "stageA", "stageB")
    cands = json.loads((out / "candidates.json").read_text())["candidates"]
    if mode != "dev":
        reg = json.loads((out / "registration.json").read_text())
        assert reg["worker_sha256"] == sha(WORKER) and reg["client_sha256"] == sha(__file__) and reg["candidates_sha256"] == sha(out / "candidates.json"), "registration does not match the current files"
    for i in ids:
        if mode in ("dev", "control"):
            assert i in CONTROL
            cid, (stage, faults), name = "18b", CONTROL[i], f"control_{i}"
        else:
            assert i in ("7", "15", "16")
            cid, stage, faults, name = i, mode[-1], [], f"stage{mode[-1]}_{i}"
            if mode == "stageB":
                a = json.loads((out / f"stageA_{i}.json").read_text())
                if a.get("outcome") != "stage_a_pass":
                    print("F043P6", name, "REFUSED: Stage A did not pass for this candidate", flush=True)
                    continue
        dst = out / f"{name}.json"
        if mode != "dev" and dst.exists():
            print("F043P6", name, "result exists: one attempt only, skipped", flush=True)
            continue
        c = cands[cid]
        with open(out / f"worker_{name}.log", "w") as log:
            p = subprocess.Popen([os.environ["F038_ROBOCASA_PYTHON"], "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                 text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
            r = None
            for op in ({"op": "init", "seed": c["seed"]}, {"op": "trial", "candidate": c, "stage": stage, "faults": faults, "trace_path": str(out / f"trace_{name}.json")}, {"op": "close"}):
                p.stdin.write(json.dumps(op) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
                x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
                if not x["ok"]:
                    r = {"id": name, "error": x["error"][-4000:], "failed_op": op["op"]}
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
            print("F043P6", name, "ERROR", r["failed_op"], r["error"][-900:].replace("\n", " | "), flush=True)
        else:
            d, s = r["dynamic"] or {}, r.get("lift_off_settle") or {}
            print("F043P6", name, json.dumps({"outcome": r["outcome"], "stop": d.get("stop"), "steps": d.get("steps"), "checkpoints": d.get("checkpoints"),
                                              "settle": {k: s.get(k) for k in ("steps", "guard_first_satisfied_step", "cup_clear_first_m", "cup_clear_max_m", "cup_clear_final_m", "pos_err_final_mm", "pass", "fail_reasons")},
                                              "hold": None if not d.get("hold") else {k: d["hold"].get(k) for k in ("class", "invoked", "stabilised")}, "sha256": hashlib.sha256(b).hexdigest()[:16]}), flush=True)
