#!/usr/bin/env python3
"""F043 registered transfer validation client (evaluation-only, uncommitted).

  uv run python f043_transfer.py preflight <out> <seed>     scratch-only preflight (no registered step); development of the infrastructure
  uv run python f043_transfer.py sequence <out>             the registered sequence 18, 16, 15, 7: one attempt per scene, no retry;
                                                            stops at the first registered stop, material mismatch, failed preflight or error
Before every scene: frozen source/input hashes, simulator revisions, git tree and this infrastructure's registration are verified.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "f043_transfer_worker.py"
ORDER = [18, 16, 15, 7]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def provenance(reg):
    fz = json.loads((ROOT / "traces/f043_frozen_v1/registration.json").read_text())
    bad = [p for p, h in {**fz["source_sha256"], **fz["input_sha256"]}.items() if sha(ROOT / p) != h]
    sims = {k: subprocess.run(["git", "-C", v["path"], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() == v["head"]
            and not subprocess.run(["git", "-C", v["path"], "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip() for k, v in fz["simulator_sources"].items()}
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    py = os.environ["F038_ROBOCASA_PYTHON"]
    frz = hashlib.sha256(subprocess.run([py, "-I", "-m", "pip", "freeze"], capture_output=True, text=True).stdout.encode()).hexdigest()
    out = {"frozen_registration_sha256_ok": reg is None or sha(ROOT / "traces/f043_frozen_v1/registration.json") == reg["frozen_registration_sha256"], "frozen_files_mismatched": bad,
           "frozen_results_ok": reg is None or all(sha(ROOT / p) == h for p, h in reg["frozen_results_sha256"].items()), "simulator_sources_ok": sims, "git_head_ok": head == fz["git_head"], "tracked_changes": dirty,
           "dependencies_ok": frz == fz["dependencies"]["pip_freeze_sha256"], "infrastructure_ok": reg is None or (sha(WORKER) == reg["worker_sha256"] and sha(__file__) == reg["client_sha256"])}
    out["ok"] = bool(out["frozen_registration_sha256_ok"] and not bad and out["frozen_results_ok"] and all(sims.values()) and out["git_head_ok"] and not dirty and out["dependencies_ok"] and out["infrastructure_ok"])
    return out


def call(out, seed, op, tag):
    with open(out / f"worker_{tag}_{seed}.log", "w") as log:
        p = subprocess.Popen([os.environ["F038_ROBOCASA_PYTHON"], "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for o in ({"op": "init", "seed": seed}, {"op": op, "trace_path": str(out / f"trace_{seed}.json")}, {"op": "close"}):
            p.stdin.write(json.dumps(o) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": seed, "error": x["error"][-4000:], "outcome": "error", "failed_op": o["op"]}
                break
            if o["op"] == op:
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    return r


if __name__ == "__main__":
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    out.mkdir(parents=True, exist_ok=True)
    if mode == "preflight":
        s = int(sys.argv[3])
        r = call(out, s, "preflight", "preflight")
        (out / f"preflight_{s}.json").write_text(json.dumps(r, indent=1, default=str))
        print("TRANSFER preflight", s, json.dumps({"error": r["error"][-1500:]} if "error" in r else {"passed": r["passed"], "checks": r["checks"], "wall_s": r["wall_s"]}), flush=True)
        sys.exit(0)
    assert mode == "sequence"
    reg = json.loads((out / "registration.json").read_text())
    log = []
    for s in ORDER:
        dst = out / f"seed_{s}.json"
        if dst.exists():
            sys.exit(f"a result already exists for seed {s}: one attempt per scene; sequence not (re)started")
        pv = provenance(reg)
        if not pv["ok"]:
            log.append({"seed": s, "decision": "stop: provenance check failed", "provenance": pv})
            print("TRANSFER", s, "PROVENANCE FAILED", json.dumps(pv), flush=True)
            break
        r = call(out, s, "transfer", "transfer")
        r["provenance"] = pv
        b = json.dumps(r, indent=1, default=str).encode()
        dst.write_bytes(b)
        d = (r.get("registered") or {}).get("dynamic") or {}
        cont = bool(r.get("sequence_may_continue"))
        row = {"seed": s, "outcome": r["outcome"], "preflight": None if "preflight" not in r else r["preflight"]["checks"], "steps": d.get("steps"), "stop": d.get("stop"), "comparison": r.get("comparison"),
               "decision": "continue" if cont else "stop sequence", "sha256": hashlib.sha256(b).hexdigest(), "error": (r.get("error") or "")[-1500:] or None}
        log.append(row)
        print("TRANSFER", s, json.dumps(row, default=str)[:1500], flush=True)
        if not cont:
            break
    (out / "sequence_log.json").write_text(json.dumps(log, indent=1, default=str))
