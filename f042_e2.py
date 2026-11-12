#!/usr/bin/env python3
"""F042 E2 client (evaluation-only, uncommitted; no model calls).

  uv run python f042_e2.py preflight <out_dir_name>     no motion -> traces/<out>/preflight_seed_18.json
  uv run python f042_e2.py run <out_dir_name>           preflight, then ONE monitored physical attempt if it passes
                                                         -> traces/<out>/e2_seed_18.json   (needs F038_ROBOCASA_PYTHON)

Both modes first verify traces/<out>/evidence.json: sha256 of every listed F040-F042 file, git HEAD, and that no tracked
file differs from HEAD. `run` additionally needs registration.json naming the current worker/client hashes and refuses
to start if a result already exists (one attempt; no retry).
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "f042_e2_worker.py"
SEED = 18


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def evidence(out):
    ev = json.loads((out / "evidence.json").read_text())
    bad = [p for p, h in ev["sha256"].items() if not (ROOT / p).exists() or sha(ROOT / p) != h]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sims = {k: subprocess.run(["git", "-C", v["path"], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() == v["head"] for k, v in ev["simulator_sources"].items()}
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"files_checked": len(ev["sha256"]), "mismatched": bad, "git_head": head, "git_head_expected": ev["git_head"], "tracked_changes": dirty, "simulator_sources_match": sims,
            "ok": not bad and head == ev["git_head"] and not dirty and all(sims.values())}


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
    assert mode in ("preflight", "run", "carry_test")
    dst = out / {"preflight": "preflight_seed_18.json", "carry_test": "carry_test_seed_18.json", "run": "e2_seed_18.json"}[mode]
    ev = evidence(out)
    print("E2 evidence", json.dumps(ev), flush=True)
    if not ev["ok"]:
        sys.exit("evidence check failed: no worker started, no motion")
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
            r["client_evidence_check"] = ev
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
        s = {"error": r["error"][-2500:]}
    elif mode == "carry_test":
        s = {"decision_carry_settle_steps": r["decision_carry_settle_steps"], "tests": r["tests"], "env_timestep": r["env_timestep"]}
    elif mode == "preflight":
        s = {"passed": r["passed"], "failed_checks": [k for k, v in r["checks"].items() if not v], "n_checks": len(r["checks"]), "wall_s": r["wall_s"]}
    else:
        ph = r["physical"]
        s = {"outcome": r["outcome"], "preflight_passed": r["preflight"]["passed"], "failed_checks": [k for k, v in r["preflight"]["checks"].items() if not v], "executed": r["executed"],
             "stop": None if not ph or not ph["stop"] else {k: ph["stop"][k] for k in ("reason", "phase", "k", "t_env")},
             "hold": None if not ph or not ph["hold"] else {k: ph["hold"].get(k) for k in ("class", "invoked", "steps", "stabilised", "terminated", "end", "max_disp_m", "final_disp_m")},
             "checkpoints": None if not ph else {c["checkpoint"]: c["passed"] for c in ph["checkpoints"]}, "steps": None if not ph else ph["steps"],
             "extraction_success": None if not ph else ph["extraction_success"], "native_task_success": None if not ph else ph["native_task_success"],
             "env_timestep_end": None if not ph else ph["env_timestep_end"]}
    print("E2", mode, json.dumps({**s, "sha256": hashlib.sha256(b).hexdigest()}, indent=1), flush=True)
