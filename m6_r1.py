#!/usr/bin/env python3
"""SCALE001-M6-R1: trusted driver of the ClothDojo installation and compatibility qualification.

It starts ONE cloth simulator process at a time (scale001_eval_recorder_m6.py in the isolated M6 environment), and only
when all of these hold:
  - the authorization record docs/scale001/m6r1/m6r1_authorization.json exists and names the run (written on the
    user's instruction of 2026-12-07; archived into the run directory when the run is closed);
  - the process is not running under pytest (a test can never launch a real simulator; tests pass their own `spawn`);
  - the storage guard allows the expected growth (m6_guard.storage);
  - no other simulator is active and no registration is stale or unreadable (m6_guard.busy);
  - the GPU time already charged plus this start's limit stays within the authorized ceiling.
GPU time is charged as the wall time of the simulator process, reserved at its time limit before the start and settled
when it ends, in an append-only ledger. A `score` start hides the GPU from the process and is charged nothing.

  .venv/bin/python m6_r1.py status
  .venv/bin/python m6_r1.py start <op> '<params json>' [--limit-s N]
  .venv/bin/python m6_r1.py close            archive the authorization, verify cleanup, write the summary"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import m6_guard as G

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m6r1"
AUTH = DOCS / "m6r1_authorization.json"
STAGE = "SCALE001-M6-R1"
GPU_H_CEILING = 1.0
PY = G.M6 / "venv/bin/python"
CHILD = ROOT / "scale001_eval_recorder_m6.py"
EXPECTED_GROWTH_GB = {"envcheck": 1.0, "fold": 1.5, "score": 0.05}
DEFAULT_LIMIT_S = {"envcheck": 600, "fold": 900, "score": 600}


class Refused(Exception):
    pass


def authorization(auth=AUTH):
    if not auth.exists():
        raise Refused(f"no authorization record ({auth.name}); nothing is started")
    a = json.loads(auth.read_text())
    need = {"stage": STAGE, "api_usd": 0, "model_calls": 0}
    bad = [k for k, v in need.items() if a.get(k) != v]
    if bad or not isinstance(a.get("run"), str) or not 0 < float(a.get("gpu_h", 0)) <= GPU_H_CEILING:
        raise Refused(f"authorization record is not a valid {STAGE} authorization (fields {bad or ['run', 'gpu_h']})")
    return a


def out_dir(run):
    return G.M6 / "out" / run


def ledger(run):
    p = out_dir(run) / "gpu_ledger.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def charged_s(rows):
    """Settled wall time, plus the full limit of any start that was reserved and never settled (charged at its bound)."""
    settled = {r["id"]: r for r in rows if r["event"] == "settle"}
    return sum(settled[r["id"]]["gpu_s"] if r["id"] in settled else r["limit_s"] for r in rows if r["event"] == "reserve" and r["gpu"])


def _append(run, row):
    out_dir(run).mkdir(parents=True, exist_ok=True)
    with open(out_dir(run) / "gpu_ledger.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def _gpu_apps():
    p = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    return {int(a.split(",")[0]): int(a.split(",")[1]) for a in p.stdout.strip().splitlines() if a.strip()} if p.returncode == 0 else None


def _gpu_used():
    p = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    return int(p.stdout.strip().splitlines()[0]) if p.returncode == 0 else None


def child_env(gpu):
    """Explicit allowlist: no credential, no display, the kernel cache inside the M6 directory."""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(G.M6 / "home"), "LANG": "C.UTF-8", "WARP_CACHE_PATH": str(G.M6 / "cache/warp"), "PYTHONDONTWRITEBYTECODE": "1",
           "CUDA_VISIBLE_DEVICES": "0" if gpu else "", "PYTHONPATH": str(ROOT)}
    (G.M6 / "home").mkdir(parents=True, exist_ok=True)
    return env


def _spawn(argv, env, log):
    return subprocess.Popen(argv, env=env, cwd=str(G.M6), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def start(op, params, limit_s=None, spawn=None, auth=AUTH):
    """Run one simulator process to its end. Returns the record of the start; raises Refused before anything is started."""
    if spawn is None and "PYTEST_CURRENT_TEST" in os.environ:
        raise Refused("a test may not start a real simulator")
    a = authorization(auth)
    run, gpu = a["run"], op != "score"
    limit_s = int(limit_s or DEFAULT_LIMIT_S[op])
    rows = ledger(run)
    if gpu and charged_s(rows) + limit_s > float(a["gpu_h"]) * 3600:
        raise Refused(f"GPU ceiling: {charged_s(rows):.0f} s charged + {limit_s} s limit exceeds {float(a['gpu_h']) * 3600:.0f} s")
    st = G.storage(EXPECTED_GROWTH_GB[op])
    if st["problems"]:
        raise Refused("storage guard: " + "; ".join(st["problems"]))
    why = G.busy()
    if why:
        raise Refused(why)
    try:
        G.claim(run)
    except FileExistsError:
        raise Refused("a cloth registration already exists") from None
    rid = f"{len([r for r in rows if r['event'] == 'reserve']) + 1:03d}_{op}"
    label = params.get("label", rid)
    od = out_dir(run)
    od.mkdir(parents=True, exist_ok=True)
    result = od / f"{rid}.json"
    params = {**params, "out_dir": str(od), "label": label}
    rec = {"id": rid, "op": op, "limit_s": limit_s, "storage_before": st, "gpu_used_before_mb": _gpu_used()}
    _append(run, {"event": "reserve", "id": rid, "gpu": gpu, "limit_s": limit_s, "at": time.time()})
    t0 = time.time()
    proc = None
    try:
        with open(od / f"{rid}.log", "w") as log:
            proc = (spawn or _spawn)([str(PY), str(CHILD), run, op, str(result), json.dumps(params)], child_env(gpu), log)
            G.bind(proc.pid)
            peak, timed_out = 0, False
            while proc.poll() is None:
                apps = _gpu_apps() if gpu and spawn is None else None
                if apps and proc.pid in apps:
                    peak = max(peak, apps[proc.pid])
                if time.time() - t0 > limit_s:
                    timed_out = True
                    os.killpg(proc.pid, signal.SIGKILL)
                    break
                time.sleep(0.5)
            proc.wait(timeout=60)
        wall = time.time() - t0
        rec.update(returncode=proc.returncode, timed_out=timed_out, wall_s=round(wall, 2), gpu_peak_process_mb=peak if gpu else None)
    finally:
        wall = time.time() - t0
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=60)
        _append(run, {"event": "settle", "id": rid, "gpu_s": round(wall, 2) if gpu else 0.0, "at": time.time()})
        for _ in range(40):                                        # the process is gone; wait until nothing of it is listed
            if not G.cloth_processes():
                break
            time.sleep(0.5)
        left = G.cloth_processes()
        apps = _gpu_apps() if spawn is None else {}
        rec["cleanup"] = {"cloth_processes_left": left, "pid_in_gpu_list_after": (proc.pid in apps) if (apps is not None and proc is not None) else None, "gpu_used_after_mb": _gpu_used(),
                          "registration_released": False}
        if not left:
            G.release()
            rec["cleanup"]["registration_released"] = True
    rec["storage_after"] = G.storage(0.0)
    rec["result"] = json.loads(result.read_text()) if result.exists() else None
    (od / f"{rid}.record.json").write_text(json.dumps(rec, indent=1))
    return rec


def status(auth=AUTH):
    out = {"authorization": None, "storage": G.storage(0.0), "busy": G.busy(), "registration": G.registration()}
    try:
        a = authorization(auth)
        rows = ledger(a["run"])
        out["authorization"] = {"run": a["run"], "gpu_h": a["gpu_h"]}
        out["gpu_charged_s"] = round(charged_s(rows), 1)
        out["gpu_charged_h"] = round(charged_s(rows) / 3600, 4)
    except Refused as e:
        out["refused"] = str(e)
    return out


def close(auth=AUTH):
    """Archive the authorization into the run directory (after which nothing can be started) and report the end state."""
    a = authorization(auth)
    run = a["run"]
    rows = ledger(run)
    summary = {"run": run, "closed_at": time.strftime("%Y-%m-%d %H:%M:%S"), "starts": len([r for r in rows if r["event"] == "reserve"]), "gpu_charged_s": round(charged_s(rows), 1),
               "gpu_charged_h": round(charged_s(rows) / 3600, 4), "gpu_ceiling_h": a["gpu_h"], "busy_after": G.busy(), "registration_after": G.registration(), "cloth_processes_after": G.cloth_processes(),
               "gpu_apps_after": _gpu_apps(), "gpu_used_after_mb": _gpu_used(), "storage_after": G.storage(0.0)}
    out_dir(run).mkdir(parents=True, exist_ok=True)
    shutil.move(str(auth), str(out_dir(run) / "m6r1_authorization.archived.json"))
    (out_dir(run) / "close.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["status"]:
            print(json.dumps(status(), indent=1))
        elif sys.argv[1:2] == ["start"] and len(sys.argv) >= 4:
            lim = int(sys.argv[sys.argv.index("--limit-s") + 1]) if "--limit-s" in sys.argv else None
            r = start(sys.argv[2], json.loads(sys.argv[3]), lim)
            res = r.pop("result") or {}
            print(json.dumps({"record": {k: r[k] for k in ("id", "returncode", "timed_out", "wall_s", "gpu_peak_process_mb", "cleanup")}, "ok": res.get("ok"), "error": res.get("error"), "traceback": res.get("traceback")}, indent=1))
        elif sys.argv[1:] == ["close"]:
            print(json.dumps(close(), indent=1))
        else:
            sys.exit(__doc__)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        sys.exit(2)
