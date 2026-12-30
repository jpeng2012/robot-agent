#!/usr/bin/env python3
"""SCALE001-M6-R2: trusted driver of the ClothDojo adapter diagnostics (standard library only, so the tool host in the
policy environment can import it).

It starts ONE cloth simulator process at a time (scale001_eval_recorder_m6r2.py in the isolated M6 environment) under
the unchanged rules of M6-R1 (m6_r1.py), with what this stage adds:
  - the authorization record is docs/scale001/m6r2/m6r2_authorization.json (stage SCALE001-M6-R2, written on the
    user's instruction of 2026-12-07 and archived when a run is closed). No other stage's record is accepted: an
    acquisition session cannot be started with it, because nothing here starts a model or an agent. A process started
    with M6_DRIVER_STAGE=SCALE001-M6-A0 reads only docs/scale001/m6a0/m6a0_authorization.json, with its own ledger and
    ceilings (STAGES);
  - the GPU ledger is ONE file for the whole stage (external/scale001_m6/out/m6r2/gpu_ledger.jsonl), so several runs
    share the 1.5 GPU-hour ceiling;
  - the M6 directory may grow by at most 1.5 GB over its size when the stage began (recorded in the authorization),
    in addition to every rule of m6_guard.storage (52 GB project, 7 GB M6, 20 GB physically free);
  - two ways to start: `start` runs one process to its end (diagnostics, offline scoring); `open_server` /
    `close_server` hold one interactive episode server for the tool host;
  - (SCALE001-M6-A0, amendment 1) the paid stage's GPU cap is the authorization's single field `gpu_h_cap`, the same one
    the launcher reads; an episode server may be given an ABSOLUTE monotonic deadline (time.monotonic(), one system-wide
    clock on Linux, so it means the same instant in the launcher, the tool host and here). The server's life is then the
    time left to that deadline, a watchdog kills it at the deadline, and the ledger reserves that life plus CLEANUP_S and
    charges the cleanup it waited for. Without a deadline every rule is M6-R2's, unchanged.
A test can start nothing: without an injected `spawn` every start refuses under pytest.

  .venv/bin/python m6_r2.py status
  .venv/bin/python m6_r2.py start <op> '<params json>' [--limit-s N]
  .venv/bin/python m6_r2.py close            archive the authorization, verify cleanup, write the summary"""
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import m6_guard as G
import m6_r1 as R1

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs/scale001/m6r2"
# One driver, one stage per process, chosen by M6_DRIVER_STAGE (default M6-R2, whose rules are unchanged). Each stage
# has its own authorization record, GPU ledger and ceilings. SCALE001-M6-A0 is the acquisition stage: its record also
# carries the paid fields that m6_a0.py reads; the driver itself still starts no model and reads no credential.
STAGES = {"SCALE001-M6-R2": {"auth": DOCS / "m6r2_authorization.json", "gpu_h": 1.5, "growth_gb": 1.5, "out": "m6r2", "paid": False},
          "SCALE001-M6-A0": {"auth": ROOT / "docs/scale001/m6a0/m6a0_authorization.json", "gpu_h": 7.5, "growth_gb": 2.5, "out": "m6a0", "paid": True},   # amendment 2: 7.5 GPU-h (was 5.4), 2.5 GB (was 1.5)
          # The bounded engineering smoke test of the watchdog path (user instruction of 2026-12-08): at most 3 simulator
          # starts for the whole stage (a scene-build restart counts), 0.25 GPU-h with startup and cleanup, $0, no model.
          "SCALE001-M6-SMOKE": {"auth": ROOT / "docs/scale001/m6smoke/m6smoke_authorization.json", "gpu_h": 0.25, "growth_gb": 1.0, "out": "m6smoke", "paid": False, "max_starts": 3}}
STAGE = os.environ.get("M6_DRIVER_STAGE", "SCALE001-M6-R2")
if STAGE not in STAGES:
    raise SystemExit(f"unknown driver stage {STAGE!r}")
AUTH = STAGES[STAGE]["auth"]
GPU_H_CEILING = STAGES[STAGE]["gpu_h"]
STAGE_GROWTH_GB = STAGES[STAGE]["growth_gb"]
OUT = G.M6 / "out" / STAGES[STAGE]["out"]
LEDGER = OUT / "gpu_ledger.jsonl"
PY = G.M6 / "venv/bin/python"
CHILD = ROOT / "scale001_eval_recorder_m6r2.py"
CPU_OPS = ("score", "retain")                                   # the GPU is hidden from these; nothing is charged
EXPECTED_GROWTH_GB = {"kin": 0.05, "play": 0.7, "serve": 0.7, "score": 0.05, "retain": 0.1}
DEFAULT_LIMIT_S = {"kin": 300, "play": 600, "serve": 900, "score": 600, "retain": 900}
Refused = R1.Refused
# Enforced bounds of one M6-A0 episode (seconds; m6a0_protocol_amendment_1). The launcher reserves, the tool host
# schedules and this driver enforces from these same numbers:
#   server_s          the life of the episode server(s) of one scored episode, the restart of a faulted scene build included
#   collect_server_s  the same for one input recording (scene build and one observation; 14-18 s measured)
#   cleanup_s         the worst case of _end: 30 s for a clean exit + 60 s after SIGKILL + 20 s for the process list
#   host_post_s       the host's own work around an episode (sandbox close, trace writing, record and index)
A0_BOUNDS = {"server_s": 420, "collect_server_s": 90, "cleanup_s": 120, "host_post_s": 30}
CLEANUP_S = A0_BOUNDS["cleanup_s"]
MIN_SERVER_S = 60                                               # a server with less time left than this is not started


def episode_bound_s(kind):
    """The whole reserved time of one episode of `kind` ("score" or "collect"), cleanup and host work included."""
    return A0_BOUNDS["server_s" if kind == "score" else "collect_server_s"] + A0_BOUNDS["cleanup_s"] + A0_BOUNDS["host_post_s"]


def server_deadline(op_deadline, kind, now=None):
    """The absolute deadline of one episode's server(s), computed ONCE per episode so that a restart does not reset it:
    the earlier of the episode's own bound and the operation's deadline, less the cleanup and host work that must still
    fit after it. Refuses when the operation has not enough reserve left for another episode."""
    now = time.monotonic() if now is None else now
    if op_deadline - now < episode_bound_s(kind):
        raise Refused(f"insufficient reserve: {op_deadline - now:.0f} s left before the operation deadline, one {kind} episode needs {episode_bound_s(kind)} s")
    return min(op_deadline, now + episode_bound_s(kind)) - A0_BOUNDS["cleanup_s"] - A0_BOUNDS["host_post_s"]


def gpu_cap_h(a):
    """The one authoritative GPU cap of the record: `gpu_h_cap` in the paid stage (a second field that differs is refused),
    `gpu_h` in M6-R2 (unchanged)."""
    if not STAGES[STAGE]["paid"]:
        return float(a.get("gpu_h", 0))
    if "gpu_h" in a and a["gpu_h"] != a.get("gpu_h_cap"):
        raise Refused(f"the authorization carries two different GPU caps (gpu_h {a['gpu_h']} and gpu_h_cap {a.get('gpu_h_cap')}); only gpu_h_cap is read")
    return float(a.get("gpu_h_cap", 0))


def authorization(auth=None):
    auth = AUTH if auth is None else auth
    if not auth.exists():
        raise Refused(f"no authorization record ({auth.name}); nothing is started")
    a = json.loads(auth.read_text())
    need = {"stage": STAGE, "authorized": True} if STAGES[STAGE]["paid"] else {"stage": STAGE, "api_usd": 0, "model_calls": 0}
    bad = [k for k, v in need.items() if a.get(k) != v]
    if bad or not isinstance(a.get("run"), str) or not a["run"].isidentifier() or not 0 < gpu_cap_h(a) <= GPU_H_CEILING or not isinstance(a.get("m6_gb_at_stage_start"), (int, float)):
        raise Refused(f"authorization record is not a valid {STAGE} authorization (fields {bad or ['run', 'gpu_h_cap' if STAGES[STAGE]['paid'] else 'gpu_h', 'm6_gb_at_stage_start']})")
    return a


def out_dir(run):
    return OUT / run


def ledger():
    return [json.loads(x) for x in LEDGER.read_text().splitlines()] if LEDGER.exists() else []


def _append(row):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(row) + "\n")


def _check(a, op, limit_s):
    """Every refusal that does not depend on a process. Returns (rows, storage)."""
    if op not in EXPECTED_GROWTH_GB:
        raise Refused(f"unknown operation {op!r}")
    rows = ledger()
    starts, most = len([r for r in rows if r["event"] == "reserve"]), STAGES[STAGE].get("max_starts")
    if most is not None and starts >= most:
        raise Refused(f"simulator-start ceiling: {starts} of {most} starts of this stage already used")
    if op not in CPU_OPS and R1.charged_s(rows) + limit_s > gpu_cap_h(a) * 3600:
        raise Refused(f"GPU ceiling: {R1.charged_s(rows):.0f} s charged + {limit_s} s limit exceeds {gpu_cap_h(a) * 3600:.0f} s")
    st = G.storage(EXPECTED_GROWTH_GB[op])
    if not st["problems"] and st["m6_gb"] + EXPECTED_GROWTH_GB[op] > float(a["m6_gb_at_stage_start"]) + STAGE_GROWTH_GB:
        st["problems"].append(f"stage growth: {st['m6_gb']:.2f} + {EXPECTED_GROWTH_GB[op]:.2f} GB exceeds {float(a['m6_gb_at_stage_start']):.2f} + {STAGE_GROWTH_GB} GB")
    if st["problems"]:
        raise Refused("storage guard: " + "; ".join(st["problems"]))
    why = G.busy()
    if why:
        raise Refused(why)
    return rows, st


def child_env(gpu):
    """M6-R1's allowlist plus single-threaded USD parsing: the native USD physics parser faulted intermittently while
    reading the robot asset (records 004, 005, 007, 010, 012 of M6-R2). Parsing only; the simulation is not affected."""
    return {**R1.child_env(gpu), "PXR_WORK_THREAD_LIMIT": "1"}


def _spawn_pipes(argv, env, log):
    return subprocess.Popen(argv, env=env, cwd=str(G.M6), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, start_new_session=True)


def _begin(op, params, limit_s, spawn, auth, default_spawn, deadline=None):
    if spawn is None and "PYTEST_CURRENT_TEST" in os.environ:
        raise Refused("a test may not start a real simulator")
    a = authorization(auth)
    run, gpu = a["run"], op not in CPU_OPS
    if deadline is None:
        limit_s = int(limit_s or DEFAULT_LIMIT_S.get(op, 0))
        reserve_s = limit_s
    else:                                                       # the deadline decides; a caller's limit cannot extend it
        limit_s = deadline - time.monotonic()
        if limit_s < MIN_SERVER_S:
            raise Refused(f"insufficient time before the operation deadline ({limit_s:.0f} s left, {MIN_SERVER_S} s needed)")
        reserve_s = round(limit_s + CLEANUP_S, 2)               # the server's life and the cleanup after it
    rows, st = _check(a, op, reserve_s)
    try:
        G.claim(run)
    except FileExistsError:
        raise Refused("a cloth registration already exists") from None
    rid = f"{len([r for r in rows if r['event'] == 'reserve']) + 1:03d}_{op}"
    od = out_dir(run)
    od.mkdir(parents=True, exist_ok=True)
    h = {"id": rid, "op": op, "run": run, "gpu": gpu, "limit_s": limit_s, "t0": time.time(), "result": od / f"{rid}.json", "dir": od, "real": spawn is None, "peak": 0, "proc": None, "deadline": deadline, "timer": None,
         "rec": {"id": rid, "op": op, "limit_s": limit_s, "deadline_monotonic": deadline, "reserved_s": reserve_s, "storage_before": st, "gpu_used_before_mb": R1._gpu_used() if spawn is None else None}}
    _append({"event": "reserve", "id": rid, "run": run, "gpu": gpu, "limit_s": reserve_s, "at": time.time()})
    try:
        h["log"] = open(od / f"{rid}.log", "w")
        params = {**params, "out_dir": str(od), "label": params.get("label", rid)}
        h["proc"] = (spawn or default_spawn)([str(PY), str(CHILD), run, op, str(h["result"]), json.dumps(params)], child_env(gpu), h["log"])
        G.bind(h["proc"].pid)
        if deadline is not None:                                # the watchdog: the server is killed at the deadline even while a reply is awaited
            h["timer"] = threading.Timer(max(0.0, deadline - time.monotonic()), _kill, (h,))
            h["timer"].daemon = True
            h["timer"].start()
    except BaseException:
        _end(h)
        raise
    return h


def _sample(h):
    apps = R1._gpu_apps() if h["gpu"] and h["real"] else None
    if apps and h["proc"].pid in apps:
        h["peak"] = max(h["peak"], apps[h["proc"].pid])


def _kill(h):
    h["killed_at_deadline"] = True
    try:
        os.killpg(h["proc"].pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _wait_gone():
    for _ in range(40):
        if not G.cloth_processes():
            break
        time.sleep(0.5)


def _end(h, timed_out=False):
    """Stop whatever is left, settle the ledger, verify the cleanup, release the registration, write the record."""
    proc, rec = h["proc"], h["rec"]
    if h.get("timer") is not None:
        h["timer"].cancel()
    timed_out = timed_out or bool(h.get("killed_at_deadline"))
    if proc is not None:
        for s in (proc.stdin, proc.stdout):
            try:
                if s is not None:
                    s.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=30 if not timed_out else 0.1)
        except subprocess.TimeoutExpired:
            timed_out = True
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=60)
    if h.get("deadline") is not None:                           # with a deadline the charge includes the cleanup that was reserved for it
        _wait_gone()
    wall = time.time() - h["t0"]
    _append({"event": "settle", "id": h["id"], "run": h["run"], "gpu_s": round(wall, 2) if h["gpu"] else 0.0, "at": time.time()})
    if "log" in h:
        h["log"].close()
    _wait_gone()
    left = G.cloth_processes()
    apps = R1._gpu_apps() if h["real"] else {}
    rec.update(returncode=None if proc is None else proc.returncode, timed_out=timed_out, wall_s=round(wall, 2), gpu_peak_process_mb=h["peak"] if h["gpu"] else None)
    rec["cleanup"] = {"cloth_processes_left": left, "pid_in_gpu_list_after": (proc.pid in apps) if (apps is not None and proc is not None) else None,
                      "gpu_used_after_mb": R1._gpu_used() if h["real"] else None, "registration_released": False}
    if not left:
        G.release()
        rec["cleanup"]["registration_released"] = True
    rec["storage_after"] = G.storage(0.0)
    rec["result"] = json.loads(h["result"].read_text()) if h["result"].exists() else None
    (h["dir"] / f"{h['id']}.record.json").write_text(json.dumps(rec, indent=1))
    return rec


def start(op, params, limit_s=None, spawn=None, auth=None):
    """Run one process to its end. Returns the record of the start; raises Refused before anything is started."""
    h = _begin(op, params, limit_s, spawn, auth, lambda argv, env, log: subprocess.Popen(argv, env=env, cwd=str(G.M6), stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
    timed_out = False
    try:
        while h["proc"].poll() is None:
            _sample(h)
            if time.time() - h["t0"] > h["limit_s"]:
                timed_out = True
                os.killpg(h["proc"].pid, signal.SIGKILL)
                break
            time.sleep(0.5)
    finally:
        rec = _end(h, timed_out)
    return rec


def open_server(params, limit_s=None, spawn=None, auth=None, deadline=None):
    """One interactive episode server (JSON lines on its pipes). The caller must call close_server, which settles the
    GPU time at the wall time the process lived; a server older than its limit is killed by `ask`. With `deadline` (an
    absolute time.monotonic() value) the limit is the time left to it and a watchdog kills the server at it."""
    return _begin("serve", params, limit_s, spawn, auth, _spawn_pipes, deadline)


def ask(h, msg):
    """One request, one reply. Raises RuntimeError when the server is gone or over its time limit (it is then killed)."""
    proc = h["proc"]
    if time.time() - h["t0"] > h["limit_s"] or (h.get("deadline") is not None and time.monotonic() >= h["deadline"]):
        _kill(h)
        raise RuntimeError("the episode server exceeded its time limit and was stopped")
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    _sample(h)
    if not line:
        raise RuntimeError("the episode server was stopped at its deadline" if h.get("killed_at_deadline") else "the episode server exited")
    return json.loads(line)


def close_server(h):
    return _end(h, timed_out=time.time() - h["t0"] > h["limit_s"] or bool(h.get("killed_at_deadline")))


def retained_trajectories(run=None):
    """Every full-state trajectory directory left in this stage's output (one run, or all), with its size: 'partial' when
    its writer never finished ('recording': a server killed at its deadline or a native crash; never scored, never read,
    its score attempt is an infrastructure error), 'complete' (kept on purpose by keep_full, or a post-score deletion
    that failed: read the server record), 'aborted' (a manifest only)."""
    out = []
    for t in sorted((out_dir(run) if run else OUT).glob("traj_*" if run else "*/traj_*")):
        try:
            st = json.loads((t / "manifest.json").read_text()).get("status")
        except (OSError, ValueError):
            st = None
        out.append({"dir": str(t.relative_to(OUT)), "bytes": sum(f.stat().st_size for f in t.rglob("*") if f.is_file()), "manifest_status": st,
                    "kind": {"recording": "partial", "complete": "complete", "aborted": "aborted"}.get(st, "unknown")})
    return {"directories": out, "bytes": sum(x["bytes"] for x in out), "partial_bytes": sum(x["bytes"] for x in out if x["kind"] in ("partial", "unknown"))}


def status(auth=None):
    rows = ledger()
    out = {"authorization": None, "storage": G.storage(0.0), "busy": G.busy(), "registration": G.registration(), "gpu_charged_s": round(R1.charged_s(rows), 1), "gpu_charged_h": round(R1.charged_s(rows) / 3600, 4),
           "gpu_ceiling_h": GPU_H_CEILING, "retained_trajectories": retained_trajectories()}
    try:
        a = authorization(auth)
        out["authorization"] = {"run": a["run"], "gpu_h": gpu_cap_h(a), "m6_gb_at_stage_start": a["m6_gb_at_stage_start"]}
    except Refused as e:
        out["refused"] = str(e)
    return out


def close(auth=None):
    """Archive the authorization into the run directory (after which nothing can be started) and report the end state."""
    auth = AUTH if auth is None else auth
    a = authorization(auth)
    run, rows = a["run"], ledger()
    mine = [r for r in rows if r.get("run") == run]
    summary = {"run": run, "closed_at": time.strftime("%Y-%m-%d %H:%M:%S"), "starts": len([r for r in mine if r["event"] == "reserve"]), "gpu_charged_s_this_run": round(R1.charged_s(mine), 1),
               "gpu_charged_s_stage": round(R1.charged_s(rows), 1), "gpu_charged_h_stage": round(R1.charged_s(rows) / 3600, 4), "gpu_ceiling_h": gpu_cap_h(a), "busy_after": G.busy(), "registration_after": G.registration(),
               "cloth_processes_after": G.cloth_processes(), "gpu_apps_after": R1._gpu_apps(), "gpu_used_after_mb": R1._gpu_used(), "storage_after": G.storage(0.0), "retained_trajectories": retained_trajectories(run)}
    out_dir(run).mkdir(parents=True, exist_ok=True)
    shutil.move(str(auth), str(out_dir(run) / f"{auth.stem}.archived.json"))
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
