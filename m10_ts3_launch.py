#!/usr/bin/env python3
"""SCALE001-M10 turn_switch S3 attempt 3 (turn 93): launch adapter (TRUSTED SIDE). The frozen driver's run_process
(scale001_m4rc_v1_driver, frozen with the scale001_m4rc_* set) and the hash-pinned lifecycle guard (scale001_m4_simguard,
sha d61d58e8...) are NOT edited; this narrowly scoped S3 copy of run_process carries the corrections the attempt-3 audits
demonstrated (Codex and Neon, 40de819), and nothing else:

1. Atomic launch claim: the label's output folder is created with os.mkdir BEFORE the process boundary (the frozen driver checks
   os.path.exists and lets the launcher create it, so two concurrent calls could both launch one label).
2. GPU accounting: the process timeout leaves TEARDOWN_RESERVE_S inside the cap (the caller passes min(5400, cap - used - reserve)
   and admits a launch only if used + worst + reserve <= cap); the ledger entry is written in an inner finally, so elapsed time is
   charged even when cleanup raises (the frozen driver charges after cleanup in the same finally).
3. Lifecycle: the S1/S2/S3 harness clients are added to the guard's client markers in this process (the frozen markers name only
   scale001_eval_recorder and the M4 scene client, so m10_ts*_client.py processes were invisible to busy() and to the post-launch
   client check); cleanup checks both container removal and remaining clients.
4. Never sys.exit: a refusal, a cleanup failure or a cleanup exception is RETURNED, so the S3 run record always gets the step.

Turn 94 (Codex re-audit of e4e7bcf):
5. Elapsed time is measured with time.monotonic() (the GPU charge and the client wait), so a system-clock adjustment can never
   produce a negative or inflated charge; wall-clock timestamps are kept apart, for provenance and for the recorder's deadline
   (the child process compares M1B2_DEADLINE with its own wall clock). The frozen guard's ensure_removed keeps its own bounded
   waits (not edited).
6. Attempt context: run_process is supported ONLY inside the claimed attempt. The caller passes the attempt claim it created
   (claim()); the adapter refuses unless that file names this process, and holds an exclusive non-blocking flock on it for the
   whole launch, so two launches (same or different labels, threads or processes) can never overlap. A direct call without the
   claim is refused before anything starts.
7. on_start(info) is called right after the process exists, so the caller's run record distinguishes "intent" from "started".

The launcher argv, environment, plan, configuration and container name are those of the frozen driver, read from the configured
driver module V (m10_ts3.configure), so the effective configuration is unchanged."""
import fcntl
import json
import os
import signal
import subprocess
import time

import scale001_m4_simguard as SG
import scale001_m4r1_driver as DRV

S3_CLIENT_MARKERS = ("m10_ts3_client.py", "m10_ts2_client.py", "m10_ts_client.py")
SG.CLIENT_MARKERS = tuple(dict.fromkeys(SG.CLIENT_MARKERS + S3_CLIENT_MARKERS))   # in this process only; the pinned file is unchanged

# Teardown after the process timeout, each step bounded by its own timeout (operational bound, not a hard guarantee: it assumes
# the OS and the docker CLI honour SIGTERM / SIGKILL and the CLI timeouts; GPU release inside dockerd is not observed):
#   p.wait after SIGTERM 60 s, then SIGKILL | docker rm -f 120 s (subprocess timeout) | removal check loop 60 s + one docker ps 30 s
#   + 1 s | client wait loop 60 s + 1 s  =>  332 s; reserved with margin:
TEARDOWN_RESERVE_S = 360
CONTAINER = "scale001-m4r1-{}"
DRIVER_CLIENT_TIMEOUT_S = 5400                                 # scale001_m4rc_v1_driver.CLIENT_TIMEOUT_S (the launch timeout before the cap)


def claim(path):
    """Atomic run-once claim (O_CREAT | O_EXCL). True if this call created it; never removed (kept after crashes)."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps({"pid": os.getpid(), "t": time.time()}) + "\n")
    return True


def _attempt_lock(claim_path):
    """The exclusive launch lock of the claimed attempt: an open descriptor holding flock on the claim file, or the refusal."""
    try:
        owner = json.loads(open(claim_path).read()).get("pid") if claim_path is not None else None
    except (OSError, ValueError, AttributeError):
        owner = None
    if owner is None or owner != os.getpid():
        return "launch adapter called outside the claimed attempt (no attempt claim created by this process); unsupported"
    fd = os.open(claim_path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return "another launch of this attempt is in progress (launch lock held)"
    return fd


def run_process(V, label, plan, timeout_s, kind, claim=None, on_start=None):
    """One launch inside the claimed attempt (claim: the attempt claim file this process created). Returns {"refused": why}
    before any process, or {"wall_s", "rc", "cleanup", "timeout_s", "t_start_wall", "t_end_wall"}; the GPU ledger entry is
    written whenever the label claim was taken, whatever happens after it. wall_s is monotonic elapsed time."""
    lock = _attempt_lock(claim)
    if isinstance(lock, str):
        return {"refused": lock}
    try:
        return _run_locked(V, label, plan, timeout_s, kind, on_start)
    finally:
        os.close(lock)                                             # releases the flock


def _run_locked(V, label, plan, timeout_s, kind, on_start):
    why = SG.busy() or V._disk_refusal()
    if why:
        return {"refused": why}
    o = f"{V.OUT}/{label}"
    try:
        os.mkdir(o)                                                # the atomic label claim
    except FileExistsError:
        return {"refused": f"{o} exists; labels are never reused"}
    t0, m0 = time.time(), time.monotonic()                         # wall clock: provenance and the child's deadline; monotonic: durations
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, **V.ENV_EXTRA, "MANIFEST": V.INSTR,
           "M1B2_DEADLINE": str(t0 + timeout_s - V.EP_WORST_S),
           "M1B2_DISK_FLOOR_BYTES": str(int(20e9)), "M1B2_MEM_FLOOR_KB": str(4 * 1024 * 1024), "M1B2_INTEGRITY": "0", "M1B2B_PLAN": json.dumps(plan),
           "M3_CFG": json.dumps({**V.CFG, "priv_dir": f"{o}/privileged", "rt_dir": f"{o}/rt", "cap_work_dir": f"{o}/cap", "capability_source": V.V3})}
    rc, cleanup, p, wall = None, {}, None, None
    try:
        try:
            p = subprocess.Popen([V.LAUNCHER, label, V.TASK, str(plan[0]["env_seed"]), str(len(plan))], env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, start_new_session=True)
            if on_start is not None:
                on_start({"pid": p.pid, "t_start_wall": t0})
            p.communicate(timeout=timeout_s)
            rc = p.returncode
        except BaseException as e:  # noqa: BLE001
            rc = "timeout" if isinstance(e, subprocess.TimeoutExpired) else type(e).__name__
            if p is not None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                    p.wait(timeout=60)
                except Exception:  # noqa: BLE001
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except OSError:
                        pass
            if not isinstance(e, Exception):
                raise
    finally:
        try:
            cleanup["container_removed"] = SG.ensure_removed(CONTAINER.format(label))
            t = time.monotonic()
            while SG._clients() and time.monotonic() - t < 60:
                time.sleep(1)
            cleanup["clients_left"] = SG._clients()
        except BaseException as e:  # noqa: BLE001
            cleanup["error"] = f"{type(e).__name__}: {e}"[:300]
            if not isinstance(e, Exception):
                raise
        finally:
            wall = round(time.monotonic() - m0, 1)                # never negative, whatever the system clock does
            DRV.ledger_add(label, wall, kind)                     # charged in every case, including a cleanup exception
    return {"wall_s": wall, "rc": rc, "cleanup": cleanup, "timeout_s": timeout_s, "t_start_wall": t0, "t_end_wall": time.time()}
