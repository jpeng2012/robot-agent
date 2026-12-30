#!/usr/bin/env python3
"""SCALE001-M4 simulator lifecycle guard (after the M4-A1 cleanup incident, docs/scale001_m4a1_results.md section 6).

One simulator at a time: a new simulator process may start only when no SCALE001 simulator container and no SCALE001
harness client is running. Every check FAILS CLOSED: if the state cannot be determined, the answer is "not idle".
Used by the acquisition tool host (scale001_m4r1_toolhost.py) and the M4-V1 driver (scale001_m4v1_driver.py)."""
import os
import subprocess
import time

CONTAINER_PREFIX = "scale001-"
CLIENT_MARKERS = ("scale001_eval_recorder", "scale001_m4r1_scenes.py")


def _containers():
    p = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True, timeout=30)
    if p.returncode != 0:
        raise RuntimeError(f"docker ps failed: {p.stderr[-300:]}")
    return [n for n in p.stdout.split() if n.startswith(CONTAINER_PREFIX)]


def _clients():
    me = os.getpid()
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            argv = open(f"/proc/{d}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        exe = os.path.basename(argv[0].decode(errors="replace")) if argv and argv[0] else ""
        if exe.startswith("python") and any(m in a.decode(errors="replace") for a in argv[1:3] for m in CLIENT_MARKERS):
            out.append(int(d))
    return out


def busy():
    """None when idle; otherwise the reason (fail closed)."""
    try:
        c, k = _containers(), _clients()
    except Exception as e:  # noqa: BLE001
        return f"simulator state unknown ({type(e).__name__}: {e}); refusing (fail closed)"
    if c or k:
        return f"another simulator is running (containers {c}, harness clients {k}); one simulator at a time"
    return None


def ensure_removed(name, wait_s=60):
    """Remove the container and verify it is gone. True only when docker no longer lists it."""
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=120)
    t = time.time()
    while time.time() - t < wait_s:
        try:
            if name not in _containers():
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1)
    return False
