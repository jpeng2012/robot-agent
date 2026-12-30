"""SCALE001-M3-P2-S0 capability child = scale001_m3_cap_child.py (sha256 318d976689efb8c1..., UNCHANGED, copied
verbatim below) + ONE restricted host RPC, `score_object_identity(regions, description)`, carried over the existing
code_sandbox JSON-line RPC channel ({"type": "rpc"} -> {"type": "rpc_result"}; host-side RPC budget, 64 KiB line
limit, fail-closed). No image, file or model crosses the boundary: only integer regions of the current observation and
a short description go out, and scores come back (semantic_identity.IdentityService)."""
"""SCALE001-M3 capability child: runs INSIDE the bubblewrap sandbox (robot_agent.code_sandbox: new namespaces without
network, seccomp, read-only filesystem, rlimits, host-side wall-clock timeout). Same JSON-line protocol as F023's
sandbox_child.py so the host's Sandbox class drives it unchanged:

  host -> child  {"type": "exec", "code": str}
  child -> host  {"type": "cell_done", "stdout": str, "error": str | None}

Started as `<python> -I -S -B /sandbox/child.py`. What is mounted (read-only) is all the child can see:
  /sandbox/site   numpy, scipy, cv2 (opencv-python-headless), PIL only
  /sandbox/lib    scale001_m3_kin.py and robot.urdf (general-purpose kinematics)
  /cap            the candidate source (candidate.py)
  /obs            observation files written by the host for this episode
  /evidence       acquisition-side evidence (only in the coding agent's analysis session)

The import gate below is defence in depth (it limits what code that the CANDIDATE executes may import directly);
the boundary is the sandbox."""
import builtins
import io
import json
import os
import sys
import time
import traceback

PROTO_OUT = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
PROTO_IN = sys.stdin
MAX_STDOUT = 48000                  # M3-B fix: a decision line with a 50 x 14 chunk at full precision is about 15k characters (host line limit 64 KiB)
sys.path[:0] = ["/sandbox/site", "/sandbox/lib"]
ALLOWED = {"numpy", "scipy", "cv2", "PIL", "math", "cmath", "json", "time", "collections", "itertools", "functools", "dataclasses", "typing", "heapq", "bisect",
           "random", "statistics", "copy", "enum", "re", "abc", "operator", "numbers", "warnings", "scale001_m3_kin"}
_real_import = builtins.__import__


def _trusted(g):
    """M4-R0 security fix: the CALLING frame's globals decide (not the caller-supplied `globals` argument), and only a
    module that is really imported (its globals ARE sys.modules[__name__].__dict__) is trusted. Every exec'd namespace
    (cells, candidates, providers loaded by any runner under any __name__) and a forged __name__ is restricted to
    ALLOWED; relative imports from them are refused."""
    m = sys.modules.get(g.get("__name__"))
    return m is not None and getattr(m, "__dict__", None) is g


def _gated_import(name, globals=None, locals=None, fromlist=(), level=0):
    if not _trusted(sys._getframe(1).f_globals) and (level != 0 or name.split(".")[0] not in ALLOWED):
        raise ImportError(f"import of {name!r} is not allowed in a capability (allowed: {sorted(ALLOWED)})")
    return _real_import(name, globals, locals, fromlist, level)


builtins.__import__ = _gated_import
try:
    import cv2  # noqa: E402
    cv2.setNumThreads(0)
except Exception:  # noqa: BLE001
    pass

NS = {"__name__": "__cell__", "__builtins__": builtins}


def _np():
    import numpy as np
    return np


def load_npz(path):
    """npz written by the host -> nested dict (keys 'a/b/c' become nested); 0-d string arrays become str."""
    np = _np()
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            v = z[k]
            if v.dtype.kind == "U" and v.ndim == 0:
                v = str(v)
            d = out
            parts = k.split("/")
            for p in parts[:-1]:
                d = d.setdefault(p, {})
            d[parts[-1]] = v
    return out


def _listify(frames):
    """history['frames'] is stored as frames/<i>/...; turn it into a list ordered by index."""
    if isinstance(frames, dict):
        return [frames[k] for k in sorted(frames, key=lambda s: int(s))]
    return frames


def cap_load(path="/cap/candidate.py"):
    src = open(path).read()
    g = {"__name__": "__candidate__", "__builtins__": builtins}
    exec(compile(src, "candidate.py", "exec"), g)
    cls = g.get("RecoveryCapability")
    if cls is None:
        raise RuntimeError("the candidate defines no class RecoveryCapability")
    NS["__cap__"] = cls()
    return "loaded"


def _decision(d):
    np = _np()
    if not isinstance(d, dict):
        return {"status": "invalid", "evidence": f"step() returned {type(d).__name__}, not a dict", "actions": None}
    a = d.get("actions")
    if a is not None:
        try:
            a = np.asarray(a, dtype=np.float64)
            a = a.reshape(1, -1) if a.ndim == 1 else a
            a = a.tolist()
        except Exception as e:  # noqa: BLE001
            return {"status": "invalid", "evidence": f"actions not numeric: {e}", "actions": None}
    return {"status": str(d.get("status")), "evidence": str(d.get("evidence", ""))[:600], "actions": a}


def cap_reset(instruction, history_path):
    h = load_npz(history_path)
    h["frames"] = _listify(h.get("frames", {}))
    t = time.perf_counter()
    NS["__cap__"].reset(instruction, h)
    return {"compute_s": round(time.perf_counter() - t, 4)}


def cap_step(obs_path, remaining_budget):
    o = load_npz(obs_path)
    t = time.perf_counter()
    d = NS["__cap__"].step(o, int(remaining_budget))
    return {**_decision(d), "compute_s": round(time.perf_counter() - t, 4)}


NS.update(cap_load=cap_load, cap_reset=cap_reset, cap_step=cap_step, load_npz=load_npz)


def run(code):
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    err = None
    try:
        exec(compile(code, "<cell>", "exec"), NS)
    except BaseException:  # noqa: BLE001
        err = traceback.format_exc(limit=6)[-3000:]
    finally:
        sys.stdout = old
    out = buf.getvalue()
    if len(out) > MAX_STDOUT:
        out = "...[truncated]\n" + out[-MAX_STDOUT:]
    return out, err


class IdentityAPIError(Exception):
    """The host rejected the identity request (invalid regions, unsupported operation, per-observation call limit)."""


def _rpc(op, args):
    PROTO_OUT.write(json.dumps({"type": "rpc", "op": op, "args": args}) + "\n")
    PROTO_OUT.flush()
    line = PROTO_IN.readline()
    if not line:
        raise SystemExit(0)
    msg = json.loads(line)
    if msg.get("type") != "rpc_result":
        raise IdentityAPIError("protocol error")
    if msg.get("error"):
        raise IdentityAPIError(msg["error"])
    return msg.get("result")


def score_object_identity(regions, description):
    """Raw (uncalibrated) semantic-identity scores of up to 4 integer regions [x0, y0, x1, y1] of the CURRENT image."""
    return _rpc("score_object_identity", {"regions": [[int(v) for v in r] for r in regions], "description": str(description)})


NS.update(score_object_identity=score_object_identity)


for line in PROTO_IN:
    try:
        msg = json.loads(line)
    except ValueError:
        break
    if msg.get("type") != "exec":
        break
    out, err = run(msg.get("code", ""))
    PROTO_OUT.write(json.dumps({"type": "cell_done", "stdout": out, "error": err}) + "\n")
