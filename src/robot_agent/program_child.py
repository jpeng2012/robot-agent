"""Interpreter for generated planning programs and the coding agent's experiments; runs INSIDE the bubblewrap sandbox
(AG001). Started by code_sandbox.Sandbox(child=...) as `/usr/bin/python3 -I -S -B /sandbox/child.py`; standard library
only; never imports robot_agent. Same JSON-lines protocol as sandbox_child.py.

Ordinary Python is allowed here (classes, comprehensions, a short list of computational standard-library modules):
the security boundary is the sandbox (namespaces without network or host files, seccomp, rlimits, a cleared
environment) and the host's handling of every request, not this file. The import list and the removed builtins are
defence in depth.

The only door out is `sim`, whose methods ask the host; the host decides whether a simulator is attached at all (it is
during development, and is not when a frozen program is being scored)."""

import builtins
import io
import json
import os
import sys
import traceback

PROTO_OUT = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
PROTO_IN = sys.stdin
MAX_STDOUT = 12000
ALLOWED_IMPORTS = ("math", "random", "itertools", "collections", "heapq", "functools", "bisect", "copy", "dataclasses", "statistics", "json", "typing", "enum", "operator", "time", "abc")


class SimError(Exception):
    """The host rejected a simulator request (unknown command, no simulator attached, a limit reached)."""


def _send(msg):
    PROTO_OUT.write(json.dumps(msg) + "\n")
    PROTO_OUT.flush()


def _rpc(args):
    _send({"type": "rpc", "op": "sim", "args": args})
    line = PROTO_IN.readline()
    if not line:
        raise SystemExit(0)
    msg = json.loads(line)
    if msg.get("error"):
        raise SimError(msg["error"])
    r = msg.get("result")
    if isinstance(r, dict) and r.get("error"):
        raise SimError(r["error"])
    return r


class _Sim:
    """Black-box simulator client. See the task description for what each call returns."""

    def scenarios(self):
        return _rpc({"cmd": "scenarios"})

    def reset(self, scenario):
        return _rpc({"cmd": "reset", "scenario": scenario})

    def observe(self):
        return _rpc({"cmd": "observe"})

    def check_skill(self, object, target):
        return _rpc({"cmd": "check_skill", "object": object, "target": target})

    def execute_skill(self, object, target):
        return _rpc({"cmd": "execute_skill", "object": object, "target": target})

    def feedback(self):
        return _rpc({"cmd": "feedback"})


_real_import = builtins.__import__


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.split(".")[0] in ALLOWED_IMPORTS:
        return _real_import(name, globals, locals, fromlist, level)
    raise ImportError(f"import of {name!r} is not available here; allowed: {', '.join(ALLOWED_IMPORTS)}")


def _namespace():
    b = dict(vars(builtins))
    for k in ("open", "input", "breakpoint", "exit", "quit", "help", "compile", "eval", "exec", "memoryview"):
        b.pop(k, None)
    b["__import__"] = _import
    return {"__builtins__": b, "__name__": "__program__", "sim": _Sim(), "SimError": SimError}


def _format_error():
    etype, exc, tb = sys.exc_info()
    frames = [f for f in traceback.extract_tb(tb) if f.filename == "<program>"]
    return "".join(["Traceback (most recent call last):\n"] + traceback.format_list(frames) + traceback.format_exception_only(etype, exc))


def main():
    ns = _namespace()
    for line in PROTO_IN:
        msg = json.loads(line)
        if msg.get("type") != "exec":
            continue
        buf = io.StringIO()
        sys.stdout = buf
        err = None
        try:
            exec(compile(msg["code"], "<program>", "exec"), ns)
        except SystemExit:
            err = "SystemExit is not allowed"
        except BaseException:
            err = _format_error()
        finally:
            sys.stdout = sys.__stderr__
        out = buf.getvalue()
        if len(out) > MAX_STDOUT:
            out = out[:MAX_STDOUT // 2] + f"\n...[{len(out) - MAX_STDOUT} chars truncated]...\n" + out[-MAX_STDOUT // 2:]
        _send({"type": "cell_done", "stdout": out, "error": err})


if __name__ == "__main__":
    main()
