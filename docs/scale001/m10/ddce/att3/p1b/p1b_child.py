"""ATT3-P1b data-only sandbox child. Runs INSIDE bubblewrap as `/usr/bin/python3 -I -S -B /sandbox/child.py`
(started by robot_agent.code_sandbox.Sandbox(child=...)); standard library only.

The same JSON-lines protocol as src/robot_agent/sandbox_child.py, with a namespace that has NO robot API: only
`math`, `get_view()` (the frozen decision view from the host) and `propose(output)` (hands the output to the host,
once). The restricted builtins are defence in depth; the boundary is bubblewrap + seccomp + rlimits + the host's
validation (p1b_interface.validate_output)."""

import builtins
import io
import json
import math
import os
import sys
import traceback

PROTO_OUT = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
PROTO_IN = sys.stdin
MAX_STDOUT = 20000
DEFENCE = os.environ.get("SANDBOX_DEFENCE", "1") == "1"


class InterfaceError(Exception):
    """The host refused a call."""


def _send(msg):
    PROTO_OUT.write(json.dumps(msg) + "\n")
    PROTO_OUT.flush()


def _rpc(op, args):
    _send({"type": "rpc", "op": op, "args": args})
    line = PROTO_IN.readline()
    if not line:
        raise SystemExit(0)
    msg = json.loads(line)
    if msg.get("type") != "rpc_result":
        raise InterfaceError("protocol error")
    if msg.get("error"):
        raise InterfaceError(msg["error"])
    return msg.get("result")


def get_view():
    """The frozen decision view (a new copy each call)."""
    return _rpc("get_view", {})


def propose(output):
    """Hand the intervention output to the host (once)."""
    return _rpc("propose", {"output": output})


SAFE_BUILTINS = ["abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "format", "frozenset",
                 "int", "isinstance", "len", "list", "map", "max", "min", "next", "print", "range", "repr", "reversed",
                 "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip", "Exception", "ValueError",
                 "TypeError", "KeyError", "IndexError", "RuntimeError", "ZeroDivisionError", "AssertionError",
                 "StopIteration", "ArithmeticError", "True", "False", "None"]


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "math" and level == 0:
        return math
    raise ImportError(f"import of {name!r} is not allowed")


def _namespace():
    if DEFENCE:
        b = {k: getattr(builtins, k) for k in SAFE_BUILTINS}
        b["__import__"] = _restricted_import
    else:  # test-only: shows that the sandbox holds without the in-process restrictions
        b = builtins
    return {"__builtins__": b, "__name__": "__program__", "math": math, "get_view": get_view, "propose": propose,
            "InterfaceError": InterfaceError}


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
