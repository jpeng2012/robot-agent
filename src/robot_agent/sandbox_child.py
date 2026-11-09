"""Persistent per-episode Python REPL that runs INSIDE the bubblewrap sandbox (F023).

Executed as `/usr/bin/python3 -I -S -B /sandbox/child.py` by code_sandbox.py; stdlib only, never imports robot_agent.
Protocol: JSON lines. Host -> child on stdin: {"type": "exec", "code": str} or {"type": "rpc_result", ...}.
Child -> host on the original stdout: {"type": "rpc", "op", "args"} and {"type": "cell_done", "stdout", "error"}.
fd 1 is re-pointed at stderr so nothing the program does can write raw bytes onto the protocol channel by accident.

The restricted builtins below are defence in depth only. The security boundary is bubblewrap + seccomp + rlimits +
the host's validation of every RPC; nothing here is trusted by the host.
"""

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


class RobotAPIError(Exception):
    """The host rejected an API call (malformed arguments, call budget, program already done)."""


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
        raise RobotAPIError("protocol error")
    if msg.get("error"):
        raise RobotAPIError(msg["error"])
    return msg.get("result")


def observe_scene():
    """Objects (cube positions, half sizes, yaw, region), regions, table height, limits, robot state, seq."""
    return _rpc("observe_scene", {})


def get_robot_state():
    """End-effector position/yaw, gripper ('open'|'closed'), holding, seq, remaining budget."""
    return _rpc("get_robot_state", {})


def move_ee(position, yaw=None, duration=None, seq=None):
    """Move the end effector to `position` [x, y, z] (agent frame, m) with optional yaw (rad about +z) and duration (s).
    `seq` must be the value from the latest observation or motion result. Returns a MotionResult dict."""
    return _rpc("move_ee", {"position": position, "yaw": yaw, "duration": duration, "seq": seq})


def set_gripper(command, seq=None):
    """command: 'open' | 'close'. Returns a MotionResult dict (holding reports what is grasped)."""
    return _rpc("set_gripper", {"command": command, "seq": seq})


def done(note=""):
    """Declare the program finished. This is a claim only; success is checked independently."""
    return _rpc("done", {"note": note})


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
    else:  # test-only: show that the sandbox holds without the in-process restrictions
        b = builtins
    return {"__builtins__": b, "__name__": "__program__", "math": math, "observe_scene": observe_scene,
            "get_robot_state": get_robot_state, "move_ee": move_ee, "set_gripper": set_gripper, "done": done,
            "RobotAPIError": RobotAPIError}


def _format_error():
    etype, exc, tb = sys.exc_info()
    frames = [f for f in traceback.extract_tb(tb) if f.filename == "<program>"]
    lines = ["Traceback (most recent call last):\n"] + traceback.format_list(frames) + \
        traceback.format_exception_only(etype, exc)
    return "".join(lines)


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
