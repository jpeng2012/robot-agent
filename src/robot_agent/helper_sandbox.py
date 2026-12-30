"""Run a generated planning helper inside the F023 bubblewrap sandbox (AG001).

A helper is Python source that defines `plan(problem) -> dict`. It runs in `code_sandbox.Sandbox`, unchanged: new
namespaces with no network, no home, repository or credentials (the environment is cleared), a seccomp filter, rlimits,
a wall-clock limit per call, and a host that trusts nothing the child prints. The child's namespace still contains
F023's robot functions; here every one of them is DENIED by the host, and a helper that calls one is rejected.

The static gate (`code_sandbox.check_program` plus the `plan` signature) is defence in depth and gives the generator
precise feedback; the sandbox is the boundary. If the sandbox cannot start, nothing runs (`SandboxUnavailable`)."""

import ast
import time

from robot_agent.code_sandbox import Sandbox, SandboxError, SandboxUnavailable, check_program

MAX_SOURCE_CHARS = 20000
MAX_OUTPUT_CHARS = 20000
LIMITS = {"address_space": 512 << 20, "cpu_s": 60, "cell_timeout_s": 10.0, "max_rpcs": 4}
__all__ = ["run_helper", "static_check", "SandboxUnavailable", "LIMITS"]


def static_check(code: str) -> list[str]:
    """Reasons the source is not an acceptable helper (empty: acceptable). Supplementary to the sandbox."""
    if not isinstance(code, str) or not code.strip():
        return ["empty source"]
    if len(code) > MAX_SOURCE_CHARS:
        return [f"source longer than {MAX_SOURCE_CHARS} characters"]
    bad = check_program(code)
    if bad:
        return bad
    tree = ast.parse(code)
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "plan"]
    if len(fns) != 1 or len(fns[0].args.args) != 1 or fns[0].args.vararg or fns[0].args.kwarg:
        bad.append("the source must define exactly one top-level function `plan(problem)` with one parameter")
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id in ("observe_scene", "get_robot_state", "move_ee", "set_gripper", "done"):
            bad.append(f"line {n.lineno}: robot function {n.id} is not available to a planning helper")
    return bad


def _deny(op, args):
    raise ValueError("planning helpers have no robot or host API")


def _literal(problem) -> str:
    text = repr(problem)
    if "__" in text:
        raise ValueError("problem contains '__'")
    return text


def run_helper(code: str, problems: list[dict], limits: dict | None = None) -> list[dict]:
    """Call `plan(problem)` for each problem in ONE sandbox. Each result: {"output": <parsed dict> | None,
    "error": str | None, "wall_ms": float, "robot_api_attempts": int}. After a timeout or a sandbox death the
    remaining problems are reported as not run. Raises SandboxUnavailable when isolation cannot be set up."""
    lim = {**LIMITS, **(limits or {}), "max_cells": len(problems) + 2}
    out = []
    with Sandbox(_deny, lim) as sb:
        dead = None
        try:
            first = sb.run_cell(code)
            if first["error"]:
                dead = "the helper failed while being defined: " + first["error"][-1500:]
        except SandboxError as e:
            dead = f"sandbox: {e}"
        for p in problems:
            if dead:
                out.append({"output": None, "error": dead, "wall_ms": 0.0, "robot_api_attempts": 0})
                continue
            t0 = time.perf_counter()
            try:
                r = sb.run_cell(f"_problem = {_literal(p)}\nprint(repr(plan(_problem)))")
            except SandboxError as e:
                dead = f"sandbox: {e}"
                out.append({"output": None, "error": dead, "wall_ms": (time.perf_counter() - t0) * 1000, "robot_api_attempts": 0})
                continue
            res = {"output": None, "error": r["error"] and r["error"][-1500:], "wall_ms": (time.perf_counter() - t0) * 1000, "robot_api_attempts": len(r["rpcs"])}
            if not r["error"]:
                text = (r["stdout"].strip().splitlines() or [""])[-1]   # the last line is the return value; earlier prints are ignored
                try:
                    if len(text) > MAX_OUTPUT_CHARS:
                        raise ValueError("output too long")
                    val = ast.literal_eval(text)                    # data only: nothing the child prints is executed
                    if not isinstance(val, dict):
                        raise ValueError("plan() must return a dict")
                    res["output"] = val
                except (ValueError, SyntaxError, MemoryError, RecursionError) as e:
                    res["error"] = f"unreadable return value: {type(e).__name__}: {e}"[:300]
            out.append(res)
    return out
