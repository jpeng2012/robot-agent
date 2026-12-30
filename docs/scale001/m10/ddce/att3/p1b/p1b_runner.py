"""ATT3-P1b: run a generated intervention on one decision view, isolated (host side; pure Python, no numpy).

Reused unchanged: `robot_agent.code_sandbox` (bubblewrap with no network, seccomp, rlimits, wall-clock kill, the AST
gate `check_program`, no inherited environment). New: the data-only child `p1b_child.py` and the gates below.

Gates, in order (a failure stops before the next; nothing is planned or dispatched):
  1. static: size, the sandbox's AST gate, a top-level `def intervene(view)`, and the PANEL-INDEPENDENT identifier
     rule (remediation R-14): no integer literal of magnitude >= 10000, no string literal with five or more
     consecutive digits, an '@', or a hexadecimal run of 16 or more characters (task seeds, task keys and digests have
     these forms; no panel is consulted, so the rule is identical for every panel and is not a membership oracle).
     Exact protected-membership auditing (`membership_problems`) runs only after the final pin (p1b_rounds);
  2. sandboxed execution: cell 1 the module, cell 2 `propose(intervene(get_view()))`; the view is served by RPC with
     its `view_id` replaced by a fresh random nonce (remediation R-08: code cannot key a lookup on a stable view id);
  3. the interface validator (`p1b_interface.validate_output`): schema, the nonce (stale proposals), envelope, limits.
     The validated output carries the host's view id again.
The truth, the simulator, the planner and every file stay outside the sandbox; the only inputs are the view and the
module source."""
import ast
import json
import re
import secrets
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
for p in (ROOT / "src", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import p1b_interface as I  # noqa: E402

CHILD = HERE / "p1b_child.py"
MAX_SOURCE = 60000
LIMITS = {"cell_timeout_s": 30.0, "max_rpcs": 8, "max_cells": 2, "cpu_s": 60, "address_space": 512 << 20}
ENTRY = "propose(intervene(get_view()))"


MAX_INT_LITERAL = 10000
IDENT_STR = re.compile(r"\d{5}|@|[0-9a-fA-F]{16}")


def static_problems(src):
    """Gate 1 (panel-independent: the same for every panel; see the module docstring)."""
    if not isinstance(src, str) or len(src) > MAX_SOURCE:
        return [f"source missing or longer than {MAX_SOURCE} characters"]
    from robot_agent import code_sandbox as CS
    bad = list(CS.check_program(src))
    if bad:
        return bad
    tree = ast.parse(src)
    if not any(isinstance(n, ast.FunctionDef) and n.name == "intervene" and len(n.args.args) == 1 for n in tree.body):
        bad.append("no top-level `def intervene(view)`")
    for n in ast.walk(tree):
        v = getattr(n, "value", None) if isinstance(n, ast.Constant) else None
        if isinstance(v, int) and not isinstance(v, bool) and abs(v) >= MAX_INT_LITERAL:
            bad.append(f"integer literal {v} is too large: identifier-like literals (magnitude >= {MAX_INT_LITERAL}) are not allowed")
        elif isinstance(v, str) and IDENT_STR.search(v):
            bad.append("a string literal with an identifier-like part (five consecutive digits, '@', or a 16-character hex run) is not allowed")
    return bad


def membership_problems(src, protected):
    """The exact protected-membership audit (strings containing, integers equal to, a protected token). Run ONLY by
    the host after the final pin (p1b_rounds.membership_audit); never during development, never shown to an agent."""
    toks = [t for t in protected if isinstance(t, str) and t]
    nums = {int(t) for t in protected if isinstance(t, int) and not isinstance(t, bool)}
    hits = 0
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Constant) and ((isinstance(n.value, str) and any(t in n.value for t in toks))
                                            or (isinstance(n.value, int) and not isinstance(n.value, bool) and n.value in nums)):
            hits += 1
    return hits


def run(src, view, limits=None, defence=True, nonce=None):
    """One isolated run. Returns a record; `output` is the validated output (with the host's view id) or None.
    `nonce`: the token served as the view id (tests); a fresh random one otherwise."""
    t0 = time.time()
    rec = {"static": static_problems(src), "stdout": "", "error": None, "raw_output": None, "interface_error": None,
           "output": None, "rpcs": 0, "seconds": None, "view_id": view["view_id"]}
    served = {**view, "view_id": nonce or secrets.token_hex(16)}
    if rec["static"]:
        rec["stage"] = "static"
        rec["seconds"] = round(time.time() - t0, 3)
        return rec
    from robot_agent import code_sandbox as CS
    box = {"out": None, "proposed": 0}

    def handler(op, args):
        if op == "get_view":
            return json.loads(json.dumps(served))
        if op == "propose":
            if box["proposed"]:
                raise ValueError("propose may be called once")
            if not isinstance(args, dict) or set(args) != {"output"}:
                raise ValueError("propose(output) takes one argument")
            box["proposed"] += 1
            try:                                                        # bounded plain JSON, or nothing (deep nesting, huge numbers)
                txt = json.dumps(args["output"], allow_nan=False)
                if len(txt) > I.LIMITS["output_bytes"]:
                    raise ValueError("output too large")
                box["out"] = json.loads(txt)
            except (RecursionError, ValueError, TypeError, OverflowError) as e:
                box["bad"] = f"output is not bounded plain JSON ({type(e).__name__})"
            return True
        raise ValueError(f"unknown operation {op!r}")
    rec["stage"] = "sandbox"
    try:
        with CS.Sandbox(handler, {**LIMITS, **(limits or {})}, defence=defence, child=CHILD) as sb:
            r1 = sb.run_cell(src)
            rec["stdout"] = r1["stdout"][-4000:]
            if r1["error"]:
                rec["error"] = r1["error"][-2000:]
            else:
                r2 = sb.run_cell(ENTRY)
                rec["stdout"] = (rec["stdout"] + r2["stdout"])[-4000:]
                rec["error"] = (r2["error"] or "")[-2000:] or None
            rec["rpcs"] = sb.rpcs
    except CS.SandboxUnavailable as e:                                  # the host could not run any code: not the artifact's doing (Codex D3)
        rec["error"] = f"sandbox unavailable: {e}"[:2000]
        rec["host_failure"] = True
    except CS.SandboxError as e:
        rec["error"] = f"sandbox: {e}"[:2000]
    except Exception as e:  # noqa: BLE001  (an artifact must never crash the host)
        rec["error"] = f"host refused the run: {type(e).__name__}"[:2000]
        rec["host_failure"] = True
    if box.get("bad"):
        rec["error"] = rec["error"] or box["bad"]
    rec["raw_output"] = box["out"]
    if rec["error"] is None and box["proposed"]:
        rec["stage"] = "interface"
        try:
            rec["output"] = {**I.validate_output(served, box["out"]), "view_id": view["view_id"]}
            rec["stage"] = "valid"
        except I.InterfaceError as e:
            rec["interface_error"] = str(e)[:1000]
    elif rec["error"] is None:
        rec["error"] = "intervene returned without propose (no output)"
    rec["seconds"] = round(time.time() - t0, 3)
    return rec
