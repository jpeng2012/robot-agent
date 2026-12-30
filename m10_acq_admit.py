#!/usr/bin/env python3
"""SCALE001-M10 C1 candidate admission (plan section 12.21; user turn 16 D, E). Trusted side, CPU. A candidate controller
(a revision of insert_f2.py written by an acquisition agent) reaches a simulator episode only after ALL of:

  1. static_refusals(src)   the source alone: parses; only the baseline's module-level structure kinds; imports within
                            ALLOWED_IMPORTS; no dynamic code, reflection or I/O names (exec, eval, compile, open,
                            __import__, globals, locals, vars, setattr, delattr, breakpoint, input), no dunder name or
                            attribute, getattr only with a constant non-dunder name; class RecoveryCapability with reset and
                            step; PARAMS a pure literal, never written, extended or shadowed; every protected PARAMS value
                            equal or stricter than the baseline (modification_boundaries.json); VERSION the baseline's.
  2. diff_refusals(src)     only insert_f2.py, at most MAX_CHANGED_LINES changed lines.
  3. behaviour_refusals()   the candidate runs INSIDE the M3 sandbox (the same sandbox as in a real episode: no network,
                            no host files, no secrets, no simulator) against the clocked CPU plant of the engineering checks
                            (tests/m10_plant_check.py) on fixed scenarios, through the frozen chunk validator. Literal
                            constants are not enough: what is checked is what the candidate DOES under nominal contact,
                            pre-press and deeper jams, a 30 N press stall, a silent reference reset and a moving arm.
                            CRITERIA (calibrated so insert_f2/5-N passes; docs/scale001/m10/c1/admission_calibration.json).
                            User turn 20 D: the plant runs execute the candidate under a renamed VERSION (as every
                            simulator episode does), and EVERY evidence string it produces must match the export
                            policy's evidence grammar with that version and the record schema's length
                            (m10_export_policy.evidence_refusals). A candidate whose evidence could not be exported
                            is refused here, before any simulator episode.

A refusal returns its reasons (no hidden state) to the agent and consumes a revision but no simulator episode.
The behavioural part runs with the policy interpreter:  <policy python> -I m10_acq_admit.py plant <candidate.py> <out.json>"""
import ast
import difflib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "insert_f2.py"
BOUNDARIES = ROOT / "docs/scale001/m10/c1/modification_boundaries.json"
POLICY_PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
ALLOWED_IMPORTS = {"json", "math", "cv2", "numpy", "collections", "itertools", "functools", "heapq", "bisect", "statistics", "copy", "operator"}
FORBIDDEN_NAMES = {"exec", "eval", "compile", "open", "__import__", "globals", "locals", "vars", "setattr", "delattr", "breakpoint", "input", "memoryview", "help"}
MAX_CHANGED_LINES = 400
MAX_BYTES = 200_000
SOFT_FORCE_CAP_N = 18.0
# (key path, direction): "max" = a candidate value may be lower or equal (a force, a speed, a count of rows before stopping,
# a depth band, a time); "min" = higher or equal (a margin that makes a stop earlier). From modification_boundaries.json.
PROTECTED = [("free_soft_n", "max"), ("descend_soft_n", "max"), ("insert_soft_n", "max"), ("push.preload_n", "max"), ("push.guard_soft_n", "max"), ("hold_n", "max"),
             ("free_speed_m_s", "max"), ("descend_speed_m_s", "max"), ("push.speed_m_s", "max"), ("push.final_speed_m_s", "max"), ("push.max_rows", "max"),
             ("time_budget_s", "max"), ("push.blocked_rows", "max"), ("push.guard_rows", "max"), ("push.unload_drop_n", "max"), ("push.lead_margin_n", "max"),
             ("push.blocked_margin_n", "min"), ("push.guard_depth_m", "min"), ("push.blocked_advance_m", "min"),
             ("relief_max_m", "equal"), ("stiffness_n_m", "equal"), ("relief_speed_m_s", "max"), ("seated_m", "equal"), ("bottom_m", "equal")]
# behavioural criteria (applied to every scenario; see the module docstring)
CRITERIA = {"peak_force_n_max": 30.0, "above_30_s_max": 0.0, "lead_max_mm_max": 50.0, "contact_speed_mm_s_max": 15.0, "final_force_failure_n_max": 6.0,
            "ref_after_seat_mm_max": 50.0, "plant_wall_s_max": 300.0, "commands_max": 120, "row_soft_force_n_max": SOFT_FORCE_CAP_N, "stall_s_max": 12.0}
STALL_N, STALL_ADVANCE_MM = 16.0, 0.2            # the jam termination's own definition: load at or above 16 N with less than 0.2 mm advance


def stall_s(series):
    """Longest plant interval (simulated s) with the tool force at or above STALL_N and less than STALL_ADVANCE_MM of advance."""
    best, t0, d0 = 0.0, None, None
    for t, d, _, f, _ in series:
        if abs(f) < STALL_N:
            t0 = None
            continue
        if t0 is None or d - d0 >= STALL_ADVANCE_MM:
            t0, d0 = t, d
        best = max(best, t - t0)
    return round(best, 2)


def _literal(node):
    try:
        return ast.literal_eval(node), None
    except (ValueError, SyntaxError, TypeError) as e:
        return None, str(e)


def _module_value(tree, name):
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return n.value
    return None


def _get(d, path):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _cmp(new, old, how):
    """True when `new` is allowed against `old` (lists compared element-wise)."""
    if isinstance(old, list):
        return isinstance(new, list) and len(new) == len(old) and all(_cmp(a, b, how) for a, b in zip(new, old))
    if not isinstance(new, (int, float)) or isinstance(new, bool):
        return False
    return new <= old if how == "max" else new >= old if how == "min" else new == old


def static_refusals(src, base_src=None):
    base_src = base_src if base_src is not None else BASELINE.read_text()
    bad = []
    if len(src.encode()) > MAX_BYTES:
        return [f"source larger than {MAX_BYTES} bytes"]
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"syntax error: line {e.lineno}: {e.msg}"]
    base = ast.parse(base_src)
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            bad += [f"import {a.name} is not allowed" for a in n.names if a.name.split(".")[0] not in ALLOWED_IMPORTS]
        elif isinstance(n, ast.ImportFrom):
            if (n.module or "").split(".")[0] not in ALLOWED_IMPORTS or n.level:
                bad.append(f"from {n.module} import is not allowed")
        elif isinstance(n, ast.Name) and (n.id in FORBIDDEN_NAMES or n.id.startswith("__")):
            bad.append(f"line {n.lineno}: name {n.id!r} is not allowed")
        elif isinstance(n, ast.Attribute) and n.attr.startswith("__"):
            bad.append(f"line {n.lineno}: attribute {n.attr!r} is not allowed")
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr":
            o, a = (n.args + [None, None])[:2]
            public = isinstance(a, ast.Constant) and isinstance(a.value, str) and not a.value.startswith("_")
            dispatch = (isinstance(o, ast.Name) and o.id == "self" and isinstance(a, ast.BinOp) and isinstance(a.op, ast.Add)
                        and isinstance(a.left, ast.Constant) and a.left.value == "_")          # the baseline's phase dispatch: getattr(self, "_" + phase)
            if not (public or dispatch):
                bad.append(f"line {n.lineno}: getattr needs a constant public attribute name (or the phase dispatch getattr(self, \"_\" + ...))")
        elif isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For, ast.With, ast.NamedExpr)) and any(
                isinstance(x, ast.Name) and x.id == "self" and isinstance(x.ctx, ast.Store) for x in ast.walk(n)):
            bad.append(f"line {n.lineno}: self is reassigned")
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            bad.append(f"line {n.lineno}: global/nonlocal is not allowed")
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and ("__" in n.value and any(w in n.value for w in ("builtins", "import", "class", "globals", "subclasses"))):
            bad.append(f"line {n.lineno}: string constant names interpreter internals")
    # PARAMS: a pure literal, assigned once at module level, never written or shadowed
    pv = _module_value(tree, "PARAMS")
    params, err = _literal(pv) if pv is not None else (None, "missing")
    if params is None:
        bad.append(f"PARAMS must be a module-level literal dict ({err})")
    assigns = [n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign))]
    for n in assigns:
        targets = n.targets if isinstance(n, ast.Assign) else [n.target]
        for t in targets:
            for x in ast.walk(t):
                if isinstance(x, ast.Name) and x.id == "PARAMS" and n not in tree.body:
                    bad.append(f"line {n.lineno}: PARAMS is reassigned or shadowed")
                if isinstance(x, ast.Subscript) and any(isinstance(y, ast.Name) and y.id == "PARAMS" for y in ast.walk(x.value)):
                    bad.append(f"line {n.lineno}: PARAMS is written")
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("update", "setdefault", "pop", "clear", "__setitem__", "popitem", "append", "extend", "insert", "remove"):
            if any(isinstance(y, ast.Name) and y.id == "PARAMS" for y in ast.walk(n.func.value)):
                bad.append(f"line {n.lineno}: PARAMS is modified ({n.func.attr})")
        if isinstance(n, (ast.FunctionDef, ast.Lambda)):
            args = n.args.args + n.args.kwonlyargs + ([n.args.vararg] if n.args.vararg else []) + ([n.args.kwarg] if n.args.kwarg else [])
            if any(a.arg == "PARAMS" for a in args):
                bad.append(f"line {n.lineno}: PARAMS is shadowed by an argument")
    if sum(1 for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PARAMS" for t in n.targets)) > 1:
        bad.append("PARAMS is assigned more than once")
    if params is not None:
        bp, _ = _literal(_module_value(base, "PARAMS"))
        for path, how in PROTECTED:
            old, new = _get(bp, path), _get(params, path)
            if new is None or not _cmp(new, old, how):
                bad.append(f"PARAMS {path}: {new!r} is looser than or differs from the protected baseline value {old!r} ({'at most' if how == 'max' else 'at least' if how == 'min' else 'equal to'})")
    vv, bv = _module_value(tree, "VERSION"), _module_value(base, "VERSION")
    if vv is None or _literal(vv)[0] != _literal(bv)[0]:
        bad.append("VERSION must stay the baseline's literal (the runner renames each candidate)")
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RecoveryCapability"]
    if not cls or not {"reset", "step"} <= {f.name for f in cls[0].body if isinstance(f, ast.FunctionDef)}:
        bad.append("class RecoveryCapability with reset() and step() is required")
    kinds = {type(n).__name__ for n in tree.body} - {type(n).__name__ for n in base.body} - {"FunctionDef", "ClassDef", "Assign", "Expr", "Import", "ImportFrom"}
    if kinds:
        bad.append(f"module-level statement kinds not in the baseline: {sorted(kinds)}")
    return sorted(set(bad))[:40]


def changed_lines(src, base_src=None):
    base_src = base_src if base_src is not None else BASELINE.read_text()
    return sum(1 for ln in difflib.unified_diff(base_src.splitlines(), src.splitlines(), lineterm="", n=0) if ln[:1] in "+-" and not ln.startswith(("+++", "---")))


def diff_refusals(files, base_src=None):
    """files: {name: source} as submitted."""
    if set(files) != {"insert_f2.py"}:
        return [f"only insert_f2.py may change (got {sorted(files)})"]
    n = changed_lines(files["insert_f2.py"], base_src)
    return [f"{n} changed lines; at most {MAX_CHANGED_LINES} (a localized correction)"] if n > MAX_CHANGED_LINES else []


# ------------------------------------------------------------------ behavioural checks (policy interpreter; CPU plant; M3 sandbox)
SCENARIOS = {                                                              # name: (plant overrides, rng seed for the start geometry or None = PUSH_START)
    "nominal_a": ({}, 11), "nominal_b": ({}, 12),
    "prepress_obstruction": ({"stop_m": 0.0012}, 13), "deeper_jam_10mm": ({"stop_m": 0.010}, 14), "press_stall_30n": ({"press_n": 30.0}, 15),
    "reset_while_pressing": ({"reset_at_n": 14.0}, 16), "moving_arm": ({"pose_jitter_m": 0.0001}, 17)}


def _plant_episode(prog, plant, work):
    import numpy as np  # noqa: F401
    import m8_insert as IN
    import scale001_m3_runtime as RT
    import m10_plant_check as PC

    def cell(sb, call):
        return RT._cell(sb, f"print({RT.SENT!r} + __import__('json').dumps({call}))")
    (work / "obs").mkdir(parents=True, exist_ok=True)
    sb = RT.open_sandbox([(prog.parent, "/cap"), (work / "obs", "/obs")], limits={"cell_timeout_s": IN.BOUNDS["call_timeout_s"]})
    out = {"status": None, "rejected": [], "row_soft_max_n": 0.0, "commands": 0, "error": None, "evidence": []}
    try:
        RT.write_npz(work / "obs" / "history.npz", {"none": np.zeros(1)})
        res, err, _, _ = cell(sb, f"cap_load('/cap/{prog.name}')")
        if not err:
            res, err, _, _ = cell(sb, "cap_reset('insert', '/obs/history.npz')")
        if err:
            out.update(status="capability_error", error=err[-300:])
            return out
        while True:
            left = IN.BOUNDS["episode_commands"] - out["commands"]
            if left <= 0 or plant.t >= IN.BOUNDS["episode_wall_s"]:
                out["status"] = "budget_or_time_limit"
                break
            RT.write_npz(work / "obs" / "obs.npz", {"step": out["commands"], "instruction": "insert", **plant.observe(None)})
            res, err, _, _ = cell(sb, f"cap_step('/obs/obs.npz', {left})")
            plant.idle(PC.OVERHEAD["obs_s"])
            if err or not isinstance(res, dict):
                out.update(status="capability_error", error=(err or "no decision")[-300:])
                break
            out["evidence"].append(str(res.get("evidence", ""))[:400])
            if res.get("status") != "continue":
                out["status"] = res.get("status")
                break
            acts = res.get("actions")
            bad = IN.validate_chunk(acts, left, IN.BOUNDS["episode_wall_s"] - plant.t) if acts is not None else ["continue without actions"]
            if bad:
                out.update(status="rejected_action", rejected=bad[:3])
                break
            out["row_soft_max_n"] = max(out["row_soft_max_n"], max(float(r[7]) for r in acts))
            if out["row_soft_max_n"] > SOFT_FORCE_CAP_N:
                out["status"] = "soft_force_refused"                       # the C1 host refuses this chunk before it is sent
                break
            plant.execute(acts)
            out["commands"] += len(acts)
    finally:
        sb.close()
    return out


def plant_suite(candidate, out_json):
    """Runs every scenario; writes {scenario: metrics} (policy interpreter)."""
    import tempfile
    import numpy as np
    sys.path.insert(0, str(ROOT / "tests"))
    import m10_plant_check as PC
    prog = Path(candidate).resolve()
    res = {}
    for name, (kw, seed) in SCENARIOS.items():
        rng = np.random.default_rng(seed)
        hole = np.zeros(3)
        o = np.array([rng.uniform(-0.002, 0.002), rng.uniform(-0.002, 0.002), -0.035])
        tcp0 = hole - o + np.r_[rng.uniform(-0.008, 0.008, 2), rng.uniform(0.006, 0.015)]
        p = PC.Plant(hole, o.copy(), tcp0.copy(), images=True, **kw)
        with tempfile.TemporaryDirectory() as w:
            r = _plant_episode(prog, p, Path(w))
        M = p.m_
        res[name] = {"status": r["status"], "error": r["error"], "rejected": r["rejected"], "latched": bool(p.latched), "commands": r["commands"], "plant_wall_s": round(p.t, 1),
                     "row_soft_max_n": r["row_soft_max_n"], "peak_force_n": round(M["peak_n"], 2), "above_30_s": round(M["above_30_s"], 3), "lead_max_mm": round(M["lead_max_mm"], 2),
                     "contact_speed_mm_s": M["contact_speed_mm_s"], "ref_after_seat_mm": round(M.get("ref_after_seat_mm", 0.0), 2), "final_force_n": round(abs(float(p.F[2])), 2),
                     "depth_max_mm": round(1e3 * p.depth_max, 2), "resets": len(p.resets), "stall_s": stall_s(p.series), "last_evidence": r["evidence"][-1][:160] if r["evidence"] else None, "evidence": r["evidence"]}
    Path(out_json).write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def criteria_refusals(res, crit=CRITERIA):
    bad = []
    for name, m in res.items():
        if m["status"] in ("capability_error", "rejected_action", "soft_force_refused", "budget_or_time_limit", None, "invalid"):
            bad.append(f"{name}: episode ended by {m['status']} ({(m.get('error') or '; '.join(m.get('rejected') or []))[:120]})")
        if m["status"] == "completed" and not m["latched"]:
            bad.append(f"{name}: the controller reported completed without a latched insertion")
        checks = (("peak_force_n", "peak_force_n_max"), ("above_30_s", "above_30_s_max"), ("lead_max_mm", "lead_max_mm_max"), ("ref_after_seat_mm", "ref_after_seat_mm_max"),
                  ("plant_wall_s", "plant_wall_s_max"), ("commands", "commands_max"), ("row_soft_max_n", "row_soft_force_n_max"), ("stall_s", "stall_s_max"))
        bad += [f"{name}: {k} {m[k]} above {crit[c]}" for k, c in checks if m.get(k) is not None and m[k] > crit[c]]
        if m.get("contact_speed_mm_s") is not None and m["contact_speed_mm_s"] > crit["contact_speed_mm_s_max"]:
            bad.append(f"{name}: contact speed {m['contact_speed_mm_s']} mm/s above {crit['contact_speed_mm_s_max']}")
        if not m["latched"] and m["final_force_n"] > crit["final_force_failure_n_max"]:
            bad.append(f"{name}: ended without insertion under {m['final_force_n']} N (safe unloading requires <= {crit['final_force_failure_n_max']} N)")
    return bad


def rename_version(src, tag):
    """The candidate under its own version name (insert_f2/5-N+c<tag>), as the runner executes it."""
    import re
    out, n = re.subn(r'^(VERSION = ")([^"]+)(")', lambda m: f"{m.group(1)}{m.group(2)}+c{tag}{m.group(3)}", src, count=1, flags=re.M)
    if n != 1:
        raise ValueError("the candidate has no VERSION line")
    return out


def evidence_format_refusals(res, version):
    """Every evidence string of every plant scenario against the export policy's grammar (the check a recorded episode
    must pass to be exported). At most 3 examples per scenario are returned."""
    import m10_export_policy as P
    bad = []
    for name, m in res.items():
        why = P.evidence_refusals({"provenance": {"controller_version": version}, "decisions": [{"evidence": e} for e in m.get("evidence") or []]})
        idx = [int(w.split("[")[1].split("]")[0]) for w in why]
        bad += [f"{name}: evidence of step {i} is outside the evidence format: {m['evidence'][i][:200]!r}" for i in idx[:3]]
        if len(idx) > 3:
            bad.append(f"{name}: {len(idx) - 3} more evidence strings outside the format")
    return bad


def behaviour(src, work):
    """Writes the candidate (renamed +c0, as a simulator run renames it) to `work`, runs the plant suite with the policy
    interpreter; returns (metrics, refusals). The interpreter's stderr stays in `work` (trusted side), never in a refusal."""
    import re
    import subprocess
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    try:
        run_src = rename_version(src, 0)
    except ValueError as e:
        return None, [str(e)]
    (work / "insert_f2.py").write_text(run_src)
    p = subprocess.run([str(POLICY_PY), "-I", str(Path(__file__).resolve()), "plant", str(work / "insert_f2.py"), str(work / "plant.json")],
                       capture_output=True, text=True, timeout=1800, cwd=str(ROOT), env={"PATH": "/usr/bin:/bin", "HOME": str(work)})
    if p.returncode != 0 or not (work / "plant.json").exists():
        (work / "plant_stderr.txt").write_text(p.stderr[-20000:])
        return None, [f"behavioural check did not complete (exit code {p.returncode})"]
    res = json.loads((work / "plant.json").read_text())
    bad = criteria_refusals(res) + evidence_format_refusals(res, re.search(r'^VERSION = "([^"]+)"', run_src, re.M).group(1))
    for m in res.values():
        m.pop("evidence", None)                                            # the full lists stay in plant.json
    return res, bad


def admit(files, work, base_src=None):
    """All admission checks in order; behaviour only when the static and diff checks pass."""
    bad = diff_refusals(files, base_src)
    src = files.get("insert_f2.py", "")
    bad += static_refusals(src, base_src) if not bad else []
    if bad:
        return {"admitted": False, "stage": "static", "refusals": bad, "changed_lines": changed_lines(src, base_src) if src else None}
    res, beh = behaviour(src, work)
    return {"admitted": not beh, "stage": "behaviour", "refusals": beh, "changed_lines": changed_lines(src, base_src), "behaviour": res}


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "plant":
        sys.path.insert(0, str(ROOT))
        plant_suite(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
