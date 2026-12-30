#!/usr/bin/env python3
"""Run a stored EXPERIMENTAL program from inside an agent's candidate, in an authorized sandboxed simulation experiment.
The rule change approved by the user on 2026-12-10 (turn 51 C). Pure Python; runs nothing itself.

A candidate asks for a stored program by its id: library("cap_...") returns its names (its class, its functions). Before the
candidate is checked or scored, this module writes ONE self-contained file: the stored source, byte for byte, then the
candidate. That file is the candidate from then on, so the sandbox, the import gate, the action validator, the step, time and
call limits apply to stored and new code alike. There is no other way in: without a grant, nothing is written.

Refused (nothing is written): no grant in the user's authorization record for this experiment; a scope other than
sandboxed_simulation; a program the grant does not name, or whose file differs from the library record or from the grant;
an id that is not a literal; `library` redefined or passed on; a stored program that itself asks for another.

Nothing changes a program's status: the library and its registries are only read. Every composed file gets a record
(<name>.uses.json): ids, hashes, status, grant, hash of the candidate and of the composed file.

What is measured: each call from new code into stored code is counted, and each returned chunk of actions that is exactly
one the stored program proposed. The counts go in front of the candidate's evidence text: "[lib step2 plan1 | acts 2] ...".
They show that stored code ran, not that it helped. For that there is disabled=True: the same candidate with the stored
program abstaining and its other functions failing."""
import ast
import hashlib
import json
from pathlib import Path

import m7_capability_record as CR
import m7_library_access as ACC
import m7_library as LIB

NAME, SCOPE = "library", "sandboxed_simulation"
LABEL = "experimental: not validated, not qualified; execution here does not change that"

# one line in front of the candidate (so its line numbers shift by one only)
PRELUDE = r'''
import functools as _ft
_N, _D, _P, _SRC, _OFF = {}, [0], [], @SRC@, @OFF@
class _Lib:
    pass
def _count(name, f):
    @_ft.wraps(f)
    def w(*a, **k):
        outer = _D[0] == 0
        if outer:
            _N[name] = _N.get(name, 0) + 1
        if _OFF:
            if name == "step":
                return {"actions": None, "status": "abstain", "evidence": "stored program disabled"}
            if name in ("reset", "__init__"):
                return None
            raise RuntimeError("stored program disabled")
        _D[0] += 1
        try:
            r = f(*a, **k)
        finally:
            _D[0] -= 1
        if outer and name == "step" and isinstance(r, dict) and r.get("actions") is not None:
            _P[:] = [r["actions"]]
        return r
    return w
@_ft.lru_cache(None)
def library(pid):
    g = {"__name__": "stored_" + pid, "__builtins__": __builtins__}
    exec(compile(_SRC[pid], pid + ".py", "exec"), g)
    out = _Lib()
    for k, v in list(g.items()):
        if k.startswith("__"):
            continue
        if isinstance(v, type) and v.__module__ == g["__name__"]:
            for m, f in list(vars(v).items()):
                if hasattr(f, "__code__"):
                    setattr(v, m, _count(m, f))
            setattr(out, k, v)
        elif hasattr(v, "__code__") and v.__globals__ is g:
            setattr(out, k, _count(k, v))
        else:
            setattr(out, k, v)
    return out
def report(cls):
    inner, acts = cls.step, [0]
    def step(self, *a, **k):
        _P.clear()
        d = inner(self, *a, **k)
        if isinstance(d, dict):
            if d.get("actions") is not None and _P and d["actions"] is not None:
                import numpy as _np
                acts[0] += _np.array_equal(_np.asarray(d["actions"]), _np.asarray(_P[0]))
            used = " ".join(x + str(n) for x, n in sorted(_N.items()) if x != "__init__")[:40]
            d = dict(d, evidence="[lib " + (used or "not called") + " | acts " + str(acts[0]) + "] " + str(d.get("evidence", "")))
        return d
    cls.step = step
'''


class Refused(Exception):
    pass


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def asked_for(code):
    """The ids a candidate asks for. Refused when `library` is used in any way that hides which."""
    ids, plain = set(), set()
    for n in ast.walk(ast.parse(code)):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == NAME:
            if len(n.args) != 1 or n.keywords or not isinstance(n.args[0], ast.Constant) or not isinstance(n.args[0].value, str):
                raise Refused(f"{NAME}() takes one stored program's id, written out as text")
            ids.add(n.args[0].value)
            plain.add(id(n.func))
    for n in ast.walk(ast.parse(code)):
        if NAME in (getattr(n, "asname", None), getattr(n, "arg", None)) or (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == NAME):
            raise Refused(f"the name {NAME} is taken")
    used = [n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Name) and n.id == NAME]
    if len(used) != len(plain):
        raise Refused(f"{NAME} may only be called directly")
    return sorted(ids)


def grant_refusal(grant, experiment):
    g = grant if isinstance(grant, dict) else {}
    if g.get("authorized") is not True or "user" not in str(g.get("authorized_by", "")):
        return "no grant from the user to run stored programs"
    if g.get("scope") != SCOPE:
        return f"stored programs may run only in {SCOPE}; this grant says {g.get('scope')!r}"
    if g.get("experiment") != experiment:
        return f"the grant is for {g.get('experiment')!r}, not {experiment!r}"
    return None if isinstance(g.get("programs"), dict) and g["programs"] else "the grant names no program"


def resolve(pid, grant, library):
    """(source text, record entry) of one granted program, its file equal to the library record and to the grant."""
    if pid not in grant["programs"] or pid not in library.records:
        raise Refused(f"{pid} is not a stored program granted for this experiment")
    rec = library.records[pid]
    loc = CR.value(rec, "source_location")
    raw = (LIB.ROOT / loc).read_bytes()
    if not sha(raw) == CR.value(rec, "implementation_sha256") == grant["programs"][pid]:
        raise Refused(f"{pid}: the file differs from its library record or from the grant")
    src = raw.decode()
    if asked_for(src):
        raise Refused(f"{pid} itself asks for another stored program")
    library._log("execute", SCOPE, [pid], registry=None)
    return src, {"id": pid, "sha256": sha(raw), "source": loc, "registry_states": CR.states(rec), "status": LABEL}


def compose(code, grant, experiment, static_check, library=None, disabled=False):
    """(text of the file to run, record or None). A candidate that asks for nothing is returned as it is."""
    ids = asked_for(code)
    if not ids:
        return code, None
    why = grant_refusal(grant, experiment)
    if why:
        raise Refused(why)
    library = library or ACC.Library()
    got = [resolve(i, grant, library) for i in ids]
    for (src, r) in got:
        if static_check(src):
            raise Refused(f"{r['id']}: {static_check(src)[0]}")
    pre = PRELUDE.replace("@SRC@", repr({r["id"]: s for s, r in got})).replace("@OFF@", repr(bool(disabled)))
    text = (f"_library_ = {{'__name__': 'library', '__builtins__': __builtins__}}; exec(compile({pre!r}, 'library.py', 'exec'), _library_); library = _library_['library']\n"
            f"{code}\n\n_library_['report'](RecoveryCapability)\n")
    return text, {"experiment": experiment, "scope": SCOPE, "grant_sha256": sha(json.dumps(grant, sort_keys=True)), "programs": [r for _, r in got], "disabled": disabled,
                  "candidate_sha256": sha(code), "composed_sha256": sha(text)}


class Host:
    """In front of a tool host: candidates are composed before they are checked or scored. Nothing else passes through it changed."""
    OPS = ("check", "score")

    def __init__(self, inner, grant, experiment, static_check, out, library=None):
        self.inner, self.grant, self.experiment, self.static_check, self.out, self.library, self.n = inner, grant, experiment, static_check, Path(out).resolve(), library, 0

    def __call__(self, op, **kw):
        if op not in self.OPS:
            return self.inner(op, **kw)
        src = Path(kw["program"])
        try:
            text, rec = compose(src.read_text(), self.grant, self.experiment, self.static_check, self.library)
        except Refused as e:
            return {"result": {"stage": "library", "error": str(e)}} if op == "check" else {"result": None, "detail": f"library: {e}"}
        if rec is not None:
            self.n += 1
            d = self.out / f"{op}{self.n:03d}"                           # a directory of its own: the sandbox mounts the whole directory
            d.mkdir(parents=True)
            kw["program"] = str(d / src.name)
            Path(kw["program"]).write_text(text)
            (self.out / f"{op}{self.n:03d}.uses.json").write_text(json.dumps(rec, indent=1) + "\n")
        return self.inner(op, **kw)

    def close(self):
        return self.inner.close()
