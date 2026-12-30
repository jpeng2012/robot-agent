#!/usr/bin/env python3
"""SCALE001-M10 C1 generic component-verification tools (user turn 33 A). CPU only, standard library. Nothing here knows
what a component estimates: a component is Python source that defines component(obs) -> dict.

  list_data()                        the permitted observations
  write(code | base, edits)          stores a version (never changed afterwards)
  run(version, items, test_code)     executes the component with agent-written test code; text and up to 2 images
  verify(version, checks)            generic consistency checks, numbers only: no pass mark, no accuracy, no diagnosis

Checks and the assumption each one rests on (returned with every result): see ASSUMES. Every execution is a fresh M3
sandbox (m10_comp_worker): no network, no host file, no state kept, only data_dir mounted. What comes back is untrusted:
one sentinel line is parsed, text is cut, an image must be a JPEG of at most 320x240 within its size limit (its header is
read; it is never decoded here). The child process gets no environment variable."""
import base64
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICY_PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
WORKER = ROOT / "m10_comp_worker.py"
LIMITS = {"run_s": 20.0, "verify_s": 60.0, "call_s": 10.0, "address_space": 1 << 30, "text_chars": 6000, "images": 2, "image_bytes": 10_000, "code_bytes": 40_000, "items": 8, "checks": 6}
SENT = "@@COMPONENT@@"
ASSUMES = {
    "repeat": "the two observations of each pair show the same scene state; agreement shows precision, not accuracy",
    "perturb": "a small image change should not change the output; stability shows robustness, not accuracy",
    "views": "the component is meant to work with a subset of the images; not applicable otherwise. Agreement between views does not exclude an error they share",
    "invariance": "the quantity you define really is constant across each group; if it is not, the spread is not an error",
    "round_trip": "your test cases are right; synthetic cases made with the component's own model show self-consistency only",
    "uncertainty": "the pairs show the same scene state; this compares stated uncertainty with scatter and cannot see a constant bias"}

PRE = r'''
import json as _json, math as _math, numpy as _np, cv2 as _cv2
_LOG, _IMG = [], []
_emit = print
def _print(*a, sep=" ", end="\n", **k):
    if sum(map(len, _LOG)) < 20000: _LOG.append(sep.join(str(x) for x in a)[:20000] + end)
def _fmt(e):
    t, at = e.__traceback__, []
    while t is not None:
        c = t.tb_frame.f_code.co_filename
        if c in ("component.py", "test.py", "check.py"): at.append(c + ":" + str(t.tb_lineno))
        t = t.tb_next
    return (type(e).__name__ + ": " + str(e))[:400] + (" at " + " > ".join(at[-4:]) if at else "")
def _b64(b):
    T = _np.frombuffer(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", _np.uint8)
    n = (3 - len(b) % 3) % 3
    a = _np.frombuffer(bytes(b) + b"\0" * n, _np.uint8).reshape(-1, 3).astype(_np.uint32)
    v = (a[:, 0] << 16) | (a[:, 1] << 8) | a[:, 2]
    s = T[_np.stack([(v >> k) & 63 for k in (18, 12, 6, 0)], 1)].tobytes().decode()
    return s[:len(s) - n] + "=" * n
def _read(path):
    """One .npz: keys "images/<name>" become obs["images"][name]; a scalar becomes a float."""
    o = {"images": {}}
    with _np.load(path, allow_pickle=False) as z:
        for k in z.files:
            if k.startswith("images/"): o["images"][k[7:]] = z[k]
            else: o[k] = z[k] if z[k].ndim else float(z[k])
    return o
def _load(i):
    if i not in _ITEMS: raise KeyError("no such data item: " + str(i)[:40])
    return _read("/data/" + _ITEMS[i])
def _show(img, label=""):
    """RGB or grey array -> one returned image (at most 320x240)."""
    if len(_IMG) >= _MAXIMG: _print("[show: image limit reached]"); return
    a = _np.asarray(img)
    if a.dtype == bool: a = a * 255
    elif a.dtype.kind == "f": a = a * 255 if a.size and _np.nanmax(a) <= 1.0 else a
    a = _np.clip(_np.nan_to_num(a.astype(_np.float64)), 0, 255).astype(_np.uint8)
    if a.ndim == 2: a = _np.repeat(a[..., None], 3, 2)
    s = min(1.0, 320 / a.shape[1], 240 / a.shape[0])
    if s < 1: a = _cv2.resize(a, (max(1, int(a.shape[1] * s)), max(1, int(a.shape[0] * s))), interpolation=_cv2.INTER_AREA)
    for q in (90, 75, 60, 45, 30, 15):
        ok, b = _cv2.imencode(".jpg", a[..., ::-1], [_cv2.IMWRITE_JPEG_QUALITY, q])
        if ok and b.size <= _MAXBYTES: _IMG.append([str(label)[:60], _b64(b.tobytes())]); return
    _print("[show: image too large]")
def _plain(v):
    if isinstance(v, dict): return {str(k)[:40]: _plain(x) for k, x in list(v.items())[:20]}
    if isinstance(v, _np.ndarray): return _plain(v.tolist()) if v.size <= 64 else "array" + str(v.shape)
    if isinstance(v, (list, tuple)): return [_plain(x) for x in v[:64]]
    if isinstance(v, (bool, _np.bool_)): return bool(v)
    if isinstance(v, (int, _np.integer)): return int(v)
    if isinstance(v, (float, _np.floating)): return float(v) if _math.isfinite(v) else None
    return None if v is None else str(v)[:200]
def _component(src):
    g = {"__name__": "__component__", "__builtins__": __builtins__, "print": _print}
    exec(compile(_HELPERS, "helpers.py", "exec"), g)
    exec(compile(src, "component.py", "exec"), g)
    f = g.get("component")
    if not callable(f): raise ValueError("the source defines no function component(obs)")
    return f, g
def _done(d): _emit("\n" + _SENT + _json.dumps(d))
'''

RUN = r'''
_err = None
try:
    _f, _g = _component(_SRC)
    _t = {k: v for k, v in _g.items()}
    _t.update({"__name__": "__test__", "component": _f, "load": _load, "show": _show, "print": _print, "ITEMS": list(_USE), "np": _np})
    exec(compile(_TEST, "test.py", "exec"), _t)
except BaseException as e:
    _err = _fmt(e)
_done({"text": "".join(_LOG), "error": _err, "images": _IMG})
'''

CALL = r'''
_out = []
for _i in _USE:
    try:
        _f, _g = _component(_SRC)
        _out.append({"item": _i, "out": _plain(_f(_load(_i)))})
    except BaseException as e:
        _out.append({"item": _i, "error": _fmt(e)})
_done({"outputs": _out})
'''

VERIFY = r'''
def _value(f, obs, key, n):
    """The output value, or None (counted) on an abstention, a missing key, a non-finite number or an exception."""
    n["calls"] += 1
    try:
        o = f(obs)
    except BaseException as e:
        n["failed"] += 1; n["first_failure"] = n["first_failure"] or _fmt(e); return None, None
    if not isinstance(o, dict): n["failed"] += 1; n["first_failure"] = n["first_failure"] or "the output is not a dict"; return None, None
    v = o.get(key)
    if v is None: n["no_value"] += 1; return None, o
    try:
        v = _np.asarray(v, float)
        if not _np.all(_np.isfinite(v)): raise ValueError("not finite")
    except (TypeError, ValueError) as e:
        n["failed"] += 1; n["first_failure"] = n["first_failure"] or "output value: " + str(e)[:80]; return None, o
    return v, o
def _diff(a, b, how):
    if a.shape != b.shape: raise ValueError("values of different shape")
    if how == "angle_deg":
        x, y = a.ravel(), b.ravel()
        if x.size != 3: raise ValueError("angle_deg needs 3-vectors")
        return float(_math.degrees(_math.atan2(float(_np.linalg.norm(_np.cross(x, y))), float(x @ y))))
    if how == "norm": return float(_np.linalg.norm(a - b))
    if how == "abs": return float(_np.abs(a - b).max())
    raise ValueError("metric must be angle_deg, norm or abs")
def _stat(v): return {"n": len(v), **({"median": round(float(_np.median(v)), 4), "max": round(float(max(v)), 4)} if v else {})}
def _ids(c, k="items"):
    x = c.get(k)
    if not isinstance(x, list) or not 1 <= len(x) <= 24: raise ValueError(k + ": a list of 1 to 24 entries")
    return x
def _check(f, g, c):
    kind, key, how = c.get("check"), c.get("output"), c.get("metric", "norm")
    n = {"calls": 0, "no_value": 0, "failed": 0, "first_failure": None}
    r = {"check": kind, "output": key, "metric": how}
    if kind in ("repeat", "uncertainty"):
        d, z = [], []
        for a, b in _ids(c, "pairs"):
            (x, ox), (y, oy) = _value(f, _load(a), key, n), _value(f, _load(b), key, n)
            if x is None or y is None: continue
            d.append(_diff(x, y, how))
            if kind == "uncertainty":
                try: s = _math.hypot(float(ox[c["sigma"]]), float(oy[c["sigma"]]))
                except (KeyError, TypeError, ValueError): s = float("nan")
                if _math.isfinite(s) and s > 0: z.append(d[-1] / s)
        r["difference"] = _stat(d)
        if kind == "uncertainty": r["difference_over_stated_uncertainty"] = _stat(z)
    elif kind == "perturb":
        rng, d, sd, k = _np.random.default_rng(0), [], float(c.get("noise_sd", 2)), int(c.get("trials", 3))
        if not (0 < sd <= 30 and 1 <= k <= 5): raise ValueError("noise_sd in (0, 30], trials 1 to 5")
        for i in _ids(c):
            x, _ = _value(f, _load(i), key, n)
            for _ in range(k):
                o = _load(i)
                o["images"] = {m: _np.clip(_np.asarray(im, float) + rng.normal(0, sd, im.shape), 0, 255).astype(_np.uint8) for m, im in o["images"].items()}
                y, _o = _value(f, o, key, n)
                if x is not None and y is not None: d.append(_diff(x, y, how))
        r.update(noise_sd=sd, difference=_stat(d))
    elif kind == "views":
        r["per_view_subset"] = {}
        for keep in _ids(c, "keep"):
            d = []
            for i in _ids(c):
                x, _ = _value(f, _load(i), key, n)
                o = _load(i); o["images"] = {m: im for m, im in o["images"].items() if m in keep}
                y, _o = _value(f, o, key, n)
                if x is not None and y is not None: d.append(_diff(x, y, how))
            r["per_view_subset"]["+".join(map(str, keep))[:60]] = _stat(d)
    elif kind in ("invariance", "round_trip"):
        t = {**g, "__name__": "__check__", "np": _np, "load": _load}
        exec(compile(str(c.get("code", "")), "check.py", "exec"), t)
        d = []
        if kind == "invariance":
            for grp in _ids(c, "groups"):
                q = []
                for i in grp:
                    o = _load(i); x, out = _value(f, _load(i), key, n)
                    if x is not None: q.append(_np.asarray(t["quantity"](out, o), float))
                d += [_diff(a, b, how) for k, a in enumerate(q) for b in q[k + 1:]]
        else:
            for obs, want in list(t["cases"]())[:24]:
                x, _ = _value(f, obs, key, n)
                if x is not None: d.append(_diff(x, _np.asarray(want, float), how))
        r["difference"] = _stat(d)
    else: raise ValueError("unknown check")
    r["component_calls"] = n
    return r
_res, _err = [], None
try:
    _f, _g = _component(_SRC)
    for _c in _CHECKS:
        try: _res.append(_check(_f, _g, _c))
        except BaseException as e: _res.append({"check": str(_c.get("check"))[:20] if isinstance(_c, dict) else "?", "error": _fmt(e)})
except BaseException as e:
    _err = _fmt(e)
_done({"results": _res, "error": _err})
'''


class ToolError(ValueError):
    """A refused request: nothing ran."""


def worker(data_dir, cells, wall_s):
    lim = {"cell_timeout_s": wall_s, "cpu_s": int(wall_s) + 5, "address_space": LIMITS["address_space"], "max_cells": 2}
    p = subprocess.run([str(POLICY_PY), "-I", "-B", str(WORKER)], input=json.dumps({"data_dir": str(data_dir), "cells": cells, "limits": lim}), capture_output=True, text=True,
                       env={"PATH": "/usr/bin"}, timeout=60 + (wall_s + 15) * len(cells), cwd="/")
    if p.returncode != 0:
        raise RuntimeError("sandbox worker failed: " + p.stderr[-400:])
    out = json.loads(p.stdout)
    if any("fatal" in r for r in out):
        raise RuntimeError("sandbox unavailable; nothing runs without it: " + next(r["fatal"] for r in out if "fatal" in r))
    return out


def cell(kind, src, helpers, items, use, extra=""):
    head = (f"_SENT={SENT!r}\n_ITEMS={dict(items)!r}\n_USE={list(use)!r}\n_HELPERS={helpers!r}\n_SRC={src!r}\n_MAXIMG={LIMITS['images']}\n_MAXBYTES={LIMITS['image_bytes']}\n" + extra)
    return head + PRE + {"run": RUN, "call": CALL, "verify": VERIFY}[kind]


def parse(r):
    """The sentinel line of one untrusted cell result, as a dict; never raises on malformed content."""
    line = next((ln[len(SENT):] for ln in reversed((r.get("stdout") or "").splitlines()) if ln.startswith(SENT)), None)
    try:
        d = json.loads(line) if line is not None else None
    except ValueError:
        d = None
    if not isinstance(d, dict):
        e = str(r.get("error") or "no result")
        why = "time limit reached" if "wall time" in e else "the sandbox process ended (memory or CPU limit?)" if e.startswith("sandbox") else "no result"
        return {"error": why}
    return d


def jpeg(b64):
    """The JPEG bytes if they are one image of at most 320x240 within the size limit, else None. Header bytes only."""
    try:
        b = base64.b64decode(b64, validate=True)
    except (ValueError, TypeError):
        return None
    if not 100 < len(b) <= LIMITS["image_bytes"] or b[:2] != b"\xff\xd8" or b[-2:] != b"\xff\xd9":
        return None
    i = 2
    while i + 9 < len(b) and b[i] == 0xFF:
        n = int.from_bytes(b[i + 2:i + 4], "big")
        if 0xC0 <= b[i + 1] <= 0xC2:
            h, w = int.from_bytes(b[i + 5:i + 7], "big"), int.from_bytes(b[i + 7:i + 9], "big")
            return b if 0 < h <= 240 and 0 < w <= 320 else None
        i += 2 + n
    return None


class Tools:
    def __init__(self, data_dir, index, helpers="", run_worker=worker):
        """index: [{"id", "file", ...public fields}] of the permitted observations (files under data_dir)."""
        self.dir, self.index, self.helpers, self.worker = Path(data_dir), index, helpers, run_worker
        self.items = {e["id"]: e["file"] for e in index}
        self.versions = []

    def list_data(self):
        return json.dumps([{k: v for k, v in e.items() if k != "file"} for e in self.index], separators=(",", ":"))

    def source(self, version):
        for v in self.versions:
            if v["version"] == version:
                return v["src"]
        raise ToolError(f"no such version; written: {[v['version'] for v in self.versions]}")

    def write(self, code=None, base=None, edits=None):
        if code is None:
            src = self.source(base)
            for k, e in enumerate(edits or []):
                old, new = (e or {}).get("old"), (e or {}).get("new")
                if not isinstance(old, str) or not isinstance(new, str) or src.count(old) != 1:
                    raise ToolError(f"edit {k}: old must occur exactly once in {base}; nothing was stored")
                src = src.replace(old, new)
        else:
            src = code
        if not isinstance(src, str) or not src.strip() or len(src.encode()) > LIMITS["code_bytes"]:
            raise ToolError(f"code must be non-empty text of at most {LIMITS['code_bytes']} bytes; nothing was stored")
        v = {"version": f"w{len(self.versions) + 1}", "src": src, "sha256": hashlib.sha256(src.encode()).hexdigest()}
        self.versions.append(v)
        return v

    def _items(self, items):
        items = list(self.items)[:1] if items is None else items
        if not isinstance(items, list) or len(items) > LIMITS["items"] or any(not isinstance(i, str) or i not in self.items for i in items):
            raise ToolError(f"items: at most {LIMITS['items']} ids from the data list")
        return items

    def run(self, version, test_code, items=None):
        src, use = self.source(version), self._items(items)
        if not isinstance(test_code, str) or len(test_code.encode()) > LIMITS["code_bytes"]:
            raise ToolError("test_code must be text")
        d = parse(self.worker(self.dir, [cell("run", src, self.helpers, self.items, use, f"_TEST={test_code!r}\n")], LIMITS["run_s"])[0])
        text = str(d.get("text") or "")
        cut = len(text) > LIMITS["text_chars"]
        out = text[:LIMITS["text_chars"]] + ("\n[output cut]" if cut else "") + (f"\n[error] {str(d['error'])[:600]}" if d.get("error") else "")
        imgs = []
        for e in (d.get("images") if isinstance(d.get("images"), list) else [])[:LIMITS["images"]]:
            b = jpeg(e[1]) if isinstance(e, list) and len(e) == 2 else None
            if b is not None:
                imgs.append((str(e[0])[:60], b))
        return out or "[no output]", imgs

    def verify(self, version, checks):
        src = self.source(version)
        if not isinstance(checks, list) or not 1 <= len(checks) <= LIMITS["checks"] or any(not isinstance(c, dict) or c.get("check") not in ASSUMES for c in checks):
            raise ToolError(f"checks: 1 to {LIMITS['checks']} objects whose check is one of {sorted(ASSUMES)}")
        d = parse(self.worker(self.dir, [cell("verify", src, self.helpers, self.items, [], f"_CHECKS={json.loads(json.dumps(checks))!r}\n")], LIMITS["verify_s"])[0])
        res = [{**r, "assumes": ASSUMES.get(r.get("check"), "")} for r in d.get("results") or [] if isinstance(r, dict)]
        return json.dumps({"results": res, **({"error": d["error"]} if d.get("error") else {})})[:LIMITS["text_chars"]]

    def call(self, src, items):
        """Trusted scoring use: every item in its own fresh sandbox. [{"out": {...}} | {"error": str}] in item order."""
        rs = self.worker(self.dir, [cell("call", src, self.helpers, self.items, [i]) for i in items], LIMITS["call_s"])
        return [(lambda d: (d.get("outputs") or [{"error": d.get("error", "no result")}])[0] if isinstance(d.get("outputs", []), list) else {"error": "malformed"})(parse(r)) for r in rs]
