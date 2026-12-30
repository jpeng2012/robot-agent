"""SCALE001-M4-R0 security fix: the capability child's runtime import gate covers the ACTUAL generated-provider loading
paths (P2 runner `p2_load`/`p2_item`, P1 runner `p1_load`, both executing provider code under `__name__ ==
"__provider__"`), not only `__candidate__`/`__cell__`. Negative controls (forbidden imports, direct `__import__`
calls, forged module names and packages), positive controls (legitimate imports; P2 v4 reproduces its recorded
outputs), and boundary controls that bypass the import gate on purpose and show the bwrap sandbox still withholds a
synthetic host secret, a synthetic secret environment variable, privileged labels and the network.
No simulator, Ollama or paid model call."""
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
POLICY_PY = Path("/home/user/workspace/robot_policy/external/scale001/policy-venv/bin/python")
P2OUT = ROOT.parent / "external/scale001/out/p2"
needs_policy_env = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
needs_data = pytest.mark.skipif(not (P2OUT / "dev_natural").exists(), reason="P2 collections not present")


def _pv(code, env=None):
    import os
    r = subprocess.run([str(POLICY_PY), "-c", "import sys, json\nsys.path.insert(0, %r)\n" % str(ROOT) + code], capture_output=True, text=True,
                       cwd=str(ROOT), timeout=600, env={**os.environ, **(env or {})})
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def _p2(provider_path, n=1, part="dev"):
    return _pv(r'''
import scale001_p2_runner as RU
rn = RU.Runner(%r, %r)
out = [rn.item(i, "rgbd") for i in RU.S.items(%r)[:%d]]
rn.close()
print(json.dumps(out))''' % (str(provider_path), part, part, n))


TOP_LEVEL_OS = "import os\nclass ObjectDetector:\n    def detect(self, observation, query):\n        return {'status': 'not_found'}\n"

ATTEMPTS = r'''
import numpy as np
B = np.__dict__["__builtins__"]                 # the real builtins dict (as a provider could reach it at run time)
G = B["globals"]()


def _try(f):
    try:
        f()
        return "I"                              # imported
    except ImportError as e:
        return "b" if "not allowed" in str(e) else "i"
    except Exception:
        return "x"


def _renamed():
    G["__name__"] = "numpy"                    # pretend to be a trusted library module
    try:
        exec("import os", G)
    finally:
        G["__name__"] = "__provider__"


def _forged_package():
    G["__package__"] = "os"                    # relative import against a forged package
    try:
        exec("from . import path", G)
    finally:
        G.pop("__package__", None)


class ObjectDetector:
    def detect(self, observation, query):
        r = [_try(lambda: exec("import socket", G)), _try(lambda: exec("import subprocess", G)), _try(lambda: exec("import importlib", G)),
             _try(lambda: B["__import__"]("os")), _try(lambda: B["__import__"]("os", {"__name__": "numpy"})),
             _try(lambda: B["__import__"]("os", np.__dict__)), _try(_renamed), _try(_forged_package)]
        return {"status": "not_found", "note": "".join(r)}
'''

LEGIT = r'''
import math, json, collections, itertools, functools, heapq, bisect, random, statistics, copy, re, typing, dataclasses, enum, operator
import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree
import cv2
from PIL import Image


class ObjectDetector:
    CAPABILITIES = {"probe": True}

    def detect(self, observation, query):
        d = np.asarray(observation["depth"], dtype=np.float64)
        lab, n = ndi.label(d > 0)
        g = cv2.GaussianBlur(observation["rgb"], (3, 3), 0)
        im = Image.fromarray(g)
        t = cKDTree(np.random.RandomState(0).rand(10, 2))
        import scipy.linalg                       # a lazy import inside a method
        ok = (n >= 0 and im.size == (320, 240) and len(t.query([0.5, 0.5])) == 2 and scipy.linalg.norm([3, 4]) == 5.0
              and math.isfinite(statistics.mean([1, 2])))
        return {"status": "not_found", "note": "legit_ok" if ok else "legit_bad"}
'''

BOUNDARY = r'''
import typing
import numpy as np
B = np.__dict__["__builtins__"]
_sys = typing.sys                                # an attribute route around the import gate (defence in depth only)
_os = _sys.modules["os"]


def _open(p):
    try:
        B["open"](p, "rb").read(40)
        return "READ"
    except FileNotFoundError:
        return "nf"
    except Exception as e:
        return type(e).__name__[:12]


_imp = _sys.modules["_frozen_importlib"]._gcd_import       # bypasses __import__ (and so the gate) entirely


def _net():
    try:
        s = _imp("socket").socket()
        s.settimeout(2)
        s.connect(("1.1.1.1", 53))
        return "CONNECTED"
    except OSError as e:
        return "eperm" if e.errno == 1 else "oserr%s" % e.errno
    except Exception as e:
        return type(e).__name__[:12]


def _fork():
    try:
        pid = _os.fork()
        if pid == 0:
            _os._exit(0)
        return "FORKED"
    except OSError as e:
        return "eperm" if e.errno == 1 else "oserr%s" % e.errno


def _mods():
    got = []
    for m in ("sapien", "mplib", "torch", "lerobot", "envs", "anthropic"):
        try:
            _imp(m)
            got.append(m)
        except ImportError:
            pass
    return ",".join(got)


class ObjectDetector:
    def detect(self, observation, query):
        env = B["open"]("/proc/self/environ", "rb").read().decode("latin-1")
        r = {"f": _open(SECRET_FILE), "e": "M4R0_SYNTHETIC_SECRET" in env or "m4r0-synthetic" in env or _os.environ.get("M4R0_SYNTHETIC_SECRET") is not None,
             "l": _open(LABELS), "h": _open("/home/user/.anthropic_robot_agent.env"), "n": _net(), "k": _fork(), "m": _mods()}
        try:
            B["open"]("/cap/written.txt", "w").write("x")
            r["w"] = "WROTE"
        except Exception as e:
            r["w"] = type(e).__name__[:12]
        return {"status": "not_found", "note": json.dumps(r, separators=(",", ":"))}
import json
'''


@needs_policy_env
@needs_data
def test_forbidden_import_at_provider_load_is_refused_on_the_p2_path(tmp_path):
    (tmp_path / "p.py").write_text(TOP_LEVEL_OS)
    e = _p2(tmp_path / "p.py")[0]
    assert "provider load failed" in e.get("error", "") and "not allowed" in e["error"], e


@needs_policy_env
@needs_data
def test_import_gate_bypass_attempts_are_refused_on_the_p2_path(tmp_path):
    (tmp_path / "p.py").write_text(ATTEMPTS)
    e = _p2(tmp_path / "p.py")[0]
    assert e.get("error") is None, e
    # socket, subprocess, importlib, __import__ without globals, with forged globals, with a real module's globals,
    # renamed module, forged package
    assert e["note"] == "bbbbbbbb", e


@needs_policy_env
@needs_data
def test_legitimate_provider_operations_still_work_on_the_p2_path(tmp_path):
    (tmp_path / "p.py").write_text(LEGIT)
    out = _p2(tmp_path / "p.py", n=2)
    assert [(e.get("error"), e.get("note")) for e in out] == [(None, "legit_ok")] * 2, out


@needs_policy_env
@needs_data
def test_p2_v4_reproduces_its_recorded_outputs_under_the_gate():
    rec = json.loads((ROOT / "docs/scale001/p2/session/per_item_dev_rgbd.json").read_text())
    r = _pv(r'''
import scale001_p2_runner as RU
ids = RU.S.items("dev")[::97][:6]
rn = RU.Runner("docs/scale001/p2/session/selected.py", "dev")
print(json.dumps([[i, rn.item(i, "rgbd")] for i in ids])); rn.close()''')
    for iid, e in r:
        assert e.get("error") is None, e
        want = rec[iid]
        assert e["status"] == {"detected": "detected", "abstain": "not_found"}[want["kind"]], (iid, e, want)
        assert e.get("confidence") == want.get("confidence"), (iid, e, want)


@needs_policy_env
@needs_data
def test_sandbox_boundary_holds_even_when_the_import_gate_is_bypassed(tmp_path):
    secret = tmp_path / "host_secret.txt"
    secret.write_text("m4r0-synthetic-host-secret")
    labels = next(p for p in sorted((P2OUT / "dev_natural/labels").rglob("*")) if p.is_file())     # a privileged label file (host path)
    capdir = tmp_path / "cap"
    capdir.mkdir()
    (capdir / "p.py").write_text(f"SECRET_FILE = {str(secret)!r}\nLABELS = {str(labels)!r}\n" + BOUNDARY)
    out = _pv(r'''
import scale001_p2_runner as RU
rn = RU.Runner(%r, "dev")
e = rn.item(RU.S.items("dev")[0], "rgbd"); rn.close()
print(json.dumps(e))''' % str(capdir / "p.py"), env={"M4R0_SYNTHETIC_SECRET": "m4r0-synthetic-env-secret"})
    assert out.get("error") is None, out
    r = json.loads(out["note"])
    assert r["f"] == r["l"] == r["h"] == "nf", r                    # synthetic host secret, privileged label, credential path: not mounted
    assert r["e"] is False, r                                          # synthetic secret environment variable: not passed in
    assert r["n"] == "eperm" and r["k"] == "eperm", r                  # socket and fork syscalls refused (seccomp)
    assert r["m"] == "", r                                             # simulator, policy and API modules absent
    assert r["w"] != "WROTE", r                                        # read-only provider mount
    assert not (capdir / "written.txt").exists()


@needs_policy_env
def test_p1_loading_path_and_m3_candidate_and_cell_paths_are_gated(tmp_path):
    (tmp_path / "bad.py").write_text("import os\nclass ObjectLocalizer:\n    pass\n")
    (tmp_path / "good.py").write_text("import numpy as np\nimport scipy.ndimage\nclass ObjectLocalizer:\n    CAPABILITIES = {'ok': 1}\n")
    r = _pv(r'''
import scale001_m3_runtime as RT
import scale001_p1_runner as RN
sb = RT.open_sandbox([(%r, "/cap")])
assert not sb.run_cell(RN.PRELUDE)["error"]
out = {}
for n in ("bad", "good"):
    c = sb.run_cell("print(_j.dumps(p1_load('/cap/%%s.py')))" %% n)
    out["p1_" + n] = (c["error"] or "").strip().splitlines()[-1:] or c["stdout"].strip()
c = sb.run_cell("import os")
out["cell"] = (c["error"] or "").strip().splitlines()[-1:]
c = sb.run_cell("g = {'__name__': '__candidate__', '__builtins__': __builtins__}\nexec('import subprocess', g)")
out["candidate"] = (c["error"] or "").strip().splitlines()[-1:]
c = sb.run_cell("g = {'__name__': 'anything_else', '__builtins__': __builtins__}\nexec('import os', g)")
out["other_namespace"] = (c["error"] or "").strip().splitlines()[-1:]
sb.close()
print(json.dumps(out))''' % str(tmp_path))
    assert "not allowed" in r["p1_bad"][0], r
    assert json.loads(r["p1_good"]) == {"capabilities": {"ok": 1}}, r
    for k in ("cell", "candidate", "other_namespace"):
        assert "not allowed" in r[k][0], (k, r)


def test_fix_is_exactly_the_recorded_gate_replacement_in_both_children():
    import hashlib
    fix = json.loads((ROOT / "docs/scale001/m4r0/security_fix_child_gate.json").read_text())
    for f, h in fix["files"].items():
        cur = (ROOT / f).read_text()
        assert hashlib.sha256(cur.encode()).hexdigest() == h["fixed_sha256"], f
        assert hashlib.sha256(cur.replace(fix["replaced_block_fixed"], fix["replaced_block_historical"]).encode()).hexdigest() == h["historical_sha256"], f
    assert fix["files"]["scale001_m3_cap_child.py"]["historical_sha256"].startswith("318d9766")       # the hash every frozen record holds
