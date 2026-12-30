"""SCALE001-M4-RC-R1: the strict restoration-only ablation v3s differs from frozen v3 by exactly the approved change.
Static checks run everywhere; the behavioural checks need cv2 / scipy (policy-venv) and are skipped without them."""
import ast
import difflib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scale001_m4rc_v3s as BV  # noqa: E402

V3 = Path(BV.V3)
PROV = json.loads(Path(BV.PROV).read_text())
V3S = Path(BV.DERIVED) / PROV["file"]


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_hashes_and_provenance():
    assert _sha(V3) == BV.V3_SHA == PROV["parent"]["sha256"]
    assert _sha(V3S) == PROV["sha256"] != BV.V3_SHA
    assert PROV["file"] == f"restore_block_stack_v3s_{PROV['sha256'][:12]}.py"
    assert "HUMAN-AUTHORED" in PROV["origin"] and "NOT an autonomously acquired provider" in PROV["origin"]
    assert hashlib.sha256((Path(BV.DERIVED) / PROV["diff_file"]).read_bytes()).hexdigest() == PROV["unified_diff_sha256"]
    BV.verify()                                               # fresh derivation == files on disk


def test_diff_is_exactly_the_approved_hunk():
    a = V3.read_text().splitlines(keepends=True)
    b = V3S.read_text().splitlines(keepends=True)
    ops = [o for o in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes() if o[0] != "equal"]
    assert len(ops) == 1
    tag, i1, i2, j1, j2 = ops[0]
    assert tag == "replace" and (i1 + 1, i2) == (253, 256)       # 1-based v3 lines 253-256 (body of the branch at 252)
    assert a[i1 - 1] == BV.BRANCH_HEAD and b[j1 - 1] == BV.BRANCH_HEAD
    assert a[i1:i2] == BV.REMOVED and b[j1:j2] == BV.ADDED
    assert b[j1:j2][0].strip().startswith("return None, ")      # the replacement is an abstention (plan() -> (None, reason))


def _defs(tree):
    out = {}
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            for m in n.body:
                out[f"{n.name}.{getattr(m, 'name', type(m).__name__)}"] = ast.dump(m)
        else:
            out[getattr(n, "name", ast.dump(n)[:60])] = ast.dump(n)
    return out


def test_only_plan_changes_at_ast_level_and_no_new_names():
    ta, tb = ast.parse(V3.read_text()), ast.parse(V3S.read_text())
    da, db = _defs(ta), _defs(tb)
    assert da.keys() == db.keys()
    assert [k for k in da if da[k] != db[k]] == ["RecoveryCapability.plan"]
    names = lambda t: {n.id for n in ast.walk(t) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute)}
    assert names(tb) <= names(ta)                              # nothing new is referenced (no privileged field, no new API)
    consts = lambda t: {n.value for n in ast.walk(t) if isinstance(n, ast.Constant) and isinstance(n.value, (int, float))}
    assert consts(tb) <= consts(ta)                            # no new threshold
    imports = lambda t: [ast.dump(n) for n in t.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert imports(ta) == imports(tb)


# ------------------------------------------------------------------ behaviour (policy-venv only)
def _load(path, name):
    pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cap(mod, mb, tm, tb, n_rel, xy):
    import numpy as np
    c = object.__new__(mod.RecoveryCapability)
    c.cols, c.dbg, c.h = ["red", "green", "blue"], [], {}
    f = lambda p: {"iou": 0.9, "area": 400, "xy": np.array(p, float), "yaw": 0.0}
    st = {k: {0: f(v), 1: f(v)} for k, v in xy.items()}
    c.analyse = lambda obs: (st, mb, tm, tb)
    if n_rel is None:
        def boom():
            raise AssertionError("n_stack_releases must not be consulted")
        c.n_stack_releases = boom
    else:
        c.n_stack_releases = lambda: n_rel
    return c


XY_CLOSE = {"red": (0.0, 0.0), "green": (0.03, 0.0), "blue": (0.10, 0.0)}   # pick-to-base < 0.055 -> early "too close" return
XY_TOP = {"red": (0.0, 0.0), "green": (0.09, 0.0), "blue": (0.10, 0.0)}     # top 0.10 from base: v3 takes the top-block branch


def test_v3s_restore_and_other_branches_identical_to_v3():
    v3, v3s = _load(V3, "v3_frozen_t"), _load(V3S, "v3s_t")
    for mb, tm, tb in ((False, False, False), (False, False, True), (True, True, False)):
        for xy in ((XY_CLOSE,) if not mb else (XY_CLOSE, XY_TOP)):    # restore branch: geometry that returns before needing obs
            assert _cap(v3, mb, tm, tb, 2, xy).plan(None) == _cap(v3s, mb, tm, tb, None, xy).plan(None), (mb, tm, tb)
    assert _cap(v3, False, False, False, 2, XY_CLOSE).plan(None) == (None, "green too close to base")   # restore branch reached


def test_v3s_abstains_where_v3_places_the_top_block():
    v3, v3s = _load(V3, "v3_frozen_t2"), _load(V3S, "v3s_t2")
    assert _cap(v3, True, False, False, 2, XY_TOP).plan(None) == (None, "blue too close to base")   # v3: pick = top block
    for n in (0, 1, 2, 5):
        assert _cap(v3s, True, False, False, None, XY_TOP).plan(None) == (None, "stack green/red intact; top-block placement outside the restoration-only contract")
    assert _cap(v3, True, False, False, 1, XY_TOP).plan(None)[0] is None                              # v3 below the count: abstains too
