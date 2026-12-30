"""SCALE001-M3-P2-A1 (controlled tipped-mug amendment): amendment freeze, seed disjointness against every P2 plan and the
pilots, seed-determined placements, tipped orientation construction, amended launcher guards and partition routing.
No simulator, GPU, Ollama or model call."""
import ast
import hashlib
import importlib
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
A = ROOT / "docs/scale001/p2a1"
POLICY_PY = Path("/home/user/workspace/robot_policy/external/scale001/policy-venv/bin/python")
AMEND = json.loads((A / "amendment_a1.json").read_text())


def test_amendment_and_original_freezes_hold():
    for f in (A / "freeze_a1.sha256", ROOT / "docs/scale001/p2/freeze_p2_data.sha256"):
        for ln in f.read_text().splitlines():
            p = ln.split()
            if len(p) == 2 and len(p[0]) == 64:
                assert hashlib.sha256((ROOT / p[1]).read_bytes()).hexdigest() == p[0], p[1]


def test_a1_scenes_disjoint_from_p2_pilots_and_each_other():
    p2 = set()
    for f in (ROOT / "docs/scale001/p2/plans").glob("*.json"):
        p2 |= {e["seed"] for e in json.loads(f.read_text())["episodes"] if e["task"] == "hanging_mug"}
    alloc = AMEND["allocation"]
    seen = {}
    for part, seeds in alloc.items():
        for s in seeds:
            assert s not in seen, (s, part, seen.get(s))
            seen[s] = part
    assert not set(seen) & p2
    assert not set(seen) & set(AMEND["pilot"]["seeds"])
    assert all(9800 <= s <= 9999 for s in seen)
    assert len(alloc["dev"]) == len(alloc["confirmation"]) == 10 and len(alloc["acquisition_supplement"]) == 6


def test_placements_are_a_function_of_the_seed_only():
    import scale001_p2a1_declare as DEC
    for part, seeds in AMEND["allocation"].items():
        eps = json.loads((A / "plans" / f"{part}.json").read_text())["episodes"]
        assert [e["seed"] for e in eps] == seeds
        for e in eps:
            assert e["placements"] == DEC.placements(e["seed"])
            assert e["distribution"] == "challenge" and e["kind"] == "tipped_set"


TIPPED_CHECK = r"""
import ast, json, math, sys
import numpy as np
tree = ast.parse(open(sys.argv[1]).read())
keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ("_qmul", "_axq", "tipped_quat")) or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "UPRIGHT" for t in n.targets))]
g = {"np": np}
exec(compile(ast.Module(keep, []), "a1", "exec"), g)
def axis(q):
    w, x, y, z = np.asarray(q) / np.linalg.norm(q)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R[:, 1]                                       # scale001_p1_scorer.mug_geometry: mug axis = local y
up = abs(axis(g["UPRIGHT"])[2])
tipped = [abs(axis(g["tipped_quat"](t, 2.0, math.radians(d)))[2]) for t in (0.0, 1.0, 3.0, 5.5) for d in (80, 90, 100)]
print(json.dumps({"up": float(up), "tipped_max": float(max(tipped))}))
"""


@pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
def test_tipped_construction_lays_the_mug_axis_horizontal():
    r = subprocess.run([str(POLICY_PY), "-c", TIPPED_CHECK, str(ROOT / "scale001_p2a1_scenarios.py")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["up"] > 0.99 and out["tipped_max"] < 0.5


@pytest.fixture
def restore_frozen_launcher():
    yield
    import scale001_p2_collect as COL
    importlib.reload(COL)                                # undo the A1 launcher's import-time amendment for later tests


def test_amended_launcher_ceiling_and_physical_guard(monkeypatch, restore_frozen_launcher):
    import scale001_p2a1_collect as A1C
    import scale001_p2_collect as COL
    assert COL.DISK_CEILING_GB == 45.0 and COL.GPU_CAP_S == 2 * 3600 and "scale001_p2a1_scenarios.py" in COL.SCRIPTS
    monkeypatch.setattr(COL, "footprint_gb", lambda: 40.0)
    monkeypatch.setattr(A1C.shutil, "disk_usage", lambda p: type("U", (), {"free": 24e9})())
    assert A1C.disk()["ok"] is False                     # 5 GB headroom + 20 GB margin > 24 GB free
    with pytest.raises(SystemExit, match="physical disk"):
        A1C.run("never", str(A / "plans/dev.json"), 60)
    monkeypatch.setattr(A1C.shutil, "disk_usage", lambda p: type("U", (), {"free": 26e9})())
    assert A1C.disk()["ok"] is True


def test_collections_route_to_their_partitions_as_challenge():
    import scale001_p2_declare  # noqa: F401  (host import check of the frozen declaration)
    pre = {"acquisition": "acq_", "dev": "dev_", "confirmation": "confirmation_"}
    for part, coll in AMEND["collections"].items():
        p = "acquisition" if part == "acquisition_supplement" else part
        assert coll.startswith(pre[p]) and "challenge" in coll
        assert not any(coll.startswith(v) for k, v in pre.items() if k != p)
