"""Regression tests for the 2026-12-19 migration tooling (a2_check.py, freeze_check.py).

Guards against the vacuous passes found at destination validation: stage A2 selected 0 of 1,033,092 entries
because the manifest is `./`-prefixed, and freeze_check counted 16 bare-hash manifests as 0/0/0.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

D = Path(__file__).resolve().parents[1] / "docs/migration/2026-12-19_cachyos"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, D / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


a2 = _load("a2_check")
fc = _load("freeze_check")
H = "a" * 64


@pytest.mark.parametrize("prefix", ["./workspace/", "workspace/"])
def test_select_accepts_both_manifest_prefixes(prefix):
    lines = [f"{H}  {prefix}x/y.py", f"{H}  ./home/.bashrc", f"{H}  ./conda_envs_reference/z"]
    assert a2.select(lines) == [(H, "workspace/x/y.py")]


def test_select_ignores_lookalike_prefixes():
    lines = [f"{H}  ./workspaces/a", f"{H}  x/workspace/b", f"{H}  ./workspace/c"]
    assert a2.select(lines) == [(H, "workspace/c")]


@pytest.mark.parametrize("lines", [[], [f"{H}  ./home/a", f"{H}  ./manifests/b"], ["not a manifest line"]])
def test_select_refuses_empty_selection(lines):
    with pytest.raises(SystemExit, match="VACUOUS"):
        a2.select(lines)


def test_select_enforces_expected_coverage():
    lines = [f"{H}  ./workspace/a", f"{H}  ./workspace/b"]
    assert len(a2.select(lines, expect=2)) == 2
    with pytest.raises(SystemExit, match="COVERAGE"):
        a2.select(lines, expect=3)


def test_source_copy_mapping_only_for_rebuilt_venvs():
    assert a2.source_copy("robot_policy/robot-agent/.venv/bin/python") == "robot_policy/robot-agent/.venv.source_copy_20261219/bin/python"
    assert a2.source_copy("robot_policy/external/scale001/policy-venv/lib/x") == "robot_policy/external/scale001/policy-venv.source_copy_20261219/lib/x"
    assert a2.source_copy("robot_policy/robot-agent/.venvs/x") is None
    assert a2.source_copy("robot_policy/robot-agent/v2_f059_worker.py") is None


def test_parse_failures_raw_and_tsv():
    raw = "sha256sum: w/a: No such file or directory\nw/a: FAILED open or read\nw/b: FAILED\nw/c: OK\n"
    assert a2.parse_failures(raw) == [("w/a", "UNREADABLE"), ("w/b", "MISMATCH")]
    assert a2.parse_failures("w/a\tCHANGED_SINCE_PACKAGE\n") == [("w/a", "CHANGED_SINCE_PACKAGE")]


def test_account_requires_exactly_one_rule():
    rules = a2.load_rules(D / "a2_exceptions_20261219.json")["rules"]
    v = "workspace/robot_policy/robot-agent/.venv/"
    fails = [(v + "bin/activate", "MISMATCH"), (v + "lib/python3.12/site-packages/foo/bar.py", "UNREADABLE"),
             (v + "lib/python3.12/site-packages/foo/bar.py", "MISMATCH"),  # payload change: not excused
             ("workspace/robot_policy/robot-agent/v2_f059_worker.py", "MISMATCH")]
    counts, uncl, amb = a2.account(fails, rules)
    assert counts["venv_rebuilt_path_embedding"] == 1 and counts["venv_rebuilt_absent"] == 1
    assert uncl == fails[2:] and amb == []


def _repo(tmp_path, files, manifests):
    for p, data in {**files, **manifests}.items():
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_bytes(data)
    return tmp_path


def test_bare_hash_manifest_is_checked_against_sibling(tmp_path):
    data = b'{"m": 1}'
    r = _repo(tmp_path, {"docs/x/matrix.json": data}, {"docs/x/matrix.sha256": hashlib.sha256(data).hexdigest().encode()})
    res = fc.check(r, r / "docs/x/matrix.sha256")
    assert (res["kind"], res["entries"], res["ok"]) == ("bare", 1, 1)
    (r / "docs/x/matrix.json").write_bytes(b"changed")
    fc.sha.__defaults__[0].clear()
    assert fc.check(r, r / "docs/x/matrix.sha256")["mismatch"] == ["docs/x/matrix.json"]


def test_bare_hash_baseline_zero_is_strengthened_not_vacuous():
    res = [{"manifest": "docs/x/matrix.sha256", "kind": "bare", "entries": 1, "ok": 0, "mismatch": [], "missing": ["docs/x/matrix.json"]}]
    ok, notes = fc.evaluate(res, {"manifests": [{"manifest": "docs/x/matrix.sha256", "counts": [0, 0, 0]}]})
    assert not ok and res[0]["expected"] == [1, 0, 0] and any("strengthened" in n for n in notes)


def test_empty_manifest_never_passes():
    res = [{"manifest": "a.sha256", "kind": "paths", "entries": 0, "ok": 0, "mismatch": [], "missing": []}]
    ok, notes = fc.evaluate(res, {"manifests": [{"manifest": "a.sha256", "counts": [0, 0, 0]}]})
    assert not ok and any("VACUOUS" in n for n in notes)
    ok, _ = fc.evaluate([], None)
    assert not ok


def test_baseline_manifest_that_disappears_fails():
    res = [{"manifest": "a.sha256", "kind": "paths", "entries": 1, "ok": 1, "mismatch": [], "missing": []}]
    ok, notes = fc.evaluate(res, {"manifests": [{"manifest": "a.sha256", "counts": [1, 0, 0]}, {"manifest": "b.sha256", "counts": [2, 0, 0]}]})
    assert not ok and any("MISSING MANIFEST: b.sha256" in n for n in notes)


def test_source_baseline_bare_targets_resolve_in_repo():
    base = json.loads((D / "freeze_baseline_source.json").read_text())
    repo = D.parents[2]
    for m in base["manifests"]:
        p = repo / m["manifest"]
        if p.exists() and fc.bare_hash(p):
            assert fc.check(repo, p)["ok"] == 1, m["manifest"]


def test_destination_additions_add_manifests_but_never_override_the_source_baseline():
    src = {"manifests": [{"manifest": "a.sha256", "counts": [3, 0, 0]}]}
    add = {"manifests": [{"manifest": "b.sha256", "counts": [4, 0, 0]}]}
    assert {m["manifest"]: m["counts"] for m in fc.merge_expect([src, add])["manifests"]} == {"a.sha256": [3, 0, 0], "b.sha256": [4, 0, 0]}
    with pytest.raises(SystemExit, match="disagree"):
        fc.merge_expect([src, {"manifests": [{"manifest": "a.sha256", "counts": [2, 1, 0]}]}])


def test_supersession_replaces_an_expectation_only_for_the_authorized_manifest(tmp_path):
    (tmp_path / "a.sha256").write_text(H + "  x\n")
    good = fc.sha(tmp_path / "a.sha256")
    exp = {"manifests": [{"manifest": "a.sha256", "counts": [7, 0, 0]}, {"manifest": "b.sha256", "counts": [1, 0, 0]}]}
    sup = {"manifest": "a.sha256", "from_counts": [7, 0, 0], "to_counts": [8, 0, 0], "manifest_sha256": good, "authority": "test"}
    base, notes = fc.apply_supersessions(exp, [sup], tmp_path)
    assert {m["manifest"]: m["counts"] for m in base["manifests"]} == {"a.sha256": [8, 0, 0], "b.sha256": [1, 0, 0]}
    assert any(n.startswith("superseded: a.sha256") for n in notes)
    base, notes = fc.apply_supersessions(exp, [{**sup, "manifest_sha256": "0" * 64}], tmp_path)   # another manifest content
    assert {m["manifest"]: m["counts"] for m in base["manifests"]}["a.sha256"] == [7, 0, 0] and any("NOT APPLIED" in n for n in notes)
    with pytest.raises(SystemExit, match="differ from from_counts"):
        fc.apply_supersessions(exp, [{**sup, "from_counts": [6, 1, 0]}], tmp_path)
