"""Three-way instance separation and artifact freezing (robot_agent.isolation)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robot_agent.isolation import SeedPlan, audit_requests, freeze, verify_frozen  # noqa: E402

PLAN = SeedPlan(development="11000-11059", selection="11500-11539", reserve="12000-12099")
KINDER_PY = ROOT.parent / "external/ag003/.venv/bin/python"


def test_roles_are_disjoint_and_only_development_is_public():
    assert PLAN.role_of(11000) == "development" and PLAN.role_of(11539) == "selection" and PLAN.role_of(12050) == "reserve" and PLAN.role_of(5) is None
    assert len(PLAN.seeds("selection")) == 40 and PLAN.public() == {"development": "11000-11059"}
    assert "11500" not in json.dumps(PLAN.public()) and "12000" not in json.dumps(PLAN.public())
    for bad in (dict(development="1-10", selection="10-20", reserve="30-40"), dict(development="1-10", selection="20-30", reserve="5-6"), dict(development="1-10", selection="20-30", reserve="25-40")):
        with pytest.raises(ValueError):
            SeedPlan(**bad)
    with pytest.raises(ValueError):
        PLAN.ranges("heldout")


def test_request_log_audit_finds_a_seed_of_another_role(tmp_path):
    log = tmp_path / "server.jsonl"
    log.write_text("".join(json.dumps({"req": r}) + "\n" for r in [{"cmd": "reset", "seed": 11001}, {"cmd": "observe"}, {"cmd": "reset", "seed": 11500}, {"cmd": "reset", "seed": 12001}, None]))
    assert audit_requests(log, PLAN, "development") == [11500, 12001]
    assert audit_requests(log, PLAN, "selection") == [11001, 12001]


def test_freeze_detects_change_removal_and_addition(tmp_path):
    d = tmp_path / "programs"
    d.mkdir()
    (d / "v1.py").write_text("a = 1\n")
    (d / "v2.py").write_text("a = 2\n")
    with pytest.raises(ValueError):
        verify_frozen(d)                                                  # not frozen yet
    rec = freeze(d)
    assert set(rec["candidates"]) == {"v1.py", "v2.py"} and verify_frozen(d) == json.loads((d / "frozen.json").read_text())
    assert not os.access(d / "v1.py", os.W_OK) or os.geteuid() == 0
    with pytest.raises(ValueError):
        freeze(d)                                                         # frozen once
    os.chmod(d / "v1.py", 0o644)
    (d / "v1.py").write_text("a = 3\n")
    with pytest.raises(ValueError, match="changed \\['v1.py'\\]"):
        verify_frozen(d)
    (d / "v1.py").write_text("a = 1\n")
    (d / "v3.py").write_text("a = 4\n")
    with pytest.raises(ValueError, match="added \\['v3.py'\\]"):
        verify_frozen(d)
    (d / "v3.py").unlink()
    os.chmod(d / "v2.py", 0o644)
    (d / "v2.py").unlink()
    with pytest.raises(ValueError, match="missing \\['v2.py'\\]"):
        verify_frozen(d)


@pytest.mark.skipif(not KINDER_PY.exists(), reason="the isolated KinDER environment is not installed")
def test_the_development_server_refuses_selection_and_reserve_seeds(tmp_path):
    p = subprocess.Popen([str(KINDER_PY), str(ROOT / "ag006_server.py"), "serve", str(tmp_path / "server.jsonl"), PLAN.ranges("development")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, cwd=str(ROOT))
    try:
        assert json.loads(p.stdout.readline())["ready"]

        def call(**req):
            p.stdin.write(json.dumps(req) + "\n")
            p.stdin.flush()
            return json.loads(p.stdout.readline())
        assert "objects" in call(cmd="reset", family="clutter", size=1, seed=11000)
        for seed in (11500, 12000, 7000):
            assert "unknown task or seed" in call(cmd="reset", family="clutter", size=1, seed=seed)["error"]
        p.stdin.write(json.dumps({"cmd": "close"}) + "\n")
        p.stdin.flush()
        p.wait(timeout=20)
    finally:
        p.kill()
    assert audit_requests(tmp_path / "server.jsonl", PLAN, "development") == [11500, 12000, 7000]      # refused, and visible in the audit
