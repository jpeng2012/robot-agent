"""SCALE001-M3-P2 post-session invariants: closed campaign and one-session refusal, frozen selected candidate,
once-only evaluation, recorded lifecycle decision, unchanged task registry. No model call, no simulator."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
S = ROOT / "docs/scale001/p2/session"
POLICY_PY = Path("/home/user/workspace/robot_policy/external/scale001/policy-venv/bin/python")


def test_campaign_closed_and_second_session_refused(tmp_path):
    import campaign_budget
    import scale001_p2_coder as PC
    b = json.loads(PC.BUDGET.read_text())
    assert b["campaign_status"] == "closed"
    with pytest.raises(SystemExit, match="closed"):
        campaign_budget.authorize(PC.EXPERIMENT, 0.01, ledger=PC.LEDGER, budget=PC.BUDGET)
    led = json.loads(PC.LEDGER.read_text())
    assert len(led["entries"]) == 1 and led["total_estimated_usd"] <= 3.0
    r = subprocess.run([sys.executable, str(ROOT / "scale001_p2_coder.py"), "synthesize", str(tmp_path / "again")], capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    assert r.returncode != 0 and "already run" in (r.stdout + r.stderr) and not (tmp_path / "again").exists()


def test_selected_candidate_is_frozen_and_matches_the_lineage():
    sel = json.loads((S / "selection.json").read_text())
    h = hashlib.sha256((S / "selected.py").read_bytes()).hexdigest()
    assert h == sel["selected"]["sha256"]
    assert h == hashlib.sha256((S / f"v{sel['selected']['version']}.py").read_bytes()).hexdigest()
    assert sel["selected"]["D"] == min(v["D"] for v in sel["versions"] if v["eligible"])
    dev = json.loads((S / "eval_dev_rgbd.json").read_text())
    assert dev["provider_sha256"] == h


@pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
def test_partitions_are_never_evaluated_twice():
    for part in ("dev", "confirmation"):
        r = subprocess.run([str(POLICY_PY), str(ROOT / "scale001_p2_finalize.py"), part], capture_output=True, text=True, cwd=str(ROOT), timeout=120)
        assert r.returncode != 0 and "already evaluated once" in (r.stdout + r.stderr)


def test_lifecycle_decision_follows_the_frozen_gate_and_registry_is_unchanged():
    dec = json.loads((S / "registry_decision.json").read_text())
    dev = json.loads((S / "eval_dev_rgbd.json").read_text())["gate"]["verdict"]
    con = json.loads((S / "eval_confirmation_rgbd.json").read_text())["gate"]["verdict"]
    assert dec["decision"] == ("validated alternative" if dev == con == "PASS" else "rejected")
    r = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "src/"], cwd=str(ROOT))
    assert r.returncode == 0
