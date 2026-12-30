"""ATT2-P2b-D1 (design study, CPU): the branch inventory and pilot panel reproduce from the archived evidence, and
the panel is selected from runtime availability and arm decisions only."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
P2B = ROOT / "docs/scale001/m10/ddce/att2/p2b"
sys.path.insert(0, str(P2B))
import d1_inventory as D  # noqa: E402


@pytest.mark.skipif(not (D.P.EVID / "RUN.json").exists(), reason="archived development evidence not present")
def test_inventory_reproduces_and_is_consistent():
    got = json.loads(json.dumps(D.run(), default=str))
    want = json.loads((P2B / "d1_inventory.json").read_text())
    assert got == want
    assert (want["terminal"], want["nonterminal"], want["terminal_no_branch_available"]) == (47, 17, 19)
    keys = [p["key"] for p in want["panel"]]
    assert len(keys) == len(set(keys)) == 13
    for r in want["refusals"]:
        if not r["terminal"]:
            assert r["C1"] == "identical to C0"          # C0 and C1 are never counted as separate evidence


def test_branch_rules_on_a_synthetic_trace():
    look = {"valid": True, "plan": {"action": "SELECT", "signature": "a"}}
    t = {"caller": "replan+terminal", "runtime": {"p_same": {"replan": {"action": "ABSTAIN", "signature": None}, "equals_deployed_replan": True},
                                                  "p_look": [look, {"valid": False}, {"valid": False}], "p_view": {"valid": False},
                                                  "p_relax": {"plan": {"action": "ABSTAIN"}}}}
    b = D.branches(t)
    assert (b["terminal"], b["C1"], b["C2"], b["C3"]) == (True, "none", "available", "none")
    t["caller"], t["runtime"]["p_same"]["replan"] = "replan", {"action": "SELECT", "signature": "a"}
    b = D.branches(t)
    assert (b["C1"], b["C2"]) == ("identical to C0", "available, same plan as C1")
