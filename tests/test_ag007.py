"""AG007: the repeat-stream runner books synthesis cost to AG007, not AG006 (no model call, no simulator)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_cost_is_booked_to_ag007(tmp_path):
    import ag006_budget
    import ag007_stream as S7
    ledger = tmp_path / "ledger.json"
    S7.record_cost(ledger, "AG006 on-demand autonomous synthesis (fresh)", 1.25, "run", {"usage": {}, "turns": 3, "end": "x"})
    S7.record_cost(ledger, "AG006 on-demand autonomous synthesis (memory)", 0.75, "run2", {"usage": {}, "turns": 3, "end": "x"})
    s = ag006_budget.status(ledger)
    assert s["by_experiment"] == {"AG007": 2.0}
    assert [e["what"].split()[0] for e in json.loads(ledger.read_text())["entries"]] == ["AG007", "AG007"]


def test_budget_guard_refuses_beyond_the_ceiling(tmp_path):
    import ag006_budget
    import pytest
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"entries": [{"what": "AG007 x", "estimated_cost_usd": 12.0}]}))
    with pytest.raises(SystemExit):
        ag006_budget.authorize("AG007", 5.0, ledger)
