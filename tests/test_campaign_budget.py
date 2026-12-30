"""The real campaign budget file: accounting invariants, closure, and refusal of further expenditure. No API call."""
import json
from pathlib import Path

import pytest

import ag006_budget as BUD
import campaign_budget as CB

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "docs/agent_campaign/budget.json"
LEDGER = ROOT / "docs/agent_ag013/campaign_ledger.json"          # committed copy of the ledger at the campaign's close
REQUESTS = [("AG013", 0.60),      # previously authorized, the most recent experiment
            ("AG010", 0.01),      # $5.79 of its historical ceiling unused
            ("VABAR002", 3.00),   # fits its unused historical ceiling and the uncommitted balance
            ("AG014", 0.01),      # new identifier
            ("AG012", 5.00)]      # fits the uncommitted campaign balance of $5.2447


def test_november_campaign_accounting_and_closure():
    b, a = json.loads(REAL.read_text()), CB.audit(LEDGER, REAL)
    assert a["violations"] == []
    assert a["campaign_cap_usd"] == 75.0 and a["booked_usd"] == 69.7553 and a["uncommitted_usd"] == 5.2447
    assert a["campaign_status"] == "closed" and a["active_spending_authorization_usd"] == 0 and b["ceilings_usd"] == {}
    assert a["booked_usd"] + a["active_spending_authorization_usd"] + a["reserved_not_authorized_usd"] <= 75.0
    # historical authorizations and reserves are preserved as they were authorized
    assert b["historical_ceilings_usd"] == {"AG006": 14.27, "AG007": 13.99, "AG007R": 4.94, "AG008": 8.16, "AG009": 0.0, "AG010": 19.0,
                                            "AG011Q": 3.87, "VABAR002": 8.0, "AG012": 6.0, "AG012B": 6.0, "AG013": 6.0}
    assert b["reserve_not_allocated_usd"] == 10.0 and b["reserved_not_authorized_usd"] == {"confirmation runs": 2.0} and len(b["transfers"]) >= 9
    assert a["booked_by_experiment"] == {k: v for k, v in b["booked_by_experiment_at_close_usd"].items() if v}
    assert all(v <= b["historical_ceilings_usd"][k] for k, v in a["booked_by_experiment"].items())


@pytest.mark.parametrize("experiment,cap", REQUESTS)
def test_closed_campaign_refuses_every_paid_request(experiment, cap):
    before = LEDGER.read_bytes()
    with pytest.raises(SystemExit, match="campaign is closed"):                  # explicit closure check
        CB.authorize(experiment, cap, LEDGER, REAL)
    with pytest.raises(SystemExit, match="no ceiling is authorized"):            # the frozen guard, as existing harnesses call it
        BUD.authorize(experiment, cap, LEDGER, REAL)
    with pytest.raises(SystemExit):                                              # and with the default paths
        BUD.authorize(experiment, cap)
    assert LEDGER.read_bytes() == before


def test_closure_and_invariants_on_synthetic_budgets(tmp_path):
    budget, ledger = tmp_path / "budget.json", tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"entries": [{"what": "AG006 run", "estimated_cost_usd": 5.5}, {"what": "AG007 run", "estimated_cost_usd": 9.0}]}))
    open_ = {"campaign_cap_usd": 20.0, "ceilings_usd": {"AG006": 10.0, "AG007": 9.5}, "reserved_not_authorized_usd": {"r": 0.5}}
    budget.write_text(json.dumps(open_))
    a = CB.audit(ledger, budget)                                                 # 14.5 booked + 4.5 + 0.5 active + 0.5 reserve = 20
    assert a["violations"] == [] and a["campaign_status"] == "open" and a["active_spending_authorization_usd"] == 5.0
    assert CB.authorize("AG006", 4.0, ledger, budget)["spent_usd"] == 14.5       # an open campaign defers to the guard
    with pytest.raises(SystemExit, match="ceiling would be exceeded"):
        CB.authorize("AG007", 1.0, ledger, budget)
    budget.write_text(json.dumps({**open_, "ceilings_usd": {"AG006": 10.0, "AG007": 15.0}}))        # over-allocated
    assert any("exceed the campaign cap" in v for v in CB.audit(ledger, budget)["violations"])
    budget.write_text(json.dumps({**open_, "ceilings_usd": {"AG006": 10.0}}))                       # spending without authorization
    assert any("AG007: booked expenditure without" in v for v in CB.audit(ledger, budget)["violations"])
    budget.write_text(json.dumps({**open_, "campaign_status": "closed", "active_spending_authorization_usd": 0.0}))   # closed, authority left
    assert any("closed campaign with active" in v for v in CB.audit(ledger, budget)["violations"])
    with pytest.raises(SystemExit, match="campaign is closed"):
        CB.authorize("AG006", 0.01, ledger, budget)
    budget.write_text(json.dumps({**open_, "campaign_status": "closed", "active_spending_authorization_usd": 0.0, "ceilings_usd": {}, "historical_ceilings_usd": open_["ceilings_usd"]}))
    assert CB.audit(ledger, budget)["violations"] == []
    for exp in ("AG006", "AG007", "AG099"):
        with pytest.raises(SystemExit):
            BUD.authorize(exp, 0.01, ledger, budget)
