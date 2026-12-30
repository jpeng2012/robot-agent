#!/usr/bin/env python3
"""Current authorization state of the paid campaign, on top of the frozen guard ag006_budget.py (which is hashed in the
frozen protocols and is not edited). A closed campaign refuses every paid request before the guard is consulted.
New paid harnesses must call `authorize` here. Existing harnesses call the frozen guard directly; for them closure is
enforced by the budget file, whose effective `ceilings_usd` is empty once the campaign is closed.

  uv run python campaign_budget.py"""
import json
import sys
from pathlib import Path

import ag006_budget

BUDGET, LEDGER = ag006_budget.BUDGET, ag006_budget.LEDGER


def audit(ledger=LEDGER, budget=BUDGET):
    """Accounting state and the list of violated invariants (empty when consistent)."""
    b, s = json.loads(Path(budget).read_text()), ag006_budget.status(ledger, budget)
    closed = b.get("campaign_status") == "closed"
    active = {k: round(max(0.0, v - s["by_experiment"].get(k, 0.0)), 4) for k, v in b["ceilings_usd"].items()}
    reserves = round(sum(b.get("reserved_not_authorized_usd", {}).values()), 4)
    hist = b.get("historical_ceilings_usd", b["ceilings_usd"])
    bad = []
    if s["spent_usd"] + sum(active.values()) + reserves > b["campaign_cap_usd"] + 1e-9:
        bad.append("booked expenditure plus active authorizations plus reserves exceed the campaign cap")
    bad += [f"{k}: booked expenditure without a recorded authorization" for k in s["by_experiment"] if k not in hist]
    bad += [f"{k}: booked {v} above its authorized ceiling {hist[k]}" for k, v in s["by_experiment"].items() if k in hist and v > hist[k] + 1e-9]
    if closed and (any(active.values()) or b["ceilings_usd"] or b.get("active_spending_authorization_usd") != 0):
        bad.append("closed campaign with active spending authority")
    return {"campaign_status": "closed" if closed else "open", "campaign_cap_usd": b["campaign_cap_usd"], "booked_usd": s["spent_usd"],
            "uncommitted_usd": s["remaining_usd"], "active_spending_authorization_usd": round(sum(active.values()), 4), "active_by_experiment": active,
            "reserved_not_authorized_usd": reserves, "historical_ceilings_usd": hist, "booked_by_experiment": s["by_experiment"], "violations": bad}


def authorize(experiment, run_cap_usd, ledger=LEDGER, budget=BUDGET):
    """Raise SystemExit if the campaign is closed; otherwise apply the frozen guard unchanged."""
    b = json.loads(Path(budget).read_text())
    if b.get("campaign_status") == "closed":
        sys.exit(f"budget: the campaign is closed ({b.get('closed_at')}); no paid request is authorized ({experiment}, {run_cap_usd}); nothing was run")
    return ag006_budget.authorize(experiment, run_cap_usd, ledger, budget)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=1))
