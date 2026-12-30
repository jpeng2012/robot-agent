#!/usr/bin/env python3
"""Campaign budget guard (AG006-AG009). A paid synthesis starts only if it fits: the campaign total and the experiment
total, each plus the run's own cap, must stay within docs/agent_campaign/budget.json. Nothing here can raise a limit.

  uv run python ag006_budget.py status"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUDGET, LEDGER = ROOT / "docs/agent_campaign/budget.json", ROOT / "traces/campaign/ledger.json"


def status(ledger=LEDGER, budget=BUDGET):
    b = json.loads(Path(budget).read_text())
    entries = json.loads(Path(ledger).read_text())["entries"] if Path(ledger).exists() else []
    by = {}
    for e in entries:
        k = e["what"].split()[0]
        by[k] = round(by.get(k, 0.0) + e["estimated_cost_usd"], 4)
    total = round(sum(by.values()), 4)
    return {"campaign_cap_usd": b["campaign_cap_usd"], "spent_usd": total, "remaining_usd": round(b["campaign_cap_usd"] - total, 4), "by_experiment": by,
            "ceilings_usd": b["ceilings_usd"], "remaining_by_experiment": {k: round(v - by.get(k, 0.0), 4) for k, v in b["ceilings_usd"].items()}, "runs": len(entries)}


def authorize(experiment, run_cap_usd, ledger=LEDGER, budget=BUDGET):
    """Raise SystemExit unless a run of at most `run_cap_usd` fits the experiment's ceiling and the campaign cap."""
    s = status(ledger, budget)
    if experiment not in s["ceilings_usd"]:
        sys.exit(f"budget: no ceiling is authorized for {experiment}")
    if s["spent_usd"] + run_cap_usd > s["campaign_cap_usd"] + 1e-9:
        sys.exit(f"budget: campaign cap would be exceeded ({s['spent_usd']} spent + {run_cap_usd} > {s['campaign_cap_usd']}); nothing was run")
    if s["by_experiment"].get(experiment, 0.0) + run_cap_usd > s["ceilings_usd"][experiment] + 1e-9:
        sys.exit(f"budget: {experiment} ceiling would be exceeded ({s['by_experiment'].get(experiment, 0.0)} spent + {run_cap_usd} > {s['ceilings_usd'][experiment]}); nothing was run")
    return s


if __name__ == "__main__":
    print(json.dumps(status(), indent=1))
