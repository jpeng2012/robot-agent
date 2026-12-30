#!/usr/bin/env python3
"""SCALE001-M4-R0: parking an unproductive capability-acquisition lineage (registry metadata only; no model call, no
simulator). ag007r_lifecycle.py and ag_capability_deps.py are unchanged (both are in frozen file lists); this module adds
a "parked" section to the same lifecycle.json, which ag007r_lifecycle._load/_save carry through untouched (as they do
ag_capability_deps' "specs").

A parked FAMILY is a lineage that should not receive further acquisition effort until an explicit reopening:
  * nothing is deleted: providers keep their state (a rejected provider stays rejected; parking never validates);
  * the record holds the reasons, the provider ids and their states at parking time, evidence pointers (failure
    records, acquisition history, cost ledger), known useful behaviour, unresolved deficiencies and the conditions
    under which reopening may be justified;
  * plan() = ag_capability_deps.acquisition_plan() with parked families withheld: a plan that needs a parked family is
    refused (it names the family and its reopening conditions) instead of proposing another acquisition of it;
  * reopen() records who reopened it and why (the parked record is kept in the history).
Resolution (resolve()) and the active task agent are unaffected: parking changes no satisfaction status."""
import time

import ag007r_lifecycle as LC
import ag_capability_deps as D

REASONS = ("repeated_validation_failure", "missing_prerequisite", "dependency_depth", "insufficient_observation", "inadequate_feedback",
           "resource_or_latency", "declining_downstream_benefit")


def park(reg_dir, family, reasons, evidence, useful_behaviour, unresolved, reopen_if, ledger, by="human", providers=None):
    """Park `family`. reasons: subset of REASONS; evidence/ledger: {label: path or value}; reopen_if: list of conditions;
    providers: explicit provider ids of the lineage (default: those whose recorded family equals `family`)."""
    bad = [r for r in reasons if r not in REASONS]
    if not reasons or bad:
        raise ValueError(f"reasons must be a non-empty subset of {REASONS}; got {bad or reasons}")
    if not reopen_if:
        raise ValueError("a parked lineage must state the conditions under which reopening may be justified")
    lc = LC._load(reg_dir)
    parked = lc.setdefault("parked", {})
    if family in parked and parked[family].get("state") == "parked":
        raise ValueError(f"{family} is already parked")
    unknown = [a for a in providers or () if a not in lc["providers"]]
    if unknown:
        raise ValueError(f"unknown provider ids {unknown}")
    providers = {a: p["state"] for a, p in lc["providers"].items() if (a in providers if providers is not None else p.get("family") == family)}
    parked[family] = {"state": "parked", "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "by": by, "reasons": list(reasons), "providers_at_parking": providers,
                      "evidence": dict(evidence), "known_useful_behaviour": list(useful_behaviour), "unresolved_deficiencies": list(unresolved),
                      "reopen_if": list(reopen_if), "cost_ledger": dict(ledger), "history": (parked.get(family) or {}).get("history", [])}
    LC._save(reg_dir, lc, {"event": "lineage_parked", "family": family, "reasons": list(reasons)})
    return parked[family]


def reopen(reg_dir, family, justification, by="human"):
    lc = LC._load(reg_dir)
    rec = (lc.get("parked") or {}).get(family)
    if not rec or rec.get("state") != "parked":
        raise ValueError(f"{family} is not parked")
    if by != "human":
        raise ValueError("only a person may reopen a parked lineage")
    rec["history"] = rec.get("history", []) + [{k: v for k, v in rec.items() if k != "history"}]
    rec.update(state="reopened", reopened_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), reopened_by=by, justification=str(justification))
    LC._save(reg_dir, lc, {"event": "lineage_reopened", "family": family})
    return rec


def is_parked(reg_dir, family):
    return ((LC._load(reg_dir).get("parked") or {}).get(family) or {}).get("state") == "parked"


def plan(reg_dir, family, budget_usd, max_turns, **kw):
    """acquisition_plan() that never proposes acquiring, repairing or extending a parked family."""
    p = D.acquisition_plan(reg_dir, family, budget_usd, max_turns, **kw)
    parked = LC._load(reg_dir).get("parked") or {}
    hit = [q["family"] for q in p["requests"] if (parked.get(q["family"]) or {}).get("state") == "parked"]
    if (parked.get(family) or {}).get("state") == "parked" and family not in hit:
        hit.append(family)
    if not hit:
        return p
    return {"requests": [], "refused": "parked lineage(s): " + ", ".join(f"{f} (reopen if: {'; '.join(parked[f]['reopen_if'])})" for f in hit),
            "parked": hit, "resolution": p.get("resolution")}
