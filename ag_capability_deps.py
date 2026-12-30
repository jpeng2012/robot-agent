#!/usr/bin/env python3
"""SCALE001-M3-R0: capability dependency declarations on top of the AG007-R lifecycle (registry operations only; no model
call, no simulator). ag007r_lifecycle.py is unchanged (it is in the frozen M3 file list); this module adds a "specs"
section to the same lifecycle.json, and an "interfaces" map (provider id -> implemented interface version), which ag007r_lifecycle._load/_save carry
through untouched.

A spec says what a capability family needs:
    {"interface": "1.0", "requires": [{"family": "localize_object", "interface": "1"}], "origin": "human" | "agent:<run>",
     "status": "declared" | "proposed", "description": str}
`declared` specs come from a person; `proposed` ones from a coding agent (it may name missing prerequisites itself);
both are checked the same way (known shape, no cycle, bounded depth and fan-out) before they are stored.

A dependency is satisfied only by a VALIDATED provider of that family (active in the registry index, or a validated
`alternative` in lifecycle.json) whose recorded interface has the required major version. Unvalidated candidates never
satisfy a dependency, so every dependency is validated on its own before anything is built on it.

resolve() walks the requirements of a family (depth-limited, cycle-checked) and reports, bottom-up, what is satisfied,
missing, only a candidate, potentially inadequate, or interface-incompatible. acquisition_plan() turns the unsatisfied
families into bounded acquisition requests in dependency order with an explicit budget share each; blocked_by() says
which requests cannot proceed when one fails. Nothing here starts an acquisition."""
import json
from pathlib import Path

import ag007r_lifecycle as LC

MAX_DEPTH, MAX_REQUIRES = 3, 4


def _major(v):
    return str(v).split(".")[0]


def _specs(lc):
    return lc.setdefault("specs", {})


def _check(specs, family, requires, max_depth):
    """Reasons a new or changed spec would be invalid in the context of the existing specs."""
    bad = []
    if not isinstance(family, str) or not family:
        return ["family must be a non-empty string"]
    if not isinstance(requires, list) or len(requires) > MAX_REQUIRES:
        return [f"requires must be a list of at most {MAX_REQUIRES} entries"]
    for r in requires:
        if not (isinstance(r, dict) and isinstance(r.get("family"), str) and r["family"] and _major(r.get("interface", "")).isdigit()):
            bad.append(f"malformed requirement {r!r}")
        elif r["family"] == family:
            bad.append("a family cannot require itself")
    if bad:
        return bad
    if len({r["family"] for r in requires}) != len(requires):
        return ["duplicate requirement"]
    trial = {**specs, family: {"requires": requires}}

    def walk(f, path):
        if f in path:
            return [f"cycle: {' -> '.join(path + [f])}"]
        if len(path) > max_depth:
            return [f"dependency depth exceeds {max_depth}: {' -> '.join(path + [f])}"]
        out = []
        for r in (trial.get(f) or {}).get("requires", []):
            out += walk(r["family"], path + [f])
        return out

    roots = [f for f in trial]
    for f in roots:
        bad += walk(f, [])
    return sorted(set(bad))


def declare(reg_dir, family, interface, requires=(), description="", origin="human", max_depth=MAX_DEPTH):
    """Store a spec. origin 'human' -> status 'declared'; anything else (e.g. 'agent:<run>') -> 'proposed'.
    Raises ValueError with the reasons if the spec is malformed, cyclic or too deep."""
    Path(reg_dir).mkdir(parents=True, exist_ok=True)
    lc = LC._load(reg_dir)
    requires = [dict(r) for r in requires]
    if not _major(interface).isdigit():
        raise ValueError(f"interface must look like '1' or '1.2', not {interface!r}")
    bad = _check(_specs(lc), family, requires, max_depth)
    if bad:
        raise ValueError("; ".join(bad))
    _specs(lc)[family] = {"interface": str(interface), "requires": requires, "origin": origin, "status": "declared" if origin == "human" else "proposed",
                          "description": description}
    LC._save(reg_dir, lc, {"event": "spec_" + _specs(lc)[family]["status"], "family": family, "requires": [r["family"] for r in requires]})
    return _specs(lc)[family]


def set_provider_interface(reg_dir, provider_id, interface):
    """Record the interface version a known provider (active in the index, or in any lifecycle state) implements. Kept in
    lifecycle.json["interfaces"], so neither the AG006 index format nor the AG007-R provider records change."""
    lc = LC._load(reg_dir)
    if provider_id not in lc["providers"] and provider_id not in LC._index(reg_dir):
        raise ValueError(f"unknown provider {provider_id}")
    lc.setdefault("interfaces", {})[provider_id] = str(interface)
    LC._save(reg_dir, lc, {"event": "provider_interface", "provider": provider_id, "interface": str(interface)})


def applies(applicability, context):
    """A provider applies to a consumer context if, for every key the provider restricts, the context's value is listed.
    No context (None) -> no restriction is checked (the M3-R0 behaviour)."""
    if context is None or not applicability:
        return True
    return all(context.get(k) is None or context[k] in allowed for k, allowed in applicability.items())


def register_provider(reg_dir, code, family, interface, state, validation, origin, applicability=None, kind="perception", parent=None):
    """SCALE001-M3-P1: keep a provider of a NON-TASK family (e.g. perception: localize_object) in the existing lifecycle.
    ag006_agent.register() accepts only task families (its index is the task agent's list of invocable task tools), so
    such providers are never written to index.json: a validated one is an `alternative` (which satisfies dependencies),
    an unvalidated one a `candidate`. Records the implemented interface and the applicability restriction beside the
    AG007-R provider record. Returns the provider id."""
    if state not in ("alternative", "candidate"):
        raise ValueError("state must be 'alternative' (validated) or 'candidate'")
    if state == "alternative" and not (isinstance(validation, dict) and validation.get("gate_passed") is True):
        raise ValueError("a validated alternative needs validation evidence with gate_passed = True")
    if not _major(interface).isdigit():
        raise ValueError(f"interface must look like '1' or '1.2', not {interface!r}")
    aid = LC.add_provider(reg_dir, code, family, state, validation, origin, parent)
    lc = LC._load(reg_dir)
    lc.setdefault("interfaces", {})[aid] = str(interface)
    lc.setdefault("applicability", {})[aid] = dict(applicability or {})
    lc["providers"][aid]["kind"] = kind
    LC._save(reg_dir, lc, {"event": "provider_registered", "provider": aid, "family": family, "state": state, "kind": kind, "interface": str(interface)})
    return aid


def reject_provider(reg_dir, provider_id, reason):
    """A candidate that failed its validation is kept (source and evidence) in state `rejected`; it never satisfies a
    dependency and cannot be promoted (ag007r_lifecycle.promote accepts only alternative/candidate)."""
    lc = LC._load(reg_dir)
    p = lc["providers"].get(provider_id)
    if p is None or p["state"] != "candidate":
        raise ValueError("only a known candidate can be rejected")
    p["state"], p["rejected_because"] = "rejected", str(reason)
    LC._save(reg_dir, lc, {"event": "provider_rejected", "provider": provider_id, "reason": str(reason)})


def _status(reg_dir, lc, family, need_major, context=None):
    """(status, provider) for one family. Validated = active in the index or a validated alternative; with a context,
    only providers whose recorded applicability covers it count."""
    idx = LC._index(reg_dir)
    iface, appl = lc.get("interfaces", {}), lc.get("applicability", {})
    validated = [(a, iface.get(a)) for a, e in idx.items() if e.get("family") == family and e.get("status") == "validated"]
    validated += [(a, iface.get(a)) for a, p in lc["providers"].items() if p["family"] == family and p["state"] == "alternative"]
    out_of_scope = [a for a, _ in validated if not applies(appl.get(a), context)]
    validated = [(a, v) for a, v in validated if a not in out_of_scope]
    if not validated and out_of_scope:
        return "not_applicable", out_of_scope[0]
    if validated:
        ok = [(a, v) for a, v in validated if v is not None and _major(v) == need_major]
        if not ok:
            return "incompatible", validated[0][0]
        a = ok[0][0]
        if a in idx and LC.family_state(reg_dir, family) == "potentially_inadequate":
            return "potentially_inadequate", a
        return "satisfied", a
    cands = [a for a, p in lc["providers"].items() if p["family"] == family and p["state"] == "candidate"]
    return ("candidate_only", cands[0]) if cands else ("missing", None)


def resolve(reg_dir, family, max_depth=MAX_DEPTH, context=None):
    """Bottom-up report for `family` and everything it requires. Never raises for an unsatisfied tree; reports instead.
    `context` (e.g. {"object": "mug", "task": "hanging_mug"}) restricts satisfaction to applicable providers."""
    lc = LC._load(reg_dir)
    specs = _specs(lc)
    order, info, errors = [], {}, []

    def visit(f, need_major, path):
        if f in path:
            errors.append(f"cycle: {' -> '.join(path + [f])}")
            return
        if len(path) > max_depth:
            errors.append(f"dependency depth exceeds {max_depth}: {' -> '.join(path + [f])}")
            return
        spec = specs.get(f)
        for r in (spec or {}).get("requires", []):
            visit(r["family"], _major(r["interface"]), path + [f])
        if f not in info:
            st, prov = _status(reg_dir, lc, f, need_major if need_major is not None else _major((spec or {}).get("interface", "1")), context)
            info[f] = {"status": st, "provider": prov, "spec": (spec or {}).get("status", "undeclared"), "requires": [r["family"] for r in (spec or {}).get("requires", [])]}
            order.append(f)

    visit(family, None, [])
    unsatisfied = [f for f in order if info[f]["status"] != "satisfied"]
    return {"family": family, "order": order, "families": info, "unsatisfied": unsatisfied, "errors": errors,
            "ready": not errors and all(info[f]["status"] == "satisfied" for f in order if f != family)}


def acquisition_plan(reg_dir, family, budget_usd, max_turns, max_requests=4, max_depth=MAX_DEPTH):
    """Acquisition requests for the unsatisfied families, dependencies first, each with an explicit share of the budget.
    A request may start only after every family it requires is satisfied (re-check with resolve() after each one).
    Returns {"requests": [...], "refused": reason or None}; nothing is started here."""
    r = resolve(reg_dir, family, max_depth)
    if r["errors"]:
        return {"requests": [], "refused": "; ".join(r["errors"]), "resolution": r}
    todo = [f for f in r["order"] if r["families"][f]["status"] in ("missing", "candidate_only", "potentially_inadequate", "incompatible", "not_applicable")]
    if not todo:
        return {"requests": [], "refused": None, "resolution": r}
    if len(todo) > max_requests:
        return {"requests": [], "refused": f"{len(todo)} acquisitions needed, more than the allowed {max_requests}", "resolution": r}
    share_usd, share_turns = round(budget_usd / len(todo), 2), max_turns // len(todo)
    reqs = []
    for f in todo:
        st = r["families"][f]
        reqs.append({"family": f, "kind": "repair" if st["status"] in ("potentially_inadequate", "incompatible") else ("extend" if st["status"] == "not_applicable" else "acquire"), "existing_provider": st["provider"],
                     "after": [d for d in st["requires"] if d in todo], "reuse": [d for d in st["requires"] if r["families"][d]["status"] == "satisfied"],
                     "budget_usd": share_usd, "max_turns": share_turns})
    return {"requests": reqs, "refused": None, "resolution": r}


def blocked_by(plan, failed_family):
    """Families in `plan` that cannot proceed because `failed_family` was not acquired (transitively)."""
    blocked, changed = {failed_family}, True
    while changed:
        changed = False
        for q in plan["requests"]:
            if q["family"] not in blocked and any(d in blocked for d in q["after"]):
                blocked.add(q["family"])
                changed = True
    return sorted(blocked - {failed_family})


if __name__ == "__main__":
    import sys
    print(json.dumps(resolve(Path(sys.argv[1]), sys.argv[2]), indent=1))
