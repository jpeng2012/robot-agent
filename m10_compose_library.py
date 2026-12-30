#!/usr/bin/env python3
"""SCALE001-M10 C1 turn 44: how mature is a stored composition? M7 capability records for behaviour trees.

Nothing new is stored: a tree is an ordinary M7 record (m7_capability_record), its maturity is COMPUTED from the record's
validation evidence, and m7_library_access decides what it may be used for. A level counts only if every level below it
has evidence for the same tree; "qualified" and above also need the user's acceptance and a validated state in a registry.

  generated              an agent or a person wrote it
  structurally_admitted  the tree check accepted it: it is allowed, not known to be useful
  behaviorally_tested    it was run in the development situations; whatever the result
  qualified              it met a rule, stated in advance, on separate evaluation situations, and the user accepted it
  physically_validated   the same on a real or simulated robot

  .venv/bin/python m10_compose_library.py build | check"""
import hashlib
import json
import sys
from pathlib import Path

import m7_capability_record as CR
import m7_library as LIB

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "docs/scale001/m10/c1/compose/library.json"
REGISTRY = "docs/scale001/m10/c1/compose"
LEVELS = ("generated", "structurally_admitted", "behaviorally_tested", "qualified", "physically_validated")
NEEDS_USER = ("qualified", "physically_validated")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def calls(n):
    return ([n["call"]] if "call" in n else []) + [c for k in ("sequence", "fallback") for x in n.get(k, []) for c in calls(x)] + (calls(n["node"]) if "node" in n else [])


def evidence(level, text, file, ptr, **detail):
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}")
    return {"level": level, "tree_sha256": sha(text), "from": file, "ptr": ptr, **detail}


def record(text, source, goal, provenance, items, limitations=(), state="candidate"):
    """source: (file, pointer to the tree's text). items: evidence(...). Raises if the M7 rules reject the record."""
    used, basis = sorted(set(calls(json.loads(text)))), [{"from": source[0], "ptr": source[1]}]
    f = {k: CR.unavailable("not recorded for a behaviour tree") for k in CR.FIELDS}

    def put(k, v, b=basis):
        f[k] = {"value": v, "basis": b, "kind": "normalized"}
    put("identifier", "tree_" + sha(text)[:12])
    put("implementation_sha256", sha(text))
    put("source_location", source[0])
    put("provenance", provenance)
    put("functional_interface", {"description": goal, "form": "behaviour tree (robot_agent.compose)"})
    put("dependencies", used)
    put("validation_evidence", items, [{"from": e["from"], "ptr": e["ptr"]} for e in items])
    put("lifecycle_status", {"registries": [{"registry": REGISTRY, "state": state}]})
    if limitations:
        put("known_limitations", list(limitations))
    rec = {"schema": CR.SCHEMA_VERSION, "id": f["identifier"]["value"], "family": goal, "fields": f}
    if bad := CR.validate(rec):
        raise ValueError(bad)
    return rec


def maturity(rec):
    """(level, why not higher)."""
    tree, items, reached = CR.value(rec, "implementation_sha256"), CR.value(rec, "validation_evidence", []), None
    for level in LEVELS:
        e = next((x for x in items if x["level"] == level and x["tree_sha256"] == tree), None)
        why = f"no evidence that this tree is {level}" if e is None else None
        if level in NEEDS_USER and not why:
            why = "the user has not accepted it" if not str(e.get("accepted_by", "")).startswith("user") else None if CR.validated_in(rec, REGISTRY) else "no registry lists it as validated"
        if why:
            return reached, why
        reached = level
    return reached, ""


def broken_basis(rec):
    """Cited files or pointers that do not exist."""
    out = []
    for k, v in rec["fields"].items():
        for b in () if CR.is_unavailable(v) else v["basis"]:
            try:
                LIB.pointer(json.loads((ROOT / b["from"]).read_text()), b["ptr"])
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                out.append(f"{k}: {b}")
    return out


REVISED = (("A1", "peg", "correct the tilt of a held peg"), ("B1", "block", "place a held block on a stack"), ("A2", "peg", "correct the tilt of a held peg"), ("B2", "block", "place a held block on a stack"))


def revised(pair, task, goal):
    """The tree that a c1_compose3 feedback session submitted. Only what was seen in practice is recorded as a limitation."""
    f = f"{REGISTRY}/stage3/run/{pair}_feedback/tree_record.json"
    r = json.loads((ROOT / f).read_text())
    label = f"tree_score{r['final_version']}_v{r['final_version']}"
    p = r["practice"][label]
    n = {"missed": [k for k, x in p.items() if x["missed"]], "wrong": [k for k, x in p.items() if x["correct"] is False], "looks": sum(x["looks"] for x in p.values()), "calls": sum(x["calls"] for x in p.values())}
    limits = ["Run only in mocked practice situations; not qualified.", f"Practice: {len(p) - len(n['missed']) - len(n['wrong'])} of {len(p)} without a missed or wrong action."]
    limits += ["It looks again even where nothing is wrong."] if p["Clear"]["looks"] else []
    t = r["final_text"]
    return record(t, (f, "/final_text"), goal, "autonomously_acquired",
                  [evidence("generated", t, f, "/final_text"), evidence("structurally_admitted", t, f, "/final_version"), evidence("behaviorally_tested", t, f, f"/practice/{label}", pair=pair, task=task, **n)], limits)


def build():
    """The trees stored so far: Stage 2's A1, and the four revised trees of c1_compose3."""
    run = f"{REGISTRY}/stage2/run"
    s = json.loads((ROOT / run / "session_A1.json").read_text())
    rec = record(s["tree_text"], (f"{run}/session_A1.json", "/tree_text"), "correct the tilt of a held peg", "autonomously_acquired",
                 [evidence("generated", s["tree_text"], f"{run}/session_A1.json", "/tree_text"), evidence("structurally_admitted", s["tree_text"], f"{run}/session_A1.json", "/requests/0/accepted")],
                 ["In Stage 2 this tree was shown to sessions C1 and C2 as an admitted experimental artifact, not as a qualified capability.",
                  "Frozen Stage 2 score, not development evidence: suitable in 3 of 10 cases, no action recovered."])
    recs = {r["id"]: r for r in (rec, *[revised(*x) for x in REVISED])}
    return {"note": "derived by m10_compose_library.py; maturity is computed, never edited", "records": recs, "maturity": {k: dict(zip(("level", "not_higher_because"), maturity(r))) for k, r in recs.items()}}


if __name__ == "__main__":
    b = json.dumps(build(), indent=1) + "\n"
    if sys.argv[1:] == ["build"]:
        OUT.write_text(b)
    elif sys.argv[1:] == ["check"]:
        sys.exit(0 if OUT.read_text() == b else "library.json differs from a fresh build")
    else:
        print(__doc__)
