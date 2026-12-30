"""One evidence record for "what is missing?", shared by every gap class (GAP_DIAGNOSIS_FRAMEWORK.md). CPU, pure; no new experiment code.

An evidence item says: in this case, changing ONLY this thing from the same verified state restored success in k of n repeats, and what the test covered.
Items come from the runners that exist (ATT2 probes, ATT3 matched arms and controls, ATT4 benches). The verdict is derived, never typed in.

  python gap_record.py        writes gap_records.json from archived results"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = "ddce.gap_record.v1"
GAPS = {"information": "the scene was seen wrongly or not enough", "internal_model": "the planner's model of robot or world is wrong", "search": "a plan exists with existing actions, not found",
        "execution": "the plan was right, a controller or learned skill did not carry it out", "recovery_access": "existing skills would work from an ordinary state; the way back is missing",
        "physical_primitive": "no existing action can do it, whatever the plan"}
CHEAPER = tuple(k for k in GAPS if k != "physical_primitive")
VERDICTS = ("confirmed", "refuted", "inconclusive", "untested")
CAPABILITY = {"physical": "can the hardware do it at all, with margins?", "controller": "does a scripted controller hold and execute it?", "policy": "does the learned skill do it?",
              "interface": "does it still, given what it is shown and may command?", "access": "can the system reach a state from which it applies?"}


def evidence(case, gap, claim, changed, source, restored=None, repeats=0, matched=True, coverage="", exhaustive=False, truth_in_test=False, capability=None, limits=""):
    """`restored` of `repeats` runs reached verified success. `matched`: executed from the same verified state as its control, and the control failed. `exhaustive`: the test covered
    everything the claim could mean; only then can failure refute it. `capability`: {axis of CAPABILITY: verdict} observed on the way."""
    if gap not in GAPS:
        raise ValueError(gap)
    if exhaustive and not coverage:
        raise ValueError("a test that could refute a cause must state its coverage")
    if set(capability or {}) - set(CAPABILITY) or set((capability or {}).values()) - set(VERDICTS):
        raise ValueError("capability axes and verdicts")
    return {"case": case, "gap": gap, "claim": claim, "changed": changed, "source": source, "restored": restored, "repeats": int(repeats), "matched": bool(matched), "coverage": coverage,
            "exhaustive": bool(exhaustive), "truth_in_test": bool(truth_in_test), "capability": capability or {}, "limits": limits}


def verdict(e):
    """confirmed: only this was changed and every repeat succeeded. refuted: every repeat failed AND the test was exhaustive. Anything else tested is
    inconclusive: a bounded search that finds nothing shows only that it found nothing."""
    if e["restored"] is None or not e["repeats"]:
        return "untested"
    if e["restored"] == e["repeats"] and e["matched"]:
        return "confirmed"
    if e["restored"] == 0 and e["matched"] and e["exhaustive"]:
        return "refuted"
    return "inconclusive"


def verdicts(items):
    """Per gap: the strongest finding. Several gaps can be confirmed for one case. A confirmation and a refutation of the same gap leave it inconclusive."""
    out = {}
    for g in GAPS:
        mine = [e for e in items if e["gap"] == g]
        vs = {verdict(e) for e in mine}
        v = "inconclusive" if {"confirmed", "refuted"} <= vs else next((x for x in VERDICTS[:3] if x in vs), "untested")
        out[g] = {"verdict": v, "evidence": len(mine), "limits": [e["limits"] for e in mine if e["limits"]]}
    return out


def may_acquire(items, accepted=()):
    """Acquisition is justified only if a privileged or hand-written version shows that the missing action works, and every cheaper cause was refuted.
    A cheaper cause that stays inconclusive or untested blocks it: the answer is then "test that". A person may accept named open causes
    (`accepted`), for instance after a wide but bounded search; the record keeps them as open. The machine never accepts one by itself."""
    v = verdicts(items)
    open_ = [g for g in CHEAPER if v[g]["verdict"] != "refuted"]
    confirmed = [g for g in CHEAPER if v[g]["verdict"] == "confirmed"]
    works = v["physical_primitive"]["verdict"] == "confirmed"
    return {"ok": bool(works and not confirmed and set(open_) <= set(accepted)), "open": open_, "accepted_by_a_person": sorted(set(accepted) & set(open_)), "demonstrated": works}


def archived():
    """The four recovered cases and D13, D14, from results on record."""
    r1, r2 = json.loads((HERE.parent / "p1/p1_results.json").read_text()), json.loads((HERE.parent / "p2/p2_cases.json").read_text())

    def done(case, arm):
        x = r1["detail"][case]["arms"].get(arm) or []
        return sum(a["goals"] == 3 and not a["unsafe"] for a in x), len(x)
    items, P1 = [], "ATT4-P1 (p1_results.json)"
    for c in ("D03", "U10"):
        k, n = done(c, "RT")
        items.append(evidence(c, "recovery_access", "the planner cannot leave its own start posture", "a retreat, then the same look and planner (control: LK)", P1, k, n, coverage="one hand-written retreat", capability={"physical": "confirmed", "policy": "confirmed", "access": "confirmed"}))
        k, n = done(c, "C2")
        items.append(evidence(c, "information", "a fresh look is enough", "one new look", P1, k, n, coverage="one look, not perfect perception"))
    for c in ("D03", "U10", "D04", "D08", "D13"):
        k, n = done(c, "K_HX")
        items.append(evidence(c, "search", "a wider search with existing actions finds a plan", "the widest deterministic search tried (K_HX)", P1, k, n, coverage="bounded grid of grasps and places", limits="under the deployed hand shape only"))
    for c in ("D04", "D08"):
        k, n = done(c, "PA")
        items.append(evidence(c, "internal_model", "the planner's hand shape blocks the move", "a narrower opening, planned with a corrected shape", P1, k, n, matched=False, coverage="changes the opening AND the shape check", limits="not the cause alone: the open hand with a correct shape has not run"))
    for case, x in r2["refused_move"].items():
        t = {(a["positions"], a["sizes"]): a for a in x["table"]}
        both = t[("true", "true")]["deployed_accepts"]
        items.append(evidence(case, "information", "estimate errors cause the refusal", "true positions and sizes in the planner (decision only)", "p2_cases.json", int(both), 1, matched=False, truth_in_test=True, coverage="the decision, not its execution",
                              limits="deployed shape " + ("accepts" if both else "still refuses") + " the move on the true scene"))
    items.append(evidence("D14", "physical_primitive", "a narrower opening is needed", "none run", "p2_cases.json", coverage="geometry: no opening keeps 10 mm over the whole path"))
    cases = sorted({e["case"] for e in items})
    return {"schema": SCHEMA, "gaps": GAPS, "cases": {c: {"evidence": (m := [e for e in items if e["case"] == c]), "verdicts": verdicts(m), "may_acquire": may_acquire(m)} for c in cases}}


if __name__ == "__main__":
    d = archived()
    (HERE / "gap_records.json").write_text(json.dumps(d, indent=1) + "\n")
    for c, x in d["cases"].items():
        print(c, {g: v["verdict"] for g, v in x["verdicts"].items() if v["verdict"] != "untested"}, "acquire:", x["may_acquire"]["ok"])
