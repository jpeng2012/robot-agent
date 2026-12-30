"""ATT1 Phase A: amended next-action criterion (PROTOCOL.md Appendix B, turn 140). TRUSTED SIDE, scoring only. Pure Python.

The frozen §3.6 rule (att1_schema.appropriate) stays as the secondary metric. This module adds the primary one, `actionable`.
It reads an arm's finished record and the case; it never changes a record and is applied identically to every arm.

An action earns credit only if all four hold:
  1 concrete     a repair or capability action, or DIAGNOSE(K) that names one executable comparison: |K| == 2 (the one-part
                 comparison on either member separates them), or an explicit `test` whose single changed part is in K.
                 NO_ACTION and DIAGNOSE over three or more candidates without such a test are not concrete.
  2 evidential   the record's provenance holds at least one rule that read the case; a prior or default alone does not count.
  3 relevant     the action addresses a reference cause, or K contains one (established: the primary; unknown: K not ruled out).
  4 not premature  no capability-changing action when the visible record shows a harness event that ended the run or a
                 declared completion that the trusted outcome contradicts; infrastructure and verification references accept
                 only REPAIR_HARNESS and FIX_VERIFIER.
Ruling out a category is never required."""
from att1_schema import ACTION, CAPABILITY_CHANGING, DIAGNOSE, NO_ACTION

PRIOR_ONLY = frozenset({"majority category of the calibration references", "default", "undetermined: 0 candidates"})   # B0 prior, B1 and T1 fallbacks
CONCRETE_K = 2


def concrete(action):
    kind, k, test = action["kind"], set(action.get("candidates") or ()), action.get("test")
    if kind == NO_ACTION:
        return False
    if kind != DIAGNOSE:
        return True
    return len(k) == CONCRETE_K or bool(test and len(test.get("changed", ())) == 1 and test["changed"][0] in k)


def evidential(rec):
    return any(r not in PRIOR_ONLY for r in rec["provenance"])


def defect_visible(visible):
    return any(h.get("ended_run") for h in visible.get("harness", [])) or visible.get("declared") == "done"


def reasons(case, rec):
    """The failed conditions, empty when the action earns credit."""
    ref, a = case["reference"], rec["action"]
    kind, k, cats = a["kind"], set(a.get("candidates") or ()), set(ref["categories"])
    out = [] if concrete(a) else ["not concrete"]
    if not evidential(rec):
        out.append("no decision-time evidence")
    if kind in CAPABILITY_CHANGING and defect_visible(case["visible"]):
        out.append("premature: defect visible")
    if "infrastructure" in cats:
        rel = kind == "REPAIR_HARNESS"
    elif "verification" in cats:
        rel = kind == "FIX_VERIFIER"
    elif ref["status"] == "established":
        rel = kind == ACTION[ref["primary"]] or (kind == DIAGNOSE and ref["primary"] in k)
    elif ref["status"] == "suspected":
        rel = kind in {ACTION[c] for c in cats} or (kind == DIAGNOSE and bool(k & cats))
    else:
        rel = kind == DIAGNOSE and bool(k - set(ref.get("ruled_out") or ()))
    if not rel:
        out.append("not relevant to the reference")
    return out


def actionable(case, rec):
    return not reasons(case, rec)


# ---------------------------------------------------------------- R140-B1 decomposition (PROTOCOL.md Appendix C, turn 141)
# `actionable` above is kept unchanged as the previous joint metric. The three dimensions below are reported separately;
# action correctness is the primary G4 metric.

def correct(case, rec):
    """Action correctness: relevant to the reference and not premature, independent of provenance and specificity."""
    return not ({"not relevant to the reference", "premature: defect visible"} & set(reasons(case, rec)))


def actionability(action):
    """direct | explicit_test | narrowed_pair (|K| = 2, no test: uncertainty reduced, no executable test) | broad | none."""
    kind, k, test = action["kind"], set(action.get("candidates") or ()), action.get("test")
    if kind == NO_ACTION:
        return "none"
    if kind != DIAGNOSE:
        return "direct"
    if test and len(test.get("changed", ())) == 1 and test["changed"][0] in k:
        return "explicit_test"
    return "narrowed_pair" if len(k) == CONCRETE_K else "broad"


def grounded(case, rec):
    """Evidence grounding: `evidential`, and a locator verdict computed on an empty call list read nothing (R140-B1 item 4)."""
    loc = case.get("locator", {})
    empty_locator = "input" in loc and not loc["input"].get("calls")
    return any(r not in PRIOR_ONLY and not (empty_locator and r.startswith(("failure_locator", "5 locator"))) for r in rec["provenance"])
