"""ATT1 Phase A: shared vocabulary, action map and the appropriate-action rule (PROTOCOL.md §3.6, §4). Pure Python."""

CATEGORIES = ("perception", "task_understanding", "planning_selection", "execution", "missing_capability", "verification", "infrastructure")
UNKNOWN = "unknown"
ACTION = {"infrastructure": "REPAIR_HARNESS", "verification": "FIX_VERIFIER", "perception": "ACQUIRE_OR_REPAIR_PERCEPTION",
          "planning_selection": "REVISE_PLAN_OR_SELECTION", "execution": "REVISE_SKILL", "missing_capability": "ACQUIRE_CAPABILITY",
          "task_understanding": "REVISE_TASK_INTERFACE"}
CAPABILITY_CHANGING = frozenset(ACTION[c] for c in ("perception", "planning_selection", "execution", "missing_capability", "task_understanding"))
DIAGNOSE, NO_ACTION = "DIAGNOSE", "NO_ACTION"
MAX_DIAGNOSE = 3


def act(kind, candidates=()):
    return {"kind": kind, "candidates": sorted(candidates) if kind == DIAGNOSE else []}


def appropriate(ref, action):
    """True if the action is in the reference's appropriate set (PROTOCOL.md §3.6, first rule that applies)."""
    cats, kind, k = set(ref["categories"]), action["kind"], set(action.get("candidates") or ())
    if "infrastructure" in cats:
        return kind == "REPAIR_HARNESS"
    if "verification" in cats:
        return kind == "FIX_VERIFIER"
    if ref["status"] == "established":
        return kind == ACTION[ref["primary"]] or (kind == DIAGNOSE and ref["primary"] in k and len(k) <= MAX_DIAGNOSE)
    if ref["status"] == "suspected":
        return kind in {ACTION[c] for c in cats} or (kind == DIAGNOSE and bool(k & cats) and len(k) <= MAX_DIAGNOSE)
    return kind == NO_ACTION or (kind == DIAGNOSE and bool(k - set(ref.get("ruled_out") or ())))


def wrong_direction(ref, action):
    return bool({"infrastructure", "verification"} & set(ref["categories"])) and action["kind"] in CAPABILITY_CHANGING


def record(case, arm, *, end=None, symptoms=(), evidence=(), suspected=(), primary=None, status="undetermined", confidence="low", action=None,
           ruled_out=(), rules=(), missing=()):
    """The typed triage record every arm returns (PROTOCOL.md §4). intervention, outcome and verification stay null in Phase A."""
    assert primary is None or primary in CATEGORIES, primary
    assert status in ("established", "hypothesis", "undetermined") and (status == "undetermined") == (primary is None), (status, primary)
    action = action or act(NO_ACTION)
    diag = {"suspected": sorted(suspected), "primary": primary, "status": status, "confidence": confidence, "ruled_out": sorted(ruled_out)}
    return {"case": case["id"], "arm": arm, "observed": {"end": end, "symptoms": list(symptoms), "evidence": list(evidence)}, **diag,
            "action": action, "provenance": list(rules), "missing": list(missing),
            "rl": {"observation_ref": case["id"], "evidence": list(evidence), "diagnosis": diag, "action": action,
                   "intervention": None, "outcome": None, "verification": None}}
