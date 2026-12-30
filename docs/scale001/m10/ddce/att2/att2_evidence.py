"""ATT2-P1a: the structured failure-evidence record (P0_DESIGN.md §4).

Contents:
- the record and its validator;
- the single-move constraint sensitivity;
- the passive (E0-only) assessment;
- the dispatch guard.

Pure Python: no simulator, planner, V2 or numpy import. It reuses ATT1's defect-first triage (att1_triage.t1), which stays
frozen.

Evidence classes (every value carries one):
- E0: available at the original failure decision. The deployed system had the inputs, whether or not it logged them.
- E1: obtainable only through a later, authorized diagnostic action (fresh look, second view, replan).
- E2: simulator oracle or retrospective analysis. Evaluation only; kept in `privileged`, never read by a diagnosis.

Each value also states:
- `status`, how this record obtained it:
  - "recorded": captured at the time of the decision, by the deployed system or by a read-only tap (`deploy` says
    whether the deployed system itself logs it);
  - "recomputed": reconstructed afterwards from runtime-only inputs;
  - "missing": not available.
- `deploy`, what the deployed system does today:
  - "logged";
  - "computable_not_logged";
  - "requires_action";
  - "not_produced";
  - "oracle_only" (never allowed in the runtime block).

Causal-status contract (R144-B1, turn 146): no record may claim an established cause. "Supported" is the highest
status. A large estimate shift, a successful refreshed replan or a successful relaxed replan is supporting evidence only.
A step re-run on a retrospective copy is never an executed runtime diagnostic action and cannot support a runtime
hypothesis.
"""
import copy
import sys
from pathlib import Path

SCHEMA = "att2.evidence.v1"
E0, E1, E2 = "E0", "E1", "E2"
RUNTIME_CLASSES = (E0, E1)
STATUS = ("recorded", "recomputed", "missing")
DEPLOY = ("logged", "computable_not_logged", "requires_action", "not_produced", "oracle_only")
WHY_MISSING = ("not recorded", "not produced by the component", "not attempted", "not observable at run time")
H_STATUS = ("suspected", "supported", "ruled_out")                  # "established" is not part of the ATT2 contract
HYPOTHESES = {"H_est": "perception", "H_bound": "planning", "H_boundary": "interaction", "H_scene": "other", "H_cap": "other",
              "H_exec": "other", "H_unk": "insufficient_evidence"}
INTERVENTIONS = ("REOBSERVE_REPLAN", "REVISE_PLAN_BOUND", "REPAIR_PERCEPTION", "ACQUIRE_CAPABILITY", "REPAIR_HARNESS", "FIX_VERIFIER",
                 "REVISE_SKILL", "DIAGNOSE", "ABSTAIN")
PROBES = ("P_same", "P_look", "P_view", "P_relax", "P_scene", "next_look")    # next_look: the deployed controller's own later look (not a probe)
EXECUTED_AT = ("runtime", "retrospective_copy")


# ------------------------------------------------------------------ evidence values
def ev(cls, value, source, *, status="recorded", deploy="logged", id=None):
    assert cls in (E0, E1, E2) and status in ("recorded", "recomputed") and deploy in DEPLOY, (cls, status, deploy)
    assert value is not None, "use missing() for an absent value"
    return {"ev": cls, "value": value, "source": source, "status": status, "deploy": deploy, **({"id": id} if id else {})}


def missing(cls, why, deploy, *, needs=None, id=None):
    assert cls in (E0, E1, E2) and why in WHY_MISSING and deploy in DEPLOY, (cls, why, deploy)
    return {"ev": cls, "value": None, "status": "missing", "why": why, "deploy": deploy, "needs": needs, **({"id": id} if id else {})}


def is_ev(x):
    return isinstance(x, dict) and "ev" in x and "status" in x


def present(x):
    return is_ev(x) and x["status"] != "missing"


# ------------------------------------------------------------------ the record
def new_record(rid, family, episode_ref, decision_index, decision_kind, unit):
    """`unit`: the independent evaluation unit (the task). `decision_kind`: what failed, as the deployed system saw it."""
    return {"schema": SCHEMA, "id": rid, "family": family, "episode_ref": episode_ref, "decision_index": decision_index,
            "decision_kind": decision_kind, "unit": unit,
            "runtime": {"goal": {}, "defect_checks": {}, "estimate": {}, "planner_input": {}, "observed_failure": {}, "execution": {},
                        "hypotheses": [], "missing_evidence": [], "diagnostic_steps": [], "assessment": None},
            "privileged": {}}


def add_step(rec, probe, rationale, inputs, outcome, *, executed_at, cost=None):
    """Append a diagnostic step. Its inputs must be evidence ids that already exist (E0 ids or earlier steps): causal order."""
    assert probe in PROBES and (executed_at in EXECUTED_AT or executed_at is None)
    steps = rec["runtime"]["diagnostic_steps"]
    seq = len(steps) + 1
    step = {"seq": seq, "id": f"step{seq}", "probe": probe, "rationale": rationale, "inputs": list(inputs), "executed_at": executed_at,
            "cost": cost, "outcome": outcome}
    steps.append(step)
    return step


def runtime_view(rec):
    """Everything a diagnosis may read: the record without `privileged` (the privileged value is never touched)."""
    return copy.deepcopy({k: v for k, v in rec.items() if k != "privileged"})


def _nested(o):
    """Evidence wrappers inside a value (not allowed: provenance would be hidden)."""
    if isinstance(o, dict):
        if "ev" in o:
            yield o
        for v in o.values():
            yield from _nested(v)
    elif isinstance(o, list):
        for v in o:
            yield from _nested(v)


def _leaves(o, path=""):
    if is_ev(o):
        yield path, o
        return
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, f"{path}.{k}" if path else k)
    elif isinstance(o, list):
        for k, v in enumerate(o):
            yield from _leaves(v, f"{path}[{k}]")


def ids(rec):
    """Evidence ids with their order: E0 ids at 0, a step's own id and its outcome ids at the step's seq."""
    out = {}
    for path, x in _leaves({k: v for k, v in rec["runtime"].items() if k not in ("diagnostic_steps", "assessment", "hypotheses")}):
        if "id" in x:
            out[x["id"]] = 0
    for s in rec["runtime"]["diagnostic_steps"]:
        out[s["id"]] = s["seq"]
        for _, x in _leaves(s["outcome"]):
            if "id" in x:
                out[x["id"]] = s["seq"]
    return out


def validate(rec):
    """Return the list of violations (empty when the record is valid)."""
    bad, rt = [], rec["runtime"]
    for path, x in _leaves(rt):                                                       # isolation: runtime holds E0 and E1 only
        if x["ev"] not in RUNTIME_CLASSES:
            bad.append(f"runtime.{path}: class {x['ev']} in the runtime record")
        if x["status"] not in STATUS or x.get("deploy") not in DEPLOY:
            bad.append(f"runtime.{path}: status or deploy outside the allowed values")
        if x.get("deploy") == "oracle_only":
            bad.append(f"runtime.{path}: oracle-only value in the runtime record")
        if any(True for _ in _nested(x["value"])):
            bad.append(f"runtime.{path}: evidence nested inside a value")
        if x["status"] == "missing" and (x["value"] is not None or x.get("why") not in WHY_MISSING):
            bad.append(f"runtime.{path}: missing value without null value and reason")
        if x["status"] != "missing" and not x.get("source"):
            bad.append(f"runtime.{path}: value without source")
        if x["ev"] == E1 and not path.startswith("diagnostic_steps"):
            bad.append(f"runtime.{path}: E1 evidence outside a diagnostic step")
    for path, x in _leaves(rec["privileged"]):
        if any(True for _ in _nested(x["value"])):
            bad.append(f"privileged.{path}: evidence nested inside a value")
        if x["ev"] != E2:
            bad.append(f"privileged.{path}: class {x['ev']} in the privileged block")
    for k, v in rec["privileged"].items():
        if not is_ev(v):
            bad.append(f"privileged.{k}: not an evidence value")
    known = ids(rec)
    for s in rt["diagnostic_steps"]:                                                  # causal order
        for i in s["inputs"]:
            if i not in known or known[i] >= s["seq"]:
                bad.append(f"{s['id']}: input {i} unknown or not earlier")
        for _, x in _leaves(s["outcome"]):
            if x["ev"] != E1:
                bad.append(f"{s['id']}: outcome of class {x['ev']}")
        if s["executed_at"] is None and any(present(x) for _, x in _leaves(s["outcome"])):
            bad.append(f"{s['id']}: outcome present for a step that was not executed")
        want = {"runtime": "recorded", "retrospective_copy": "recomputed"}.get(s["executed_at"])
        if want and any(x["status"] not in (want, "missing") for _, x in _leaves(s["outcome"])):
            bad.append(f"{s['id']}: outcome status must be {want} for a step executed at {s['executed_at']}")
    steps = {s["id"]: s for s in rt["diagnostic_steps"]}                             # owning step of a step id or an outcome id (R146-B1)
    steps.update({x["id"]: s for s in rt["diagnostic_steps"] for _, x in _leaves(s["outcome"]) if "id" in x})
    for h in rt["hypotheses"]:
        if h["status"] == "established":
            bad.append(f"hypothesis {h['h']}: established is not permitted (supported is the highest status)")
            continue
        if h["h"] not in HYPOTHESES or h["status"] not in H_STATUS:
            bad.append(f"hypothesis {h}: unknown name or status")
            continue
        for i in h.get("support", []) + h.get("against", []):
            if i not in known:
                bad.append(f"hypothesis {h['h']}: reference {i} unknown")
        if h["status"] == "supported" and not h.get("support"):
            bad.append(f"hypothesis {h['h']}: supported without support")
        for i in h.get("support", []):                                                  # a retrospective copy is not a runtime action
            if i in steps and steps[i]["executed_at"] != "runtime":
                bad.append(f"hypothesis {h['h']}: support {i} is not a step executed at run time")
    a = rt["assessment"]
    if a is not None:
        if a["status"] not in ("supported", "insufficient_evidence"):
            bad.append(f"assessment: status {a['status']}")
        if a["status"] == "supported" and not a["causes"] and a["intervention"] not in ("REPAIR_HARNESS", "FIX_VERIFIER"):
            bad.append("assessment: supported without a cause (allowed only for defect-first interventions)")
        if a["intervention"] not in INTERVENTIONS:
            bad.append(f"assessment: intervention {a['intervention']}")
        if a["status"] == "insufficient_evidence" and a["intervention"] not in ("ABSTAIN", "DIAGNOSE"):
            bad.append("assessment: insufficient evidence must abstain or diagnose")
        if a.get("interacting") and not (len(a["causes"]) >= 2 or "H_boundary" in a["causes"]):
            bad.append("assessment: interacting needs two causes or H_boundary")
        if a["seq"] <= max([s["seq"] for s in rt["diagnostic_steps"]] or [0]):
            bad.append("assessment: not after every diagnostic step")
        named = {h["h"]: h["status"] for h in rt["hypotheses"]}
        for c in a["causes"]:
            if named.get(c) != "supported":
                bad.append(f"assessment: cause {c} is not supported")
    return bad


# ------------------------------------------------------------------ diagnostic-only outputs and the dispatch guard
class NotDispatchable(Exception):
    pass


def diagnostic_only(content, why):
    return {"diagnostic_only": True, "dispatchable": False, "why": why, "content": content}


def dispatch_guard(obj):
    """Object-level check only. It is NOT an execution authorization: a plan value copied out of its wrapper passes
    (R144 Q7). P2 replaces it at the executor boundary with the process-local token in P2_PROTOCOL.md §10.

    Raises for:
    - a diagnostic-only output;
    - an evidence value;
    - a diagnostic step;
    - anything containing one of these.

    Otherwise returns obj unchanged."""
    def bad(o):
        if isinstance(o, dict):
            if o.get("diagnostic_only") or o.get("dispatchable") is False or is_ev(o) or ("probe" in o and "outcome" in o):
                return True
            return any(bad(v) for v in o.values())
        if isinstance(o, (list, tuple)):
            return any(bad(v) for v in o)
        return False
    if bad(obj):
        raise NotDispatchable("diagnostic output: never executed")
    return obj


# ------------------------------------------------------------------ single-move constraint sensitivity (E0-derived)
def move_sensitivity(slack):
    """From F060's `move_slack` margins of one move on the ESTIMATE (v2_f060_worker.py:177-196), the smallest relaxation
    of each bound that would let the planner's single-move test pass with the other bounds unchanged.

    Arithmetic on recorded margins: no replan, no truth. It says how close the refusal is to each bound, not that the
    move is safe. Diagnostic only."""
    cands, carry = slack["candidates"], float(slack["carry_m"])
    clr = lambda c: min(c["grasp_m"], c["place_m"])                                   # noqa: E731
    jnt = lambda c: c.get("joint_rad", 0.0)                                           # noqa: E731
    joint_ok, clear_ok = [c for c in cands if jnt(c) >= 0], [c for c in cands if clr(c) >= 0]
    both = [c for c in cands if jnt(c) >= 0 and clr(c) >= 0]
    out = {"carry_m": carry, "candidates": len(cands), "feasible": bool(carry >= 0 and both)}
    out["relax_clearance_m"] = max(0.0, -max(clr(c) for c in joint_ok)) if joint_ok else None
    out["relax_joint_rad"] = max(0.0, -max(jnt(c) for c in clear_ok)) if clear_ok else None
    out["relax_carry_m"] = max(0.0, -carry)
    blocking = []
    if carry < 0:
        blocking.append("min_carry")
    if not both:
        if not clear_ok:
            blocking.append("clearance")
        if not joint_ok:
            blocking.append("joint_margin")
        if clear_ok and joint_ok:
            blocking.append("clearance_and_joint_on_no_common_candidate")
    out["blocking"] = blocking
    if joint_ok:                                                                      # who binds the clearance on the best joint-feasible candidate
        c = max(joint_ok, key=clr)
        by = c["grasp_by"] if c["grasp_m"] <= c["place_m"] else c["place_by"]
        out["clearance_binding"] = {"candidate": c["id"], "phase": "grasp" if c["grasp_m"] <= c["place_m"] else "place",
                                    "neighbour": by[0], "part": by[1], "margin_m": clr(c)}
    else:
        out["clearance_binding"] = None
    return diagnostic_only(out, "single-move sensitivity on the estimate; a relaxed move is never executed")


# ------------------------------------------------------------------ defect-first triage (ATT1, reused unchanged)
def defect_first(end_code, harness_events=(), declared=None):
    """ATT1 T1 on an ATT1-style case built from runtime evidence only. ATT2 uses only steps 1 and 2:
    - a harness event goes to REPAIR_HARNESS;
    - declared done while failed goes to FIX_VERIFIER.
    Steps 3 to 5 (end codes, lexicon, locator) do not attribute task failures in ATT2."""
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / "att1"))
    try:
        import att1_triage as T
    finally:
        sys.path.pop(0)
    case = {"id": "att2", "visible": {"end": end_code, "declared": declared, "messages": [], "harness": list(harness_events), "comparisons": []},
            "locator": {"input": {"success": False, "calls": [], "refused": [], "compare": []}}}
    r = T.t1(case)
    defect = r["primary"] if r["primary"] in ("infrastructure", "verification") else None
    return {"defect": defect, "action": r["action"]["kind"] if defect else None, "att1_rules": r["provenance"][:1] if defect else [],
            "steps_used": "ATT1 T1 steps 1-2 only"}


# ------------------------------------------------------------------ passive assessment (P2 arm 1: E0 only)
def passive_assessment(rec, tau_m):
    """What the record alone supports, without any diagnostic action.

    Never establishes a cause. `tau_m` is a prior for look-to-look estimate change, measured on earlier development
    runs from estimates only (E0); it is not truth.

    Writes hypotheses and the assessment into `rec` and returns the assessment. Reads only runtime_view(rec)."""
    rt = runtime_view(rec)["runtime"]
    seq = max([s["seq"] for s in rt["diagnostic_steps"]] or [0]) + 1
    hyps, causes = [], []
    d = rt["defect_checks"].get("triage")
    if present(d) and d["value"]["defect"]:
        kind = {"infrastructure": "REPAIR_HARNESS", "verification": "FIX_VERIFIER"}[d["value"]["defect"]]
        a = {"causes": [], "status": "supported", "intervention": kind, "interacting": False, "seq": seq,
             "rationale": "defect-first triage (ATT1 steps 1-2)", "support": [d["id"]]}
        rec["runtime"]["assessment"] = a
        return a
    of = rt["observed_failure"]
    if rec["decision_kind"] in ("refused_move", "no_plan"):
        for h in ("H_est", "H_bound", "H_cap"):
            hyps.append({"h": h, "status": "suspected", "support": [], "against": []})
        sens = of.get("sensitivity")
        near = None
        if present(sens):
            s = sens["value"]["content"]
            near = (s["relax_clearance_m"] is not None and s["blocking"] in (["clearance"], ["clearance_and_joint_on_no_common_candidate"])
                    and s["relax_clearance_m"] <= tau_m)
        hyps.append({"h": "H_boundary", "status": "supported" if near else "suspected", "support": [sens["id"]] if near else [], "against": [],
                     "note": "clearance shortfall within the look-to-look change prior" if near else "no runtime noise scale for this bound or shortfall larger"})
        if near:
            causes.append("H_boundary")
    if rec["decision_kind"] == "executed_move":                                     # records exist only for moves that failed (E2 stratum)
        hyps.append({"h": "H_exec", "status": "suspected", "support": [], "against": []})
    sc = rt["estimate"].get("changed_since_plan")
    if present(sc) and sc["value"]:
        hyps.append({"h": "H_scene", "status": "suspected", "support": [sc["id"]], "against": []})
    hyps.append({"h": "H_unk", "status": "suspected", "support": [], "against": []})
    rec["runtime"]["hypotheses"] = hyps
    a = {"causes": causes, "status": "insufficient_evidence", "intervention": "ABSTAIN", "interacting": bool(causes), "seq": seq,
         "rationale": "passive record: no executed comparison; missing evidence listed"}
    rec["runtime"]["assessment"] = a
    return a
