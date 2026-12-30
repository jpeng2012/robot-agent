"""ATT2-P2 I3: the frozen arm rules A0-A3 and the always-REOBSERVE_REPLAN baseline AR (P2_PROTOCOL.md §5.6, §8).

Every assessor is a pure function of `runtime` (the runtime part of one diagnosed-refusal trace written by
att2p2_probe) and τ. They never receive the privileged part: `decide(trace_runtime, ...)` takes only that dict, and
the scorer passes only `trace["runtime"]` (I5 checks both, including an E2-perturbation test).

Runtime trace fields used (all E0 or E1 at run time):
  e0: object, target, st, obstacles, sensitivity (single-move sensitivity on the logged margins), blocking_neighbour,
      moved_since_plan, moves_left, steps_spent
  p_same: option (1a), reproduced, replan (1b, the control `ctrl`), equals_deployed_replan
  p_look: 3 x {valid, st, obstacles, option, plan};  p_view: {valid, st, obstacles, option, plan}
  p_relax: {bounds, delta, option, plan}
A plan summary is {"action", "signature"}; an option is a candidate id or None.

Decision: {"arm", "intervention", "status", "rule", "causes", "hypotheses", "names", "interacting", "infrastructure"}.
Support ids follow the step numbering of `to_record`: e0.sens (sensitivity), step1 (P_same), step2-4 (P_look),
step5 (P_view), step6 (P_relax)."""
import math

H_ALL = ("H_est", "H_bound", "H_boundary", "H_scene", "H_cap")
OFFICIAL_HORIZON, PRED_STEPS_PER_MOVE = 750, 180
SCENE_GATE_M = 0.010
CLEARANCE_BLOCKED = (["clearance"], ["clearance_and_joint_on_no_common_candidate"])   # "the blocking bound is clearance" (att2_evidence.passive_assessment)


def _hyp(supported, suspected=(), support=None):
    out = [{"h": h, "status": "supported", "support": list(support or []), "against": []} for h in supported]
    out += [{"h": h, "status": "suspected", "support": [], "against": []} for h in suspected if h not in supported]
    return out


def _dec(arm, intervention, status, rule, causes=(), hyps=(), names=None, interacting=False, infrastructure=False):
    return {"arm": arm, "intervention": intervention, "status": status, "rule": rule, "causes": list(causes), "hypotheses": list(hyps),
            "names": names, "interacting": bool(interacting), "infrastructure": bool(infrastructure)}


def _names_reobserve(e0):
    j = e0.get("blocking_neighbour")
    return {"objects": [int(e0["object"])] + ([int(j)] if isinstance(j, int) else []), "extra": j == "extra"}


# ------------------------------------------------------------------ A0
def a0(rt, tau):
    e0 = rt["e0"]
    s = e0["sensitivity"]
    short = s.get("relax_clearance_m")
    if s.get("blocking") in CLEARANCE_BLOCKED and short is not None and short <= tau:   # P1a passive_assessment's predicate, unchanged
        return _dec("A0", "REOBSERVE_REPLAN", "supported", "A0 clearance shortfall <= tau", ["H_boundary"],
                    _hyp(["H_boundary"], H_ALL, ["e0.sens"]), _names_reobserve(e0))
    return _dec("A0", "ABSTAIN", "insufficient_evidence", "A0 otherwise", [], _hyp([], H_ALL))


# ------------------------------------------------------------------ A1
def a1(rt, tau):
    if rt["p_same"]["reproduced"] is not True:
        return _dec("A1", "REPAIR_HARNESS", "supported", "A1 P_same 1a did not reproduce the refusal (infrastructure)", [], [], infrastructure=True)
    d = a0(rt, tau)
    d["arm"], d["rule"] = "A1", d["rule"].replace("A0", "A1 (=A0)")
    return d


# ------------------------------------------------------------------ A2
def _valid(rt):
    """Runtime-valid refreshed estimates, with their step ids (looks step2-4, view step5)."""
    out = [(f"step{2 + k}", x) for k, x in enumerate(rt["p_look"]) if x.get("valid")]
    if rt["p_view"].get("valid"):
        out.append(("step5", rt["p_view"]))
    return out


def _xy(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _scene_change(e0, x):
    """Largest estimate change of an object the robot did not move since the plan: task objects, and each logged
    extra obstacle against its nearest refreshed one (not counted when the refreshed estimate has none)."""
    moved = set(e0.get("moved_since_plan") or [])
    ch = [_xy(e0["st"][j], x["st"][j]) for j in range(len(e0["st"])) if j not in moved]
    if e0.get("obstacles") and x.get("obstacles"):
        ch += [min(_xy(o, q) for q in x["obstacles"]) for o in e0["obstacles"]]
    return max(ch) if ch else 0.0


def _differs(plan, ctrl):
    return plan.get("action") == "SELECT" and (ctrl.get("action") != "SELECT" or plan.get("signature") != ctrl.get("signature"))


def _shift(e0, valid):
    i, j = int(e0["object"]), e0.get("blocking_neighbour")
    objs = [i] + ([int(j)] if isinstance(j, int) else [])
    d = [_xy(e0["st"][o], x["st"][o]) for _, x in valid for o in objs]
    return sum(d) / len(d) if d else 0.0


def a2(rt, tau):
    base = a1(rt, tau)
    if base["infrastructure"]:
        base["arm"] = "A2"
        return base
    e0, ctrl, valid = rt["e0"], rt["p_same"]["replan"], _valid(rt)
    ids = [sid for sid, _ in valid]
    n, f = len(valid), sum(1 for _, x in valid if x.get("option") is not None)
    names = _names_reobserve(e0)
    if any(_scene_change(e0, x) >= SCENE_GATE_M for _, x in valid) and any(_differs(x["plan"], ctrl) for _, x in valid):
        return _dec("A2", "REOBSERVE_REPLAN", "supported", "A2(a) scene gate", ["H_scene"], _hyp(["H_scene"], H_ALL, ["step1"] + ids), names)
    if n == 0:
        return _dec("A2", "DIAGNOSE", "insufficient_evidence", "A2(b) no runtime-valid refreshed estimate", [], _hyp([], ("H_unk",) + H_ALL))
    if 0 < f < n:
        return _dec("A2", "REOBSERVE_REPLAN", "supported", "A2(c) mixed verdicts", ["H_boundary"], _hyp(["H_boundary"], H_ALL, ids), names)
    if f == n:
        if _shift(e0, valid) > tau:
            return _dec("A2", "REOBSERVE_REPLAN", "supported", "A2(d) all accept, shift > tau", ["H_est"], _hyp(["H_est"], H_ALL, ids), names)
        return _dec("A2", "REOBSERVE_REPLAN", "supported", "A2(e) all accept, shift <= tau", ["H_boundary"], _hyp(["H_boundary"], H_ALL, ids), names)
    return _dec("A2", "DIAGNOSE", "insufficient_evidence", "A2(f) all refuse", [], _hyp([], ("H_bound", "H_cap", "H_est", "H_boundary", "H_scene")))


# ------------------------------------------------------------------ A3
def a3(rt, tau):
    d = a2(rt, tau)
    d["arm"] = "A3"
    if d["infrastructure"]:
        return d
    relaxed = rt["p_relax"]["plan"].get("action") == "SELECT"
    if d["rule"].startswith("A2(f)"):
        if relaxed:
            return _dec("A3", "REVISE_PLAN_BOUND", "supported", "A3 all refuse, relaxed replan selects", ["H_bound"],
                        _hyp(["H_bound"], H_ALL, ["step6"]), {"bounds": list(rt["p_relax"]["bounds"]), "delta": dict(rt["p_relax"]["delta"])})
        return _dec("A3", "DIAGNOSE", "insufficient_evidence", "A3 all refuse, relaxed replan does not select (no acquisition request)", [],
                    _hyp([], ("H_cap", "H_bound", "H_est", "H_boundary", "H_scene")))
    if d["rule"].startswith("A2(c)") and relaxed:
        ids = [sid for sid, _ in _valid(rt)] + ["step6"]
        return _dec("A3", "REOBSERVE_REPLAN", "supported", "A3 mixed verdicts, relaxed replan selects", ["H_boundary", "H_bound"],
                    _hyp(["H_boundary", "H_bound"], H_ALL, ids), _names_reobserve(rt["e0"]), interacting=True)
    d["rule"] = d["rule"].replace("A2", "A3 (=A2)", 1)
    return d


# ------------------------------------------------------------------ AR
def ar(rt, tau=None):
    return _dec("AR", "REOBSERVE_REPLAN", "baseline", "AR always", [], [], {"objects": [int(rt["e0"]["object"])], "extra": False})


ARMS = {"A0": a0, "A1": a1, "A2": a2, "A3": a3, "AR": ar}


def decide(rt, tau):
    """All arms on one runtime trace. `rt` must be the runtime part only."""
    assert "privileged" not in rt and "reference" not in rt, "an arm received privileged evidence"
    return {name: f(rt, tau) for name, f in ARMS.items()}


# ------------------------------------------------------------------ §8.1 operational executability
def executable(d, rt):
    e0 = rt["e0"]
    if d["intervention"] == "REOBSERVE_REPLAN":
        return bool(e0["moves_left"] >= 1 and e0["steps_spent"] + PRED_STEPS_PER_MOVE <= OFFICIAL_HORIZON)
    if d["intervention"] == "REVISE_PLAN_BOUND":
        n = d.get("names") or {}
        return bool(n.get("bounds") and n.get("delta"))
    return False


def specific(d):
    n = d.get("names") or {}
    if d["intervention"] == "REOBSERVE_REPLAN":
        return bool(n.get("objects"))
    if d["intervention"] == "REVISE_PLAN_BOUND":
        return bool(n.get("bounds") and n.get("delta"))
    return False


# ------------------------------------------------------------------ validated records (Q4)
def to_record(trace, d, A):
    """An att2.evidence.v1 record of one arm's decision; `A` is att2_evidence. The prefix of steps the arm uses is
    included; the privileged block carries the reference (E2). AR is a baseline, not an assessment: no record."""
    rt, arm = trace["runtime"], d["arm"]
    r = A.new_record(f"{trace['key']}#r{trace['refusal']}/{arm}", "v2-p2", trace["key"], int(trace["refusal"]), "refused_move", trace["task"])
    tap = "P2 tap at the decision"
    e0 = rt["e0"]
    r["runtime"]["estimate"]["look_index"] = A.ev(A.E0, int(e0["look_index"]), tap, deploy="computable_not_logged", id="e0.look")
    r["runtime"]["estimate"]["state"] = A.ev(A.E0, e0["st"], tap, deploy="computable_not_logged", id="e0.st")
    r["runtime"]["estimate"]["radii"] = A.ev(A.E0, e0["rad"], tap, deploy="computable_not_logged", id="e0.rad")
    r["runtime"]["estimate"]["obstacles"] = A.ev(A.E0, e0["obstacles"], tap, deploy="computable_not_logged", id="e0.obst")
    r["runtime"]["estimate"]["age"] = A.missing(A.E0, "not produced by the component", "not_produced", needs="per-look time stamps (P1a gap 4; not added by P2)")
    r["runtime"]["observed_failure"]["sensitivity"] = A.ev(A.E0, e0["sensitivity"], "move_sensitivity on the margins logged at the decision",
                                                           status="recomputed", deploy="computable_not_logged", id="e0.sens")
    r["runtime"]["planner_input"]["moves_left"] = A.ev(A.E0, int(e0["moves_left"]), tap, deploy="computable_not_logged", id="e0.left")
    steps = []
    if arm in ("A1", "A2", "A3"):
        steps.append(("P_same", "same-estimate option (1a) and replan control (1b)", {k: rt["p_same"][k] for k in ("option", "reproduced", "replan")}))
    if arm in ("A2", "A3"):
        for x in rt["p_look"]:
            steps.append(("P_look", "fresh look", {k: x.get(k) for k in ("valid", "option", "plan")}))
        steps.append(("P_view", "overview look", {k: rt["p_view"].get(k) for k in ("valid", "option", "plan")}))
    if arm == "A3":
        steps.append(("P_relax", "relaxed-bound replan on the original estimate (diagnostic only)", {k: rt["p_relax"][k] for k in ("bounds", "option", "plan")}))
    for probe, why, out in steps:
        A.add_step(r, probe, why, ["e0.look", "e0.sens"],
                   {k: (A.ev(A.E1, v, f"{probe} at run time", deploy="requires_action") if v is not None else
                        A.missing(A.E1, "not observable at run time", "requires_action", needs="a valid observation")) for k, v in out.items()},
                   executed_at="runtime")
    r["runtime"]["hypotheses"] = d["hypotheses"]
    seq = len(steps) + 1
    r["runtime"]["assessment"] = {"causes": d["causes"], "status": d["status"], "intervention": d["intervention"], "seq": seq,
                                  **({"interacting": True} if d["interacting"] else {})}
    if trace.get("privileged", {}).get("reference") is not None:
        r["privileged"]["reference"] = A.ev(A.E2, trace["privileged"]["reference"], "P2 offline reference (simulator truth)", deploy="oracle_only")
    return r
