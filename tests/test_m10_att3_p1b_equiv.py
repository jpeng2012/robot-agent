"""ATT3-P1b archive-equivalence criterion (p1b_equiv; P1B_REP_RESULTS.md), proposed after the ATT3-P1b-REP diagnostic.

CPU only. Synthetic perturbations of real archived refusal records cover each class boundary; the diagnostic's own
captures (rep_evidence/) pin the measured classes. Exact matching among arms and across rounds is shown to be untouched
by any tolerance."""
import copy
import gzip
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P1B = ROOT / "docs/scale001/m10/ddce/att3/p1b"
for _p in (P1B.parent / "p1a", P1B, ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import p1b_adjudicate as AJ  # noqa: E402
import p1b_equiv as EQ  # noqa: E402
import p1b_pilot as PI  # noqa: E402
import p1b_q0 as Q  # noqa: E402
import p1b_rounds as RD  # noqa: E402
import test_m10_att3_p1b as T  # noqa: E402

EVIDENCE = P1B / "rep_evidence"
KEY = {e["case"]: e["key"] for e in Q.dev_panel()}


def arch(case="D06"):
    ep, rt = T.capture_of(KEY[case])
    return {"e0": rt["e0"], "episode": ep}


def cls(x, y):
    return EQ.classify(x, y)["class"]


def test_an_identical_recapture_is_A_for_every_archived_case():
    for c in KEY:
        a = arch(c)
        assert cls(a, copy.deepcopy(a)) == "A", c


# ------------------------------------------------------------------ the user's list: class boundaries
def test_small_deviations_with_an_equivalent_decision_are_A():
    a = arch()
    b = copy.deepcopy(a)
    for s in b["e0"]["st"]:
        s[0] += 0.0012
        s[1] -= 0.0010                                                  # 1.56 mm < 2 mm
        s[2] += 0.010                                                   # 10 mrad < 15 mrad
    b["e0"]["steps_spent"] += 4                                         # the observed maximum
    v = EQ.classify(a, b)
    assert v["class"] == "A" and v["metrics"]["est_pos_m"] < EQ.ENVELOPE["est_pos_m"]


def test_a_different_decision_inside_every_tolerance_is_C():
    a = arch()
    for field, edit in (("object", lambda e0, ep: e0.update(object=(e0["object"] + 1) % len(e0["st"]))),
                        ("moves_left", lambda e0, ep: e0.update(moves_left=e0["moves_left"] - 1)),
                        ("replan_action", lambda e0, ep: e0["deployed_replan"].update(action="other")),
                        ("feasible", lambda e0, ep: e0["slack"].update(feasible=not e0["slack"]["feasible"])),
                        ("candidate_ids", lambda e0, ep: e0["slack"]["candidates"].append({"id": "new"})),
                        ("refusals", lambda e0, ep: ep["refusals"].append({"after_moves": 9, "object": 0, "checks": []})),
                        ("episode_valid", lambda e0, ep: ep.update(valid=not ep.get("valid")))):
        b = copy.deepcopy(a)
        edit(b["e0"], b["episode"])
        v = EQ.classify(a, b)
        assert v["class"] == "C" and field in v["identity_differs"], (field, v)
        assert v["metrics"]["est_pos_m"] == 0.0                         # geometry identical: the decision alone decides


def test_the_same_decision_with_excessive_geometry_is_B():
    a = arch()
    for what, edit in (("est_pos_m", lambda e0: e0["st"][0].__setitem__(0, e0["st"][0][0] + 0.0025)),
                       ("est_yaw_rad", lambda e0: e0["st"][1].__setitem__(2, e0["st"][1][2] + 0.02)),
                       ("obstacle_pos_m", lambda e0: e0["obstacles"][0].__setitem__(0, e0["obstacles"][0][0] + 0.003)),
                       ("obstacle_size_m", lambda e0: e0["obstacles"][0].__setitem__(2, e0["obstacles"][0][2] + 0.003)),
                       ("refusal_margin_m", lambda e0: e0["slack"].update(geometry_m=e0["slack"]["geometry_m"] - 0.002)),
                       ("target_pos_m", lambda e0: e0["target"].__setitem__(0, e0["target"][0] + 0.003)),
                       ("unmatched_obstacle", lambda e0: e0["obstacles"].append([9.0, 9.0, 0.03]))):
        b = copy.deepcopy(a)
        edit(b["e0"])
        v = EQ.classify(a, b)
        assert v["class"] == "B" and what in v["beyond_envelope"], (what, v)
        assert EQ.classify(b, a)["class"] == "B", what                  # symmetric


def test_yaw_is_compared_wrapped():
    a = arch()
    b = copy.deepcopy(a)
    b["e0"]["st"][0][2] += 2 * math.pi - 0.005
    b["e0"]["target"][2] -= 2 * math.pi
    v = EQ.classify(a, b)
    assert v["class"] == "A" and abs(v["metrics"]["est_yaw_rad"] - 0.005) < 1e-9 and v["metrics"]["target_yaw_rad"] < 1e-9
    b["e0"]["st"][0][2] += 0.025                                        # 20 mrad after wrapping
    assert cls(a, b) == "B"
    assert abs(EQ.wrap(math.pi + 0.01) - (-math.pi + 0.01)) < 1e-12


def test_a_changed_blocking_object_is_C():
    a = arch()
    sens = a["e0"]["sensitivity"]
    b = copy.deepcopy(a)
    b["e0"]["sensitivity"]["blocking"] = sorted(set(sens.get("blocking") or []) ^ {"another"})
    assert EQ.classify(a, b)["identity_differs"] == ["blocking"]
    for field, key in (("neighbour", "binding_neighbour"), ("phase", "binding_phase"), ("part", "binding_part")):
        b = copy.deepcopy(a)
        b["e0"]["sensitivity"]["clearance_binding"][field] = "another"
        assert key in EQ.classify(a, b)["identity_differs"]
    b = copy.deepcopy(a)
    b["e0"]["blocking_neighbour"] = "another"
    assert cls(a, b) == "C"


def _binding(rec):
    return rec["e0"]["sensitivity"]["clearance_binding"]


def _cm(rec):
    return {c["id"]: c for c in rec["e0"]["slack"]["candidates"]}


def _flip(cid):
    return cid.replace("_f0_", "_f1_") if "_f0_" in cid else cid.replace("_f1_", "_f0_")


def _rebind(rec, cid):
    """A copy of `rec` whose binding candidate is `cid` (the record otherwise untouched)."""
    b = copy.deepcopy(rec)
    _binding(b)["candidate"] = cid
    return b


def test_the_binding_candidate_may_change_between_equal_margin_flip_variants():
    a = arch("D02")                                                     # archived: a090_f0 binds, a090_f1 has the same place margin
    cid, other = _binding(a)["candidate"], _flip(_binding(a)["candidate"])
    assert other != cid and EQ.variant_of(other)[0] == EQ.variant_of(cid)[0] and other in EQ.tied_set(a["e0"])
    v = EQ.classify(a, _rebind(a, other))
    assert v["class"] == "A" and v["binding"]["relation"] == "tied variant"   # the argmin flipped between two equal variants
    assert EQ.classify(a, copy.deepcopy(a))["binding"]["relation"] == "identical"


def test_the_binding_candidate_may_change_between_equal_margin_tilt_variants():
    a = arch("D09")                                                     # archived: t+00 binds; t-10, t+10 and the flip have the same grasp margin
    cid, phase = _binding(a)["candidate"], _binding(a)["phase"]
    assert cid == "a090_f0_o+00_h+06_t+00" and phase == "grasp"
    assert EQ.tied_set(a["e0"]) == sorted([cid, "a090_f1_o+00_h+06_t+00", "a090_f0_o+00_h+06_t+10", "a090_f0_o+00_h+06_t-10"])
    for other in ("a090_f0_o+00_h+06_t-10", "a090_f0_o+00_h+06_t+10", "a090_f1_o+00_h+06_t+00"):
        v = EQ.classify(a, _rebind(a, other))
        assert v["class"] == "A" and v["identity_differs"] == [] and v["binding"]["relation"] == "tied variant", other
        assert EQ.classify(_rebind(a, other), a)["class"] == "A"       # symmetric


def test_a_different_grasp_is_never_a_tie_even_with_an_equal_margin():
    a = arch("D09")
    cid, phase = _binding(a)["candidate"], _binding(a)["phase"]
    for token, repl in (("a090_", "a000_"), ("_h+06", "_h+08"), ("_o+00", "_o+01")):   # another axis, height, offset
        assert token in cid
        other = cid.replace(token, repl)
        b = _rebind(a, other)
        for rec in (a, b):                                              # the other grasp exists in both and has EXACTLY the binding margin and limiter
            c = _cm(rec).get(other)
            if c is None:
                c = {**copy.deepcopy(_cm(rec)[cid]), "id": other}
                rec["e0"]["slack"]["candidates"].append(c)
            c[f"{phase}_m"], c[f"{phase}_by"] = _cm(rec)[cid][f"{phase}_m"], list(_cm(rec)[cid][f"{phase}_by"])
        v = EQ.classify(a, b)
        assert v["class"] == "C" and "binding_candidate" in v["identity_differs"] and v["binding"]["relation"] == "different", token
        assert other not in EQ.tied_set(a["e0"])
    assert EQ.variant_of("b090_f0_o+00_h+06_t+00") is None and EQ.variant_of(None) is None and EQ.variant_of("a090_f0_o+00_h+06_t+00_x") is None


def test_a_variant_limited_by_another_neighbour_or_part_is_not_a_tie():
    a = arch("D09")
    cid, phase, other = _binding(a)["candidate"], _binding(a)["phase"], "a090_f0_o+00_h+06_t-10"
    for by in (["another", "hand"], ["ice_cube_l", "body"]):           # the same margin, another limiting neighbour or part
        b = _rebind(a, other)
        _cm(b)[cid][f"{phase}_by"] = by                                 # in the capture the archived candidate is limited elsewhere
        v = EQ.classify(a, b)
        assert v["class"] == "C" and v["identity_differs"] == ["binding_candidate"], by
    for field, key in (("neighbour", "binding_neighbour"), ("part", "binding_part"), ("phase", "binding_phase")):
        b = _rebind(a, other)                                           # the decision's own neighbour, part or phase changed
        _binding(b)[field] = "another"
        assert key in EQ.classify(a, b)["identity_differs"]
    b = _rebind(a, other)                                               # another feasibility verdict is never an equivalent refusal
    b["e0"]["slack"]["feasible"] = True
    assert "feasible" in EQ.classify(a, b)["identity_differs"]


def test_variants_with_unequal_margins_are_not_a_tie():
    a = arch("D09")
    cid, phase, other = _binding(a)["candidate"], _binding(a)["phase"], "a090_f0_o+00_h+06_t-10"
    assert EQ.VARIANT_TIE_M == 1e-6                                      # a within-record tie bound, far below any between-capture bound
    b = _rebind(a, other)
    _cm(b)[cid][f"{phase}_m"] += 2e-6                                   # in the capture the two variants are 2 um apart
    v = EQ.classify(a, b)
    assert v["class"] == "C" and v["identity_differs"] == ["binding_candidate"]
    b = _rebind(a, other)
    _cm(b)[cid][f"{phase}_m"] += 0.5 * EQ.VARIANT_TIE_M                  # inside the tie bound: still tied
    assert cls(a, b) == "A"


def test_variants_tied_in_only_one_capture_are_not_equivalent():
    a0 = arch("D09")
    cid, phase, other = _binding(a0)["candidate"], _binding(a0)["phase"], "a090_f0_o+00_h+06_t-10"
    a = copy.deepcopy(a0)
    _cm(a)[other][f"{phase}_m"] += 0.0005                               # NOT tied in the archive record
    b = _rebind(a0, other)                                              # tied in the capture
    assert cid in EQ.tied_set(b["e0"]) and other not in EQ.tied_set(a["e0"])
    assert EQ.classify(a, b)["identity_differs"] == ["binding_candidate"]
    assert EQ.classify(b, a)["identity_differs"] == ["binding_candidate"]   # whichever record is the archive


def test_missing_candidate_evidence_is_never_a_tie():
    a = arch("D09")
    cid, phase, other = _binding(a)["candidate"], _binding(a)["phase"], "a090_f0_o+00_h+06_t-10"
    b = _rebind(a, None)
    assert cls(a, b) == "C" and EQ.tied_set(b["e0"]) == []
    for breaker in ("no_margin", "no_by", "nan", "no_phase", "bad_id"):
        b = _rebind(a, other)
        if breaker == "no_margin":
            _cm(b)[cid].pop(f"{phase}_m")                               # the archived candidate was not evaluated in the capture
        elif breaker == "no_by":
            _cm(b)[other].pop(f"{phase}_by")
        elif breaker == "nan":
            _cm(b)[other][f"{phase}_m"] = math.nan
        elif breaker == "no_phase":
            _binding(b)["phase"] = None
        else:
            _binding(b)["candidate"] = "a090_f0_o+00_h+06"
        assert "binding_candidate" in EQ.classify(a, b)["identity_differs"], breaker
    b = _rebind(a, other)                                               # the variant is absent from the archive's candidates
    a2 = copy.deepcopy(a)
    a2["e0"]["slack"]["candidates"] = [c for c in a2["e0"]["slack"]["candidates"] if c["id"] != other]
    assert "binding_candidate" in EQ.classify(a2, b)["identity_differs"]   # (the candidate id list differs as well)
    b = _rebind(a, other)
    b["e0"]["slack"]["candidates"] = None
    assert cls(a, b) == "C"


def test_a_tied_variant_does_not_widen_the_geometric_envelopes():
    """The tie is a within-record equality; the between-capture geometry is judged by ENVELOPE and OUTER as before."""
    a = arch("D09")
    other = "a090_f0_o+00_h+06_t-10"
    b = _rebind(a, other)
    b["e0"]["st"][1][2] += 0.05                                         # 50 mrad: beyond the A bound, inside OUTER
    v = EQ.classify(a, b)
    assert v["class"] == "B" and v["beyond_envelope"] == ["est_yaw_rad"]
    b = _rebind(a, other)
    b["e0"]["st"][1][2] += 0.12                                         # 120 mrad: outside the outer validity envelope
    v = EQ.classify(a, b)
    assert v["class"] == "C" and v["identity_differs"] == [] and any("est_yaw_rad" in w for w in v["outside_validity"])
    b = _rebind(a, other)
    b["e0"]["st"][0][0] += 0.006                                        # 6 mm
    assert EQ.classify(a, b)["class"] == "C"
    b = _rebind(a, other)
    b["e0"]["slack"]["geometry_m"] = abs(b["e0"]["slack"]["geometry_m"])   # the refusal mechanism (margin sign) changed
    assert any("refusal mechanism" in w for w in EQ.classify(a, b)["outside_validity"])


def test_the_tie_rule_is_read_by_archive_matching_only():
    """No execution, safety, planning, attribution, restoration or credit path reads the tie rule: outside p1b_equiv
    nothing names it, and inside it only `classify` calls it."""
    names = ("binding_candidate_equivalent", "tied_set", "variant_of", "VARIANT_TIE_M")
    for f in sorted(P1B.glob("p1b_*.py")) + sorted((P1B.parent / "p1a").glob("*.py")):
        if f.name in ("p1b_equiv.py", "p1b_equiv_retro.py", "p1b_q0_mutations.py", "p1b_mutations.py"):   # the criterion, its report, the mutants
            continue
        assert not any(n in f.read_text() for n in names), f.name
    src = (P1B / "p1b_equiv.py").read_text()
    assert src.count("binding_candidate_equivalent(") == 2             # its definition and the one call in classify
    a = arch("D09")                                                     # exact matching among arms and across rounds is untouched
    assert RD.match_key is not None and "tied" not in (P1B / "p1b_rounds.py").read_text() and "tied" not in (P1B / "p1b_adjudicate.py").read_text()
    assert EQ.classify(a, _rebind(a, "a090_f0_o+00_h+06_t-10"))["binding"]["tied_set_archive"] == EQ.tied_set(a["e0"])


def test_class_B_is_bounded_by_the_outer_validity_envelope():
    a = arch()
    for k, edit in (("est_pos_m", lambda e0: e0["st"][0].__setitem__(0, e0["st"][0][0] + EQ.OUTER["est_pos_m"] + 0.0005)),
                    ("est_yaw_rad", lambda e0: e0["st"][1].__setitem__(2, e0["st"][1][2] + EQ.OUTER["est_yaw_rad"] + 0.01)),
                    ("obstacle_size_m", lambda e0: e0["obstacles"][0].__setitem__(2, e0["obstacles"][0][2] + EQ.OUTER["obstacle_size_m"] + 0.001)),
                    ("radius_m", lambda e0: e0["rad"].__setitem__(0, e0["rad"][0] + EQ.OUTER["radius_m"] + 0.001)),
                    ("target_pos_m", lambda e0: e0["target"].__setitem__(1, e0["target"][1] + EQ.OUTER["target_pos_m"] + 0.001))):
        b = copy.deepcopy(a)
        edit(b["e0"])
        v = EQ.classify(a, b)
        assert v["class"] == "C" and v["identity_differs"] == [] and any(k in w for w in v["outside_validity"]), (k, v["why"])
    assert all(EQ.OUTER[k] > EQ.ENVELOPE[k] for k in EQ.OUTER) and set(EQ.OUTER) == set(EQ.ENVELOPE) - {"refusal_margin_m"}
    b = copy.deepcopy(a)                                                # just inside the outer envelope: B, not C
    b["e0"]["st"][0][0] += EQ.OUTER["est_pos_m"] - 0.0005
    assert cls(a, b) == "B"


def test_validity_needs_object_correspondence_finite_geometry_and_the_same_refusal_mechanism():
    a = arch()
    b = copy.deepcopy(a)
    b["e0"]["st"][0][0] = float("nan")
    assert any("geometry" in w for w in EQ.classify(a, b)["outside_validity"])
    b = copy.deepcopy(a)
    b["e0"]["rad"][0] = 0.0
    assert any("geometry" in w for w in EQ.classify(a, b)["outside_validity"])
    b = copy.deepcopy(a)                                                # two objects exchanged: each is nearest to the other's archived pose
    b["e0"]["st"][0], b["e0"]["st"][1] = b["e0"]["st"][1], b["e0"]["st"][0]
    assert any("object correspondence" in w for w in EQ.classify(a, b)["outside_validity"])
    b = copy.deepcopy(a)                                                # the refused move would now pass: not the archived refusal
    b["e0"]["slack"]["geometry_m"] = 0.0002
    v = EQ.classify(a, b)
    assert v["class"] == "C" and any("refusal mechanism" in w for w in v["outside_validity"])
    b = copy.deepcopy(a)
    b["e0"]["slack"]["geometry_m"] = None
    assert any("refusal mechanism" in w for w in EQ.classify(a, b)["outside_validity"])


def test_an_unmatched_obstacle_is_reported_explicitly_and_bounded():
    a = arch("D01")                                                     # the refusal's neighbour is an object, not an obstacle
    b = copy.deepcopy(a)
    b["e0"]["obstacles"].append([-0.0519, -0.1140, 0.0245])             # the stale obstacle the REP captures carried
    v = EQ.classify(a, b)
    assert v["class"] == "B" and v["beyond_envelope"] == ["unmatched_obstacle"]
    (u,) = v["unmatched_obstacles"]
    assert u["in"] == "capture only" and u["radius_m"] == 0.0245 and u["gap_to_refused_target_m"] > 0.1 and u["nearest_object"] is not None
    (w,) = EQ.classify(b, a)["unmatched_obstacles"]
    assert w["in"] == "archive only"                                    # a missing obstacle is reported the same way
    c = copy.deepcopy(b)
    c["e0"]["obstacles"].append([0.3, 0.3, 0.02])
    v = EQ.classify(a, c)
    assert v["class"] == "C" and any("2 unmatched" in x for x in v["outside_validity"])
    a2 = arch("D02")                                                    # here an obstacle IS the refusal's neighbour
    assert EQ.OBSTACLE_NAME in (_binding(a2)["neighbour"], a2["e0"]["blocking_neighbour"])
    b2 = copy.deepcopy(a2)
    b2["e0"]["obstacles"].append([0.3, 0.3, 0.02])
    v = EQ.classify(a2, b2)
    assert v["class"] == "C" and any("mechanism cannot be confirmed" in x for x in v["outside_validity"])
    sv = EQ.stage_verdict({"x": EQ.classify(a, b)}, ["x"])
    assert sv["ok"] and sv["flagged_B"] == ["x"] and sv["a_only"] == [] and sv["B_detail"]["x"]["unmatched_obstacles"]


def test_physical_trajectory_divergence_is_C_and_a_small_timing_difference_is_not():
    a = arch()
    assert a["episode"]["moves"]
    for edit in (lambda ep: ep["moves"][0].update(grasped=not ep["moves"][0].get("grasped")),
                 lambda ep: ep["moves"][0].update(candidate="another"),
                 lambda ep: ep["moves"].pop(),
                 lambda ep: ep["plans"].append({"action": "replan"}),
                 lambda ep: ep.update(event={"kind": "other", "moved": []})):
        b = copy.deepcopy(a)
        edit(b["episode"])
        assert cls(a, b) == "C"
    for d, want in ((EQ.STEPS_SPENT_MAX, "A"), (-EQ.STEPS_SPENT_MAX, "A"), (EQ.STEPS_SPENT_MAX + 1, "C")):
        b = copy.deepcopy(a)
        b["e0"]["steps_spent"] += d
        v = EQ.classify(a, b)
        assert v["class"] == want and (want == "A" or v["identity_differs"] == ["steps_spent"]), d
    b = copy.deepcopy(a)
    b["e0"]["steps_spent"] = None                                       # an unknown step count never passes
    assert cls(a, b) == "C"


def test_a_missing_capture_is_D_without_replacement_and_stops_only_below_the_usable_minimum():
    a = arch()
    assert cls(None, a) == "D" and cls(a, None) == "D"
    row = T.export_row({"key": KEY["D06"], "list_index": 0})
    assert EQ.record(row, "export") is not None and EQ.record(row, "refusal") is None
    del row["episode"]
    assert EQ.record(row, "export") is None
    keys = [KEY["D01"], KEY["D06"], KEY["D09"]]
    v = PI.capture_verdicts([T.export_row({"key": k, "list_index": i}) for i, k in enumerate(keys[:2])] +
                            [{"key": keys[1], "list_index": 1, "branches": {"capture": "failed"}}])
    assert v[keys[0]]["class"] == "A" and v[keys[1]]["class"] == "D"   # captured twice: neither copy is chosen
    sv = EQ.stage_verdict(v, keys)
    assert not sv["ok"] and sv["classes"][keys[2]] == "D" and any(keys[2] in s and "no row" in s for s in sv["stop"])
    assert sv["retained"] == [keys[0]]                                  # no case drawn in place of the missing ones
    sv = EQ.stage_verdict({**v, "elsewhere@clean": {"class": "A"}}, keys)
    assert any("a row for no expected case" in s for s in sv["stop"])
    # the core's treatment (the user 2026-12-21): an unreproduced or different refusal stops nothing by itself; a case
    # captured twice does (integrity), and so does a development panel that cannot reach its predeclared usable minimum
    dev = [e["key"] for e in PI.panels()["panels"]["development"]]
    lost = lambda n: [{"key": k, "list_index": i, "branches": {"capture": {"index": None}}} for i, k in enumerate(dev[:n])]   # noqa: E731
    allowed = len(dev) - PI.MIN_USABLE["development"]
    assert PI.MIN_USABLE == {"development": 12, "regression": 4, "unexposed": 13} and allowed == 3
    assert PI.capture_stop(lost(1)) is None and PI.capture_stop(lost(allowed)) is None
    stop = PI.capture_stop(lost(allowed + 1))
    assert stop is not None and "below the predeclared minimum (12 of 15)" in stop and all(k in stop for k in dev[:4])
    assert "captured more than once" in str(PI.capture_stop(lost(1) + lost(1)))
    sv = PI.export_verdict([T.export_row(e) for e in PI.panels()["panels"]["development"][1:]] + lost(1))
    up = sv["usable_panel"]
    assert up["met"] and (up["usable"], up["expected"], up["minimum"]) == (14, 15, 12) and list(up["no_historical_credit"]) == [dev[0]]
    assert up["no_historical_credit"][dev[0]]["class"] == "D" and sv["historical_credit"][dev[0]] is False and sv["historical_credit"][dev[1]] is True
    assert not sv["ok"] and sv["classes"][dev[0]] == "D"                # the historical verdict is kept and reported; it no longer decides the stage
    up = PI.export_verdict([T.export_row(e) for e in PI.panels()["panels"]["development"][4:]] + lost(4))["usable_panel"]
    assert not up["met"] and up["usable"] == 11
    up = PI.export_verdict([T.export_row(e) for e in PI.panels()["panels"]["development"][1:]])["usable_panel"]   # a case with no row at all
    assert up["usable"] == 14 and up["no_historical_credit"][dev[0]] == {"class": "no row", "why": ["no capture row"]}


def test_a_B_case_is_retained_and_flagged_and_a_C_case_stops():
    a = arch()
    b = copy.deepcopy(a)
    b["e0"]["st"][0][0] += 0.003
    c = copy.deepcopy(a)
    c["e0"]["moves_left"] -= 1
    sv = EQ.stage_verdict({"x": EQ.classify(a, a), "y": EQ.classify(a, b)}, ["x", "y"])
    assert sv["ok"] and sv["retained"] == ["x", "y"] and sv["flagged_B"] == ["y"] and sv["a_only"] == ["x"]   # the sensitivity panel
    sv = EQ.stage_verdict({"x": EQ.classify(a, a), "y": EQ.classify(a, c)}, ["x", "y"])
    assert not sv["ok"] and sv["retained"] == ["x"] and any(s.startswith("y: C") for s in sv["stop"])


def test_an_unexposed_case_is_only_checked_for_reproduction():
    row = T.export_row({"key": "not_a_p1a_case@clean", "list_index": 99})
    assert PI.capture_verdicts([row], archive={})["not_a_p1a_case@clean"]["class"] == "N"
    row = {"key": "not_a_p1a_case@clean", "list_index": 99, "branches": {"capture": "no refusal"}}
    assert PI.capture_verdicts([row], archive={})["not_a_p1a_case@clean"]["class"] == "D"
    assert PI.capture_stop([row], archive={}) is None                   # reported; `completeness` leaves the round incomplete


# ------------------------------------------------------------------ exact matching is untouched by any tolerance
def _run(digest, r="1"):
    return {"seed": None if r == "1" else 7, "start_digest": digest, "restore_ok": True}


def test_within_experiment_matching_stays_exact_whatever_the_archive_class():
    a = arch()
    b = copy.deepcopy(a)
    b["e0"]["st"][0][0] += 0.0001
    assert cls(a, b) == "A"                                             # the archive tolerance identifies the refusal ...
    c0, same, other = _run("s" * 64), _run("s" * 64), _run("t" * 64)
    assert AJ.identity_problems(same, c0, "1") == []                   # ... the arms still need the identical start
    assert any("start digest" in w for w in AJ.identity_problems(other, c0, "1"))
    assert RD.match_key(other, c0, "1") is None


def test_no_revision_credit_from_two_independently_captured_states():
    parent = {"cases": {"D06": {"match": {"1": "start-from-capture-A"}, "outcome": {"1": [True, False, 0, 2]}}}}
    child = {"cases": {"D06": {"match": {"1": "start-from-capture-B"}, "outcome": {"1": [True, True, 3, 0]}}}}
    m = PI.matched_change(child, parent)
    assert m["matched_repeats"] == 0 and m["improved"] == [] and m["unmatched"] == ["D06/r1", "D06/r2", "D06/r3"]
    child["cases"]["D06"]["match"]["1"] = "start-from-capture-A"
    assert PI.matched_change(child, parent)["improved"] == ["D06/r1"]  # only the identical start is compared


def test_two_bit_identical_cross_process_captures_still_have_different_start_digests():
    """REP finding: the object-graph digest differs across processes even when physics is bit-identical, so a
    cross-round match key never holds across processes (safe: unmatched, never credited)."""
    def at_s(r, li):
        for f in sorted((EVIDENCE / f"roundrep{r}").glob("w*_DIAG.json.gz")):
            d = json.loads(gzip.open(f, "rt").read())
            if str(d["list_index"]) == str(li):
                return d["at_S"]
    li = next(e["list_index"] for e in Q.dev_panel() if e["case"] == "D03")
    xa, xb = at_s("a", li), at_s("b", li)
    assert xa["parts"]["physics"] == xb["parts"]["physics"] and xa["parts"]["rng"] == xb["parts"]["rng"]
    assert xa["parts"]["graph"] != xb["parts"]["graph"] and xa["hash"] != xb["hash"]
    assert any("start digest" in w for w in AJ.identity_problems(_run(xa["hash"]), _run(xb["hash"]), "1"))


# ------------------------------------------------------------------ the diagnostic's measurements
def _cases():
    import p1b_rep_analysis as RA
    return RA.load(out_dir=EVIDENCE)


def _rec(r):
    return None if r is None else {"e0": r["runtime"]["e0"], "episode": r["episode"]}


def test_the_diagnostic_captures_classify_as_measured():
    cases = _cases()
    assert len(cases) == 15 and all(v[l] is not None for v in cases.values() for l in ("archive", "A", "B"))
    want = {("archive", "A"): {"D01": "B"}, ("archive", "B"): {"D01": "B", "D06": "B", "D09": "B", "D14": "B"},
            ("A", "B"): {"D06": "B", "D09": "B", "D14": "B"}}
    for (x, y), not_a in want.items():
        got = {c: cls(_rec(v[x]), _rec(v[y])) for c, v in cases.items()}
        assert {c: k for c, k in got.items() if k != "A"} == not_a, (x, y, got)
    v = EQ.classify(_rec(cases["D09"]["archive"]), _rec(cases["D09"]["B"]))     # D09's second mode: a tied tilt variant binds
    assert v["class"] == "B" and v["identity_differs"] == [] and v["beyond_envelope"] == ["est_yaw_rad", "refusal_margin_m"]
    assert v["binding"]["relation"] == "tied variant" and v["binding"]["tied_set_archive"] == v["binding"]["tied_set_capture"]
    assert len(v["binding"]["tied_set_archive"]) == 4 and 0.05 < v["metrics"]["est_yaw_rad"] < 0.06 and 0.0035 < v["metrics"]["refusal_margin_m"] < 0.004
    assert _binding(_rec(cases["D09"]["archive"]))["candidate"].endswith("_t+00") and _binding(_rec(cases["D09"]["B"]))["candidate"].endswith("_t-10")
    assert cls(_rec(cases["D09"]["archive"]), _rec(cases["D09"]["A"])) == "A"   # D09's first mode is the archive's
    for c in ("D02", "D11"):                                            # the genuine flip ties stay A
        assert {_binding(_rec(cases[c][l]))["candidate"] for l in ("archive", "A", "B")} == {_binding(_rec(cases[c]["archive"]))["candidate"],
                                                                                           _flip(_binding(_rec(cases[c]["archive"]))["candidate"])}
    (u,) = EQ.classify(_rec(cases["D01"]["archive"]), _rec(cases["D01"]["A"]))["unmatched_obstacles"]
    assert u["in"] == "capture only" and u["gap_to_refused_target_m"] > 0.12       # the stale obstacle, far from the refused move
    sv = EQ.stage_verdict({KEY[c]: EQ.classify(_rec(v["archive"]), _rec(v["A"])) for c, v in cases.items()}, list(KEY.values()))
    assert sv["ok"] and len(sv["retained"]) == 15 and sv["flagged_B"] == [KEY["D01"]] and len(sv["a_only"]) == 14
    sv = EQ.stage_verdict({KEY[c]: EQ.classify(_rec(v["archive"]), _rec(v["B"])) for c, v in cases.items()}, list(KEY.values()))
    assert sv["ok"] and len(sv["retained"]) == 15 and sv["flagged_B"] == sorted(KEY[c] for c in ("D01", "D06", "D09", "D14")) and len(sv["a_only"]) == 11
    worst = {k: max(EQ.classify(_rec(v["archive"]), _rec(v[l]))["metrics"][k] for v in cases.values() for l in ("A", "B")) for k in EQ.OUTER}
    assert all(worst[k] <= 0.76 * EQ.OUTER[k] for k in EQ.OUTER), worst   # every observation is well inside the outer envelope


def test_q0_attempt_1s_D01_capture_is_A_under_the_criterion():
    row = json.loads((P1B / "q0_evidence/run1_export_stopped/roundq0e/w00_P1A.jsonl").read_text().splitlines()[0])
    assert row["key"] == KEY["D01"] and cls(arch("D01"), EQ.record(row, "export")) == "A"


def test_the_recognition_gate_accepts_every_capture_and_separates_the_cases():
    cases = _cases()
    st = {c: {l: v[l]["runtime"]["e0"]["st"] for l in ("archive", "A", "B")} for c, v in cases.items()}
    for c in cases:
        for d in cases:
            for lab in ("archive", "A", "B"):
                assert EQ.recognises(st[c][lab], st[d]["archive"]) is (c == d), (c, d, lab)


def test_the_agent_evidence_comes_only_from_the_round0_capture_never_the_archive():
    import p1b_evidence as EV
    exp = T.export_row({"key": KEY["D06"], "list_index": 0})
    exp["branches"]["export"]["runtime"]["e0"]["slack"]["geometry_m"] = -0.0011
    lib = exp["branches"]["export"]["library"]["arms"]
    lib["B1"]["decision"]["plan"] = {"action": "ABSTAIN", "reason": "recomputed here", "steps": []}
    lib["B1"]["decision"]["available"] = False
    lib["B3"] = {"missing": "not recomputed on this capture: RuntimeError: x"}
    del lib["C2"]
    b = PI.bundle_row(exp)
    rf = b["branches"]["refusal"]
    assert rf["runtime"]["e0"]["slack"]["geometry_m"] == -0.0011 and rf["aliases"] == {} and set(rf["runs"]) == {"C1", "C2", "B1", "B3", "B13"}
    bundles = {c: EV.bundle(b, "D06", c) for c in EV.CONDITIONS}
    for c, bu in bundles.items():                                       # the same rule in both conditions
        dec = bu["shared"]["library_decisions_at_S"]
        assert dec["B1"]["reason"] == "recomputed here" and dec["B1"]["available"] is False
        assert dec["B3"] == {"missing": True, "why": "not recomputed on this capture: RuntimeError: x"}
        assert dec["C2"]["missing"] is True and set(dec) == {"C1", "C2", "B1", "B3", "B13"}
    assert bundles["B_ordinary_logs"]["shared"] == bundles["C_structured_evidence"]["shared"]
    assert sorted(bundles["C_structured_evidence"]["structured"]["library_overview"]["missing"]) == ["B3", "C2"]
    archive_plan = T._ARCH[KEY["D06"]]["branches"]["refusal"]["runs"]["B1"]["1"]["decision"].get("plan")
    assert archive_plan != lib["B1"]["decision"]["plan"]               # the archive's decision is not what the agent is shown
    bare = T.export_row({"key": KEY["D06"], "list_index": 0})
    del bare["branches"]["export"]["library"]                           # nothing recomputed: every arm missing, no archive stand-in
    dec = EV.bundle(PI.bundle_row(bare), "D06", "B_ordinary_logs")["shared"]["library_decisions_at_S"]
    assert all(d == {"missing": True, "why": "not recomputed on this capture"} for d in dec.values()) and len(dec) == 5
    with pytest.raises(RuntimeError, match="no round-0 capture"):
        PI.bundle_row({"key": KEY["D06"], "branches": {}})
    import inspect
    assert "GA.rows" not in inspect.getsource(PI.build_sessions) and "archive" not in inspect.signature(PI.bundle_row).parameters


def test_the_retrospective_classification_of_every_historical_capture_is_recorded_and_has_no_C_or_D():
    """Q0 attempt 3's record (its criterion, the margin-difference gate included) is preserved unchanged; attempt 4's
    record is what the present criterion computes on the same captures, attempt 3's export and the D09 diagnostic."""
    import hashlib
    import p1b_equiv_retro as RT
    saved = json.loads((P1B / "p1b_equiv_retro.json").read_text())
    assert hashlib.sha256((P1B / "p1b_equiv_retro.json").read_bytes()).hexdigest() == dict(
        (x.split("  ")[1], x.split("  ")[0]) for x in (P1B / "P1B_Q0_ATT3_FREEZE.sha256").read_text().splitlines())[
            "docs/scale001/m10/ddce/att3/p1b/p1b_equiv_retro.json"]    # as attempt 3 froze it
    assert saved["criterion"]["OUTER"]["refusal_margin_m"] == 0.005
    before = (P1B / RT.OUT_NAME).read_bytes()
    RT.main()
    assert RT.OUT_NAME == "p1b_equiv_retro_att4.json" and (P1B / RT.OUT_NAME).read_bytes() == before   # the committed record is what the code computes
    new = json.loads(before)
    assert "refusal_margin_m" not in new["criterion"]["OUTER"] and new["criterion"]["ENVELOPE"]["refusal_margin_m"] == 0.0015
    assert all(n["C"] == 0 and n["D"] == 0 for n in new["counts"].values())
    assert {k: new["counts"][k] for k in saved["counts"]} == saved["counts"]   # no earlier class changes: the gate bound nothing there
    assert new["counts"]["q0_attempt3_export_vs_archive"] == {"A": 7, "B": 2, "C": 0, "D": 0} and new["classes"]["q0_attempt3_export_vs_archive"]["D09"] == "B"
    assert new["counts"]["d09_diagnostic_vs_archive"] == {"A": 2, "B": 8, "C": 0, "D": 0}
    three = new["three_classifications"]
    assert all(v["identity_same"] for s in three.values() for v in s.values())
    assert all(v["opportunity_consistent"] is True for n, s in three.items() if n != "q0_attempt1_export_vs_archive" for v in s.values())   # 28 captures
    assert sum(len(s) for n, s in three.items() if n != "q0_attempt1_export_vs_archive") == 28
    assert three["q0_attempt1_export_vs_archive"]["D01"]["opportunity_consistent"] is None   # attempt 1 did not recompute the library
    assert all(n["C"] == 0 and n["D"] == 0 for n in saved["counts"].values())
    assert saved["counts"]["rep_A_vs_archive"] == {"A": 14, "B": 1, "C": 0, "D": 0} and saved["counts"]["rep_B_vs_archive"] == {"A": 11, "B": 4, "C": 0, "D": 0}
    assert saved["counts"]["q0_attempt2_export_vs_archive"] == {"A": 8, "B": 1, "C": 0, "D": 0} and saved["classes"]["q0_attempt2_export_vs_archive"]["D09"] == "B"
    assert saved["counts"]["p1a_archive_vs_itself"]["A"] == 15 and saved["counts"]["q0_attempt1_export_vs_archive"] == {"A": 1, "B": 0, "C": 0, "D": 0}
    tied = {c for s in saved["tied_variant_cases"].values() for c in s}
    assert tied == {"D02", "D09", "D11"}                                # the only cases whose binding id ever changed, all exact ties


# ================================================================== attempt 4: no margin-difference gate; three classifications
def d09_rows():
    rows = [json.loads(f.read_text().splitlines()[0]) for f in sorted((P1B / "d09_evidence").glob("roundd09_*/w00_P1A.jsonl"))]
    att3 = [json.loads(l) for f in sorted((P1B / "q0_evidence/run3_export_stopped/roundq0e").glob("w*_P1A.jsonl")) for l in f.read_text().splitlines() if l.strip()]
    return rows, next(r for r in att3 if r["key"] == KEY["D09"])


def test_the_original_d09_counterexamples_are_the_same_failure_with_material_variation():
    """Attempt 3 stopped on D09: class C on the 5 mm margin-difference gate alone, at an estimate 3.7 mrad from the
    truth (the archive's was 78.9 mrad off). The same captures under the present criterion."""
    import p1b_gap_analysis as GA
    a_row = GA.rows()[KEY["D09"]]
    a = EQ.record(a_row, "archive")
    rows, att3 = d09_rows()
    far = []
    for r in rows + [att3]:
        v = EQ.classify(a, EQ.record(r, "export"))
        rep = EQ.report(v, EQ.opportunity(EQ.availability(a_row, "archive"), EQ.availability(r, "export")))
        assert v["class"] in EQ.RETAINED and v["identity_differs"] == [] and v["outside_validity"] == []
        assert rep["A_failure_identity"]["same"] and rep["C_opportunity"]["consistent"] is True and rep["C_opportunity"]["changed"] == []
        gx, gy = v["metrics"]["refusal_margin"]
        assert gx < 0 and gy < 0                                        # the same refusal mechanism: an infeasible move, both times
        if v["metrics"]["refusal_margin_m"] > 0.005:
            far.append(r)
            assert v["class"] == "B" and rep["B_variation"]["level"] == "material" and "refusal_margin_m" in rep["B_variation"]["beyond_envelope"]
            assert rep["B_variation"]["deviations"]["refusal_margin_m"] == v["metrics"]["refusal_margin_m"]   # still measured and recorded
            assert v["metrics"]["est_yaw_rad"] <= EQ.OUTER["est_yaw_rad"]
    assert len(far) == 3 and att3 in far                                # the two diagnostic captures and attempt 3's own: the former class C


def test_a_more_accurate_observation_outside_the_previous_margin_envelope_is_not_a_different_failure():
    a = arch("D09")
    g = a["e0"]["slack"]["geometry_m"]
    assert g < 0
    for shift in (0.0051, 0.008, 0.020, 0.200):                         # beyond the former 5 mm gate, by any amount, the sign kept
        b = copy.deepcopy(a)
        b["e0"]["slack"]["geometry_m"] = g - shift
        v = EQ.classify(a, b)
        assert v["class"] == "B" and v["beyond_envelope"] == ["refusal_margin_m"] and v["outside_validity"] == [], shift
        assert v["metrics"]["refusal_margin_m"] == pytest.approx(shift) and v["metrics"]["refusal_margin"] == [g, g - shift]
        rep = EQ.report(v, None)
        assert rep["A_failure_identity"]["same"] and rep["B_variation"]["level"] == "material" and rep["C_opportunity"] is None
    b = copy.deepcopy(a)
    b["e0"]["slack"]["geometry_m"] = g - 0.0014                         # inside the reporting bound: ordinary variation
    assert cls(a, b) == "A" and EQ.report(EQ.classify(a, b), None)["B_variation"]["level"] == "ordinary"
    assert "refusal_margin_m" not in EQ.OUTER and EQ.ENVELOPE["refusal_margin_m"] == 0.0015
    b = copy.deepcopy(a)                                                # the pose bounds are untouched by the removal
    b["e0"]["slack"]["geometry_m"] = g - 0.008
    b["e0"]["st"][0][2] += EQ.OUTER["est_yaw_rad"] + 0.01
    assert cls(a, b) == "C"


def test_a_changed_failure_mechanism_is_still_a_different_failure():
    a = arch("D09")
    g = a["e0"]["slack"]["geometry_m"]
    edits = {"the margin changes sign (the move became feasible in geometry)": lambda e0, ep: e0["slack"].update(geometry_m=abs(g)),
             "the margin changes kind": lambda e0, ep: e0["slack"].update(geometry_m=None),
             "another refused object": lambda e0, ep: e0.update(object=(e0["object"] + 1) % len(e0["st"])),
             "another refusal reason": lambda e0, ep: e0["deployed_replan"].update(reason="another reason"),
             "another decision": lambda e0, ep: e0["deployed_replan"].update(action="SELECT"),
             "another binding neighbour": lambda e0, ep: e0["sensitivity"]["clearance_binding"].update(neighbour="another"),
             "another binding phase": lambda e0, ep: e0["sensitivity"]["clearance_binding"].update(phase="other"),
             "another binding part": lambda e0, ep: e0["sensitivity"]["clearance_binding"].update(part="another"),
             "another blocking set": lambda e0, ep: e0["sensitivity"].update(blocking=["another"]),
             "an untied binding candidate": lambda e0, ep: e0["sensitivity"]["clearance_binding"].update(candidate="a0_f0_o+99_h+0_t+0"),
             "another move budget": lambda e0, ep: e0.update(moves_left=e0["moves_left"] - 1),
             "another target": lambda e0, ep: e0["target"].__setitem__(0, e0["target"][0] + EQ.OUTER["target_pos_m"] + 0.001),
             "another task state": lambda e0, ep: ep["moves"].append({"object": 0, "candidate": "x", "buffer": False, "complete": True, "grasped": True})}
    for name, edit in edits.items():
        b = copy.deepcopy(a)
        edit(b["e0"], b["episode"])
        v = EQ.classify(a, b)
        rep = EQ.report(v, EQ.opportunity({k: False for k in EQ.LIBRARY_ARMS}, {k: False for k in EQ.LIBRARY_ARMS}))
        assert v["class"] == "C" and not rep["A_failure_identity"]["same"] and rep["A_failure_identity"]["reproduced"], name
        assert rep["C_opportunity"]["consistent"] is True              # an unchanged library opportunity never repairs the identity
    assert EQ.report(EQ.classify(a, None), None)["A_failure_identity"] == {
        "same": False, "reproduced": False, "class": "D", "differs": [], "outside_validity": [], "binding": None,
        "why": ["the refusal was not reproduced: no captured decision record"]}


def test_a_changed_library_availability_is_reported_and_is_not_a_changed_failure():
    import p1b_branch as GB
    import p1b_gap_analysis as GA
    assert EQ.LIBRARY_ARMS == GB.LIBRARY
    a_row = GA.rows()[KEY["D01"]]
    av = EQ.availability(a_row, "archive")
    assert av == {"C1": False, "C2": False, "B1": True, "B3": False, "B13": True}
    row = T.export_row(next(e for e in Q.dev_panel() if e["case"] == "D01"))
    assert EQ.availability(row, "export") == av
    same = EQ.opportunity(av, EQ.availability(row, "export"))
    assert same["consistent"] is True and same["changed"] == [] and same["unrecorded"] == []
    row["branches"]["export"]["library"]["arms"]["B1"]["decision"]["available"] = False   # B1 is no longer available on the reference
    row["branches"]["export"]["library"]["arms"]["B3"]["decision"]["available"] = True
    opp = EQ.opportunity(av, EQ.availability(row, "export"))
    assert opp["consistent"] is False and opp["changed"] == ["B1", "B3"] and opp["archive"]["B1"] is True and opp["reference"]["B1"] is False
    v = EQ.classify(EQ.record(a_row, "archive"), EQ.record(row, "export"))
    rep = EQ.report(v, opp)
    assert v["class"] == "A" and rep["A_failure_identity"]["same"] and rep["B_variation"]["level"] == "ordinary"   # the identity is decided apart
    assert "does not by itself establish a changed failure mechanism" in opp["note"]
    row["branches"]["export"]["library"]["arms"]["C2"] = {"missing": "not recomputed on this capture"}   # never filled from the archive
    opp = EQ.opportunity(av, EQ.availability(row, "export"))
    assert opp["consistent"] is None and opp["unrecorded"] == ["C2"] and opp["reference"]["C2"] is None and opp["changed"] == ["B1", "B3"]
    assert EQ.availability(None, "export") == {k: None for k in EQ.LIBRARY_ARMS} and EQ.availability({"branches": {}}, "archive")["B1"] is None
    for bad in ("yes", 1, None):                                        # only a recorded boolean is an availability
        row["branches"]["export"]["library"]["arms"]["B1"]["decision"]["available"] = bad
        assert EQ.availability(row, "export")["B1"] is None


def test_the_classifications_read_run_time_records_only():
    """Never simulator truth: neither to classify a capture nor to select or accept a runtime observation."""
    src = (P1B / "p1b_equiv.py").read_text()
    code = "\n".join(l.split("#")[0] for l in src.split('"""')[2::2] for l in l.splitlines())
    assert "truth" not in code and "at_S" not in code and "import" not in code.replace("import math", "").replace("import re", "")
