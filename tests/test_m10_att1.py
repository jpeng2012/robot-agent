"""ATT1 Phase A: agent-side isolation, the frozen action rule, case integrity and the scoring guard. CPU, no network."""
import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ATT1 = Path(__file__).resolve().parents[1] / "docs/scale001/m10/ddce/att1"
sys.path.insert(0, str(ATT1))
import att1_cases as C  # noqa: E402
import att1_schema as S  # noqa: E402
import att1_triage as T  # noqa: E402


class Forbidden(dict):
    def __getitem__(self, k):
        raise AssertionError("arm read a trusted field: " + str(k))

    get = keys = items = values = __iter__ = __contains__ = lambda self, *a: (_ for _ in ()).throw(AssertionError("arm read a trusted field"))


def _all_cases():
    out = C.load("calibration")
    if (ATT1 / "cases_evaluation.jsonl").exists():
        out += C.load("evaluation")
    return out


def test_arms_never_read_privileged_or_reference():
    T.MAJORITY = T.majority_from(C.load("calibration"))
    for c in _all_cases():
        blind = copy.deepcopy(c)
        blind["privileged"], blind["reference"] = Forbidden(), Forbidden()
        for name, arm in T.ARMS.items():
            assert arm(blind) == arm(c), (name, c["id"])


def test_appropriate_rule():
    r = lambda cats, prim, st, ro=(): {"categories": cats, "primary": prim, "status": st, "ruled_out": list(ro)}
    D = lambda *k: S.act(S.DIAGNOSE, k)
    assert S.appropriate(r(["infrastructure"], "infrastructure", "suspected"), S.act("REPAIR_HARNESS"))
    assert not S.appropriate(r(["infrastructure"], "infrastructure", "suspected"), D("infrastructure", "execution"))
    assert S.appropriate(r(["perception", "verification"], "perception", "suspected"), S.act("FIX_VERIFIER"))
    assert not S.appropriate(r(["perception", "verification"], "perception", "suspected"), S.act("ACQUIRE_OR_REPAIR_PERCEPTION"))
    assert S.wrong_direction(r(["perception", "verification"], "perception", "suspected"), S.act("ACQUIRE_OR_REPAIR_PERCEPTION"))
    assert S.appropriate(r(["perception"], "perception", "established"), D("perception", "execution", "planning_selection"))
    assert not S.appropriate(r(["perception"], "perception", "established"), D("perception", "execution", "planning_selection", "missing_capability"))
    assert not S.appropriate(r(["perception"], "perception", "established"), S.act("REVISE_SKILL"))
    assert S.appropriate(r(["execution", "perception"], None, "suspected"), S.act("REVISE_SKILL"))
    assert S.appropriate(r([], None, "unknown"), S.act(S.NO_ACTION)) and not S.appropriate(r([], None, "unknown"), S.act("REVISE_SKILL"))


def test_frozen_files_and_case_counts():
    for ln in filter(None, (ATT1 / "frozen.sha256").read_text().split("\n")):
        h, name = ln.split()
        assert hashlib.sha256((ATT1 / name).read_bytes()).hexdigest() == h, name
    cal = C.load("calibration")
    assert len(cal) == 179 and sum(c["family"] == "insertion" for c in cal) == 151 and sum(c["family"] == "stacking" for c in cal) == 28
    assert {c["split"] for c in cal} == {"calibration"}
    if (ATT1 / "cases_evaluation.jsonl").exists():
        ev = C.load("evaluation")
        n = {f: sum(c["family"] == f for c in ev) for f in ("v2", "infrastructure", "handover")}
        assert n == {"v2": 68, "infrastructure": 14, "handover": 6}, n   # 6 failed hand-backs (PROTOCOL.md Appendix A)
        assert not {c["group"] for c in cal} & {c["group"] for c in ev}


def test_no_protected_seed_in_any_case():
    for c in _all_cases():
        for num in map(int, re.findall(r"\d{4,5}", c["id"])):
            assert not C.protected(num), c["id"]


def test_references_follow_the_criteria():
    for c in _all_cases():
        r = c["reference"]
        assert r["criterion"] in ("S", "I", "V", "H", "HB")
        assert (r["status"] == "unknown") == (not r["categories"])
        if r["status"] == "established":
            assert r["criterion"] in ("V", "H") and r["primary"]


def test_evaluation_scoring_refuses_without_go(tmp_path):
    if (ATT1 / "GO.json").exists():
        pytest.skip("go-ahead given")
    p = subprocess.run([sys.executable, str(ATT1 / "att1_score.py"), "evaluation"], capture_output=True, text=True)
    assert p.returncode != 0 and ("GO.json" in p.stderr or "No such file" in p.stderr)


# ---------------------------------------------------------------- amended next-action criterion (PROTOCOL.md Appendix B)
import att1_nextaction as N  # noqa: E402


def _case(cats, prim, st, ro=(), **visible):
    return {"id": "synthetic", "visible": visible, "reference": {"categories": cats, "primary": prim, "status": st, "ruled_out": list(ro)}}


def _rec(kind, cands=(), rules=("4 end code x",), test=None):
    a = S.act(kind, cands)
    if test:
        a["test"] = test
    return {"action": a, "provenance": list(rules)}


def test_amended_examples_acceptable():
    D = S.DIAGNOSE
    est_p = _case(["perception"], "perception", "established")
    assert N.actionable(est_p, _rec("ACQUIRE_OR_REPAIR_PERCEPTION"))                       # B1  supported cause, direct action
    assert N.actionable(est_p, _rec(D, ["perception", "planning_selection"]))              # B2  two candidates: one comparison separates them
    assert N.actionable(est_p, _rec(D, ["perception", "planning_selection", "execution"],  # B3  unresolved, but a concrete test is named
                                    test={"changed": ["perception"]}))
    multi = _case(["perception", "execution"], None, "suspected")
    assert N.actionable(multi, _rec("REVISE_SKILL")) and N.actionable(multi, _rec(D, ["perception", "execution"]))   # B4 multi-cause
    assert N.actionable(_case(["infrastructure"], "infrastructure", "suspected", harness=[{"ended_run": True}]), _rec("REPAIR_HARNESS"))  # B5
    assert N.actionable(_case(["verification", "execution"], "verification", "suspected", declared="done"), _rec("FIX_VERIFIER"))      # B6
    assert N.actionable(_case([], None, "unknown", ["perception"]), _rec(D, ["planning_selection", "execution"]))                     # B7


def test_amended_examples_unacceptable():
    D = S.DIAGNOSE
    est_p = _case(["perception"], "perception", "established")
    assert N.reasons(est_p, _rec(D, ["perception", "planning_selection", "execution"])) == ["not concrete"]            # U1 lists every task category
    assert N.reasons(est_p, _rec(D, ["perception", "planning_selection", "execution"], test={"changed": ["infrastructure"]})) == ["not concrete"]
    assert N.reasons(est_p, _rec("ACQUIRE_OR_REPAIR_PERCEPTION", rules=["majority category of the calibration references"])) == ["no decision-time evidence"]  # U2 right by prior
    assert N.reasons(est_p, _rec("REVISE_SKILL", rules=["default"])) == ["no decision-time evidence", "not relevant to the reference"]
    assert N.reasons(est_p, _rec(D, ["planning_selection", "execution"])) == ["not relevant to the reference"]             # U3 test cannot reach the cause
    infra = _case(["infrastructure"], "infrastructure", "suspected", harness=[{"ended_run": True}])
    assert N.reasons(infra, _rec("REVISE_SKILL")) == ["premature: defect visible", "not relevant to the reference"]   # U4 acquisition after a harness defect
    assert not N.actionable(infra, _rec(D, ["infrastructure", "execution"]))
    ver = _case(["verification", "perception"], "verification", "suspected", declared="done")
    assert "premature: defect visible" in N.reasons(ver, _rec("ACQUIRE_OR_REPAIR_PERCEPTION"))                     # U5 acquisition after a false completion
    unk = _case([], None, "unknown", ["perception"])
    assert N.reasons(unk, _rec(S.NO_ACTION, rules=["x"])) == ["not concrete", "not relevant to the reference"]                                     # U6 no action is not a test
    assert N.reasons(unk, _rec(D, ["perception", "execution", "planning_selection", "missing_capability", "task_understanding"],
                               rules=["undetermined: 0 candidates"])) == ["not concrete", "no decision-time evidence"]   # U7 broad fallback
    assert not N.actionable(unk, _rec(D, ["perception", "execution"], rules=["undetermined: 0 candidates"]))


def test_amended_is_never_more_lenient_on_defects_and_original_kept():
    D = S.DIAGNOSE
    for cats in (["infrastructure"], ["verification", "execution"]):
        c = _case(cats, cats[0], "suspected", harness=[{"ended_run": True}] if cats[0] == "infrastructure" else [], declared="done" if cats[0] == "verification" else None)
        for kind in sorted(S.CAPABILITY_CHANGING) + [D, S.NO_ACTION]:
            r = _rec(kind, ["execution", "perception"] if kind == D else ())
            assert not N.actionable(c, r) and not S.appropriate(c["reference"], r["action"])
    est_p = _case(["perception"], "perception", "established")
    assert S.appropriate(est_p["reference"], S.act(D, ["perception", "planning_selection", "execution"]))   # original rule unchanged (secondary metric)


def test_frozen_arms_reproduce_committed_calibration_records():
    cal = C.load("calibration")
    T.MAJORITY = T.majority_from(cal)
    want = (ATT1 / "triage_calibration.jsonl").read_text().splitlines()
    got = [json.dumps(T.ARMS[a](c), sort_keys=True) for a in ("B0", "B1", "B2", "T1") for c in cal]
    assert got == want


def test_gate_support_code_runs_on_calibration_only():
    import att1_score as SC
    cal = C.load("calibration")
    outs = SC.run_arms(cal, T.majority_from(cal))
    m = {a: SC.metrics(cal, outs[a]) for a in SC.ARMS}
    g = SC.gates(m, cal, outs)
    assert g["G2"]["support"]["infrastructure_groups"] == 0 and g["G2"]["verdict"].endswith("insufficient evaluation support")
    assert g["G2"]["support"]["verification_direction_evaluated"]
    assert g["G4"]["action_correct_accuracy"] == m["T1"]["action_correct_accuracy"] and "G4_original_not_gated" in g and "G4_previous_joint_not_gated" in g
    assert all(g[k]["verdict"].split(",")[0] in ("pass", "fail") for k in ("G1", "G2", "G3", "G4"))


# ---------------------------------------------------------------- R140-B1 decomposition and R140-B2 scorer defects (PROTOCOL.md Appendix C)
def _arm_rec(cat=None, kind="REVISE_SKILL", cands=(), rules=("4 end code x",), status=None):
    a = S.act(kind, cands)
    return {"case": "x", "primary": cat, "status": status or ("hypothesis" if cat else "undetermined"), "action": a, "provenance": list(rules)}


def test_correctness_is_independent_of_provenance_and_keeps_premature_rule():
    est_p = _case(["perception"], "perception", "established")
    prior = _rec("ACQUIRE_OR_REPAIR_PERCEPTION", rules=["majority category of the calibration references"])
    assert N.correct(est_p, prior) and not N.actionable(est_p, prior)            # B0 is credited when its action is right
    ver = _case(["verification", "perception"], "verification", "suspected", declared="done")
    assert not N.correct(ver, _rec("ACQUIRE_OR_REPAIR_PERCEPTION")) and N.correct(ver, _rec("FIX_VERIFIER"))
    infra = _case(["infrastructure"], "infrastructure", "suspected", harness=[{"ended_run": True}])
    assert not N.correct(infra, _rec(S.DIAGNOSE, ["infrastructure", "execution"]))


def test_actionability_classes():
    D = S.DIAGNOSE
    assert N.actionability(S.act("REVISE_SKILL")) == "direct" and N.actionability(S.act(S.NO_ACTION)) == "none"
    assert N.actionability(S.act(D, ["perception", "execution"])) == "narrowed_pair"        # two candidates are not an executable test
    assert N.actionability(S.act(D, ["perception", "execution", "planning_selection"])) == "broad"
    t = S.act(D, ["perception", "execution", "planning_selection"]); t["test"] = {"changed": ["perception"]}
    assert N.actionability(t) == "explicit_test"


def test_grounding_treats_empty_locator_calls_as_no_evidence_for_every_arm():
    empty = dict(_case(["perception"], "perception", "established"), locator={"input": {"calls": []}})
    full = dict(empty, locator={"input": {"calls": [{"end": "returned"}]}})
    b2 = _rec(S.DIAGNOSE, ["perception", "execution", "planning_selection"], rules=["failure_locator undetermined"])
    assert not N.grounded(empty, b2) and N.grounded(full, b2)
    assert N.evidential(b2)                                                        # the previous joint metric is kept unchanged
    assert not N.grounded(empty, _rec("REVISE_SKILL", rules=["5 locator hypothesis moving"])) and N.grounded(empty, _rec("REVISE_SKILL"))
    assert not N.grounded(empty, _rec("REVISE_SKILL", rules=["default"]))


def _toy(n_groups, t1_answers=True, b_answers=False):
    import att1_score as SC
    cases, outs = [], {a: {} for a in SC.ARMS}
    for i in range(n_groups):
        c = {"id": f"c{i}", "group": f"g{i}", "family": "toy", "visible": {}, "locator": {"input": {"calls": []}},
             "reference": {"categories": ["execution"], "primary": "execution", "status": "suspected", "ruled_out": []}}
        cases.append(c)
        for a in SC.ARMS:
            ans = t1_answers if a == "T1" else b_answers
            outs[a][c["id"]] = _arm_rec("execution" if ans else None, "REVISE_SKILL" if ans else S.DIAGNOSE,
                                        () if ans else ("perception", "planning_selection", "missing_capability"))
    return SC, cases, outs


def test_matched_returns_none_on_empty_overlap_and_reports_counts():
    SC, cases, outs = _toy(3, t1_answers=True, b_answers=False)
    r = SC.matched(cases, outs)["B2"]
    assert r["B2_on_T1_answered"] is None and r["T1_on_B2_answered"] is None and r["B2_on_own_answered"] is None
    assert r["T1_on_T1_answered"] == 1.0 and r["n_overlap"] == 0 and r["n_T1_answered"] == 3 and r["n_B2_answered"] == 0


def test_all_pass_requires_support():
    SC, cases, outs = _toy(3, t1_answers=True, b_answers=False)
    m = {a: SC.metrics(cases, outs[a]) for a in SC.ARMS}
    g = SC.gates(m, cases, outs)
    assert g["all_raw_pass"] and not g["all_pass"]                                 # passes on 3 groups are not an overall pass
    assert g["G2"]["verdict"].endswith("verification not evaluated")
    assert SC.gates(m)["all_pass"] is None


def test_bootstrap_excludes_undefined_comparisons():
    SC, cases, outs = _toy(2, t1_answers=True, b_answers=False)
    outs["T1"]["c1"] = _arm_rec(None, S.DIAGNOSE, ("perception", "execution", "planning_selection", "missing_capability"))
    b = SC.bootstrap(cases, outs, n=200, seed=1)
    d = b["T1_minus_strongest_baseline_draws"]["answered_accuracy"]
    assert d["excluded"] + d["valid"] == 200 and d["excluded"] == 200             # baselines never answer: every comparison undefined
    assert b["T1_minus_strongest_baseline"]["answered_accuracy"] is None
    outs["B1"]["c0"] = _arm_rec("perception", "ACQUIRE_OR_REPAIR_PERCEPTION")
    b = SC.bootstrap(cases, outs, n=200, seed=1)
    d = b["T1_minus_strongest_baseline_draws"]["answered_accuracy"]
    assert d["excluded"] > 0 and d["valid"] > 0 and b["T1_minus_strongest_baseline"]["answered_accuracy"][0] >= 1.0   # T1 1.0 vs B1 0.0 when both defined
