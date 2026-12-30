"""ATT2-P1a: evidence isolation, missing evidence, causal order, establish rules, diagnostic-only outputs and the
recorded-data backfill.

CPU only: no simulator, planner or network.
- Tests that need the recorded F060 decisions skip when traces/v2 is absent; set ATT2_TRACES_V2 to a verified
  extraction of the committed archives (docs/v2_f060/results.tar.gz, docs/v2_f059/results.tar.gz) to run them.
- The live checks (tapped vs untapped episodes, runtime dispatch on the V2 host) are deferred to P1b/P2."""
import ast
import copy
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ATT2 = ROOT / "docs/scale001/m10/ddce/att2"
sys.path.insert(0, str(ATT2))
import att2_backfill as B  # noqa: E402
import att2_evidence as A  # noqa: E402

HAVE_DATA = all(p.exists() for p in B.DIAG)
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="recorded F060 decisions not present")

E2_POINT = ("truth", "true_extra", "truth_after", "true_extra_after", "B1", "B2", "B3", "reference", "completeness", "chain", "pose_error")
E2_EPISODE = ("event", "goals_met", "complete", "within_official_horizon")
E2_LOOK = ("error", "harness_clusters", "after_event")
E2_MOVE = ("harness_aimed_at", "harness_aim_error_m", "wrong_object", "pre_grasp_error", "held", "skill_a", "skill_b",
           "achieved_minus_intended", "xy_err_m", "complete", "grasped", "stop")
FORBIDDEN = set(E2_POINT + E2_EPISODE + E2_LOOK + E2_MOVE + ("harness_move_check_on_truth", "harness_plan_on_truth", "outcome"))


# ------------------------------------------------------------------ helpers
class Spy(dict):
    """Records every key read; refuses whole-dict iteration (which would read everything)."""

    def __init__(self, d, log, path=""):
        super().__init__({k: _wrap(v, log, f"{path}/{k}") for k, v in d.items()})
        self.log, self.path = log, path

    def __getitem__(self, k):
        self.log.append(f"{self.path}/{k}")
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        self.log.append(f"{self.path}/{k}")
        return dict.get(self, k, default)

    def __contains__(self, k):                                            # membership checks are reads too (R144 B3)
        self.log.append(f"{self.path}/{k}")
        return dict.__contains__(self, k)

    def _no(self, *a):
        raise AssertionError(f"whole-dict read at {self.path}")

    keys = values = items = __iter__ = _no


def _wrap(v, log, path):
    if isinstance(v, dict):
        return Spy(v, log, path)
    if isinstance(v, list):
        return [_wrap(x, log, f"{path}[]") for x in v]
    return v


def _perturb(o):
    if isinstance(o, bool):
        return not o
    if isinstance(o, (int, float)):
        return o + 1.0
    if isinstance(o, str):
        return "poison"
    if isinstance(o, list):
        return [_perturb(x) for x in o]
    if isinstance(o, dict):
        return {k: _perturb(v) for k, v in o.items()}
    return o


def _poison(x):
    """Every E2 input of one recorded episode perturbed. The move outcome stays: it only selects the move_failed stratum."""
    x = copy.deepcopy(x)
    for p in x["points"]:
        for k in E2_POINT:
            if k in p:
                p[k] = _perturb(p[k])
        if "radius" in p:
            p["radius"]["B2"] = _perturb(p["radius"]["B2"])
        for arm in ("replan", "rest_of_plan", "direct_moves", "unsatisfied", "goal_configuration_clear"):
            if arm in p:
                for a in ("B1", "B2", "B3"):
                    if a in p[arm]:
                        p[arm][a] = _perturb(p[arm][a])
    e = x["episode"]
    if "harness_plan_on_truth" in e:
        e["harness_plan_on_truth"] = _perturb(e["harness_plan_on_truth"])
    if e.get("end") not in B.RUNTIME_ENDS:                                # truth-derived ends; the controller's own ends are runtime
        e["end"] = "poison end"
    for pl in e.get("plans", []):
        if isinstance(pl.get("replan"), dict) and "harness_move_check_on_truth" in pl["replan"]:
            pl["replan"]["harness_move_check_on_truth"] = "poison"
    for k in E2_EPISODE:
        if k in e:
            e[k] = _perturb(e[k]) if e[k] is not None else "poison event"
    for looks in e["looks"].values():
        for lk in looks:
            for k in E2_LOOK:
                if k in lk:
                    lk[k] = _perturb(lk[k])
    for m in e["moves"]:
        for k in E2_MOVE:
            if k in m:
                m[k] = _perturb(m[k])
    for r in e["refusals"]:
        r["harness_move_check_on_truth"] = "poison"
    for v in e["views"]:
        v["stop"] = "poison"
    return x


def _records(x, tau):
    task = B.task_spec(x["id"], x["source"])
    ep_rt = B.runtime_episode(x["episode"], x["level"])
    both = [B.runtime_point(p) for p in x["points"]]
    pts_rt, rec_pts = [b[0] for b in both], [b[1] for b in both]
    out = []
    for k in B.failure_decisions(x, pts_rt):
        r = B.build(x, k, task, ep_rt, pts_rt, rec_pts, tau)
        A.passive_assessment(r, tau)
        out.append(r)
    return out


def _rec():
    r = A.new_record("t", "v2", "ep", 0, "refused_move", "task")
    r["runtime"]["estimate"]["look_index"] = A.ev(A.E0, 0, "test", id="e0.look")
    return r


def _slack(cands, carry=0.1):
    return {"carry_m": carry, "candidates": [{"id": f"c{n}", "grasp_m": g, "grasp_by": ["a", "hand"], "place_m": p, "place_by": ["b", "body"],
                                              "joint_rad": j} for n, (g, p, j) in enumerate(cands)]}


# ------------------------------------------------------------------ 1. runtime evidence construction does not read ground truth
@needs_data
def test_runtime_adapters_read_only_whitelisted_keys():
    rows = B.load()
    log = []
    for x in rows:
        for p in x["points"]:
            B.runtime_point(Spy(p, log))
        B.runtime_episode(Spy(x["episode"], log), x["level"])
    read = {seg for path in log for seg in re.split(r"[/\[\]]+", path) if seg}
    assert not (read & FORBIDDEN), sorted(read & FORBIDDEN)
    assert not any(path.startswith(("/radius/B", "/replan/B", "/rest_of_plan/B")) for path in log)
    assert all(re.split(r"[/\[]", path)[1] in {**B.RUNTIME_POINT, **B.RECOMPUTED_POINT, **B.RUNTIME_EPISODE} for path in log)


@needs_data
def test_runtime_record_is_unchanged_when_every_ground_truth_input_is_perturbed():
    rows, tau = B.load(), {"clean": 0.0025, "nominal": 0.006}
    changed_privileged = 0
    for x in rows:
        a, b = _records(x, tau[x["level"]]), _records(_poison(x), tau[x["level"]])
        assert [r["id"] for r in a] == [r["id"] for r in b]
        for ra, rb in zip(a, b):
            assert ra["runtime"] == rb["runtime"], ra["id"]
            changed_privileged += ra["privileged"] != rb["privileged"]
    assert changed_privileged > 50                                       # the perturbation did reach the privileged block


@needs_data
def test_poison_reaches_the_r144_fields():
    rows = B.load()
    e = [x["episode"] for x in rows]
    assert sum("harness_plan_on_truth" in x for x in e) > 0
    assert sum(1 for x in e for pl in x.get("plans", []) if isinstance(pl.get("replan"), dict) and "harness_move_check_on_truth" in pl["replan"]) == 64
    assert sum(x.get("end") not in B.RUNTIME_ENDS for x in e) > 0


@needs_data
def test_look_to_look_estimates_do_not_depend_on_truth():
    for x in B.load():
        ep_rt = B.runtime_episode(x["episode"], x["level"])
        pts_rt = [B.runtime_point(p)[0] for p in x["points"]]
        truth = [p["truth"] for p in x["points"]]
        a, sa = B.look_to_look(ep_rt, pts_rt, truth)
        b, sb = B.look_to_look(ep_rt, pts_rt, _perturb(truth))
        assert [d for d, _ in a] == [d for d, _ in b] and sa == sb       # only the E2 validation flag may change


def test_passive_assessment_never_touches_the_privileged_block():
    class Poison(dict):
        def _no(self, *a):
            raise AssertionError("privileged read")
        __getitem__ = get = keys = values = items = __iter__ = __contains__ = __deepcopy__ = _no
    r = _rec()
    r["runtime"]["observed_failure"]["sensitivity"] = A.ev(A.E0, A.move_sensitivity(_slack([(-0.001, 0.02, 0.1)])), "t", id="e0.sens")
    r["privileged"] = Poison()
    a = A.passive_assessment(r, 0.0025)
    assert a["status"] == "insufficient_evidence" and a["intervention"] == "ABSTAIN"
    assert {h["h"]: h["status"] for h in r["runtime"]["hypotheses"]}["H_boundary"] == "supported"


# ------------------------------------------------------------------ 2. retrospective evidence cannot silently enter the runtime record
def test_validator_rejects_crossed_classes():
    r = _rec()
    assert A.validate(r) == []
    r["runtime"]["estimate"]["truth"] = A.ev(A.E2, [0.1, 0.2], "oracle")
    assert any("class E2 in the runtime record" in v for v in A.validate(r))
    r = _rec()
    r["privileged"]["x"] = A.ev(A.E0, 1, "estimate")
    assert any("in the privileged block" in v for v in A.validate(r))
    r = _rec()
    r["runtime"]["estimate"]["probe"] = A.ev(A.E1, 1, "a look")
    assert any("E1 evidence outside a diagnostic step" in v for v in A.validate(r))
    r = _rec()
    s = A.add_step(r, "P_look", "t", ["e0.look"], {"shift": A.ev(A.E2, 0.01, "truth")}, executed_at="runtime")
    assert any(f"{s['id']}: outcome of class E2" in v for v in A.validate(r))


@needs_data
def test_backfilled_records_hold_no_e2_in_runtime_and_validate():
    recs, s = B.run(write=False)
    assert s["invalid_records"] == {} and len(recs) == 90
    for r in recs:
        assert all(x["ev"] in A.RUNTIME_CLASSES for _, x in A._leaves(r["runtime"]))
        assert all(x["ev"] == A.E2 for _, x in A._leaves(r["privileged"]))
        assert "offline_reference" in r["privileged"] or r["decision_kind"] == "executed_move"


# ------------------------------------------------------------------ 3. missing observations remain explicitly missing
def test_missing_values_are_null_with_a_reason():
    m = A.missing(A.E0, "not produced by the component", "not_produced")
    assert m["value"] is None and m["status"] == "missing"
    with pytest.raises(AssertionError):
        A.ev(A.E0, None, "x")
    with pytest.raises(AssertionError):
        A.missing(A.E0, "guessed", "not_produced")
    r = _rec()
    r["runtime"]["estimate"]["cov"] = {"ev": "E0", "value": 0.0, "status": "missing", "why": "not recorded", "deploy": "not_produced"}
    assert any("missing value without null" in v for v in A.validate(r))


@needs_data
def test_backfill_never_fills_fresh_observations_or_uncertainty():
    recs, _ = B.run(write=False)
    for r in recs:
        for s in r["runtime"]["diagnostic_steps"]:
            if s["probe"] in ("P_look", "P_view", "P_relax"):
                assert s["executed_at"] is None and s["outcome"]["result"]["status"] == "missing" and s["outcome"]["result"]["value"] is None
        for o in r["runtime"]["estimate"]["objects"]:
            assert o["covariance"]["status"] == "missing" and o["age_seconds"]["status"] == "missing"


# ------------------------------------------------------------------ 4. planner diagnostics preserve the planner's behaviour
def test_att2_code_imports_no_planner_simulator_or_v2_module_and_patches_nothing():
    allowed = {"copy", "sys", "os", "pathlib", "json", "math", "hashlib", "collections", "re", "att2_evidence", "att1_triage"}
    for f in ("att2_evidence.py", "att2_backfill.py"):
        tree = ast.parse((ATT2 / f).read_text())
        mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert mods <= allowed, (f, mods - allowed)
        for n in ast.walk(tree):                                          # no assignment to another module's attribute
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    assert not (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id not in ("self",)), (f, ast.dump(t))


def test_recorded_bounds_match_the_deployed_sources():
    for name, src in B.BOUND_SOURCES.items():
        text = (ROOT / src).read_text()
        if name in ("FINGER_REACH_M", "HAND_HALF_M", "BODY_GAP_M"):
            m = re.search(r"^FINGER_REACH_M, HAND_HALF_M, BODY_GAP_M = ([\d.]+), ([\d.]+), ([\d.]+)", text, re.M)
            v = float(m.group(1 + ("FINGER_REACH_M", "HAND_HALF_M", "BODY_GAP_M").index(name)))
        elif name == "MAX_MOVES":                                        # computed in v2_f047: OFFICIAL_HORIZON (F046) // PRED_STEPS_PER_MOVE
            assert re.search(r"^MAX_MOVES = OFFICIAL_HORIZON // PRED_STEPS_PER_MOVE", text, re.M)
            h = float(re.search(r"^OFFICIAL_HORIZON = ([\d.]+)", (ROOT / "v2_f046_worker.py").read_text(), re.M).group(1))
            v = h // float(re.search(r"^PRED_STEPS_PER_MOVE = ([\d.]+)", text, re.M).group(1))
        else:
            v = float(re.search(rf"^{name} = ([\d.]+)", text, re.M).group(1))
        assert v == B.BOUNDS[name], name


@needs_data
def test_recorded_blockers_recompute_from_the_estimate_and_every_decision_reproduced():
    _, s = B.run(write=False)
    assert s["body_recheck"]["entries_checked"] > 100 and s["body_recheck"]["neighbour_mismatches"] == 0
    assert s["body_recheck"]["max_abs_difference_m"] < 1e-9
    assert s["same_estimate"]["all_decisions_reproduced"] == "396/396"
    assert s["f060_cross_check"]["terminal_refusals"] == 48 and s["f060_cross_check"]["reference_move_clean"] == 45


# ------------------------------------------------------------------ 5. provenance and causal order
def test_steps_may_only_use_earlier_evidence_and_the_assessment_comes_last():
    r = _rec()
    A.add_step(r, "P_same", "t", ["e0.look"], {"consistent": A.ev(A.E1, True, "t", status="recomputed", deploy="requires_action", id="e1.a")},
               executed_at="retrospective_copy")
    A.add_step(r, "P_look", "t", ["e1.a", "step1"], {}, executed_at=None)
    assert A.validate(r) == []
    A.add_step(r, "P_view", "t", ["step4"], {}, executed_at=None)
    assert any("input step4 unknown or not earlier" in v for v in A.validate(r))
    r = _rec()
    A.add_step(r, "P_look", "t", ["e0.look"], {}, executed_at=None)
    r["runtime"]["assessment"] = {"causes": [], "status": "insufficient_evidence", "intervention": "ABSTAIN", "seq": 1}
    assert any("not after every diagnostic step" in v for v in A.validate(r))
    r = _rec()
    A.add_step(r, "P_look", "t", ["e0.look"], {"flip": A.ev(A.E1, True, "t", status="recomputed", deploy="requires_action")}, executed_at=None)
    assert any("not executed" in v for v in A.validate(r))


def test_every_value_states_class_source_status_and_deployment():
    for path, x in A._leaves(_rec()["runtime"]):
        assert {"ev", "status", "deploy"} <= set(x) and (x["status"] == "missing" or x["source"])


# ------------------------------------------------------------------ 6. causal status (R144 B1): supported is the highest status
def _with_step(probe, outcome, h, status="supported", executed_at="runtime"):
    r = _rec()
    st = "recorded" if executed_at == "runtime" else "recomputed"
    s = A.add_step(r, probe, "t", ["e0.look"], {k: A.ev(A.E1, v, "t", status=st, deploy="requires_action") for k, v in outcome.items()},
                   executed_at=executed_at)
    r["runtime"]["hypotheses"] = [{"h": h, "status": status, "support": [s["id"]], "against": []}]
    return A.validate(r)


def test_no_evidence_establishes_a_cause():
    for probe, out, h in (("P_look", {"consistent": True, "shift_exceeds_noise": True}, "H_est"),
                          ("P_look", {"consistent": True, "replan_accepts": True}, "H_est"),
                          ("P_relax", {"consistent": True, "replan_accepts": True}, "H_bound"),
                          ("P_same", {"consistent": True}, "H_cap")):
        assert any("established is not permitted" in v for v in _with_step(probe, out, h, "established")), (probe, h)
        assert _with_step(probe, out, h) == []                            # supporting evidence only


def test_a_retrospective_copy_is_not_a_runtime_action():
    assert any("is not a step executed at run time" in v for v in _with_step("P_same", {"consistent": True}, "H_est", executed_at="retrospective_copy"))
    r = _rec()                                                           # split support: one runtime step cannot carry a retrospective one
    s1 = A.add_step(r, "P_same", "t", ["e0.look"], {"c": A.ev(A.E1, True, "t", status="recomputed", deploy="requires_action")}, executed_at="retrospective_copy")
    s2 = A.add_step(r, "P_look", "t", ["e0.look"], {"c": A.ev(A.E1, True, "t", deploy="requires_action")}, executed_at="runtime")
    r["runtime"]["hypotheses"] = [{"h": "H_est", "status": "supported", "support": [s2["id"], s1["id"]], "against": []}]
    assert any(f"support {s1['id']} is not a step" in v for v in A.validate(r))
    r = _rec()                                                           # R146-B1: an outcome id of a retrospective step cannot support
    A.add_step(r, "P_same", "t", ["e0.look"], {"c": A.ev(A.E1, True, "t", status="recomputed", deploy="requires_action", id="e1.same.0")},
               executed_at="retrospective_copy")
    r["runtime"]["hypotheses"] = [{"h": "H_boundary", "status": "supported", "support": ["e1.same.0"], "against": []}]
    assert any("support e1.same.0 is not a step executed at run time" in v for v in A.validate(r))
    r = _rec()                                                           # a runtime step reports recorded values, a copy recomputed ones
    A.add_step(r, "P_look", "t", ["e0.look"], {"c": A.ev(A.E1, True, "t", status="recomputed", deploy="requires_action")}, executed_at="runtime")
    assert any("outcome status must be recorded" in v for v in A.validate(r))


def test_nested_e2_oracle_only_and_unknown_status_are_rejected_in_runtime():
    r = _rec()
    r["runtime"]["estimate"]["x"] = A.ev(A.E0, {"inner": A.ev(A.E2, 1.0, "truth")}, "wrapper")
    assert any("evidence nested inside a value" in v for v in A.validate(r))
    r = _rec()
    r["runtime"]["estimate"]["x"] = A.missing(A.E0, "not observable at run time", "oracle_only")
    assert any("oracle-only value in the runtime record" in v for v in A.validate(r))
    r = _rec()
    r["runtime"]["estimate"]["x"] = {**A.ev(A.E0, 1.0, "t"), "status": "established"}
    assert any("status or deploy outside" in v for v in A.validate(r))
    r = _rec()
    r["privileged"]["x"] = A.ev(A.E2, {"inner": A.ev(A.E2, 1.0, "truth")}, "wrapper", deploy="oracle_only")
    assert any("privileged.x: evidence nested" in v for v in A.validate(r))


def test_executed_move_records_suspect_execution():
    r = A.new_record("t", "v2", "ep", 0, "executed_move", "task")
    r["runtime"]["estimate"]["look_index"] = A.ev(A.E0, 0, "test", id="e0.look")
    a = A.passive_assessment(r, 0.0025)
    assert a["intervention"] == "ABSTAIN" and {h["h"]: h["status"] for h in r["runtime"]["hypotheses"]}["H_exec"] == "suspected"
    assert A.validate(r) == []


@needs_data
def test_backfill_provenance_corrections():
    recs, s = B.run(write=False)
    for r in recs:
        rt = r["runtime"]
        assert rt["defect_checks"]["harness_events"]["status"] == "missing"
        if "ended_episode" in rt["observed_failure"]:
            assert rt["observed_failure"]["ended_episode"]["status"] == "recomputed"
        assert "observed_placement_error_m" not in rt["execution"]        # after the decision: an E1 next-look step, not E0
        if r["decision_kind"] == "executed_move":
            st = [x for x in rt["diagnostic_steps"] if x["probe"] == "next_look"]
            assert len(st) == 1 and st[0]["outcome"]["observed_placement_error_m"]["ev"] == A.E1
        ref = r["privileged"].get("offline_reference")
        assert not ref or "H_cap" not in ref["value"]["label"]           # a failed scripted reference is not a capability gap
    m = s["mad_sensitivity"]
    assert m["labelled_records"] == 79 and len(m["reference_label_changes"]) == 10 and m["terminal_refusal_label_changes"] == 7
    assert len(m["passive_decision_changes"]) == 6
    lab = s["offline_reference"]["by_category"]["refused_move_terminal"]
    assert lab["H_bound+H_boundary"] + lab["H_bound+H_boundary+H_scene"] == 6   # joint only with a B2 clearance shortfall <= tau (R144: 6/24)
    t = s["reference_stability"]["refused_move_terminal/clearance"]
    assert t["f060_repeatable=False"] + s["reference_stability"]["refused_move_terminal/joint_or_carry"]["f060_repeatable=False"] == 14


def test_interacting_causes_are_representable_and_insufficient_evidence_abstains():
    r = _rec()
    s = A.add_step(r, "P_look", "t", ["e0.look"], {"mixed": A.ev(A.E1, True, "t", deploy="requires_action")}, executed_at="runtime")
    r["runtime"]["hypotheses"] = [{"h": "H_boundary", "status": "supported", "support": [s["id"]]}, {"h": "H_bound", "status": "supported", "support": [s["id"]]}]
    r["runtime"]["assessment"] = {"causes": ["H_boundary", "H_bound"], "status": "supported", "intervention": "REOBSERVE_REPLAN", "interacting": True, "seq": 2}
    assert A.validate(r) == []
    r["runtime"]["assessment"] = {"causes": [], "status": "insufficient_evidence", "intervention": "REVISE_PLAN_BOUND", "seq": 2}
    assert any("must abstain or diagnose" in v for v in A.validate(r))
    assert {A.HYPOTHESES[h] for h in A.HYPOTHESES} == {"perception", "planning", "interaction", "other", "insufficient_evidence"}


# ------------------------------------------------------------------ 7. relaxed-constraint outputs cannot be dispatched
def test_diagnostic_outputs_cannot_be_dispatched():
    sens = A.move_sensitivity(_slack([(-0.002, 0.01, 0.1)]))
    with pytest.raises(A.NotDispatchable):
        A.dispatch_guard(sens)
    with pytest.raises(A.NotDispatchable):
        A.dispatch_guard({"action": "SELECT", "steps": [{"object": 0, "target": [0, 0, 0]}], "from": sens})
    r = _rec()
    s = A.add_step(r, "P_relax", "t", ["e0.look"], {"plan": A.ev(A.E1, {"action": "SELECT"}, "t", status="recomputed", deploy="requires_action")}, executed_at="runtime")
    for obj in (s, s["outcome"]["plan"], r["runtime"]["estimate"]["look_index"]):
        with pytest.raises(A.NotDispatchable):
            A.dispatch_guard(obj)
    plan = {"action": "SELECT", "steps": [{"object": 0, "target": [0.1, 0.0, 0.0], "candidate": "a", "buffer": False}], "nodes": 3}
    assert A.dispatch_guard(plan) is plan


# ------------------------------------------------------------------ 8. sensitivity arithmetic and defect-first reuse
def test_move_sensitivity_reports_the_smallest_relaxation_per_bound():
    s = A.move_sensitivity(_slack([(-0.002, 0.01, 0.1), (-0.001, 0.02, -0.05), (0.01, 0.01, -0.02)]))["content"]
    assert s["relax_clearance_m"] == pytest.approx(0.002) and s["relax_joint_rad"] == pytest.approx(0.02) and s["relax_carry_m"] == 0
    assert s["blocking"] == ["clearance_and_joint_on_no_common_candidate"] and not s["feasible"]
    assert s["clearance_binding"] == {"candidate": "c0", "phase": "grasp", "neighbour": "a", "part": "hand", "margin_m": -0.002}
    s = A.move_sensitivity(_slack([(0.01, 0.01, 0.1)], carry=-0.01))["content"]
    assert s["blocking"] == ["min_carry"] and s["relax_carry_m"] == pytest.approx(0.01)
    assert A.move_sensitivity(_slack([(0.01, 0.01, 0.1)]))["content"]["feasible"] is True


def test_defect_first_reuses_att1_steps_one_and_two_only():
    assert A.defect_first("planner_refused")["defect"] is None
    h = A.defect_first("planner_refused", harness_events=[{"kind": "server_crash", "text": "x", "ended_run": True}])
    assert h["defect"] == "infrastructure" and h["action"] == "REPAIR_HARNESS"
    assert A.defect_first(None, declared="done")["defect"] == "verification"
    assert A.defect_first("motion_stopped")["defect"] is None             # ATT1 step 4 (end code) does not attribute in ATT2


# ------------------------------------------------------------------ 9. the stored backfill is what the code produces
@needs_data
def test_stored_backfill_reproduces():
    recs, s = B.run(write=False)
    assert json.loads(B.OUT_SUMMARY.read_text()) == json.loads(json.dumps(s, sort_keys=True))
    stored = [json.loads(l) for l in B.OUT_RECORDS.open()]
    assert stored == [json.loads(json.dumps(r, sort_keys=True)) for r in recs]
