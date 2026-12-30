"""SCALE001-M3-R0: capability dependency declarations on the AG007-R lifecycle (registry operations only)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import ag006_agent as G6  # noqa: E402
import ag007r_lifecycle as L  # noqa: E402
import ag_capability_deps as D  # noqa: E402

SRC = "class SkillApproach:\n    def reset(self, task):\n        pass\n\n    def act(self, observation, last_result):\n        return {'stop': True, 'reason': '%s'}\n"


def recovery_tree(reg):
    D.declare(reg, "localize_object", "1")
    D.declare(reg, "estimate_fixture_geometry", "1")
    D.declare(reg, "generate_regrasp_motion", "1", [{"family": "localize_object", "interface": "1"}])
    return D.declare(reg, "recover_failed_engagement", "1", [{"family": "localize_object", "interface": "1"}, {"family": "estimate_fixture_geometry", "interface": "1"},
                                                              {"family": "generate_regrasp_motion", "interface": "1"}])


def test_declared_spec_is_stored_beside_the_unchanged_lifecycle(tmp_path):
    reg = tmp_path / "reg"
    aid = L.add_provider(reg, SRC % "x", "localize_object", "candidate", {"note": "t"}, "test")
    spec = recovery_tree(reg)
    lc = json.loads((reg / "lifecycle.json").read_text())
    assert spec["status"] == "declared" and set(lc) == {"providers", "deficiencies", "events", "specs"}
    assert lc["providers"][aid]["state"] == "candidate"                       # existing lifecycle content untouched
    L.add_provider(reg, SRC % "y", "other", "candidate", {}, "test")          # AG007-R operations keep the specs
    assert "specs" in json.loads((reg / "lifecycle.json").read_text())


def test_missing_dependencies_are_reported_bottom_up(tmp_path):
    reg = tmp_path / "reg"
    recovery_tree(reg)
    r = D.resolve(reg, "recover_failed_engagement")
    assert r["order"].index("localize_object") < r["order"].index("generate_regrasp_motion") < r["order"].index("recover_failed_engagement")
    assert set(r["unsatisfied"]) == set(r["order"]) and not r["ready"] and r["errors"] == []
    assert r["families"]["recover_failed_engagement"]["requires"] == ["localize_object", "estimate_fixture_geometry", "generate_regrasp_motion"]


def test_only_validated_compatible_providers_satisfy_a_dependency(tmp_path):
    reg = tmp_path / "reg"
    recovery_tree(reg)
    cand = L.add_provider(reg, SRC % "cand", "localize_object", "candidate", {}, "test")
    assert D.resolve(reg, "recover_failed_engagement")["families"]["localize_object"] == {"status": "candidate_only", "provider": cand, "spec": "declared", "requires": []}
    alt = L.add_provider(reg, SRC % "alt", "localize_object", "alternative", {"gate": "pass"}, "test")
    D.set_provider_interface(reg, alt, "2.0")
    assert D.resolve(reg, "recover_failed_engagement")["families"]["localize_object"]["status"] == "incompatible"
    D.set_provider_interface(reg, alt, "1.3")
    assert D.resolve(reg, "recover_failed_engagement")["families"]["localize_object"] == {"status": "satisfied", "provider": alt, "spec": "declared", "requires": []}


def test_active_registry_provider_is_reused_and_deficiency_is_reported(tmp_path):
    """AG006 only registers its own task families as ACTIVE providers, so an existing family stands in here."""
    reg = tmp_path / "reg"
    D.declare(reg, "clutter", "1")
    D.declare(reg, "align", "1", [{"family": "clutter", "interface": "1"}])
    aid = G6.register(reg, SRC % "geo", "clutter", "stores blocks", "test", "ok")["artifact_id"]
    D.set_provider_interface(reg, aid, "1")
    r = D.resolve(reg, "align")
    assert r["families"]["clutter"] == {"status": "satisfied", "provider": aid, "spec": "declared", "requires": []} and r["ready"]
    plan = D.acquisition_plan(reg, "align", budget_usd=6, max_turns=30)
    assert [q["family"] for q in plan["requests"]] == ["align"] and plan["requests"][0]["reuse"] == ["clutter"]
    ep = {"family": "clutter", "size": 1, "seed": 0, "success": False, "artifacts_used": [aid], "executed_by_proposal": 5, "end_class": "limit"}
    L.record_deficiency(reg, aid, L.deficiency_evidence([ep] * 3, aid, "clutter"))
    assert D.resolve(reg, "align")["families"]["clutter"]["status"] == "potentially_inadequate"


@pytest.mark.parametrize("requires, reason", [
    ([{"family": "a", "interface": "1"}], "cycle"),                                  # a -> b -> a
    ([{"family": "b", "interface": "x"}], "malformed"),
    ([{"family": "c", "interface": "1"}] * 2, "duplicate"),
    ([{"family": f"f{i}", "interface": "1"} for i in range(5)], "at most"),
])
def test_invalid_specs_are_refused(tmp_path, requires, reason):
    reg = tmp_path / "reg"
    D.declare(reg, "a", "1", [{"family": "b", "interface": "1"}])
    with pytest.raises(ValueError, match=reason):
        D.declare(reg, "b", "1", requires)
    assert "b" not in json.loads((reg / "lifecycle.json").read_text())["specs"]


def test_self_dependency_and_depth_bound(tmp_path):
    reg = tmp_path / "reg"
    with pytest.raises(ValueError, match="itself"):
        D.declare(reg, "a", "1", [{"family": "a", "interface": "1"}])
    for i in range(3):
        D.declare(reg, f"c{i}", "1", [{"family": f"c{i + 1}", "interface": "1"}])
    with pytest.raises(ValueError, match="depth"):
        D.declare(reg, "c3", "1", [{"family": "c4", "interface": "1"}])


def test_agent_proposed_spec_is_marked_and_checked_like_a_declared_one(tmp_path):
    reg = tmp_path / "reg"
    s = D.declare(reg, "recover", "1", [{"family": "localize_object", "interface": "1"}], origin="agent:m3r0-test")
    assert s["status"] == "proposed" and D.resolve(reg, "recover")["families"]["localize_object"]["spec"] == "undeclared"


def test_plan_orders_requests_splits_budget_and_reports_blocked_parents(tmp_path):
    reg = tmp_path / "reg"
    recovery_tree(reg)
    plan = D.acquisition_plan(reg, "recover_failed_engagement", budget_usd=10, max_turns=40)
    fams = [q["family"] for q in plan["requests"]]
    assert plan["refused"] is None and fams[-1] == "recover_failed_engagement" and fams.index("localize_object") < fams.index("generate_regrasp_motion")
    assert all(q["budget_usd"] == 2.5 and q["max_turns"] == 10 for q in plan["requests"]) and sum(q["budget_usd"] for q in plan["requests"]) <= 10
    assert D.blocked_by(plan, "localize_object") == ["generate_regrasp_motion", "recover_failed_engagement"]
    assert D.blocked_by(plan, "estimate_fixture_geometry") == ["recover_failed_engagement"]
    assert D.acquisition_plan(reg, "recover_failed_engagement", 10, 40, max_requests=3)["refused"].startswith("4 acquisitions")


def test_m3_candidate_does_not_satisfy_its_family(tmp_path):
    """The exploratory M3 candidate stays a candidate: it can never be used as a validated dependency."""
    reg = tmp_path / "reg"
    lc = json.loads((ROOT / "docs/scale001/m3/registry_lifecycle.json").read_text())
    reg.mkdir()
    (reg / "lifecycle.json").write_text(json.dumps(lc))
    fam = lc["providers"]["cap_b34f2d2ecb13"]["family"]
    D.declare(reg, "parent", "1", [{"family": fam, "interface": "1"}])
    assert D.resolve(reg, "parent")["families"][fam]["status"] == "candidate_only"


# ---------------------------------------------------------------- SCALE001-M3-P1: non-task (perception) providers
LOC = "class ObjectLocalizer:\n    def reset(self):\n        pass\n\n    def localize(self, observation, query):\n        return {'status': '%s'}\n"
PASSED = {"gate_passed": True, "protocol": "test"}


def test_perception_provider_is_kept_out_of_the_task_index_and_satisfies_dependencies(tmp_path):
    reg = tmp_path / "reg"
    recovery_tree(reg)
    aid = D.register_provider(reg, LOC % "not_found", "localize_object", "1.0", "alternative", PASSED, "test", {"object": ["mug"], "task": ["hanging_mug"]})
    assert not (reg / "index.json").exists() and G6.load_registry(reg) == {}           # the AG006 task agent sees nothing new
    assert (reg / "providers" / f"{aid}.py").exists()
    r = D.resolve(reg, "generate_regrasp_motion")
    assert r["families"]["localize_object"] == {"status": "satisfied", "provider": aid, "spec": "declared", "requires": []}


def test_applicability_restricts_satisfaction_only_when_a_context_is_given(tmp_path):
    reg = tmp_path / "reg"
    recovery_tree(reg)
    D.register_provider(reg, LOC % "x", "localize_object", "1", "alternative", PASSED, "test", {"object": ["mug"]})
    assert D.resolve(reg, "generate_regrasp_motion", context={"object": "mug", "task": "anything"})["ready"]
    r = D.resolve(reg, "generate_regrasp_motion", context={"object": "cup"})
    assert r["families"]["localize_object"]["status"] == "not_applicable" and not r["ready"]
    plan = D.acquisition_plan(reg, "generate_regrasp_motion", 6.0, 30)
    assert [q["family"] for q in plan["requests"]] == ["generate_regrasp_motion"]       # no context: satisfied, reused
    assert D.resolve(reg, "generate_regrasp_motion")["families"]["localize_object"]["status"] == "satisfied"


def test_candidates_and_rejected_providers_never_satisfy(tmp_path):
    reg = tmp_path / "reg"
    recovery_tree(reg)
    c = D.register_provider(reg, LOC % "c", "localize_object", "1", "candidate", {"gate_passed": False}, "agent:run")
    assert D.resolve(reg, "localize_object")["families"]["localize_object"]["status"] == "candidate_only"
    D.reject_provider(reg, c, "frozen gate failed")
    lc = json.loads((reg / "lifecycle.json").read_text())
    assert lc["providers"][c]["state"] == "rejected" and (reg / "providers" / f"{c}.py").exists()
    assert D.resolve(reg, "localize_object")["families"]["localize_object"]["status"] == "missing"
    with pytest.raises(ValueError):
        L.promote(reg, c, {"promote": True})
    with pytest.raises(ValueError):
        D.reject_provider(reg, c, "again")


def test_validated_alternative_requires_passed_gate_and_valid_interface(tmp_path):
    reg = tmp_path / "reg"
    with pytest.raises(ValueError):
        D.register_provider(reg, LOC % "a", "localize_object", "1", "alternative", {"gate_passed": False}, "test")
    with pytest.raises(ValueError):
        D.register_provider(reg, LOC % "a", "localize_object", "v1", "candidate", {}, "test")
    with pytest.raises(ValueError):
        D.register_provider(reg, LOC % "a", "localize_object", "1", "active", PASSED, "test")


def test_incompatible_interface_of_perception_provider_is_reported(tmp_path):
    reg = tmp_path / "reg"
    recovery_tree(reg)
    D.register_provider(reg, LOC % "x", "localize_object", "2.0", "alternative", PASSED, "test")
    assert D.resolve(reg, "generate_regrasp_motion")["families"]["localize_object"]["status"] == "incompatible"
