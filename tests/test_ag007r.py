"""AG007-R: capability lifecycle (registry operations; no model call, no simulator)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import ag004_agent as G4  # noqa: E402
import ag006_agent as G6  # noqa: E402
import ag007r_lifecycle as L  # noqa: E402

OLD = "class SkillApproach:\n    def reset(self, task):\n        pass\n\n    def act(self, observation, last_result):\n        return {'stop': True, 'reason': 'old'}\n"
NEW = OLD.replace("'old'", "'new'")
PRESS = OLD.replace("'old'", "'press'")


def rows(done):
    return [{"size": 3, "seed": s, "success": s in done, "program_error": None, "invalid_actions": 0} for s in range(10)]


def reg_with(tmp_path):
    reg = tmp_path / "reg"
    sb = G6.register(reg, PRESS, "stickbutton", "presses buttons", "test", "ok")["artifact_id"]
    old = G6.register(reg, OLD, "clutter", "stores blocks", "test", "5 of 10")["artifact_id"]
    return reg, sb, old


def episode(aid, ok, n=6, end="limit", requests=()):
    return {"family": "clutter", "size": 3, "seed": 1, "success": ok, "artifacts_used": [aid], "executed_by_proposal": n, "end_class": "goal_verified" if ok else end, "capability_requests": list(requests)}


def test_family_states_and_deficiency_needs_repeated_evidence(tmp_path):
    reg, sb, old = reg_with(tmp_path)
    assert L.family_state(reg, "hook") == "missing" and L.family_state(reg, "clutter") == "adequate"
    assert L.deficiency_evidence([episode(old, False)] * 2 + [episode(old, True)] * 5, old, "clutter") is None            # two failures are not enough
    assert L.deficiency_evidence([episode(old, False, n=1)] * 5, old, "clutter") is None                                  # the provider was hardly used
    ev = L.deficiency_evidence([episode(old, False)] * 3 + [episode(old, True)] * 2 + [episode(sb, False)] * 9, old, "clutter")
    assert ev and ev["tasks_using_the_provider"] == 5 and len(ev["failed_after_recovery"]) == 3
    assert L.deficiency_evidence([episode(sb, True)] * 8, sb, "stickbutton") is None
    assert L.record_deficiency(reg, old, ev) is True and L.record_deficiency(reg, old, ev) is False                       # deduplicated
    assert L.family_state(reg, "clutter") == "potentially_inadequate" and L.family_state(reg, "stickbutton") == "adequate"
    with pytest.raises(ValueError):
        L.record_deficiency(reg, sb, None)


def test_repair_is_bounded_and_waits_for_an_alternative(tmp_path):
    reg, sb, old = reg_with(tmp_path)
    assert L.repair_allowed(reg, old) == (False, "no deficiency is recorded for this provider")
    L.record_deficiency(reg, old, {"x": 1})
    assert L.repair_allowed(reg, old) == (True, None)
    alt = L.add_provider(reg, NEW, "clutter", "alternative", "9 of 10", "test")
    assert L.repair_allowed(reg, old)[0] is False                                                                        # an alternative is waiting
    L.promote(reg, alt, L.promotion_decision(rows({0, 1, 2, 3, 4}), rows(set(range(9)))))
    L.rollback(reg, "test")
    lc = json.loads((reg / "lifecycle.json").read_text())
    lc["providers"][alt]["state"] = "candidate"
    (reg / "lifecycle.json").write_text(json.dumps(lc))
    L.repair_started(reg, old)
    assert L.repair_allowed(reg, old) == (False, "the repair budget for this provider's lineage is used up")
    lc = json.loads((reg / "lifecycle.json").read_text())                                                                # the repaired provider is promoted and later found deficient too
    lc["providers"][alt].update(parent=old, state="active")
    (reg / "lifecycle.json").write_text(json.dumps(lc))
    idx = json.loads((reg / "index.json").read_text())
    idx[alt] = {**idx.pop(old), "artifact_id": alt}
    (reg / "index.json").write_text(json.dumps(idx))
    (reg / f"{alt}.py").write_text(NEW)
    L.record_deficiency(reg, alt, {"x": 2})
    assert L.repair_allowed(reg, alt) == (False, "the repair budget for this provider's lineage is used up")              # a new hash does not reset the limit
    assert L.repair_allowed(reg, alt, max_per_lineage=5, max_total=1) == (False, "the repair budget for this registry is used up")


def test_promotion_needs_paired_improvement_not_novelty():
    inc = rows({0, 1, 2, 3, 4})
    assert L.promotion_decision(inc, rows({0, 1, 2, 3, 4, 5}))["promote"] is False                                        # one more episode is not meaningful
    assert L.promotion_decision(inc, rows({5, 6, 7, 8, 9, 0, 1, 2}))["reason"] == "regression on episodes the incumbent completes"
    bad = rows(set(range(10)))
    bad[0]["invalid_actions"] = 1
    assert L.promotion_decision(inc, bad)["reason"] == "not clean"
    assert L.promotion_decision(inc, rows(set(range(10)))[:9])["promote"] is False                                         # not the same episodes
    d = L.promotion_decision(inc, rows({0, 1, 2, 3, 5, 6, 7, 8}))
    assert d["promote"] and len(d["gained"]) == 4 and d["lost"] == [(3, 4)]


def test_promote_supersedes_preserves_and_rolls_back(tmp_path):
    reg, sb, old = reg_with(tmp_path)
    before = (reg / "index.json").read_text()
    alt = L.add_provider(reg, NEW, "clutter", "alternative", "9 of 10", "test", parent=None)
    with pytest.raises(ValueError):
        L.promote(reg, alt, {"promote": False, "reason": "no meaningful improvement"})
    L.promote(reg, alt, L.promotion_decision(rows({0, 1, 2, 3, 4}), rows(set(range(9)))))
    idx = G6.load_registry(reg)
    assert sorted(idx) == sorted([sb, alt]) and idx[alt]["supersedes"] == [old] and idx[alt]["status"] == "validated" and idx[alt]["description"] == "stores blocks"
    assert not (reg / f"{old}.py").exists() and (reg / "providers" / f"{old}.py").read_text() == OLD and (reg / f"{sb}.py").read_text() == PRESS
    assert L.family_state(reg, "clutter") == "adequate"
    L.rollback(reg, "regression seen")
    assert (reg / "index.json").read_text() == before and (reg / f"{old}.py").read_text() == OLD and not (reg / f"{alt}.py").exists()
    lc = json.loads((reg / "lifecycle.json").read_text())
    assert lc["providers"][alt]["state"] == "alternative" and lc["providers"][old]["state"] == "active" and [e["event"] for e in lc["events"]] == ["provider_added", "promoted", "rolled_back"]
    with pytest.raises(ValueError):
        L.rollback(reg, "again")


def test_a_proposal_of_a_superseded_provider_is_refused(tmp_path):
    reg, sb, old = reg_with(tmp_path)
    obs = {"objects": {"robot": {"type": "robot", "x": 0.0, "y": 0.0}}, "goal_met": False}
    store = G4.SkillProposalStore()
    action = {"skill": "s", "objects": ["robot"], "params": [0.5]}
    acts = [{"skill": "s", "object_types": ["any"], "params": {"low": [0.0], "high": [1.0]}}]
    pub = store.issue("ep", 0, obs, old, G6.load_registry(reg)[old]["content_sha256"], action, acts)
    alt = L.add_provider(reg, NEW, "clutter", "alternative", "9 of 10", "test")
    L.promote(reg, alt, L.promotion_decision(rows({0, 1, 2, 3, 4}), rows(set(range(9)))))
    f = reg / f"{old}.py"                                                                                               # exactly what ag006_agent.episode computes at execute_proposal
    got, err = store.take(pub["proposal_id"], "ep", 0, obs, G6.sha(f.read_text()) if f.exists() else None)
    assert got is None and err["code"] == "PROGRAM_CHANGED"
    assert old not in G6.load_registry(reg)                                                                             # and it can no longer be invoked


def test_confirmation_gate_uses_a_paired_sign_test():
    def many(done, n=60):
        return [{"size": 3, "seed": s, "success": s in done, "program_error": None, "invalid_actions": 0} for s in range(n)]
    inc = many(set(range(30)))
    assert L.confirmation_decision(inc, many(set(range(30)) | {30, 31}))["reason"] == "no significant improvement"          # 2 gained, 0 lost: p = 0.25
    d = L.confirmation_decision(inc, many((set(range(30)) - {0, 1}) | set(range(30, 45))))                                  # 15 gained, 2 lost
    assert d["promote"] and d["gained"] == 15 and d["lost"] == 2 and d["sign_test_p"] < 0.01
    assert L.confirmation_decision(inc, many(set(range(4, 60))))["reason"] == "regression on episodes the incumbent completes"   # 4 of 30 lost
    assert L.confirmation_decision(inc, many(set(range(60)))[:59])["promote"] is False


def test_repair_context_gives_the_incumbent_and_its_recorded_failures_only():
    import ag007r_coder as R
    if not R.INCUMBENT_VALIDATION.exists():
        pytest.skip("local traces are not present")
    text, given, code = R.context()
    assert "cap_" + R.hashlib.sha256(code.encode()).hexdigest()[:12] == R.INCUMBENT and code in text
    assert given["memory_entries"] == [] and given["incumbent_validation"] == "37 of 44" and len(given["failed_episodes_given"]) == 7
    assert all(t.split("_")[1].startswith("60") for t in given["failed_episodes_given"])                                   # development seeds only
    stronger = (ROOT / "docs/agent_ag006/programs/claude_memory_v6.py").read_text()
    for marker in ("zone_blockers", "relocate", "bad_slots", "def stuck", "EARLIER EXPERIENCE", "ablation", "progress"):
        assert marker not in text.replace(code, ""), marker
    assert not any(line.strip() and len(line.strip()) > 30 and line in text.replace(code, "") for line in stronger.splitlines())
