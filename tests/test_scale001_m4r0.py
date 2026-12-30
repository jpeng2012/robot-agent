"""SCALE001-M4-R0: generic automatic save-and-score (acquisition_autoscore) on the unchanged P2 harness, scripted model,
recording fake tool host (no API call, no sandbox, no simulator), and the parked-lineage lifecycle records."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _run(name, tmp_path):
    import scale001_m4r0_autoscore as M
    return M.run(name, tmp_path)


def test_autoscore_normal_session(tmp_path):
    r = _run("normal", tmp_path)
    assert r["end"] == "finished by the agent" and r["score_calls"] == 2 == r["max_score_calls"]
    assert r["events"] == ["setup", "scored", "rejected_static", "duplicate", "scored", "saved_unscored", "saved_unscored", "refused_save_cap", "duplicate", "session_end"]
    t = r["tool_results"]
    assert t[0].startswith("Saved as version 1. Automatic acquisition score of version 1")
    assert t[1].startswith("Not saved:\nimport of 'os' is not allowed")             # static check before any scoring; not charged
    assert t[2].startswith("Identical to version 1: not saved again. Its acquisition score (cached; not charged)")
    assert t[3].startswith("Unknown condition")                                     # no other partition reachable; not charged
    assert "now 2/2" in t[4] and "Not scored" in t[5] and "budget is used up" in t[6]
    assert t[8].startswith("Not saved: the limit of 4")
    assert t[9].startswith("Identical to version 4") and "no acquisition score" in t[9]
    assert r["pool"]["excluded"] == [{"version": 3, "reason": "unscored (score budget used up)"}, {"version": 4, "reason": "unscored (score budget used up)"}]
    assert [p["version"] for p in r["pool"]["selectable"]] == [1, 2]
    assert [p["in_session_score"] for p in r["pool_post_session_all"]["selectable"]] == [True, True, False, False]
    assert not r["per_item_or_images_reached_agent"] and r["host_kwargs_seen"] == ["condition", "program", "show", "work"]
    assert r["synthesis_has_autoscore"]


def test_autoscore_survives_cost_guard_turn_limit_and_harness_exception(tmp_path):
    c = _run("cost_guard", tmp_path)
    assert c["end"].startswith("cost limit (projected)") and c["estimated_cost_usd"] <= 3.0 and c["journal_session_end"]["end"] == c["end"] and c["synthesis_has_autoscore"]
    t = _run("turn_limit", tmp_path)
    assert t["end"] == "turn limit" and t["turns"] == 3 and t["journal_session_end"] and t["synthesis_has_autoscore"]
    e = _run("harness_exception", tmp_path)
    assert e["exception"].startswith("ConnectionError") and e["journal_session_end"]["end"] == "harness exception: ConnectionError"
    assert [v["version"] for v in e["pool"]["selectable"]] == [1]                    # what was scored before the failure is preserved


def test_selection_pool_rules():
    import acquisition_autoscore as AS
    lin = [{"version": 1, "sha256": "a", "auto_score": {"score_call": 1}}, {"version": 2, "sha256": "b", "auto_score": {"score_call": 2, "error": "x"}},
           {"version": 3, "sha256": "c", "auto_score": None}]
    p = AS.selection_pool(lin, "scored_in_session")
    assert [x["version"] for x in p["selectable"]] == [1] and [x["reason"] for x in p["excluded"]] == ["score error", "unscored (score budget used up)"]
    assert [x["in_session_score"] for x in AS.selection_pool(lin, "post_session_all")["selectable"]] == [True, False, False]


def test_previous_harness_versions_unchanged():
    import hashlib
    import subprocess
    for f in ("scale001_p2_coder.py", "scale001_p1_coder.py", "scale001_s0_coder.py", "scale001_p2_finalize.py", "ag001_coder.py"):
        old = subprocess.run(["git", "show", "72d079f:" + f], capture_output=True, cwd=ROOT, check=True).stdout
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == hashlib.sha256(old).hexdigest(), f


def test_parked_lineage_keeps_evidence_blocks_planning_and_reopens_only_by_a_person(tmp_path):
    import pytest
    sys.path.insert(0, str(ROOT / "src"))
    import ag007r_lifecycle as L
    import ag_capability_deps as D
    import ag_lineage_park as P
    reg = tmp_path / "reg"
    D.declare(reg, "detect_object_rgbd", "1")
    D.declare(reg, "localize_object", "1", [{"family": "detect_object_rgbd", "interface": "1"}])
    D.declare(reg, "other_family", "1")
    pid = L.add_provider(reg, "class SkillApproach:\n    pass\n", "detect_object_rgbd", "candidate", {"note": "t"}, "test")
    D.reject_provider(reg, pid, "confirmation FAIL")
    before = json.loads((reg / "lifecycle.json").read_text())
    assert D.acquisition_plan(reg, "localize_object", 3.0, 60)["requests"]                 # unparked: acquisitions proposed
    with pytest.raises(ValueError):
        P.park(reg, "detect_object_rgbd", ["bored"], {}, [], [], ["x"], {})
    with pytest.raises(ValueError):
        P.park(reg, "detect_object_rgbd", ["repeated_validation_failure"], {}, [], [], [], {})
    rec = P.park(reg, "detect_object_rgbd", ["repeated_validation_failure", "insufficient_observation"], {"p2": "docs/x.md"}, ["geometric proposals"],
                 ["identity cue"], ["a validated identity cue exists"], {"api_usd": 2.65})
    after = json.loads((reg / "lifecycle.json").read_text())
    assert after["providers"] == before["providers"] and after["providers"][pid]["state"] == "rejected"     # nothing deleted, nothing promoted
    assert rec["providers_at_parking"] == {pid: "rejected"} and after["specs"] == before["specs"]
    p = P.plan(reg, "localize_object", 3.0, 60)
    assert p["requests"] == [] and p["parked"] == ["detect_object_rgbd"] and "a validated identity cue exists" in p["refused"]
    assert P.plan(reg, "other_family", 3.0, 60)["requests"]                                  # other families unaffected
    assert D.resolve(reg, "localize_object")["families"]["detect_object_rgbd"]["status"] == "missing"     # resolution unchanged
    L.add_provider(reg, "class SkillApproach:\n    x = 1\n", "other_family", "candidate", {}, "test")      # AG007-R operations keep the section
    assert P.is_parked(reg, "detect_object_rgbd")
    with pytest.raises(ValueError):
        P.reopen(reg, "detect_object_rgbd", "agent wants to", by="agent:run1")
    r = P.reopen(reg, "detect_object_rgbd", "new identity model validated", by="human")
    assert r["state"] == "reopened" and r["history"][0]["state"] == "parked" and not P.is_parked(reg, "detect_object_rgbd")
    assert P.plan(reg, "localize_object", 3.0, 60)["requests"]


def test_docs_scoped_park_record_preserves_every_provider_state_and_the_originals():
    import hashlib
    import subprocess
    reg = json.loads((ROOT / "docs/scale001/m4r0/lineage_registry/lifecycle.json").read_text())
    states = {k: v["state"] for k, v in reg["providers"].items()}
    assert states == {"cap_b34f2d2ecb13": "candidate", "cap_b08ea4845d47": "rejected", "cap_f23f5ecffa1a": "rejected", "cap_83a418365880": "rejected"}
    assert {f: r["state"] for f, r in reg["parked"].items()} == {"recover_failed_engagement": "parked", "localize_object": "parked", "detect_object_rgbd": "parked"}
    assert all(r["reopen_if"] and r["evidence"] and r["cost_ledger"] for r in reg["parked"].values())
    for f in ("docs/scale001/p1r1/registry_lifecycle.json", "docs/scale001/p2/registry_lifecycle.json", "docs/scale001/m3/registry_lifecycle.json"):
        old = subprocess.run(["git", "show", "72d079f:" + f], capture_output=True, cwd=ROOT, check=True).stdout
        assert hashlib.sha256((ROOT / f).read_bytes()).digest() == hashlib.sha256(old).digest(), f
