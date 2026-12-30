"""OS2 active verification (turn 131): CPU checks of the prepared launch. Nothing here starts a simulator."""
import ast
import json

import pytest

import m10_os2 as O
import m7_library_execution as LX
import scale001_m3_coder as M3

GRANT = {**O.grant_proposal(), "authorized": True, "authorized_by": "user (test)"}


def _auth(tmp_path, monkeypatch, **over):
    a = {"authorized": True, "authorized_by": "user (test)", "stage": O.EXPERIMENT, "run": O.LABEL, "manifest_sha256": O.manifest_sha256(), "manifest": O.manifest(),
         "library_execution": GRANT, **over}
    p = tmp_path / "auth.json"
    p.write_text(json.dumps(a))
    monkeypatch.setattr(O, "AUTH", p)
    for k in ("CLAIM", "RECORD", "LEDGER"):
        monkeypatch.setattr(O, k, tmp_path / k.lower())
    monkeypatch.setattr(O, "traces", lambda: [k for k in ("CLAIM", "RECORD", "LEDGER") if getattr(O, k).exists()])   # the real run's traces are tested above
    return a


def test_os2_ran_once_and_cannot_run_again():
    """Turn 132: the user's authorization was consumed by the one launch. The record, claim, ledger and launch folder stay."""
    a = json.loads(O.AUTH.read_text())
    assert a["manifest_sha256"] == O.manifest_sha256() and a["manifest"] == O.manifest() and O.grant_refusal(a["library_execution"]) is None
    assert O.traces() == ["claim", "run record", "launch folder", "GPU ledger"]
    assert O.launch_refusal() == "OS2 has already run; it runs once"
    with pytest.raises(SystemExit, match="nothing was run"):
        O.launch()
    run = json.loads(O.RECORD.read_text())
    assert run["phase"] == "ended" and run["rc"] == 0 and run["program_sha256"] == O.sha(O.PROGRAM) == O.manifest()["composed_program_sha256"]
    assert len(O.LEDGER.read_text().splitlines()) == 1 and run["wall_s"] <= O.CAPS["gpu_s_cap"]


def test_authorization_is_bound_to_the_manifest_the_grant_and_run_once(tmp_path, monkeypatch):
    _auth(tmp_path, monkeypatch)
    assert O.launch_refusal() is None
    _auth(tmp_path, monkeypatch, manifest_sha256="0" * 64)
    assert O.launch_refusal() == "the authorization is for different files or limits"
    _auth(tmp_path, monkeypatch, manifest={**O.manifest(), "caps": {**O.CAPS, "launches": 2}})
    assert O.launch_refusal() == "the authorization is for different files or limits"
    _auth(tmp_path, monkeypatch, run="os2_look2")
    assert O.launch_refusal() == "the authorization record is not this launch's"
    _auth(tmp_path, monkeypatch, authorized_by="the assistant")
    assert O.launch_refusal() == "no OS2 authorization from the user"
    _auth(tmp_path, monkeypatch, library_execution={**GRANT, "programs": {**GRANT["programs"], "cap_743f6c494ab4": "0" * 64}})
    assert O.launch_refusal() == "the library grant is not the frozen one-program grant"
    _auth(tmp_path, monkeypatch, library_execution={**GRANT, "experiment": "m10_k1"})
    assert "not 'm10_os2'" in O.launch_refusal()
    _auth(tmp_path, monkeypatch)
    O.CLAIM.write_text("{}")
    assert O.launch_refusal() == "OS2 has already run; it runs once"


def test_the_program_is_the_stored_look_byte_for_byte_plus_the_adapter():
    code = O.ADAPTER.read_text()
    assert LX.asked_for(code) == list(O.LIBRARY_IDS) and M3.static_check(code) == []
    text, rec = O.composed(GRANT)
    stored = O.ROOT / "docs/scale001/m10/library/restore_block_stack_v4_cap_90284a70d9c9.py"
    assert code in text and rec["programs"][0]["sha256"] == O.sha(stored) and rec["candidate_sha256"] == LX.sha(code)
    assert rec["composed_sha256"] == O.composed_sha256() == O.manifest()["composed_program_sha256"]
    assert [p["sha256"] for p in rec["programs"]] == list(O.grant_proposal()["programs"].values())
    with pytest.raises(LX.Refused):
        O.composed(O.grant_proposal())                              # the proposal itself grants nothing


def test_the_adapter_adds_no_motion_code_of_its_own():
    tree = ast.parse(O.ADAPTER.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    assert [b.value.id + "." + b.attr for b in cls.bases] == ["_S.RecoveryCapability"]
    assert sorted(n.name for n in cls.body if isinstance(n, ast.FunctionDef)) == ["look", "reset", "step"]   # view_moves, cart, zok, emit are the stored ones
    names = {n.attr for n in ast.walk(cls) if isinstance(n, ast.Attribute)}
    assert {"view_moves", "emit"} <= names and not {"ik", "cart", "jinterp", "fk"} & names


def test_the_plan_is_the_twelve_development_situations_under_the_frozen_rule():
    plan = O.plan()
    assert len(plan) == O.N == 12 and [p["situation"] for p in plan] == json.loads(O.MP.BASE.read_text())["panel"]
    assert all(p["arm"] == "F" and p["calling"] == "m10ho" and p["ts"] == {"stage": "S2", "rule": "m10ts/1"} and p["replay"]["until"] == 100 and
               p["budget_after_trigger"] == 1100 and p["capability"] == str(O.PROGRAM) and p["policy_seed"] == 0 for p in plan)
    assert all(15000 <= p["env_seed"] <= 15019 for p in plan)       # development seeds; the reserved block 15100-15139 is never planned


def test_trigger_and_criteria_agree_across_adapter_protocol_and_scoring():
    adapter, score, proto = O.ADAPTER.read_text(), (O.DOCS / "os2_score.py").read_text(), json.loads(O.CRITERIA.read_text())
    assert "TRIGGER_STEP = 600" in adapter and "else 600" in score and "step 600" in proto["trigger"]["rule"]
    assert "TOL, MIN_ELIGIBLE, V1_MIN, V2_MIN = 0.05, 6, 0.80, 0.90" in score
    assert proto["population"]["minimum_eligible"] == 6 and "0.80" in proto["criteria"]["V1"]["pass"] and "0.90" in proto["criteria"]["V2"]["pass"]
    assert "0.05 rad" in proto["criteria"]["V2"]["numerator"] and proto["criteria"]["V3"]["pass"].startswith("none")
    assert proto["caps"]["gpu_s"] == O.CAPS["gpu_s_cap"] == 12 * 1200 * 0.25 + 300 + 360 and proto["caps"]["extra_storage_gb"] == O.CAPS["extra_storage_gb"]


def test_manifest_is_complete_and_the_frozen_estimator_is_unchanged():
    m = O.manifest()
    assert "missing" not in json.dumps(m) and m["caps"] == O.CAPS and m["library_grant"] == O.grant_proposal()["programs"]
    assert O.os1_refusals() == []
    assert O.sha(O.ROOT / "acquisition_harness_v2.py") == "5073d15c8defcc8288511366f1eb3888bf2a809c226bc46fff5d1c4840073f5d"
    assert O.sha(O.ROOT / "scale001_m4_simguard.py").startswith("d61d58e8")


def test_the_committed_manifest_and_grant_proposal_are_the_live_ones():
    assert O.MANIFEST.read_text() == O.manifest_text() and O.sha(O.MANIFEST) == O.manifest_sha256()
    g = json.loads((O.DOCS / "grant_proposal_os2.json").read_text())
    assert {k: g[k] for k in O.grant_proposal()} == O.grant_proposal() and g["status"].startswith("PROPOSAL ONLY")
    assert LX.grant_refusal(g, O.EXPERIMENT) == "no grant from the user to run stored programs"
