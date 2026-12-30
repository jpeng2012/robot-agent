"""K0: the cumulative-acquisition session K1 is prepared as a thin adapter, pinned, and refused without the user's record."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m7_capability_record as CR  # noqa: E402
import m7_library_execution as LX  # noqa: E402
import m7_library_access as ACC  # noqa: E402
import m10_k1 as K  # noqa: E402
import m10_mw3 as E3  # noqa: E402
import m10_mw4 as E4  # noqa: E402
import m10_tr_library as TL  # noqa: E402

SOURCES = {"cap_743f6c494ab4": "743f6c494ab446c11bc995adb8e2b8cb98269d3180c65a5e33d5578a1885269c",
           "cap_e3581c95d4d7": "e3581c95d4d7161767553b657382830e9deab4e9b6ab5955bece834e214889b7",
           "cap_94029faa8960": "94029faa8960f5499514b57cd0a46a4c60805e70997648b675bcee00ead5f585"}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
built = pytest.mark.skipif(not K.AGENT["A"].exists(), reason="the K1 agent folder is not on this machine")


def grant(**k):
    return {**K.M.grant_proposal(), "authorized": True, "authorized_by": "user", **k}


def test_the_text_is_e3s_arm_a_text_with_three_sentences_and_the_id_list_changed():
    assert K.text_refusals() == []
    new, old = K.prompt(), E3.prompt("A")
    for gone in ("No program has been written for this task", "for other tasks", "None was acquired for this task"):
        assert gone in old and gone not in new
    assert "Earlier sessions wrote programs for this task" in new and "none is validated" in new
    assert ", ".join(K.LIBRARY_IDS) in new and K.KNOWLEDGE in new and K.KNOWLEDGE is E3.KNOWLEDGE
    assert E4.TRANSFER not in new and "external" not in new.lower().replace("externally", "")
    assert (K.DOCS / "agent_instructions_A.txt").read_text() == new + "\n"


def test_the_new_text_names_no_strategy_and_a_planted_one_is_caught(monkeypatch):
    monkeypatch.setattr(K, "INDEX_NOTE", K.INDEX_NOTE + " Call the best one first.")
    bad = K.text_refusals()
    assert any("best" in b for b in bad) and any("first" in b for b in bad)


def test_the_sources_are_the_three_retained_programs_with_their_exact_hashes():
    assert dict(zip(K.SOURCES, (SOURCES[i] for i in K.SOURCES))) == SOURCES and K.LIBRARY_IDS == TL.STACKING + TL.SOURCES
    recs = TL.load()["records"]
    for pid, h in SOURCES.items():
        assert CR.value(recs[pid], "implementation_sha256") == h == sha(ROOT / CR.value(recs[pid], "source_location"))
    assert not [n for n, t in TL.products().items() if (TL.OUT / n).read_text() != t]          # the experiment-scoped library is unchanged
    assert K.EVIDENCE == {"cap_743f6c494ab4": 6, "cap_e3581c95d4d7": 8, "cap_94029faa8960": 9}


def test_the_grant_proposal_is_exact_and_only_the_exact_grant_for_this_experiment_passes():
    g = K.M.grant_proposal()
    assert g["experiment"] == "m10_k1" and g["scope"] == "sandboxed_simulation" and tuple(g["programs"]) == K.LIBRARY_IDS
    assert {k: g["programs"][k] for k in SOURCES} == SOURCES
    saved = json.loads((K.DOCS / "grant_proposal_k1.json").read_text())
    assert saved["status"].startswith("PROPOSAL ONLY") and {k: saved[k] for k in g} == g
    assert K.M.grant_exact_refusal(g) == "no grant from the user to run stored programs"       # a proposal is not a grant
    assert K.M.grant_exact_refusal(grant()) is None
    assert "m10_tr" in K.M.grant_exact_refusal(grant(experiment="m10_tr"))
    assert "not the frozen" in K.M.grant_exact_refusal(grant(programs={k: v for k, v in g["programs"].items() if k not in SOURCES}))
    assert "wrong hash" in K.M.grant_exact_refusal(grant(programs={**g["programs"], "cap_94029faa8960": "0" * 64}))
    assert E4.M.grant_exact_refusal(grant()) is not None and E3.M.grant_exact_refusal(grant()) is not None   # K1's grant opens no other experiment


def test_a_candidate_reaches_a_stored_microwave_program_only_under_the_grant():
    code = "class RecoveryCapability:\n    def reset(self, i, h):\n        self.x = library('cap_94029faa8960').RecoveryCapability()\n    def step(self, o, b):\n        return self.x.step(o, b)\n"
    lib = ACC.Library(TL.load())
    text, rec = LX.compose(code, grant(), "m10_k1", lambda s: [], lib)
    assert [p["id"] for p in rec["programs"]] == ["cap_94029faa8960"] and rec["programs"][0]["sha256"] == SOURCES["cap_94029faa8960"]
    assert rec["experiment"] == "m10_k1" and rec["disabled"] is False and code in text
    assert LX.compose(code, grant(), "m10_k1", lambda s: [], lib, disabled=True)[1]["disabled"] is True      # the ablation the protocol names exists
    for bad in (None, K.M.grant_proposal(), grant(experiment="m10_mw4")):
        with pytest.raises(LX.Refused):
            LX.compose(code, bad, "m10_k1", lambda s: [], lib)
    with pytest.raises(LX.Refused):
        LX.compose(code.replace("cap_94029faa8960", "cap_0000000000ff"), grant(), "m10_k1", lambda s: [], lib)
    assert all(not LX.asked_for((ROOT / CR.value(TL.load()["records"][p], "source_location")).read_text()) for p in SOURCES)


@built
def test_the_agent_folder_is_e2s_arm_a_inputs_with_the_six_stored_programs():
    d = K.AGENT["A"]
    assert K.inputs_refusals() == [] and K.library_refusals() == [] and K.evidence_refusals() == [] and K.exposure_refusals() == []
    assert sorted(p.name for p in (d / "library").iterdir()) == sorted(K.LIBRARY_IDS) + ["index.json"]
    for pid, h in SOURCES.items():
        assert sha(d / "library" / pid / "source.py") == h
        rec = json.loads((d / "library" / pid / "record.json").read_text())
        assert rec["acquired_for"] == "open_microwave_recovery" and rec["status"].startswith("experimental") and f"completed {K.EVIDENCE[pid]} of the 12" in rec["development_evidence"]
    assert all("development_evidence" not in json.loads((d / "library" / p / "record.json").read_text()) for p in TL.STACKING)
    assert not (d / "external").exists()
    assert sorted(p.name for p in (d / "continuation").iterdir()) == ["k1A_score1_v1", "k1A_score2_v2", "k1A_score3_v3"]   # the consumed session's score exports (turn 126)
    assert len([p for p in d.iterdir() if p.name.startswith("case_")]) == 12


@built
def test_tampering_with_the_folder_is_caught(tmp_path):
    d = tmp_path / "agent"
    shutil.copytree(K.AGENT["A"], d)
    (d / "library/cap_94029faa8960/source.py").write_text((d / "library/cap_94029faa8960/source.py").read_text() + "\n# changed\n")
    assert K.library_refusals(d) != []
    shutil.copyfile(E4.DOCS / "E4_RESULTS.md", d / "case_02" / "notes.md")
    assert any("E4_RESULTS.md" in b for b in K.exposure_refusals(d))
    other = sorted((E4.DOCS / "e4_run").rglob("v2.py"))
    if other:                                                  # an earlier program that is not one of the three sources
        shutil.copyfile(other[0], d / "library" / "v2.py")
        assert any("v2.py" in b for b in K.exposure_refusals(d))
    (d / "panel.json").write_text("{}\n")
    assert any("not E2's arm A folder" in b for b in K.inputs_refusals(d))
    assert K.evidence_refusals(d) != []


def test_the_three_sources_are_the_only_earlier_programs_left_out_of_the_trusted_list():
    held = {p.resolve() for p in K.trusted_files()}
    for pid in SOURCES:
        assert (ROOT / CR.value(TL.load()["records"][pid], "source_location")).resolve() not in held
    assert (E4.DOCS / "E4_RESULTS.md").resolve() in held and (K.DOCS / "K_CRITERIA.json").resolve() in held and (K.DOCS / "K_PROTOCOL.md").resolve() in held


def test_no_authorization_exists_and_the_consumed_session_cannot_run_again():
    assert not K.paths("A")["auth"].exists() and K.paths("A")["run"].exists()      # K1 ran once in turn 126; its record is consumed and kept in k1_run
    done = json.loads((K.DOCS / "k1_run/m10k1_acquire_A_authorization_consumed.json").read_text())
    assert done["status"].startswith("CONSUMED") and done["authorized"] is False and done["library_execution"]["authorized"] is False
    assert done["launch_manifest"] == K.manifest() and done["library_execution"]["programs"] == K.M.grant_proposal()["programs"]
    assert K.M.grant_exact_refusal(done["library_execution"]) == "no grant from the user to run stored programs"
    assert K.launch_refusal() == "no grant from the user to run stored programs"
    assert not list(K.DOCS.glob("*authorization*.json"))
    with pytest.raises(SystemExit):
        K.launch()


def test_the_limits_are_e2s_and_the_frozen_modules_are_unchanged():
    e2 = json.loads(K.E2_MANIFEST.read_text())
    assert K.CAPS == e2["caps"] and K.CFG["max_cost_usd"] == 5.0 and K.CFG["max_requests"] == 30 and K.CFG["max_score_calls"] == 3
    e4 = json.loads((E4.DOCS / "manifest_e4_B.json").read_text())["modules_sha256"]
    for f in ("m10_mw2.py", "m10_mw2_toolhost.py", "m10_mw2_panel.py", "m10_mw3.py", "m10_mw4.py", "m10_mw4_provenance.py", "m7_library_execution.py", "m10_compose3.py", "acquisition_harness_v2.py"):
        assert sha(ROOT / f) == e4[f], f


def test_the_criteria_are_frozen_and_the_committed_manifest_is_the_current_one():
    c = json.loads(K.CRITERIA.read_text())
    q = c["minimum_for_k2"]
    assert q["all_required"] is True and q["Q2_stored_execution_acted"]["min_situations"] == 3 and q["Q4_development_outcome"] == {**q["Q4_development_outcome"], "completed_min": 9, "lost_max": 1}
    assert q["Q5_functional_contribution"]["min_moving_calls"] == 3 and set(c["outcomes_without_k2"]) == {"unchanged_single_call", "no_stored_execution", "below_Q4_or_Q5"}
    assert {k: c["reference_development_counts"][k] for k in K.EVIDENCE} == K.EVIDENCE
    m = json.loads((K.DOCS / "manifest_k1_A.json").read_text())
    assert m["data_sha256"]["K_CRITERIA.json"] == sha(K.CRITERIA) and m["data_sha256"]["K_PROTOCOL.md"] == sha(K.PROTOCOL)
    assert m["library_grant_proposal"] == K.M.grant_proposal() and m["k1"]["stored_programs"] == list(K.LIBRARY_IDS) and m["k1"]["shelf"] is None
    if K.AGENT["A"].exists():
        assert m == K.manifest() and m["k1"]["feasibility"]["fits"] is True and all(m["k1"][k] is True for k in ("text_is_e3_arm_A_plus_the_library_sentences", "inputs_are_e2s_outside_the_library", "library_is_pinned", "nothing_else_of_earlier_sessions"))


def test_nothing_of_the_held_out_block_is_named_in_the_module_or_the_agent_text():
    for text in (Path(K.__file__).read_text(), K.prompt()):
        assert not any(str(s) in text for s in range(15100, 15140))
