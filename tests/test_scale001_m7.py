"""SCALE001-M7-R1: capability library, retrieval, dependency compatibility, experience memory, trace projection,
contract fixtures, H0 manifest and the M8 interface. Pure Python; no model call, no simulator, no GPU."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m7_capability_record as CR  # noqa: E402
import m7_contract_fixtures as FX  # noqa: E402
import m7_experience as EXP  # noqa: E402
import m7_h0_manifest as H0  # noqa: E402
import m7_interface as IF  # noqa: E402
import m7_library as LIB  # noqa: E402
import m7_library_access as ACC  # noqa: E402
import m7_trace_projection as TP  # noqa: E402

V3, V3S = "cap_1efe54cf8c5d", "cap_58481ab9a5f1"
V3_SHA, V3S_SHA = "1efe54cf8c5d28b4256fc6f75da614c1917a33fd6dca5f555316695e1ba4d214", "58481ab9a5f10474663e69c6647bdf41e5d266f4a0a73257960f84fcea5248a3"
local = pytest.mark.skipif(not (ROOT / "traces/ag007r/registry_promoted/lifecycle.json").exists(), reason="AG registries live in the git-ignored traces/ directory")
projected = pytest.mark.skipif(not (FX.PROJ / "manifest.json").exists(), reason="projections are outside the repository (m7_trace_projection.py apply)")


@pytest.fixture(scope="module")
def lib():
    return LIB.load()


def _spec(tmp_path, path, edit):
    s = json.loads((ROOT / path).read_text())
    edit(s)
    f = tmp_path / "spec.json"
    f.write_text(json.dumps(s))
    return str(f)


# ---------------------------------------------------------------- H0 baseline

def test_h0_manifest_is_unchanged_and_independent_of_m7():
    assert H0.verify() == []
    assert H0.sha(H0.OUT) == H0.OUT.with_suffix(".sha256").read_text().strip()
    m = json.loads(H0.OUT.read_text())
    files = set(m["import_closure"]["files"]) | {f for r in m["roles"].values() for f in r if f.endswith(".py")}
    assert len(files) > 30 and not [f for f in files if "m7_" in (ROOT / f).read_text()]
    assert m["constructed"]["tools"]["names"] == ["run_python", "save_program", "check_program", "score_program", "finish"]
    assert "registry_retrieval" in m["roles"] and "NO registry" in m["notes"]["registry_retrieval"]


def test_h0_manifest_is_written_once():
    assert H0.OUT.exists()                                                   # never let this test create the manifest
    assert "exists" in __import__("subprocess").run([sys.executable, str(ROOT / "m7_h0_manifest.py"), "freeze"], capture_output=True, text=True).stderr


# ---------------------------------------------------------------- library: deterministic rebuild, provenance, no fabrication

def test_frozen_m4_implementations_and_protocols_are_unchanged():
    h = json.loads((ROOT / "docs/scale001/m4rc/rcv1_closure.json").read_text())["preserved_hashes"]
    for key, path in (("comparison_protocol_v2_final", "docs/scale001/m4rc/comparison_protocol_v2_final.json"), ("provider_v3", "docs/scale001/m4a1/session/selected/restore_block_stack_v3_1efe54cf8c5d.py"),
                      ("provider_v3s", "docs/scale001/m4rc/derived/restore_block_stack_v3s_58481ab9a5f1.py"), ("recorder_m4rc", "scale001_eval_recorder_m4rc.py"),
                      ("rcv1_analysis", "docs/scale001/m4rc/v1/rcv1_analysis.json")):
        assert LIB.sha(path) == h[key], key
    fz = json.loads((ROOT / "docs/scale001/m4rc/r1/protocol_v2_freeze.json").read_text())["sha256"]
    assert LIB.sha("scale001_m3_runtime.py") == fz["runtime_m3"] and LIB.sha("scale001_eval_recorder_m4.py") == fz["frozen_recorder_m4"] and LIB.sha("scale001_m4rc_provenance.py") == fz["ownership_rules"]


@local
def test_library_rebuilds_byte_identically_from_the_sources():
    a, b = LIB.products(), LIB.products()
    assert a == b
    assert {n: (LIB.OUT / n).read_text() for n in a} == a


def test_every_record_is_well_formed_and_every_field_has_a_basis_or_an_explicit_gap(lib):
    assert lib["n_records"] == len(lib["records"]) >= 21
    for r in lib["records"].values():
        assert CR.validate(r) == []
    for path, h in lib["sources"].items():
        assert LIB.sha(path) == h, path


def test_v3_and_v3s_carry_their_actual_origin_hashes_and_statuses(lib):
    v3, v3s = lib["records"][V3], lib["records"][V3S]
    assert (CR.value(v3, "implementation_sha256"), CR.value(v3s, "implementation_sha256")) == (V3_SHA, V3S_SHA)
    assert LIB.sha(CR.value(v3, "source_location")) == V3_SHA and LIB.sha(CR.value(v3s, "source_location")) == V3S_SHA
    assert (CR.value(v3, "provenance"), CR.value(v3s, "provenance")) == ("autonomously_acquired", "human_authored")
    for r in (v3, v3s):
        assert CR.gaps(r) == [] and CR.states(r) == {} and CR.value(r, "promotion_status") == "none" and CR.value(r, "lifecycle_status")["state"] == "unregistered"
        assert all(b["from"] in lib["sources"] for f in r["fields"].values() for b in f["basis"])
    assert CR.value(v3, "validation_evidence")["RC-V1 (separate experiment) taxonomy"]["experiment_level"].startswith("D:")
    assert "not pooled" in CR.value(v3, "validation_evidence")["experiments are not pooled"]
    assert CR.value(v3s, "validation_evidence")["acquisition gate"].startswith("UNAVAILABLE")


def test_rejected_and_parked_mug_providers_keep_their_actual_states(lib):
    st = {p: set(CR.states(lib["records"][p]).values()) for p in ("cap_b08ea4845d47", "cap_f23f5ecffa1a", "cap_83a418365880", "cap_b34f2d2ecb13")}
    assert st == {"cap_b08ea4845d47": {"rejected"}, "cap_f23f5ecffa1a": {"rejected"}, "cap_83a418365880": {"rejected"}, "cap_b34f2d2ecb13": {"candidate"}}
    assert any(k.startswith("lineage parked") for k in CR.value(lib["records"]["cap_b34f2d2ecb13"], "known_limitations"))
    assert CR.is_unavailable(lib["records"]["cap_b08ea4845d47"]["fields"]["ownership_semantics"])


def test_a_record_cannot_carry_a_value_without_a_basis():
    r = copy.deepcopy(LIB.load()["records"][V3])
    r["fields"]["promotion_status"] = {"value": "promoted", "basis": [], "kind": "extracted"}
    assert any("promotion_status" in b for b in CR.validate(r))
    del r["fields"]["ownership_semantics"]
    assert "missing field ownership_semantics" in CR.validate(r)


@local
@pytest.mark.parametrize("edit,why", [
    (lambda s: s["capabilities"][V3]["fields"].__setitem__("promotion_status", {"ptr": "CL2#/record/no_such_key"}), "does not resolve"),
    (lambda s: s["capabilities"][V3]["fields"]["functional_interface"]["basis"].append("RI::text that is not in the file"), "text not found"),
    (lambda s: s["capabilities"][V3]["fields"].__setitem__("implementation_sha256", {"ptr": "PV#/sha256"}), "sha256 differs"),
    (lambda s: s["aliases"].__setitem__("CL2", "docs/scale001/m4rc/no_such_file.json"), "missing source"),
    (lambda s: s["capabilities"][V3]["fields"]["lifecycle_status"]["value"].__setitem__("closure", "Cl2#/status"), "known source"),     # mistyped alias
    (lambda s: s["capabilities"][V3]["fields"].__setitem__("promotion_status", {"value": "promoted", "basis": []}), "basis"),
    (lambda s: s["capabilities"][V3S]["fields"]["validation_evidence"]["ptrs"].__setitem__("acquisition gate", "UNAVAILABLE; passed 21/21"), "gap marker"),
])
def test_library_build_fails_closed_on_a_broken_pointer_quote_hash_source_alias_or_gap_marker(tmp_path, monkeypatch, edit, why):
    monkeypatch.setattr(LIB, "SPEC", _spec(tmp_path, LIB.SPEC, edit))
    with pytest.raises(LIB.BuildError, match=why):
        LIB.Builder().build()


# ---------------------------------------------------------------- retrieval and runtime eligibility

def test_retrieval_is_scoped_by_purpose_and_never_makes_a_library_member_executable(lib, tmp_path):
    L = ACC.Library(log=tmp_path / "log.jsonl")
    regs = sorted({g for r in lib["records"].values() for g in CR.states(r)})
    assert set(L.list("research_inspection")["allowed"]) == set(L.list("acquisition_reference")["allowed"]) == set(lib["records"])
    never = {V3, V3S, "cap_b08ea4845d47", "cap_f23f5ecffa1a", "cap_83a418365880", "cap_b34f2d2ecb13"}
    for g in regs:
        run, comp = set(L.list("runtime_execution", registry=g)["allowed"]), set(L.list("candidate_composition", registry=g)["allowed"])
        assert not never & (run | comp) and run <= comp
        assert all(CR.states(lib["records"][p])[g] == "active" for p in run) and all(CR.states(lib["records"][p])[g] in ("active", "alternative") for p in comp)
    assert L.list("runtime_execution")["allowed"] == {} == L.list("candidate_composition")["allowed"]   # no registry named -> nothing
    sup = "traces/ag011q/stream/registry"                                    # cap_a38b92b4eba5 is superseded here and active elsewhere
    if sup in regs:
        assert "cap_a38b92b4eba5" in L.list("candidate_composition", registry=sup)["excluded"] and "cap_e0d024e6917c" in L.list("candidate_composition", registry=sup)["allowed"]
    assert L.get(V3, "acquisition_reference")["usable_as"].startswith("negative or unconfirmed")
    for bad in (lambda: L.get(V3, "runtime_execution", regs[0]), lambda: L.get(V3S, "candidate_composition"), lambda: L.list("anything"), lambda: L.read_source(V3, "runtime_execution")):
        with pytest.raises(ACC.Refused):
            bad()
    assert "class RecoveryCapability" in L.read_source(V3, "research_inspection")
    s = L.search("restore a disrupted block stack", "acquisition_reference")
    assert [x["id"] for x in s[:2]] == [V3, V3S] and s == L.search("restore a disrupted block stack", "acquisition_reference")
    assert L.search("restore a disrupted block stack", "candidate_composition") == [] and V3 not in [x["id"] for x in L.search("restore a disrupted block stack", "candidate_composition", registry=regs[0])]
    log = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert len(log) >= 10 and {"op", "purpose", "returned"} <= set(log[0])


def test_runtime_eligibility_is_computed_from_the_named_registry_only(lib):
    r = copy.deepcopy(lib["records"][V3])
    assert not CR.runtime_eligible(r, "traces/ag011q/stream/registry") and not CR.runtime_eligible(r, None)
    r["fields"]["promotion_status"]["value"] = "promoted"                  # an edited flag changes nothing
    assert not CR.runtime_eligible(r, "traces/ag011q/stream/registry")
    r["fields"]["lifecycle_status"]["value"]["registries"] = [{"registry": "X", "state": "candidate"}]
    assert not CR.runtime_eligible(r, "X") and not CR.validated_anywhere(r)


# ---------------------------------------------------------------- dependency-contract compatibility

def _ctx(lib):
    v3 = lib["records"][V3]
    return {"runtime_sha256": CR.value(v3, "backend_compatibility")["runtime_sha256_ptr"], "action_layout": CR.value(v3, "supported_actions")["layout"],
            "embodiment": CR.value(v3, "backend_compatibility")["embodiment"], "simulator": "RoboTwin"}


def test_dependency_compatibility_reports_each_dimension_and_fails_closed(lib):
    fail = lambda r: sorted(d for d, v in r["checks"].items() if v["ok"] is not True)  # noqa: E731
    ctx, req = _ctx(lib), {"interface": "1", "ownership": "continuation", "needs_status": "completed"}
    assert set(ACC.DIMENSIONS) == set(ACC.check_dependency(req, lib["records"][V3], ctx)["checks"])
    assert fail(ACC.check_dependency(req, lib["records"][V3], ctx)) == ["validation_status"]                       # unconfirmed: never a satisfied dependency
    assert fail(ACC.check_dependency(req, lib["records"][V3S], ctx)) == ["execution_contract", "validation_status"]  # v3s was never evaluated under continuation
    assert fail(ACC.check_dependency({**req, "interface": "2"}, lib["records"][V3], ctx)) == ["validation_status", "version"]
    assert "observation_schema" in fail(ACC.check_dependency(req, lib["records"][V3], {**ctx, "runtime_sha256": "0" * 64}))
    assert "simulator_backend" in fail(ACC.check_dependency(req, lib["records"][V3], {**ctx, "simulator": "robosuite"}))
    assert ACC.check_dependency(req, lib["records"][V3], {})["missing"] == ["observation_schema", "action_interface", "robot_embodiment", "simulator_backend", "validation_status"]
    ag = next(r for r in lib["records"].values() if CR.validated_anywhere(r))  # validated, but no contract metadata recorded
    g = next(k for k, v in CR.states(ag).items() if v in ("active", "alternative"))
    r = ACC.check_dependency(req, ag, ctx, registry=g)
    assert not r["compatible"] and r["checks"]["validation_status"]["ok"] is True and len(r["missing"]) >= 5
    ok = copy.deepcopy(lib["records"][V3])                                    # the check CAN pass: only the validation state stops v3
    ok["fields"]["lifecycle_status"]["value"]["registries"] = [{"registry": "X", "state": "active"}, {"registry": "Z", "state": "superseded"}]
    assert ACC.check_dependency(req, ok, ctx, registry="X")["compatible"]
    assert not ACC.check_dependency(req, ok, ctx)["compatible"] and not ACC.check_dependency(req, ok, ctx, registry="Y")["compatible"] and not ACC.check_dependency(req, ok, ctx, registry="Z")["compatible"]
    for field, bad in (("ownership_semantics", {"evaluated_modes": "UNAVAILABLE: continuation never evaluated"}), ("termination_conditions", {"runtime_statuses_allowed": "completed"})):
        odd = copy.deepcopy(ok)                                               # a string where a mapping / list is expected must not pass a substring test
        odd["fields"][field]["value"] = {**odd["fields"][field]["value"], **bad}
        r = ACC.check_dependency(req, odd, ctx, registry="X")
        assert not r["compatible"] and r["checks"]["execution_contract"]["ok"] is None


# ---------------------------------------------------------------- experience records and failure memory

def test_experience_rebuilds_identically_and_keeps_three_levels():
    assert EXP.OUT.read_text() == EXP.text_of()
    d = json.loads(EXP.OUT.read_text())
    assert all(LIB.sha(p) == h for p, h in d["level_1_raw_evidence"].items())
    for e in d["level_2_experiences"].values():
        assert set(e["fields"]) == set(EXP.FIELDS)
        hi = e["fields"]["human_intervention"]
        assert hi["count_documented"] == len(hi["items"]) and all(i["basis"]["from"] in d["level_1_raw_evidence"] for i in hi["items"]) and "lower bound" in hi["count_is"]
        assert all(CR.is_unavailable(e["fields"][k]) or e["fields"][k]["epistemic"] in EXP.EPISTEMIC for k in EXP.NEEDS_EPISTEMIC)
    ids = set(d["level_2_experiences"]) | set(d["level_2_failures"])
    assert all(l["supports"] and set(l["supports"]) <= ids and l["epistemic"] in ("hypothesis", "recommendation") for l in d["level_3_lessons"].values())
    assert "NOT inferred" in d["human_intervention_definition"]


def test_failure_memory_is_lineage_specific_and_keeps_levels_and_statuses_apart():
    m = EXP.Memory()
    with pytest.raises(ValueError):
        m.failures()                                                         # no generic 'all lessons' query
    loc = m.failures(lineage="localize_object")
    assert {f["id"] for f in loc} == {"fail_dark_object_gate", "fail_post_release_tracking", "fail_family_b_premanipulation_offset"}
    rej = next(f for f in loc if f["diagnosis"]["status"] == "rejected_hypothesis")
    assert rej["diagnosis"]["warning"] == EXP.WARN and "REJECTED HYPOTHESIS" in EXP.render([rej])
    assert all("warning" not in f["diagnosis"] for f in loc if f is not rej)
    sysf = m.failures(capability=V3S, level="system_level")
    assert [f["id"] for f in sysf] == ["fail_post_handoff_knock_off"] and sysf[0]["diagnosis"]["status"] == "undetermined" and sysf[0]["causal_attribution"].startswith("UNDETERMINED")
    assert "not judged to have had no contribution" in sysf[0]["causal_attribution"]
    assert m.failures(capability=V3S, level="provider_action")[0]["id"] == "fail_provider_compute_overrun"
    own = m.failures(capability=V3, signature="own gripper release creates trigger")[0]
    assert own["id"] == "fail_own_release_retrigger" and own["level"] == "execution_contract" and own["repair"]["outcome"] == "partially"
    assert {s for f in m.d["level_2_failures"].values() for s in [f["stage"].split(" /")[0]]} >= {"SCALE001-M3-P1", "SCALE001-M4-A1", "SCALE001-M4-V1", "SCALE001-M4-RC-R0", "SCALE001-M4-RC-V1"}
    ls = m.lessons_for(sysf)
    assert {l["id"] for l in ls} == {"lesson_handoff_is_a_risk_hypothesis", "lesson_separate_action_and_system_evidence"} and all(l["supported_here_by"] for l in ls)
    assert next(l for l in ls if "handoff" in l["id"])["epistemic"] == "hypothesis"


@local
@pytest.mark.parametrize("edit,why", [
    (lambda s: s["experiences"]["exp_rcv1_evaluation"]["fields"]["objective"].__setitem__("basis", []), "non-empty basis"),
    (lambda s: s["failures"]["fail_post_handoff_knock_off"]["repair"].__setitem__("basis", []), "non-empty basis"),
    (lambda s: s["failures"]["fail_post_handoff_knock_off"]["diagnosis"].__setitem__("text", "Cl2#/status"), "known source"),
    (lambda s: s["lessons"]["lesson_ownership_as_contract_field"]["supports"].append("no_such_id"), "lesson"),
    (lambda s: s["lessons"]["lesson_ownership_as_contract_field"].__setitem__("epistemic", "measured"), "lesson"),
    (lambda s: s["failures"]["fail_post_handoff_knock_off"]["diagnosis"].__setitem__("status", "proven"), "diagnosis status"),
    (lambda s: s["failures"]["fail_post_handoff_knock_off"]["capabilities"].append("cap_000000000000"), "unknown experience or capability"),
    (lambda s: s["experiences"]["exp_rcv1_evaluation"]["fields"]["evaluation_result"].pop("epistemic"), "epistemic label"),
    (lambda s: s["experiences"]["exp_rcv1_evaluation"]["fields"]["human_intervention"]["items"].append({"type": "authoring", "ref": "CL2#/no_such_key"}), "does not resolve"),
])
def test_experience_build_rejects_unsupported_lessons_statuses_and_undocumented_interventions(tmp_path, monkeypatch, edit, why):
    monkeypatch.setattr(EXP, "SPEC", _spec(tmp_path, EXP.SPEC, edit))
    with pytest.raises(LIB.BuildError, match=why):
        EXP.build()


# ---------------------------------------------------------------- information boundary (deliberately inserted prohibited fields)

SUMMARY = {"episode": 3, "seed": 10825, "steps": 430, "wall_s": 1.0, "instruction": "stack", "recorder": "r", "success_signal_seen": True, "closed_by": "terminated",
           "plan": {"env_seed": 10825, "policy_seed": 0, "rollout": 4, "arm": "F", "capability": "/home/u/x/restore_v3.py", "ownership": "continuation", "evaluator_seed_replaced": [10828]},
           "interventions": [{"step": 340, "arm": "F", "kind": "capability", "instruction": "original", "oracle_status": "satisfied"}],
           "trigger_candidates": [{"release_step": 290, "release_index": 2, "trigger_step": 340, "release_source": "vla", "acted": True, "not_acted_because": None,
                                   "oracle": {"status": "satisfied", "values": [True]}}],
           "capability": {"steps_under_capability": 0, "invocations": [{"invocation": 1, "start_step": 340, "end": "abstain", "steps": 0, "wall_s": 0.7, "calls": 1, "compute_s": 0.3,
                                                                         "decisions": [{"step": 340, "status": "abstain", "evidence": "intact", "n_actions": None, "compute_s": 0.1, "wall_s": 0.2}]}]},
           "object_poses": {"block1": [0, 0, 0]}, "privileged": {"task_entities": 1}, "ANTHROPIC_API_KEY": "x"}


def test_projection_drops_every_inserted_prohibited_field_and_keeps_the_permitted_ones():
    out, dropped = TP.project("episode_summary", SUMMARY)
    assert set(dropped) == {"/success_signal_seen", "/closed_by", "/plan/evaluator_seed_replaced", "/interventions/[]/oracle_status", "/trigger_candidates/[]/oracle", "/object_poses", "/privileged",
                            "/ANTHROPIC_API_KEY"}
    text = json.dumps(out)
    assert not [w for w in ("oracle", "success", "closed_by", "privileged", "object_poses", "API_KEY", "10828", "/home/") if w in text]
    assert out["plan"]["capability"] == "restore_v3.py" and out["trigger_candidates"][0]["release_source"] == "vla" and out["capability"]["invocations"][0]["decisions"][0]["status"] == "abstain"
    step, d = TP.project("episode_step", {"step": 1, "t": 0.0, "source": "policy", "action": [0.0] * 14, "state": [0.0] * 14, "reward": 1.0, "is_success": True, "terminated": True, "truncated": False})
    assert set(step) == {"step", "t", "source", "action", "state"} and len(d) == 4
    score = {"criteria": {"restored_disrupted": {"value": 0.9, "n": 21}}, "selection_D": 0.08, "eligible": True, "harness_error": None,
             "outcomes": {"counts": {"restored": 19}, "items": {"acq/n01": {"outcome": "restored", "end": "completed", "steps_used": 164, "blocks_lifted": 1, "evidence": "ok", "b2_on_b1_end": True}}},
             "per_item": [{"id": "acq/n01", "start_b2_on_b1": False, "success": True, "moved_m": {"block1": 0.001}, "construct_valid": True}]}
    s, d = TP.project("acquisition_score", score)
    assert sorted(d) == ["/outcomes/items/acq/n01/b2_on_b1_end", "/per_item"] and "per_item" not in s and s["outcomes"]["items"]["acq/n01"]["outcome"] == "restored"
    rt, d = TP.project("runtime_row", {"step": 4, "qpos_measured": [0.0] * 12, "gripper_cmd": [1.0, 1.0], "actor_poses": {"block1": [0.0] * 7}, "cameras": {"head_camera": {"K": [[1.0]], "depth": [[0.5]]}}})
    assert sorted(d) == ["/actor_poses", "/cameras/head_camera/depth"] and "actor_poses" not in rt


@pytest.mark.parametrize("kind,rec", [
    ("episode_summary", {**SUMMARY, "steps": "430"}),                                           # wrong type
    ("episode_summary", {**SUMMARY, "instruction": {"text": "stack", "oracle": 1}}),             # an object where a string is allowed
    ("session_tool", {"t": 1.0, "kind": "tool", "name": "run_python", "seconds": 1.0, "is_error": False, "result": "ANTHROPIC_API_KEY=sk-ant-abc"}),
    ("session_tool", {"t": 1.0, "kind": "tool", "name": "run_python", "seconds": 1.0, "is_error": False, "result": "open('/proc/1/environ')"}),
    ("episode_summary", {**SUMMARY, "seed": 10625}),                                             # protected M4-C1 pool
    ("episode_summary", {**SUMMARY, "plan": {**SUMMARY["plan"], "env_seed": 10950}}),            # protected RC-C1 pool
    ("episode_summary", {**SUMMARY, "seed": 5, "env_seed": 5, "plan": {**SUMMARY["plan"], "env_seed": 10625}}),   # a harmless top-level seed must not shadow plan.env_seed
    ("episode_summary", {**SUMMARY, "plan": {**SUMMARY["plan"], "arm": "B"}}),                   # in recorder arms B / E `acted` is the oracle's verdict
    ("episode_summary", {**SUMMARY, "plan": {**SUMMARY["plan"], "arm": "E"}}),
    ("episode_summary", [SUMMARY]),
    ("privileged_row", {"step": 1}),                                                             # no schema
])
def test_projection_fails_closed(kind, rec):
    with pytest.raises(TP.ProjectionError):
        TP.project(kind, rec)


@pytest.mark.parametrize("path", ["out/rcv1_p00/privileged/priv_stack_blocks_three_seed10800_ep00.jsonl", "out/x/priv_a.jsonl", "out/c1/record/ep00_seed10612/summary.json",
                                  "out/rcc1/record/ep00_seed10900/summary.json", "out/contact4/record/seed3/summary.json", "out/contact4/record/episodes.jsonl", "scale001_m4r1_scorer.py",
                                  "out/x/obs.npz", "out/x/Privileged/a.jsonl", "out/x/privileged_v2/a.jsonl", "out/x/record/ep00_Seed10900/summary.json", "out/x/record/ep00_seed-10900/summary.json",
                                  "out/x/record/ep00_10900/summary.json", "out/x/record/10612.JSON"])
def test_projection_refuses_privileged_protected_and_non_record_sources(path):
    with pytest.raises(TP.ProjectionError):
        TP.guard_path(path)
    assert TP.guard_path("out/rcv1_p00/record/ep00_seed10800/summary.json") == [10800]


def test_projection_guard_resolves_relative_paths_and_symlinks_and_needs_a_seed_for_seedless_rows(tmp_path, monkeypatch):
    prot, priv, ok = tmp_path / "record/ep00_seed10900", tmp_path / "privileged", tmp_path / "record/ep00_seed10800"
    for d in (prot, priv, ok, tmp_path / "noseed"):
        d.mkdir(parents=True)
    row = json.dumps({"step": 1, "t": 0.0, "source": "policy", "action": [0.0], "state": [0.0], "reward": 1.0})
    for f in (prot / "steps.jsonl", priv / "priv_x.jsonl", ok / "steps.jsonl", tmp_path / "noseed/steps.jsonl"):
        f.write_text(row + "\n")
    (ok / "link.jsonl").symlink_to(priv / "priv_x.jsonl")
    monkeypatch.chdir(prot)
    for bad in ("steps.jsonl", ok / "link.jsonl", tmp_path / "noseed/steps.jsonl"):   # relative name inside a protected dir; symlink into privileged; no seed in the path
        with pytest.raises(TP.ProjectionError):
            TP.project_file("episode_step", bad)
    r = TP.project_file("episode_step", ok / "steps.jsonl", tmp_path / "out.jsonl")
    assert r["rows"] == 1 and r["dropped_keys"] == ["/reward"] and "reward" not in (tmp_path / "out.jsonl").read_text()
    assert r["projection_sha256"] == __import__("hashlib").sha256((tmp_path / "out.jsonl").read_bytes()).hexdigest()


def test_the_independent_key_scan_catches_a_privileged_key_if_a_schema_were_widened(monkeypatch):
    wide = copy.deepcopy(TP.SCHEMAS)
    wide["episode_summary"]["success_signal_seen"] = (TP.BOOL,)
    wide["episode_summary"]["trigger_candidates"][0]["oracle"] = {"status": (TP.STR,), "values": [(TP.BOOL,)]}
    monkeypatch.setattr(TP, "SCHEMAS", wide)
    with pytest.raises(TP.ProjectionError, match="privileged key"):
        TP.project("episode_summary", SUMMARY)


@projected
def _archived_sha(source, _cache={}):
    if not _cache:
        for f in (ROOT / "docs/scale001/archive/manifests").glob("*.tsv"):
            _cache.update((r.split("\t")[0], r.split("\t")[2]) for r in f.read_text().splitlines())
    return _cache[source.split("/out/", 1)[1]]


def test_no_privileged_key_or_protected_seed_in_any_stored_projection():
    man = json.loads((FX.PROJ / "manifest.json").read_text())
    assert man == json.loads((ROOT / "docs/scale001/m7/trace_projection_manifest.json").read_text()) and man["n_files"] >= 400
    n = 0
    for f in FX.PROJ.rglob("*.json*"):
        if f.name == "manifest.json":
            continue
        for line in f.read_text().splitlines():
            row = json.loads(line)
            TP.assert_clean(row)
            seed = row["record"].get("seed")
            assert seed is None or not any(seed in r for r in TP.PROTECTED_SEEDS)
            n += 1
    assert n == man["n_rows"]
    for m in man["files"][::20]:                                              # the committed manifest matches what is on disk
        src = ROOT.parent / m["source"]                                       # archived since M8-R0: the archive manifest holds the original sha256
        assert (LIB.sha("../" + m["source"]) if src.exists() else _archived_sha(m["source"])) == m["source_sha256"]
    assert {"/success_signal_seen", "/trigger_candidates/[]/oracle", "/per_item", "/interventions/[]/oracle_status"} <= set(man["dropped_key_paths_all"])
    assert not [m["source"] for m in man["files"] if "privileged" in m["source"]]


# ---------------------------------------------------------------- contract fixtures

@projected
def test_offline_contract_fixtures_hold_and_match_the_stored_result():
    res = FX.offline()
    assert res["all_pass"] and len(res["fixtures"]) == 6
    assert json.loads(json.dumps(res)) == json.loads((ROOT / "docs/scale001/m7/fixtures/offline_fixtures.json").read_text())


def test_stored_live_replay_reproduces_the_two_known_behaviours():
    r = json.loads((ROOT / "docs/scale001/m7/fixtures/live_replay.json").read_text())
    assert r["n_inputs"] == 10 == r["v3_counts_own_release"] and all(r["known_facts_reproduced"].values())
    assert r["own_release_unlocks_top_branch"] == r["v3s_contract_abstention"] == 9
    for row in r["rows"]:
        assert row["v3_real"]["n_stack_releases"] == row["v3_constructed"]["n_stack_releases"] + 1
        assert row["v3s_real"]["n_actions"] is None and row["v3_constructed"]["n_actions"] is None            # nothing acted in any replay


# ---------------------------------------------------------------- M8 interface

def test_m8_interface_keeps_evaluators_and_h0_outside_the_mutable_space(tmp_path):
    assert IF.INTERFACE_VERSION == "m7-m8/1"
    for p in ("scale001_eval_recorder_m4rc.py", "scale001_m3_runtime.py", "scale001_m4r1_scorer.py", "scale001_m4a1_coder.py", "m7_trace_projection.py", "docs/scale001/m4rc/comparison_protocol_v2_final.json",
              "tests/test_scale001_m7.py", "/etc/hosts", "scale001_m1b2_labels.py", "scale001_m4rc_v1_driver.py", "scale001_priv_recorder.py", "src/robot_agent/isolation.py", ".venv/lib/x.py", "json.py",
              "scale001_m8_harness_h1.py", "m8_candidates/../scale001_m3_runtime.py"):
        assert not IF.is_mutable(ROOT / p if not p.startswith("/") else p), p              # default deny
    assert IF.is_mutable(ROOT / IF.CANDIDATE_DIR / "h1/harness.py")
    a = IF.Archive(tmp_path / "archive")
    tr = tmp_path / "tr"
    tr.mkdir()
    (tr / "ep.json").write_text(json.dumps({"kind": "episode_summary", "record": TP.project("episode_summary", SUMMARY)[0]}) + "\n")
    e = a.add("h1", "H0", {"harness.py": "X = 1\n"}, {"max_turns": 60}, traces_dir=tr, objectives={"quality": 0.9, "usd": 2.3})
    assert e["evaluation"].startswith("none") and a.source("h1") == {"harness.py": "X = 1\n"} and a.traces("h1") == ["traces/ep.json"]
    with pytest.raises(FileExistsError):
        a.add("h1", "H0", {}, {})
    with pytest.raises(ValueError):
        a.add("h2", "nope", {}, {})
    for bad in (json.dumps({"record": {"oracle": {"status": "satisfied"}}}), json.dumps({"kind": "episode_summary", "record": {"scene": 10950, "solved": True}}), json.dumps([[10950, 1]]),
                json.dumps({"kind": "episode_summary", "record": {**SUMMARY}}), "{\n \"pretty\": 1\n}", json.dumps({"kind": "episode_summary", "record": {"seed": 10950, "plan": {"arm": "F"}}})):
        (tr / "bad.json").write_text(bad + "\n")
        with pytest.raises(TP.ProjectionError):
            a.add("h3", "h1", {}, {}, traces_dir=tr)                         # only a row the allowlist maps onto itself may enter an archive
    (tr / "bad.json").unlink()
    (tr / "notes.txt").write_text("free text")
    with pytest.raises(TP.ProjectionError):
        a.add("h3", "h1", {}, {}, traces_dir=tr)
    (tr / "notes.txt").unlink()
    for bad_id in ("../x", "a/b", ""):
        with pytest.raises(ValueError):
            a.add(bad_id, "H0", {}, {})
    ents = a.list() + [{"id": "h4", "objectives": {"quality": 0.9, "usd": 3.0}}, {"id": "h5", "objectives": {"quality": 0.95, "usd": 5.0}}, {"id": "h6", "objectives": {}}]
    assert not (tmp_path / "archive/h3").exists()
    assert IF.pareto_front(ents, {"quality": "max", "usd": "min"}) == {"front": ["h1", "h5"], "incomplete": ["h6"]}
    assert IF.instance_front({"a": {"i1": 1, "i2": 0}, "b": {"i1": 0, "i2": 1}, "c": {"i1": 0, "i2": 0}}) == {"a": ["i1"], "b": ["i2"]}
    x = IF.experience(capability=V3S, signature="knocked off after handoff")
    assert x["failures"][0]["id"] == "fail_post_handoff_knock_off" and x["lessons"]
    q = IF.evaluation_request("h1", "docs/scale001/m4rc/comparison_protocol_v2_final.json", "development (to be declared)")
    assert q["protocol_sha256"].startswith("ddace7c8b6ce") and q["verdict"] is None and q["status"] == "requested"
