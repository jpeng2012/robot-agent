"""SCALE001-M10 C1 provenance-based export policy (m10_export_policy, user turn 18 A). CPU only: a synthetic collection run
in the real layout (program, stage_raw, scorer record, recorder traces, C1 episode logs, experiences built by the trusted
builder), no simulator, no model.

Positive: a legitimate estimate (or measured pose) that exactly equals a hidden simulator value stays exportable; the
coincidence is a trusted-side warning. Negative: direct, indirect and transformed oracle values are refused although their
numbers match no hidden value; so are unapproved hosts, controllers, stages, backends, partitions, logs, artifacts and
privileged metadata. Routes: the collection gate, the agent-facing store and the acquisition launcher."""
import gzip
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_acq_store as ST  # noqa: E402
import m10_c1 as C  # noqa: E402
import m10_experience as X  # noqa: E402
import m10_export_policy as P  # noqa: E402

CTRL = hashlib.sha256((ROOT / "insert_f2.py").read_bytes()).hexdigest()
pytestmark = pytest.mark.usefixtures("c1_certified")
HOST = hashlib.sha256((ROOT / "m10_c1_host.py").read_bytes()).hexdigest()
LABEL = "c1_collect12_base"
SEEDS = json.loads(C.PROTOCOLS["collect"].read_text())["partitions"]["acquisition_practice"]["seeds"]
EV = {"acq01": ["f2 insert_f2/5-N bd4cc1 k0 ph=P1 align tr=P0>P1:geometry_ok src=vis r=0.10,-0.20,6.00 s=0.14 dF=0.0,0.0,0.0 n=1,0,0,0 fit=0.142/662",
                "f2 insert_f2/5-N bd4cc1 k1 ph=P5 seated_estimate:depth=24.7mm,F=4.1N src=dr r=-0.05,-0.38,-24.68 s=- dF=0.8,0.6,4.1 n=2,1,27,0"],
      "acq02": ["f2 insert_f2/5-N bd4cc1 k0 ph=P1 align tr=P0>P1:geometry_ok src=vis r=0.12,-0.25,5.98 s=0.15 dF=0.0,0.0,0.0 n=1,0,0,0 fit=0.151/640",
                "f2 insert_f2/5-N bd4cc1 k1 ph=P6 prepress_jam src=dr r=0.40,1.10,-1.70 s=- dF=0.1,0.6,0.4 n=2,1,3,0"]}
NOMATCH = [(123.456789, "m")]                                                  # a hidden value that no record number equals


def _npy():
    hdr = repr({"descr": "|u1", "fortran_order": False, "shape": (240, 320, 3)}).encode()
    hdr += b" " * (64 - (10 + len(hdr) + 1) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + len(hdr).to_bytes(2, "little") + hdr + bytes(240 * 320 * 3)


def _trace(tdir, item, ev, mode="cartesian_impedance", partition="acquisition_practice", backend="official"):
    pose = [[0.6, -0.05, 0.1, 3.1, 0.0, 0.0], [0.6, -0.051, 0.1, 3.1, 0.0, 0.0]]
    num = {"obs_t": [0.0, 1.0], "obs_elapsed_s": [0.0, 1.0], "obs_soft_force_n": [10.0, 8.0], "obs_pad_gap_m": [0.008, 0.008], "obs_sample_skew_s": [0.01, 0.01],
           "obs_ready": [True, True], "obs_homed": [True, True], "obs_eef_pose": pose, "obs_wrench": [[0.0] * 6, [0.1, 0.6, 6.0, 0, 0, 0]], "obs_joint_angles": [[0.1] * 7] * 2,
           "obs_tip_force_n": [[0.0] * 3] * 2, "obs_tip_lever_arm_torque_nm": [[0.0] * 3] * 2, "obs_tip_torque_native_left": [[0.0] * 3] * 2, "obs_tip_torque_native_right": [[0.0] * 3] * 2,
           "commands": [[0.0, 0.0, -0.001, 0, 0, 0, 1.0, 8.0]], "command_chunk": [0], "chunk_t_start": [0.1], "chunk_t_end": [0.9], "chunk_after_observation": [0]}
    with gzip.open(tdir / f"{item}.numeric.json.gz", "wt") as g:
        g.write(json.dumps(num))
    with zipfile.ZipFile(tdir / f"{item}.frames.npz", "w") as z:
        for cam in ("head", "left_wrist", "right_wrist"):
            z.writestr(f"o000_{cam}.npy", _npy())
    meta = {"schema": "m9r1-trace/1", "label": LABEL, "item": item, "partition": partition, "episode_backend": backend, "ended_by": "stop", "observations": 2,
            "chunks": [{"after_observation": 0, "status": "completed", "reason": "", "commands": 1}], "commands": 1,
            "decisions": [{"observation": i, "status": ("continue" if i == 0 else "completed" if item == "acq01" else "failed"), "evidence": e, "actions": 1 if i == 0 else None,
                           "error": False} for i, e in enumerate(ev)],
            "motion": [{"mode": mode, "fault": ""}] * 2, "recorder_fault": None, "dropped": [],
            "files": {n: {"bytes": (tdir / f"{item}.{n}").stat().st_size} for n in ("frames.npz", "numeric.json.gz")}}
    (tdir / f"{item}.json").write_text(json.dumps(meta))


def _run(tmp, ev=None, host=HOST, mode="cartesian_impedance", elog_prov="deployable"):
    """A built synthetic c1_collect12 run: acq01 inserted, acq02 a safe prepress_jam (stop rule satisfied)."""
    d = tmp / "m10c1_t"
    for sub in ("program", "records", f"traces/{LABEL}", f"trusted/episodes/{LABEL}"):
        (d / sub).mkdir(parents=True)
    shutil.copyfile(ROOT / "insert_f2.py", d / "program" / "insert_f2.py")
    ev = ev or EV
    rows = [{"item": it, "seed": SEEDS[i], "success": it == "acq01", "ended": "completed" if it == "acq01" else "failed",
             "peak_force_band": "15_to_30N" if it == "acq01" else "below_15N", "official": {}} for i, it in enumerate(sorted(ev))]
    (d / "records" / "score.json").write_text(json.dumps({"items": rows}))
    raw = {"run": d.name, "stage": "c1_collect12", "label": LABEL, "episode_backend": "official", "controller_sha256": CTRL, "program_sha256": CTRL, "host_sha256": host,
           "score": {"record": str(d / "records" / "score.json")}}
    (d / "stage_raw.json").write_text(json.dumps(raw))
    exps = []
    for r in rows:
        _trace(d / "traces" / LABEL, r["item"], ev[r["item"]], mode=mode)
        elog = {"schema": "m10-c1-episode-log/1", "provenance": elog_prov, "item": r["item"], "integrity": {"failures": [], "classes": []}, "motion_log": {"guard_events": []}}
        (d / "trusted" / "episodes" / LABEL / f"{r['item']}.json").write_text(json.dumps(elog))
        eid = X.build(raw["run"], LABEL, r["item"], d / "traces" / LABEL, r, elog, P.provenance_of(d, raw), d / "experience")
        rec = json.loads((d / "experience" / eid / "record.json").read_text())
        exps.append({"id": eid, "item": r["item"], "inserted": rec["outcome"]["inserted"], "end_reason": rec["outcome"]["end_reason"], "safety_eligible": True})
    X.write_manifest(d / "experience")
    (d / "collection_report.json").write_text(json.dumps({"stop_rule": "both present: collection complete", "experiences": exps}))
    return d, {e["item"]: e["id"] for e in exps}


TASK = json.loads(C.EXPORT_REQ.read_text())["task_statement_template"]


def _check(d, monkeypatch, values=None):
    monkeypatch.setattr(C, "collection_trusted_values", lambda _d: values if values is not None else {})
    return C.export_check(d, TASK)


def _rec(d, eid):
    return json.loads((d / "experience" / eid / "record.json").read_text())


def _put(d, eid, rec, manifest=True):
    (d / "experience" / eid / "record.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    if manifest:
        X.write_manifest(d / "experience")                                      # a consistent manifest: only provenance can catch it


# ------------------------------------------------------------------ the policy itself
def test_every_record_field_has_a_permitted_provenance_class_and_nothing_else():
    assert set(P.FIELDS) == set(X.SPEC)
    for part, spec in X.SPEC.items():
        assert set(P.FIELDS[part]) == set(spec), part                           # a new field without a declared source cannot be exported
        assert set(P.FIELDS[part].values()) <= set(P.PERMITTED), part
    assert P.VERSION == "m10-export-policy/2" and len(P.PROHIBITED) == 6


def test_the_evidence_grammar_accepts_every_controller_form_and_nothing_free():
    for e in EV["acq01"] + EV["acq02"] + [
            "f2 insert_f2/5-N bd4cc1 k9 ph=P4 push1:pre5.7mm@8N,F=2.3 tr=P3>P4:entered src=dr r=-0.19,-0.24,-1.62 s=- dF=0.3,0.1,2.3 n=2,1,1,0",
            "f2 insert_f2/5-N bd4cc1 k0 ph=P0 rest_wait src=vis note=not_at_rest dF=0.0,0.0,0.0 n=0,0,0,0",
            "f2 insert_f2/5-N bd4cc1 k7 ph=P6 abort_relief0.8mm:prepress_jam tr=P4>P6:prepress_jam src=dr r=0.40,1.10,-1.70 s=- dF=0.1,0.6,0.4 n=2,1,3,0",
            "f2 insert_f2/5-N+c3 ab12ef k5 ph=P3 probe2 src=dr r=0.01,0.02,-0.30 s=- dF=0.0,0.1,1.2 n=1,1,0,0"]:
        assert P.EVIDENCE.fullmatch(e), e
    base = EV["acq02"][1]
    for bad in (base + " gt=612.34", base.replace("src=dr", "src=or"), base.replace("prepress_jam", "hole at 612.34"), base + "\nnote", base[:-3],
                base.replace("f2 insert_f2/5-N", "f2 other/1")):
        assert not P.EVIDENCE.fullmatch(bad), bad


def test_the_real_collections_re_derive_exactly_and_follow_the_grammar():
    req = C.export_requirements()
    for run in ("m10c1_collect12", "m10c1_collect8"):
        d = C.OUT / run
        if not d.exists():
            pytest.skip("collection outputs not on this machine")
        out = P.check_run(d, req)
        assert out["stage"] == [] and all(v == [] for v in out["records"].values()), run


# ------------------------------------------------------------------ positive: legitimate values equal to ground truth stay exportable
def test_a_legitimate_estimate_exactly_equal_to_ground_truth_stays_exportable(tmp_path, monkeypatch):
    d, ids = _run(tmp_path)
    est = _rec(d, ids["acq02"])["estimates"][1]["r_est_m"][2]                   # -0.0017 m, the controller's own dead-reckoned estimate
    pose = _rec(d, ids["acq01"])["steps"][0]["eef_pose"][0]                     # 0.6 m, a measured robot pose
    hidden = {ids["acq02"]: [(est, "m")], ids["acq01"]: [(pose, "m"), (-0.00170, "m")]}   # hidden values equal to legitimate numbers, own and other record's
    chk = _check(d, monkeypatch, hidden)
    assert chk["stage_refusals"] == [] and sorted(chk["exportable"]) == sorted(ids.values())
    assert chk["warnings"][ids["acq02"]] and chk["warnings"][ids["acq01"]]     # kept as a diagnostic on the trusted side
    assert all("diagnostic only" in w for ws in chk["warnings"].values() for w in ws)
    s = ST.Store([("baseline", d / "experience")], hidden, set(chk["exportable"]))
    out = s.summary(ids["acq02"])
    assert "withheld" not in out and s.warnings                                 # released to the agent; the coincidence stays trusted-side


def test_a_clean_run_exports_both_records_without_warnings(tmp_path, monkeypatch):
    d, ids = _run(tmp_path)
    chk = _check(d, monkeypatch, {e: NOMATCH for e in ids.values()})
    assert chk["stage_refusals"] == [] and sorted(chk["exportable"]) == sorted(ids.values()) and chk["warnings"] == {} and chk["policy"] == P.VERSION


# ------------------------------------------------------------------ negative: oracle values refused although no number matches ground truth
def _oracle_in_trace(d, ids, fn):
    """Rewrite one trace decision as a controller with oracle access would have emitted it, rebuild the record from it by
    the trusted builder (so the record is consistent with its trace), re-manifest."""
    m = json.loads((d / "traces" / LABEL / "acq02.json").read_text())
    fn(m)
    (d / "traces" / LABEL / "acq02.json").write_text(json.dumps(m))
    shutil.rmtree(d / "experience" / ids["acq02"])
    raw = json.loads((d / "stage_raw.json").read_text())
    row = json.loads((d / "records" / "score.json").read_text())["items"][1]
    elog = json.loads((d / "trusted" / "episodes" / LABEL / "acq02.json").read_text())
    X.build(raw["run"], LABEL, "acq02", d / "traces" / LABEL, row, elog, P.provenance_of(d, raw), d / "experience")
    X.write_manifest(d / "experience")


def test_a_direct_oracle_estimate_is_refused_for_the_whole_run(tmp_path, monkeypatch):
    d, ids = _run(tmp_path)
    m = json.loads((d / "traces" / LABEL / "acq02.json").read_text())
    m["decisions"][1]["evidence"] = m["decisions"][1]["evidence"].replace("src=dr", "src=or")      # delivered oracle; values unchanged, none match
    (d / "traces" / LABEL / "acq02.json").write_text(json.dumps(m))
    chk = _check(d, monkeypatch, {e: NOMATCH for e in ids.values()})
    assert chk["exportable"] == [] and any("prohibited" in r and "src=or" in r for r in chk["stage_refusals"])


@pytest.mark.parametrize("case", ["unknown_field", "text_token", "transformed_estimate", "transformed_pose", "privileged_metadata", "diagnostic_provenance"])
def test_indirect_and_transformed_oracle_values_in_a_record_are_refused(tmp_path, monkeypatch, case):
    d, ids = _run(tmp_path)
    eid = ids["acq02"]
    rec = _rec(d, eid)
    oracle = 0.0123401                                                         # a hidden offset, transformed below so that no number equals it
    if case == "unknown_field":
        rec["outcome"]["hint_m"] = oracle * 0.5 + 0.001
    elif case == "text_token":
        rec["decisions"][1]["evidence"] += " off=%.2f" % (1e3 * oracle + 0.37)
    elif case == "transformed_estimate":                                        # estimate and evidence changed consistently: only re-derivation catches it
        v = [0.0004, 0.0011, -(oracle * 0.9)]
        rec["estimates"][1]["r_est_m"] = v
        rec["decisions"][1]["evidence"] = rec["decisions"][1]["evidence"].replace("r=0.40,1.10,-1.70", "r=%s" % ",".join("%.2f" % (1e3 * x) for x in v))
    elif case == "transformed_pose":
        rec["steps"][1]["eef_pose"][0] = 0.6 + oracle / 7
    elif case == "privileged_metadata":
        rec["provenance"]["collection"] = "seed_70123"
    elif case == "diagnostic_provenance":
        rec["provenance"].update(kind="oracle_diagnostic", tier="VD0")
    _put(d, eid, rec)
    hidden = {e: [(oracle, "m")] for e in ids.values()}
    assert not [w for w in X.leak_refusals(rec, hidden[eid]) if w.startswith("trusted value")]   # numerically, nothing matches ground truth
    chk = _check(d, monkeypatch, hidden)
    assert chk["exportable"] == [] and chk["stage_refusals"], case              # tampering / unknown field / privileged vocabulary: the whole run


@pytest.mark.parametrize("case", ["extra_token", "free_text_reason", "privileged_mode"])
def test_oracle_values_the_controller_itself_emits_outside_the_grammar_are_refused(tmp_path, monkeypatch, case):
    """A controller with an indirect oracle route would show it in its own output: the record re-derives exactly from its
    trace, but the text is outside the controller grammar (record withheld) or carries privileged vocabulary (run withheld)."""
    d, ids = _run(tmp_path)
    if case == "extra_token":
        _oracle_in_trace(d, ids, lambda m: m["decisions"][1].__setitem__("evidence", m["decisions"][1]["evidence"] + " h=13.71"))
    elif case == "free_text_reason":
        _oracle_in_trace(d, ids, lambda m: m["decisions"][1].__setitem__("evidence", m["decisions"][1]["evidence"].replace("prepress_jam", "jam: hole is 1.4 mm left")))
    else:
        _oracle_in_trace(d, ids, lambda m: m.__setitem__("motion", [{"mode": "hole_top", "fault": ""}] * 2))
    chk = _check(d, monkeypatch, {e: NOMATCH for e in ids.values()})
    assert ids["acq02"] not in chk["exportable"] and ids["acq02"] in chk["excluded"], case
    if case == "privileged_mode":
        assert chk["exportable"] == [] and chk["stage_refusals"]
    else:
        assert any("outside the controller grammar" in r for r in chk["refusals"]) and chk["candidates_passing"] == [ids["acq01"]]
        assert chk["exportable"] == [] and any("stop rule on the exportable set" in r for r in chk["stage_refusals"])   # no safe failure left


@pytest.mark.parametrize("case", ["host", "controller", "program", "backend", "stage", "episode_log", "partition", "extra_artifact", "missing_trace_file"])
def test_collection_level_provenance_failures_withhold_the_run(tmp_path, monkeypatch, case):
    d, ids = _run(tmp_path)
    raw = json.loads((d / "stage_raw.json").read_text())
    if case == "host":
        raw["host_sha256"] = "0" * 64                                           # e.g. an oracle or diagnostic host
    elif case == "controller":
        raw["controller_sha256"] = raw["program_sha256"] = "1" * 64
    elif case == "program":
        (d / "program" / "insert_f2.py").write_text((d / "program" / "insert_f2.py").read_text() + "\n# changed\n")
    elif case == "backend":
        raw["episode_backend"] = "fake"
    elif case == "stage":
        raw["stage"] = "c1_qual20"                                              # qualification artifacts are never a source
    elif case == "episode_log":
        lf = d / "trusted" / "episodes" / LABEL / "acq01.json"
        lf.write_text(json.dumps({**json.loads(lf.read_text()), "provenance": "oracle_diagnostic"}))
    elif case == "partition":
        mf = d / "traces" / LABEL / "acq01.json"
        mf.write_text(json.dumps({**json.loads(mf.read_text()), "partition": "independent_evaluation"}))
    elif case == "extra_artifact":
        (d / "experience" / ids["acq01"] / "task.json").write_text("{}")
        X.write_manifest(d / "experience")
    elif case == "missing_trace_file":
        with zipfile.ZipFile(d / "traces" / LABEL / "acq01.frames.npz", "a") as z:
            z.writestr("o001_head.npy", _npy())                                 # the recorder's file no longer has its recorded size
    (d / "stage_raw.json").write_text(json.dumps(raw))
    chk = _check(d, monkeypatch, {e: NOMATCH for e in ids.values()})
    assert chk["exportable"] == [] and chk["stage_refusals"], case


def test_a_record_without_its_trusted_sources_is_withheld_by_itself(tmp_path, monkeypatch):
    d, ids = _run(tmp_path)
    (d / "trusted" / "episodes" / LABEL / "acq01.json").unlink()               # unverifiable derivation: record level, fail closed
    chk = _check(d, monkeypatch, {e: NOMATCH for e in ids.values()})
    assert ids["acq01"] in chk["excluded"] and ids["acq01"] not in chk["candidates_passing"] and ids["acq02"] in chk["candidates_passing"]
    assert any("trusted source" in r for r in chk["refusals"])


# ------------------------------------------------------------------ routes
def test_withheld_records_are_unreachable_from_every_route(tmp_path, monkeypatch):
    d, ids = _run(tmp_path)
    (d / "trusted" / "episodes" / LABEL / "acq01.json").unlink()
    chk = _check(d, monkeypatch, {e: NOMATCH for e in ids.values()})
    s = ST.Store([("baseline", d / "experience")], {e: NOMATCH for e in ids.values()}, set(chk["candidates_passing"]))
    assert [e["id"] for e in s.index()["experiences"]] == [ids["acq02"]]
    for route in (lambda: s.summary(ids["acq01"]), lambda: s.phase(ids["acq01"], "P1"), lambda: s.keyframes(ids["acq01"], observation=0),
                  lambda: s.compare([ids["acq02"], ids["acq01"]])):
        with pytest.raises(ST.StoreError, match="unknown experience"):
            route()
    assert ids["acq01"] not in json.dumps([s.index(), s.summary(ids["acq02"]), s.compare([ids["acq02"]])])
    assert ST.Store([("baseline", d / "experience")]).index()["experiences"] == []    # no export list: nothing


def test_the_acquisition_launcher_serves_only_exportable_collections(tmp_path, monkeypatch):
    d, ids = _run(tmp_path)
    monkeypatch.setattr(C, "OUT", tmp_path)
    monkeypatch.setattr(C, "ACQ_AUTH", tmp_path / "auth.json")
    (tmp_path / "auth.json").write_text("{}")
    monkeypatch.setattr(C, "acq_authorization_refusal", lambda *a: [])
    monkeypatch.setattr(C, "prerequisites", lambda s: [])
    monkeypatch.setattr(C, "collection_trusted_values", lambda _d: {})
    raw = json.loads((d / "stage_raw.json").read_text())
    (d / "stage_raw.json").write_text(json.dumps({**raw, "host_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="collections must be exactly"):
        C.run_acq("r", d.name)
    assert not (tmp_path / "r").exists()
    (tmp_path / "m10c1_collect12").mkdir()                                       # the approved names, but one run is not there: still nothing is created
    with pytest.raises(SystemExit, match="a collection run or its experience root is missing"):
        C.run_acq("r", "m10c1_collect12,m10c1_collect8")
    assert not (tmp_path / "r").exists()
