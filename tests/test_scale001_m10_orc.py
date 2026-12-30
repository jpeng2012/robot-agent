"""SCALE001-M10 C1 Arm C (user turn 30): isolation of the oracle-assisted arm and non-promotion of its candidates.
CPU only: a mocked provider, stub or fake-backend scoring; no simulator."""
import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_acq as Q  # noqa: E402
import m10_c1 as C  # noqa: E402
import m10_export_policy as P  # noqa: E402
import m10_orc as O  # noqa: E402

_spec = importlib.util.spec_from_file_location("acqb", ROOT / "tests" / "test_scale001_m10_acq_budget.py")
BT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BT)
needs_runs = BT.needs_runs
SRC = (ROOT / "insert_f2.py").read_text()
BLOCK = O.BLOCK.read_text()
EDIT = [{"old": 'VERSION = "insert_f2/5-N"', "new": 'VERSION = "insert_f2/5-N"'}]
SUB = [("submit_candidate", {"base": "baseline", "hypothesis": "h", "edits": EDIT})]
READ = [("list_experiences", {})]
FIN = [("finish", {"choice": "none", "rationale": "r"})]


class Provider(BT.Provider):
    def __call__(self, system, messages, tools, plan):
        r = super().__call__(system, messages, tools, plan)
        self.seen[-1].update(system=system, tool_list=tools)
        return r


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A complete authorization and stage certificate in a temporary world; admission is stubbed."""
    monkeypatch.setattr(C, "QUARANTINE", tmp_path / "ws" / "quarantine")
    monkeypatch.setattr(O, "ROOT", tmp_path / "ws" / "repo")                  # only for the manifest's relative quarantine path
    monkeypatch.setattr(O, "AUTH", tmp_path / "auth.json")
    monkeypatch.setattr(O, "CERT", tmp_path / "cert.json")
    monkeypatch.setattr(Q.AD, "admit", lambda files, work: {"admitted": True, "stage": "behaviour", "refusals": []})
    O.CERT.write_text(json.dumps({**O.cert_fields(), "accepted": True, "accepted_by": "user (cpu test stand-in)"}))
    a = {**O.CAPS, "stage": O.STAGE, "run": O.RUN, "collection_run": O.COLLECTIONS, "promotion_eligible": False, "oracle_disclosure_approved": True, "authorized": True,
         "authorized_by": "user (cpu test stand-in)", "prices_verified_on": "2026-12-09", "launch_manifest": O.manifest(C.acq_inputs(O.COLLECTIONS)[0])}
    O.AUTH.write_text(json.dumps(a))
    return a


def test_the_oracle_block_is_the_approved_text_and_states_no_cause_method_or_prior_candidate():
    assert hashlib.sha256(BLOCK.encode()).hexdigest() == "a7039e1e90af8399c317d82ec49dd224df3a140f622762945b037ea090c18a37"
    low = BLOCK.lower()
    for w in ("cause the", "caused", "because", "candidate", "unsafe", "jam", "wedge", "rim", "lift", "rotate", "search", "retry", "should", "recover", "hypothes", "diagnos", "51.8", "seed", "7005", "7008"):
        assert w not in low, w
    assert "not available to the skill at run time" in low and "no cause and no remedy is implied" in low


def test_the_arm_differs_from_the_primary_session_only_by_the_block_the_limits_and_its_identity():
    assert O.kickoff("M") == "M\n\n" + BLOCK.rstrip("\n")
    back = O.SYSTEM.replace("your 2 revisions", "your 4 revisions").replace("2 candidate revisions, 8 model requests", "4 candidate revisions, 20 model requests")
    assert back == Q.SYSTEM and {k for k in O.CFG if O.CFG[k] != Q.CFG[k]} == {"max_requests", "max_candidates", "max_episodes"}
    assert C.STAGES[O.STAGE]["protocol"] == C.STAGES["c1_acq1"]["protocol"] and C.STAGES[O.STAGE]["per_candidate"] == 6
    assert O.storage_bytes() <= O.CAPS["storage_gb_cap"] * 1e9 and O.CAPS["gpu_h_cap"] == round(12 * C.GPU_H_EPISODE, 6)


@needs_runs
def test_oracle_facts_cannot_reach_the_primary_session():
    facts = [ln for ln in BLOCK.splitlines() if len(ln) > 20 and not ln.startswith("Record")]
    inp, bad = C.acq_inputs(O.COLLECTIONS)
    assert bad == []
    shown = inp["kickoff"] + Q.SYSTEM + json.dumps(Q.TOOLS) + "".join((C.OUT / c / "experience" / e / "record.json").read_text()
                                                                       for c in C.ACQ_COLLECTIONS for e in inp["export_check"][c]["exportable"])
    assert not [f for f in facts if f in shown]
    for m in ("m10_acq.py", "m10_acq_store.py", "m10_acq_admit.py", "m10_c1.py", "m10_export_policy.py", "m10_experience.py"):      # no primary module loads this arm
        names = {a.name for n in ast.walk(ast.parse((ROOT / m).read_text())) if isinstance(n, ast.Import) for a in n.names}
        assert "m10_orc" not in names and "oracle_block" not in (ROOT / m).read_text()


@needs_runs
def test_no_analysis_text_or_prior_candidate_is_disclosed():
    inp, _ = C.acq_inputs(O.COLLECTIONS)
    first = O.kickoff(inp["kickoff"])
    for f in (ROOT / "docs/scale001/m10/c1/acq1b_analysis").glob("*.md"):
        assert not [ln for ln in f.read_text().splitlines() if len(ln) > 40 and ln in first]
    for ln in (ROOT / "docs/scale001/m10/c1/acq1b/journal.jsonl").read_text().splitlines():
        for t in json.loads(ln).get("tools") or []:
            for e in (t["input"] or {}).get("edits") or []:
                assert e["new"] == e["old"] or e["new"] not in first
    assert set(inp["store"].origin.values()) == {"baseline collection 1", "baseline collection 2"} and len(inp["store"].dir) == 20   # nothing from m10c1_acq1b


@needs_runs
def test_no_tool_opens_a_file(tmp_path):
    s = Q.Session(tmp_path, C.acq_inputs(O.COLLECTIONS)[0]["store"], None, None, cfg=O.LIMITS)
    for x in ("../../docs/scale001/m10/c1/acq1b_analysis/README", str(ROOT / "docs/scale001/m10/c1/acq1b_analysis"), "exp_852dc0877d2cb766"):
        for name, a in (("experience_summary", {"id": x}), ("inspect_phase", {"id": x, "phase": "P4"}), ("compare_experiences", {"ids": [x]}), ("view_keyframes", {"id": x})):
            with pytest.raises(Q.ST.StoreError):
                s.tool(name, a, {})
    assert s.tool("read_file", {"path": "x"}, {})[1] is True


@needs_runs
def test_a_session_runs_in_quarantine_with_the_exact_message_and_limits(world):
    p = Provider([READ, SUB, SUB, SUB, FIN])
    rec = O.run(transport=p, score=BT._stub_score)
    d = C.QUARANTINE / O.RUN
    assert rec["scored"] == 2 and rec["end"] == "finished by the agent" and len(rec["candidates"]) == 2                 # the third submit is refused
    assert O.h(p.seen[0]["first"]) == world["launch_manifest"]["arm_c"]["first_message_sha256"] and p.seen[0]["first"].endswith(BLOCK.rstrip("\n"))
    assert p.seen[0]["first"][:-len(BLOCK.rstrip("\n")) - 2] == C.acq_inputs(O.COLLECTIONS)[0]["kickoff"]                # nothing else is added
    assert {x["system"] for x in p.seen} == {O.SYSTEM} and all(x["tool_list"] == Q.TOOLS for x in p.seen)
    assert rec["promotion_eligible"] is False and rec["stage"] == O.STAGE and json.loads((d / "QUARANTINE.json").read_text())["agent_store_eligible"] is False
    assert C.OUT.resolve() not in d.resolve().parents
    with pytest.raises(SystemExit, match="never reused"):
        O.run(transport=Provider([FIN]), score=BT._stub_score)


@needs_runs
def test_the_eighth_request_is_the_last(world):
    p = Provider([READ] * 9)
    rec = O.run(transport=p, score=BT._stub_score)
    assert len(p.seen) <= 8 and rec["api_meter_total"]["model_calls"] == len(p.seen) and rec["cost_usd"] <= 3.0


@needs_runs
def test_a_safety_halt_ends_the_session_at_once(world):
    p = Provider([SUB, FIN])
    rec = O.run(transport=p, score=lambda k, s: {**BT._stub_score(k, s), "halt": "peak", "halt_class": "safety"})
    assert len(p.seen) == 1 and rec["end_class"] == "safety_halt" and rec["scored"] == 1


@needs_runs
@pytest.mark.parametrize("case", ["no_authorization", "no_certificate", "cap", "promotion_flag", "disclosure", "manifest"])
def test_it_refuses_without_its_own_exact_authorization_and_certificate(world, case):
    if case == "no_authorization":
        O.AUTH.unlink()
    elif case == "no_certificate":
        O.CERT.unlink()                                                      # the accepted c1_acq1 certificate is still on disk
        assert C.certificate_refusal() == []
    else:
        O.AUTH.write_text(json.dumps({**world, **{"cap": {"api_usd_cap": 4.0}, "promotion_flag": {"promotion_eligible": True}, "disclosure": {"oracle_disclosure_approved": False},
                                                   "manifest": {"launch_manifest": {}}}[case]}))
    p = Provider([FIN])
    with pytest.raises(SystemExit, match="nothing was run"):
        O.run(transport=p, score=BT._stub_score)
    assert p.seen == [] and not C.QUARANTINE.exists()


def test_arm_c_records_are_refused_by_the_primary_export_and_the_program_holds_only_the_candidate(tmp_path):
    res = C.acq_score(tmp_path, 1, SRC, "cpu test", episode="fake", stage=O.STAGE)
    d = tmp_path / "c1"
    raw = json.loads((d / "stage_raw.json").read_text())
    assert len(res["episodes"]) == 6 and raw["stage"] == O.STAGE and raw["label"] == "c1_orc1_c1"
    chk = P.check_run(d, C.export_requirements(), controllers=[raw["controller_sha256"]])
    assert chk["exportable"] == [] and any("stage 'c1_orc1' is not an approved source stage" in x for x in chk["stage"])
    assert json.loads(next((d / "experience").glob("exp_*/record.json")).read_text())["provenance"]["stage"] == O.STAGE
    assert [f.name for f in (d / "program").iterdir()] == ["insert_f2.py"] and (d / "program" / "insert_f2.py").read_text() == C._rename_version(SRC, 1)
    assert C.acq_inputs("m10c1_collect12," + O.RUN)[0] is None                # a primary session accepts only its two collections
    assert C._rename_version(SRC, 1) and (tmp_path / "c1").exists()


def _candidate(root, run, src, stage):
    f = root / run / "session" / "candidates" / "c1.py"
    f.parent.mkdir(parents=True)
    f.write_text(src)
    (root / run / "c1").mkdir()
    (root / run / "c1" / "stage_raw.json").write_text(json.dumps({"stage": stage}))
    return f


def test_an_arm_c_candidate_is_never_eligible_for_promotion(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "OUT", tmp_path / "primary")
    monkeypatch.setattr(C, "QUARANTINE", tmp_path / "quarantine")
    changed = SRC + "\nORC_MARK = 1\n"
    q = _candidate(C.QUARANTINE, O.RUN, changed, O.STAGE)
    ok = _candidate(C.OUT, "prim", SRC + "\nPRIM_MARK = 1\n", "c1_acq1")
    assert C.promotion_refusal(ok) == []                                      # the gate is not a blanket refusal
    assert C.promotion_refusal(q) == ["promotion: an oracle-assisted candidate is never eligible"]
    link = tmp_path / "link.py"
    link.symlink_to(q)
    assert C.promotion_refusal(link) == ["promotion: an oracle-assisted candidate is never eligible"]
    copy = tmp_path / "copy.py"
    copy.write_text("# renamed\n" + changed.replace('VERSION = "insert_f2/5-N"', 'VERSION = "insert_f2/6"'))
    assert len(C.promotion_refusal(copy)) == 2                                # same program, and no primary provenance
    laundered = _candidate(C.OUT, "laundered", changed, "c1_acq1")            # even copied into a primary run
    assert C.promotion_refusal(laundered) == ["promotion: the program equals an oracle-assisted candidate"]
    moved = _candidate(C.OUT, "moved", SRC + "\nX_MARK = 1\n", O.STAGE)       # a run of this stage placed under the primary root
    assert C.promotion_refusal(moved) == ["promotion: not a scored candidate of a primary c1_acq1 run"]
    monkeypatch.setattr(C, "authorization_refusal", lambda *a: [])            # even a complete evaluation authorization does not help
    monkeypatch.setattr(C, "prerequisites", lambda s: [])
    monkeypatch.setattr(C, "DOCS", tmp_path)
    (tmp_path / "c1_eval12_authorization.json").write_text(json.dumps({"candidate_sha256": C._sha(q)}))
    with pytest.raises(SystemExit, match="never eligible"):
        C.run_eval("e", q)
    assert not (C.OUT / "e").exists()


def test_nothing_is_authorized_in_the_repository():
    assert not (ROOT / "docs/scale001/m10/c1/orc1/c1_orc1_authorization.json").exists()
    with pytest.raises(SystemExit):
        O.accept_certificate("agent", "x")
