"""SCALE001-M10 C1 acquisition, user turn 20 (reconciliation of the Codex and Neon R23 audits): the 8,000-token budget and
the non-blind first request, dollar and request-slot reservations before scoring, the capped tool-result batch, failed
requests, billing overruns, the feedback ledger, fixed-form candidate feedback, the evidence-format admission check, and
the PRODUCTION launcher (m10_c1.run_acq) with a mocked provider and the real meter. CPU only: no simulator, no provider."""
import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import m10_acq as Q  # noqa: E402
import m10_acq_admit as A  # noqa: E402
import m10_c1 as C  # noqa: E402
import m10_export_policy as P  # noqa: E402
import m8_meter as MT  # noqa: E402

_spec = importlib.util.spec_from_file_location("acqt", ROOT / "tests" / "test_scale001_m10_acq.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
EDIT, SUB, FIN, READ = T.EDIT, [("submit_candidate", {"base": "baseline", "hypothesis": "h", "edits": T.EDIT})], [("finish", {"choice": "none", "rationale": "r"})], [("list_experiences", {})]
KICK = Q.KICKOFF + "x" * 8000                                              # the size of the real first message (source + initial comparison)
CAP = Q.CFG["max_cost_usd"]


def _ok(rec):
    """The invariants of every session: the cap, the request ceiling, and no scored result lost to the budget."""
    ex = rec["exposure"]
    assert rec["cost_usd"] <= rec["cfg"]["max_cost_usd"] + 1e-9 and len(rec["requests"]) <= rec["cfg"]["max_requests"]
    assert ex["undelivered_budget_induced"] == 0, rec["feedback"]
    return rec


class BigStore(T.FakeStore):
    """Every read returns a large view, as the real store can (12,000 characters)."""

    def index(self):
        return {"experiences": [{"id": "exp_1", "pad": "y" * 11_000}]}

    def release(self, text):
        return text


# ------------------------------------------------------------------ A: 8,000 output tokens; the first candidate is not blind
def test_the_first_request_offers_every_memory_tool_and_two_cycles_stay_reserved_at_cold_rates(tmp_path):
    assert Q.CFG["max_tokens"] == 8000 and (Q.CFG["max_cost_usd"], Q.CFG["max_requests"], Q.CFG["max_candidates"], Q.CFG["max_episodes"], Q.CFG["keep_cycles"]) == (3.0, 20, 4, 24, 2)
    assert (Q.CFG["model"], Q.CFG["effort"], Q.CFG["ttl"]) == ("claude-opus-5-5", "medium", "1h")
    s, m, scored = T._session(tmp_path, [READ] * 12 + [FIN], usage="worst", submit_only=[SUB, SUB, FIN])
    rec = _ok(s.run(KICK))
    modes = [r["plan"]["mode"] for r in rec["requests"]]
    assert modes[0] == "full" and m.calls[0]["tools"] == [t["name"] for t in Q.TOOLS]                 # retrieval before any submission
    assert scored == [1, 2] and rec["exposure"]["received"] == 2                                      # cold billing, full output every time: both cycles complete
    assert all(r["plan"]["cycles_guaranteed"] for r in rec["requests"] if r["plan"]["reserved_cycles"])
    p0 = rec["requests"][0]["plan"]
    assert p0["max_tokens"] == 8000 and p0["bound_usd"] == pytest.approx(p0["est_prompt_tokens"] * 8e-6 + 8000 * 20e-6, abs=1e-6)


def test_the_first_message_carries_a_deterministic_comparison_without_a_method(tmp_path):
    root = T._root(tmp_path, 2)
    st = T.ST.Store([("baseline", root)], ids=T._all(root))
    k1, k2 = Q.kickoff(st), Q.kickoff(T.ST.Store([("baseline", root)], ids=T._all(root)))
    assert k1 == k2 and k1.startswith(Q.KICKOFF) and "initial comparison" in k1                        # same records, same text; the source first (stable prefix)
    ov = json.loads(k1.split(Q.COMPARISON_HEAD)[1])
    assert set(ov) == {"by_trusted_label", "records"} and len(ov["records"]) == 2 and set(ov["by_trusted_label"]) == {"inserted", "not_inserted"}
    assert ov["by_trusted_label"]["not_inserted"]["records"] == 2 and "P1" in ov["by_trusted_label"]["not_inserted"]["phases"]
    req = json.loads(C.EXPORT_REQ.read_text())
    low = (Q.COMPARISON_HEAD + json.dumps(ov)).lower()
    assert not [w for w in req["prompt_method_denylist"] if w in low] and not T.X.leak_refusals({"t": low})
    assert not any(w in low for w in ("because", "cause", "should", "fix", "recommend", "diagnos"))     # statistics, no diagnosis and no corrective algorithm


# ------------------------------------------------------------------ C: request slots and dollars are reserved before scoring
def test_a_submission_on_the_last_request_is_not_scored_because_its_feedback_would_need_one_more(tmp_path):
    s, m, scored = T._session(tmp_path, [READ, READ, SUB, FIN], cfg={"max_requests": 3, "keep_cycles": 0})
    rec = _ok(s.run("Begin."))
    r = rec["reservations"][-1]
    assert scored == [] and rec["candidates"] == [] and rec["episodes"] == 0                           # no simulator episode without a deliverable result
    assert (r["request"], r["request_slots_needed"], r["request_slots"], r["allowed"]) == (3, 4, 3, False) and rec["end"] == "request ceiling"


def test_request_20_cannot_score_and_request_19_can_with_its_feedback_on_request_20(tmp_path):
    for at, want in ((20, []), (19, [1])):
        s, m, scored = T._session(tmp_path / str(at), [READ] * (at - 1) + [SUB, FIN, FIN], cfg={"keep_cycles": 0, "max_cost_usd": 50.0})
        rec = _ok(s.run("Begin."))
        assert scored == want and len(rec["requests"]) == 20
        if want:
            assert rec["feedback"][0] == {"id": 1, "candidate": 1, "generated": 19, "appended": 19, "dispatched": 20, "received": 20, "undelivered": None}


def test_the_guaranteed_cycles_reserve_request_slots_too(tmp_path):
    s, m, scored = T._session(tmp_path, [READ] * 30, submit_only=[SUB, SUB, FIN], cfg={"max_requests": 6, "max_cost_usd": 50.0})
    rec = _ok(s.run("Begin."))
    modes = [r["plan"]["mode"] for r in rec["requests"]]
    assert modes[:4] == ["full", "full", "full", "submit_only"] and scored == [1, 2] and rec["exposure"]["received"] == 2   # 3 slots kept for submit, feedback+submit, feedback


def test_a_mixed_batch_cannot_starve_the_feedback_and_stays_inside_the_reserved_prompt(tmp_path):
    reads = [("list_experiences", {})] * 6
    script = [reads[:2] + SUB + reads + SUB, FIN]                           # reads before and after the submit, and a second submit, in ONE response
    scored = []

    def score(k, src):
        scored.append(k)
        return {"root": None, "episodes": [C.feedback_line({"id": f"exp_{i}", "inserted": i > 0, "safety_eligible": True}, True, False,
                                                           {"peak_force_band": "below_15N", "controller_claim": "completed", "end_reason": "seated_estimate"}) for i in range(6)], "halt": None}
    m = T.Model(script, "worst")
    s = Q.Session(tmp_path, BigStore(), score, m, cfg={"keep_cycles": 1}, admit=lambda f, w: {"admitted": True, "stage": "behaviour", "refusals": []})
    rec = _ok(s.run("Begin."))
    r1, res = rec["requests"][0], rec["reservations"][0]
    assert scored == [1] and rec["exposure"]["received"] == 1 and rec["results_not_shown"] >= 4        # one submit ran; the reads that did not fit were not shown
    assert r1["result_batch_chars"] <= Q.BATCH_CHARS["full"]
    assert rec["requests"][1]["plan"]["est_prompt_tokens"] <= res["next_prompt_tokens_bound"]          # the feedback request is no larger than what was reserved
    assert rec["requests"][1]["plan"]["bound_usd"] <= res["reserved_for_the_feedback_request_usd"] + 1e-9
    logs = [json.loads(x) for x in (tmp_path / "journal.jsonl").read_text().splitlines() if '"kind": "tool"' in x]
    fb = [x for x in logs if x["name"] == "submit_candidate"]
    assert json.loads(fb[0]["result"].split("\n[status")[0])["episodes"][0]["trusted_scorer"]["inserted"] is False and "one submit_candidate per response" in fb[1]["result"]
    assert sum(Q.NOT_SHOWN in x["result"] for x in logs) == rec["results_not_shown"]


def test_a_flood_of_tool_calls_ends_the_session_without_scoring(tmp_path):
    s, m, scored = T._session(tmp_path, [SUB + [("list_experiences", {})] * 400], cfg={"keep_cycles": 0})
    rec = _ok(s.run("Begin."))
    assert scored == [] and "exceeds the tool-result allowance" in rec["end"] and len(rec["requests"]) == 1


def test_the_feedback_has_a_fixed_bounded_form_and_is_always_valid_json(tmp_path):
    s, m, scored = T._session(tmp_path, [FIN])
    eps = [C.feedback_line({"id": "exp_%016d" % i, "inserted": True, "safety_eligible": True}, True, False,
                           {"peak_force_band": "15_to_30N", "controller_claim": "completed", "end_reason": "x" * 40}) for i in range(6)]
    txt = s._feedback(1, {"episodes": eps})
    assert len(txt) < 2000 and json.loads(txt)["episodes"] == eps                                      # 6 fixed-form lines are far below the allowance
    big = s._feedback(1, {"episodes": [{"id": "e", "trusted_scorer": {"inserted": True}, "junk": "z" * 9000}] * 6})
    assert len(big) <= Q.FEEDBACK_CHARS and json.loads(big)["episodes"] == {"count": 6, "inserted": 6, "withheld": 0}   # never cut in the middle
    assert Q.FEEDBACK_CHARS + 6 * 600 <= Q.BATCH_CHARS["submit_only"]


# ------------------------------------------------------------------ C: failed requests, billing overruns, estimate overruns
class Failing(T.Model):
    def __init__(self, *a, fail_at=None, **kw):
        super().__init__(*a, **kw)
        self.fail_at = fail_at

    def __call__(self, system, messages, tools, plan):
        if len(self.calls) + 1 == self.fail_at:
            self.calls.append({"tools": [], "plan": plan, "n_messages": len(messages)})
            raise ConnectionError("stream broke")
        return super().__call__(system, messages, tools, plan)


def test_a_failed_provider_request_leaves_a_durable_record_and_names_the_undelivered_feedback(tmp_path):
    scored = []
    m = Failing([SUB, FIN], fail_at=2)
    s = Q.Session(tmp_path, T.FakeStore(), lambda k, src: scored.append(k) or {"root": None, "episodes": [], "halt": None}, m, cfg={"keep_cycles": 0},
                  admit=lambda f, w: {"admitted": True, "stage": "behaviour", "refusals": []})
    rec = _ok(s.run("Begin."))
    assert json.loads((tmp_path / "session_record.json").read_text())["end"] == rec["end"]             # on disk
    assert rec["end_class"] == "provider_failure" and "failed (ConnectionError); charged at its bound" in rec["end"] and len(m.calls) == 2   # not repeated
    f = rec["feedback"][0]
    assert (f["generated"], f["appended"], f["dispatched"], f["received"], f["undelivered"]) == (1, 1, 2, None, "provider_request_failed")
    assert rec["requests"][1]["error"] == "ConnectionError" and rec["requests"][1]["response"] is None
    assert rec["cost_usd"] == pytest.approx(rec["requests"][0]["response"]["charged_usd"] + rec["requests"][1]["plan"]["bound_usd"], abs=1e-6)
    assert rec["exposure"]["undelivered_other"] == 1 and rec["exposure"]["undelivered_intentional_safety_halt"] == 0


def test_an_interrupt_still_writes_the_session_record(tmp_path):
    def step(*a):
        raise KeyboardInterrupt
    s = Q.Session(tmp_path, T.FakeStore(), None, step)
    with pytest.raises(KeyboardInterrupt):
        s.run("Begin.")
    rec = json.loads((tmp_path / "session_record.json").read_text())
    assert rec["end_class"] == "provider_failure" and rec["cost_usd"] == rec["requests"][0]["plan"]["bound_usd"]


@pytest.mark.parametrize("case", ["more_input_than_estimated", "unpriced_usage"])
def test_a_billing_overrun_halts_paid_activity_and_scoring(tmp_path, case):
    class Over(T.Model):
        def __call__(self, system, messages, tools, plan):
            r = super().__call__(system, messages, tools, plan)
            w = int(plan["est_prompt_tokens"])
            u = {"input_tokens": 0, "output_tokens": plan["max_tokens"], "cache_read_input_tokens": 0, "cache_creation_input_tokens": w + 5000,
                 "cache_creation": {"ephemeral_1h_input_tokens": w + 5000, "ephemeral_5m_input_tokens": 0}}                 # the estimate was 5,000 tokens short
            if case == "unpriced_usage":
                u = {**u, "cache_creation_input_tokens": w, "cache_creation": {"ephemeral_1h_input_tokens": w, "ephemeral_5m_input_tokens": 0}, "service_tier": "priority"}
            r.usage = NS(model_dump=lambda: u)
            return r
    scored = []
    s = Q.Session(tmp_path, T.FakeStore(), lambda k, src: scored.append(k) or {"root": None, "episodes": [], "halt": None}, Over([SUB, FIN]), cfg={"keep_cycles": 0},
                  admit=lambda f, w: {"admitted": True, "stage": "behaviour", "refusals": []})
    rec = s.run("Begin.")
    assert rec["end_class"] == "billing_halt" and rec["billing_halt"] and len(rec["requests"]) == 1 and scored == [] and rec["candidates"] == []   # the submit in that response never ran
    if case == "more_input_than_estimated":
        assert rec["cost_usd"] > rec["requests"][0]["plan"]["bound_usd"] and "above the bound" in rec["billing_halt"]       # recorded as charged, not hidden
    else:
        assert rec["cost_usd"] == rec["requests"][0]["plan"]["bound_usd"] and "could not be priced" in rec["billing_halt"]


def test_an_assistant_turn_larger_than_assumed_can_cost_a_cycle_but_never_an_undelivered_result(tmp_path):
    class Wordy(T.Model):                                                   # every reply carries 120,000 characters: 48,000 estimated tokens, 3x ASSISTANT_TOKENS
        def __call__(self, system, messages, tools, plan):
            r = super().__call__(system, messages, tools, plan)
            r.content = [NS(type="text", text="w" * 120_000)] + r.content
            return r
    assert 120_000 / 2.5 > 2 * Q.ASSISTANT_TOKENS
    scored = []
    m = Wordy([READ] * 12 + [FIN], "worst", [SUB, SUB, SUB, FIN])
    s = Q.Session(tmp_path, BigStore(), lambda k, src: scored.append(k) or {"root": None, "episodes": [], "halt": None}, m,
                  admit=lambda f, w: {"admitted": True, "stage": "behaviour", "refusals": []})
    rec = _ok(s.run(KICK))
    assert rec["exposure"]["received"] == len(scored) < 2                                              # a cycle is lost, but nothing scored goes undelivered
    assert rec["requests"][0]["plan"]["cycles_guaranteed"] and not rec["requests"][1]["plan"]["cycles_guaranteed"]   # the lost guarantee is recorded, not hidden
    g = rec["cycle_guarantee"]
    assert g["initial"] is True and g["lost_at_request"] == 2 and "lost" in g["disposition"]
    assert {r["disposition"] for r in rec["reservations"]} <= {"single_cycle_fallback", "refused"}     # never recorded as a two-cycle reservation again
    assert len(scored) == sum(r["allowed"] for r in rec["reservations"]) == g["single_cycle_fallback_submits"]   # scored only when its own feedback was fully funded


def test_random_sessions_under_cold_billing_never_break_the_cap_or_lose_a_scored_result(tmp_path):
    rng = random.Random(20)
    pool = [READ, READ * 3, SUB, READ + SUB, SUB + READ * 2, [("check_candidate", {"base": "baseline", "edits": EDIT})], SUB + FIN]
    for i in range(40):
        script = [rng.choice(pool) for _ in range(25)] + [FIN]
        scored = []
        m = T.Model(script, "worst", [rng.choice([SUB, SUB, FIN, SUB + FIN]) for _ in range(25)])
        s = Q.Session(tmp_path / str(i), BigStore(), lambda k, src: scored.append(k) or {"root": None, "episodes": [], "halt": None}, m, cfg={"keep_cycles": rng.choice([0, 1, 2])},
                      admit=lambda f, w: {"admitted": True, "stage": "behaviour", "refusals": [], "behaviour": {"x": "b" * 5000}})
        rec = _ok(s.run(KICK if i % 2 else "Begin."))
        assert rec["exposure"]["received"] == len(scored) == rec["scored"], (i, rec["end"])
        for r, nxt in zip(rec["reservations"], rec["reservations"][1:] + [None]):
            assert r["spent_usd"] + r["reserved_with_later_cycles_usd"] <= CAP + 1e-9 or not r["allowed"]


# ------------------------------------------------------------------ D: candidate feedback, halt vocabulary, one outbound policy
def test_a_withheld_episode_is_reported_by_trusted_fields_a_flag_and_a_fixed_code_only():
    e = {"id": "exp_secret", "inserted": False, "safety_eligible": True, "end_reason": "hole_at_612", "refusals": ["unverifiable: decisions[3] evidence is outside the controller grammar"]}
    w = C.feedback_line(e, False, False)
    assert w == {"withheld": True, "reason_code": "evidence_format", "trusted_scorer": {"inserted": False, "safety_eligible": True}}
    assert "exp_secret" not in json.dumps(w) and "612" not in json.dumps(w)
    codes = [C.feedback_line({**e, **kw}, False, run)["reason_code"] for kw, run in (({}, True), ({"safety_eligible": False}, False), ({"refusals": ["unverifiable: a trusted source (trace or episode log) is missing"]}, False),
                                                                                     ({"refusals": ["something new"]}, False))]
    assert codes == ["run_withheld", "not_safety_eligible", "source_unverifiable", "policy_refusal"] and set(codes) | {"evidence_format"} == set(C.REASON_CODES)
    ok = C.feedback_line(e, True, False, {"peak_force_band": "below_15N", "controller_claim": "failed", "end_reason": "prepress_jam"})
    assert ok == {"id": "exp_secret", "trusted_scorer": {"inserted": False, "safety_eligible": True, "peak_force_band": "below_15N"},
                  "skill_reported": {"claim": "failed", "end_reason": "prepress_jam"}}                 # scorer labels and the candidate's own report, kept apart


def test_the_halt_is_classified_from_the_trusted_file_and_shown_only_as_a_fixed_code(tmp_path):
    line = lambda cls: json.dumps({"item": "a", "failures": ["peak tool force 31.2 N >= 30.0 N"], "classes": cls}) + "\n"
    assert C.halt_class(line(["safety"]), "halt: x") == "safety" and C.halt_class(line(["infrastructure"]), "halt: x") == "infrastructure"
    assert C.halt_class("not json", "halt") == "safety" and C.halt_class(None, "all episodes ran") is None and C.halt_class(None, "stopped: host error") == "infrastructure"
    s, m, scored = T._session(tmp_path, [SUB + READ, READ], halt="peak tool force 31.2 N >= 30.0 N")
    rec = s.run("Begin.")
    shown = "".join(json.loads(x)["result"] for x in (tmp_path / "journal.jsonl").read_text().splitlines() if '"kind": "tool"' in x)
    assert '"stage_halted": "safety_halt"' in shown and "the stage halted (safety_halt)" in shown and "31.2" not in shown and "peak tool force" not in shown
    assert rec["halt"].startswith("peak tool force") and rec["end_class"] == "safety_halt"             # the trusted text stays in the trusted record


def test_score_feedback_and_tool_errors_pass_the_same_vocabulary_gate_as_the_store(tmp_path):
    root = T._root(tmp_path / "r", 1)
    st = T.ST.Store([("baseline", root)], ids=T._all(root))
    assert st.release("plain text") == "plain text" and st.release("depth near hole_top") .startswith("[withheld")
    m = T.Model([[("experience_summary", {"id": "hole_top"})], FIN])
    s = Q.Session(tmp_path / "s", st, None, m)
    s.run("Begin.")
    shown = [json.loads(x)["result"] for x in (tmp_path / "s" / "journal.jsonl").read_text().splitlines() if '"kind": "tool"' in x]
    assert shown[0].startswith("[withheld") and "hole_top" not in shown[0]


def test_the_store_serves_the_approved_bytes_even_if_the_files_change_later(tmp_path):
    root = T._root(tmp_path, 1)
    eid = next(iter(T._all(root)))
    man = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    with pytest.raises(T.ST.StoreError, match="not the approved one"):
        T.ST.Store([("baseline", root)], ids={eid}, manifests={str(root): "0" * 64})
    st = T.ST.Store([("baseline", root)], ids={eid}, manifests={str(root): man})
    before = json.dumps(st.summary(eid))
    rec = json.loads((root / eid / "record.json").read_text())
    rec["outcome"]["end_reason"] = "edited_after_approval"
    (root / eid / "record.json").write_text(json.dumps(rec))                                           # the file changes during the session
    (root / eid / "frames.npz").write_bytes(b"other bytes")
    assert json.dumps(st.summary(eid)) == before and "edited_after_approval" not in json.dumps(st.index())
    with pytest.raises(T.ST.StoreError, match="frames differ from the approved manifest"):
        st.keyframes(eid, observation=0)


# ------------------------------------------------------------------ D: the evidence format is documented and checked at admission
GOOD = "f2 insert_f2/5-N+c0 bd4cc1 k7 ph=P4 %s%s src=dr %s dF=0.1,0.6,0.4 n=2,1,3,0"


def _fmt(what="push3:pre1.2mm@8.0N,F=3.1", tr="", est="r=0.40,1.10,-1.70 s=-"):
    return GOOD % (what, (" tr=" + tr) if tr else "", est)


def test_the_interface_documents_the_evidence_and_transition_format_and_who_says_what():
    for w in ("EVIDENCE FORMAT", "tr=<tr>", "P<digit>>P<digit>:<reason>", "a-z, 0-9 and _", "1 to 40 of a-z and _ only", "at most 300 characters", "VERSION variable",
              "refused at admission", "WHO SAYS WHAT", "trusted scorer labels", "the skill's own reports and estimates"):
        assert w in Q.SYSTEM, w
    assert not T.X.leak_refusals({"t": Q.SYSTEM})


def test_benign_identifiers_with_digits_are_accepted_where_the_record_schema_allows_them():
    for e in (_fmt("retry1"), _fmt("hold2_wait"), _fmt("abort_relief0.8mm:jam2"), _fmt(est="note=no_fit3"), _fmt("probe2", "P3>P4:aligned"), _fmt(tr="P4>P3:back_off;P3>P4:again")):
        assert P.EVIDENCE.fullmatch(e), e
    for e in (_fmt(tr="P4>P3:retry1"), _fmt("recover2.0mm"), _fmt("Retry"), _fmt("x" * 41), _fmt("retry1 extra=612.34"), _fmt(est="note=a b"), _fmt().replace("src=dr", "src=or")):
        assert not P.EVIDENCE.fullmatch(e), e                               # digits in a transition reason, free numbers, capitals, extra tokens, an oracle source
    assert T.X.end_reason(_fmt("retry1")) == "retry" and T.X.end_reason(_fmt("abort_relief0.8mm:jam2")) == "abort_relief"   # the schema's end reason stays a-z_


def test_admission_refuses_evidence_that_could_not_be_exported_before_any_simulator_episode():
    ver = "insert_f2/5-N+c0"
    res = {"nominal_a": {"evidence": [_fmt(), _fmt("retry1")]}, "deeper_jam_10mm": {"evidence": [_fmt(tr="P4>P3:retry1"), _fmt() + " " + "z" * 300, _fmt().replace("+c0", "")]}}
    bad = A.evidence_format_refusals(res, ver)
    assert len(bad) == 3 and all(b.startswith("deeper_jam_10mm: evidence of step") for b in bad)       # digits in a transition, too long, a hard-coded version
    assert A.rename_version('VERSION = "insert_f2/5-N"\n', 3) == 'VERSION = "insert_f2/5-N+c3"\n' and C._rename_version('VERSION = "a"\n', 1) == 'VERSION = "a+c1"\n'


def test_a_candidate_with_an_unexportable_evidence_string_fails_the_real_admission_in_the_sandbox(tmp_path):
    old = '        ev += " dF=%.1f,%.1f,%.1f n=%d,%d,%d,%d" %'
    assert T.BASE.count(old) == 1
    r = A.admit({"insert_f2.py": T.BASE.replace(old, '        ev += " extra=%d" % k\n' + old)}, tmp_path / "w")
    assert r["admitted"] is False and r["stage"] == "behaviour" and any("outside the evidence format" in x for x in r["refusals"])
    assert all("evidence" not in m or isinstance(m.get("last_evidence"), str) for m in r["behaviour"].values()) and "evidence" not in r["behaviour"]["nominal_a"]
    assert not (tmp_path / "w" / "plant_stderr.txt").exists()


# ------------------------------------------------------------------ B, F: the production launcher with a mocked provider and the real meter
REAL = all((C.OUT / c / "experience" / "manifest.json").is_file() for c in C.ACQ_COLLECTIONS) and (C.OUT / C.REQUAL_RUN / "qualification_report.json").is_file()
needs_runs = pytest.mark.skipif(not REAL, reason="the archived C1 runs are not on this machine")
RUNS = ",".join(C.ACQ_COLLECTIONS)


def _auth(tmp_path, monkeypatch, run="acq_test"):
    monkeypatch.setattr(C, "ACQ_AUTH", tmp_path / "c1_acq1_authorization.json")
    monkeypatch.setattr(C, "ACQ_RUN_ROOT", tmp_path / "runs")
    need = C.acq_request()
    a = {"authorized": True, "authorized_by": "user (cpu test stand-in)", "stage": "c1_acq1", "partition": "acquisition_practice", "run": run, "collection_run": RUNS,
         "protocol_sha256": C.protocol_shas("c1_acq1"), "adaptation_seeds_sha256": C._sha(C.ADAPT_SEEDS_V2), "freeze_sha256": C._sha(C.FREEZE), "controller_sha256": C._sha(C.CONTROLLER),
         "host_sha256": C._sha(C.HOST_FILE), "experience_module_sha256": C._sha(ROOT / "m10_experience.py"), "supervise_module_sha256": C._sha(C.SUPERVISE_FILE),
         "modules_sha256": {m: C._sha(ROOT / m) for m in C.ACQ_MODULES}, "model": Q.CFG["model"], "prompt_cache_ttl": "1h", "effort": Q.CFG["effort"], "max_tokens": Q.CFG["max_tokens"],
         "training": False, "prices_verified_on": "2026-12-09", "launch_manifest": json.loads(json.dumps(C.launch_manifest(RUNS))),
         **{k: need[k] for k in ("simulator_runs_cap", "gpu_h_cap", "storage_gb_cap", "api_usd_cap", "model_requests_cap", "candidate_revisions_cap", "adaptation_episodes_cap")}}
    (tmp_path / "c1_acq1_authorization.json").write_text(json.dumps(a))
    return a


class Provider:
    """A mocked provider at the transport boundary (what acquisition_harness_v2.claude_step_v2 returns): scripted tool
    calls, a provider-shaped usage object, an optional failure. Nothing leaves the process."""

    def __init__(self, script, fail_at=None):
        self.script, self.fail_at, self.seen = list(script), fail_at, []

    def __call__(self, system, messages, tools, plan):
        self.seen.append({"tools": [t["name"] for t in tools], "plan": dict(plan), "first": messages[0]["content"] if len(self.seen) == 0 else None})
        if len(self.seen) == self.fail_at:
            raise TimeoutError("no response")
        step = self.script.pop(0)
        w = int(plan["est_prompt_tokens"])
        u = {"input_tokens": 40, "output_tokens": 1500, "cache_read_input_tokens": 0, "cache_creation_input_tokens": w // 2,
             "cache_creation": {"ephemeral_1h_input_tokens": w // 2, "ephemeral_5m_input_tokens": 0}, "service_tier": "standard"}
        return NS(id=f"msg_{len(self.seen)}", content=[NS(type="tool_use", id=f"tu{len(self.seen)}_{i}", name=n, input=a) for i, (n, a) in enumerate(step)], stop_reason="tool_use",
                  usage=NS(model_dump=lambda: u, **u))


def _stub_score(k, src):
    return {"root": None, "exportable": [], "values": {}, "episodes": [C.feedback_line({"id": "x", "inserted": False, "safety_eligible": True, "refusals": []}, False, True)] * 6, "halt": None, "halt_class": None}


@needs_runs
def test_the_launcher_refuses_before_creating_anything_without_authorization_or_certificate(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "ACQ_AUTH", tmp_path / "none.json")
    monkeypatch.setattr(C, "ACQ_RUN_ROOT", tmp_path / "runs")
    monkeypatch.setattr(C, "CERT", tmp_path / C.CERT.name)                                             # this test's world has no certificate, whatever the repository holds
    with pytest.raises(SystemExit, match="no c1_acq1 authorization record"):
        C.run_acq("acq_test", RUNS, transport=Provider([]), score=_stub_score)
    assert not C.CERT.exists() and not C.ACQ_AUTH.exists()
    assert not (ROOT / "docs/scale001/m10/c1/c1_acq1_authorization.json").exists()                     # no live paid authorization in the repository
    a = _auth(tmp_path, monkeypatch)                                                                   # a complete record, but no accepted certificate for the changed host
    p = Provider([FIN])
    with pytest.raises(SystemExit) as e:
        C.run_acq("acq_test", RUNS, transport=p, score=_stub_score)
    assert "c1_host_compatibility_certificate.json does not exist" in str(e.value) and "nothing was run" in str(e.value)
    assert p.seen == [] and not (tmp_path / "runs").exists()                                           # no provider call, no run directory, no meter
    assert a["launch_manifest"]["qualification"]["compatibility_certificate_sha256"] is None
    assert any("compatibility certificate hash is absent" in x for x in C.acq_authorization_refusal("acq_test", a, RUNS))   # turn 23 E: the record itself is refused too


@needs_runs
def test_the_production_launcher_runs_a_session_through_the_real_meter_with_a_mocked_provider(tmp_path, monkeypatch, c1_certified):
    a = _auth(tmp_path, monkeypatch)
    assert a["launch_manifest"]["qualification"]["compatibility_certificate_sha256"] == C._sha(c1_certified)
    p = Provider([[("list_experiences", {}), ("compare_experiences", {"ids": []})], SUB, FIN])
    rec = C.run_acq("acq_test", RUNS, transport=p, score=_stub_score)
    d = tmp_path / "runs" / "acq_test"
    assert rec["end"] == "finished by the agent" and rec["scored"] == 1 and rec["exposure"]["received"] == 1 and [r["plan"]["mode"] for r in rec["requests"]] == ["full"] * 3
    assert "initial comparison" in p.seen[0]["first"] and '"not_inserted": {"phases"' in p.seen[0]["first"] and "list_experiences" in p.seen[0]["tools"]   # seen before candidate 1
    assert hashlib.sha256(p.seen[0]["first"].encode()).hexdigest() == a["launch_manifest"]["prompt"]["first_message_sha256"]                           # the approved bytes
    rows, _ = MT.read(d / "api_meter.jsonl")                                                           # the real hash-chained ledger
    assert rows[0]["budget"] == {"authorized_by": a["authorized_by"], "api_usd": 3.0, "gpu_h": 0.0, "simulator_runs": 0}
    assert [r["event"] for r in rows] == ["open"] + ["reserve", "settle"] * 3 and all(r["status"] == "ok" for r in rows if r["event"] == "settle")
    tot = rec["api_meter_total"]
    assert tot["model_calls"] == 3 == len(rec["requests"]) and tot["api_usd"] == pytest.approx(rec["cost_usd"], abs=1e-6) and tot["simulator_runs"] == 0
    assert [r["bound"]["api_usd"] for r in rows if r["event"] == "reserve"] == [q["plan"]["bound_usd"] for q in rec["requests"]]                       # reserved before dispatch
    assert json.loads((d / "session" / "session_record.json").read_text())["api_meter_head"] == MT.read(d / "api_meter.jsonl")[1]
    assert json.loads((d / "launch_manifest.json").read_text()) == a["launch_manifest"]
    ex = json.loads((d / "export_check.json").read_text())
    assert {k: len(v["exportable"]) for k, v in ex.items()} == {"m10c1_collect12": 12, "m10c1_collect8": 8}
    with pytest.raises(SystemExit, match="never reused"):
        C.run_acq("acq_test", RUNS, transport=Provider([FIN]), score=_stub_score)


@needs_runs
def test_a_failed_provider_request_on_the_production_path_is_charged_at_its_bound_and_recorded(tmp_path, monkeypatch, c1_certified):
    _auth(tmp_path, monkeypatch)
    p = Provider([SUB, FIN], fail_at=2)
    rec = C.run_acq("acq_test", RUNS, transport=p, score=_stub_score)
    rows, _ = MT.read(tmp_path / "runs" / "acq_test" / "api_meter.jsonl")
    st = [r for r in rows if r["event"] == "settle"]
    assert rec["end_class"] == "provider_failure" and [r["status"] for r in st] == ["ok", "failed"] and st[1]["charged"]["api_usd"] == rec["requests"][1]["plan"]["bound_usd"]
    assert rec["feedback"][0]["undelivered"] == "provider_request_failed" and rec["api_meter_total"]["model_calls"] == 2 and len(p.seen) == 2
    assert rec["api_meter_total"]["api_usd"] == pytest.approx(rec["cost_usd"], abs=1e-6) and rec["api_meter_total"]["charged_at_bound"] == 1


@needs_runs
@pytest.mark.parametrize("case", ["inventory", "adaptation_pair", "manifest_field", "requalification"])
def test_the_launcher_requires_both_inventories_all_six_pairs_the_manifest_and_the_qualification(tmp_path, monkeypatch, c1_certified, case):
    _auth(tmp_path, monkeypatch)
    real = C.export_check
    if case == "inventory":
        monkeypatch.setattr(C, "export_check", lambda d, t: (lambda r: {**r, "exportable": r["exportable"][:-1]} if Path(d).name == "m10c1_collect8" else r)(real(d, t)))
        want = "m10c1_collect8: the exportable inventory or manifest differs"
    elif case == "adaptation_pair":
        monkeypatch.setattr(C, "ADAPT_V2", C.ADAPT_V2[:-1] + [70999])
        want = "not every adaptation seed has an exported baseline experience"
    elif case == "manifest_field":
        a = json.loads(C.ACQ_AUTH.read_text())
        a["launch_manifest"]["runner_and_dependencies_sha256"]["m8_meter.py"] = "0" * 64
        C.ACQ_AUTH.write_text(json.dumps(a))
        want = "launch_manifest"
    else:
        monkeypatch.setattr(C, "REQUAL_RUN", "no_such_run")
        want = "no passed supervised-host qualification"
    p = Provider([FIN])
    with pytest.raises(SystemExit) as e:
        C.run_acq("acq_test", RUNS, transport=p, score=_stub_score)
    assert want in str(e.value) and p.seen == [] and not (tmp_path / "runs").exists()


def test_the_meter_refuses_the_dollar_and_request_ceilings_before_dispatch(tmp_path):
    sent = []

    def transport(system, messages, tools, plan):
        sent.append(plan["bound_usd"])
        return Provider([READ])(system, messages, tools, plan)
    with pytest.raises(ValueError, match="authorized_by, api_usd, gpu_h, simulator_runs"):
        MT.Meter(tmp_path / "old.jsonl", {"api_usd": 3.0, "model_calls": 20}, disk_paths=[tmp_path])     # the f80ff95 call (Codex C1-01)
    meter = MT.Meter(tmp_path / "m.jsonl", {"authorized_by": "cpu test", "api_usd": 0.30, "gpu_h": 0.0, "simulator_runs": 0}, disk_paths=[tmp_path])
    s = Q.Session(tmp_path / "s", T.FakeStore(), None, C.acq_step(meter, {**Q.CFG, "max_requests": 20}, transport), cfg={"max_cost_usd": 50.0, "keep_cycles": 0})
    rec = s.run("Begin.")                                                                              # the session's own cap is loosened: the meter alone must stop it
    assert rec["end_class"] == "budget" and "the meter refused" in rec["end"] and rec["requests"][-1]["error"] == "meter refused before dispatch"
    assert len(sent) == len(rec["requests"]) - 1 and meter.since(0)["api_usd"] <= 0.30 and rec["cost_usd"] == pytest.approx(meter.since(0)["api_usd"], abs=1e-6)
    assert [r["event"] for r in MT.read(tmp_path / "m.jsonl")[0]][-1] == "refused"
    sent.clear()
    meter = MT.Meter(tmp_path / "n.jsonl", {"authorized_by": "cpu test", "api_usd": 50.0, "gpu_h": 0.0, "simulator_runs": 0}, disk_paths=[tmp_path])
    s = Q.Session(tmp_path / "t", T.FakeStore(), None, C.acq_step(meter, {**Q.CFG, "max_requests": 2}, transport), cfg={"max_cost_usd": 50.0, "keep_cycles": 0})
    rec = s.run("Begin.")
    assert len(sent) == 2 and meter.since(0)["model_calls"] == 2 and "the ceiling is 2" in rec["end"] and rec["end_class"] == "budget"


def test_one_logical_request_is_one_reservation_whatever_the_transport_retries(tmp_path):
    attempts = []

    def transport(system, messages, tools, plan):                           # as claude_step_v2: an error response before any output is repeated inside the transport
        for i in range(3):
            attempts.append(i)
            if i == 2:
                return Provider([FIN])(system, messages, tools, plan)
    meter = MT.Meter(tmp_path / "m.jsonl", {"authorized_by": "cpu test", "api_usd": 3.0, "gpu_h": 0.0, "simulator_runs": 0}, disk_paths=[tmp_path])
    rec = Q.Session(tmp_path / "s", T.FakeStore(), None, C.acq_step(meter, Q.CFG, transport)).run("Begin.")
    assert len(attempts) == 3 and len(rec["requests"]) == 1 and meter.since(0)["model_calls"] == 1 and "same reservation" in rec["accounting"]["http_retries"]
    assert "not absolute" in rec["accounting"]["dollar_guarantee"]


# ------------------------------------------------------------------ user turn 22, decision 5: evidence in the first message
@needs_runs
def test_the_real_first_message_names_both_failures_and_every_success_with_their_own_statistics():
    """One guaranteed retrieval request is acceptable only because the first message already carries deterministic
    evidence about both failed experiences and the successes: each of the 20 records by itself (id, phase path, the
    skill's end reason, scorer labels, last-phase statistics) and the per-phase statistics of both groups."""
    inp, bad = C.acq_inputs(",".join(C.ACQ_COLLECTIONS))
    assert not bad
    ov = json.loads(inp["kickoff"].split(Q.COMPARISON_HEAD)[1])
    recs = ov["records"]
    fails, wins = [r for r in recs if r["inserted"] is False], [r for r in recs if r["inserted"] is True]
    assert (len(recs), len(fails), len(wins)) == (20, 2, 18) and len({r["id"] for r in recs}) == 20
    served = {e["id"] for e in inp["store"].index()["experiences"]}
    assert {r["id"] for r in recs} == served                                   # exactly the records the agent can open
    for r in recs:
        assert set(r) >= {"id", "inserted", "phases", "end_reason", "peak_force_band", "duration_s", "last_phase"}
        assert r["phases"].startswith("P0>") and set(r["last_phase"]) >= {"phase", "duration_s", "force_max_n", "realized_fraction"}
    g = ov["by_trusted_label"]
    assert g["not_inserted"]["records"] == 2 and g["inserted"]["records"] == 18
    assert all(v["records"] >= 1 and "median_force_max_n" in v for grp in g.values() for v in grp["phases"].values())
    assert inp["kickoff"] == C.acq_inputs(",".join(C.ACQ_COLLECTIONS))[0]["kickoff"]      # deterministic


# ------------------------------------------------------------------ Neon R24 F1: the message wrapper is inside the reserved batch
class PadStore(T.FakeStore):
    def __init__(self, pad):
        super().__init__()
        self.pad = pad

    def index(self):
        return {"experiences": [{"id": "exp_1", "pad": "y" * self.pad}]}

    def release(self, text):
        return text


def _boundary_session(d, pad, cap):
    """One response: a submit and one read sized by `pad`; then the feedback request. keep_cycles 0, cold billing."""
    scored = []
    s = Q.Session(d, PadStore(pad), lambda k, src: scored.append(k) or {"root": None, "episodes": [], "halt": None}, T.Model([SUB + READ, FIN], "worst"),
                  cfg={"keep_cycles": 0, "max_cost_usd": cap}, admit=lambda f, w: {"admitted": True, "stage": "behaviour", "refusals": []})
    return s.run("Begin."), scored


def test_the_message_wrapper_is_part_of_the_reserved_batch_at_the_exact_boundary(tmp_path, monkeypatch):
    """Neon R24 F1: a result batch of 39,999 characters under a cap that leaves nothing beyond the reservation. The next
    prompt was 12 estimated units larger than the reserved bound (the user message that wraps the results), so the
    feedback of a scored candidate could not be sent. The wrapper now counts inside the batch cap."""
    full = Q.BATCH_CHARS["full"]
    probe, _ = _boundary_session(tmp_path / "probe", 30_000, 50.0)
    slack = full - probe["requests"][0]["result_batch_chars"]
    hit = []
    for i, pad in enumerate(range(30_000 + slack - 45, 30_000 + slack + 1)):         # the last 45 sizes that still fit, up to exactly the cap
        loose, _ = _boundary_session(tmp_path / f"l{i}", pad, 50.0)
        res, r1 = loose["reservations"][0], loose["requests"][0]
        assert loose["results_not_shown"] == 0 and r1["result_batch_chars"] <= full
        assert loose["requests"][1]["plan"]["est_prompt_tokens"] <= res["next_prompt_tokens_bound"], (pad, r1["result_batch_chars"])   # the invariant, at every size
        tight = res["spent_usd"] + res["reserved_for_the_feedback_request_usd"]      # a cap with nothing beyond the reservation
        rec, scored = _boundary_session(tmp_path / f"t{i}", pad, tight)
        _ok(rec)
        assert scored == [1] and rec["exposure"]["received"] == 1 and rec["feedback"][0]["received"] == 2, (pad, rec["end"])            # the feedback is not stranded
        hit.append(r1["result_batch_chars"])
    assert full - 1 in hit and full in hit                                           # Neon's case (39,999) and the exact cap were both exercised
    # the defect, reproduced: without the wrapper in the batch the same boundary strands the feedback of a scored candidate
    monkeypatch.setattr(Q, "WRAPPER_CHARS", 0)
    monkeypatch.setattr(Q, "NOTICE_CHARS", 0)                                       # version-3 arithmetic: the version-4 mode-note reserve (120 units) would absorb the 12-unit wrapper
    pad = 30_000 + slack + Q.__dict__["WRAPPER_CHARS"] + 39                           # 39,999 characters of results when the wrapper is not counted
    loose, _ = _boundary_session(tmp_path / "old_l", pad, 50.0)
    res = loose["reservations"][0]
    assert loose["requests"][0]["result_batch_chars"] == full - 1
    assert loose["requests"][1]["plan"]["est_prompt_tokens"] > res["next_prompt_tokens_bound"]
    old, scored = _boundary_session(tmp_path / "old_t", pad, res["spent_usd"] + res["reserved_for_the_feedback_request_usd"])
    assert scored == [1] and old["exposure"]["undelivered_budget_induced"] == 1      # scored, and its feedback could not be paid for


# ------------------------------------------------------------------ Neon R24 F2: one fully funded cycle after the guarantee is lost
def test_a_lost_two_cycle_guarantee_degrades_to_one_fully_funded_cycle_and_says_so(tmp_path):
    """Neon's case: the guarantee holds at request 1; candidate 1 is refused at admission on request 18 (submit-only);
    on request 19 two cycles no longer fit the request ceiling. One complete cycle does (score, feedback on request
    20): it runs, and the record names the disposition. Version 2 refused it and the session ended with 0 scored."""
    scored, admits = [], []

    def admit(files, work):
        admits.append(1)
        return {"admitted": len(admits) > 1, "stage": "behaviour", "refusals": [] if len(admits) > 1 else ["contact speed"]}
    m = T.Model([READ] * 40, "worst", [SUB, SUB, FIN, FIN])
    s = Q.Session(tmp_path, T.FakeStore(), lambda k, src: scored.append(k) or {"root": None, "episodes": [], "halt": None}, m, cfg={"max_cost_usd": 50.0}, admit=admit)
    rec = _ok(s.run("Begin."))
    plans = [r["plan"] for r in rec["requests"]]
    assert plans[0]["cycles_guaranteed"] and plans[17]["mode"] == "submit_only" and plans[17]["cycles_guaranteed"] and not plans[18]["cycles_guaranteed"]
    assert [(r["request"], r["disposition"], r["allowed"], r["later_guaranteed_cycles"]) for r in rec["reservations"]] == [(18, "two_cycles_reserved", True, 1), (19, "single_cycle_fallback", True, 0)]
    assert scored == [2] and rec["feedback"][0]["received"] == 20 and rec["exposure"]["every_scored_result_received"]
    assert rec["cycle_guarantee"] == {"initial": True, "lost_at_request": 19, "single_cycle_fallback_submits": 1, "disposition": "two-cycle guarantee lost; single fully funded cycles allowed"}


def test_the_fallback_never_scores_without_its_own_feedback_funded_and_never_replaces_the_initial_requirement(tmp_path):
    adm = lambda f, w: {"admitted": True, "stage": "behaviour", "refusals": []}
    # (a) lost guarantee, and not even one cycle fits (the feedback would need request 21): refused, no episode
    scored = []
    m = T.Model([READ] * 40, "worst", [FIN])
    s = Q.Session(tmp_path / "a", T.FakeStore(), lambda k, src: scored.append(k) or {"root": None, "episodes": [], "halt": None}, m, cfg={"max_cost_usd": 50.0, "keep_cycles": 0}, admit=adm)
    s.guarantee["initial"] = True
    s.requests = [{"n": i + 1} for i in range(20)]
    out, err = s._submit("src", {"edits": EDIT}, {"messages": [{"role": "user", "content": "x"}], "batch_chars": Q.BATCH_CHARS["submit_only"]})
    assert err and scored == [] and s.reservations[-1]["disposition"] == "refused" and s.episodes == 0
    # (b) the two-cycle reservation was never established at request 1 (a cap too small for it): no fallback, as before
    scored = []
    m = T.Model([SUB, SUB, FIN], "worst", [SUB, SUB, FIN])
    s = Q.Session(tmp_path / "b", T.FakeStore(), lambda k, src: scored.append(k) or {"root": None, "episodes": [], "halt": None}, m, cfg={"max_cost_usd": 0.45}, admit=adm)
    rec = _ok(s.run("Begin."))
    assert rec["cycle_guarantee"]["initial"] is False and "no fallback" in rec["cycle_guarantee"]["disposition"]
    assert scored == [] and all(r["disposition"] == "refused" for r in rec["reservations"]) and rec["reservations"]
    # (c) the normal session keeps both cycles reserved and says so
    s, m, scored = T._session(tmp_path / "c", [READ, SUB, SUB, FIN], usage="worst", submit_only=[SUB, SUB, FIN])
    rec = _ok(s.run(KICK))
    assert scored[:2] == [1, 2] and rec["cycle_guarantee"]["disposition"] == "two cycles reserved throughout"
    assert [r["disposition"] for r in rec["reservations"]][:2] == ["two_cycles_reserved", "feedback_reserved"]
    assert rec["cycle_guarantee"]["single_cycle_fallback_submits"] == 0


# ------------------------------------------------------------------ Neon R24 F3: every imported runtime file is pinned
def test_the_manifest_pins_the_six_direct_imports_and_the_whole_import_closure(monkeypatch, tmp_path):
    six = ("ag001_coder.py", "scale001_m4_simguard.py", "scale001_m3_toolhost.py", "scale001_m3_kin.py", "src/robot_agent/coding_agent.py", "m10_oracle.py")
    assert all(m in C.ACQ_DEPENDENCIES and (ROOT / m).is_file() for m in six)
    assert all((ROOT / m).is_file() for m in C.ACQ_DEPENDENCIES)                                       # every pinned file exists
    clo = C.import_closure()
    named = {*C.ACQ_DEPENDENCIES, *C.ACQ_MODULES, "insert_f2.py", "m10_c1_host.py", "m10_c1_supervise.py"}
    assert {m for m in named if m.endswith(".py")} <= set(clo) and set(six) <= set(clo)
    assert {"m8_loop.py", "scale001_m3_coder.py", "src/robot_agent/helper_validation.py"} <= set(clo)  # files reached only through other files
    assert all(v == C._sha(ROOT / k) for k, v in clo.items())
    man = C.launch_manifest("x,y", inputs={})                                                          # hashes only: no collection needed
    assert set(six) <= set(man["runner_and_dependencies_sha256"]) and all(man["runner_and_dependencies_sha256"].values())
    assert man["import_closure"] == {"files": len(clo), "sha256": hashlib.sha256(json.dumps(clo, sort_keys=True).encode()).hexdigest()}
    changed = dict(clo, **{"m8_loop.py": "0" * 64})                                                    # one byte anywhere in the closure changes the manifest
    monkeypatch.setattr(C, "import_closure", lambda: changed)
    assert C.launch_manifest("x,y", inputs={})["import_closure"]["sha256"] != man["import_closure"]["sha256"]
