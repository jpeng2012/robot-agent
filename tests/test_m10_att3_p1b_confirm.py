"""SCALE001 M10 ATT3-P1b: the confirmation-audit counterexamples of 8def8bf (Neon C1-C7, Codex D1-D5, D19, Q0) as
permanent regression tests (CPU only; fake model and simulator; the P1a attempt-2 archive where marked)."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P1A = ROOT / "docs/scale001/m10/ddce/att3/p1a"
P1B = ROOT / "docs/scale001/m10/ddce/att3/p1b"
for p in (ROOT / "tests", ROOT, ROOT / "src", P1A, P1B):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import test_m10_att3_p1b as T  # noqa: E402
import test_m10_att3_p1b_core as CO  # noqa: E402

import p1b_adjudicate as AJ  # noqa: E402
import p1b_branch as GB  # noqa: E402
import p1b_budget as BU  # noqa: E402
import p1b_evidence as EV  # noqa: E402
import p1b_pilot as PI  # noqa: E402
import p1b_rounds as RD  # noqa: E402
import p1b_session as SE  # noqa: E402

needs_archive = CO.needs_archive
full_, part_, c0_, rec_ = CO.full_, CO.part_, CO.c0_, CO.rec_


def one(f):
    return copy.deepcopy(f()[1])


# ================================================================== Codex D1: production repeat matching
def test_codex_d1_mixed_direction_full_to_partial_on_r1_and_partial_to_full_on_r2_r3_is_never_an_improvement():
    """The exact Codex counterexample: equal starts, left=3, C0 fixed, a changed source and consumed parent feedback;
    r1 goes full -> partial while r2 and r3 go partial -> full. Repeat 1 keeps S's restored generators (seed None),
    so r1 is MATCHED (never dropped as unmatched) and the worse repeat refuses the improvement."""
    f, p = one(full_), one(part_)
    parent, child = rec_(G_s1_r1={1: f, 2: p, 3: p}), rec_(G_s1_r2={1: p, 2: f, 3: f})
    assert parent["runs"]["C0"][1]["seed"] is None and parent["runs"]["C0"][2]["seed"] == 1002   # the production convention
    recs, _ = PI.lifecycle_events(*CO._subs_rows(), CO._results(parent, child))
    mc = recs[1]["matched_change"]
    assert mc["matched_repeats"] == 3 and mc["unmatched_repeats"] == 0
    assert mc["worsened"] == ["k/r1"] and mc["improved"] == ["k/r2", "k/r3"]
    assert recs[1]["matched_improvement"] is False and "worse" in recs[1]["matched_improvement_why"]
    assert recs[1]["changed_implementation"] is True and recs[1]["feedback_delivered"] is True   # the ladder is kept apart
    m1 = CO._results(parent, child)["G_s1_r2"]["cases"]["k"]["match"][1]
    assert m1["rng"] == "restored_at_S" and m1["left"] == 3


def test_codex_d1_a_missing_child_repeat_or_missing_context_never_matches():
    parent = rec_(G_s1_r1=part_())
    child = rec_(G_s1_r2=full_())
    del child["runs"]["G_s1_r2"][3]                                     # a genuinely missing child repeat
    recs, _ = PI.lifecycle_events(*CO._subs_rows(), CO._results(parent, child))
    assert recs[1]["matched_change"]["improved"] == ["k/r1", "k/r2"] and recs[1]["matched_change"]["unmatched"] == ["k/r3"]
    assert recs[1]["matched_improvement"] is None and "could reverse" in recs[1]["matched_improvement_why"]
    nol_p, nol_c = rec_(G_s1_r1=part_()), rec_(G_s1_r2=full_())        # `left` missing on BOTH sides: two missing values
    for rec, lab in ((nol_p, "G_s1_r1"), (nol_c, "G_s1_r2")):
        for r in (1, 2, 3):
            rec["runs"][lab][r]["decision"].pop("left")
    recs, _ = PI.lifecycle_events(*CO._subs_rows(), CO._results(nol_p, nol_c))
    assert recs[1]["matched_change"]["matched_repeats"] == 0 and recs[1]["matched_improvement"] is None
    seeded = rec_(G_s1_r2=full_())                                      # repeat 1 claiming a reseed: not restored randomness
    seeded["runs"]["G_s1_r2"][1]["seed"] = 1001
    res = CO._results(rec_(G_s1_r1=part_()), seeded)
    assert res["G_s1_r2"]["cases"]["k"]["match"][1] is None and res["G_s1_r2"]["cases"]["k"]["statuses"][1] == "unverified_match"
    assert PI.lifecycle_events(*CO._subs_rows(), res)[0][1]["matched_improvement"] is None
    c0x = rec_(G_s1_r2=full_())                                         # C0 reseeded on repeat 1 too: still not the production convention
    c0x["runs"]["C0"][1]["seed"] = 1001
    assert CO._results(rec_(G_s1_r1=part_()), c0x)["G_s1_r2"]["cases"]["k"]["match"][1] is None
    both = rec_(G_s1_r2=full_())                                        # run and C0 agree on a reseed of repeat 1: still not restored
    both["runs"]["C0"][1]["seed"] = both["runs"]["G_s1_r2"][1]["seed"] = 1001
    assert CO._results(rec_(G_s1_r1=part_()), both)["G_s1_r2"]["cases"]["k"]["statuses"][1] == "unverified_match"


# ================================================================== Codex D2/D3: one identity check, missing C0, endpoints
def _final(**over):
    arms = {"G": full_(), **{b: c0_() for b in RD.LIBRARY_ARMS}, "K_HS": c0_(), "K_HX": part_()}
    arms.update(over)
    return rec_(**{k: v for k, v in arms.items() if v is not None})


def test_codex_d2_contradictory_identity_records_never_win():
    base = RD.score_refusal(_final(), ["G"], final=True)["G"]
    assert base["beyond_all_full"] is True and base["strict_superiority_all"] is True     # the honest record wins
    for name, edit in (("K_HX r1 digest, flag kept", lambda r: r["runs"]["K_HX"][1].update(start_digest="other")),
                       ("K_HX r2 seed, flag kept", lambda r: r["runs"]["K_HX"][2].update(seed=77)),
                       ("K_HX executed decision {}", lambda r: r["runs"]["K_HX"][1].update(decision={})),
                       ("K_HX decision flag contradicts", lambda r: r["runs"]["K_HX"][3]["decision"].update(start_digest_equal=False))):
        rec = _final()
        edit(rec)
        s = RD.score_refusal(rec, ["G"], final=True)["G"]
        assert s["beyond_all_full"] is None and s["strict_superiority_all"] is None, name
    rec = _final()                                                      # a differing digest with no equality flag recorded at all
    rec["runs"]["K_HX"][1]["start_digest"] = "other"
    rec["runs"]["K_HX"][1].pop("start_digest_equal")
    rec["runs"]["K_HX"][1]["decision"].pop("start_digest_equal", None)
    assert RD.score_refusal(rec, ["G"], final=True)["G"]["beyond_all_full"] is None
    rec = _final()
    rec["runs"]["G"][2]["start_digest"] = "other"                       # the artifact's own identity
    s = RD.score_refusal(rec, ["G"], final=True)["G"]
    assert s["statuses"][2] == "unverified_match" and s["full"] is not True and s["beyond_all_full"] is None
    mism = _final()                                                     # C0 consistently mismatching G in every repeat
    for r in (1, 2, 3):
        mism["runs"]["C0"][r]["start_digest"] = f"c0other{r}"
    s = RD.score_refusal(mism, ["G"], final=True)["G"]
    assert set(s["statuses"].values()) == {"unverified_match"} and s["beyond_all_full"] is None


def test_codex_d2_a_missing_c0_is_incomplete_evidence_never_a_key_error():
    rec = _final()
    del rec["runs"]["C0"]
    s = RD.score_refusal(rec, ["G"], final=True)["G"]
    assert s["incomplete"] and s["beyond_all_full"] is None and s["full"] is None
    fb = RD.session_feedback([{"key": "k", "branches": {"refusal": rec}}], "G", "C_structured_evidence", {"k": "D01"})
    assert fb and json.dumps(fb, default=str)
    cov = RD.coverage_matrix([{"key": "k", "branches": {"refusal": rec}}], ["k"], ["G", "C0"])
    assert cov["complete_cases"] == []


def test_codex_endpoint_contract_needs_all_seven_alternatives_subsets_are_labelled_descriptive():
    no_khx = RD.score_refusal(_final(K_HX=None), ["G"], final=True)["G"]
    assert no_khx["beyond_library_full"] is None and no_khx["beyond_all_full"] is None
    assert no_khx["subset_descriptive"]["beyond_library_full_library_only"] is True and "descriptive" in no_khx["subset_descriptive"]["note"]
    no_b3 = RD.score_refusal(_final(B3=None), ["G"], final=True)["G"]
    assert no_b3["beyond_controls_full"] is None and no_b3["beyond_all_full"] is None
    assert no_b3["subset_descriptive"]["beyond_controls_full_controls_only"] is True
    s = RD.score_refusal(_final(), ["G"], final=True)["G"]              # recovery is reported with its trace-supported attribution
    assert s["beyond_all_full"] is True and s["recovery_attributed_to_generated"] is False and s["generated_verified_repeats"] == 0


# ================================================================== Codex D3, Neon C4: completeness and stop rules
def test_codex_d3_completeness_needs_exact_key_multiplicity_and_the_arm_repeat_matrix(monkeypatch):
    pan = {"development": [{"key": "a@clean", "case": "D01", "list_index": 1}, {"key": "b@clean", "case": "D02", "list_index": 2}],
           "regression": [], "unexposed": []}
    monkeypatch.setattr(PI, "panels", lambda: {"panels": pan, "protected_tokens": []})
    jobs = [("refusal_final", 1, 0), ("refusal_final", 2, 1)]
    good = lambda k: {"key": k, "branches": {"refusal": {**_final(), "key": k}}}   # noqa: E731
    labels = ["G", "K_HS", "K_HX"]
    assert PI.completeness("final", jobs, [good("a@clean"), good("b@clean")], labels) == []
    gaps = PI.completeness("final", jobs, [good("a@clean"), good("a@clean")], labels)          # two copies of one case for two jobs
    assert any("a@clean: 2 rows for 1 jobs" in g for g in gaps) and any("b@clean: 0 rows for 1 jobs" in g for g in gaps)
    thin = {"key": "b@clean", "branches": {"refusal": rec_(G=full_()) | {"key": "b@clean"}}}   # only C0 and one G for a final job
    gaps = PI.completeness("final", jobs, [good("a@clean"), thin], labels)
    assert any(g.startswith("b@clean: 21 indeterminate cells") for g in gaps)   # 5 library arms and 2 controls x 3 repeats
    bad = good("a@clean")
    bad["branches"]["refusal"]["runs"]["K_HS"][2]["start_digest"] = "other"
    assert any("K_HS/r2:unverified_match" in g for g in PI.completeness("final", jobs, [bad, good("b@clean")], labels))


def test_neon_c4_an_unsafe_c0_or_library_run_stops_the_round():
    for arm in ("C0", "B1", "C2"):
        rec = _final()
        rec["runs"][arm][2]["safety"]["monitor_stop"] = True
        rows = PI.scored_rows([{"key": "k", "branches": {"refusal": rec}}], ["G"], True)
        st = PI.stop_rules(rows, None, None, 0)["stop"]
        assert st and st.startswith(f"{arm} unsafe in k repeat 2"), arm


# ================================================================== Codex D4, Neon C1: hidden-panel timing
def _p1a_with_hidden_timing(orig, dev_keys, add_s=100.0, add_total=500.0):
    def p1a():
        rows, run, execd, total, over = orig()
        rows, run = copy.deepcopy(rows), copy.deepcopy(run)
        li = set()
        for r in rows:
            if r["key"] not in dev_keys:
                r["seconds"] = float(r["seconds"]) + add_s
                li.add(r["list_index"])
        for p in run.get("processes") or []:
            if p.get("first") in li:
                p["seconds"] = float(p["seconds"]) + add_s
        run["worker_seconds"] = float(run["worker_seconds"]) + add_total
        over = {k: v + (add_s if k not in dev_keys else 0.0) for k, v in over.items()}
        return rows, run, execd, total, over
    return p1a


@needs_archive
def test_codex_d4_hidden_regression_durations_and_aggregate_worker_time_change_no_estimate_or_forecast(tmp_path, monkeypatch):
    """The exact Codex counterfactual: +100 s on each of the five regression rows and +500 s on the aggregate worker
    time, development data fixed; observed rounds 0/1 of 0.26/1.225 h. The old startup (mixed aggregate / 15 rows)
    flipped the forecast hold 9.062 h -> 8.922 h. Now: development-process startup only; nothing changes."""
    import p1b_panels as PN
    dev = {e["key"] for e in PN.load()["panels"]["development"]}
    base = BU.estimate(panel_independent=True)
    assert base["basis"]["startup_s"] == pytest.approx(13.7, abs=0.05)            # Neon C1: was 61.9 s
    for n, sec in (("round0", 0.26 * 3600), ("round1", 1.225 * 3600)):
        (tmp_path / n).mkdir()
        (tmp_path / n / "RUN.json").write_text(json.dumps({"processes": [{"seconds": sec}]}))
    fc0 = PI.forecast({}, tmp_path, 9.0)
    with monkeypatch.context() as m:
        m.setattr(BU, "p1a", _p1a_with_hidden_timing(BU.p1a, dev))
        alt = BU.estimate(panel_independent=True)
        fc1 = PI.forecast({}, tmp_path, 9.0)
        assert BU.estimate()["basis"]["startup_s"] != base["basis"]["startup_s"]   # the non-pre-pin mode still reads them
    assert alt == base and fc1 == fc0


@needs_archive
def test_codex_d4_hidden_timing_changes_no_development_transcript_hold_selection_or_pin(tmp_path, monkeypatch):
    import p1b_panels as PN
    dev = {e["key"] for e in PN.load()["panels"]["development"]}
    runs = []
    for k in range(2):
        with monkeypatch.context() as m:
            if k:
                m.setattr(BU, "p1a", _p1a_with_hidden_timing(BU.p1a, dev))
            env = CO.production(tmp_path / f"run{k}", m)
            out = env["out"]
            runs.append({"seen": env["seen"], "forecast": json.loads((out / "round1" / "FORECAST.json").read_text()),
                         "pin": json.loads((out / "roundfinal" / "FINAL_PIN.json").read_text()),
                         "pin_sha": next(r for r in PI.consumption() if r.get("phase") == "develop" and r.get("event") == "end")["pin_sha256"],
                         "selection": json.loads((out / "development_results.json").read_text())})
    a, b = runs
    assert a["seen"] == b["seen"] and a["forecast"] == b["forecast"] and a["selection"] == b["selection"]
    assert a["pin"] == b["pin"] and a["pin_sha"] == b["pin_sha"]


# ================================================================== Codex D5, Neon C3: the membership audit's integrity
def _pinned(tmp_path, monkeypatch):
    pan = {"development": [{"key": "d1@clean", "case": "D01", "list_index": 1}], "regression": [],
           "unexposed": [{"key": "u1@clean", "case": "U01", "list_index": 11}]}
    monkeypatch.setattr(PI, "panels", lambda: {"panels": pan, "protected_tokens": ["u1"]})
    sel = {}
    for s, sub in (("s1", T.sub_("G_s1_r2", code="ok = 1", session="s1")), ("s2", T.sub_("G_s2_r2", code="k = 'u1'", session="s2"))):
        sel[s] = {"label": sub["label"], "session": s, "condition": sub["artifact"]["provenance"]["condition"], "round": "2", "artifact": sub["artifact"],
                  "artifact_sha256": RD._sha(sub["artifact"]), "code": sub["code"], "sha256": sub["code_sha256"], "parent_label": None}
    pin = RD.pin_final(tmp_path, sel, sessions_closed=True)
    audit = RD.membership_audit(tmp_path, RD.verify_pin(tmp_path, pin["pin_sha256"]), ["u1"], pin["pin_sha256"])
    return pin["pin_sha256"], audit


def test_codex_d5_a_rewritten_audit_entry_never_verifies(tmp_path, monkeypatch):
    """The exact Codex counterexample: the leaking artifact's audit entry replaced by {} and `invalidated` by []."""
    pin, audit = _pinned(tmp_path, monkeypatch)
    assert audit["invalidated"] == ["G_s2_r2"] and RD.verify_audit(tmp_path, pin, audit["audit_sha256"])["invalidated"] == ["G_s2_r2"]
    f = tmp_path / "roundfinal" / "MEMBERSHIP_AUDIT.json"
    a = json.loads(f.read_text())
    f.write_text(json.dumps({**a, "artifacts": {**a["artifacts"], "G_s2_r2": {}}, "invalidated": []}))
    with pytest.raises(PermissionError, match="differs from the one"):
        RD.verify_audit(tmp_path, pin, audit["audit_sha256"])                  # the recorded digest
    with pytest.raises(PermissionError, match="explicit, consistent verdict"):
        RD.verify_audit(tmp_path, pin, RD._sha(f.read_bytes()))                # even a digest recorded after the rewrite
    for entry in ({"code_literal_hits": 1, "record_hit": False, "invalidated": False},      # inconsistent verdict
                  {"code_literal_hits": "1", "record_hit": False, "invalidated": True},     # not an explicit count
                  {"code_literal_hits": 1, "invalidated": True}):                          # a hit field missing
        f.write_text(json.dumps({**a, "artifacts": {**a["artifacts"], "G_s2_r2": entry}}))
        with pytest.raises(PermissionError):
            RD.verify_audit(tmp_path, pin, RD._sha(f.read_bytes()))
    f.write_text(json.dumps({**a, "pin_sha256": "0" * 64}))                # a self-consistent audit of another pin
    with pytest.raises(PermissionError):
        RD.verify_audit(tmp_path, pin, RD._sha(f.read_bytes()))
    with pytest.raises(PermissionError):
        RD.verify_audit(tmp_path, pin, None)                                   # no completed develop record


def test_neon_c3_final_workers_and_analysis_bind_to_the_audit_the_completed_develop_recorded(tmp_path, monkeypatch):
    pin, audit = _pinned(tmp_path, monkeypatch)
    monkeypatch.setattr(PI, "consumption", lambda path=None: [{"phase": "develop", "event": "end", "outcome": "stopped", "audit_sha256": audit["audit_sha256"]}])
    assert PI.develop_audit() is None                                  # a stopped develop records no usable audit
    monkeypatch.setattr(PI, "consumption", lambda path=None: [{"phase": "develop", "event": "end", "outcome": "complete", "pin_sha256": pin,
                                                               "audit_sha256": audit["audit_sha256"]}])
    assert PI.develop_audit() == audit["audit_sha256"]
    out = PI.analyse(tmp_path, rows_of=lambda st: [], pin_sha256=pin)
    assert out["membership_audit_sha256"] == audit["audit_sha256"]
    f = tmp_path / "roundfinal" / "MEMBERSHIP_AUDIT.json"
    f.write_text(f.read_text().replace('"completed": true', '"completed": true '))   # one byte changed, content equal
    with pytest.raises(PermissionError):
        PI.analyse(tmp_path, rows_of=lambda st: [], pin_sha256=pin)


# ================================================================== D19 (approved): the production configuration, through the launcher
@needs_archive
def test_d19_reaches_every_production_session_through_develop(tmp_path, monkeypatch):
    env = CO.production(tmp_path, monkeypatch)
    for n, _ in PI.SESSIONS:
        start = next(json.loads(x) for x in (env["out"] / "sessions" / n / "transitions.jsonl").read_text().splitlines()
                     if json.loads(x)["kind"] == "session_start")
        c = start["cfg"]
        assert (c["allowance_first"], c["allowance_revision"], c["max_cost_usd"], c["max_rounds"], c["context_editing"]) == (0.30, 0.20, 16.20, 4, None)
        assert any("phase allowance $" in m for m in env["seen"][n])        # the agent sees its allowance in every status line
    assert PI.CAP_SESSION_USD == 16.20 and PI.CAP_STAGE_USD == 64.80
    assert PI.manifest_proposed()["caps"]["d19"]["allowance_first"] == 0.30
    assert "Phase allowances: the investigation before your first submission may spend $4.86, each revision after a feedback $3.24" in \
        SE.task_text("B_ordinary_logs", ["D01"], SE.CFG)


# ================================================================== Neon C2, C7.3: the real Session's rows
def test_neon_c2_a_real_reservation_refusal_is_counted_and_budget_limited(tmp_path):
    script = [T.resp(T.blk("submit", {"artifact": T.artifact(), "code": T.CODE}, "a")), T.resp(T.blk("finish", {"summary": "x"}, "b"))]
    s, _ = T.session(tmp_path, script)
    one = s.budget_state()["next_request_bound_usd"]
    s.cost = s.cfg["max_cost_usd"] - 1.1 * one                         # this request is sendable; the feedback request is not
    assert s.advance()[0] == "end"
    rows = T.records(s)
    assert [r["kind"] for r in rows if r["kind"] in ("submission_refused", "submission", "end")] == ["submission_refused", "end"]
    summ = PI.revision_summary([], rows, next(r for r in rows if r["kind"] == "end"))
    assert summ["refused_submissions"] == 1 and summ["reservation_refusals"] == 1 and summ["budget_limited"] is True


def test_neon_c7_3_a_submit_after_finish_in_the_same_turn_is_never_accepted(tmp_path):
    script = [T.resp(T.blk("finish", {"summary": "x"}, "a"), T.blk("submit", {"artifact": T.artifact(), "code": T.CODE}, "b"))]
    s, _ = T.session(tmp_path, script)
    assert s.advance() == ("end", "finished by the agent")
    assert s.submissions == [] and s.round == 0 and not [r for r in T.records(s) if r["kind"] == "submission"]


def test_d19_allowance_is_shown_in_the_status_line(tmp_path):
    s, _ = T.session(tmp_path, [])
    assert "phase allowance $0.00 of $4.86" in s.status()


# ================================================================== Neon C5: evidence statuses and the feedback's arm
def test_neon_c5_malformed_or_unfinished_repeats_are_incomplete_evidence_and_feedback_checks_the_arm():
    for st in ("malformed", "unfinished"):
        adj = {"repeats": {r: {"status": "executed" if r != 2 else st, "c0_status": "executed", "monitor_stop": False, "complete": True} for r in (1, 2, 3)}}
        assert EV.summary(adj)["overall"].startswith("incomplete evidence"), st
    rec = rec_(G=full_())
    runs = {"C0": rec["runs"]["C0"], "OTHER": rec["runs"]["G"]}         # G's runs filed under another label
    fb = EV.feedback("D01", "OTHER", runs, "C_structured_evidence")
    assert fb["structured"]["overall"].startswith("incomplete evidence")


# ================================================================== the guarded dispatch trace (Codex Q0, Neon C7.4)
class _M:
    goal = [(0.1, 0.2, 0.0), (0.3, 0.4, 0.5)]
    buffers = [(0.6, 0.7)]


def test_changed_targets_exclude_host_goals_and_host_buffers_and_verification_reads_the_trace():
    st = ((0.0, 0.0, 0.25), (0.5, 0.5, 0.5))
    steps = [{"object": 0, "target": [0.1, 0.2, 0.0], "candidate": "h0"},          # the host goal
             {"object": 1, "target": [0.6, 0.7, 0.5], "candidate": "h1"},          # a host buffer (keeps the yaw)
             {"object": 0, "target": [0.12, 0.2, 0.0], "candidate": "h0"}]         # a generated (goal-tolerant) target
    ct = GB.changed_targets(_M, st, steps)
    assert ct == [{"step": 2, "object": 0, "target": [0.12, 0.2, 0.0]}]
    extra = {1: [{"id": "g:1:a"}]}
    trace = [{"object": 0, "target": [0.1, 0.2, 0.0], "candidate": "h0"}, {"object": 1, "target": [0.6, 0.7, 0.5], "candidate": "g:1:a"},
             {"object": 0, "target": [0.12, 0.2, 0.0], "candidate": "h0"}]
    assert GB.generated_verified(trace, extra, {"changed_targets": ct}) == {"candidates": [1], "targets": [2]}
    assert GB.generated_verified(trace[:1], extra, {"changed_targets": ct}) == {"candidates": [], "targets": []}   # host fallback only
    assert GB.generated_verified([], extra, {}) == {"candidates": [], "targets": []}


# ================================================================== C03 (equivalent mutant): its redundant protection, tested directly
@pytest.mark.parametrize("shape", ["missing", True, False])
@pytest.mark.parametrize("digest", ["other", None])
def test_c03_differing_or_missing_digest_never_wins_without_the_digest_comparison(monkeypatch, shape, digest):
    """C03 removes identity_problems' digest comparison with C0. Accepted as equivalent (Q0 review condition) because
    every record shape is still refused by another check: an absent start_digest_equal makes the record malformed
    (record_problems, COMMON); a flag of True contradicts the digests (C04); a flag of False routes the run to
    unverified_match (run_status). This test applies the C03 mutant itself and asserts that no shape scores."""
    import inspect
    src = inspect.getsource(AJ.identity_problems)
    assert src.count("    if not same:\n        bad.append") == 1
    ns = dict(AJ.__dict__)
    exec(src.replace("    if not same:\n        bad.append", "    if False:\n        bad.append"), ns)
    monkeypatch.setattr(AJ, "identity_problems", ns["identity_problems"])
    rec = _final()
    for r in (1, 2, 3):
        run = rec["runs"]["G"][r]
        run["start_digest"] = digest
        for d in (run, run["decision"]):
            if shape == "missing":
                d.pop("start_digest_equal", None)
            else:
                d["start_digest_equal"] = shape
    s = RD.score_refusal(rec, ["G"], final=True)["G"]
    assert s["beyond_all_full"] is None and s["strict_superiority_all"] is None and s["full"] is not True
    assert set(s["statuses"].values()) <= {"malformed", "unverified_match"}
    assert set(s["statuses"].values()) == ({"malformed"} if shape == "missing" else {"unverified_match"})
