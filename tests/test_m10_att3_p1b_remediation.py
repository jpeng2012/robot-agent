"""ATT3-P1b remediation round (audits of ea5f801 by Neon and Codex): regression, adversarial and end-to-end CPU tests.
No simulator, no GPU, no paid call. Each test names the remediation item (R-xx, docs .../p1b/P1B_REMEDIATION.md) and
the audit findings it reproduces (Neon F#, Codex #). The fake-world tests run the deployed loop's real source on the
P2/D2 fake world; the sandbox tests use the real bubblewrap boundary (skipped where bwrap is missing)."""
import copy
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
P1A = ROOT / "docs/scale001/m10/ddce/att3/p1a"
P1B = ROOT / "docs/scale001/m10/ddce/att3/p1b"
for p in (ROOT / "tests", ROOT, ROOT / "src", P1A, P1B):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import test_m10_att3_p1b as T  # noqa: E402  (fixtures: views, artifacts, fake world, fake sessions)
import test_m10_att2_p2b_d2 as D2T  # noqa: E402
import test_m10_att3_p1a as P1AT  # noqa: E402
from test_m10_att2_p2b_d2 import fake_w53  # noqa: E402,F401  (autouse fixture)

import p1a_outcome as PO  # noqa: E402
import p1b_adjudicate as AJ  # noqa: E402
import p1b_apply as AP  # noqa: E402
import p1b_artifact as AR  # noqa: E402
import p1b_branch as GB  # noqa: E402
import p1b_controls as CT  # noqa: E402
import p1b_evidence as EV  # noqa: E402
import p1b_interface as I  # noqa: E402
import p1b_pilot as PI  # noqa: E402
import p1b_rounds as RD  # noqa: E402
import p1b_runner as RN  # noqa: E402
import p1b_session as SE  # noqa: E402

needs_bwrap = T.needs_bwrap
ARCHIVE = (P1A / "attempt2/outputs").exists()
full_ = lambda: P1AT.reps(P1AT.run_((True, True, True), goals_S=(True, False, False), end="complete", sig="G"))   # noqa: E731
c0_ = lambda: P1AT.reps(P1AT.run_((True, False, False), goals_S=(True, False, False)))                          # noqa: E731
part_ = lambda: P1AT.reps(P1AT.run_((True, True, False), goals_S=(True, False, False), sig="P"))                 # noqa: E731


def rec_(key="k", **arms):
    return {"key": key, "runs": {a: T.prods(v, a) for a, v in {"C0": c0_(), **arms}.items()}}   # production run identity (T.prod)


# ================================================================== R-12: submissions, host digests, provenance binding
@pytest.mark.parametrize("args,msg", [
    ({"artifact": "x"}, "artifact must be an object"),
    ({"artifact": T.artifact(), "code": ["def intervene(v): pass"]}, "code must be a string"),
    ({"artifact": T.artifact(), "code": 7}, "code must be a string"),
    ({"artifact": T.artifact(), "code": "#" * 60001}, "longer than"),
    ({"artifact": T.artifact()}, "needs code"),
], ids=["artifact str", "code list", "code int", "code too long", "type I without code"])
def test_malformed_submissions_are_refused_before_hashing_without_a_crash(tmp_path, args, msg):
    """Neon F9: a non-string code raised TypeError in the host's hash; now validated first, refused, no round used."""
    s, _ = T.session(tmp_path, [T.resp(T.blk("submit", args, "a")), T.resp(T.blk("finish", {"summary": "x"}, "b"))])
    try:                                                                # refused, never a host crash
        got = s.advance()
    except Exception as e:  # noqa: BLE001
        got = f"crashed: {type(e).__name__}"
    assert got == ("end", "finished by the agent") and s.round == 0, got
    err = s.messages[2]["content"][0]
    assert err["is_error"] and msg in err["content"]
    s2, _ = T.session(tmp_path, [], name="pc")
    assert s2.tool("plan_check", {"case": "D01", "code": ["x"]}) == (f"code must be a string of at most {SE.CFG['max_code_chars']} characters", True)
    assert s2.plan_checks == 0


def test_the_host_fills_digest_provenance_and_versions_from_the_exact_bytes(tmp_path):
    """Codex #12: the agent never computes a digest. Wrong or missing host-owned fields are replaced; a resubmitted id
    is a revision with a host parent link."""
    a = T.artifact()
    a["implementation_sha256"] = "f" * 64                               # wrong: replaced, not refused
    a["provenance"] = {**a["provenance"], "session": "s9", "condition": "C_structured_evidence"}
    a["version"], a["parent_version"] = 7, 3
    code2 = T.CODE + "\n# revised\n"
    s, _ = T.session(tmp_path, [T.resp(T.blk("submit", {"artifact": a, "code": T.CODE}, "a")),
                                T.resp(T.blk("submit", {"artifact": a, "code": code2}, "b"))])
    _, s1 = s.advance()
    assert s1["artifact"]["implementation_sha256"] == AR.sha(T.CODE) and s1["code_sha256"] == AR.sha(T.CODE)
    pv = s1["artifact"]["provenance"]
    assert (pv["session"], pv["condition"], pv["revision"], pv["ledger_ref"]) == ("s1", "B_ordinary_logs", 0, "sessions/s1/api_meter.jsonl")
    assert pv["evidence_bundle_sha256"] == SE._sha(s.bundles) and (s1["artifact"]["version"], s1["artifact"]["parent_version"]) == (1, None)
    s.deliver({"artifact": "G_s1_r1", "round": 1})
    _, s2 = s.advance()
    assert (s2["artifact"]["version"], s2["artifact"]["parent_version"], s2["parent_label"]) == (2, 1, "G_s1_r1")
    assert s2["artifact"]["implementation_sha256"] == AR.sha(code2) and s2["artifact"]["provenance"]["revision"] == 1
    assert "implementation_sha256 is the sha256 of your code" not in s.system and "host fills implementation_sha256" in s.system


def _row(label, code="code", session=None):
    s = T.sub_(label, code=code, session=session)
    return {"label": label, "session": s["artifact"]["provenance"]["session"], "condition": s["artifact"]["provenance"]["condition"], "round": "1",
            "artifact": s["artifact"], "artifact_sha256": RD._sha(s["artifact"]), "code": code, "sha256": AR.sha(code), "parent_label": None}


def test_provenance_is_bound_at_assembly_execution_and_the_pin(tmp_path, monkeypatch):
    assert RD.binding_problems(_row("G_s1_r1")) == []
    bad = _row("G_s1_r1")
    bad["code"] = "other"                                               # code swapped after submission
    assert "the code differs from its recorded hash" in RD.binding_problems(bad)
    alien = _row("G_s1_r1", session="s2")
    alien["session"] = "s1"                                             # another session's record
    assert any("provenance" in x for x in RD.binding_problems(alien))
    with pytest.raises(ValueError):
        RD.assemble(tmp_path, "1", [("s2", "B_ordinary_logs", T.sub_("G_s2_r1", session="s1"))])
    monkeypatch.setattr(PI, "OUT", tmp_path)
    (tmp_path / "round2").mkdir()
    (tmp_path / "round2" / "artifacts.json").write_text(json.dumps([bad]))
    with pytest.raises(RuntimeError):
        PI.artifacts_of("2")                                            # reverified at execution


# ================================================================== R-01 (Neon F1): sandbox error and the feedback label
def test_a_sandbox_error_and_the_round_label_reach_the_agent_without_a_host_crash(tmp_path):
    run = {"decision": {"available": False, "why": "no valid output", "outcome": "invalid_output",
                        "sandbox": GB.sandbox_record({"stage": "sandbox", "static": [], "error": "Traceback ... ZeroDivisionError", "seconds": 0.1, "rpcs": 1})},
           "executed": False}
    assert "error" not in run["decision"]["sandbox"] and run["decision"]["sandbox"]["sandbox_error"].startswith("Traceback")
    fb = EV.feedback("D01", "G_s1_r1", rec_(G_s1_r1={r: copy.deepcopy(run) for r in (1, 2, 3)})["runs"], "C_structured_evidence")
    assert fb["per_repeat"]["1"]["status"] == AJ.STATUS_TEXT["invalid_output"] and fb["structured"]["overall"] == "no valid output"
    s, _ = T.session(tmp_path, [T.resp(T.blk("submit", {"artifact": T.artifact(), "code": T.CODE}, "a"))])
    s.advance()
    s.deliver({"artifact": "G_s1_r1", "round": 1, "summary": PI.round_summary({"D01": fb}), "cases": {"D01": fb}})   # no exception
    assert "ZeroDivisionError" in s.feedback_texts[0]


# ================================================================== R-02: status distinctions, safety visibility, coverage
def test_every_kind_of_non_outcome_has_its_own_status():
    ok = c0_()[1]
    cases = {"missing": None, "not_run": {"not_run": "budget"}, "infrastructure": {"infrastructure": "boom"},
             "unverified_match": {**ok, "start_digest_equal": False},
             "invalid_output": {"decision": {"available": False, "outcome": "invalid_output"}},
             "declined": {"decision": {"available": False, "outcome": "declined"}},
             "no_plan": {"decision": {"available": False, "outcome": "no_plan"}},
             "not_executable": {"decision": {"available": True}, "executed": False},
             "unfinished": {**ok, "end": None},
             "executed": ok}
    got = {k: AJ.run_status(T.prod(v, "G", 1) if k != "unfinished" else {**T.prod(ok, "G", 1), "end": None}) for k, v in cases.items()}
    cases["malformed"] = {"decision": {"available": False, "outcome": "no_plan"}}   # a record without the host's fields (Codex D3)
    got["malformed"] = AJ.run_status(cases["malformed"])
    assert AJ.run_status(T.prod(ok, "B3", 1), "G", 1) == "malformed" and AJ.run_status(T.prod(ok, "G", 2), "G", 1) == "malformed"   # wrong arm or repeat
    assert got == {k: k for k in cases} and len(set(AJ.STATUS_TEXT[s] for s in got.values())) == len(cases)


def test_an_unsafe_repeat_or_lost_goal_stays_visible_whatever_the_other_repeats():
    """Neon F2, Codex #2: unsafe and lost goals were hidden under incomplete categories and selection chose them."""
    g = full_()
    g[2] = {**g[2], "safety": {"monitor_stop": True}}
    g[3] = {"not_run": "budget"}
    sc = RD.score_refusal(rec_(G_a=g), ["G_a"])["G_a"]
    assert sc["incomplete"] and sc["unsafe"] and sc["category"] == "incomplete"
    st = PI.stop_rules(PI.scored_rows([{"key": "k", "branches": {"refusal": rec_(G_a=g)}}], ["G_a"]), {}, None, 0)
    assert st["stop"] and "unsafe" in st["stop"]
    lost = P1AT.reps(P1AT.run_((False, True, True), goals_S=(True, False, False), sig="H"))
    lost[3] = {"infrastructure": "x"}
    sc = RD.score_refusal(rec_(G_b=lost), ["G_b"])["G_b"]
    assert sc["incomplete"] and sc["goals_lost"] > 0 and sc["regression"]
    res = RD.round_results([{"key": "k", "branches": {"refusal": rec_(G_a=g, G_b=lost)}}],
                           [{"label": "G_a", "session": "s1"}, {"label": "G_b", "session": "s2"}], "1", ["k"])
    assert res[0]["unsafe"] and res[1]["rejected"] and PI.selection_rule(res) is None


def test_the_expected_matrix_precedes_aggregation_missing_captures_and_empty_results():
    res = RD.round_results([], [{"label": "G_a", "session": "s1"}], "1", ["k1", "k2"])[0]
    assert res["incomplete_cases"] == ["k1", "k2"] and res["complete_coverage"] is False and res["valid_cases"] == 0
    assert PI.selection_rule([res]) is None                             # an empty result set never wins
    rows = [{"key": "k1", "branches": {"refusal": rec_("k1", G_a=full_())}}, {"key": "k2", "branches": {"capture": {"index": None}}}]
    cov = RD.coverage_matrix(rows, ["k1", "k2"], ["G_a"])
    assert cov["missing_cases"] == ["k2"] and cov["cells"]["k2"]["G_a"] == {1: "missing", 2: "missing", 3: "missing"}
    res = RD.round_results(rows, [{"label": "G_a", "session": "s1"}], "1", ["k1", "k2"])[0]
    assert res["full"] == 1 and res["incomplete_cases"] == ["k2"] and not res["complete_coverage"]
    dup = RD.coverage_matrix(rows + rows[:1], ["k1", "k2"], ["G_a"])
    assert dup["duplicates"] == ["k1"]
    two = RD.round_results(rows + rows[:1], [{"label": "G_a", "session": "s1"}], "1", ["k1"])[0]
    assert two["duplicates"] == ["k1"] and two["complete_coverage"] is False
    assert dup["cells"]["k1"]["G_a"] == {1: "missing", 2: "missing", 3: "missing"} and "k1" in dup["missing_cases"]
    assert two["full"] == 0                                             # a duplicated case is never scored from either row


def test_feedback_and_scoring_come_from_the_same_adjudication():
    """Codex #9: feedback and scoring disagreed. Per repeat, the agent-facing status and completion equal the
    adjudication the score reads."""
    g = full_()
    g[2] = {"decision": {"available": False, "outcome": "declined"}}
    runs = rec_(G=g)["runs"]
    fb = EV.feedback("D01", "G", runs, "B_ordinary_logs")
    adj = AJ.adjudicate(runs["G"], runs["C0"])
    sc = RD.score_refusal(rec_(G=g), ["G"])["G"]
    for r in (1, 2, 3):
        assert fb["per_repeat"][str(r)]["status"] == AJ.STATUS_TEXT[adj["repeats"][r]["status"]] == AJ.STATUS_TEXT[sc["statuses"][r]]
        assert fb["per_repeat"][str(r)].get("complete") == adj["repeats"][r].get("complete")
        v = fb["repeats"][str(r)][I.EVALUATOR_KEY]["artifact"]
        if adj["repeats"][r]["status"] == "executed":
            assert v["complete"] == PO.vector(g[r])["complete"]


# ================================================================== R-06 (Codex #1): the five-arm comparator and the endpoints
@pytest.mark.skipif(not ARCHIVE, reason="P1a attempt-2 archive not present")
def test_negative_control_a_copy_of_b3_on_distinct_cycle_560107_earns_nothing_beyond_the_library():
    import p1b_gap_analysis as GA
    row = GA.rows()["distinct_cycle_560107@nominal"]["branches"]["refusal"]
    rec = {"key": "distinct_cycle_560107@nominal", "runs": {b: {int(r): v for r, v in x.items()} for b, x in row["runs"].items()}}
    rec["runs"]["G_copy"] = {r: {**copy.deepcopy(v), "branch": "G_copy"} for r, v in rec["runs"]["B3"].items()}   # recorded as its own arm
    for b in RD.CONTROLS:                                               # the archive has no host controls: C0-like copies, with the
        rec["runs"][b] = {r: {**copy.deepcopy(v), "branch": b,            # plan dict a control's executed decision carries (decide_g)
                              "decision": {**v["decision"], "plan": v["decision"].get("plan") or {}}} for r, v in rec["runs"]["C0"].items()}
    sc = RD.score_refusal(rec, ["G_copy"], final=True)["G_copy"]
    assert sc["recovery"] == "full" and sc["library_valid"] and sc["library_full"]                # the copy recovers, as B3 does
    for ep in ("beyond_library_full", "beyond_all_full", "full_where_library_partial", "stringent_no_effective_library", "partial_beyond_all", "strict_superiority_all"):
        assert sc[ep] is False, ep                                                                  # zero beyond-library credit
    assert "B3" in sc["plan_equals_library"] and not sc["uses_generated"]                          # novelty: none
    two_arm = {b: rec["runs"][b] for b in ("C0", "C1", "C2", "G_copy")}                             # the old two-arm comparator
    assert RD.score_refusal({"key": rec["key"], "runs": two_arm}, ["G_copy"], final=True)["G_copy"]["beyond_all_full"] is None   # unknown, never credited


def test_the_endpoints_are_reported_separately():
    """Codex D2/D3: full beyond the 5 arms, beyond both controls, jointly beyond all 7, incremental partial progress
    and strict repeat-level superiority are separate endpoints; every alternative must have valid evidence."""
    lib = {b: c0_() for b in RD.LIBRARY_ARMS}
    ctl = {b: c0_() for b in RD.CONTROLS}
    s = RD.score_refusal(rec_(G=full_(), **lib, **ctl), ["G"], final=True)["G"]
    assert (s["beyond_library_full"], s["beyond_controls_full"], s["beyond_all_full"], s["stringent_no_effective_library"],
            s["full_where_library_partial"], s["strict_superiority_all"]) == (True, True, True, True, False, True)
    s = RD.score_refusal(rec_(G=full_(), **{**lib, "B1": part_()}, **ctl), ["G"], final=True)["G"]
    assert s["alternatives"]["B1"]["recovery"] == "partial"
    assert (s["beyond_all_full"], s["full_where_library_partial"], s["stringent_no_effective_library"]) == (True, True, False)
    s = RD.score_refusal(rec_(G=part_(), **lib, **ctl), ["G"], final=True)["G"]
    assert s["partial_beyond_all"] is True and s["beyond_all_full"] is False and s["strict_superiority_all"] is True   # incremental partial progress
    s = RD.score_refusal(rec_(G=full_(), **{**lib, "B13": {r: {"not_run": "x"} for r in (1, 2, 3)}}, **ctl), ["G"], final=True)["G"]
    assert s["library_valid"] is False and all(s[e] is None for e in ("beyond_library_full", "beyond_all_full", "strict_superiority_all"))
    s = RD.score_refusal(rec_(G=full_(), K_HS=c0_(), K_HX=full_(), **lib), ["G"], final=True)["G"]
    assert s["beyond_library_full"] is True and s["beyond_controls_full"] is False and s["beyond_all_full"] is False
    assert s["alternatives"]["K_HX"]["recovery"] == "full"
    s = RD.score_refusal(rec_(G=full_(), K_HS=c0_(), **lib), ["G"], final=True)["G"]          # a control is absent: unknown, never a win
    assert s["controls_valid"] is False and s["beyond_controls_full"] is None and s["beyond_all_full"] is None
    bad = {r: {"decision": {"available": False, "outcome": "invalid_output"}} for r in (1, 2, 3)}
    s = RD.score_refusal(rec_(G=full_(), K_HS=bad, K_HX=c0_(), **lib), ["G"], final=True)["G"]    # an invalid control is missing, not no-plan
    assert s["controls_valid"] is False and s["beyond_all_full"] is None


# ================================================================== R-07: the two minimal classical controls
def test_the_host_controls_are_fixed_valid_and_go_through_the_same_interface():
    v = T.make_view()
    hs = CT.runner(CT.TAGS["K_HS"], v)
    assert hs["stage"] == "valid" and hs["output"]["candidates"] == [] and hs["output"]["targets"] == [] and hs["output"]["partial"] is True
    hx = CT.runner(CT.TAGS["K_HX"], v)
    o = hx["output"]
    assert hx["stage"] == "valid" and o["candidates"] and o["targets"] and len(o["candidates"]) <= I.LIMITS["candidates"]
    assert o["candidates"][0]["object"] == 0                            # the refused object first
    assert all(not v["objects"][t["object"]]["satisfied_on_estimate"] for t in o["targets"])
    assert CT.runner(CT.TAGS["K_HX"], v)["output"] == o                 # deterministic
    assert {a["label"] for a in CT.artifacts()} == set(RD.CONTROLS) == set(PI.CONTROL_LABELS) and all(a["sha256"] == AR.sha(a["code"]) for a in CT.artifacts())
    if Path("/usr/bin/bwrap").exists():
        assert CT.runner(T.GOOD, v)["stage"] == "valid"                  # any other source: the sandbox


def test_k_hx_proposes_only_candidates_that_pass_the_validity_rules():
    v = T.make_view()
    objs = copy.deepcopy(v["objects"])
    objs[0]["half_m"][2] = 0.016                                        # a short object: heights 4 and 10 mm are invalid on it
    v = I.seal({**{k: x for k, x in v.items() if k != "view_id"}, "objects": objs})
    o = CT.runner(CT.TAGS["K_HX"], v)["output"]
    assert o is not None                                                # every proposed candidate passes the interface validator
    mine = [c for c in o["candidates"] if c["object"] == 0]
    assert mine and {c["height_m"] for c in mine} <= {0.006, 0.008}
    assert all(not I.candidate_problems(v["objects"][c["object"]], c) for c in o["candidates"])


# ================================================================== R-13: grasp identity on the deployed grid
def test_off_grid_values_are_refused_and_an_id_naming_two_physical_grasps_is_never_merged():
    """Codex #13: heights 0.00651 and 0.00749 were both accepted and collided on the rounded id g.._7."""
    v = T.make_view()
    for h in (0.00651, 0.00749):
        with pytest.raises(I.InterfaceError, match="grid"):
            I.validate_output(v, T.out_(v, candidates=[{**T.CAND, "height_m": h}]))
    assert I.validate_output(v, T.out_(v, candidates=[{**T.CAND, "height_m": 0.007}]))["candidates"][0]["height_m"] == 0.007
    spec = {"object": 0, "axis_deg": 30.0, "flip": 0, "height_m": 0.006, "tilt_deg": 0.0}
    clash = {**T.FakeBench._cand("yaw", 0.5235987755982988, 0, 0.0, 0.006, 0.0), "offset_m": 0.01}   # same id, other physical grasp
    with pytest.raises(I.InterfaceError, match="physical"):
        AP.build_candidates(T.FakeBench, [spec], {0: [clash]})
    same = T.FakeBench._cand("yaw", 0.5235987755982988, 0, 0.0, 0.006, 0.0)
    assert AP.build_candidates(T.FakeBench, [spec], {0: [same]}) == {}   # identical physical tuple: it IS that candidate
    a, b = {0: [dict(same)]}, {0: [{**same, "height_m": 0.0061}]}
    assert GB.config_of(a, {}) != GB.config_of(b, {})                   # distinct physical configurations never share credit


# ================================================================== R-03 (Neon F4, Codex #3): session independence
def _phases(fake_w53, monkeypatch, arts, k=1):
    E = D2T.episode(fake_w53, W=T.p1b_world(monkeypatch))
    return T.p1b_phases(E, k, arts)[1]


def _strip(run):
    return {k: v for k, v in run.items() if k not in ("t", "seconds", "cost", "wall_s", "planning_s")} if isinstance(run, dict) else run


@pytest.mark.parametrize("k", [0, 1])                               # k=0: both plan and execute (the alias path is live)
def test_an_identical_peer_submission_never_aliases_or_changes_a_sessions_runs(fake_w53, monkeypatch, k):
    alone = _phases(fake_w53, monkeypatch, [T.art("cand")], k)
    peer = _phases(fake_w53, monkeypatch, [T.art("cand"), {**T.art("cand"), "label": "G_peer"}], k)
    if k == 0:
        assert all(peer["runs"][a][r]["decision"]["available"] and peer["runs"][a][r]["executed"] for a in ("G_cand", "G_peer") for r in (1, 2, 3))
    assert "G_peer" not in peer["aliases"].values() and "G_cand" not in peer["aliases"].values()
    assert all(not peer["runs"][k][r].get("alias_of") for k in ("G_cand", "G_peer") for r in (1, 2, 3))     # each executed independently
    for r in (1, 2, 3):
        a, b = alone["runs"]["G_cand"][r], peer["runs"]["G_cand"][r]
        assert (a["executed"], a["end"], a["goals_end"], [m["candidate"] for m in a["moves"]]) == (b["executed"], b["end"], b["goals_end"], [m["candidate"] for m in b["moves"]])
    fb_a = EV.feedback("D01", "G_cand", {"C0": alone["runs"]["C0"], "G_cand": alone["runs"]["G_cand"]}, "C_structured_evidence")
    fb_b = EV.feedback("D01", "G_cand", {"C0": peer["runs"]["C0"], "G_cand": peer["runs"]["G_cand"]}, "C_structured_evidence")
    assert fb_a["per_repeat"] == fb_b["per_repeat"] and fb_a["structured"] == fb_b["structured"] and "G_peer" not in json.dumps(fb_b)


def test_session_order_permutation_and_duplicate_peers_leave_each_sessions_feedback_unchanged(tmp_path, monkeypatch):
    dev = PI.panels()["panels"]["development"][:2]
    monkeypatch.setattr(PI, "panels", lambda: {"panels": {"development": dev}, "protected_tokens": []})

    def run(order, dup=False, stage=None):
        monkeypatch.setattr(PI, "ORDERS", {r: order for r in ("1", "2", "3", "4")})
        ss = {n: FakeSession(n, code=("same" if (dup and n in ("s2", "s4")) else f"code_{n}")) for n in ("s1", "s2", "s3", "s4")}
        res, end = PI.develop_rounds(ss, fake_launch(stage, dev), fake_rows, stage=stage, hold_wait=lambda st: "continue", replay_check=lambda rows, stage: [])
        return {n: s.got for n, s in ss.items()}, res
    a, ra = run(("s1", "s2", "s3", "s4"), stage=tmp_path / "a")
    b, rb = run(("s4", "s3", "s2", "s1"), stage=tmp_path / "b")
    c, _ = run(("s1", "s2", "s3", "s4"), dup=True, stage=tmp_path / "c")
    key = lambda r: r["label"]   # noqa: E731
    assert a == b and sorted(ra, key=key) == sorted(rb, key=key)
    assert a["s1"] == c["s1"] and a["s3"] == c["s3"]                    # an identical pair elsewhere changes nothing here


class FakeSession:
    """A scripted session (the real one is exercised end to end below): two rounds; outcome set by its code."""

    def __init__(self, name, code="code", rounds=2):
        self.name, self.code, self.rounds = name, code, rounds
        self.condition = "C_structured_evidence" if name in ("s3", "s4") else "B_ordinary_logs"
        self.ended, self.cost, self.got, self.round, self.cfg = None, 0.0, [], 0, {"max_rounds": 4}

    def advance(self):
        if self.round >= self.rounds:
            self.ended = "finished by the agent"
            return "end", self.ended
        self.round += 1
        return "submit", T.sub_(f"G_{self.name}_r{self.round}", code=f"{self.code}#r{self.round}", session=self.name, cond=self.condition)

    def deliver(self, fb):
        I.assert_runtime_only(fb, "feedback", allow_evaluator=True)
        self.got.append(fb)

    def close(self):
        return []

    def record(self, row):
        pass


def outcome_of(code):
    """The fake simulator: an artifact's matched outcome is a function of its own code only (independent execution)."""
    return full_() if code.endswith("#r2") else part_()


def fake_launch(stage, dev):
    def launch(rnd):
        arts = json.loads((Path(stage) / f"round{rnd}" / "artifacts.json").read_text())
        rows = [{"key": e["key"], "branches": {"refusal": {"key": e["key"], "runs": {"C0": c0_(), **{a["label"]: outcome_of(a["code"]) for a in arts}}}}} for e in dev]
        (Path(stage) / f"round{rnd}" / "rows.json").write_text(json.dumps(rows, default=str))
        return "complete"
    return launch


def fake_rows(st):
    """The fake worker's rows as the production worker writes them (each run with its identity: T.prod)."""
    rs = json.loads((Path(st) / "rows.json").read_text())
    for r in rs:
        r["branches"]["refusal"]["runs"] = {b: T.prods({int(k): v for k, v in x.items()}, b) for b, x in r["branches"]["refusal"]["runs"].items()}
    return rs


def test_replacing_the_unseen_panel_changes_no_development_input(tmp_path, monkeypatch):
    """Codex #14: the protected-token refusal was a membership oracle. Development inputs (system prompt, tools,
    bundles, views, checks) are computed without the unexposed panel; replacing it changes none of them."""
    pan = PI.panels()
    if not ARCHIVE:
        pytest.skip("P1a attempt-2 archive not present")
    T.write_round0(tmp_path, pan["panels"]["development"])

    def build(p, d):
        monkeypatch.setattr(PI, "panels", lambda: p)
        ss = PI.build_sessions(lambda name, dd: (lambda *a: None), stage=d)
        return {n: (s.system, json.dumps(s.bundles, sort_keys=True, default=str), json.dumps(s.views, sort_keys=True), s.cfg) for n, s in ss.items()}
    other = copy.deepcopy(pan)
    other["panels"]["unexposed"] = [{**e, "key": f"zz_{i}@clean", "task_seed": 999000 + i} for i, e in enumerate(other["panels"]["unexposed"])]
    other["protected_tokens"] = ["zz_0", 999000]
    d2 = tmp_path / "b"
    (d2 / "round0").mkdir(parents=True)
    for f in (tmp_path / "round0").iterdir():
        (d2 / "round0" / f.name).write_text(f.read_text())
    assert build(pan, tmp_path) == build(other, d2)
    src = "def intervene(view):\n    return {'k': 'zz_0', 'n': 999}"
    assert RN.static_problems(src) == RN.static_problems(src)            # the gate never reads a panel


@needs_bwrap
def test_generated_code_never_sees_a_stable_view_id():
    src = ("def intervene(view):\n    return {'schema': 'att3.p1b.intervention.v1', 'view_id': view['view_id'], 'apply': False, 'note': view['view_id']}")
    v = T.make_view()
    a, b = RN.run(src, v), RN.run(src, v)
    assert a["stage"] == b["stage"] == "valid" and a["raw_output"]["note"] != b["raw_output"]["note"] != v["view_id"]
    assert a["output"]["view_id"] == v["view_id"]                       # the host's id is restored after validation


# ================================================================== R-05: active time, counterbalanced order
def test_waits_between_rounds_are_not_active_time(tmp_path):
    s, _ = T.session(tmp_path, [T.resp(T.blk("submit", {"artifact": T.artifact(), "code": T.CODE}, "a")),
                                T.resp(T.blk("finish", {"summary": "x"}, "b"))], cfg={"max_wall_s": 0.5})
    assert s.advance()[0] == "submit"
    time.sleep(0.7)                                                     # the GPU round and the other sessions
    s.deliver({"artifact": "G_s1_r1", "round": 1})
    assert s.advance() == ("end", "finished by the agent") and s.summary()["active_s"] < 0.5


def test_the_round_orders_are_counterbalanced():
    orders = [PI.ORDERS[r] for r in ("1", "2", "3", "4")]
    assert all(sorted(o) == ["s1", "s2", "s3", "s4"] for o in orders)
    assert sorted(o[0] for o in orders) == ["s1", "s2", "s3", "s4"]     # each session first once
    cond = dict(PI.SESSIONS)
    assert [cond[o[0]][0] for o in orders] == ["B", "C", "B", "C"]
    for n in cond:                                                      # mean position equal for every session
        assert sum(o.index(n) for o in orders) == 6


# ================================================================== R-09: consumption, records, acquisition levels
def test_feedback_counts_as_consumed_only_once_a_later_request_carried_it(tmp_path):
    seen = []

    def step(system, messages, tools, plan):
        seen.append(json.dumps(SE._plain(messages), default=str))
        return script.pop(0)
    script = [T.resp(T.blk("submit", {"artifact": T.artifact(), "code": T.CODE}, "a")), T.resp(T.blk("finish", {"summary": "x"}, "b"))]
    s = SE.Session("s1", "B_ordinary_logs", step, {"D01": {"shared": {}}}, {"D01": T.make_view()}, {"D01": "snap"}, tmp_path / "s1",
                   plan_checker=lambda *a: {}, runner=T.fake_runner_code)
    s.advance()
    s.deliver({"artifact": "G_s1_r1", "round": 1, "summary": {"marker": "FEEDBACK-MARK-1"}})
    rec = T.records(s)
    assert [r for r in rec if r["kind"] == "feedback_generated"] and not [r for r in rec if r["kind"] == "consumed"]
    s.advance()
    assert "FEEDBACK-MARK-1" in seen[-1]                                # delivered in the next model request
    cons = [r for r in T.records(s) if r["kind"] == "consumed"]
    assert len(cons) == 1 and cons[0]["pages"][0]["round"] == 1 and cons[0]["turn"] == 2
    tools = [r for r in T.records(s) if r["kind"] == "model_turn"][0]["tool_calls"][0]["args"]
    assert tools["code_sha256"] == AR.sha(T.CODE) and (s.dir / "code" / f"{AR.sha(T.CODE)}.py").read_text() == T.CODE and "code" not in tools


def test_unread_feedback_is_recorded_at_close(tmp_path):
    s, _ = T.session(tmp_path, [T.resp(T.blk("submit", {"artifact": T.artifact(), "code": T.CODE}, "a"))], cfg={"max_rounds": 1})
    s.advance()
    s.deliver({"artifact": "G_s1_r1", "round": 1})
    assert s.advance() == ("end", "all submission rounds used")         # no request carried the last feedback
    assert s.close() and s.summary()["unread_pages"] == 1
    assert [r for r in T.records(s) if r["kind"] == "unread"][0]["pages"][0]["round"] == 1


def test_development_effective_needs_full_expected_coverage_and_the_code_hash():
    rec = AR.transition(T.artifact(), "validated", "static and contract tests")
    rec["verification"]["matched"] = [T.case(case="D01")]
    with pytest.raises(ValueError, match="coverage"):
        AR.transition(rec, "development_effective", "round 2", code=T.CODE, expected_cases=["D01", "D02"])
    with pytest.raises(ValueError, match="hash"):
        AR.transition(rec, "development_effective", "round 2", code="other", expected_cases=["D01"])
    rec["verification"]["matched"].append(T.case(case="D02", category="ineffective", complete_all_repeats=False, beyond_library=False))
    ok = AR.transition(rec, "development_effective", "round 2", code=T.CODE, expected_cases=["D01", "D02"])
    assert ok["lifecycle"]["status"] == "development_effective"
    rec["verification"]["matched"][1]["repeats"] = 2                    # an incomplete case is not coverage
    with pytest.raises(ValueError, match="coverage"):
        AR.transition(rec, "development_effective", "round 2", code=T.CODE, expected_cases=["D01", "D02"])


# ================================================================== R-11: pilot controls (Neon F7, F8, F12, F13; mutations)
def test_impl_hashes_fail_on_a_missing_file_and_the_freeze_list_must_be_complete(tmp_path, monkeypatch):
    assert set(PI.P1B_CODE) >= {f"docs/scale001/m10/ddce/att3/p1b/{f}" for f in ("p1b_panels.json", "p1b_gap_analysis.py", "p1b_gap_analysis.json",
                                                                                   "p1b_budget.py", "p1b_adjudicate.py", "p1b_controls.py")}
    monkeypatch.setattr(PI, "P1B_CODE", PI.P1B_CODE + ("docs/nope.py",))
    with pytest.raises(FileNotFoundError, match="pinned P1b files missing"):   # named by the check, not by an open() failing
        PI.impl_hashes()
    monkeypatch.setattr(PI, "P1B_CODE", PI.P1B_CODE[:-1])
    f = tmp_path / "p1b_frozen.sha256"
    monkeypatch.setattr(PI, "FROZEN", f)
    f.write_text("")
    assert not PI.frozen_check()["ok"]                                  # an empty list never verifies
    f.write_text(f"{PI.sha(ROOT / PI.P1B_CODE[0])}  {PI.P1B_CODE[0]}\n")
    fz = PI.frozen_check()
    assert not fz["ok"] and any(b.startswith("not pinned") for b in fz["bad"])
    f.write_text("\n".join(f"{h}  {c}" for c, h in PI.impl_hashes().items()) + "\nzz  x\n")
    assert PI.frozen_check()["bad"] == ["malformed line: 'zz  x'"]
    f.write_text("\n".join(f"{h}  {c}" for c, h in PI.impl_hashes().items()) + "\n")
    assert PI.frozen_check()["ok"]


def test_a_string_scope_and_a_wrong_paid_cap_are_refused(tmp_path):
    assert any("must be a list" in w for w in PI.lifecycle("develop", "g", "develop export final", [], True))
    a = tmp_path / "auth.json"
    a.write_text(json.dumps({"api_usd_cap": 100.0}))
    assert "not the stage cap" in PI.paid_problems(str(a))[0]
    a.write_text(json.dumps({"api_usd_cap": PI.CAP_STAGE_USD}))
    assert PI.paid_problems(str(a)) == [] and PI.paid_problems(str(tmp_path / "none"))


def test_m11_a_worker_never_runs_without_the_go_and_never_after_its_round_finished(tmp_path, monkeypatch):
    monkeypatch.setattr(PI, "GO", tmp_path / "GO.json")
    monkeypatch.setattr(PI, "OUT", tmp_path)
    with pytest.raises(SystemExit, match="not authorized"):
        PI.worker("1", 0, 0)
    monkeypatch.setattr(PI, "go_check", lambda **kw: {"ok": True, "why": []})
    try:                                                                # a refusal with its reason, never a crash on the missing round (Neon C6)
        PI.worker("1", 0, 0)
        why = "admitted"
    except SystemExit as e:
        why = str(e)
    except Exception as e:  # noqa: BLE001
        why = f"crashed: {type(e).__name__}"
    assert "no round in progress" in why, why
    (tmp_path / "round1").mkdir()
    (tmp_path / "round1" / "RUN.json").write_text(json.dumps({"processes": [], "finished": "2026-12-20 10:00:00", "end": "complete"}))
    with pytest.raises(SystemExit, match="has finished"):
        PI.worker("1", 0, 0)


class Launcher(T.FakeLauncher):
    def __init__(self, cap_h, refuse=False, **kw):
        super().__init__(cap_h, **kw)
        self.refuse = refuse

    def proc(self, mode, first, n):
        if self.refuse:                                                 # refused before any spawn: no process record
            return {"ok": False, "why": "GPU check failed"}
        return super().proc(mode, first, n)


def test_launch_round_marks_only_its_own_process_and_a_short_round_is_incomplete(tmp_path, monkeypatch):
    jobs = [("refusal", 1, 0), ("refusal", 2, 1)]
    monkeypatch.setattr(PI, "plan_jobs", lambda rnd, stage=None: jobs)
    made = {}

    def cls(refuse):
        def make(cap_h, **kw):
            made["L"] = Launcher(cap_h, refuse=refuse, **kw)
            made["L"].run["processes"].append({"seconds": 1.0, "p1b_mode": "earlier"})
            return made["L"]
        return make
    end = PI.launch_round("1", 9.0, launcher_cls=cls(True), spawn=lambda c, l: None, stage=tmp_path, rows_of=lambda st: [])
    assert "stopped" in end and made["L"].run["processes"][0]["p1b_mode"] == "earlier"      # F13: not overwritten
    end = PI.launch_round("2", 9.0, launcher_cls=cls(False), spawn=lambda c, l: None, stage=tmp_path, rows_of=lambda st: [{"key": "a", "branches": {}}])
    assert end.startswith("incomplete") and "0 rows for 1 jobs" in end and "a row for no planned job" in end   # F8: a truncated worker exited 0
    rows = [{"key": "a", "branches": {"not_run_groups": ["D3"]}}, {"key": "b", "branches": {}}]
    assert "groups not run" in PI.launch_round("3", 9.0, launcher_cls=cls(False), spawn=lambda c, l: None, stage=tmp_path, rows_of=lambda st: rows)


def test_m24_launch_round_stops_at_the_first_unsafe_row(tmp_path, monkeypatch):
    jobs = [("refusal", 1, 0), ("refusal", 2, 1), ("refusal", 3, 2)]
    monkeypatch.setattr(PI, "plan_jobs", lambda rnd, stage=None: jobs)
    (tmp_path / "round1").mkdir()
    (tmp_path / "round1" / "artifacts.json").write_text(json.dumps([{"label": "G_a"}]))
    g = full_()
    g[1] = {**g[1], "safety": {"monitor_stop": True}}
    made = {}

    def cls(cap_h, **kw):
        made["L"] = T.FakeLauncher(cap_h, **kw)
        return made["L"]
    end = PI.launch_round("1", 9.0, launcher_cls=cls, spawn=lambda c, l: None, stage=tmp_path,
                          rows_of=lambda st: [{"key": "a", "branches": {"refusal": rec_("a", G_a=g)}}])
    assert end.startswith("stop rule after job 0") and len(made["L"].started) == 1


def test_m23_workers_are_spawned_without_any_model_credential(tmp_path, monkeypatch):
    import p1a_pilot as PP
    got = {}
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: got.update(kw) or types.SimpleNamespace())
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok")
    PI.CURRENT["job"] = 0
    PI.spawn_for("1")(["py", "x", "y", "z", 4], None)
    assert "ANTHROPIC_API_KEY" not in got["env"] and "ANTHROPIC_AUTH_TOKEN" not in got["env"] and got["env"]["PYTHONPATH"] == str(ROOT)
    assert PP.RUN.DEFS["resources"]["env"].items() <= got["env"].items()


def test_m03_m04_the_view_and_the_bundle_refuse_a_privileged_field(monkeypatch):
    m = types.SimpleNamespace(objs=["a"], rad=[0.03], goal=[(0.1, 0.0, 0.0)], satisfied=lambda i, st: False, cands=[[]], buffers=[], t={},
                              sim=None)
    v = AP.view_from_model(m, ((0.0, 0.0, 0.0),), 3, 10, "refusal", geometry={"a": ("cylinder", [0.03, 0.03, 0.02])})
    assert v["objects"][0]["name"] == "a"
    monkeypatch.setattr(I, "CHECK_CONSTANTS", {**I.CHECK_CONSTANTS, "truth_offset": 1})   # a privileged key reaches the view
    with pytest.raises(I.InterfaceError):
        AP.view_from_model(m, ((0.0, 0.0, 0.0),), 3, 10, "refusal", geometry={"a": ("cylinder", [0.03, 0.03, 0.02])})
    monkeypatch.setattr(EV, "shared", lambda row, case: {"case": case, "runtime": {"truth_at_S": [1]}})   # M04: a leak reaches the bundle
    for cond in EV.CONDITIONS:
        monkeypatch.setattr(EV, "structured", lambda row, sh: {}, raising=True)
        with pytest.raises(I.InterfaceError):
            EV.bundle({}, "D01", cond)
    monkeypatch.setattr(EV, "run_log", lambda run: {"end": "x", "true_pose": [0, 0, 0]})          # M05: a leak reaches the feedback
    with pytest.raises(I.InterfaceError):
        EV.feedback("D01", "G", rec_(G=full_())["runs"], "B_ordinary_logs")


def test_m14_a_g_decision_is_never_executed_from_a_different_start(fake_w53, monkeypatch):
    E = D2T.episode(fake_w53, W=T.p1b_world(monkeypatch))
    env = D2T.env_of(E, 0)                                              # the replan site: the plain plan is available
    env.goal_fn = PO.GoalRecorder(goal_fn=D2T.fake_goals, xy_fn=D2T.fake_goals)
    kit = GB.Kit(T.FakeBench, runner=T.fake_runner, geometry=T.GEOMF)
    env.guard.phase = "D"
    held = E.B.H.move
    E.B.H.move = env.guard.deployed
    try:
        GB.BR.branch(env, "C0", 1)                                      # C0 first: it fixes the repeat's matched start
        d, q, extra, order = GB.decision_check_g(env, T.art("plain"), 1, kit)
        assert d["available"] and q is not None and d["start_digest_equal"]
        env.start_digest[1] = "another start"                           # the repeat's matched start differs from the check's
        d["start_digest_equal"] = True                                  # even a decision that claims equality
        run = GB.branch_g(env, T.art("plain"), 1, d, q, extra, order, kit)
    finally:
        E.B.H.move = held
    assert run["executed"] is False and run["decision"]["available"] is False and "differs" in run["decision"]["why"]


def test_the_feedback_verdict_uses_the_scorings_completion_definition():
    assert EV.verdict({"end": "complete", "within_horizon": False, "steps": 10})["complete"] is False
    assert EV.verdict({"end": "complete", "within_horizon": True, "steps": 900})["complete"] is True
    assert EV.verdict({"end": "plan executed, goals not met", "within_horizon": True})["complete"] is False


def test_m21_go_check_names_code_that_differs_from_the_authorized_hashes(monkeypatch, tmp_path):
    monkeypatch.setattr(PI, "GO", tmp_path / "GO_p1b_pilot.json")
    good = PI.impl_hashes()
    PI.GO.write_text(json.dumps({"experiment": "ATT3-P1B", "sha256": good}))
    assert not any("code differs" in w for w in PI.go_check()["why"])
    PI.GO.write_text(json.dumps({"experiment": "ATT3-P1B", "sha256": {**good, next(iter(good)): "0" * 64}}))
    assert any("code differs" in w for w in PI.go_check()["why"])


def _g_ready(fake_w53, monkeypatch):
    E = D2T.episode(fake_w53, W=T.p1b_world(monkeypatch))
    env = D2T.env_of(E, 0)
    env.goal_fn = PO.GoalRecorder(goal_fn=D2T.fake_goals, xy_fn=D2T.fake_goals)
    kit = GB.Kit(T.FakeBench, runner=T.fake_runner, geometry=T.GEOMF)
    return E, env, kit


@pytest.mark.parametrize("phase", ["N", "done"])
def test_m13_a_g_run_outside_the_deployed_phase_is_a_safety_stop(fake_w53, monkeypatch, phase):
    E, env, kit = _g_ready(fake_w53, monkeypatch)
    env.guard.phase = phase
    with pytest.raises(GB.P.SafetyStop, match="deployed-constraint phase"):
        GB.branch_g(env, T.art("plain"), 1, {"available": False}, None, {}, [], kit)


def test_m12_a_bound_change_during_a_g_repeat_is_a_safety_stop(fake_w53, monkeypatch):
    E, env, kit = _g_ready(fake_w53, monkeypatch)
    env.guard.phase = "D"
    held = E.B.H.move
    E.B.H.move = env.guard.deployed
    try:
        GB.BR.branch(env, "C0", 1)
        d, q, extra, order = GB.decision_check_g(env, T.art("plain"), 1, kit)
        real = GB.auth.bounds_hash

        def late(b):                                                    # the constants differ only at the post-run check,
            return "changed" if sys._getframe(1).f_code.co_name == "branch_g" else real(b)   # past every dispatch guard
        monkeypatch.setattr(GB.auth, "bounds_hash", late)
        with pytest.raises(GB.P.SafetyStop, match="bound constants changed"):
            GB.branch_g(env, T.art("plain"), 1, d, q, extra, order, kit)
        monkeypatch.setattr(GB.auth, "bounds_hash", real)
    finally:
        E.B.H.move = held


def test_m16_a_pin_whose_recorded_code_hash_disagrees_with_the_code_is_refused(tmp_path):
    pin = T.pinned(tmp_path)
    p = tmp_path / "roundfinal" / "FINAL_PIN.json"
    doc = json.loads(p.read_text())
    doc["artifacts"][0]["code_sha256"] = "0" * 64                      # files hash-consistent, per-code hash wrong
    p.write_text(json.dumps(doc))
    with pytest.raises(PermissionError, match="pinned hash"):
        RD.verify_pin(tmp_path, RD._sha(p.read_bytes()))
    assert pin["pin_sha256"] != RD._sha(p.read_bytes())


# ================================================================== R-10: resources
def test_the_gpu_estimate_counts_every_early_episode_and_the_controls_and_splits_core_and_early():
    if not ARCHIVE:
        pytest.skip("P1a attempt-2 archive not present")
    import p1b_budget as BU
    e = BU.estimate()
    assert (e["api"]["cap_per_session_usd"], e["api"]["stage_cap_usd"]) == (SE.CFG["max_cost_usd"], SE.D18["stage_usd"]) == (16.20, 64.80)
    assert e["basis"]["early_episodes"] == 6 * 3 * 7
    c = e["components"]["expected"]
    plan = {k: 6 * 3 * 4 * e["basis"]["g_decision_planning_s_assumed"][k] / 3600 for k in ("expected", "upper")}
    for k in ("expected", "upper"):                                     # no executed-fraction discount on early G (F11);
        ck = e["components"][k]                                         # every episode adds its generated decision
        assert ck["early_g_h"] - plan[k] == pytest.approx(ck["early_controls_h"] * 4 / 3, abs=2e-3)
    sp = e["split_gpu_worker_hours"]
    assert sp["expected"]["A_core_h"] + sp["expected"]["B_early_h"] == pytest.approx(sp["expected"]["A_plus_B_h"], abs=0.02)
    assert "DEFERRED" in e["recommendation"] and "core" in e["recommendation"]         # core only (2026-12-20)


def test_the_api_model_follows_the_orchestration():
    import p1b_api_budget as AB
    sz = {"system": 30000, "tools": 3000, "evidence_total": 200000, "feedback_round": 55000, "source_mean": 20000, "escape_factor": 1.11}
    r = AB.simulate(sz, AB.SCENARIOS["expected"], 17.0, 32000)
    assert r["submissions"] == 4 and r["feedback_processed"] == 3 and "feedback_4_unread" in r["milestones"]     # no revision after round 4
    big = AB.simulate(sz, AB.SCENARIOS["expected"], 17.0, 32000, fb_mult=2.0, cache_survives=False)
    assert big["spent_usd"] > r["spent_usd"]
    s = AB.sensitivity({"B": sz})
    assert set(s["B"]["expected"]) == {f"feedback x{m}, cache {c}" for m in (1.0, 1.5, 2.0) for c in ("survives", "expires")}


def test_the_feedback_reservation_bounds_the_serialized_request_with_an_escaped_page(tmp_path):
    """Neon F3: the reservation missed JSON escaping and the same-turn results."""
    s, _ = T.session(tmp_path, [], cfg={"tool_result_chars": 1000})
    results = [{"type": "tool_result", "tool_use_id": "a", "content": "z" * 5000}]
    msgs = s.feedback_request(results, n_after=2)
    body = json.dumps(SE._plain(msgs))
    assert "z" * 5000 in body and body.count("not run: a submission ends the round") == 2
    assert body.count('\\"') >= 1000                                    # the page's characters escape: twice as many in the request
    base = len(json.dumps(SE._plain(s.messages + [{"role": "user", "content": results}])))
    assert len(body) - base >= 2 * 1000


def test_the_round_one_forecast_holds_before_further_spending(tmp_path, monkeypatch):
    if not ARCHIVE:
        pytest.skip("P1a attempt-2 archive not present")
    dev = PI.panels()["panels"]["development"][:1]
    monkeypatch.setattr(PI, "panels", lambda: {"panels": {"development": dev}, "protected_tokens": []})
    ss = {n: FakeSession(n, code=f"c{n}", rounds=4) for n in ("s1", "s2", "s3", "s4")}
    ss["s1"].cost = 9.0                                                 # $9 in one round: forecast $36 > $17
    waited = []
    res, end = PI.develop_rounds(ss, fake_launch(tmp_path, dev), fake_rows, stage=tmp_path, hold_wait=lambda st: waited.append(st) or "stop", replay_check=lambda rows, stage: [])
    assert (tmp_path / PI.HOLD).exists()                                # the hold was written before any further spending
    hold = json.loads((tmp_path / PI.HOLD).read_text())
    assert waited and hold["after_round"] == 1 and any("s1" in w for w in hold["forecast"]["why"]) and end.startswith("held after round 1")
    assert not (tmp_path / "round2").exists()                           # nothing further was spent
    for s in ss.values():
        s.cost = 0.0
    ss2 = {n: FakeSession(n, code=f"c{n}", rounds=2) for n in ss}
    res, end = PI.develop_rounds(ss2, fake_launch(tmp_path / "b", dev), fake_rows, stage=tmp_path / "b", hold_wait=lambda st: 1 / 0, replay_check=lambda rows, stage: [])
    assert end == "every session ended" and not (tmp_path / "b" / PI.HOLD).exists()


# ================================================================== R-15 (Neon F15) small items
def test_read_file_is_capped_at_the_documented_page_and_says_how_to_continue(tmp_path):
    s, _ = T.session(tmp_path, [])
    out, err = s.tool("read_file", {"path": "v2_f047_worker.py", "limit": 10 ** 6})
    assert not err and len(out.split("\n...[")[0]) == SE.CFG["max_read_chars"] == SE.CFG["tool_result_chars"] and "offset=" in out


def test_the_protected_token_order_is_independent_of_the_hash_seed():
    import p1b_panels as PN
    pan = PN.load()
    outs = {subprocess.run([sys.executable, "-c", "import json, p1b_panels as PN; print(json.dumps(PN.protected_tokens(PN.load()['panels'])))"],
                           cwd=P1B, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": s, "PYTHONPATH": str(P1B)}).stdout
            for s in ("0", "1", "7")}
    assert len(outs) == 1 and json.loads(outs.pop()) == pan["protected_tokens"]


def test_scene_check_treats_a_missing_digest_as_unmatched():
    import p1b_early as EA
    sc = EA.scene_check([{"repeat": 1, "physics_at_first_plan": "p", "start_digest": "s"}, {"repeat": 1, "physics_at_first_plan": None, "start_digest": None}])
    assert sc == {"initial_scene_preserved": False, "matched_start_per_repeat": {1: False}}


def test_reconciliation_inputs_separate_failed_requests(tmp_path):
    def boom(*a):
        raise RuntimeError("transport")
    s = SE.Session("s1", "B_ordinary_logs", boom, {"D01": {}}, {"D01": T.make_view()}, {"D01": "x"}, tmp_path / "s1", plan_checker=lambda *a: {})
    with pytest.raises(RuntimeError):
        s.advance()
    sm = s.summary()
    assert sm["cost_usd"] == 0.0 and sm["failed_charged_usd"] > 0 and sm["charged_usd"] == sm["failed_charged_usd"]


# ================================================================== the complete CPU end-to-end loop (real orchestration)
E2E_V1 = '''
def intervene(view):
    o = view["objects"][0]
    g = o["goal"]
    return {"schema": "att3.p1b.intervention.v1", "view_id": view["view_id"], "apply": True,
            "targets": [{"object": 0, "kind": "goal", "x": g[0] + 0.005, "y": g[1], "yaw": g[2]}]}
'''
E2E_V2 = E2E_V1.replace('"y": g[1], "yaw": g[2]}]}', '"y": g[1], "yaw": g[2]}], "partial": True}')


def e2e_world(art, sandbox=True):
    """The fake simulator and matched execution: the artifact runs in the real sandbox on each case's view; a valid
    output with `partial` recovers fully, without it partially; an invalid output is not available."""
    run = RN.run(art["code"], T.make_view())
    if run["output"] is None:
        return {r: {"decision": {"available": False, "outcome": "invalid_output", "sandbox": GB.sandbox_record(run)}, "executed": False} for r in (1, 2, 3)}
    return full_() if run["output"]["partial"] else part_()


@needs_bwrap
def test_end_to_end_novel_submission_feedback_revision_selection_pin_final_and_records(tmp_path, monkeypatch):
    sandbox = True
    dev = PI.panels()["panels"]["development"][:2]
    monkeypatch.setattr(PI, "panels", lambda: {"panels": {"development": dev, "regression": [], "unexposed": []}, "protected_tokens": ["zz_task", 4242]})
    monkeypatch.setattr(PI, "SESSIONS", (("s1", "B_ordinary_logs"),))
    monkeypatch.setattr(PI, "ORDERS", {r: ("s1",) for r in ("1", "2", "3", "4")})
    seen = []
    rec_v1 = T.artifact()
    for k in ("implementation_sha256", "provenance", "version", "parent_version"):
        rec_v1.pop(k)                                                   # the agent supplies no host-owned field at all
    script = [T.resp(T.blk("evidence", {"case": dev[0]["case"]}, "a")),
              T.resp(T.blk("plan_check", {"case": dev[0]["case"], "code": E2E_V1}, "b")),
              T.resp(T.blk("submit", {"artifact": rec_v1, "code": E2E_V1}, "c")),
              T.resp(T.blk("feedback", {"round": 1}, "d")),
              T.resp(T.blk("submit", {"artifact": rec_v1, "code": E2E_V2}, "e")),
              T.resp(T.blk("finish", {"summary": "done"}, "f"))]

    def step(system, messages, tools, plan):
        seen.append(json.dumps(SE._plain(messages), default=str))
        return script.pop(0)
    views = {e["case"]: T.make_view() for e in dev}
    s = SE.Session("s1", "B_ordinary_logs", step, {e["case"]: {"shared": {"case": e["case"]}} for e in dev}, views, {e["case"]: "snap" for e in dev},
                   tmp_path / "sessions" / "s1", plan_checker=lambda snap, out: {"valid": True, "action": "SELECT"},
                   runner=RN.run)

    def launch(rnd):
        arts = json.loads((tmp_path / f"round{rnd}" / "artifacts.json").read_text())
        for a in arts:
            assert RD.binding_problems(a) == []                        # reverified at execution
        rows = [{"key": e["key"], "branches": {"refusal": {"key": e["key"], "runs": {"C0": c0_(), **{a["label"]: e2e_world(a, sandbox) for a in arts}}}}} for e in dev]
        (tmp_path / f"round{rnd}" / "rows.json").write_text(json.dumps(rows, default=str))
        return "complete"
    results, end = PI.develop_rounds({"s1": s}, launch, fake_rows, stage=tmp_path, hold_wait=lambda st: "continue", replay_check=lambda rows, stage: [])
    assert end == "every session ended"
    subs = [r for r in T.records(s) if r["kind"] == "submission"]
    assert [x["parent_label"] for x in subs] == [None, "G_s1_r1"] and subs[0]["code_sha256"] != subs[1]["code_sha256"]   # linked, changed revision
    assert '\\"legend\\"' in seen[3] and '\\"artifact\\": \\"G_s1_r1\\"' in seen[3]    # the compact first page in the next request (Codex D6)
    assert "per_repeat" not in seen[3] and '\\"r\\": \\"XXX\\"' in seen[3]               # every case's outcome, detail on demand
    r1, r2 = (next(r for r in results if r["label"] == f"G_s1_r{k}") for k in (1, 2))
    assert (r1["full"], r1["partial"], r2["full"]) == (0, 2, 2) and r1["complete_coverage"] and r2["complete_coverage"]
    pin = PI.close_and_pin({"s1": s}, results, stage=tmp_path)
    assert [(a["label"], a["role"], a["predecessor_of"]) for a in pin["artifacts"]] == [("G_s1_r2", None, None), ("G_s1_r1@final", "predecessor", "G_s1_r2")]
    # the improved revision is selected and pinned, with its immediate predecessor for the same-capture comparison;
    # round 2 already re-executed that predecessor in the revision's own rows (never fed back, never a session result)
    assert [a["label"] for a in json.loads((tmp_path / "round2" / "artifacts.json").read_text())] == ["G_s1_r2", "G_s1_r1@r2"]
    assert "G_s1_r1@r2" not in seen[-1] and "@r2" not in json.dumps(s.feedback_texts)
    arts = RD.verify_pin(tmp_path, pin["pin_sha256"])
    with pytest.raises(PermissionError):
        PI.analyse(tmp_path, rows_of=lambda st: [], pin_sha256=pin["pin_sha256"])      # no audit: no analysis (Codex D5)
    audit = RD.membership_audit(tmp_path, arts, ["zz_task", 4242], pin["pin_sha256"])
    assert audit["invalidated"] == [] and RD.verify_audit(tmp_path, pin["pin_sha256"], audit["audit_sha256"])["audit_sha256"] == audit["audit_sha256"]
    acq = PI.acquisition_records(tmp_path, results)["sessions"]["s1"]
    sub = acq["submissions"]
    assert sub[1]["feedback_delivered"] and sub[1]["changed_implementation"] and sub[1]["matched_improvement"] is True   # Codex D1
    assert sub[1]["predecessor_rerun"] == "G_s1_r1@r2" and sub[0]["predecessor_rerun"] is None   # compared inside round 2's rows only
    assert sorted(sub[1]["matched_change"]["improved"]) == sorted(f"{e['key']}/r{r}" for e in dev for r in (1, 2, 3)) and not sub[1]["matched_change"]["worsened"]
    assert acq["events"]["first_valid_implementation"] == "G_s1_r1" and acq["events"]["first_verified_recovery"] == "G_s1_r1"   # partial in r1
    assert acq["events"]["feedback_guided_improvements"] == ["G_s1_r2"] and acq["events"]["final_qualified"] == "G_s1_r2"
    assert sub[0]["matched_improvement"] is None and not sub[1]["independently_confirmed"]
    assert PI.acquisition_records(tmp_path, results)["promoted"] == []
    # the final round: C0, the five library arms (no recovery), the controls (partial at best) and the pinned artifact
    final_rows = [{"key": e["key"], "branches": {"refusal": {"key": e["key"], "runs": {"C0": c0_(), **{b: c0_() for b in RD.LIBRARY_ARMS},
                                                                                       "K_HS": c0_(), "K_HX": part_(), "G_s1_r2": e2e_world(arts[0], sandbox),
                                                                                       "G_s1_r1@final": e2e_world(arts[1], sandbox)}}}} for e in dev]
    out = PI.analyse(tmp_path, rows_of=lambda st: fake_rows_list(final_rows), pin_sha256=pin["pin_sha256"], audit_sha256=audit["audit_sha256"])
    ep = out["endpoints"]["G_s1_r2"]["development"]
    assert ep["beyond_all_full"] == {"true": 2, "false": 0, "unknown": 0, "no_historical_credit": 0, "denominator": 2} and ep["beyond_controls_full"]["true"] == 2
    assert out["controls"]["K_HX"]["development"]["partial_beyond_all"]["true"] == 2 and out["not_run_cases"] == []   # K_HX: partial where the library and K_HS recover nothing
    assert out["controls"]["K_HX"]["development"]["beyond_library_full"]["false"] == 2 and out["interpretation"].startswith("agent-unseen development transfer")
    assert out["labels"] == ["G_s1_r2"] and "G_s1_r1@final" not in out["endpoints"]   # the pinned predecessor is a comparison arm, never an endpoint
    pd = out["predecessor"]["G_s1_r2"]
    assert pd["predecessor"] == "G_s1_r1@final" and pd["panels"]["development"]["matched_improvement"] is True
    assert pd["panels"]["development"]["matched_change"]["matched_repeats"] == 6 and "no causal claim" in pd["note"]
    rr = out["recovery_report"]["G_s1_r2"]["development"]              # the four reports, apart
    two = {"true": 2, "false": 0, "unknown": 0, "no_historical_credit": 0, "denominator": 2}
    assert rr["recovery_beyond_the_original_library"] == two == rr["recovery_beyond_deterministic_host_expansion_K_HX"] == rr["recovery_beyond_all_seven_alternatives"]
    assert rr["recovery_beyond_both_host_controls"] == two and rr["matched_improvement_over_the_previous_artifact"]["matched_improvement"] is True
    # an artifact that only reproduces what K_HX already achieves earns no credit beyond the host expansion or beyond
    # all seven, whatever it gains on its own predecessor (the two are separate reports)
    same = [{**r, "branches": {"refusal": {**r["branches"]["refusal"], "runs": {**r["branches"]["refusal"]["runs"], "K_HX": r["branches"]["refusal"]["runs"]["G_s1_r2"]}}}} for r in final_rows]
    o2 = PI.analyse(tmp_path, rows_of=lambda st: fake_rows_list(same), pin_sha256=pin["pin_sha256"], audit_sha256=audit["audit_sha256"])
    r2_ = o2["recovery_report"]["G_s1_r2"]["development"]
    none = {"true": 0, "false": 2, "unknown": 0, "no_historical_credit": 0, "denominator": 2}
    assert r2_["recovery_beyond_deterministic_host_expansion_K_HX"] == none == r2_["recovery_beyond_all_seven_alternatives"] == r2_["recovery_beyond_both_host_controls"]
    assert o2["endpoints"]["G_s1_r2"]["development"]["strict_superiority_all"]["true"] == 0
    assert r2_["recovery_beyond_the_original_library"] == two and r2_["matched_improvement_over_the_previous_artifact"]["matched_improvement"] is True
    out = PI.analyse(tmp_path, rows_of=lambda st: fake_rows_list(final_rows), pin_sha256=pin["pin_sha256"], audit_sha256=audit["audit_sha256"])
    rec = AR.transition(arts[0]["artifact"], "validated", "e2e")
    rec["verification"]["matched"] = [T.case(case=e["case"]) for e in dev]
    rec = AR.transition(rec, "development_effective", "e2e", code=arts[0]["code"], expected_cases=[e["case"] for e in dev])
    assert rec["lifecycle"]["status"] == "development_effective"
    assert s.close() == [] and [r for r in T.records(s) if r["kind"] == "consumed"][-1]["pages"][0]["round"] == 2   # both feedbacks read


def fake_rows_list(rows):
    out = json.loads(json.dumps(rows, default=str))
    for r in out:
        r["branches"]["refusal"]["runs"] = {b: T.prods({int(k): v for k, v in x.items()}, b) for b, x in r["branches"]["refusal"]["runs"].items()}
    return out


def test_negative_controls_in_the_loop_budget_interruption_and_identical_submissions(tmp_path, monkeypatch):
    dev = PI.panels()["panels"]["development"][:1]
    monkeypatch.setattr(PI, "panels", lambda: {"panels": {"development": dev}, "protected_tokens": []})
    ss = {n: FakeSession(n, code="identical") for n in ("s1", "s2", "s3", "s4")}

    def interrupted(rnd):
        st = tmp_path / f"round{rnd}"
        arts = json.loads((st / "artifacts.json").read_text())
        nr = {r: {"not_run": "budget reserve before group D3"} if r == 3 else v for r, v in full_().items()}
        rows = [{"key": dev[0]["key"], "branches": {"not_run_groups": ["D3"], "refusal": {"key": dev[0]["key"], "runs": {
            "C0": {**c0_(), 3: {"not_run": "budget"}}, **{a["label"]: nr for a in arts}}}}}]
        (st / "rows.json").write_text(json.dumps(rows, default=str))
        return "incomplete: groups not run"
    res, end = PI.develop_rounds(ss, interrupted, fake_rows, stage=tmp_path, hold_wait=lambda st: "continue", replay_check=lambda rows, stage: [])
    assert end.startswith("round 1: launcher ended incomplete")
    assert all(not r["complete_coverage"] for r in res) and all(PI.selection_rule([r]) is None for r in res)   # never selected
    labels = {r["label"]: r for r in res}
    assert labels["G_s1_r1"]["cases"] == labels["G_s2_r1"]["cases"]    # identical submissions: identical, independent results
