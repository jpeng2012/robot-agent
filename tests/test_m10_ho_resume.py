"""M10 block handover, turn 72: resumed acquisition m10ho_resume1 (CPU only: scripted model, fake tool host, no simulator,
no model request)."""
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_m10_ho_stage2 import EXT, S2, needs_data, needs_policy, policy  # noqa: E402

DOCS = ROOT / "docs/scale001/m10/handover"
OUT = EXT / "out"
needs_t70 = pytest.mark.skipif(not (OUT / "m4r1/ho_v3c_sF/privileged").exists(), reason="turn-70 launch folders not present")


def _sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


# ------------------------------------------------------------------ fakes
_BOUNDS = {}


class Host:
    """The tool host as the session sees it (behind m10_ho.Host): bounds, offline check, continuation (panel result) and the
    local score; refusals on demand. Records every call."""

    def __init__(self, cont_detail=None, local_details=()):
        self.calls, self.cont_detail, self.local_details = [], cont_detail, list(local_details)

    def __call__(self, op, **kw):
        self.calls.append({"op": op, **{k: v for k, v in kw.items()}})
        if op == "bounds":
            if not _BOUNDS:
                import scale001_m4a1_coder as A1
                _BOUNDS.update(A1.FakeHost()("bounds"))
            return _BOUNDS
        if op == "check":
            return {"result": {"stage": "done", "status": "abstain", "evidence": "v", "n_actions": None}}
        if op == "continuation":
            if self.cont_detail:
                return {"result": None, "ran": False, "detail": self.cont_detail}
            return {"result": feedback_example(kw["label"]), "ran": True, "detail": ""}
        if op == "score":
            if self.local_details:
                return {"result": None, "detail": self.local_details.pop(0)}
            return {"result": {"criteria": {"restored_disrupted": {"value": 0.1}, "intact_kept": {"value": 1.0}}, "selection_D": 0.9, "eligible": True, "outcomes": {"counts": {"passed": 1}}}}
        if op == "run_python":
            return {"text": "ok", "is_error": False, "images": []}
        return {"host_error": f"unsupported op {op}"}

    def close(self):
        pass


def feedback_example(label):
    import m10_ho_resume_panel as RP
    p = RP.panel_items()
    rows = {k: {"outcome": "completed_by_policy" if k in ("case_04", "case_06") else "not_completed_within_budget", "baseline": "completed" if k in ("case_04", "case_06") else "not_completed",
                "paired": "kept" if k in ("case_04", "case_06") else "not_gained", "steps_under_program": 0, "policy_steps_after_handback": None, "grippers_open_at_handback": None,
                "grippers_open_at_end": [True, True], "calls": {"observation": 1, "physical": 0, "partial": 0, "failed": 0}} for s in ("A", "B") for k in p["sets"][s]}
    return RP.feedback(rows, p["sets"], {k: {"comparable": k != "case_11"} for k in rows}, label)[0]


def reply(*tools):
    import ag001_coder as C1
    r = C1.fake_response(*[("tool", n, a) for n, a in tools])
    r.usage = NS(input_tokens=2000, output_tokens=500, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return r


class Model:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, system, messages, tools, plan):
        self.seen.append({"messages": [m for m in messages], "tools": [t["name"] for t in tools], "system": system})
        return self.replies.pop(0)


@pytest.fixture
def evidence(tmp_path):
    ev = tmp_path / "evidence"
    (ev / "resume").mkdir(parents=True)
    (ev / "resume/notes.json").write_text(json.dumps({"notes": [{"version": 1, "saved": True, "note": "first note"}, {"version": None, "saved": False, "note": "the unsaved fourth"}]}))
    return ev


def session(tmp_path, evidence, model, host=None, **k):
    import m10_ho_resume as R
    host = host or Host()
    return R.ResumeSession(tmp_path / "s", model, R.RouteHost(host), ["case_01", "case_04"], ["case_01"], evidence=evidence, precheck_cases=["case_01"], **k), host


def unique_line():
    """A line that occurs exactly once in the archived v3."""
    import m10_ho_resume_panel as RP
    text = RP.V3.read_text()
    return next(ln for ln in text.splitlines() if len(ln.strip()) > 25 and text.count(ln) == 1)


# ------------------------------------------------------------------ the complete path with a scripted model
@needs_data
def test_seed_feedback_incremental_revision_local_score_and_submit(tmp_path, evidence):
    import m10_acq as ACQ
    import m10_ho_resume as R
    import m10_ho_resume_panel as RP
    old = unique_line()
    edits = [{"old": old, "new": old + "  # revised"}]
    m = Model(reply(("save_program", {"base": 1, "edits": edits, "note": "n2"})), reply(("local_score", {"version": 2})), reply(("submit", {"summary": "s", "version": 2})))
    s, h = session(tmp_path, evidence, m)
    r = s.autonomous()
    d = tmp_path / "s"
    # version 1: the archived v3, saved and scored before any model request
    assert (d / "programs/v1.py").read_bytes() == RP.V3.read_bytes() and s.versions[0]["sha256"] == RP.V3_SHA and s.versions[0]["edit"]["seed"] == "m10ho_acquire2 v3"
    first = m.seen[0]["messages"]
    assert len(m.seen) == 3 and s.turns == 4 and len(first) == 3 and first[1]["content"][0].name == "save_program"
    intro = first[2]["content"][0]["content"]
    assert intro.startswith("RESUMED SESSION.") and "first note" in intro and "a fourth version (not saved): the unsaved fourth" in intro
    assert "Automatic continuation score of version 1 (panel; continuation scores used: 1/4)" in intro and '"set_A": "10 of 10 pairs comparable' in intro
    conts = [c for c in h.calls if c["op"] == "continuation"]
    assert conts[0]["program"].endswith("programs/v1.py") and conts[0]["label"] == "ho_res_score1_v1"
    v2 = s.v2_record()["requests"][0]
    assert v2["response"]["charged_usd"] == 0 and v2["response"]["usage"]["output_tokens"] == 0 and r["resume"]["seeded"]["model_request"] is False
    # version 2: edits of version 1, resolved before the unchanged checks, continuation-scored in the same call
    want, bad = ACQ.apply_edits(RP.V3.read_text(), edits)
    assert not bad and (d / "programs/v2.py").read_text() == want and _sha((d / "programs/v1.py").read_bytes()) == RP.V3_SHA
    prov = json.loads((d / "programs/v2.edits.json").read_text())
    assert prov["base"] == 1 and prov["base_sha256"] == RP.V3_SHA and prov["edits"] == edits and s.versions[1]["edit"]["edits"] == 1
    assert conts[1]["program"].endswith("programs/v2.py") and len(conts) == 2 and [c["version"] for c in r["continuations"]] == [1, 2]
    assert sum(c["op"] == "check" for c in h.calls) == 2                                   # the pre-check ran on both saves (seed included)
    # optional local score, then submit naming version 2
    assert [c["op"] for c in h.calls if c["op"] in ("score", "continuation")] == ["continuation", "continuation", "score"] and r["resume"]["local_scores"][0]["version"] == 2
    assert r["end"] == "submitted" and r["valid"] and r["candidates"]["agent_named"] == 2
    assert all(t == [x["name"] for x in R.RESUME_TOOLS] for t in (x["tools"] for x in m.seen)) and "continuation_score" not in m.seen[0]["tools"]
    fb = s.v2_feedback
    assert [(f["version"], f["dispatched"], f["processed"]) for f in fb] == [(1, 2, 2), (2, 3, 3)]
    rec = json.loads((d / "resume_record.json").read_text())
    assert [e["version"] for e in rec["edits"]] == [1, 2] and rec["first_save_reservation"]["allowed"]
    assert [x["kind"] for x in s.versions[1]["scores"]] == ["continuation", "local"]
    cand = json.loads((d / "candidates.json").read_text())["versions"]                      # turn 75: scores listed by kind
    assert [(len(c["continuation_scores"]), len(c["local_scores"])) for c in cand] == [(1, 0), (1, 1)]
    assert all(x["kind"] == "continuation" for c in cand for x in c["continuation_scores"]) and all(x["kind"] == "local" for c in cand for x in c["local_scores"])


def test_edits_are_exact_unique_and_checked_like_whole_files(tmp_path, evidence):
    import m10_ho_resume as R
    import m10_ho_resume_panel as RP
    s, h = session(tmp_path, evidence, None)
    s.versions = [{"version": 1, "sha256": RP.V3_SHA}]
    (s.dir / "programs/v1.py").write_text(RP.V3.read_text())
    s.v2_feedback, s.v2_reservations, s._v2_ctx, s.cost = [], [], ("system", [{"role": "user", "content": "Begin."}], [], []), 0.0
    old = unique_line()
    cases = {"ambiguous": {"base": 1, "edits": [{"old": "\n", "new": "\n\n"}]}, "missing": {"base": 1, "edits": [{"old": "no such text anywhere", "new": "x"}]},
             "no base": {"base": 7, "edits": [{"old": old, "new": "x"}]}, "both": {"code": "x", "base": 1, "edits": [{"old": old, "new": "x"}]},
             "empty": {"base": 1, "edits": []}, "not text": {"base": 1, "edits": [{"old": old, "new": 3}]}}
    for name, a in cases.items():
        out, err = s._tool("save_program", a)
        assert err and out.startswith("Not saved (nothing charged)"), name
    assert "occurs" in s._tool("save_program", cases["ambiguous"])[0] and len(s.versions) == 1 and not any(c["op"] in ("continuation", "check") for c in h.calls)
    out, err = s._tool("save_program", {"base": 1, "edits": [{"old": old, "new": "import os\n" + old}]})        # static check of the resolved file
    assert err and out.startswith("Not saved") and "os" in out and len(s.versions) == 1
    out, err = s._tool("save_program", {"base": 1, "edits": [{"old": old, "new": old}]})                       # resolves to version 1 itself
    assert not err and "Identical to version 1" in out and len(s.versions) == 1
    out, err = s._tool("check_program", {"base": 1, "edits": [{"old": old, "new": old + "  # c"}], "case": "case_01"})
    sent = Path([c for c in h.calls if c["op"] == "check"][-1]["program"]).read_text()
    assert not err and sent == RP.V3.read_text().replace(old, old + "  # c") and len(s.versions) == 1
    (s.dir / "programs/v1.py").write_text(RP.V3.read_text() + "\n# changed on disk\n")                      # a saved version that changed is never a base
    out, err = s._tool("save_program", {"base": 1, "edits": [{"old": old, "new": old + " # z"}]})
    assert err and "not the saved one" in out and not any(c["op"] == "continuation" for c in h.calls)
    assert {"base", "edits", "code", "note"} == set(R.SAVE["input_schema"]["properties"]) and R.CHECK["input_schema"]["required"] == ["case"]


@needs_data
def test_the_first_agent_save_keeps_money_for_its_result_and_one_revision(tmp_path, evidence):
    import m10_ho_resume_panel as RP
    s, h = session(tmp_path, evidence, None)
    s.versions = [{"version": 1, "sha256": RP.V3_SHA}]
    (s.dir / "programs/v1.py").write_text(RP.V3.read_text())
    s.v2_feedback, s.v2_reservations, s._v2_ctx, s.cost = [{"id": 1, "version": 1, "generated": True, "processed": 2}], [], ("system", [{"role": "user", "content": "Begin."}], [], []), 0.0
    s._v2_new = []
    p = s.first_save_reserve()
    assert p["allowed"] and p["revision_request_tokens"] - p["first_request_tokens"] >= 24000
    s.cost = s.cfg["max_cost_usd"] - p["reserved_usd"] + 0.01                                   # one cold bound would still fit, not two
    out, err = s._tool("save_program", {"base": 1, "edits": [{"old": unique_line(), "new": "# x"}]})
    assert err and "nothing charged" in out and "one more revised version" in out and len(s.versions) == 1 and not any(c["op"] in ("continuation", "check") for c in h.calls)
    s.cost = 0.0
    assert not s._tool("save_program", {"base": 1, "edits": [{"old": unique_line(), "new": "# x"}]})[1] and len(s.versions) == 2
    n = len(s.v2_reservations)
    s.v2_feedback[-1]["processed"] = 3                                                          # version 2's result has been read
    s._tool("save_program", {"base": 2, "edits": [{"old": "# x", "new": "# y"}]})
    assert not any("first agent save" in x["tool"] for x in s.v2_reservations[n:])          # later saves: the existing one-request reservation only


def test_local_score_is_optional_limited_and_refusals_before_simulation_are_not_counted(tmp_path, evidence):
    import m10_ho
    import m10_ho_resume_panel as RP
    import scale001_m4a1_coder as A1
    h = Host(local_details=[f"{m10_ho.LOCAL_FULL}: the remaining 1.00 h are kept", "GPU allowance for acquisition scoring reached (5.0 of 5.13 h used); no further scores"])
    s, _ = session(tmp_path, evidence, None, h)
    s.versions = [{"version": 1, "sha256": RP.V3_SHA}]
    s.v2_feedback, s.v2_reservations, s._v2_ctx, s.cost = [], [], ("system", [{"role": "user", "content": "Begin."}], [], []), 0.0
    assert s._tool("local_score", {"version": 5})[0].startswith("Refused: no saved version 5")
    for _ in range(2):
        out, err = s._tool("local_score", {"version": 1})
        assert err and "(not counted)" in out
    assert s.locals == [] and not s.gpu_stopped                                                  # a refused local score never ends the session
    assert not s._tool("local_score", {"version": 1})[1] and not s._tool("local_score", {"version": 1})[1]
    assert "are used" in s._tool("local_score", {"version": 1})[0] and len(s.locals) == 2 and sum(c["op"] == "score" for c in h.calls) == 4
    assert [x["kind"] for x in s.versions[0]["scores"]] == ["local", "local"] and A1.STOPS


def test_a_continuation_refused_for_the_gpu_allowance_ends_the_session(tmp_path, evidence):
    m = Model(reply(("save_program", {"base": 1, "edits": [{"old": unique_line(), "new": "# x"}]})), reply(("submit", {"summary": "s"})))
    s, h = session(tmp_path, evidence, m, Host(cont_detail="GPU allowance for continuation scoring reached (4.2 of 5.13 h used, 1.03 h needed)"))
    r = s.autonomous()
    assert r["end"] == "GPU or disk allowance for acquisition scoring reached" and s.gpu_stopped and m.seen == [] and s.score_calls == 0


# ------------------------------------------------------------------ the agent's text
def test_text_resumes_without_findings_and_names_only_the_tools_it_offers():
    import m10_ho_resume as R
    t = re.sub(r"\s+", " ", R.prompt())
    for want in ("Its version 3, unchanged, is your version 1", "you do not have its conversation", "a fourth version it could not save", "Nobody has told you what goes wrong",
                 "Set A: 10 situations", "Set B: the other 5 local situations", "a pair counts only if both runs reached the trigger in the same state", "at most 4 in this session, version 1's included",
                 "local_score(version) is optional and never required: at most 2", "each old text must occur exactly once", "saved versions never change", "WORK IN STEPS",
                 "A local score (local_score, optional) runs your capability", "a reviewer decides which version goes on, from all of its scores", "one gained or lost situation can be its own variation"):
        assert want in t, want
    for gone in ("No program has been written", "TWO KINDS OF SCORE", "continuation_score", "SCORED AUTOMATICALLY on all acquisition items", "local scores only", "score_program"):
        assert gone not in t, gone
    low = t.lower()
    for word in ("lying", "fallen", "upright", "tilt", "push", "stand it", "transfer", "diagnos", "retract", "clearance", "contact", "release the block", "move away", "wrist camera moved"):
        assert not re.search(rf"\b{word}\b", low), word
    names = [x["name"] for x in R.RESUME_TOOLS]
    assert names == ["run_python", "save_program", "check_program", "local_score", "submit"]


# ------------------------------------------------------------------ panel, pair rule, feedback size
@needs_data
def test_panel_sets_follow_the_frozen_rule_and_leave_stage3_untouched():
    import m10_ho
    import m10_ho_resume as R
    import m10_ho_resume_panel as RP
    p = RP.panel_items()
    frozen = json.loads(m10_ho.CONT_ITEMS.read_text())["items"]
    assert p["items"][:10] == frozen and p["sets"]["A"] == [i["opaque"] for i in frozen]
    assert p["sets"]["B"] == ["case_01", "case_07", "case_08", "case_11", "case_15"]
    src = {i["opaque"]: i for i in json.loads(RP.SUPP_SRC.read_text())["items"]}
    assert p["items"][10:] == [src[k] for k in p["sets"]["B"]]
    local = {i["opaque"] for i in json.loads(m10_ho.LOCAL.read_text())["items"]}
    assert set(p["sets"]["A"]) | set(p["sets"]["B"]) == local and not set(p["sets"]["A"]) & set(p["sets"]["B"])
    assert all(3111 <= int(i["seed"]) <= 3119 for i in p["items"]) and not any(int(i["seed"]) in RP.TEST_SCENES for i in p["items"])
    assert [i["opaque"] for i in RP.baseline_items(p)] == ["case_01", "case_07", "case_11"]
    assert round(RP.worst_h(p["items"]), 3) == 1.031 and RP.baseline_caps()["gpu_h"] == 0.27 and R.GPU_H == 5.13
    assert R.CAPS["simulator_runs_cap"] == 6 and R.CFG["max_score_calls"] == R.CFG["max_saves"] == 4 and R.CFG["max_requests"] == 24 and R.CFG["max_cost_usd"] == 4.0


def test_pair_rule_totals_and_denominators():
    import m10_ho_resume_panel as RP
    sets = {"A": ["a1", "a2"], "B": ["b1", "b2", "b3"]}
    rec = {"a1": {"prefix_fidelity": {"ok": True}}, "a2": {"prefix_fidelity": {"ok": False}}, "b1": {}, "b2": {}, "b3": {}}
    base = {"b1": ["h0", "h1"], "b2": ["h0", "h1"], "b3": ["h0", "h1"]}
    cand = {"b1": ["h0", "h1"], "b2": ["h0", "hX"], "b3": ["h0", None]}
    comp = RP.comparable(sets, rec, base, cand)
    assert [comp[k]["comparable"] for k in ("a1", "a2", "b1", "b2", "b3")] == [True, False, True, False, False] and comp["b2"]["differ_at_steps"] == [1]
    assert not RP.pair_match(["h0"], ["h0", "h1"])["comparable"] and not RP.pair_match([], [])["comparable"]
    row = lambda o, b, p: {"outcome": o, "baseline": b, "paired": p, "steps_under_program": 9, "policy_steps_after_handback": 3, "grippers_open_at_handback": [True, False],  # noqa: E731
                                 "grippers_open_at_end": [True, True], "calls": {"observation": 0, "physical": 1, "partial": 0, "failed": 0, "endings": {"returned": 1}}}
    rows = {"a1": row("completed_after_handback", "not_completed", "gained"), "a2": row("not_completed_within_budget", "completed", "lost"),
            "b1": row("completed_by_policy", "completed", "kept"), "b2": row("completed_after_handback", "not_completed", "gained"), "b3": row("not_completed_within_budget", "not_completed", "not_gained")}
    fb, tot = RP.feedback(rows, sets, comp, "lab")
    assert tot["A"] == {"situations": 2, "comparable_pairs": 1, "kept": 0, "gained": 1, "lost": 0, "not_gained": 0, "completed_by_program": 0, "completed_after_handback": 1, "completed_by_policy": 0}
    assert tot["B"]["comparable_pairs"] == 1 and tot["B"]["kept"] == 1 and tot["B"]["gained"] == 0 and tot["B"]["completed_after_handback"] == 1
    assert fb["criteria"]["set_A"].startswith("1 of 2 pairs comparable: kept 0, gained 1") and fb["outcomes"]["evidence"] == "/evidence/continuation/lab/"
    assert "pair: not comparable (the two runs differed before the trigger)" in fb["outcomes"]["items"]["b2"] and fb["outcomes"]["items"]["a1"].startswith("A: completed_after_handback")
    trusted = {"records": rows, "paired": {k: r["paired"] for k, r in rows.items()}, "comparable": comp, "sets": sets}
    (res,) = RP.results([{"version": 2, "label": "lab", "trusted": trusted}])
    assert res["set_A"]["not_comparable"] == ["a2"] and res["set_B"]["not_comparable"] == ["b2", "b3"] and res["set_B"]["comparable_pairs"] == 1 and "not a causal" in res["claim_limit"]


@needs_data
def test_a_worst_case_panel_result_reaches_the_agent_whole(tmp_path, evidence):
    """autoscore's compact text stops at 5,000 characters; a 15-situation result with every field at its longest is ~6.1k. The
    session passes the result whole, within the 7,000 characters per score the post-score reservation already assumes."""
    import acquisition_autoscore as AS
    import acquisition_harness_v2 as AH
    import m10_ho_resume as R
    fb = R.panel_feedback_example()
    assert AS.FEEDBACK_CHARS < len(json.dumps(fb)) < R.FEEDBACK_CHARS == AH.RESULT_CHARS["score"] // 2 and len(fb["outcomes"]["items"]) == 15

    class Worst(Host):
        def __call__(self, op, **kw):
            return {"result": fb, "ran": True, "detail": ""} if op == "continuation" else super().__call__(op, **kw)
    m = Model(reply(("submit", {"summary": "s"})))
    s, h = session(tmp_path, evidence, m, Worst())
    s.autonomous()
    got = m.seen[0]["messages"][2]["content"][0]["content"]
    body = got[got.index("continuation scores used: 1/4):\n") + len("continuation scores used: 1/4):\n"):got.rindex("\n[status:")]
    assert json.loads(body) == fb


@needs_t70
def test_the_frozen_pair_rule_reproduces_turn_70s_check():
    import m10_ho_resume_panel as RP
    for k in RP.T70_BASELINE_B:
        a, b = RP.prefix_trace(RP.T70["run_sA"], k), RP.prefix_trace(RP.T70["run_sF"], k)
        assert RP.pair_match(a, b)["comparable"] and None not in a
    assert not RP.pair_match(RP.prefix_trace(RP.T70["run_sA"], "case_08"), RP.prefix_trace(RP.T70["run_sF"], "case_15"))["comparable"]
    detail = json.loads((DOCS / "v3cont/supplement_detail.json").read_text())["situations"]
    assert all(v["arms_identical_through_T"]["box_pose_and_robot_qpos_differ_at_steps"] == [] for v in detail.values())


# ------------------------------------------------------------------ the feasibility of continuation feedback plus a revision
def test_at_the_unchanged_cap_every_scenario_reads_at_least_two_scored_agent_versions():
    import m10_ho_resume as R
    rows = [R.simulate(n, m) for m in R.PROFILE["save_out"] for n in R.SCENARIOS]
    for r in rows:
        assert r["agent_versions_scored"] >= 2 and r["agent_results_read"] >= 2 and r["valid"] and r["spent_usd"] <= 4.0, r
    assert max(r["agent_results_read"] for r in rows) == 3
    low = R.simulate("long, 3k analysis replies", "edits", cap=3.0)
    assert low["agent_results_read"] < 2                                                         # a lower cap would not reliably allow it


# ------------------------------------------------------------------ the paid runner end to end (scripted transport, meter, reconciliation)
@needs_data
def test_the_runner_reconciles_the_accounts_without_the_synthetic_request(tmp_path, monkeypatch, evidence):
    import m10_compose3 as RUNNER
    import m10_ho_resume as R
    import m10_ho_resume_panel as RP
    monkeypatch.setattr(R, "OUT", tmp_path / "out")
    monkeypatch.setattr(R, "AUTH", tmp_path / "auth.json")
    monkeypatch.setattr(R, "manifest", lambda: {"pinned": "test"})
    monkeypatch.setattr(R, "feasibility", lambda: {"fits": True})
    monkeypatch.setattr(R, "ToolHost", Host)
    monkeypatch.setattr(RP, "AGENT", evidence)
    p = {"n": 0}
    log = tmp_path / "out" / R.RUN / "provider_log.jsonl"

    def transport(system, messages, tools, plan):
        p["n"] += 1
        step = [[("save_program", {"base": 1, "edits": [{"old": unique_line(), "new": "# r"}], "note": "n"})], [("submit", {"summary": "s", "version": 2})]][p["n"] - 1]
        w = int(plan["est_prompt_tokens"])
        u = {"input_tokens": 40, "output_tokens": 1500, "cache_read_input_tokens": 0, "cache_creation_input_tokens": w // 2,
             "cache_creation": {"ephemeral_1h_input_tokens": w // 2, "ephemeral_5m_input_tokens": 0}, "service_tier": "standard"}
        with open(log, "a") as f:
            f.write(json.dumps({"requested_model": "claude-opus-5-5", "model": "claude-opus-5-5", "usage": u, "max_tokens": plan["max_tokens"]}) + "\n")
        return NS(id=f"m{p['n']}", content=[NS(type="tool_use", id=f"t{p['n']}_{i}", name=n, input=a) for i, (n, a) in enumerate(step)], stop_reason="tool_use", usage=NS(model_dump=lambda: u, **u))
    with pytest.raises(SystemExit):
        RUNNER.run(transport, x=R)                                                              # no authorization: nothing runs
    assert p["n"] == 0 and not (tmp_path / "out").exists()
    R.AUTH.write_text(json.dumps({**R.CAPS, "stage": R.STAGE, "run": R.RUN, "promotion_eligible": False, "launch_manifest": {"pinned": "test"}, "authorized": True,
                                  "authorized_by": "user (test)", "prices_verified_on": "test"}))
    out = RUNNER.run(transport, x=R)
    s = out["sessions"]["resume1"]
    assert out["end"] == "complete" and s["end"] == "submitted" and s["valid"] and s["reconciliation"]["ok"], s
    assert out["api_meter_total"]["model_calls"] == p["n"] == 2 and s["reconciliation"]["harness_requests"] == 2
    d = tmp_path / "out" / R.RUN / "resume1"
    assert json.loads((d / "v2_record.json").read_text())["requests"][0]["response"]["charged_usd"] == 0 and (d / "programs/v2.edits.json").exists()


def test_the_six_hour_wall_limit_ends_the_session_cleanly_at_the_next_request(tmp_path, monkeypatch, evidence):
    """Turn 73: max_wall_s (6 h) is enforced by the inherited ag001_coder.Synthesis.over_budget before every model request; a score
    already running is not interrupted. Past the limit: no further request, the tool host is closed, every record and program kept."""
    import ag001_coder as C1
    import m10_compose3 as RUNNER
    import m10_ho_resume as R
    import m10_ho_resume_panel as RP
    assert R.CFG["max_wall_s"] == 6 * 3600 and R.manifest.__module__ == "m10_ho_resume"
    clock = {"offset": 0.0}
    real = C1.time.time
    monkeypatch.setattr(C1, "time", NS(time=lambda: real() + clock["offset"], perf_counter=C1.time.perf_counter, sleep=C1.time.sleep))
    monkeypatch.setattr(R, "OUT", tmp_path / "out")
    monkeypatch.setattr(R, "AUTH", tmp_path / "auth.json")
    monkeypatch.setattr(R, "manifest", lambda: {"pinned": "test"})
    monkeypatch.setattr(R, "feasibility", lambda: {"fits": True})
    hosts = []

    class ClosingHost(Host):
        closed = 0

        def __init__(self):
            super().__init__()
            hosts.append(self)

        def close(self):
            self.closed += 1

    monkeypatch.setattr(R, "ToolHost", ClosingHost)
    monkeypatch.setattr(RP, "AGENT", evidence)
    p = {"n": 0}
    log = tmp_path / "out" / R.RUN / "provider_log.jsonl"

    def transport(system, messages, tools, plan):
        p["n"] += 1
        clock["offset"] += R.CFG["max_wall_s"] + 1                           # this request and the score it starts outlast the limit
        w = int(plan["est_prompt_tokens"])
        u = {"input_tokens": 40, "output_tokens": 1500, "cache_read_input_tokens": 0, "cache_creation_input_tokens": w // 2,
             "cache_creation": {"ephemeral_1h_input_tokens": w // 2, "ephemeral_5m_input_tokens": 0}, "service_tier": "standard"}
        with open(log, "a") as f:
            f.write(json.dumps({"requested_model": "claude-opus-5-5", "model": "claude-opus-5-5", "usage": u, "max_tokens": plan["max_tokens"]}) + "\n")
        a = {"base": 1, "edits": [{"old": unique_line(), "new": "# r"}], "note": "n"}
        return NS(id="m1", content=[NS(type="tool_use", id="t1", name="save_program", input=a)], stop_reason="tool_use", usage=NS(model_dump=lambda: u, **u))
    R.AUTH.write_text(json.dumps({**R.CAPS, "stage": R.STAGE, "run": R.RUN, "promotion_eligible": False, "launch_manifest": {"pinned": "test"}, "authorized": True,
                                  "authorized_by": "user (test)", "prices_verified_on": "test"}))
    out = RUNNER.run(transport, x=R)
    s = out["sessions"]["resume1"]
    assert p["n"] == 1 and s["end"] == "wall-time limit" and s["valid"] and s["reconciliation"]["ok"], s
    assert out["end"] == "complete" and len(hosts) == 1 and hosts[0].closed >= 1           # _close, and again in m10_e2e.StackSession.autonomous's finally
    import subprocess
    import scale001_m3_coder as M3
    real = M3.ToolHost.__new__(M3.ToolHost)                                                # the real close, twice, on a real child process
    real.p = subprocess.Popen(["cat"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    real.close()
    real.close()
    assert real.p.returncode == 0
    assert [c["op"] for c in hosts[0].calls if c["op"] == "continuation"] == ["continuation", "continuation"]   # v2's score ran to its end
    d = tmp_path / "out" / R.RUN / "resume1"
    assert (d / "programs/v1.py").read_bytes() == RP.V3.read_bytes() and (d / "programs/v2.py").exists() and (d / "programs/v2.edits.json").exists()
    for f in ("synthesis.json", "v2_record.json", "resume_record.json", "session_record.json"):
        assert (d / f).exists(), f
    rec = json.loads((d / "session_record.json").read_text())
    assert rec["end"] == "wall-time limit" and [c["version"] for c in rec["resume"]["continuation_scores"]] == [1, 2]
    assert (tmp_path / "out" / R.RUN / "run_record.json").exists()


def test_the_inherited_selection_rule_never_selects_from_continuation_scores(tmp_path):
    """Turn 75 regression (Resume1: continuation scores were listed as local and selection.json was null): the inherited
    rule (scale001_m4a1_coder.select) uses eligible local scores with selection_D only; continuation entries never count."""
    import scale001_m4a1_coder as A1
    (tmp_path / "programs").mkdir()
    lin = []
    for v in (1, 2, 3):
        b = f"# v{v}\n".encode()
        (tmp_path / "programs" / f"v{v}.py").write_bytes(b)
        lin.append({"version": v, "sha256": _sha(b), "scores": [{"score_call": v, "selection_D": None, "eligible": None, "kind": "continuation"}]})
    syn = {"end": "submitted", "lineage": lin, "autoscore": {"pool": {"selectable": [{"version": v, "in_session_score": True} for v in (1, 2, 3)], "excluded": []}}}
    (tmp_path / "synthesis.json").write_text(json.dumps(syn))
    assert A1.select(tmp_path)["selected"] is None                                           # continuation scores only, as in Resume1
    lin[2]["scores"].append({"kind": "local", "local_score": 1, "selection_D": 0.4, "eligible": True})
    lin[0]["scores"][0].update(selection_D=0.1)                                               # a continuation entry with a value still does not count
    (tmp_path / "synthesis.json").write_text(json.dumps(syn))
    out = A1.select(tmp_path)
    assert out["selected"]["version"] == 3 and [c["version"] for c in out["candidates"]] == [3]


# ------------------------------------------------------------------ historical integrity
def test_frozen_components_are_unchanged():
    import m10_ho_resume as R
    import m10_ho_resume_panel as RP
    sha = lambda p: _sha((ROOT / p).read_bytes())  # noqa: E731
    assert sha("acquisition_harness_v2.py") == "5073d15c8defcc8288511366f1eb3888bf2a809c226bc46fff5d1c4840073f5d"
    pinned = json.loads((DOCS / "stage2_acquire2/launch_manifest.json").read_text())["modules_sha256"]
    assert all(sha(m) == h for m, h in pinned.items()), [m for m, h in pinned.items() if sha(m) != h]           # every module acquire2 ran with
    assert _sha(RP.V3.read_bytes()) == RP.V3_SHA and R.v3_text() == RP.V3.read_text()
    v = json.loads((DOCS / "authorizations/v3cont_authorization.json").read_text())["manifest"]
    assert _sha((DOCS / "stage1c/records_A.json").read_bytes()) == v["baseline_A_sha256"] and _sha(RP.FROZEN_ITEMS.read_bytes()) == v["frozen_items_sha256"]
    assert all(_sha((RP.FROZEN_PREFIX / f).read_bytes()) == h for f, h in v["frozen_prefix_sha256"].items())


# ------------------------------------------------------------------ policy environment: build, tool host op, sandbox visibility
BUILD = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import m10_ho_resume_panel as RP
t = Path(sys.argv[2])
out = RP.build(t / "panel", t / "agent")
clean = RP.check(t / "panel", t / "agent")
r = t / "agent/resume"
(r / "planted.json").write_text(json.dumps({"x": {"objects": 1}, "y": 3113, "z": "the block is upright"}))
(r / "planted.npz").write_text("x")
(r / "seed.txt").write_text("scene 3116 here")
print(json.dumps({"out": out, "clean": clean, "planted": RP.check(t / "panel", t / "agent"), "index": json.loads((r / "index.json").read_text())["files"],
                  "notes": json.loads((r / "notes.json").read_text()), "result70": json.loads((r / "continuation_turn70/result.json").read_text())["criteria"],
                  "bytes": sum(p.stat().st_size for p in r.rglob("*") if p.is_file())}, default=str))
'''


@needs_policy
@needs_data
@needs_t70
def test_build_preserves_stage2_evidence_and_isolates_the_resume_folder(tmp_path):
    o = policy(BUILD, tmp_path)
    assert o["clean"] == [] and o["out"]["agent"]["versions"] == 3 and o["out"]["agent"]["notes"] == 4
    assert o["out"]["baseline_launch"] == ["case_01", "case_07", "case_11"]
    assert {"resume/planted.json: key 'objects'", "resume/planted.json: value 3113", "resume/planted.json: word 'upright'", "resume/planted.npz: file type",
            "resume/seed.txt: a scene number as text"} <= set(o["planted"])
    n = o["notes"]["notes"]
    assert [x["version"] for x in n] == [1, 2, 3, None] and not n[3]["saved"] and all(x["note"] for x in n)
    assert o["result70"]["set_A"].startswith("10 of 10 pairs comparable: kept 4, gained 0, lost 0, not gained 6") and o["result70"]["set_B"].startswith("2 of 2 pairs comparable: kept 0, gained 0, lost 0, not gained 2")
    assert {"programs/v3.py", "provenance.json", "panel.json", "local_scores/v1.txt", "continuation_turn70/B/case_15/steps.jsonl", "continuation_turn70/A/index.json"} <= set(o["index"])
    assert not any("privileged" in f or f.endswith(".npz") for f in o["index"]) and o["bytes"] < 15e6
    per_case = [f.split("/", 3)[3] for f in o["index"] if f.startswith("continuation_turn70/") and f.count("/") >= 3]
    assert per_case and all(x.startswith(("frames/", "frames_native/")) or x in ("steps.jsonl", "calls.jsonl", "outcome.json") for x in per_case)


HOSTOP = r'''
import json, sys, shutil
from pathlib import Path
sys.path.insert(0, sys.argv[1])
tmp = Path(sys.argv[2])
import m10_ho_resume_toolhost as T
import m10_ho_resume_panel as RP
import m10_ho_cont as C
import scale001_m4r1_driver as DRV
import scale001_m4_simguard as SG
HT = T.HT
used = [0.0]
DRV.OUT, DRV.gpu_used_s = str(tmp / "out"), lambda: used[0]
SG.busy, HT.TH4._disk_refusal = (lambda: None), (lambda: None)
scored = []
HT.TH4.score = lambda program, label: scored.append(label) or {"result": {"criteria": {}}, "detail": ""}
p = T.panel()
its, sets = p["items"], p["sets"]
def box(k, step):
    return [0.1, 0.2, 0.84, 1.0, 0.0, 0.0, 0.0] if not (k == "case_11" and step == 5) else [0.1, 0.2, 0.9, 1.0, 0.0, 0.0, 0.0]
def launch(label, plan, ledger, cap_s, kind):
    assert kind == "continuation_score" and all(x["arm"] == "F" and x["capability"] == "/x/v1.py" and x["budget_after_trigger"] == 600 for x in plan)
    assert [x["situation"] for x in plan] == sets["A"] + sets["B"] and [x["replay"]["until"] for x in plan] == [len(i["prefix"]) for i in its]
    d = Path(DRV.OUT) / label
    (d / "record").mkdir(parents=True); (d / "privileged").mkdir()
    eps = []
    for n, i in enumerate(its):
        k, T_, seed = i["opaque"], len(i["prefix"]), int(i["seed"])
        eps.append({"episode": n, "seed": seed, "plan": {"situation": k, "replay": {"until": T_}, "env_seed": seed}, "trigger_candidates": [{"oracle": {"status": "violated"}}],
                    "capability": {"invocations": [{"invocation": 1, "start_step": T_, "end_step": T_ + 9, "end": "completed", "kind": "physical", "steps": 9, "detail": "own text", "wall_s": 1.0,
                                                    "decisions": [{"step": T_, "status": "continue", "evidence": "own", "n_actions": 9, "compute_s": 0.1}]}]}})
        ed = d / "record" / f"ep{n:02d}_seed{seed}"
        for sub in ("frames", "frames_native"):
            (ed / sub).mkdir(parents=True)
            for s in (0, T_ - 1, T_, T_ + 9):
                (ed / sub / f"s{s:04d}_{'grip_' if sub == 'frames_native' else ''}head_camera.jpg").write_bytes(b"jpg")
        (ed / "frames" / "s0000_initial_head_camera.jpg").write_bytes(b"jpg")
        with open(ed / "steps.jsonl", "w") as f:
            for s in range(T_ + 12):
                f.write(json.dumps({"step": s, "source": "replay" if s <= T_ else "capability", "action": [0.0] * 14, "state": [0.0] * 14, "reward": 1.0, "is_success": False, "terminated": False}) + "\n")
        with open(d / "privileged" / f"priv_handover_block_seed{seed}_ep{n:02d}.jsonl", "w") as f:
            f.write(json.dumps({"kind": "header"}) + "\n")
            for s in range(T_ + 1):
                f.write(json.dumps({"step": s, "objects": {"box": box(k, s)}, "robot_qpos_measured": {"left": [0.0] * 38}}) + "\n")
    with open(d / "record/episodes.jsonl", "w") as f:
        f.write("\n".join(json.dumps(e) for e in eps) + "\n")
    with open(d / "record/calling.jsonl", "w") as f:
        for e in eps:
            T_ = e["plan"]["replay"]["until"]
            f.write(json.dumps({"episode": e["episode"], "seed": e["seed"], "kind": "call_end", "step": T_ + 9, "end": "completed", "call_kind": "physical", "executed_steps": 9, "state": [0.0] * 14}) + "\n")
            f.write(json.dumps({"episode": e["episode"], "seed": e["seed"], "kind": "external_initiation", "step": T_ - 50, "release_step": T_ - 100}) + "\n")
    return 100.0, 0, {"container_removed": True}
def outcomes(d, items):
    return {i["opaque"]: {"situation": i["opaque"], "kind": i["item_kind"], "success": i["item_kind"] == "completed", "outcome": "completed_by_policy" if i["item_kind"] == "completed" else "not_completed_within_budget",
            "calls": {"observation": 0, "physical": 1, "partial": 0, "failed": 0}, "call_endings": {"returned": 1}, "steps_under_program": 9, "policy_steps_after_handback": 591, "grippers_open_at_handback": [True, False],
            "grippers_open_at_end": [True, True], "frames": [], "immediate": {"tilt_deg": 3.0}, "final": {"z_m": 0.8}, "prefix_fidelity": {"ok": i["opaque"] != "case_05"}, "executed": [[0.0] * 14]} for i in items}
C.launch, C.outcomes = launch, outcomes
out = {"worst_h": HT.cont_worst_h(), "cap": HT.CAP_H, "first": T.continuation({"program": "/x/v1.py", "label": "c1"})}
out["trusted"] = json.loads((tmp / "out/c1/continuation_trusted.json").read_text())
ev = HT.TH4.TH.EVIDENCE / "continuation/c1"
out["files"] = sorted(str(x.relative_to(ev)) for x in ev.rglob("*") if x.is_file())
out["steps"] = [json.loads(x) for x in open(ev / "case_04/steps.jsonl")][:2]
out["calls"] = [json.loads(x) for x in open(ev / "case_04/calls.jsonl")]
out["leaks"] = RP.leak_refusals(ev, {int(i["seed"]) for i in its})
used[0] = (HT.CAP_H - HT.LOCAL_WORST_H - 3 * HT.cont_worst_h()) * 3600 + 60          # a local score would eat the room of the three continuations not yet made
out["local_refused"] = HT.local_score({"program": "/x/v2.py", "label": "s1"})
used[0] = 0.0
out["local_ok"] = HT.local_score({"program": "/x/v2.py", "label": "s2"})
orig = RP.export
RP.export = lambda d, sets, dest, rows=None, lines=None: (Path(dest).mkdir(parents=True, exist_ok=True), (Path(dest) / "bad.json").write_text('{"objects": 1}'), 1)[-1]
out["leaky"] = T.continuation({"program": "/x/v1.py", "label": "c2"})
out["leaky_dir"] = (HT.TH4.TH.EVIDENCE / "continuation/c2").exists()
RP.export = orig
used[0] = (HT.CAP_H - HT.cont_worst_h()) * 3600 + 60
out["gpu_refused"] = T.continuation({"program": "/x/v1.py", "label": "c3"})
used[0] = 0.0
out["third"] = T.continuation({"program": "/x/v1.py", "label": "c4"})
out["fourth"] = T.continuation({"program": "/x/v1.py", "label": "c5"})
out["fifth"] = T.continuation({"program": "/x/v1.py", "label": "c6"})
out["scored"] = scored
HT.TH4.TH.OUT.write(json.dumps(out, default=str) + "\n")
'''


@needs_policy
@needs_data
def test_tool_host_scores_the_panel_pairs_by_set_and_exports_only_robot_observable_files(tmp_path):
    import m10_ho
    import m10_ho_resume as R
    import m10_ho_resume_panel as RP
    p = RP.panel_items()
    (tmp_path / "items.json").write_text(json.dumps(p))
    (tmp_path / "baseline.json").write_text(json.dumps({i["opaque"]: {"success": i["item_kind"] == "completed"} for i in p["items"]}))
    (tmp_path / "traces.json").write_text(json.dumps({i["opaque"]: [hashlib.sha256(json.dumps([[0.1, 0.2, 0.84, 1.0, 0.0, 0.0, 0.0], [0.0] * 38], separators=(",", ":")).encode()).hexdigest()[:20]] * (len(i["prefix"]) + 1)
                                                      for i in p["items"] if i["opaque"] in p["sets"]["B"]}))
    (tmp_path / "agent").mkdir()
    env = {"M4_ACQ_GPU_CAP_H": str(R.GPU_H), "M10_E2E_GPU_LEDGER": str(tmp_path / "ledger.jsonl"), "M4_ACQ_ITEMS": str(m10_ho.LOCAL), "M4_ACQ_EVIDENCE": str(tmp_path / "agent"),
           "M10_HO_CONT_ITEMS": str(tmp_path / "items.json"), "M10_HO_CONT_PREFIX": str(tmp_path / "prefix"), "M10_HO_CONT_BASELINE": str(tmp_path / "baseline.json"),
           "M10_HO_RES_TRACES": str(tmp_path / "traces.json")}
    o = policy(HOSTOP, tmp_path, env=env)
    f = o["first"]
    assert f["ran"] and round(o["worst_h"], 3) == 1.031 and o["cap"] == R.GPU_H
    c = f["result"]["criteria"]
    assert c["set_A"].startswith("9 of 10 pairs comparable") and c["set_B"].startswith("4 of 5 pairs comparable")        # case_05: prefix not faithful; case_11: replay differed at step 5
    items = f["result"]["outcomes"]["items"]
    assert "not comparable" in items["case_05"] and "not comparable" in items["case_11"] and items["case_08"].startswith("B: ") and items["case_02"].startswith("A: ")
    t = o["trusted"]
    assert t["comparable"]["case_11"]["differ_at_steps"] == [5] and not t["comparable"]["case_05"]["comparable"] and t["export"]["kept"] and t["pair_rule"] == RP.PAIR_RULE
    assert t["totals"]["A"]["comparable_pairs"] == 9 and t["totals"]["B"]["comparable_pairs"] == 4 and "executed" not in json.dumps(t["records"])
    text = json.dumps(f["result"])
    for leak in ("tilt", "z_m", "immediate", "prefix_fidelity", "executed", "objects", "box", "seed", "oracle"):
        assert leak not in text, leak
    assert o["leaks"] == [] and "index.json" in o["files"] and "case_04/outcome.json" in o["files"]
    assert not any("s0000" in x for x in o["files"]) and not any(re.search(r"case_04/frames(_native)?/s0259", x) for x in o["files"]) and any("case_04/frames/s0260" in x for x in o["files"])   # case_04: T = 260
    assert all(set(s) == {"step", "source", "action", "state"} and s["step"] > 260 for s in o["steps"])
    assert {x["log"] for x in o["calls"]} == {"runtime", "your_program"} and not any("seed" in x for x in o["calls"]) and all(x.get("step", 260) >= 260 for x in o["calls"] if x["log"] == "runtime")
    assert "kept for the" in o["local_refused"]["detail"] and o["local_ok"]["result"] is not None and o["scored"] == ["s2"]
    assert o["leaky"]["ran"] and not o["leaky_dir"] and o["leaky"]["result"]["outcomes"]["evidence"].startswith("not available")              # fail closed
    assert not o["gpu_refused"]["ran"] and "GPU allowance" in o["gpu_refused"]["detail"]
    assert o["third"]["ran"] and o["fourth"]["ran"] and not o["fifth"]["ran"] and "4 continuation scores" in o["fifth"]["detail"]


LINE = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import m10_ho_toolhost as HT, m10_ho_resume_panel as RP
rows = [{"outcome": "completed_after_handback", "baseline": "not_completed", "paired": "gained", "steps_under_program": 190, "policy_steps_after_handback": 410,
         "grippers_open_at_handback": [True, False], "grippers_open_at_end": [True, True], "calls": {"observation": 1, "physical": 1, "partial": 0, "failed": 0, "endings": {"returned": 1}}},
        {"outcome": "not_completed_within_budget", "baseline": "completed", "paired": "lost", "steps_under_program": 0, "policy_steps_after_handback": None,
         "grippers_open_at_handback": None, "grippers_open_at_end": [False, False], "calls": {"observation": 2, "physical": 0, "partial": 0, "failed": 0}}]
HT.TH4.TH.OUT.write(json.dumps({"same": [HT.line(r) == RP.line(r) for r in rows], "nc": RP.line(rows[0], False)}) + "\n")                # the tool host sends prints to stderr
'''


@needs_policy
def test_agent_lines_are_the_stage2_lines(tmp_path):
    o = policy(LINE, env={"M10_E2E_GPU_LEDGER": str(tmp_path / "l.jsonl"), "M4_ACQ_ITEMS": "/nonexistent", "M4_ACQ_EVIDENCE": str(tmp_path)})
    assert o["same"] == [True, True] and "pair: not comparable" in o["nc"]


VISIBLE = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import scale001_m4r1_toolhost as TH4
ev = Path(sys.argv[2])
rp = TH4.OPS["run_python"]
run = lambda code: (rp({"code": code}).get("text") or "").strip()
before = run("import json\nprint(json.load(open('/evidence/case_01/r.json')))")
d = ev / "continuation/ho_res_score1_v1"
(d / "case_01").mkdir(parents=True)
(d / "case_01/outcome.json").write_text('{"x": 2}')
(d / "index.json").write_text('{"files": ["case_01/outcome.json"]}')
after = run("import json\nidx = json.load(open('/evidence/continuation/ho_res_score1_v1/index.json'))\nprint([json.load(open('/evidence/continuation/ho_res_score1_v1/' + f)) for f in idx['files']])")
probes = {p: run(f"try:\n    open({p!r}).read(1)\n    print('READABLE')\nexcept Exception as e:\n    print(type(e).__name__)") for p in sys.argv[3:]}
write = run("try:\n    open('/evidence/w.txt', 'w').write('x')\n    print('WROTE')\nexcept Exception as e:\n    print(type(e).__name__)")
TH4.TH.OUT.write(json.dumps({"before": before, "after": after, "probes": probes, "write": write}) + "\n")
'''


@needs_policy
def test_evidence_added_mid_session_is_visible_and_nothing_trusted_is(tmp_path):
    ev = tmp_path / "ev"
    (ev / "case_01").mkdir(parents=True)
    (ev / "case_01/r.json").write_text('{"a": 1}')
    (tmp_path / "trusted.json").write_text('{"secret": 1}')
    probes = [str(tmp_path / "trusted.json"), str(OUT / "m4r1/ho_v3c_sF/record/episodes.jsonl"), str(ROOT / "m10_ho_resume.py"), str(Path.home() / ".cache")]
    o = policy(VISIBLE, ev, *probes, env={"M4_ACQ_EVIDENCE": str(ev), "M4_ACQ_ITEMS": "/nonexistent"})
    assert o["before"] == "{'a': 1}" and o["after"] == "[{'x': 2}]"                            # no restart: the folder is a live read-only bind
    assert all(v != "READABLE" for v in o["probes"].values()) and o["write"] != "WROTE" and not (ev / "w.txt").exists()
