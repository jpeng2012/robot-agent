"""m10c1_comp2 (user turn 35): submission gate and feedback tracking, paired branches, isolation, budget, paired scorer. CPU only, mocked provider."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import m10_comp as K
import m10_comp2 as P2
import m10_comp2_score as PS
import m10_comp_tools as T
import m8_meter as MT
import test_scale001_m10_comp as B

ask, usage, Model, GOOD = B.ask, B.usage, B.Model, B.GOOD
RUNC = lambda v: ask("run_component", version=v, test_code="1")
WR = lambda base, x="0.7": ask("write_component", base=base, edits=[{"old": "'sigma_deg': ", "new": f"'sigma_deg': {x} + "}])
SUB = lambda v: ask("submit_component", version=v)


def worker(d, cells, wall):
    return [{"stdout": T.SENT + json.dumps({"text": "ran", "error": None, "images": [], "outputs": [{"item": "r01/a", "out": {"axis": [0, 0, 1], "sigma_deg": 1}}],
                                            "results": [{"check": "perturb", "difference": {"n": 1, "median": k / 10, "max": k / 10}} for k in range(28)]}), "error": None} for _ in cells]


def branch(tmp_path, kind, *turns, w=worker, model=None):
    m = model or Model(*turns, use=usage(3000, 500))
    b = P2.Branch(tmp_path / kind, m, kind, GOOD, B.tools(w))
    return b.run(), m


def results(m, i):
    return [(x["content"][0]["text"], x.get("is_error", False)) for x in m.seen[i][-1]["content"] if x["type"] == "tool_result"]


# ------------------------------------------------------------------ A. protocol correction
@pytest.mark.parametrize("kind", ["E", "V"])
def test_the_session_3_reply_is_rejected_with_a_reason(tmp_path, kind):
    """write + verification + submit of the new version in one reply (m10c1_comp1 session 3, request 5)."""
    r, m = branch(tmp_path, kind, [WR("w1"), RUNC("w2"), SUB("w2")], [SUB("w2")])
    res = results(m, 1)
    assert [e for _, e in res] == [False, False, True] and res[2][0] == "Refused: the report on w2 was produced in this same reply and has not reached you yet. Read it, then submit in a later reply."
    assert r["submitted"] and r["final"] == "w2" and r["valid"] and len(r["requests"]) == 2
    assert [(f["tool"], f["version"], f["generated"], f["appended"], f["dispatched"], f["received"]) for f in r["feedback"]] == [("report", "w1", 0, 1, 1, 1), ("report", "w2", 1, 2, 2, 2), ("run_component", "w2", 1, 2, 2, 2)]


@pytest.mark.parametrize("calls", [[SUB("w1"), RUNC("w1")], [RUNC("w1"), SUB("w1")], [SUB("w1"), WR("w1")], [WR("w1"), SUB("w1")]])
def test_no_submission_beside_pending_results_in_any_order(tmp_path, calls):
    r, m = branch(tmp_path, "V", calls, [SUB("w1")])
    k = [c[0] for c in calls].index("submit_component")
    assert results(m, 1)[k] == ("Refused: this reply also requests results that have not reached you yet. Read them, then submit in a later reply.", True) and r["submitted"]


@pytest.mark.parametrize("kind", ["E", "V"])
def test_one_revision_per_reply_and_four_in_all(tmp_path, kind):
    r, m = branch(tmp_path, kind, [WR("w1"), WR("w2")], *[[WR(f"w{k}")] for k in (2, 3, 4, 5)], [SUB("w5")])
    assert results(m, 1)[1] == ("Refused: one revision per reply; the report on w2 has not reached you yet.", True)
    assert "all 4 revisions" in results(m, 5)[0][0] and r["final"] == "w5" and r["account"]["revisions"] == 4 and r["account"]["reports_received"] == 5


@pytest.mark.parametrize("fault, dispatched", [(RuntimeError(), 2), (MT.Refused("cap"), None)])
def test_generated_feedback_is_not_received_when_the_follow_up_fails(tmp_path, fault, dispatched):
    """m10c1_comp1 counted feedback as delivered before the request was accepted."""
    r, _ = branch(tmp_path, "V", [WR("w1")], fault)
    f = r["feedback"][1]
    assert (f["version"], f["generated"], f["appended"], f["dispatched"], f["received"]) == ("w2", 1, 2, dispatched, None)
    assert r["final"] == "w1" and not r["submitted"] and r["account"]["reports_generated"] == 2 and r["account"]["reports_received"] == 1


def test_a_branch_whose_first_request_fails_is_invalid(tmp_path):
    r, _ = branch(tmp_path, "V", RuntimeError())
    assert not r["valid"] and r["final"] is None and r["account"]["requests_accepted"] == 0 and r["account"]["reports_received"] == 0


def test_feedback_never_dispatched_at_the_budget_stop(tmp_path):
    b = P2.Branch(tmp_path / "x", Model([WR("w1")], use=usage(3000, 4000)), "V", GOOD, B.tools(worker))
    b.cap_usd = 0.16
    r = b.run()
    assert r["end"].startswith("budget") and r["budget_bound"] and r["feedback"][1]["dispatched"] is None and r["final"] == "w1"


def test_without_submission_the_last_version_whose_report_was_received_is_taken(tmp_path):
    r, m = branch(tmp_path, "V", [WR("w1")], [RUNC("w2")], *[[RUNC("w2")]] * 4, [WR("w2")], [WR("w3")])
    assert r["end"] == "request ceiling" and r["final"] == "w3" and r["valid"] and not r["submitted"] and len(m.seen) == 8
    assert "LAST" in m.seen[7][-1]["content"][-1]["text"] and "LAST" not in m.seen[6][-1]["content"][-1]["text"] and len(r["versions"]) == 3


def test_the_last_reply_accepts_only_a_submission(tmp_path):
    r, _ = branch(tmp_path, "E", *[[RUNC("w1")]] * 7, [WR("w1"), RUNC("w1"), SUB("w1")])
    assert r["submitted"] and r["final"] == "w1" and len(r["versions"]) == 1
    assert [x["error"] for x in map(json.loads, (tmp_path / "E/journal.jsonl").read_text().splitlines()) if x["kind"] == "tool"][-3:] == [True, True, False]


def test_a_cut_call_is_not_run(tmp_path):
    m = Model([WR("w1")], [], use=usage(3000, 500), stop="max_tokens")
    m.turns += [[]] * 6
    r, _ = branch(tmp_path, "V", model=m)
    assert len(r["versions"]) == 1 and r["final"] == "w1"


def test_the_historical_run_and_its_runner_are_untouched():
    d = json.loads((K.DOCS / "launch_manifest.json").read_text())
    d = d.get("manifest", d)
    for f in ("m10_comp.py", "m10_comp_score.py", "m10_comp_tools.py"):
        assert d["modules_sha256"][f] == K.fsha(ROOT / f)
    s = json.loads((K.DOCS / "run/score.json").read_text())
    assert s["decision"]["retain"] is False and [x["valid"] for x in s["decision"]["sessions"]] == [True, True, False]


# ------------------------------------------------------------------ C. the pair
def test_the_branches_differ_only_in_the_structured_report(tmp_path):
    seen = {k: branch(tmp_path, k, [RUNC("w1")], [WR("w1")], [SUB("w2")])[1].seen for k in "EV"}
    for e, v in zip(seen["E"], seen["V"]):
        assert "Structured verification" not in json.dumps(e) and "Structured verification" in json.dumps(v)
    strip = lambda x: "".join(p.split("\n\nStructured verification")[0] for p in [x["content"][0]["text"]])
    assert seen["V"][0][0]["content"][-1]["text"].split("\n\nStructured verification")[0] == seen["E"][0][0]["content"][-1]["text"]
    assert strip(seen["V"][2][-1]["content"][0]) == strip(seen["E"][2][-1]["content"][0]) and seen["V"][1][-1] == seen["E"][1][-1]
    assert {t["name"] for t in P2.TOOLS} == {"run_component", "write_component", "submit_component"}


def test_prompts_give_away_nothing():
    text = (P2.COMMON_SYSTEM + P2.SYSTEM + json.dumps(P2.TOOLS) + K.TASK + P2.branch_message("x", "y")[-1]["text"]).lower()
    assert not [w for w in ("silhouette", "segment", "sub-pixel", "subpixel", "centroid", "arm c", "oracle", "withheld", "branch", "paired", "comparison", "simulator truth", "colour", "color", "copper", "comp1") if w in text]


@B.sandbox
def test_the_reports_on_real_frames():
    t = B.tools()
    for src in (GOOD, "def component(:\n", "def component(obs):\n    return {'axis': None}\n", "def component(obs):\n    return {'axis': ['x', 1, 2]}\n"):
        t.write(src)
    e = P2.execution_report(t, "w1")
    assert e.count("axis [") == 28 and "r14/c" in e and P2.report(t, "V", "w1").startswith(P2.report(t, "E", "w1")) and P2.execution_report(t, "w3").count("abstained") == 28 and P2.execution_report(t, "w4").count("failed") == 28
    v = P2.verification_report(t, "w1")
    assert v.count("median 0.00 degrees; WORST CASE 0.00 degrees") == 2 and "14 of 14" in v and "cannot show accuracy" in v
    assert "not measurable" in P2.verification_report(t, "w2") and "not measurable" in P2.verification_report(t, "w3") and "SyntaxError" in P2.execution_report(t, "w2")


def test_median_and_worst_case_are_reported_apart_with_the_worst_record():
    v = P2.verification_report(type("X", (), {"worker": staticmethod(worker), "dir": "", "helpers": "", "items": {}, "source": lambda s, v: ""})(), "w1")
    assert "median 0.65 degrees; WORST CASE 1.30 degrees; largest: r14 1.30, r13 1.20" in v and "median 2.05 degrees; WORST CASE 2.70 degrees; largest: r14 2.70" in v


@pytest.mark.parametrize("bad", ["", "x", T.SENT + "[]", T.SENT + '{"outputs": 5, "results": 7}', T.SENT + '{"outputs": [3, null, {"out": {"axis": [1, null, "x"]}}], "results": [1, 2]}'])
def test_untrusted_report_content_never_raises(bad):
    t = type("X", (), {"worker": staticmethod(lambda *a: [{"stdout": bad, "error": None}]), "dir": "", "helpers": "", "items": {}, "source": lambda s, v: ""})()
    assert "not measurable" in P2.report(t, "V", "w1")


@pytest.fixture
def launch(monkeypatch, tmp_path):
    monkeypatch.setattr(P2, "AUTH", tmp_path / "auth.json")
    monkeypatch.setattr(P2, "OUT", tmp_path / "runs")
    a = {**P2.CAPS, "stage": P2.STAGE, "run": P2.RUN, "promotion_eligible": False, "launch_manifest": P2.manifest(), "authorized": True, "authorized_by": "user (test)", "prices_verified_on": "test"}
    return a, (lambda rec: P2.AUTH.write_text(json.dumps(rec)))


@B.needs_data
def test_three_pairs_through_the_real_transport_are_isolated(launch, monkeypatch):
    import m10_strict_provider as SP
    a, put = launch
    put(a)
    common = lambda k: [("tool", *ask("write_component", code=GOOD + f"# common{k}\n"))]
    edit = lambda tag: ask("write_component", base="w1", edits=[{"old": "0.5", "new": f"0.6  # {tag}"}])
    br = lambda b, k: [[("thinking", "x"), ("tool", *RUNC("w1"))], [("tool", *edit(f"MARK{b}{k}")), ("tool", *RUNC("w2"))], [("tool", *SUB("w2"))]]
    script = [t for k, o in enumerate(P2.ORDER) for t in ([common(k)] + br(o[0], k) + br(o[1], k))]

    class Server(SP.StrictServer):
        def handle(self, request):
            if len(json.loads(request.content)["messages"]) == 1:
                self.accepted, self.responses = [], []
            return super().handle(request)
    sv = Server(script, usage={"input_tokens": 0, "output_tokens": 500, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 4000, "cache_creation": {"ephemeral_5m_input_tokens": 4000, "ephemeral_1h_input_tokens": 0}})
    SP.install(monkeypatch, sv)
    monkeypatch.setattr(SP, "EXPECTED_MAX_TOKENS", 5000, raising=False)
    r = P2.run()
    assert not sv.rejected and r["end"] == "complete" and r["api_meter_total"]["model_calls"] == 21
    assert all(x["valid"] and x["submitted"] and x["final"] == "w2" for p in r["pairs"] for x in p["branches"].values())
    convs, cur = [], None
    for b in sv.bodies:
        if len(b["messages"]) == 1:
            cur = []
            convs.append(cur)
        cur.append(json.dumps(b))
    assert len(convs) == 9
    for i, c in enumerate(convs):
        k, j = divmod(i, 3)
        own = [f"MARK{P2.ORDER[k][j - 1]}{k}"] if j else []
        assert not [m for m in (f"MARK{b}{q}" for b in "EV" for q in range(3)) if m not in own and m in "".join(c)]
        assert all((f"# common{q}" in c[0]) == (j > 0 and q == k) for q in range(3))
        if j and P2.ORDER[k][j - 1] == "E":
            assert "Structured verification" not in "".join(c)
    for p in r["pairs"]:
        d = P2.OUT / P2.RUN / f"pair_{p['pair']}"
        assert (d / "E/w1.py").read_bytes() == (d / "V/w1.py").read_bytes() == (d / "common/w1.py").read_bytes()
    body = "".join(x for c in convs for x in c)
    assert '"h0' not in body and not [s for s in json.loads((K.DOCS / "withheld_manifest.json").read_text())["items"] if s["sha256"] in body]
    with pytest.raises(SystemExit, match="never reused"):
        P2.run()


@B.needs_data
def test_a_failed_common_component_skips_the_pair_and_is_not_replaced(launch):
    a, put = launch
    put(a)
    ok = [[ask("write_component", code=GOOD)], [RUNC("w1")], [SUB("w1")], [RUNC("w1")], [SUB("w1")]]
    m = Model([], *ok[:1], ok[3], ok[4], ok[1], ok[2], *ok, use=usage(3000, 500))
    r = P2.run(m)
    assert r["pairs"][0]["branches"] == {} and [len(p["branches"]) for p in r["pairs"]] == [0, 2, 2] and not m.turns


@B.needs_data
@pytest.mark.parametrize("change", [{"authorized": False}, {"authorized_by": "model"}, {"prices_verified_on": ""}, {"api_usd_cap": 3.01}, {"model_requests_cap": 52}, {"simulator_runs_cap": 1}, {"launch_manifest": {}}])
def test_run_refuses_and_creates_nothing(launch, change):
    a, put = launch
    put({**a, **change})
    with pytest.raises(SystemExit, match="nothing was run"):
        P2.run(lambda *x: pytest.fail("dispatched"))
    assert not P2.OUT.exists()


def test_there_is_no_live_authorization():
    assert not P2.AUTH.exists()
    with pytest.raises(SystemExit, match="no c1_comp2 authorization"):
        P2.run(lambda *x: pytest.fail("dispatched"))


def test_separation():
    for f in ("m10_comp2.py",):
        assert not B.imports(f) & {"m10_comp_score", "m10_comp2_score", "m10_orc", "m10_oracle", "m10_acq", "insert_f2", "mujoco", "robosuite"}
        assert "withheld_truth" not in (ROOT / f).read_text()
    assert "m10_comp" not in "".join((ROOT / f).read_text() for f in ("m10_c1.py", "m10_acq.py", "m10_orc.py", "insert_f2.py"))


# ------------------------------------------------------------------ budget
def test_the_caps_sum_to_three_dollars_and_hold_in_the_worst_case(tmp_path):
    f = P2.feasibility()
    assert f["nominal_ceiling_usd"] == 3.0 == P2.CAPS["api_usd_cap"] and f["common_request_bound_usd"] < P2.CAPS["common_usd_cap"] and f["guaranteed_branch_requests_worst_case"] >= 2
    assert 3 * (P2.CAPS["common_requests_cap"] + 2 * P2.CAPS["branch_requests_cap"]) == P2.CAPS["model_requests_cap"] and next(iter(f["profiles"].values()))["requests"] == 8

    class Worst(Model):
        def __call__(self, s, messages, t, plan):
            self.use = usage(plan["est_prompt_tokens"], P2.CFG["max_tokens"])
            return super().__call__(s, messages, t, plan)
    for k in "EV":
        r, _ = branch(tmp_path, k, model=Worst(*[[RUNC("w1")]] * 8))
        assert r["cost_usd"] <= P2.CAPS["branch_usd_cap"] and len(r["requests"]) >= 2 and r["valid"]


# ------------------------------------------------------------------ D. paired scoring
def test_pair_outcomes_ties_and_the_rule():
    p = lambda e, v: {"E": e, "V": v, "abstain": 1.27}
    assert [PS.outcome(*x) for x in ((1.0, 0.9), (0.9, 1.0), (1.0, 0.96), (0.96, 1.0), (None, 1.0), (1.0, None))] == ["V", "E", "tie", "tie", "invalid", "invalid"]
    v, e, t = p(1.0, 0.5), p(0.5, 1.0), p(0.13, 0.14)
    want = {"favours structured verification": [[v, v, v], [v, t, v]], "favours execution feedback only": [[e, e, t]], "no difference shown": [[v, v, e], [v, t, t], [t, t, t], [v, e, t]],
            "incomplete: no conclusion": [[v, v, p(None, 0.5)], [v, v]], "no conclusion: V better than E but not better than always abstaining in 2 pairs": [[p(3, 2)] * 3]}
    for verdict, cases in want.items():
        assert all(PS.decide(c)["verdict"] == verdict for c in cases), verdict


def test_consistency_keeps_median_and_worst_apart():
    z = lambda d: [B.math.sin(B.math.radians(d)), 0.0, B.math.cos(B.math.radians(d))]
    fr = {f"h{r:02d}/{f}": {"kind": "axis", "pred": z(d if f == "c" else 0)} for r, d in enumerate((0.1, 0.2, 3.0), 1) for f in "abc"}
    assert PS.consistency({"frames": fr}) == {"a-b": {"pairs": 3, "median_deg": 0.0, "worst_deg": 0.0}, "a-c": {"pairs": 3, "median_deg": 0.2, "worst_deg": 3.0}}


def test_unequal_opportunity_is_reported():
    a = lambda n, stop: {"account": {"requests_accepted": n, "revisions": 1, "reports_received": 2, "agent_tests_received": n}, "budget_bound": stop}
    assert PS.matched(a(8, False), a(5, True)) == {"V_minus_E": {"requests_accepted": -3, "revisions": 0, "reports_received": 0, "agent_tests_received": -3}, "dollar_stop": ["V"]}


def test_calibration_is_separate_from_accuracy():
    fr = lambda err, s: {"frames": {str(i): {"kind": "axis", "err": err, "sigma": s} for i in range(4)}}
    assert PS.calibration(fr(0.14, 2.0))["rms_error_over_stated"] == 0.07 and PS.calibration(fr(1.68, 1.2))["rms_error_over_stated"] == 1.4 and PS.calibration({"frames": {}}) is None


def test_the_freeze_binds_the_scorer_and_scoring_waits_for_the_end(monkeypatch, tmp_path):
    fz = json.loads(PS.FREEZE.read_text())
    assert fz["scorer_sha256"] == K.fsha(ROOT / "m10_comp2_score.py") and fz["base_scorer_sha256"] == K.fsha(ROOT / "m10_comp_score.py")
    monkeypatch.setattr(PS, "RUN", tmp_path)
    with pytest.raises(SystemExit, match="not scored"):
        PS.score_run()


@B.needs_data
def test_scoring_runs_frozen_sources_and_reports_every_version(monkeypatch, tmp_path):
    monkeypatch.setattr(PS, "RUN", tmp_path)
    bad, pairs = "def component(obs):\n    return {'axis': [1.0, 0, 0]}\n", []
    for k in (1, 2, 3):
        (tmp_path / f"pair_{k}/common").mkdir(parents=True)
        (tmp_path / f"pair_{k}/common/w1.py").write_text(bad)
        for b, src in (("E", bad), ("V", GOOD)):
            d = tmp_path / f"pair_{k}/{b}"
            d.mkdir()
            (d / "w1.py").write_text(bad)
            (d / "w2.py").write_text(src)
            (d / "branch_record.json").write_text(json.dumps({"final": "w2", "versions": [{"version": "w1", "sha256": K.sha(bad)}, {"version": "w2", "sha256": K.sha(src)}]}))
        pairs.append({"pair": k, "common_sha256": K.sha(bad), "branches": {b: {"budget_bound": False, "account": dict.fromkeys(("requests_accepted", "revisions", "reports_received", "agent_tests_received"), 2)} for b in "EV"}})
    (tmp_path / "run_record.json").write_text(json.dumps({"pairs": pairs}))
    r = PS.score_run()
    assert r["outcomes"] == ["V"] * 3 and r["V_better_than_always_abstain"] == "0/3" and r["verdict"].startswith("no conclusion")
    s = json.loads((tmp_path / "score.json").read_text())
    assert set(s["pairs"][0]["versions"]) == {"common", "E/w1", "E/w2", "V/w1", "V/w2"} and s["pairs"][0]["versions"]["V/w2"]["calibration"]["n"] == 18
