"""Behaviour trees in the shared acquisition loop, and stage c1_compose3 on it (M10 C1 turn 45). CPU, scripted model, no
request, no simulator. The loop under test is the real one (acquisition_harness_v2 and what it builds on)."""
import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import acquisition_autoscore as AS
import acquisition_harness_v2 as AH
import m10_compose as M
import m10_compose2 as S2
import m10_compose3 as S3
import m10_compose3_eval as E
import m10_tree as T
import scale001_m4a1_coder as A1
from robot_agent import compose as C

START, GOOD, BLOCK = S3.start("A1"), json.dumps(M.PEG_TREE), json.dumps(M.BLOCK_TREE)
OTHER = json.dumps(M.SCENARIOS["peg"][2])                      # check, then abstain
BAD = json.dumps({"call": "fly"})
USE = {"input_tokens": 0, "output_tokens": 1000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 1500, "cache_creation": {"ephemeral_5m_input_tokens": 1500, "ephemeral_1h_input_tokens": 0}}


class Usage(dict):
    __getattr__ = dict.get

    def model_dump(self):
        return dict(self)


def save(code):
    return ("save_program", {"code": code})


def submit(v):
    return ("submit_tree", {"version": v})


class Model:
    """A scripted model. Each reply is a list of (tool, input) calls, or an exception."""

    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, system, messages, tools, plan):
        self.seen.append({"system": system, "messages": [*messages], "tools": tools, "plan": plan, "text": json.dumps(messages, default=lambda b: getattr(b, "input", str(b)))})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        n = len(self.seen)
        return NS(id=f"m{n}", model="claude-opus-5-5", content=[NS(type="tool_use", id=f"t{n}_{i}", name=a, input=b) for i, (a, b) in enumerate(r)] or [NS(type="text", text="Done.")], stop_reason="tool_use", usage=Usage(USE))

    def results(self, k):
        """The texts of the tool results carried by the k-th request (from 0)."""
        return [b["content"] for b in self.seen[k]["messages"][-1]["content"]]


def session(tmp, *replies, seed=START, withhold=False, task="peg", **cfg):
    m = Model(*replies)
    s = T.TreeSession(tmp / f"s{len(list(tmp.iterdir()))}", task, m, seed=seed, withhold=withhold, **cfg)
    return s.autonomous(), m, s


REPORT = "Below is what happened in each"


# ---------------------------------------------------------------- it is the shared loop

def test_the_loop_and_the_scoring_are_the_shared_ones():
    for name in ("_v2_loop", "_v2_reserve_ok", "v2_record"):
        assert getattr(T.TreeSession, name) is getattr(AH.V2Mixin, name)
    mro = T.TreeSession.__mro__
    assert mro.index(AH.V2Mixin) < mro.index(AS.AutoScore) < mro.index(A1.Synthesis)
    for f in (T.__file__, S3.__file__):
        tree = ast.parse(Path(f).read_text())
        assert not [n for n in ast.walk(tree) if isinstance(n, ast.While)] and ".messages.create" not in Path(f).read_text()


def test_the_frozen_infrastructure_is_unchanged():
    out = subprocess.run(["git", "diff", "--name-only", "19997bf", "--", "acquisition_harness_v2.py", "acquisition_autoscore.py", "acquisition_budget_v2.py", "scale001_m4a1_coder.py", "scale001_m4r1_coder.py", "scale001_m3_coder.py",
                          "ag001_coder.py", "m8_meter.py", "src/robot_agent/compose.py", "src/robot_agent/plan_check.py", "src/robot_agent/proposals.py", "m10_compose.py", "m10_compose2.py", "m10_compose2_eval.py", "docs/scale001/m10/c1/compose/stage2"],
                         capture_output=True, text=True, cwd=T.ROOT, check=True)
    assert out.stdout == ""


# ---------------------------------------------------------------- saving, running, feedback

def test_an_invalid_tree_is_refused_and_not_scored(tmp_path):
    r, m, s = session(tmp_path, [save(BAD)], [save(GOOD)], [submit(2)])
    (first,) = m.results(1)
    assert first.startswith("Not saved:") and "fly" in first and REPORT not in first
    assert s.score_calls == 2 and [v["version"] for v in s.versions] == [1, 2] and r["valid"] and r["final_version"] == 2
    for junk in ("", "{", "[]", {"call": "fly"}, None, 3):
        r, m, _ = session(tmp_path, [save(junk)], [submit(1)])
        assert m.results(1)[0].startswith("Not saved:") and r["final_version"] == 1


def test_a_valid_tree_is_saved_run_by_the_trusted_runner_and_reported_through_the_loop(tmp_path, monkeypatch):
    ran, real = [], C.run
    monkeypatch.setattr(C, "run", lambda text, *a, **k: (ran.append(text), real(text, *a, **k))[1])
    r, m, s = session(tmp_path, [save(GOOD)], [submit(2)])
    assert ran == [START] * 7 + [GOOD] * 7
    assert s.versions[1]["auto_score"]["score_call"] == 2 and [e["event"] for e in s.auto_events if e["event"] == "scored"] == ["scored"] * 2
    assert (s.dir / "programs/v2.py").read_text() == GOOD and r["final_text"] == GOOD
    (got,) = m.results(1)
    assert got.startswith("Saved as version 2. Automatic acquisition score of version 2") and REPORT in got and "replies left" in got
    assert not any(x["missed"] for x in r["practice"]["tree_score2_v2"].values()) and "practice" not in got.split("\n")[0]


def test_the_agent_receives_the_report_before_it_revises(tmp_path):
    r, m, s = session(tmp_path, [save(GOOD)], [submit(2)])
    (got,) = m.results(0)                                       # the first request already carries the report on version 1
    assert REPORT in got and "A correct action was possible" in got
    f1, f2 = s.v2_feedback
    assert (f1["version"], f1["turn"], f1["processed"]) == (1, 1, 2) and s.versions[1]["turn"] == 2 and (f2["version"], f2["processed"]) == (2, 3)
    assert r["valid"] and r["revised"] and r["revised_after_report"] and r["requests"] == len(m.seen) == 2


def test_both_arms_see_the_same_except_the_report(tmp_path):
    _, a, sa = session(tmp_path, [submit(1)])
    _, b, sb = session(tmp_path, [submit(1)], withhold=True)
    x, y = a.seen[0], b.seen[0]
    assert x["system"] == y["system"] and x["tools"] == y["tools"] == T.TOOLS and x["messages"][0] == y["messages"][0] == {"role": "user", "content": T.START}
    assert x["messages"][1]["content"][0].input == y["messages"][1]["content"][0].input == {"code": START}
    (ra,), (rb,) = a.results(0), b.results(0)
    assert REPORT in ra and T.NO_REPORT in rb and "possible" not in rb and "Misleading" not in rb
    assert sa.host.runs == sb.host.runs                         # run and recorded alike; only the telling differs


def test_a_revision_without_a_report_is_not_called_feedback(tmp_path):
    r, _, _ = session(tmp_path, [save(GOOD)], [submit(2)], withhold=True)
    assert r["valid"] and r["revised"] and not r["revised_after_report"]


def test_a_session_without_a_starting_tree(tmp_path):
    r, m, _ = session(tmp_path, [save("```json\n" + START + "\n```")], [save(GOOD)], [submit(2)], seed=None)
    assert m.seen[0]["messages"] == [{"role": "user", "content": T.START}] and "Version 1 already exists" not in m.seen[0]["system"]
    assert r["valid"] and r["revised_after_report"] and r["requests"] == 3


def test_the_report_is_never_cut_by_the_loop(tmp_path):
    nest = {"call": "estimate_tilt", "in": ["v1"], "out": "t1"}
    for _ in range(3):
        nest = {"retry": 3, "node": nest}
    long = json.dumps({"sequence": [{"call": "observe_peg", "out": "v1"}, nest, {"call": "check_outline", "in": ["t1", "v1"], "out": "c1"}]})
    out = T.TreeHost(S2.registry("peg"))("score", program=str(_file(tmp_path, long)), label="x")["result"]["outcomes"]
    assert len(out) <= AS.FEEDBACK_CHARS and out.count("End:") == 7


def _file(tmp, text):
    (tmp / "t.json").write_text(text)
    return tmp / "t.json"


# ---------------------------------------------------------------- ending

@pytest.mark.parametrize("calls", [[save(GOOD), submit(2)], [save(GOOD), submit(1)], [submit(2)], [submit(None)], [submit(0)]])
def test_a_version_whose_result_was_not_received_cannot_end_the_session(tmp_path, calls):
    r, m, _ = session(tmp_path, calls, [submit(1)])
    assert len(m.seen) == 2 and m.results(1)[-1].startswith("Refused") and r["valid"] and r["final_version"] == 1


def test_saving_and_submitting_at_once_without_a_starting_tree(tmp_path):
    r, m, _ = session(tmp_path, [save(GOOD), submit(1)], [submit(1)], seed=None)
    assert m.results(1)[1].startswith("Refused") and REPORT in m.results(1)[0] and r["valid"] and not r["revised"]


def test_keeping_the_starting_tree_is_fine(tmp_path):
    r, m, _ = session(tmp_path, [submit(1)])
    assert r["valid"] and r["final_version"] == 1 and not r["revised"] and len(m.seen) == 1
    r, _, _ = session(tmp_path, [save(GOOD)], [submit(1)])
    assert r["valid"] and r["final_text"] == START and not r["revised_after_report"]


def test_nothing_runs_after_the_submission(tmp_path):
    r, m, s = session(tmp_path, [submit(1), save(GOOD), submit(1)])
    assert r["valid"] and len(s.versions) == 1 and s.score_calls == 1 and len(r["refused"]) == 2


def test_one_version_per_reply(tmp_path):
    r, m, s = session(tmp_path, [save(GOOD), save(OTHER)], [submit(2)])
    assert m.results(1)[1].startswith("Refused: one version per reply") and len(s.versions) == 2 and r["final_text"] == GOOD


def test_the_last_reply_cannot_save_what_could_not_be_read(tmp_path):
    r, m, s = session(tmp_path, [save(GOOD)], [save(BAD)], [save(OTHER)])
    assert "only submit_tree" in m.results(2)[0] and len(s.versions) == 2 and s.refused[-1]["why"].startswith("Refused: this was the last reply")
    assert not r["valid"] and r["final_text"] is None and r["invalid_because"] == ["nothing was submitted (turn limit)"] and not r["revised_after_report"]


@pytest.mark.parametrize("reply", [[], [("finish", {"summary": "done"})], [save(GOOD), ("finish", {})], [("run_python", {"code": "1"}), ("finish", {})]])
def test_ending_any_other_way_is_invalid(tmp_path, reply):
    r, _, s = session(tmp_path, reply)
    assert not r["valid"] and r["final_text"] is None and not r["revised"] and "nothing was submitted" in r["invalid_because"][0]


def test_without_money_for_a_revision_the_session_is_invalid(tmp_path):
    r, m, _ = session(tmp_path, [submit(1)], max_cost_usd=0.12)
    assert r["end"] == "submitted" and not r["valid"] and r["invalid_because"] == ["no chance to revise after a result"]
    r, m, _ = session(tmp_path, max_cost_usd=0.06)
    assert not m.seen and not r["valid"]


def test_a_version_whose_run_failed_cannot_be_submitted(tmp_path, monkeypatch):
    real = T.F.report
    monkeypatch.setattr(T.F, "report", lambda text, *a, **k: real(text, *a, **k) if text == START else 1 / 0)
    r, m, _ = session(tmp_path, [save(GOOD)], [submit(2)], [submit(1)])
    assert "ZeroDivisionError" in m.results(1)[0] and m.results(2)[0].startswith("Refused") and r["final_version"] == 1 and not r["revised"]


def test_other_tools_do_not_exist(tmp_path):
    r, m, _ = session(tmp_path, [("run_python", {"code": "1"}), ("check_program", {"code": "1", "case": "x"}), ("score_program", {})], [submit(1)])
    assert all("unknown tool" in x for x in m.results(1)) or all("unknown tool" in x or "Refused" in x for x in m.results(1))
    assert r["valid"] and len(r["practice"]) == 1


def test_saving_the_same_tree_again_costs_nothing(tmp_path):
    r, m, s = session(tmp_path, [save(START)], [submit(1)])
    assert "Identical to version 1" in m.results(1)[0] and s.score_calls == 1 and r["valid"]


# ---------------------------------------------------------------- isolation

def test_hidden_situations_never_reach_the_session(tmp_path):
    code = "import sys, m10_compose3, m10_tree; print([m for m in sys.modules if m.endswith('_eval')])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=T.ROOT, env={"PYTHONPATH": f"{T.ROOT}:{T.ROOT}/src", "PATH": "/usr/bin"}, check=True)
    assert (out.stdout + out.stderr).strip() == "[]"
    _, m, _ = session(tmp_path, [save(GOOD)], [submit(2)])
    text = (m.seen[-1]["system"] + m.seen[-1]["text"]).lower()
    assert not [s.name for s in (*E.EVALUATION, *E.APART) if s.name in text]
    assert not [w for w in ("evaluation", "stage 2", "right_actions", "hidden", "score.json") if w in text]


# ---------------------------------------------------------------- c1_compose3

SCRIPT = {"A1_feedback": [[save(GOOD)], [submit(2)]], "A1_control": [[submit(1)]], "B1_control": [[save(BLOCK)], [submit(2)]], "B1_feedback": [[save(BLOCK)], [submit(2)]],
          "A2_control": [[submit(1)]], "A2_feedback": [[save(BAD)], [save(GOOD)], [save(OTHER)]], "B2_feedback": [OSError()], "B2_control": [[submit(1)]]}


@pytest.fixture
def ready(tmp_path, monkeypatch):
    monkeypatch.setattr(S3, "OUT", tmp_path / "out")
    monkeypatch.setattr(S3, "AUTH", tmp_path / "a.json")
    ok = {**S3.CAPS, "stage": S3.STAGE, "run": S3.RUN, "promotion_eligible": False, "launch_manifest": S3.manifest(), "authorized": True, "authorized_by": "user (test)", "prices_verified_on": "x"}
    return lambda **kw: S3.AUTH.write_text(json.dumps({**ok, **kw}))


def logged(m, log):
    """What the real transport writes, so that the accounts can be reconciled."""
    def step(system, messages, tools, plan):
        r = m(system, messages, tools, plan)
        with open(log, "a") as f:
            f.write(json.dumps({"requested_model": "claude-opus-5-5", "usage": dict(r.usage), "max_tokens": plan["max_tokens"]}) + "\n")
        return r
    return step


def test_nothing_runs_without_the_exact_authorization(ready):
    m = Model()
    with pytest.raises(SystemExit):
        S3.run(m)
    for wrong in ({"api_usd_cap": 9}, {"launch_manifest": {}}, {"authorized": False}, {"authorized_by": "agent"}):
        ready(**wrong)
        with pytest.raises(SystemExit):
            S3.run(m)
    assert not m.seen and not S3.OUT.exists()


def test_a_mock_run_from_start_to_score(ready):
    ready()
    m = Model(*[x for p, _, a in S3.SESSIONS for x in SCRIPT[f"{p}_{a}"]])
    out = S3.run(logged(m, S3.OUT / S3.RUN / "provider_log.jsonl"))
    s = out["sessions"]
    assert out["end"] == "complete" and all(x["reconciliation"]["ok"] for x in s.values()) and out["api_meter_total"]["model_calls"] == len(m.seen) == 13
    assert {k for k, x in s.items() if not x["valid"]} == {"A2_feedback", "B2_feedback"} and s["B2_feedback"]["end"] == "failed (OSError)"
    got = E.score()
    assert got["A1"]["gained"] == {"by_the_report (feedback - control)": 4, "by_more_inference_alone (control - start)": 0, "together (feedback - start)": 4}
    assert got["B1"]["gained"]["by_the_report (feedback - control)"] == 0 and got["B1"]["gained"]["by_more_inference_alone (control - start)"] == 5
    assert got["A2"]["gained"] is None and got["B2"]["gained"] is None and got["A2"]["feedback"] is None
    with pytest.raises(SystemExit):
        E.score()
    with pytest.raises(SystemExit):
        S3.run(m)


def test_accounts_that_do_not_reconcile_stop_the_run(ready):
    ready()
    m = Model([submit(1)], [submit(1)])
    out = S3.run(m)                                             # this transport logs nothing
    assert out["end"].startswith("stopped") and len(m.seen) == 1


def status_error(code):
    import anthropic
    kind = {400: anthropic.BadRequestError, 401: anthropic.AuthenticationError, 404: anthropic.NotFoundError, 429: anthropic.RateLimitError, 529: anthropic.InternalServerError}[code]
    return kind("x", response=NS(status_code=code, headers={}, request=None), body=None)


@pytest.mark.parametrize("error", [status_error(400), status_error(401), status_error(404), TypeError("cannot be sent")])
def test_an_error_that_would_repeat_stops_the_run_at_once(ready, error):
    ready()
    m = Model(error)
    out = S3.run(m)
    (s,) = out["sessions"].values()
    assert len(m.seen) == 1 and out["end"].startswith("stopped: A1_feedback failed in a way that would repeat") and not s["valid"]
    assert s["reconciliation"]["ok"] and out["api_meter_total"]["model_calls"] == 1 and out["api_meter_total"]["api_usd"] > 0      # still charged at its bound


@pytest.mark.parametrize("error", [status_error(429), status_error(529), OSError(), TimeoutError()])
def test_an_error_that_may_pass_leaves_the_other_sessions(ready, error):
    ready()
    m = Model(*[[submit(1)]] * 3, error, *[[submit(1)]] * 4)
    out = S3.run(logged(m, S3.OUT / S3.RUN / "provider_log.jsonl"))
    assert out["end"] == "complete" and len(m.seen) == 8 and [k for k, x in out["sessions"].items() if not x["valid"]] == ["B1_feedback"]


def budget_check():
    import importlib.util
    spec = importlib.util.spec_from_file_location("budget_check", S3.DOCS / "budget_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("growth", [0.0, 1.0, 1.2, 1.55])
def test_every_session_can_afford_all_its_replies_at_full_length(growth):
    b = budget_check()
    b.GROWTH = growth
    assert T.CFG["max_tokens"] == S3.CFG["max_tokens"] == 3000 and T.CFG["max_cost_usd"] == 0.35 and S3.CAPS["api_usd_cap"] == 2.8
    for p, t, a in S3.SESSIONS:
        for plan, final in ((b.REVISE_ONCE, 2), (b.REVISE_TWICE, 3)):
            r = b.one(p, t, a, [3000] * 3, plan)
            assert r["valid"] and r["final"] == final and r["usd"] < 0.35, (p, a, r)


def test_what_ran_is_what_was_frozen_and_nothing_is_authorized():
    assert not S3.AUTH.exists() and S3.feasibility()["fits"]
    ran = json.loads((S3.DOCS / "run/launch_manifest.json").read_text())         # what ran is what was frozen; the code has moved on since
    assert ran == json.loads((S3.DOCS / "launch_manifest.json").read_text())
    for f, h in ran["modules_sha256"].items():
        assert S2.sha(subprocess.run(["git", "show", f"ab6c689:{f}"], capture_output=True, cwd=T.ROOT, check=True).stdout) == h
    for p, task, order in S3.PAIRS:
        assert C.parse_tree(S3.start(p), S2.registry(task))[0] and sorted(order) == sorted(S3.ARMS) and dict((a, b) for a, b in S2.SESSIONS)[p] == task
