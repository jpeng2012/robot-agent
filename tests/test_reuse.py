"""Stage c1_reuse1: reuse of a stored composition (M10 C1 turn 48). CPU, scripted model, mocked results."""
import importlib.util
import json
import subprocess
import sys

import pytest

import m10_compose3 as S3
import m10_compose_library as L
import m10_reuse as R
import m10_reuse_eval as V
import m10_tree as T
from robot_agent import compose as C
from test_tree_backend import Model, logged, save, submit

GOOD, WEAK = json.dumps(V.HAND), json.dumps(V.CHECK_ONLY)
COPY = json.dumps(V.copied(json.loads(R.stored()[2])))


def test_the_arms_differ_only_in_the_stored_tree():
    p = R.prompts()
    assert p["reuse"] == p["scratch"] + R.library_text() and "LIBRARY" not in p["scratch"] and R.stored()[2] in p["reuse"]
    assert "not qualified" in R.library_text() and "behaviorally tested" in R.library_text()
    assert sorted(R.SESSIONS) == sorted((n, a) for n in "123" for a in ("scratch", "reuse"))


def test_no_hidden_information_reaches_a_session(tmp_path):
    out = subprocess.run([sys.executable, "-c", "import sys, m10_reuse; print([m for m in sys.modules if m.endswith('_eval')])"], capture_output=True, text=True, cwd=T.ROOT, env={"PYTHONPATH": f"{T.ROOT}:{T.ROOT}/src", "PATH": "/usr/bin"}, check=True)
    assert (out.stdout + out.stderr).strip() == "[]"
    text = R.prompts()["reuse"].lower()
    assert not [s.name for s in (*V.E.EVALUATION, *V.E.APART) if s.name in text] and not [w for w in ("evaluation", "hidden", "right_actions", "stage 2", "5 of 8") if w in text]


def test_both_arms_get_reports_through_the_shared_loop(tmp_path):
    for name in ("1_scratch", "1_reuse"):
        m = Model([save(WEAK)], [save(GOOD)], [submit(2)])
        r = R.session(name, tmp_path / name, m).autonomous()
        assert r["valid"] and r["revised_after_report"] and not r["report_withheld"] and r["requests"] == 3 and "A correct action was possible" in m.results(1)[0]
        assert ("FROM THE LIBRARY" in m.seen[0]["system"]) == (name == "1_reuse")


def test_the_stored_tree_is_chosen_on_practice_evidence_and_released_by_the_library():
    c = R.candidates()
    assert [x["pair"] for x in c] == ["B1", "A2", "B2", "A1"] and not any("evaluation" in k or "right" in k for x in c for k in x)
    row, rec, text = R.stored()
    assert row["pair"] == "B1" and rec["usable_as"].startswith("negative or unconfirmed") and C.parse_tree(text, R.registry("block"))[0]
    with pytest.raises(R.A.Refused):
        R.A.Library({"records": L.build()["records"]}).get(row["id"], "candidate_composition", L.REGISTRY)


def test_the_stored_tree_cannot_be_used_as_it_is_and_copying_it_fails():
    assert C.parse_tree(R.stored()[2], R.mug())[0] is None
    b = V.baselines()
    assert C.parse_tree(COPY, R.mug())[0] and b["stored tree, copied without adaptation"]["evaluation"]["right_actions"] == "0/7" and b["hand-written tree"]["evaluation"]["right_actions"] == "7/7"
    assert b == json.loads((R.DOCS / "baselines.json").read_text())


def test_driving_ends_the_hook_position_but_not_the_handle_angle():
    s = V.F.Situation("x", "")
    see, look, hook, handle = {"call": "observe_wall", "out": "v"}, {"call": "look_from_new_spot", "out": "w"}, {"call": "check_hook", "in": ["h1", "v"], "out": "x"}, {"call": "check_handle", "in": ["a1", "v"], "out": "y"}
    for check, ok in ((hook, False), (handle, True)):
        r = V.F.trial(json.dumps({"sequence": [see, *V.values("v", 1), look, check]}), R.mug(), s, T.LOOK_EVENTS)
        assert r["trace"][-1]["ok"] == ok


def test_the_action_needs_both_values():
    only_hook = {"sequence": [{"call": "observe_wall", "out": "v"}, *V.values("v", 1), V.checks(1, "v", "hook", "a")[0], V.hang("hook", "a1")]}
    r = V.F.trial(json.dumps(only_hook), R.mug(), V.F.Situation("x", ""), T.LOOK_EVENTS)
    assert r["outcome"] == "abstained" and "doubtful" in r["reason"]


def test_every_session_can_afford_all_its_replies_at_full_length():
    spec = importlib.util.spec_from_file_location("b", R.DOCS / "budget_check.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    for g in (0.0, 1.2, 1.55, 2.0):
        for n in ("1_scratch", "1_reuse"):
            x = b.one(n, g)
            assert x["valid"] and x["versions"] == 3 and x["replies"] == 4


def test_a_mock_run_from_start_to_score(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "OUT", tmp_path / "out")
    monkeypatch.setattr(R, "AUTH", tmp_path / "a.json")
    with pytest.raises(SystemExit):
        R.run(Model())
    ok = {**R.CAPS, "stage": R.STAGE, "run": R.RUN, "promotion_eligible": False, "launch_manifest": R.manifest(), "authorized": True, "authorized_by": "user (test)", "prices_verified_on": "x"}
    R.AUTH.write_text(json.dumps({**ok, "launch_manifest": S3.manifest()}))
    with pytest.raises(SystemExit):
        R.run(Model())
    R.AUTH.write_text(json.dumps(ok))
    m = Model([save(WEAK)], [save(GOOD)], [submit(2)], [save(COPY)], [save(GOOD)], [submit(2)], [save(GOOD)], [submit(1)], [save(WEAK)], [submit(1)], OSError(), [save(GOOD)], [submit(1)])
    out = R.run(logged(m, R.OUT / R.RUN / "provider_log.jsonl"))
    assert out["end"] == "complete" and out["stage"] == "c1_reuse1" and all(s["reconciliation"]["ok"] for s in out["sessions"].values()) and [k for k, s in out["sessions"].items() if not s["valid"]] == ["3_scratch"]
    a = V.score()
    assert a["scratch"]["right_actions_final"] == [7, 1] and a["reuse"]["right_actions_final"] == [7, 7, 7] and a["reuse"]["right_actions_first"] == [0, 7, 7]
    assert a["scratch"]["first_clean_in_practice_in_reply"] == [2, None] and a["reuse"]["first_clean_in_practice_in_reply"] == [2, 1, 1]
    with pytest.raises(SystemExit):
        V.score()
    with pytest.raises(SystemExit):
        R.run(m)


def test_the_proposal_is_frozen_and_not_authorized():
    assert not R.AUTH.exists() and R.feasibility()["fits"] and R.CAPS["api_usd_cap"] == 3.0
    assert json.loads((R.DOCS / "launch_manifest.json").read_text()) == R.manifest()
