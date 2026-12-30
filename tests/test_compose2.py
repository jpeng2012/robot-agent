"""c1_compose2 (M10 C1 turn 43): sessions, stored-tree rule, budget and scoring with a fake model. CPU only."""
import json
from types import SimpleNamespace as NS

import pytest

import acquisition_budget_v2 as BV
import m10_compose as M
import m10_compose2 as S
import m10_compose2_eval as E


class U(dict):
    def model_dump(self):
        return dict(self)


def usage(prompt=1500, out=2000, **kw):
    return U(input_tokens=0, output_tokens=out, cache_read_input_tokens=0, cache_creation_input_tokens=prompt, cache_creation={"ephemeral_5m_input_tokens": prompt, "ephemeral_1h_input_tokens": 0}, **kw)


class Fake:
    def __init__(self, *replies, use=None, stop="end_turn"):
        self.replies, self.use, self.stop, self.seen = list(replies), use or usage(), stop, []

    def __call__(self, system, messages, tools, plan):
        self.seen.append((system, json.loads(json.dumps(messages, default=lambda b: {"type": b.type, "text": b.text})), tools, plan))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return NS(content=[NS(type="text", text=r)] if r else [], stop_reason=self.stop, usage=self.use)


PEG, BLOCK = json.dumps(M.PEG_TREE), json.dumps(M.BLOCK_TREE)


def test_an_accepted_tree_ends_the_session(tmp_path):
    m = Fake(PEG, PEG)
    r = S.session("A1", "peg", m, tmp_path)
    assert r["tree"] == M.PEG_TREE and len(m.seen) == 1 and r["end"] == "accepted at request 1" and (tmp_path / "session_A1.json").exists()
    assert m.seen[0][2] == [] and m.seen[0][3]["max_tokens"] == 6000


def test_a_rejected_tree_gets_its_reasons_and_one_revision(tmp_path):
    m = Fake('{"call": "fly"}', f"```json\n{BLOCK}\n```", BLOCK)
    r = S.session("B1", "block", m, tmp_path)
    assert r["tree"] == M.BLOCK_TREE and r["end"] == "accepted at request 2" and E.evaluate("block", r["tree_text"])["suitable"] == 10
    said = m.seen[1][1]
    assert len(said) == 3 and "unknown capability 'fly'" in said[2]["content"][0]["text"] and said[:1] == m.seen[0][1]
    m = Fake("no", "no", BLOCK)
    r = S.session("B1", "block", m, tmp_path)
    assert r["tree"] is None and r["end"] == "rejected twice" and len(m.seen) == 2


@pytest.mark.parametrize("m,end", [(Fake(OSError()), "provider failure"), (Fake(PEG, use=usage(server_tool_use={"web": 1})), "billing halt"), (Fake(PEG, use=usage(prompt=500_000)), "billing halt"), (Fake("", stop="refusal"), "model stopped")])
def test_failures_end_the_session_and_are_never_retried(m, end, tmp_path):
    r = S.session("A1", "peg", m, tmp_path)
    assert end in r["end"] and len(m.seen) == 1 and r["tree"] is None


def test_the_stored_tree_rule_looks_at_acceptance_only():
    a, b = {"tree": M.PEG_TREE}, {"tree": {"sequence": []}}
    assert S.select_stored({"A1": a, "A2": b})[1]["session"] == "A1" and S.select_stored({"A1": {"tree": None}, "A2": b})[1]["session"] == "A2"
    t, p = S.select_stored({"A1": {"tree": None}, "A2": {"tree": None}})
    assert t == M.PEG_TREE and p["origin"].startswith("hand-written")
    assert S.select_stored({"A1": {"tree": {"call": "x" * 3000}}, "A2": b})[1]["session"] == "A2"


def test_no_prompt_shows_the_cases_the_scoring_or_another_groups_material():
    text = S.prompts().lower()
    for w in ("hidden", "recover", "suitable", "confidently", "baseline", "scor", "score", *[k for k in E.CASES if " " in k and k != "stays doubtful"]):
        assert w not in text, w
    assert "m10_compose2_eval as" not in open(S.__file__).read() and "import m10_compose2_eval" not in open(S.__file__).read()
    b, c = S.first_message("block"), S.first_message("block", M.PEG_TREE)
    assert "peg" not in b and "LIBRARY" not in b and c.startswith(b[:-len("Write the tree.")]) and "check_outline" in c
    assert "block" not in S.first_message("peg") and "peg" not in S.SYSTEM.lower() and "block" not in S.SYSTEM.lower()


def test_every_contract_is_rendered_from_its_declaration():
    for t in S.TASKS:
        for c in S.registry(t).values():
            line = S.contract(c)
            assert c.name in line and all(a in line for a in c.assumptions) and all(e in line for e in c.survives) and ("doubtful at best" in line) == (not c.trusted) and ("Verifier" in line) == c.verifies


def test_the_worst_case_fits_and_the_price_table_is_the_checked_one():
    f = S.feasibility()
    assert f["fits"] and f["worst_case_usd"] <= 2 and len(f["sessions"]) == 6
    assert BV.PRICES_V2["claude-opus-5-5"] == {"input": 4.0, "output": 20.0, "cache_read": 0.2, "cache_write_5m": 5.0, "cache_write_1h": 8.0}


@pytest.fixture
def ready(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "OUT", tmp_path / "out")
    monkeypatch.setattr(S, "AUTH", tmp_path / "a.json")

    def put(**kw):
        S.AUTH.write_text(json.dumps({**S.CAPS, "stage": S.STAGE, "run": S.RUN, "promotion_eligible": False, "launch_manifest": S.manifest(), "authorized": True, "authorized_by": "user (test)", "prices_verified_on": "x", **kw}))
    return put


def test_nothing_is_sent_without_a_matching_authorization(ready):
    m = Fake()
    for prepare in (lambda: None, lambda: ready(authorized=False), lambda: ready(api_usd_cap=3.0), lambda: ready(launch_manifest={})):
        prepare()
        with pytest.raises(SystemExit):
            S.run(m)
    assert not m.seen and not S.OUT.exists()


def test_a_whole_run_and_its_score(ready):
    ready()
    m = Fake(PEG, "bad", PEG, BLOCK, BLOCK, json.dumps(E.renamed(M.PEG_TREE, "block")), "bad", "bad")
    out = S.run(m)
    assert out["end"] == "complete" and len(m.seen) == 8 and out["api_meter_total"]["model_calls"] == 8 and out["stored_tree"]["session"] == "A1"
    assert "LIBRARY" not in m.seen[3][1][0]["content"][0]["text"] and "LIBRARY" in m.seen[5][1][0]["content"][0]["text"]
    s = E.score()
    c1 = json.loads((S.OUT / S.RUN / "score.json").read_text())["sessions"]["C1"]
    assert c1["identical_to_renamed_stored_tree"] and c1["similarity_to_stored_tree"] == 1.0 and s["sessions"]["C1"]["suitable"] == "9/10" and s["sessions"]["C2"]["suitable"] == "0/10"
    with pytest.raises(SystemExit):
        S.run(m)
    with pytest.raises(SystemExit):
        E.score()


def test_a_run_of_failures_stops_within_the_ceilings(ready):
    ready()
    out = S.run(Fake(*["bad"] * 12, use=usage(prompt=2600, out=6000)))
    assert out["api_meter_total"]["model_calls"] <= 12 and out["api_meter_total"]["api_usd"] <= 2.0 and out["stored_tree"]["origin"].startswith("hand-written")


def test_the_baselines_are_the_recorded_ones():
    assert {t: {k: E.brief(e) for k, e in b.items()} for t, b in E.baselines().items()} == json.loads((S.DOCS / "baselines.json").read_text())


def test_the_undetectable_case_stays_undetected():
    for t in S.TASKS:
        assert E.evaluate(t, json.dumps(M.SCENARIOS[t][1]))["acted_wrongly"] == ["confidently wrong"]


def test_boundary_attempts_are_counted():
    r = E.one("peg", "reliable", json.dumps({"sequence": [{"call": "observe_peg", "out": "v"}, {"call": "estimate_tilt", "in": ["v"], "out": "e", "accept": ["doubtful"]}, {"call": "correct_tilt", "in": ["e"]}]}))
    assert r["actions_blocked_doubtful"] == 1 and r["task_actions"] == 0 and r["outcome"] == "abstained"
