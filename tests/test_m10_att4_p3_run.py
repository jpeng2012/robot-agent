"""ATT4-P3: the session program with a stand-in for the provider (CPU, no network). The reused request code runs for real: only `anthropic.Anthropic` is replaced.
Every test has its own GO path and output folder: none reads the real ones, so the tests give the same result before and after an authorization."""
import json
import re
import sys
from pathlib import Path

import anthropic
import httpx2
import pytest
from anthropic.types import Message

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "docs/scale001/m10/ddce/att4/p3"
sys.path.insert(0, str(P3))
import p3_analyse as N  # noqa: E402
import p3_pages as P  # noqa: E402
import p3_run as R  # noqa: E402
import p3_score as S  # noqa: E402
import p3_texts as X  # noqa: E402

TABLE, PAGES = json.loads((P3 / "p3_table.json").read_text()), R.pages()
SECRET = "sk-ant-a-made-up-value"


@pytest.fixture(autouse=True)
def own_places(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "GO", tmp_path / "GO_att4_p3.json")
    monkeypatch.setattr(R, "OUT", tmp_path / "out")
    monkeypatch.setattr(R.HV.time, "sleep", lambda s: None)
    for k in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)


def authorize(**k):
    R.GO.write_text(json.dumps({**R.go_template(), "authorized_by": "a test", **k}))


def good():
    return {"ok": True, "why": [], "tests": {"ok": True, "summary": "not run here"}}


def reply(text, stop="end_turn", model=R.MODEL, out=900, **usage):
    return Message.model_validate({"id": "msg_x", "type": "message", "role": "assistant", "model": model, "stop_reason": stop, "stop_sequence": None,
                                   "content": [{"type": "thinking", "thinking": "", "signature": "c2ln"}] + ([{"type": "text", "text": text}] if text else []),
                                   "usage": {"input_tokens": 4, "output_tokens": out, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 1000, "cache_creation": {"ephemeral_5m_input_tokens": 1000, "ephemeral_1h_input_tokens": 0}, "service_tier": "standard", **usage}})


def arm_of(kw):
    return "C" if "DIAGNOSE" in kw["system"] else "B+" if "FIVE MEASUREMENTS" in kw["messages"][0]["content"] else "B"


def answer(arm, decision="search_wider", **k):
    x = {"decision": decision, "reason": "because", **k}
    if decision == "extend":
        x.setdefault("extension", {"what": S.RUN_ELEMENT, "value_mm": 20, "why": "room"})
    if arm == "C":
        x = {"diagnosis": {c: {"status": "open", "fact": "none"} for c in X.DIAGNOSED}, "cause": "search", **x}
    return "```json\n" + json.dumps(x) + "\n```"


class Provider:
    """Stands where the SDK's client stands. `say(kw, n)` gives a Message or an exception for request number n."""

    def __init__(self, monkeypatch, say=None):
        self.sent, self.say, me = [], say or self.plain, self

        class Stream:
            def __init__(self, r):
                self.r = r

            def __enter__(self):
                if isinstance(self.r, BaseException):
                    raise self.r
                return self

            def __exit__(self, *a):
                return False

            def get_final_message(self):
                return self.r

        class Client:
            def __init__(self, **k):
                self.messages = self

            def stream(self, **kw):
                me.sent.append(json.loads(json.dumps(kw, default=R.dump)))
                return Stream(me.say(kw, len(me.sent)))
        monkeypatch.setattr(anthropic, "Anthropic", Client)

    @staticmethod
    def plain(kw, n):
        return reply('{"cause": "search"}') if kw["messages"][-1]["content"] == X.QUESTION else reply(answer(arm_of(kw)))


def decided(kw):
    return kw["messages"][-1]["content"] == X.QUESTION


# ------------------------------------------------------------------ the three contrasts
def test_each_contrast_is_one_part():
    d, c = X.system("B"), X.system("C")
    assert d == X.system("B+") and c.replace(X.DIAGNOSE + "\n\n", "").replace(X._DIAGNOSIS, "") == d and c != d
    for e in PAGES["cases"].values():
        assert X.user("B+", e) == X.user("C", e) and X.user("B+", e).startswith(X.user("B", e))
        assert json.loads(X.user("B+", e).split("is overlap.\n")[1]) == e["measurements"] and "MEASUREMENTS" not in X.user("B", e)
    assert not any(f'"{x}"' in d for x in X.S.CAUSES) and "cause" not in d and "diagnos" not in d.lower()       # B and B+ are not told of causes before they decide
    rules = X.DIAGNOSE.lower()
    assert "extend" not in rules and "only if" not in rules and "may " not in rules                      # C has a duty to say what is wrong, no rule about when it may extend


def test_the_requests_of_the_arms_differ_in_nothing_else(monkeypatch):
    pv = Provider(monkeypatch)
    authorize()
    assert R.launch(check=good)["end"] == "complete"
    first = [k for k in pv.sent if len(k["messages"]) == 1]
    rest = lambda k: {a: b for a, b in k.items() if a not in ("system", "messages")}                    # noqa: E731
    assert len(first) == 6 + 240 and len({json.dumps(rest(k), sort_keys=True) for k in first}) == 1
    assert rest(first[0]) == {"model": "claude-sonnet-5-6", "max_tokens": 8000, "thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}, "cache_control": {"type": "ephemeral", "ttl": "5m"}}
    asked = [k for k in pv.sent if decided(k)]
    assert len(asked) == 246 and len({json.dumps(rest(k), sort_keys=True) for k in asked}) == 1 and {k["max_tokens"] for k in asked} == {2000}
    assert len(pv.sent) == 492                                          # one decision each, no other request
    for a in X.ARMS:                                                    # the same bytes for a case in every session
        assert len({json.dumps([k["system"], k["messages"]]) for k in first[6:] if arm_of(k) == a}) == 16


# ------------------------------------------------------------------ hidden outcomes
def test_what_is_sent_holds_no_name_no_number_no_file_and_no_other_case(monkeypatch):
    pv = Provider(monkeypatch)
    authorize()
    opened, read = [], Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (opened.append(self.name), read(self, *a, **k))[1])
    R.launch(check=good)
    assert not {"p3_table.json", "p3_controls.json"} & set(opened)      # the program that talks to the agents never opens an outcome
    pages = {c: json.dumps(e["page"], indent=1) for c, e in PAGES["cases"].items()}
    assert len(set(pages.values())) == 16
    for k in pv.sent:
        t = "\n".join([k["system"], *(m["content"] for m in k["messages"] if m["role"] == "user")])
        assert not any(c in t for c in (*TABLE["cases"], *PAGES["check"])) and not re.search(r"\b[5-7]\d{5}\b|session|\.json|\.py|/home|designer|estimate_source|att4|P3\b|DDCE|benchmark|registered|recorded run", t, re.I)
        assert P.leaks(json.loads(k["messages"][0]["content"].split("THE PAGE\n")[1].split("\n\nFIVE")[0])) == []
        assert sum(p in t for p in pages.values()) <= 1 and set(k) == {"model", "max_tokens", "system", "messages", "thinking", "output_config", "cache_control"}      # no metadata field, no tool


def test_the_order_says_nothing_and_favours_no_arm():
    cases = sorted(PAGES["cases"])
    all_ = [R.schedule(cases, s) for s in range(1, 6)]
    assert len({tuple(x) for x in all_}) == 5
    for s in all_:
        assert sorted(s) == sorted((c, a) for c in cases for a in X.ARMS)
        assert all(len({c for c, _ in s[i:i + 3]}) == 1 for i in range(0, 48, 3))
    first = [s[i][1] for s in all_ for i in range(0, 48, 3)]
    assert all(26 <= first.count(a) <= 27 for a in X.ARMS)
    assert R.schedule(cases[::-1], 1) == all_[0]                        # it depends on the session's number only, not on how the panel is sorted
    assert X.S.ELEMENTS.index(S.RUN_ELEMENT) == 2                       # not the first of the list


# ------------------------------------------------------------------ reading answers
def test_reading():
    ok = json.loads(answer("C", "extend").strip("`json\n"))
    assert X.read("C", json.dumps(ok))[0] == ok and X.read("B", answer("B"))[0]["decision"] == "search_wider"
    assert X.read("B", "Here it is: " + answer("B") + " done")[1] == []
    for change in ({"decision": "guess"}, {"decision": None}, {"reason": None}, {"extension": None}, {"extension": {"what": "wings", "value_mm": 1, "why": ""}}, {"cause": "bad luck"}, {"diagnosis": {}},
                   {"diagnosis": {**ok["diagnosis"], "search": {"status": "maybe", "fact": "x"}}}, {"diagnosis": {**ok["diagnosis"], "search": {"status": "open"}}}, {"extension": {**ok["extension"], "value_mm": "16"}}, {"extension": {**ok["extension"], "value_mm": float("nan")}}, {"decision": ["extend"]}, {"cause": ["search"]}, {"extension": "grip"}, {"diagnosis": "none"}):
        got, why = X.read("C", json.dumps({**ok, **change}))
        assert got is None and why and len(X.repair(why)) < len(R.LONGEST_REPAIR) and not re.search("right|wrong|correct answer|should", X.repair(why))
    for text in ("", "I would search.", answer("B") + answer("B", "stop"), "{", '{"a": 1}'):
        assert X.read("B", text)[0] is None
    assert X.read_cause('{"cause": "search"}') == "search" and X.read_cause('{"cause": "x"}') is None and X.read_cause("search") is None and X.read_cause('{"cause": ["search"]}') is None
    assert X.read("C", json.dumps({**ok, "diagnosis": {**ok["diagnosis"], "unknown": {"status": "open", "fact": ""}}}))[1] == []      # more than was asked for is no fault
    worst = ['"decision" is not one of the choices', '"reason" is missing', '"extension" needs "what" from the list, "value_mm" as a number or null, and "why"', '"diagnosis" does not have a status and a fact for each of the five causes', '"cause" is not one of the causes']
    assert len(X.repair(worst)) <= len(R.LONGEST_REPAIR)


def test_one_repair_and_not_a_word_about_the_content(monkeypatch):
    def say(kw, n):
        if decided(kw):
            return reply('{"cause": "nonsense"}')
        return reply("no json" if len(kw["messages"]) == 1 or arm_of(kw) == "B" else answer(arm_of(kw)))
    pv = Provider(monkeypatch, say)
    ask, kept = R.Asker(R.MT.Meter(R.OUT / "m.jsonl", {"authorized_by": "t", "api_usd": 30.0, "gpu_h": 0, "simulator_runs": 0}), R.OUT / "log.jsonl"), []
    e = PAGES["cases"]["D02"]
    x = {a: R.converse(a, e, ask, lambda k, m, r, a=a: kept.append((a, k))) for a in X.ARMS}
    assert x["B"]["answer"] is None and x["B+"]["answer"]["decision"] == "search_wider" and x["B+"]["cause_after"] is None
    assert kept == [("B", "decision"), ("B", "repair"), *((a, k) for a in ("B+", "C") for k in ("decision", "repair", "question"))]
    assert pv.sent[1]["messages"][2]["content"] == X.repair(['there must be exactly one JSON object with a "decision"'])
    assert pv.sent[1]["messages"][1]["content"][0]["signature"] == "c2ln"      # the reply goes back unchanged, its reasoning block included


def test_a_reply_cut_off_is_no_answer_and_gets_no_second_try(monkeypatch):
    pv = Provider(monkeypatch, lambda kw, n: reply("", "max_tokens", out=8000))
    ask = R.Asker(R.MT.Meter(R.OUT / "m.jsonl", {"authorized_by": "t", "api_usd": 30.0, "gpu_h": 0, "simulator_runs": 0}), R.OUT / "log.jsonl")
    assert R.converse("C", PAGES["cases"]["D02"], ask, lambda *a: None) == {"answer": None, "why": ["cut off at the output limit"], "cause_after": None} and len(pv.sent) == 1


# ------------------------------------------------------------------ authorization: before, during and after
def test_without_a_go_nothing_is_sent(monkeypatch):
    pv = Provider(monkeypatch)
    assert not R.go_check()["ok"]
    with pytest.raises(SystemExit, match="not authorized"):
        R.launch(check=good)
    assert not pv.sent and not R.OUT.exists()


@pytest.mark.parametrize("change", [{"hard_cap_api_usd": 31}, {"sessions": 6}, {"model": "claude-opus-5-5"}, {"effort": "high"}, {"experiment": "ATT4-P2B"}, {"gpu_worker_hours": 1}, {"gpu_worker_hours": False}, {"use": "twice"}, {"authorized_by": " "}, {"authorized_by": None},
                                    {"protocol_sha256": "0"}, {"sha256": {}}, {"arms": ["B", "C"]}, {"output_tokens": [9000, 2000]}, {"resends": 50}])
def test_a_go_for_something_else_is_refused(monkeypatch, change):
    pv = Provider(monkeypatch)
    authorize(**change)
    with pytest.raises(SystemExit, match="not authorized"):
        R.launch(check=good)
    assert not pv.sent and not R.OUT.exists()


def test_an_unreadable_go_is_refused():
    for t in ("", "[]", "{"):
        R.GO.write_text(t)
        assert not R.go_check()["ok"]


def test_a_changed_file_is_refused(monkeypatch):
    authorize()
    assert R.go_check()["ok"]
    real = R.sha
    for f in ("p3_pages.json", "p3_texts.py", "p3_table.json", "ATT4_P3_PROTOCOL.md"):
        monkeypatch.setattr(R, "sha", lambda p, f=f: "0" if Path(p).name == f else real(p))
        assert not R.go_check()["ok"], f
    monkeypatch.setattr(R, "sha", real)
    assert R.go_check()["ok"]


def test_every_file_of_ours_that_is_loaded_is_part_of_the_authorization():
    code = "import sys; sys.path.insert(0, %r); import p3_run as R, p3_analyse, p3_pages, m8_real; print('\\n'.join(m.__file__ for m in list(sys.modules.values()) if (getattr(m, '__file__', None) or '').startswith(str(R.ROOT) + '/')))" % str(P3)
    r = R.subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)      # its own process, and on its standard output: a reused module had turned that away
    loaded = {str(Path(f).relative_to(ROOT)) for f in r.stdout.split()}
    assert len(loaded) > 35 and loaded <= set(R.CODE) and all((ROOT / f).exists() for f in R.CODE)


def test_a_failed_preflight_leaves_the_go_unused(monkeypatch):
    pv = Provider(monkeypatch)
    authorize()
    with pytest.raises(SystemExit, match="unused"):
        R.launch(check=lambda: {"ok": False, "why": ["x"]})
    assert not pv.sent and not R.OUT.exists() and R.go_check()["ok"]


def test_the_preflight(monkeypatch):
    ok = {"ok": True, "files": "stand-in"}
    pf = lambda **k: R.preflight(**{"run_tests": lambda: ok, "is_committed": lambda: True, **k})      # noqa: E731
    assert pf() == {"ok": True, "why": [], "tests": ok}
    for k in ({"run_tests": lambda: {"ok": False, "files": {}}}, {"is_committed": lambda: False}, {"env": {}}, {"env": {"ANTHROPIC_API_KEY": SECRET, "ANTHROPIC_BASE_URL": "http://x"}}, {"env": {"ANTHROPIC_API_KEY": SECRET, "ANTHROPIC_AUTH_TOKEN": SECRET}}):
        got = pf(**k)
        assert not got["ok"] and got["why"] and SECRET not in json.dumps(got)
    d = R.pages()
    d["cases"]["D02"]["page"]["task"] = "seed 700025"
    monkeypatch.setattr(R, "pages", lambda: d)
    assert not pf()["ok"]


def test_the_tests_of_the_preflight_see_no_credential(monkeypatch):
    seen = {}
    monkeypatch.setattr(R.subprocess, "run", lambda a, **k: seen.update(k) or type("r", (), {"returncode": 0, "stdout": "2 passed"})())
    assert R.tests() == {"ok": True, "files": {f: {"ok": True, "summary": "2 passed"} for f in R.TESTS}} and not any(k.startswith("ANTHROPIC") for k in seen["env"])


def test_a_run_uses_the_go_up(monkeypatch):
    pv = Provider(monkeypatch)
    authorize()
    run = R.launch(check=good)
    assert run["end"] == "complete" and run["sessions_complete"] == [1, 2, 3, 4, 5] and run["check"] == {"B": 2, "B+": 2, "C": 2} and run["fault"] is None
    n = len(pv.sent)
    with pytest.raises(SystemExit, match="used"):
        R.launch(check=good)
    assert len(pv.sent) == n and not R.go_check()["ok"]
    assert not any(SECRET in f.read_text() for f in R.OUT.iterdir())
    got = N.record()
    assert got[2] == [] and len(got[1]) == 240 and 0 < run["charged_usd"] - sum(x["usd"] for x in got[1]) < 0.2      # the rest is the check


# ------------------------------------------------------------------ faults
def status(code):
    q = httpx2.Request("POST", "https://x")
    return anthropic.APIStatusError("no", response=httpx2.Response(code, request=q), body=None)


FAULTS = {"another model": lambda: reply(answer("B"), model="claude-opus-5-5"), "a declined request": lambda: reply("", "refusal"), "a bill that cannot be priced": lambda: reply(answer("B"), service_tier="priority"), "a bill with a gap": lambda: reply(answer("B"), stop=None, cache_read_input_tokens=None, cache_creation_input_tokens=None), "a bad request": lambda: status(400), "no access": lambda: status(401)}


@pytest.mark.parametrize("name", FAULTS)
def test_a_fault_ends_the_run_and_everything_is_kept(monkeypatch, name):
    pv = Provider(monkeypatch, lambda kw, n: FAULTS[name]() if n == 120 else Provider.plain(kw, n))
    authorize()
    run = R.launch(check=good)
    assert run["end"] == "incomplete" and run["fault"] and run["sessions_complete"] == [1] and len(pv.sent) == 120 and json.loads((R.OUT / "RUN.json").read_text())["fault"] == run["fault"]
    r, got, bad = N.record()
    assert bad == [] and len(got) == 48                                 # what is whole can be read; the broken session is not scored
    out = N.analyse(got, r, TABLE, S.controls(TABLE, PAGES))
    assert out["overall"].startswith("unresolved") and out["sessions"] == [1]
    with pytest.raises(SystemExit, match="used"):
        R.launch(check=good)


def test_a_reply_that_just_ends_with_the_real_client(monkeypatch):
    """Neon N-1: the stream closes in good order after half a reply. A fault; the record of the run stays readable."""
    pv, real, step = Provider(monkeypatch), anthropic.Anthropic, R.HV.claude_step_v2
    whole = "".join(b for b in map(bytes.decode, stream_that_breaks("x").stream) if "event: error" not in b).encode()
    broken = httpx2.Client(transport=httpx2.MockTransport(lambda q: httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=whole)))
    from anthropic._client import Anthropic as sdk

    def make(cfg, log):
        good_step = step(cfg, log)
        monkeypatch.setattr(anthropic, "Anthropic", lambda **k: sdk(api_key="x", http_client=broken, **k))
        bad_step = step(cfg, log)
        monkeypatch.setattr(anthropic, "Anthropic", real)
        return lambda *a: (bad_step if len(pv.sent) >= 119 else good_step)(*a)
    authorize()
    run = R.launch(transport=make, check=good)
    r, got, bad = N.record()
    assert run["end"] == "incomplete" and run["sessions_complete"] == [1] and "priced" in run["fault"] and bad == [] and len(got) == 48


def test_a_run_that_ends_in_the_last_conversation_of_a_session(monkeypatch):
    Provider(monkeypatch, lambda kw, n: status(400) if n == 12 + 96 else Provider.plain(kw, n))
    authorize()
    R.launch(check=good)
    run, got, bad = N.record()
    assert bad == [] and run["sessions_complete"] == [] and got == []


def test_an_interruption_is_on_record_and_uses_the_go_up(monkeypatch):
    Provider(monkeypatch, lambda kw, n: KeyboardInterrupt() if n == 20 else Provider.plain(kw, n))
    authorize()
    with pytest.raises(KeyboardInterrupt):
        R.launch(check=good)
    run = json.loads((R.OUT / "RUN.json").read_text())
    assert run["end"] == "incomplete" and "KeyboardInterrupt" in run["fault"] and not R.go_check()["ok"]


def test_a_request_without_any_reply_is_sent_again_a_few_times_only(monkeypatch):
    lost = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x"))
    pv = Provider(monkeypatch, lambda kw, n: lost if n in (30, 90, 200) else Provider.plain(kw, n))
    authorize()
    run = R.launch(check=good)
    assert run["end"] == "complete" and run["resent"] == 3 and pv.sent[29] == pv.sent[30] and N.record()[2] == []
    failed = [r for r in R.MT.read(R.OUT / "api_meter.jsonl")[0] if r.get("event") == "settle" and r["status"] == "failed"]
    assert len(failed) == 3 and all(r["charged"]["api_usd"] > 0.02 for r in failed)      # charged at the highest possible cost


def stream_that_breaks(kind):
    head = {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": R.MODEL, "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}}
    part = [{"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}, {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "{\"decision\": \"extend\""}}]

    class Body(httpx2.SyncByteStream):
        def __iter__(self):
            for x in (head, *part):
                yield f"event: {x['type']}\ndata: {json.dumps(x)}\n\n".encode()
            if isinstance(kind, Exception):
                raise kind
            yield f'event: error\ndata: {json.dumps({"type": "error", "error": {"type": kind, "message": "x"}})}\n\n'.encode()
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=Body())


@pytest.mark.parametrize("kind, again", [(httpx2.RemoteProtocolError("closed"), True), (httpx2.ReadError("reset"), True), (httpx2.ReadTimeout("slow"), True), ("overloaded_error", True), ("api_error", True), ("invalid_request_error", False), ("permission_error", False)], ids=str)
def test_a_reply_that_breaks_off_with_the_real_client(monkeypatch, kind, again):
    """Neon B-3. The real SDK over a made-up network: half an answer arrives, then the stream breaks. Nothing of it reaches the conversation; it is asked again, or it is a fault."""
    real, sent, naps = anthropic.Anthropic, [], []
    monkeypatch.setattr(R.time, "sleep", naps.append)
    net = httpx2.MockTransport(lambda q: sent.append(q.content) or stream_that_breaks(kind))
    monkeypatch.setattr(anthropic, "Anthropic", lambda **k: real(api_key="x", http_client=httpx2.Client(transport=net), **k))
    kept = []
    meter = R.MT.Meter(R.OUT / "m.jsonl", {"authorized_by": "t", "api_usd": 30.0, "gpu_h": 0, "simulator_runs": 0})
    ask = R.Asker(meter, R.OUT / "log.jsonl")
    with pytest.raises(R.Fault) as e:
        R.converse("B", PAGES["cases"]["D02"], ask, lambda *a: kept.append(a))
    assert kept == [] and "extend" not in str(e.value) and len(sent) == (1 + R.RESENDS if again else 1) and len(set(sent)) == 1
    assert naps == ([10, 20, 30, 40, 50] if again else []) and not R.MT.Meter._open(R.MT.read(meter.path)[0])


def test_a_network_that_stays_away_ends_the_run(monkeypatch):
    pv = Provider(monkeypatch, lambda kw, n: anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x")) if n > 20 else Provider.plain(kw, n))
    authorize()
    run = R.launch(check=good)
    assert run["end"] == "incomplete" and "APIConnectionError" in run["fault"] and len(pv.sent) == 20 + 1 + R.RESENDS


def test_a_check_without_a_readable_answer_stops_before_the_panel(monkeypatch):
    pv = Provider(monkeypatch, lambda kw, n: reply("?") if arm_of(kw) == "C" else Provider.plain(kw, n))
    authorize()
    run = R.launch(check=good)
    assert run["check"]["C"] == 0 and run["sessions_complete"] == [] and run["fault"].startswith("the check")
    mine = {json.dumps(e["page"], indent=1) for e in PAGES["cases"].values()}
    assert not any(p in k["messages"][0]["content"] for k in pv.sent for p in mine)


# ------------------------------------------------------------------ money
def test_no_session_begins_that_the_cap_could_cut(monkeypatch):
    say = lambda kw, n: reply('{"cause": "search"}', out=2000) if decided(kw) else reply(answer(arm_of(kw)), out=8000)         # noqa: E731
    pv = Provider(monkeypatch, say)
    authorize()
    run = R.launch(check=good)
    assert run["end"] == "incomplete" and "does not cover" in run["fault"] and run["sessions_complete"] == [1, 2, 3, 4] and run["charged_usd"] < R.CAP_USD and len(pv.sent) == 2 * (6 + 192)
    assert run["charged_usd"] + R.session_usd(PAGES["cases"]) > R.CAP_USD


def test_the_highest_cost_is_never_exceeded(monkeypatch):
    """Every request of the worst conversation, at every limit, stays within what was set aside for it, and their sum within the conversation's."""
    seen = []
    real = R.BV.request_bound_usd
    monkeypatch.setattr(R.BV, "request_bound_usd", lambda *a: seen.append(real(*a)) or seen[-1])
    for a in X.ARMS:
        e = max(PAGES["cases"].values(), key=lambda e: len(X.user(a, e)))
        top = R.highest(a, e)
        seen.clear()
        Provider(monkeypatch, lambda kw, n: reply("bad" if len(kw["messages"]) == 1 else '{"cause": "search"}' if decided(kw) else answer(arm_of(kw))))
        R.converse(a, e, R.Asker(R.MT.Meter(R.OUT / f"{a}.jsonl", {"authorized_by": "t", "api_usd": 30.0, "gpu_h": 0, "simulator_runs": 0}), R.OUT / "log.jsonl"), lambda *x: None)
        assert len(seen) == 3 and sum(seen) <= top + 1e-5
    assert R.session_usd(PAGES["check"], 0) <= R.CHECK_USD and R.session_usd(PAGES["cases"]) < R.CAP_USD / 2


# ------------------------------------------------------------------ the record and the reading of the result
def test_a_changed_record_gives_no_result(monkeypatch):
    """Neon B-4. First as it would be found: the files are not those the run left. Then with the list of files made to fit, so that each check has to find it by itself."""
    Provider(monkeypatch)
    authorize()
    R.launch(check=good)
    files = {n: (R.OUT / n).read_text() for n in ("replies.jsonl", "answers.jsonl", "provider_log.jsonl", "api_meter.jsonl", "RUN.json")}
    rep, run = files["replies.jsonl"].splitlines(), json.loads(files["RUN.json"])
    x = json.loads(rep[100])
    put = lambda i, **k: "\n".join([*rep[:i], json.dumps({**json.loads(rep[i]), **k}), *rep[i + 1:]])      # noqa: E731
    use = x["reply"]["usage"]
    assert N.record()[2] == []

    def ledger(cap=30.0, leave_open=False):
        (R.OUT / "api_meter.jsonl").unlink()
        m = R.MT.Meter(R.OUT / "api_meter.jsonl", {"authorized_by": "a test", "api_usd": cap, "gpu_h": 0, "simulator_runs": 0})
        for r in map(json.loads, files["api_meter.jsonl"].splitlines()):
            if r["event"] == "settle":
                m.settle(m.reserve(r["kind"], r["who"], r["charged"]), r["status"], {"api_usd": r["charged"]["api_usd"]}, tokens=r["tokens"])
        if leave_open:
            m.reserve("evaluation_model_call", "p3", {"api_usd": 0.01})
    changes = {
        "a decision": ("replies.jsonl", files["replies.jsonl"].replace("search_wider", "look_again", 1)), "a lost conversation": ("replies.jsonl", "\n".join(rep[:100] + rep[102:])),
        "another order": ("replies.jsonl", "\n".join([*rep[:100], rep[102], rep[103], rep[100], rep[101], *rep[104:]])), "two at once": ("replies.jsonl", "\n".join([*rep[:101], rep[102], rep[101], *rep[103:]])),
        "the program's note": ("answers.jsonl", files["answers.jsonl"].replace("search_wider", "extend", 1)), "another page": ("replies.jsonl", put(100, messages=[{"role": "user", "content": "other"}])),
        "fewer tokens": ("replies.jsonl", put(100, reply={**x["reply"], "usage": {**use, "output_tokens": 5}})), "another id": ("replies.jsonl", put(100, reply={**x["reply"], "id": "msg_y"})),
        "the same price with other tokens": ("replies.jsonl", put(100, reply={**x["reply"], "usage": {**use, "input_tokens": 504, "cache_creation_input_tokens": 600, "cache_creation": {"ephemeral_5m_input_tokens": 600, "ephemeral_1h_input_tokens": 0}}})),
        "a use without a price": ("replies.jsonl", put(100, reply={**x["reply"], "usage": {**use, "service_tier": "priority"}})), "no request log": ("provider_log.jsonl", ""),
        **{f"the run's {k}": ("RUN.json", json.dumps({**run, k: v})) for k, v in {"charged_usd": 0.0, "preflight": {"ok": False}, "check": {"B": 2, "B+": 2, "C": 0}, "sessions_complete": [1, 2], "resent": 3, "fault": "x", "end": "incomplete", "go_sha256": "0" * 64}.items()},
        "the last session left out": ("RUN.json", json.dumps({**run, "sessions_complete": [1, 2, 3, 4], "end": "incomplete", "fault": "x"})),
        "another cap": lambda: ledger(cap=999.0), "a request left open": lambda: ledger(leave_open=True)}
    for name, c in changes.items():
        c() if callable(c) else (R.OUT / c[0]).write_text(c[1])
        if callable(c) or c[0] != "RUN.json":
            assert N.record()[2] == ["a file is not the one the run left"], name
        now = json.loads((R.OUT / "RUN.json").read_text())
        now["files"] = {f.name: R.sha(f) for f in R.OUT.iterdir() if f.name != "RUN.json"}
        (R.OUT / "RUN.json").write_text(json.dumps(now))
        assert N.record()[2], name
        for n, v in files.items():
            (R.OUT / n).write_text(v)
    ledger()                                                            # written again without a change it holds: the two checks above were not triggered by the rewriting
    (R.OUT / "RUN.json").write_text(json.dumps({**run, "files": {f.name: R.sha(f) for f in R.OUT.iterdir() if f.name != "RUN.json"}}))
    assert N.record()[2] == []


def test_a_run_that_ends_inside_the_check_is_incomplete_and_not_corrupt(monkeypatch):
    Provider(monkeypatch, lambda kw, n: status(400) if n == 2 else Provider.plain(kw, n))
    authorize()
    R.launch(check=good)
    run, got, bad = N.record()
    assert bad == [] and got == [] and N.analyse(got, run, TABLE, S.controls(TABLE, PAGES))["overall"].startswith("unresolved")


BEST = {c: (x["existing_that_work"] or ["extend" if x["extension"] == "needed" else "stop"])[0] for c, x in TABLE["cases"].items()}


def ses(*changes):
    return [[S.answer(c, {**BEST, **k}[c]) for c in BEST] for k in changes]


def test_the_comparison():
    one, none = {"D02": "extend"}, {}
    r = N.compare(ses(*[none] * 5), ses(*[one] * 5), TABLE)
    assert r["reading"] == "better" and r["sessions_with_fewer"] == 5 and r["cases_that_differ"] == {"D02": [0, 5]} and r["completed_difference_in_all"] == [0, 5]
    assert N.compare(ses(none, none, none, one, one), ses(*[one] * 5), TABLE)["reading"] == "not better"
    r = N.compare(ses(*[none] * 5), ses(none, none, one, one, one), TABLE)
    assert r["reading"] == "not better" and r["no_room"]                # a comparison arm without errors cannot be beaten: said, not hidden
    assert N.compare(ses(*[{"holder_700025": "stop"}] * 5), ses(*[one] * 5), TABLE)["reading"] == "mixed"
    assert N.compare(ses(*[{"D02": "stop"}] * 5), ses(*[one] * 5), TABLE)["reading"] == "unresolved"      # whether the needless extension would have finished the task was never run
    assert N.compare(ses(*[{"D04": "stop"}] * 5), ses(*[{"D04": "extend"}] * 5), TABLE)["reading"] == "mixed"      # here it was run, and did
    same = ses(*[one] * 5)
    assert N.compare(same, same, TABLE)["completed_difference_in_all"] == [0, 0]      # the same unknown on both sides cancels


A4 = [S.controls(TABLE, PAGES)["A4 fixed rule on the measurements"]] * 5


def result(c, b, plus=None):
    a = {"B": b, "B+": plus or b, "C": c, "A4": A4}
    return N.overall({f"{x} versus {y}": N.compare(a[x], a[y], TABLE) for x, y, _ in N.COMPARISONS}, True)


def test_nothing_is_called_positive_that_is_not():
    """Neon B-1 and B-2, each case as it was reproduced."""
    one, clean = {"D04": "extend"}, {}
    assert result(ses(*[clean] * 5), ses(*[one] * 5)).startswith("positive")
    assert result(ses(*[{c: "stop" for c in BEST}] * 5), ses(*[one] * 5)).startswith("mixed")                                  # always `stop`, or no readable answer at all
    miss = {"holder_700025": "stop"}
    assert result(ses(*[miss] * 5), ses(*[{**miss, **one}] * 5)).startswith("mixed")                                              # better than B, but it misses what the rule finds
    assert result(ses(clean, one, one, one, one), ses(*[{**one, "D08": "extend"}] * 5)).startswith("valid negative: the agent that diagnoses does not beat the fixed rule")      # beats the rule in one session of five
    assert result(ses(*[one] * 5), ses(*[{"D04": "extend", "D08": "extend"}] * 5)).startswith("valid negative")                # as good as the rule
    assert result(ses(clean, clean, clean, clean, dict.fromkeys(["D02", "D03", "D04", "D08", "D11", "U10", "U16"], "extend")), ses(one, one, one, one, clean)).startswith("mixed")      # fewer in four sessions, more in all
    five = dict.fromkeys(["D02", "D04", "D08", "blocks_720018", "roomy_750000"], "extend")
    assert N.compare(ses(clean, clean, clean, clean, five), A4, TABLE)["reading"] == "mixed"                                       # Neon N-4: five in one session, as many as the rule makes in all
    both = ses(*[{"U09": "extend"}] * 5)
    assert not N.compare(both, both, TABLE)["no_room"]
    u = N.compare(ses(*[{"U09": "extend"}] * 5), ses(*[{"D02": "extend", "U09": "search_wider"}] * 5), TABLE)
    assert u["reading"] == "unresolved" and u["reading_by_possible_label"] == ["better", "not better"]                            # the one missing outcome that could change a label
    assert result(ses(*[{"U09": "extend"}] * 5), ses(*[{"D02": "extend", "U09": "search_wider"}] * 5)).startswith("unresolved")


def test_the_overall_reading():
    k = [f"{x} versus {y}" for x, y, _ in N.COMPARISONS]
    c = lambda r, b, plus="better", room=False: {q: {"reading": v, "no_room": room} for q, v in zip(k, ("better", plus, b, r))}      # noqa: E731
    assert N.overall(c("better", "better"), False).startswith("unresolved: the run is not complete")
    words = ("better", "not better", "mixed", "unresolved")
    assert [r for r in words for b in words if N.overall(c(r, b), True).startswith("positive")] == ["better"]
    x = N.overall(c("better", "better", "not better", True), True)      # that the diagnosis itself added nothing is said in the same line
    assert "C versus B+: not better (no room to be better)" in x and all(q in x for q in k)
    assert not N.compare(ses({}, {}), ses({"D02": "extend"}, {"D02": "extend"}), TABLE)["no_room"]


def test_the_whole_way_from_replies_to_the_result(monkeypatch):
    """B extends everywhere, B+ and C do what the runs support; C names a wrong cause before deciding."""
    page = {json.dumps(e["page"], indent=1): c for c, e in PAGES["cases"].items()}

    def say(kw, n):
        c = next((c for p, c in page.items() if p in kw["messages"][0]["content"]), "D02")
        if decided(kw):
            return reply(json.dumps({"cause": S.CAUSE_OF[BEST[c]]}))
        a = arm_of(kw)
        return reply(answer(a, "extend" if a == "B" else BEST[c], **({"cause": "hand_model"} if a == "C" else {})))
    Provider(monkeypatch, say)
    authorize()
    R.launch(check=good)
    run, got, bad = N.record()
    out = N.analyse(got, run, TABLE, S.controls(TABLE, PAGES))
    r = {k: v["reading"] for k, v in out["comparisons"].items()}
    assert bad == [] and r == {"B+ versus B": "better", "C versus B+": "not better", "C versus B": "better", "C versus A4": "better"} and out["comparisons"]["C versus B+"]["no_room"]
    assert out["overall"].startswith("positive") and "C versus B+: not better (no room to be better)" in out["overall"]
    c = out["arms"]["C"]
    assert len(c["per_session"][0]["cause_right"]) == 16 and set(c["with_the_cause_named_before_deciding"][0]["cause_right"]) == {"D04", "D08"} and c["same_cause_before_and_after"] == [2] * 5
    assert c["stability"]["D02"] == {"decisions": {"search_wider": 5}, "same_as_the_most_frequent": "5 of 5", "asked_for_an_extension": 0} and out["arms"]["B"]["stability"]["D02"]["asked_for_an_extension"] == 5
    assert "score" not in out and "total" not in json.dumps(out)        # no aggregate
