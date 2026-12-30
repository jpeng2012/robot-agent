"""SCALE001-M10 C1 acquisition, user turn 25 (after the m10c1_acq1 provider failure): the request prefix is append-only.
Every test drives the PRODUCTION request path - m10_acq.Session, the real meter step (m10_c1.acq_step), the real
transport (acquisition_harness_v2.claude_step_v2) and the real anthropic SDK - against a STRICT mocked Messages API
(tests/m10_strict_provider.py) that rejects a moved, changed or rebound thinking block exactly as the provider did,
and, stricter than the provider, any change of the system text, the tool definitions or an earlier message. The
version that failed (m10-c1-acquisition/3, commit 7efbde0, the bytes pinned in the consumed authorization) is run
against the same mock and reproduces the failure. CPU only: no provider call, no simulator."""
import hashlib
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import acquisition_harness_v2 as H  # noqa: E402
import m10_acq as Q  # noqa: E402
import m10_c1 as C  # noqa: E402
import m10_strict_provider as SP  # noqa: E402
import m8_meter as MT  # noqa: E402

_spec = importlib.util.spec_from_file_location("acqt", ROOT / "tests" / "test_scale001_m10_acq.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
EDIT = T.EDIT
READ = [("tool", "list_experiences", {})]
SUB = [("thinking", "submit"), ("tool", "submit_candidate", {"base": "baseline", "hypothesis": "h", "edits": EDIT})]
FIN = [("tool", "finish", {"choice": "none", "rationale": "r"})]
CONSUMED = ROOT / "docs/scale001/m10/c1/authorizations/c1_acq1_m10c1_acq1.json"
RESULTS = ROOT / "docs/scale001/m10/c1/c1_acq1_results.json"


def old_module():
    """m10_acq.py as the failed session ran it: commit 7efbde0, checked against the hash in the consumed authorization."""
    p = subprocess.run(["git", "show", "7efbde0:m10_acq.py"], cwd=ROOT, capture_output=True)
    if p.returncode:
        pytest.skip("git history with commit 7efbde0 is not available")
    assert hashlib.sha256(p.stdout).hexdigest() == json.loads(CONSUMED.read_text())["modules_sha256"]["m10_acq.py"]
    mod = types.ModuleType("m10_acq_v3")
    mod.__file__ = str(ROOT / "m10_acq.py")
    exec(compile(p.stdout, "m10_acq.py@7efbde0", "exec"), mod.__dict__)
    assert mod.VERSION == "m10-c1-acquisition/3"
    return mod


def mode_seen(body):
    """What a compliant model knows: the last harness note in the conversation (none: every tool runs)."""
    mode = "full"
    for m in body["messages"]:
        for blk in m["content"] if isinstance(m["content"], list) else []:
            for k, t in Q.MODE_NOTICE.items():
                if blk.get("type") == "text" and blk.get("text") == t:
                    mode = k
    return mode


def compliant(full_steps, sub_steps):
    """A model that reads, then submits when the note says submit-only, then finishes."""
    full_steps, sub_steps = list(full_steps), list(sub_steps)

    def answer(n, body):
        if mode_seen(body) == "submit_only":
            return sub_steps.pop(0) if sub_steps else FIN
        return full_steps.pop(0) if full_steps else FIN
    return answer


class CountingStore(T.FakeStore):
    def __init__(self):
        super().__init__()
        self.reads = 0

    def index(self):
        self.reads += 1
        return {"experiences": [{"id": "exp_1", "pad": "y" * 3000}]}

    def summary(self, eid):
        self.reads += 1
        return {"id": eid}

    def phase(self, *a):
        self.reads += 1
        return {}

    def compare(self, ids):
        self.reads += 1
        return {}

    def keyframes(self, *a):
        self.reads += 1
        return {}, []

    def release(self, text):
        return text


def score(k, src):
    return {"root": None, "episodes": [C.feedback_line({"id": f"exp_{k:02d}{i:014d}", "inserted": i > 1, "safety_eligible": True}, True, False,
                                                       {"peak_force_band": "below_15N", "controller_claim": "completed" if i > 1 else "failed",
                                                        "end_reason": "seated_estimate" if i > 1 else "prepress_jam"}) for i in range(6)], "halt": None, "halt_class": None}


def run(tmp_path, monkeypatch, script, mod=Q, store=None, cfg=None, usage=None, kick="Begin.", admit=None):
    """One session on the production request path against the strict server; returns (record, server, admit calls)."""
    srv = SP.install(monkeypatch, SP.StrictServer(script, usage))
    c = {**mod.CFG, **(cfg or {})}
    meter = MT.Meter(tmp_path / "api_meter.jsonl", {"authorized_by": "user (cpu test stand-in)", "api_usd": c["max_cost_usd"], "gpu_h": 0.0, "simulator_runs": 0}, disk_paths=[tmp_path])
    step = C.acq_step(meter, c, H.claude_step_v2(c, tmp_path / "provider_log.jsonl"))
    calls = []

    def adm(files, work):
        calls.append(work)
        return (admit or (lambda f, w: {"admitted": True, "stage": "behaviour", "refusals": []}))(files, work)
    s = mod.Session(tmp_path / "session", store if store is not None else CountingStore(), score, step, cfg=cfg, admit=adm)
    rec = s.run(kick)
    return rec, srv, calls, meter


def notes(body):
    return [(i, j, b["text"]) for i, m in enumerate(body["messages"]) if isinstance(m["content"], list)
            for j, b in enumerate(m["content"]) if b.get("type") == "text" and b["text"] in Q.MODE_NOTICE.values()]


# ------------------------------------------------------------------ the strict mock itself: it is not a mock that accepts everything
def test_the_strict_mock_rejects_every_prefix_mutation_and_accepts_an_exact_echo(tmp_path, monkeypatch):
    srv = SP.install(monkeypatch, SP.StrictServer([[("thinking", "a"), ("redacted",), ("tool", "list_experiences", {})]] + [[("text", "ok")]] * 8))
    step = H.claude_step_v2(Q.CFG, tmp_path / "log.jsonl")
    plan = {"max_tokens": Q.CFG["max_tokens"], "ttl": "1h", "bound_usd": 1.0}
    m = [{"role": "user", "content": "q"}]
    r = step("S", m, Q.TOOLS, plan)
    tid = [b.id for b in r.content if b.type == "tool_use"]
    m += [{"role": "assistant", "content": r.content}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid[0], "content": "x"}]}]
    import anthropic

    def rejected(system, msgs, tools, match):
        with pytest.raises(anthropic.BadRequestError, match=match):
            step(system, msgs, tools, plan)
    rejected("S", m, [t for t in Q.TOOLS if t["name"] in Q.SUBMIT_ONLY], r"messages\.1\.content\.0: Invalid `signature` in `thinking` block\. The block is bound to a different conversation")
    rejected("S2", m, Q.TOOLS, r"messages\.1\.content\.0: Invalid `signature`")
    rejected("S", [{"role": "user", "content": "q2"}] + m[1:], Q.TOOLS, "bound to a different conversation")
    t = r.content[0].model_dump()
    rejected("S", [m[0], {"role": "assistant", "content": [{**t, "thinking": "edited"}] + list(r.content[1:])}, m[2]], Q.TOOLS, "bound to a different conversation")
    rejected("S", [m[0], {"role": "assistant", "content": [r.content[1], r.content[0], r.content[2]]}, m[2]], Q.TOOLS, "bound to a different conversation")   # moved
    rejected("S", [m[0], {"role": "assistant", "content": list(r.content)}, {"role": "user", "content": [{"type": "text", "text": "x"}, *m[2]["content"]]}], Q.TOOLS, "tool_result blocks must come first")
    rejected("S", m, [dict(Q.TOOLS[0], description="changed")] + Q.TOOLS[1:], "bound to a different conversation")
    assert len(srv.rejected) == 7
    assert step("S", m, Q.TOOLS, plan).content[0].text == "ok"                                         # the exact echo is accepted
    m += [{"role": "assistant", "content": srv.responses[-1]}, {"role": "user", "content": "next"}]
    rejected("S", [m[0], m[1], {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid[0], "content": "changed"}]}] + m[3:], Q.TOOLS, r"strict mock: messages\.2 differs")


# ------------------------------------------------------------------ the original failure, reproduced on the old code; the new code passes
def test_the_old_implementation_fails_at_its_first_mode_switch_with_the_providers_error(tmp_path, monkeypatch):
    old = old_module()
    rec, srv, _, _ = run(tmp_path, monkeypatch, [[("thinking", "plan"), *READ]] * 4, mod=old, cfg={"max_requests": 4, "max_cost_usd": 50.0})
    assert [r["plan"]["mode"] for r in rec["requests"]] == ["full", "submit_only"]
    assert rec["end_class"] == "provider_failure" and rec["end"] == "provider request 2 failed (BadRequestError); charged at its bound"
    assert srv.rejected == ["messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation. Remove the block, "
                            "or set `thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\"."]
    assert [t["name"] for t in srv.bodies[1]["tools"]] == list(Q.SUBMIT_ONLY)                           # the old line 383: the tool list changed


def test_the_new_implementation_passes_the_same_switch_with_identical_tools(tmp_path, monkeypatch):
    rec, srv, _, _ = run(tmp_path, monkeypatch, compliant([[("thinking", "plan"), *READ]], [SUB]), cfg={"max_requests": 4, "max_cost_usd": 50.0})
    assert srv.rejected == [] and [r["plan"]["mode"] for r in rec["requests"]][:2] == ["full", "submit_only"]
    assert rec["end"] == "finished by the agent" and rec["scored"] >= 1


REAL = all((C.OUT / c / "experience" / "manifest.json").is_file() for c in C.ACQ_COLLECTIONS)
R1 = [("thinking", "retrieval plan"), ("tool", "experience_summary", {"id": "exp_0f9927bf963d889b"}), ("tool", "experience_summary", {"id": "exp_806ec33ce1627ec6"}),
      ("tool", "inspect_phase", {"id": "exp_0f9927bf963d889b", "phase": "P4"}), ("tool", "inspect_phase", {"id": "exp_806ec33ce1627ec6", "phase": "P4"}),
      ("tool", "inspect_phase", {"id": "exp_0f9927bf963d889b", "phase": "P3"}), ("tool", "inspect_phase", {"id": "exp_15fae390e24847a3", "phase": "P4"})]
U1 = {"input_tokens": 4, "output_tokens": 513, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 24801,
      "cache_creation": {"ephemeral_1h_input_tokens": 24801, "ephemeral_5m_input_tokens": 0}}


@pytest.mark.skipif(not REAL, reason="the archived C1 collections are not on this machine")
def test_the_m10c1_acq1_session_is_reproduced_exactly_on_the_old_code_and_passes_on_the_new(tmp_path, monkeypatch):
    """The real first message and store, the agent's six retrieval calls and the provider's usage for request 1 (from the
    archived record): the old code switches to submit-only at request 2, drops six tools and is rejected with the
    provider's message at messages.1.content.0, charged $0.208684 + the bound; the new code sends the same request with
    the full tool list and the mode note, and it is accepted."""
    res = json.loads(RESULTS.read_text())
    inp, bad = C.acq_inputs(",".join(C.ACQ_COLLECTIONS))
    assert not bad
    old = old_module()
    rec, srv, _, _ = run(tmp_path / "old", monkeypatch, [R1, FIN], mod=old, store=inp["store"], usage=U1, kick=inp["kickoff"])
    r1, r2 = rec["requests"]
    assert r1["response"]["charged_usd"] == res["requests"][0]["charged_usd"] == 0.208684 and r1["result_batch_chars"] == res["requests"][0]["result_batch_chars"] == 33344
    assert r2["plan"]["mode"] == "submit_only" and r2["error"] == "BadRequestError" and rec["end"] == res["end"]
    assert srv.rejected[0].startswith("messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation.")
    assert srv.rejected[0][:120] == res["requests"][1]["provider_message"][:120]
    # 36,419 in the archive. Everything else is byte-identical (same first message, store results, tool ids of the real length,
    # batch 33,344); the one unknown is the real thinking block (64 thinking tokens; its text and signature were not logged),
    # which is longer than the mock's 81 characters: the gap is 432 estimate units = 1,080 characters
    assert 0 < 36419 - r2["plan"]["est_prompt_tokens"] <= 450
    assert rec["cost_usd"] == pytest.approx(0.208684 + r2["plan"]["bound_usd"], abs=1e-6)
    inp, _ = C.acq_inputs(",".join(C.ACQ_COLLECTIONS))
    rec, srv, adm, _ = run(tmp_path / "new", monkeypatch, [R1, [("thinking", "more"), ("tool", "inspect_phase", {"id": "exp_0f9927bf963d889b", "phase": "P5"}), *FIN]],
                           store=inp["store"], usage=U1, kick=inp["kickoff"])
    assert srv.rejected == [] and [r["plan"]["mode"] for r in rec["requests"]] == ["full", "submit_only"] and rec["end"] == "finished by the agent"
    assert srv.bodies[0]["tools"] == srv.bodies[1]["tools"] == json.loads(json.dumps(Q.TOOLS)) and srv.bodies[0]["system"] == srv.bodies[1]["system"]
    assert notes(srv.bodies[1]) == [(2, 6, Q.MODE_NOTICE["submit_only"])]                                # after the six tool results of the unsent message
    logs = [json.loads(x) for x in (tmp_path / "new" / "session" / "journal.jsonl").read_text().splitlines()]
    r2_tools = [x for x in logs if x["kind"] == "tool" and x["request"] == 2]                            # finish is recorded in rec["finish"], not as a tool row
    assert [x["is_error"] for x in r2_tools] == [True] and r2_tools[0]["result"].startswith("Refused: this request is in submit-only mode") and rec["finish"]["request"] == 2


# ------------------------------------------------------------------ B1, B2: the mode switch keeps the tool list; the serialized prefix is append-only
def test_full_to_submit_only_and_back_keeps_the_identical_tool_definitions_and_an_append_only_prefix(tmp_path, monkeypatch):
    rec, srv, _, _ = run(tmp_path, monkeypatch, compliant([[("thinking", "r"), *READ]] * 3, [SUB, SUB]), cfg={"max_requests": 6, "max_cost_usd": 50.0})
    modes = [r["plan"]["mode"] for r in rec["requests"]]
    assert modes == ["full", "full", "full", "submit_only", "submit_only", "full"] and rec["scored"] == 2 and srv.rejected == []
    tools = json.loads(json.dumps(Q.TOOLS))
    assert all(b["tools"] == tools and b["system"] == Q.SYSTEM for b in srv.bodies)                       # B1: identical definitions on every request
    for k in range(1, len(srv.bodies)):                                                                     # B2: every request repeats the previous one and its response
        prev, cur = srv.bodies[k - 1]["messages"], srv.bodies[k]["messages"]
        assert json.dumps(cur[:len(prev) + 1], sort_keys=True) == json.dumps(prev + [{"role": "assistant", "content": srv.responses[k - 1]}], sort_keys=True)
    assert [n[2] for n in notes(srv.bodies[-1])] == [Q.MODE_NOTICE["submit_only"], Q.MODE_NOTICE["full"]]   # told at each change, never repeated or edited
    assert [rec["requests"][i]["plan"]["notice"] for i in range(6)] == [None, None, None, Q.MODE_NOTICE["submit_only"], None, Q.MODE_NOTICE["full"]]


# ------------------------------------------------------------------ B3: thinking and redacted_thinking blocks go back exactly as received
def test_thinking_and_redacted_thinking_blocks_are_sent_back_exactly_in_place(tmp_path, monkeypatch):
    r1 = [("thinking", "first"), ("redacted",), ("text", "reading"), ("tool", "list_experiences", {}), ("thinking", ""), ("redacted",), ("tool", "experience_summary", {"id": "exp_1"})]
    rec, srv, _, _ = run(tmp_path, monkeypatch, compliant([r1, [("redacted",), ("thinking", "again"), *READ]], [SUB]), cfg={"max_requests": 5, "max_cost_usd": 50.0})
    assert srv.rejected == [] and len(srv.bodies) >= 3
    last = srv.bodies[-1]["messages"]
    sent = [m["content"] for m in last if m["role"] == "assistant"]
    assert sent == srv.responses[:len(sent)]                                                                # every block, every field, every position
    assert all(set(b) == ({"type", "thinking", "signature"} if b["type"] == "thinking" else {"type", "data"}) for c in sent for b in c if "thinking" in b["type"])
    assert sum(b["type"] == "redacted_thinking" for c in sent for b in c) == 3 and any(b.get("thinking") == "" for c in sent for b in c)


# ------------------------------------------------------------------ B4: tool results first, in tool_use order, ids matched
def test_tool_results_come_first_in_call_order_with_their_ids_even_when_the_submit_is_run_first(tmp_path, monkeypatch):
    mixed = [("thinking", "t"), ("tool", "list_experiences", {}), SUB[1], ("tool", "experience_summary", {"id": "exp_1"}), ("tool", "finish", {"choice": "none", "rationale": "r"})]
    rec, srv, _, _ = run(tmp_path, monkeypatch, [mixed, FIN], cfg={"max_requests": 8, "max_cost_usd": 50.0})
    assert srv.rejected == [] and rec["scored"] == 1
    ids = [b["id"] for b in srv.responses[0] if b["type"] == "tool_use"]
    user = srv.bodies[1]["messages"][2]["content"]
    assert [b["tool_use_id"] for b in user[:len(ids)]] == ids and all(b["type"] == "tool_result" for b in user[:len(ids)])
    assert all(b["type"] == "text" for b in user[len(ids):])                                               # only a mode note may follow
    assert '"candidate": 1' in user[1]["content"] and "Not finished" in user[3]["content"]                # the submit's feedback in its own slot; finish deferred


# ------------------------------------------------------------------ B5: submit-only is enforced by the harness, whatever the model calls
def test_retrieval_and_check_calls_in_submit_only_mode_are_refused_by_the_harness_and_touch_nothing(tmp_path, monkeypatch):
    st = CountingStore()
    greedy = [("tool", "list_experiences", {}), ("tool", "experience_summary", {"id": "exp_1"}), ("tool", "inspect_phase", {"id": "exp_1", "phase": "P4"}),
              ("tool", "compare_experiences", {"ids": ["exp_1"]}), ("tool", "view_keyframes", {"id": "exp_1"}),
              ("tool", "check_candidate", {"base": "baseline", "edits": EDIT})]
    rec, srv, adm, _ = run(tmp_path, monkeypatch, [READ, greedy, greedy, FIN], store=st, cfg={"max_requests": 4, "max_cost_usd": 50.0})
    assert [r["plan"]["mode"] for r in rec["requests"]] == ["full", "submit_only", "submit_only", "submit_only"] and srv.rejected == []
    assert st.reads == 1 and adm == [] and rec["checks"] == []                                             # only the full-mode read ran
    res = [b for m in srv.bodies[-1]["messages"][3:] if m["role"] == "user" for b in m["content"] if b.get("type") == "tool_result"]
    assert len(res) == 12 and all(b.get("is_error") and b["content"].startswith("Refused: this request is in submit-only mode") for b in res)
    assert rec["end"] == "finished by the agent" and rec["requests"][1]["response"] and rec["requests"][2]["response"]   # each refused request still used a request


# ------------------------------------------------------------------ B6: budget accounting with the full tool list
def test_every_bound_covers_the_full_tool_list_and_the_meter_reserves_exactly_that_bound(tmp_path, monkeypatch):
    rec, srv, _, meter = run(tmp_path, monkeypatch, compliant([[("thinking", "r"), *READ]] * 12, [SUB, SUB, FIN]),
                             usage="cold", kick=Q.KICKOFF + "x" * 8000)
    assert srv.rejected == [] and rec["scored"] == 2 and rec["exposure"]["every_scored_result_received"]
    rows, _ = MT.read(meter.path)
    assert [r["bound"]["api_usd"] for r in rows if r["event"] == "reserve"] == [q["plan"]["bound_usd"] for q in rec["requests"]]
    for b, q in zip(srv.bodies, rec["requests"]):
        sent_chars = len(b["system"]) + len(json.dumps(b["tools"])) + len(json.dumps(b["messages"]))
        assert q["plan"]["est_prompt_tokens"] >= int(sent_chars / Q.BV.CHARS_PER_TOKEN)                      # the full list is inside every estimate
        assert q["plan"]["bound_usd"] >= q["response"]["charged_usd"] - 1e-9
    assert rec["cost_usd"] <= Q.CFG["max_cost_usd"] + 1e-9 and rec["billing_halt"] is None


# ------------------------------------------------------------------ B7: the feedback reservation under the revised request sizes
def test_each_scored_candidates_feedback_request_fits_its_reservation_with_the_full_tools_and_the_note(tmp_path, monkeypatch):
    rec, srv, _, _ = run(tmp_path, monkeypatch, compliant([[("thinking", "r"), *READ]] * 12, [SUB, SUB, FIN]), usage="cold", kick=Q.KICKOFF + "x" * 8000)
    assert srv.rejected == [] and rec["scored"] == 2 and rec["exposure"]["received"] == 2
    for res in [r for r in rec["reservations"] if r["allowed"]]:
        nxt = rec["requests"][res["request"]]                                                               # the request that carried this feedback
        assert res["next_prompt_tokens_bound"] >= nxt["plan"]["est_prompt_tokens"]
        assert res["reserved_for_the_feedback_request_usd"] >= nxt["plan"]["bound_usd"] - 1e-6
    assert Q.NOTICE_CHARS >= max(len(json.dumps({"type": "text", "text": t})) + 2 for t in Q.MODE_NOTICE.values())


# ------------------------------------------------------------------ D: the paid smoke test, CPU side only
def test_the_smoke_test_passes_on_the_strict_mock_and_refuses_to_run_without_its_own_authorization(tmp_path, monkeypatch):
    import m10_acq_smoke as S
    rep = S.dry_run(tmp_path / "dry.json")
    assert rep["verdict"] == "PASS" and rep["strict_mock_rejections"] == [] and rep["modes"] == ["full", "submit_only"]
    assert sum(rep["cold_bounds_usd"]) <= S.CAPS["api_usd_cap"] and rep["meter_total"]["model_calls"] == 2 and rep["meter_total"]["simulator_runs"] == 0
    assert S.CFG["model"] == Q.CFG["model"] and S.CFG["effort"] == Q.CFG["effort"] and S.CFG["ttl"] == Q.CFG["ttl"]
    monkeypatch.setattr(S, "AUTH", tmp_path / "none.json")
    monkeypatch.setattr(C, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit, match="no c1_smoke1 authorization record"):
        S.run("m10c1_smoke1")
    a = {**S.request(), "authorized": True, "authorized_by": "user (cpu test stand-in)", "prices_verified_on": "2026-12-09", "api_usd_cap": 0.5}
    (tmp_path / "none.json").write_text(json.dumps(a))
    with pytest.raises(SystemExit, match="api_usd_cap"):
        S.run("m10c1_smoke1")
    assert not (tmp_path / "out").exists() and not (ROOT / "docs/scale001/m10/c1/c1_smoke1_authorization.json").exists()


def test_the_smoke_test_sends_a_failed_request_once_and_stops(tmp_path, monkeypatch):
    """User turn 26: a provider error is not retried. The production transport would repeat a 529 before any output; the
    smoke run sends it once, ends as a provider failure and restores the harness afterwards."""
    import httpx2
    import m10_acq_smoke as S
    hits = []

    class Overloaded:
        def handle(self, request):
            hits.append(1)
            return httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
    SP.install(monkeypatch, Overloaded())
    rep = S.smoke(tmp_path / "s", lambda x: H.claude_step_v2({**S.CFG}, x / "provider_log.jsonl"), "user (cpu test stand-in)")
    assert hits == [1] and rep["end_class"] == "provider_failure" and rep["verdict"] != "PASS" and rep["provider_failure"] == [{"n": 1, "error": "RuntimeError"}]
    assert rep["meter_total"]["model_calls"] == 1 and H.time is S._TIME


def test_the_smoke_report_carries_hashes_and_no_thinking_text(tmp_path):
    import m10_acq_smoke as S
    rep = S.dry_run(tmp_path / "dry.json")
    ev = rep["evidence"]
    r1, r2 = ev["requests"]
    assert (r1["system_sha256"], r1["tools_sha256"]) == (r2["system_sha256"], r2["tools_sha256"]) and r1["tool_names"] == [t["name"] for t in Q.TOOLS]
    assert ev["request_2_prefix"]["request_1_messages_plus_response_sha256"] == ev["request_2_prefix"]["request_2_first_messages_sha256"]
    assert [b["resent_identical_in_place"] for b in ev["thinking_blocks"]] == [True, None]
    assert "read both" not in (tmp_path / "dry.json").read_text()


def test_the_smoke_test_detects_the_old_failure(tmp_path, monkeypatch):
    """The smoke path on the old tool-list rule: its local prefix check stops request 2 before dispatch."""
    import m10_acq_smoke as S
    orig = Q.Session._plan

    def old_plan(self, messages):
        plan, tools, why = orig(self, messages)
        return plan, (tools if not plan or plan["mode"] == "full" else [t for t in Q.TOOLS if t["name"] in Q.SUBMIT_ONLY]), why
    monkeypatch.setattr(Q.Session, "_plan", old_plan)
    rep = S.dry_run(tmp_path / "dry.json")
    assert rep["verdict"] == "FAIL" and rep["violations"] == ["request 2: tools differs from the previous request"] and rep["meter_total"]["model_calls"] == 2


# ------------------------------------------------------------------ c1_smoke2 (user turn 27), CPU side only
def test_smoke2_budget_three_requests_do_not_fit_and_two_do():
    import m10_acq_smoke2 as S2
    b = S2.budget()
    assert not b["three_fit"] and b["three_requests_sum_usd"] > S2.CAPS["api_usd_cap"] and S2.CAPS["model_requests_cap"] == 2
    assert b["two_requests_cold_bounds_without_results_usd"] < S2.CAPS["api_usd_cap"] and b["two_fit_with_results_up_to_chars"] > 10 * len(json.dumps(S2.SYN))
    keep = lambda c: {k: v for k, v in c.items() if k not in ("max_tokens", "max_requests", "keep_cycles")}
    assert keep(S2.CFG) == keep(Q.CFG) and S2.CFG["max_tokens"] == 2000


def test_smoke2_signed_path_passes_with_live_refusal_and_keeps_no_thinking_text(tmp_path):
    import m10_acq_smoke2 as S2
    rep = S2.dry_run(tmp_path / "dry.json", "signed")
    assert rep["verdict"] == "PASS" and rep["strict_mock_rejections"] == [] and rep["modes"] == ["full", "submit_only"]
    assert rep["enforcement_evidence"].startswith("live") and rep["store_reads"] == ["compare"] and rep["meter_total"]["model_calls"] == 2
    assert sum(rep["cold_bounds_usd"]) <= S2.CAPS["api_usd_cap"] and rep["signature_present"] == [[True], [True]]
    assert "plan the reads" not in (tmp_path / "dry.json").read_text() and "still ambiguous" not in (tmp_path / "dry.json").read_text()


def test_smoke2_without_a_signed_block_in_request_1_sends_nothing_more(tmp_path):
    import m10_acq_smoke2 as S2
    rep = S2.dry_run(tmp_path / "dry.json", "unsigned")
    assert rep["verdict"] == "INCONCLUSIVE" and rep["meter_total"]["model_calls"] == 1 and rep["modes"] == ["full"] and rep["end_class"] == "request_ceiling"
    assert rep["enforcement_evidence"].startswith("n/a")
    assert not S2.signed_with_call({"types": ["thinking", "tool_use"], "content": [{"type": "thinking", "thinking": "", "signature": ""}, {"type": "tool_use"}]})
    assert S2.signed_with_call({"types": ["redacted_thinking", "tool_use"], "content": [{"type": "redacted_thinking", "data": "x"}, {"type": "tool_use"}]})


def test_smoke2_sends_a_failed_request_once_and_refuses_without_its_authorization(tmp_path, monkeypatch):
    import httpx2
    import m10_acq_smoke2 as S2
    hits = []

    class Overloaded:
        def handle(self, request):
            hits.append(1)
            return httpx2.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
    SP.install(monkeypatch, Overloaded())
    rep = S2.smoke(tmp_path / "s", lambda x: H.claude_step_v2({**S2.CFG}, x / "provider_log.jsonl"), "user (cpu test stand-in)")
    assert hits == [1] and rep["verdict"] == "INCONCLUSIVE" and rep["end_class"] == "provider_failure" and rep["meter_total"]["model_calls"] == 1
    monkeypatch.setattr(S2, "AUTH", tmp_path / "none.json")
    monkeypatch.setattr(C, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit, match="no c1_smoke2 authorization record"):
        S2.run("m10c1_smoke2")
    (tmp_path / "none.json").write_text(json.dumps({**S2.request(), "authorized": True, "authorized_by": "user (cpu test stand-in)", "prices_verified_on": "2026-12-09", "model_requests_cap": 3}))
    with pytest.raises(SystemExit, match="model_requests_cap"):
        S2.run("m10c1_smoke2")
    assert not (tmp_path / "out").exists() and not (ROOT / "docs/scale001/m10/c1/c1_smoke2_authorization.json").exists()


def test_smoke2_detects_the_old_failure(tmp_path, monkeypatch):
    import m10_acq_smoke2 as S2
    orig = Q.Session._plan

    def old_plan(self, messages):
        plan, tools, why = orig(self, messages)
        return plan, (tools if not plan or plan["mode"] == "full" else [t for t in Q.TOOLS if t["name"] in Q.SUBMIT_ONLY]), why
    monkeypatch.setattr(Q.Session, "_plan", old_plan)
    rep = S2.dry_run(tmp_path / "dry.json", "signed")
    assert rep["verdict"] == "FAIL" and rep["violations"] == ["request 2: tools differs from the previous request"]
