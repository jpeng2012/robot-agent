"""Acquisition harness version 2 (acquisition_harness_v2.py, acquisition_budget_v2.py), CPU only. No model request,
no simulator, no credential: a scripted model, the insertion backend's stand-in tool host and a fake clock."""
import json
import sys
import time
from types import SimpleNamespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import acquisition_budget_v2 as BV  # noqa: E402
import acquisition_harness_v2 as AH  # noqa: E402
import ag001_coder as C1  # noqa: E402
import m8_harness as H  # noqa: E402
import m8_meter as MT  # noqa: E402
import m8_p2 as P2  # noqa: E402
import scale001_m4r1_coder as R1  # noqa: E402

M = "claude-opus-5-5"
T, CAP = R1.T, R1.CAP_ABSTAIN
CFG = {**P2.session_cfg({"max_output_tokens": 24000}), "precheck_cases": ["c1", "c2"]}


def usage(inp=2000, out=500, read=0, w1=0, w5=0, **extra):
    d = {"input_tokens": inp, "output_tokens": out, "cache_read_input_tokens": read, "cache_creation_input_tokens": w1 + w5,
         "cache_creation": {"ephemeral_5m_input_tokens": w5, "ephemeral_1h_input_tokens": w1}, **extra}
    return SimpleNamespace(**{k: v for k, v in d.items()}, model_dump=lambda: dict(d))


def resp(block, u=None, stop_reason=None):
    r = C1.fake_response(block, stop_reason=stop_reason)
    r.usage, r.id, r.model = u or usage(), "msg_x", M
    return r


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(time, "time", c)
    return c


class Host:
    """The insertion stand-in host; a score takes `score_s` seconds on the fake clock, or fails when `fail` says so."""
    def __init__(self, clock, score_s=10.0, fail=()):
        self.h, self.clock, self.score_s, self.fail, self.n = H.backend("insert")["fake_host"](), clock, score_s, set(fail), 0

    def __call__(self, op, **kw):
        if op == "score":
            self.n += 1
            self.clock.t += self.score_s
            if self.n in self.fail:
                return {"result": None, "detail": "stand-in infrastructure failure"}
        return self.h(op, **kw)

    def close(self):
        pass


def scripted(seq, clock=None, gen_s=0.0, seen=None):
    """A version-2 model step: replies in order; records every plan it was given; `gen_s` seconds of generation each."""
    it = iter(seq)

    def step(system, messages, tools, plan):
        if seen is not None:
            seen.append({"plan": plan, "messages": json.dumps(messages, default=lambda o: getattr(o, "__dict__", str(o)))})
        if clock is not None:
            clock.t += gen_s
        x = next(it)
        if isinstance(x, BaseException):
            raise x
        return x if not isinstance(x, tuple) or x[0] != "tool" else resp(x)
    return step


def harness(tmp_path, step, host, **cfg):
    cls = AH.harness_v2(H.harness_class("insert"))
    return cls(tmp_path / "session", {}, model_step=step, host=host, items=[], cases=["c1", "c2"], **{**CFG, **cfg})


# ------------------------------------------------------------------ the accounting rules
def test_the_bound_is_cold_whatever_the_cache_age():
    a = BV.plan_request(M, 2.2, 1.0, 90_000, 24000, prev_start=1000.0, now=1000.0 + 60)
    b = BV.plan_request(M, 2.2, 1.0, 90_000, 24000, prev_start=1000.0, now=1000.0 + 3000)
    c = BV.plan_request(M, 2.2, 1.0, 90_000, 24000, prev_start=None, now=0)
    assert a["bound_usd"] == b["bound_usd"] == c["bound_usd"] == round(90_000 * 8 / 1e6 + 24000 * 20 / 1e6, 6)
    assert a["within_ttl"] and b["within_ttl"] and not c["within_ttl"] and a["cache_age_s"] == 60 and a["cache_assumed"] == "none (cold bound)"
    assert BV.plan_request(M, 2.2, 1.0, 90_000, 24000, None, 0)["max_tokens"] == 24000                                       # never shrunk


def test_archived_f1_cliff_is_gone_and_the_reservation_would_have_refused_the_score():
    # archive (M9-R1-A s1_f1): spent $1.4831 before the turn-17 save, prompt estimate 87,308 before / 94,510 after the 272.18 s score;
    # the frozen guard's bound jumped from $0.5111 to $0.9526 because 272.18 s > GAP_S (270 s).
    before = [BV.plan_request(M, 2.2, 1.4831, 94_510, 24000, 480.5, 480.5 + s) for s in (260.0, 272.18, 1020.0)]
    assert len({p["bound_usd"] for p in before}) == 1 and not before[0]["send"]                     # no cliff: the duration never changes the bound
    p = BV.post_score_plan(M, 2.2, 1.4831, 87_308, AH.result_tokens_bound(["save_program"]), 24000)
    assert not p["allowed"]                                                                          # v2 would not have started that score at all
    assert BV.post_score_plan(M, 2.2, 0.60, 87_308, AH.result_tokens_bound(["save_program"]), 24000)["allowed"]


def test_usage_pricing_both_durations_and_unpriced_cases():
    u = usage(10, 100, 1000, w1=2000, w5=1000).model_dump()
    assert BV.usage_cost_v2(M, u) == (round((10 * 4 + 100 * 20 + 1000 * 0.2 + 1000 * 5 + 2000 * 8) / 1e6, 9), [])
    assert BV.usage_cost_v2(M, {**u, "server_tool_use": {"web_search_requests": 1}})[0] is None
    assert BV.usage_cost_v2(M, {**u, "cache_creation": {"ephemeral_5m_input_tokens": 1, "ephemeral_1h_input_tokens": 1}})[0] is None
    assert BV.usage_cost_v2(M, {**u, "cache_creation": None})[0] is None                            # a write without its duration is not guessed
    assert BV.usage_cost_v2(M, {**u, "new_billing_field": 3})[0] is None and BV.usage_cost_v2(M, {"input_tokens": 1})[0] is None
    assert BV.usage_cost_v2("another-model", u)[0] is None


# ------------------------------------------------------------------ the harness
def test_rules_text_tools_and_one_output_limit(tmp_path, clock):
    seen = []
    h = harness(tmp_path, scripted([T("save_program", code=CAP, note="v1"), T("finish", summary="x")], seen=seen), Host(clock))
    s = h.system()
    assert "It is free" not in s and "run_python and check_program together" in s and "never assumes a prompt-cache hit" in s
    assert [t["name"] for t in AH.TOOLS] == [t["name"] for t in H.A1.TOOLS] and "Counts against the analysis allowance" in next(t for t in AH.TOOLS if t["name"] == "check_program")["description"]
    out = h.autonomous()
    assert [x["plan"]["max_tokens"] for x in seen] == [24000, 24000] and all(g["max_tokens"] == 24000 for g in out["guard_log"])
    assert out["v2"]["exposure"] == {"valid_scores": 1, "generated": 1, "appended": 1, "dispatched": 1, "processed": 1, "requests_carrying_feedback": 1, "requests_carrying_feedback_and_processed": 1}
    assert "Automatic acquisition score" in seen[1]["messages"] and "Automatic acquisition score" not in seen[0]["messages"]


def test_long_response_then_score_is_charged_before_the_reservation(tmp_path, clock):
    long = usage(3000, 19_133, w1=40_000)                                                            # the archive's longest reply
    seq = [resp(T("run_python", code="print(1)"), long), resp(T("save_program", code=CAP, note="v1"), long), T("finish", summary="x")]
    out = harness(tmp_path, scripted(seq, clock, gen_s=400), Host(clock)).autonomous()
    r = out["v2"]["reservations"][0]
    charged_two = 2 * BV.usage_cost_v2(M, long.model_dump())[0]
    assert abs(r["spent_usd"] - charged_two) < 1e-6 and r["allowed"] and out["v2"]["exposure"]["processed"] == 1


def test_cold_cache_within_ttl_never_exceeds_the_bound(tmp_path, clock):
    def step(system, messages, tools, plan):                         # every request misses the cache and writes its whole prompt at the 1-hour rate
        clock.t += 30
        n = len(step.seq)
        x = step.seq.pop(0)
        return resp(x, usage(5, plan["max_tokens"] if n == 2 else 100, read=0, w1=plan["est_prompt_tokens"] - 5))
    step.seq = [T("run_python", code="print(1)"), T("run_python", code="print(2)"), T("finish", summary="x")]
    out = harness(tmp_path, step, Host(clock)).autonomous()
    g = out["guard_log"][1]
    assert g["within_ttl"] and g["cache_age_s"] == 30 and g["actual"] <= g["bound"] and abs(g["actual"] - g["bound"]) < 1e-4   # a full miss at the full limit is what the bound pays for


def test_cloth_score_durations_keep_the_rules_and_the_exposure(tmp_path, clock):
    seq = [T("save_program", code=CAP, note="v1"), T("save_program", code=R1._variant(2), note="v2"), T("save_program", code=R1._variant(3), note="v3"), T("finish", summary="x")]
    for dur in (660.0, 1020.0):                                                                     # 11 and 17 minutes per score
        clock.t += 10_000
        out = harness(tmp_path / str(dur), scripted(seq, clock, gen_s=120), Host(clock, score_s=dur)).autonomous()
        ages = [g["cache_age_s"] for g in out["guard_log"][1:]]
        assert all(abs(a - (dur + 120)) < 1e-6 for a in ages) and all(g["within_ttl"] for g in out["guard_log"][1:])
        assert out["v2"]["exposure"]["processed"] == 3 and out["end"] == "finished by the agent"


def test_insufficient_post_score_reservation_refuses_before_saving_or_scoring(tmp_path, clock):
    host = Host(clock)
    seq = [resp(T("save_program", code=CAP, note="v1"), usage(10, 20_000, w1=180_000)), T("finish", summary="x")]       # $1.84 spent by the reply that asks for the save
    h = harness(tmp_path, scripted(seq), host)
    out = h.autonomous()
    assert out["v2"]["allowance"]["refused_post_score_reservation"] == 1 and out["v2"]["reservations"][0]["allowed"] is False
    assert h.versions == [] and host.n == 0 and out["score_calls"] == 0                            # nothing saved, nothing scored
    rows = [json.loads(l) for l in (tmp_path / "session/transcript.jsonl").read_text().splitlines()]
    assert any(r.get("kind") == "tool" and "Not saved and not scored" in r["result"] for r in rows) and out["end"].startswith("cost limit (projected, cold bound)")


def test_shared_analysis_allowance_and_bounded_validation(tmp_path, clock):
    seq = [T("run_python", code="print(1)")] * 6 + [T("check_program", code=CAP, case="c1")] * 4 \
        + [T("check_program", code=CAP, case="c1")] * 3 + [T("run_python", code="print(2)"), T("save_program", code=CAP, note="v1"), T("check_program", code=CAP, case="c1"), T("finish", summary="x")]
    h = harness(tmp_path, scripted(seq), Host(clock))
    out = h.autonomous()
    rows = [json.loads(l) for l in (tmp_path / "session/transcript.jsonl").read_text().splitlines() if '"tool"' in l]
    tools = [(r["name"], r["is_error"]) for r in rows if r.get("kind") == "tool"]
    assert tools[:10] == [("run_python", False)] * 6 + [("check_program", False)] * 4                # ten analysis calls
    assert tools[10:13] == [("check_program", False), ("check_program", False), ("check_program", True)]   # two validation checks, then refused
    assert tools[13] == ("run_python", True) and tools[14] == ("save_program", False) and tools[15] == ("check_program", False)   # a save opens a new cycle
    assert out["v2"]["allowance"]["check_program_refused"] == 1 and out["v2"]["allowance"]["run_python_refused"] == 1
    assert h.checks >= 2 + 2 + 4 + 1                                                                 # save_program's own pre-checks are not counted against the allowance


def test_missing_or_unavailable_feedback_is_not_exposure(tmp_path, clock):
    seq = [T("save_program", code=CAP, note="v1"), T("save_program", code=R1._variant(2), note="v2"), T("finish", summary="x")]
    out = harness(tmp_path, scripted(seq), Host(clock, fail={1})).autonomous()
    fb = out["v2"]["feedback"]
    assert [f["valid_score"] for f in fb] == [False, True] and out["v2"]["exposure"]["generated"] == 1 and out["v2"]["exposure"]["processed"] == 1
    seq = [T("save_program", code=CAP, note="v1"), T("finish", summary="x")]                          # a valid score whose feedback never reaches a request
    out = harness(tmp_path / "b", scripted(seq), Host(clock)).autonomous()
    assert out["v2"]["exposure"]["generated"] == 1 and out["v2"]["exposure"]["processed"] == 1         # the finish turn is the request that carried it
    out = harness(tmp_path / "c", scripted([T("save_program", code=CAP, note="v1")]), Host(clock), max_turns=1).autonomous()   # the turn limit ends it after the score
    assert out["v2"]["exposure"]["generated"] == 1 and out["v2"]["exposure"]["appended"] == 1 and out["v2"]["exposure"]["dispatched"] == 0


# ------------------------------------------------------------------ meter, transport, checkpoint, reconciliation
BUDGET = {"authorized_by": "test", "api_usd": 2.2, "gpu_h": 1.0, "simulator_runs": 100}


def _run_metered(tmp_path, clock, seq, transport_log=None):
    meter = MT.Meter(tmp_path / "meter.jsonl", BUDGET)
    log = tmp_path / "provider_usage.jsonl"
    inner = scripted(seq, clock)

    def transport(system, messages, tools, plan):
        r = inner(system, messages, tools, plan)
        with open(log, "a") as f:
            f.write(json.dumps({"t": time.time(), "id": r.id, "model": M, "requested_model": M, "stop_reason": r.stop_reason, "refused_attempts": 0, "max_tokens": plan["max_tokens"], "ttl": plan["ttl"],
                                "tools_offered": sorted(t["name"] for t in tools), "tools_called": [b.name for b in r.content if b.type == "tool_use"], "usage": r.usage.model_dump()}) + "\n")
        return r
    h = harness(tmp_path, AH.metered_step(meter, "c000", M, transport), Host(clock))
    try:
        out = h.autonomous()
    except Exception as e:  # noqa: BLE001
        out = {"fault": type(e).__name__, **json.loads((tmp_path / "session/v2_record.json").read_text())}
    return meter, log, out


def test_reconciliation_guard_meter_and_request_agree(tmp_path, clock):
    meter, log, out = _run_metered(tmp_path, clock, [resp(T("save_program", code=CAP, note="v1"), usage(5, 900, w1=9000)), resp(T("finish", summary="x"), usage(5, 100, read=9000, w1=500))])
    rec = AH.reconcile(meter, log, out, max_tokens=24000)
    assert rec["ok"], rec["checks"]
    assert rec["usage_categories"]["cache_write_1h"] == 9500 and rec["usage_categories"]["cache_read_input_tokens"] == 9000


def test_unpriced_usage_and_a_missing_response_are_charged_at_the_bound(tmp_path, clock):
    meter, log, out = _run_metered(tmp_path, clock, [resp(T("run_python", code="print(1)"), usage(5, 100, w1=100, server_tool_use={"web_search_requests": 1})), ConnectionError("lost")])
    assert out["fault"] == "ConnectionError"
    rec = AH.reconcile(meter, log, out, max_tokens=24000)
    c = rec["checks"]
    assert rec["unpriced_responses"] == 1 and rec["provider_cost_usd"] is None and not rec["ok"]           # unpriced use is never a pass
    assert c["missing_responses_are_failed_ledger_rows_charged_at_bound"] and c["harness_total_plus_failed_requests_equals_ledger_total"] and c["ledger_charges_equal_recomputed_costs"]
    assert rec["ledger_failed_calls"] == 1 and rec["responses"] == 1 and rec["harness_requests"] == 2
    assert out["requests"][1]["error"] == "ConnectionError" and out["requests"][1]["response"] is None


def test_transport_sends_the_frozen_limit_and_the_1h_cache(tmp_path, monkeypatch):
    sent = []

    class Stream:
        def __enter__(self):
            return self

        def get_final_message(self):
            return SimpleNamespace(id="msg_1", model=M, stop_reason="end_turn", content=[], usage=usage(1, 1))

        def __exit__(self, *a):
            return False

    class Client:
        def __init__(self, **kw):
            self.messages = SimpleNamespace(stream=lambda **kw: sent.append(kw) or Stream())

    fake = SimpleNamespace(Anthropic=Client, APIStatusError=type("APIStatusError", (Exception,), {}))
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    cfg = {**H.A1.DEFAULTS, **CFG}
    step = AH.claude_step_v2(cfg, tmp_path / "log.jsonl")
    plan = BV.plan_request(M, 2.2, 0, 1000, 24000, None, 0)
    step("sys", [{"role": "user", "content": "x"}], [], plan)
    assert sent[0]["max_tokens"] == 24000 and sent[0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    row = json.loads((tmp_path / "log.jsonl").read_text())
    assert row["max_tokens"] == 24000 and row["ttl"] == "1h" and "t_start" in row
    with pytest.raises(ValueError):
        step("sys", [], [], {**plan, "max_tokens": 16000})                                         # a plan with another limit is refused before sending


def test_first_call_checkpoint_v2(tmp_path, clock):
    meter, log, out = _run_metered(tmp_path, clock, [resp(T("finish", summary="x"), usage(5, 100, w1=9000))])
    rows = [json.loads(l) for l in log.read_text().splitlines()]
    chk = AH.first_call_check_v2(meter, log, 2.2, {}, name="fcc.json", max_tokens=24000)()
    assert chk["pass"], chk["checks"]
    assert not AH.first_call_check_v2(meter, log, 2.2, {}, name="fcc2.json", max_tokens=16000)()["pass"]
    assert rows[0]["ttl"] == "1h"


def test_no_frozen_file_is_changed():
    import m7_h0_manifest as H0M
    assert H0M.verify() == []
