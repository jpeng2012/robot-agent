"""The optional recovery after a reply that stops at the output limit (acquisition_harness_v2_recovery, cfg truncation_recoveries).
CPU only: a scripted model, the insertion stand-in host and a fake clock (helpers of test_scale001_harness_v2)."""
import hashlib
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import acquisition_budget_v2 as BV  # noqa: E402
import acquisition_harness_v2 as AH  # noqa: E402
import acquisition_harness_v2_recovery as RV  # noqa: E402
import ag001_coder as C1  # noqa: E402
import m8_harness as H  # noqa: E402
import m8_meter as MT  # noqa: E402
from test_scale001_harness_v2 import CAP, BUDGET, CFG, M, Host, T, clock, resp, scripted, usage  # noqa: E402,F401

FULL = usage(3000, 24000, w1=500)                                  # a reply that used the whole output limit


def trunc(*blocks, u=FULL):
    r = C1.fake_response(*blocks, stop_reason="max_tokens")
    r.usage, r.id, r.model = u, "msg_t", M
    return r


def cost(u):
    return BV.usage_cost_v2(M, u.model_dump())[0]


def harness(tmp_path, step, host, frozen=False, **cfg):
    """The insertion stand-in as in test_scale001_harness_v2, with the recovery mixin in front unless frozen."""
    cls = AH.harness_v2(H.harness_class("insert"))
    cls = cls if frozen else RV.with_recovery(cls)
    return cls(tmp_path / "session", {}, model_step=step, host=host, items=[], cases=["c1", "c2"], **{**CFG, **cfg})


def run(tmp_path, clock, seq, seen=None, host=None, frozen=False, **cfg):
    h = harness(tmp_path, scripted(seq, clock, seen=seen), host or Host(clock), frozen, **cfg)
    return h, h.autonomous()


def test_one_truncated_reply_is_recovered_and_nothing_of_it_is_kept(tmp_path, clock):
    seen = []
    h, out = run(tmp_path, clock, [trunc(), resp(T("save_program", code=CAP, note="v1")), T("finish", summary="x")], seen, truncation_recoveries=1)
    ev = out["v2"]["truncation_recoveries"]
    assert out["end"] == "finished by the agent" and ev["allowed"] == 1 and len(ev["events"]) == 1 and ev["events"][0]["recovered"]
    assert RV.NOTE in seen[1]["messages"] and RV.NOTE not in seen[0]["messages"]
    assert seen[1]["messages"].count('"role": "assistant"') == 0                                   # the truncated reply was not appended
    assert len(h.versions) == 1 and len(out["v2"]["requests"]) == 3 and h.turns == 3


def test_a_second_truncated_reply_ends_the_session(tmp_path, clock):
    h, out = run(tmp_path, clock, [trunc(), trunc()], truncation_recoveries=1)
    assert out["end"] == "model stopped: max_tokens (no recovery left)" and len(out["v2"]["requests"]) == 2
    assert [e["recovered"] for e in out["v2"]["truncation_recoveries"]["events"]] == [True, False]


def test_no_recovery_without_money_or_requests_for_it(tmp_path, clock):
    _, probe = run(tmp_path / "a", clock, [T("finish", summary="x")])
    first = probe["guard_log"][0]["bound"]
    _, out = run(tmp_path / "b", clock, [trunc()], truncation_recoveries=1, max_cost_usd=first + 0.05)   # the truncated reply costs about $0.48
    assert out["end"].startswith("model stopped: max_tokens (no money for a recovery request") and len(out["v2"]["requests"]) == 1
    _, out = run(tmp_path / "c", clock, [trunc()], truncation_recoveries=1, max_turns=1)
    assert out["end"] == "model stopped: max_tokens (no request left for a recovery)"


def test_requests_and_costs_are_accounted_and_reconcile(tmp_path, clock):
    meter = MT.Meter(tmp_path / "meter.jsonl", BUDGET)
    log = tmp_path / "provider_usage.jsonl"
    seq = [trunc(), resp(T("save_program", code=CAP, note="v1"), usage(5, 900, w1=9000)), resp(T("finish", summary="x"), usage(5, 100, read=9000, w1=500))]
    inner = scripted(seq, clock)

    def transport(system, messages, tools, plan):
        r = inner(system, messages, tools, plan)
        with open(log, "a") as f:
            f.write(json.dumps({"id": r.id, "model": M, "requested_model": M, "stop_reason": r.stop_reason, "refused_attempts": 0, "max_tokens": plan["max_tokens"], "ttl": plan["ttl"],
                                "usage": r.usage.model_dump()}) + "\n")
        return r
    h = harness(tmp_path, AH.metered_step(meter, "c000", M, transport), Host(clock), truncation_recoveries=1)
    out = h.autonomous()
    rec = AH.reconcile(meter, log, out, max_tokens=24000)
    assert rec["ok"], rec["checks"]
    assert rec["ledger_calls"] == rec["harness_requests"] == 3 and abs(out["v2"]["cost_usd"] - sum(cost(x.usage) for x in seq)) < 1e-6
    assert MT.read(meter.path)[0] and meter.since(0)["model_calls"] == 3


def test_saved_versions_and_their_feedback_survive_a_recovery(tmp_path, clock):
    h, out = run(tmp_path, clock, [resp(T("save_program", code=CAP, note="v1")), trunc(), T("finish", summary="x")], truncation_recoveries=1)
    fb = out["v2"]["feedback"]
    assert len(h.versions) == 1 and (h.dir / "programs" / "v1.py").exists()
    assert len(fb) == 1 and fb[0]["dispatched"] == fb[0]["processed"] == 3 and out["v2"]["requests"][2]["feedback_ids"] == [fb[0]["id"]]   # sent again with the recovery


def test_an_incomplete_tool_call_is_never_run(tmp_path, clock):
    host = Host(clock)
    h, out = run(tmp_path, clock, [trunc(("tool", "save_program", {"code": CAP[:40], "note": "v1"})), T("finish", summary="x")], host=host, truncation_recoveries=1)
    ev = out["v2"]["truncation_recoveries"]["events"][0]
    assert ev["incomplete_tool_calls_not_run"] == ["save_program"] and h.versions == [] and host.n == 0 and out["end"] == "finished by the agent"


def test_disabled_recovery_keeps_the_frozen_behaviour(tmp_path, clock):
    for name, kw in (("frozen", {"frozen": True}), ("mixin_off", {"truncation_recoveries": 0})):
        h, out = run(tmp_path / name / "a", clock, [trunc()], **kw)
        assert out["end"] == "model stopped: max_tokens" and "truncation_recoveries" not in out["v2"]
        h, out = run(tmp_path / name / "b", clock, [trunc(("tool", "save_program", {"code": CAP, "note": "v1"})), T("finish", summary="x")], **kw)
        assert len(h.versions) == 1                                                                 # as before: a stop with a tool call runs it


def test_the_shared_harness_is_unchanged_and_the_loop_differs_only_by_the_recovery_block():
    assert hashlib.sha256((ROOT / "acquisition_harness_v2.py").read_bytes()).hexdigest() == "5073d15c8defcc8288511366f1eb3888bf2a809c226bc46fff5d1c4840073f5d"
    frozen = inspect.getsource(AH.V2Mixin._v2_loop).splitlines()
    mine = inspect.getsource(RV.RecoveryMixin._v2_loop).replace("AH.TOOLS", "TOOLS").replace("AH.full_usage", "full_usage").splitlines()
    a, b = mine.index("            # RECOVERY begin"), mine.index("            # RECOVERY end")
    mine = mine[:a] + mine[b + 1:]
    mine = [x for x in mine if x.strip() != "self.v2_recoveries = []"]
    assert mine[0] == frozen[0] and mine[2:] == frozen[2:]                                           # line 1 is the docstring


def test_feedback_delivered_only_to_discarded_replies_is_not_processed(tmp_path, clock):
    """Turn 67 (audit F5): processed names the request whose retained reply followed the feedback."""
    _, out = run(tmp_path / "a", clock, [resp(T("save_program", code=CAP, note="v1")), trunc(), trunc()], truncation_recoveries=1)
    fb, ex = out["v2"]["feedback"][0], out["v2"]["exposure"]
    assert fb["dispatched"] == 3 and fb["processed"] is None and fb["delivered_to_discarded_replies"] == [2, 3]
    assert ex["delivered_to_discarded_replies"] == ex["delivered_only_to_discarded_replies"] == 1 and ex["processed"] == 0
    _, out = run(tmp_path / "b", clock, [resp(T("save_program", code=CAP, note="v1")), trunc(), T("finish", summary="x")], truncation_recoveries=1)
    fb = out["v2"]["feedback"][0]
    assert fb["processed"] == 3 and fb["delivered_to_discarded_replies"] == [2] and out["v2"]["exposure"]["delivered_only_to_discarded_replies"] == 0
