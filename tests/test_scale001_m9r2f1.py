"""Checkpoint 2.1 (acquisition_checkpoint_v2_1) and the M9-R2 F1-only follow-up (m9_r2_f1), CPU only. No model
request, no simulator, no credential, no authorization record. The usage records are the pilot's real first requests
(docs/scale001/m9r2/m9r2_run1): F0 cold cache (cache write), F1 warm cache (cache read)."""
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import acquisition_budget_v2 as BV  # noqa: E402
import acquisition_checkpoint_v2_1 as CK  # noqa: E402
import acquisition_harness_v2 as AH  # noqa: E402
import ag001_coder as C1  # noqa: E402
import m8_meter as MT  # noqa: E402
import m9_r2 as M2  # noqa: E402
import m9_r2_f1 as F  # noqa: E402
import scale001_m4r1_coder as R1  # noqa: E402

M = "claude-opus-5-5"
RUN1 = ROOT / "docs/scale001/m9r2/m9r2_run1"
BUDGET = {"authorized_by": "test", "api_usd": 2.2, "gpu_h": 7.2, "simulator_runs": 32}
POLICY_PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
needs_policy = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")


def _pilot_usage(arm):
    return json.loads((RUN1 / f"{arm}/first_call_checkpoint.json").read_text())["provider"]["usage"]


def _checks(tmp_path, usage, charge=None, second=None):
    """One settled first request (charged `charge`, default its exact cost) and its provider row; the frozen and the 2.1 check."""
    cost = BV.usage_cost_v2(M, usage)[0]
    meter = MT.Meter(tmp_path / "meter.jsonl", BUDGET)
    for c in [cost if charge is None else charge] + ([second] if second is not None else []):
        rid = meter.reserve("inner_coder_call", "c000", {"api_usd": 0.5, "model_calls": 1})
        meter.settle(rid, "ok", used={"api_usd": c, "model_calls": 1}, tokens={k: usage.get(k) for k in MT.TOKENS})
    log = tmp_path / "provider_usage.jsonl"
    row = {"id": "msg_1", "model": M, "requested_model": M, "stop_reason": "tool_use", "refused_attempts": 0, "max_tokens": 16000, "ttl": "1h",
           "tools_offered": ["run_python"], "tools_called": ["run_python"], "usage": usage}
    log.write_text(json.dumps(row) + "\n")
    frozen = AH.first_call_check_v2(meter, log, 2.2, {}, name="frozen.json", max_tokens=16000)()
    fixed = CK.first_call_check_v2_1(meter, log, 2.2, {}, name="fixed.json", max_tokens=16000)()
    return cost, frozen, fixed


def test_the_actual_f1_warm_cache_request_fails_the_frozen_check_and_passes_2_1(tmp_path):
    usage = _pilot_usage("s2_f1")
    assert usage["cache_read_input_tokens"] == 4728 and usage["cache_creation_input_tokens"] == 0          # warm cache: written by F0 in the pilot
    cost, frozen, fixed = _checks(tmp_path, usage)
    assert cost == 0.0056816 and MT.Meter(tmp_path / "meter.jsonl", BUDGET).since(0)["api_usd"] == 0.005682
    assert frozen["checks"][CK.CHECK] is False and frozen["pass"] is False                              # the pilot's failure, reproduced
    assert fixed["checks"][CK.CHECK] is True and fixed["pass"] is True, fixed["checks"]
    q = fixed["quantized_comparison"]
    assert q["frozen_v2_result"] is False and q["meter_total_micro_usd"] == q["recomputed_cost_micro_usd"] == 5682 and q["row_charge_usd"] == 0.0056816
    assert json.loads((tmp_path / "fixed.json").read_text())["pass"] is True                            # the written record is the corrected one


def test_the_original_f0_cold_cache_request_passes_both(tmp_path):
    usage = _pilot_usage("s1_f0")
    assert usage["cache_creation_input_tokens"] == 4728 and usage["cache_read_input_tokens"] == 0          # cold cache: a 1-hour cache write
    cost, frozen, fixed = _checks(tmp_path, usage)
    assert cost == 0.0436 and frozen["pass"] is True and fixed["pass"] is True and fixed["quantized_comparison"]["frozen_v2_result"] is True


@pytest.mark.parametrize("n_read,expected_micro", [(2, 0), (3, 1), (5, 1), (7, 1), (8, 2), (28408, 5682)])
def test_rounding_boundaries_from_real_price_steps(tmp_path, n_read, expected_micro):
    """$0.2/Mtok cache reads: 2 tokens $4e-7 (rounds down), 3 tokens $6e-7 (rounds up), 5 an exact micro-dollar, ..."""
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": n_read, "cache_creation_input_tokens": 0,
             "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0}}
    cost, frozen, fixed = _checks(tmp_path, usage)
    assert CK.micro_usd(cost) == expected_micro and fixed["pass"] is True, fixed["checks"]
    assert frozen["pass"] is (abs(round(cost, 6) - cost) < 1e-9)                                       # the frozen check fails exactly when rounding moves the total


def test_the_comparison_itself_at_exact_half_and_neighbours():
    for x in (0.0056815, 0.0000005, 1.2345675, 0.0056816, 0.0056814):
        assert CK.charge_matches(x, round(x, 6), x)                                                      # the meter's own quantization on both sides
    assert CK.micro_usd(0.0056816) == 5682 and CK.micro_usd(0.0056814) == 5681 and CK.micro_usd(0) == 0
    assert not CK.charge_matches(0.0056816, 0.005683, 0.0056816) and not CK.charge_matches(0.0056816, 0.005681, 0.0056816)
    assert not CK.charge_matches(0.0056816, 0.005682, None)


@pytest.mark.parametrize("delta", [1e-6, 4e-7, -4e-7, 0.001, -0.0056816])
def test_deliberately_wrong_meter_values_still_fail(tmp_path, delta):
    usage = _pilot_usage("s2_f1")
    cost = BV.usage_cost_v2(M, usage)[0]
    _, frozen, fixed = _checks(tmp_path, usage, charge=round(cost + delta, 9))
    assert fixed["checks"][CK.CHECK] is False and fixed["pass"] is False and frozen["pass"] is False     # sub-micro errors too: the row is still compared exactly


def test_a_second_paid_row_still_fails(tmp_path):
    usage = _pilot_usage("s1_f0")
    _, _, fixed = _checks(tmp_path, usage, second=0.01)
    assert fixed["pass"] is False and fixed["checks"]["exactly_one_paid_request_settled"] is False and "quantized_comparison" not in fixed


def test_frozen_files_and_the_pilot_record_are_unchanged():
    sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()  # noqa: E731
    assert sha("docs/scale001/m9r2/m9r2_protocol.json") == F.BASE_SHA and sha("docs/scale001/m9r2/m9r2_protocol_amendment_1.json") == F.AMENDMENT_1_SHA
    assert sha("docs/scale001/m6a0/m6a0_protocol_amendment_4.json").startswith("66ce7c7b")
    a1 = json.loads(M2.AMENDMENT.read_text())
    assert a1["implementation_sha256"] == M2.implementation()                                            # m9_r2.py and the v2 harness untouched
    rep = json.loads(F.PILOT_REPORT.read_text())
    assert rep["acceptance"]["stage"]["both_sessions_ran"] is False and rep["acceptance"]["sessions"] == {"f0": {"L1_pass": True, "L2_target_met": True}, "f1": {"L1_pass": False, "L2_target_met": False}}
    assert (RUN1 / "m9r2_authorization.archived.json").exists() and not M2.AUTH.exists() and not F.AUTH.exists()


def test_one_session_ceilings_from_the_frozen_formulas():
    c, f = F.one_session_ceilings()
    assert c == F.CEILINGS == {"api_usd": 2.2, "gpu_h": 7.2, "simulator_runs": 32, "storage_gb": 0.36}
    assert f["worst_case_charge"] == {"api_usd": 2.2, "gpu_h": 7.2, "simulator_runs": 32} and f["needed_free_to_start"]["gpu_h"] == 6.5
    assert F.storage_walk(0.36)["complete_session_guaranteed"] and not F.storage_walk(0.35)["complete_session_guaranteed"]
    assert F.storage_walk(0.36)["runs"] == M2.storage_walk(0.70)["runs"]["f0"]                         # the same rule as the pilot's walk


def test_the_frozen_amendment_and_the_gate(tmp_path, monkeypatch):
    am = json.loads(F.AMENDMENT.read_text())
    assert am["status"] == F.STATUS and am["implementation_sha256"] == F.implementation() and am["ceilings"] == F.CEILINGS and all(am["unchanged_from_the_base_protocol"].values())
    assert am["order"] == [{"position": 1, "arm": "f1", "original_pilot_position": 2}] and am["arm"]["f1"] == json.loads(M2.PROTOCOL.read_text())["arms"]["f1"]
    assert "no request is sent to warm the cache" in am["differences"]["cache_conditions"]["not_done"] and am["linked_to"]["outcome_kept"]["stage"]["both_sessions_ran"] is False
    monkeypatch.setattr(F, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit, match="no paid authorization record"):
        F.run("x")
    rec = {"authorized": True, "authorized_by": "test", "run": "x", "api_usd_cap": 2.2, "gpu_h_cap": 7.2, "simulator_runs_cap": 32, "storage_gb_cap": 0.36,
           "protocol_sha256": M2.IN.protocol()["sha256"], "m9r2_protocol_sha256": F.BASE_SHA}
    (tmp_path / "a.json").write_text(json.dumps(rec))
    monkeypatch.setattr(F, "AUTH", tmp_path / "a.json")
    with pytest.raises(SystemExit, match="F1-only amendment"):
        F.run("x")                                                                                       # amendment hash missing
    (tmp_path / "a.json").write_text(json.dumps({**rec, "m9r2_amendment_2_sha256": M2.R._sha(F.AMENDMENT), "gpu_h_cap": 7.3}))
    with pytest.raises(SystemExit, match="capped at"):
        F.run("x")
    (tmp_path / "a.json").write_text(json.dumps({**rec, "m9r2_amendment_2_sha256": M2.R._sha(F.AMENDMENT)}))
    with pytest.raises(SystemExit, match="only docs/scale001/m9r2/f1"):
        F.run("x")                                                                                       # a record anywhere else cannot start it
    assert not (tmp_path / "out").exists()


def _factory(log, saves=2):
    def factory(cfg):
        it = iter([R1.T("save_program", code=M2.R.MOCK_CAPABILITY + f"\n# variant {k}\n", note=f"v{k}") for k in range(1, saves + 1)] + [R1.T("finish", summary="done")])

        def step(system, messages, tools, plan):
            r = C1.fake_response(next(it))
            u = {"input_tokens": 5, "output_tokens": 400, "cache_read_input_tokens": 3, "cache_creation_input_tokens": 2000,
                 "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 2000}}            # 3 cache-read tokens: a sub-micro-dollar cost
            r.usage, r.id, r.model = SimpleNamespace(**u, model_dump=lambda: dict(u)), f"msg_{time.time_ns()}", cfg["model"]
            with open(log, "a") as f:
                f.write(json.dumps({"t": time.time(), "id": r.id, "model": cfg["model"], "requested_model": cfg["model"], "stop_reason": r.stop_reason, "refused_attempts": 0, "max_tokens": plan["max_tokens"],
                                    "ttl": plan["ttl"], "tools_offered": sorted(t["name"] for t in tools), "tools_called": [b.name for b in r.content if b.type == "tool_use"], "usage": u,
                                    "system_sha256": hashlib.sha256(system.encode()).hexdigest()}) + "\n")
            return r
        return step
    return factory


@needs_policy
def test_the_f1_only_follow_up_runs_one_session_on_stand_ins(tmp_path):
    d = tmp_path / "f"
    out = F._stage(d, M2.IN.protocol(), BUDGET, _factory(d / "provider_usage.jsonl"), F.CEILINGS["storage_gb"], episode="fake")
    s = out["session"]
    assert out["stopped"] == "the planned session ran" and s["arm"] == "f1" and s["checkpoint_version"] == CK.VERSION and (d / "s1_f1").exists() and not (d / "s1_f0").exists()
    assert s["first_call_checkpoint"]["pass"] is True and s["first_call_checkpoint"]["quantized_comparison"]["frozen_v2_result"] is False    # passes only with 2.1
    assert s["acceptance"]["pass"] and s["acceptance"]["target_met"] and s["added_feedback"] and all(j["status"] == "ok" for j in s["added_feedback"])
    assert out["acceptance"]["stage"] == {"the_session_ran": True, "rules_equal_m9r2": True, "within_the_ceilings": True} and out["acceptance"]["pass"]
    assert {json.loads(x)["max_tokens"] for x in (d / "provider_usage.jsonl").read_text().splitlines()} == {16000}
