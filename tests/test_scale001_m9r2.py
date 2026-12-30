"""SCALE001-M9-R2 engineering pilot (m9_r2.py), CPU only: the stage on the stand-in episodes with a scripted
version-2 model step. No model request, no simulator, no credential, no authorization record."""
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import acquisition_harness_v2 as AH  # noqa: E402
import ag001_coder as C1  # noqa: E402
import m9_r2 as M2  # noqa: E402
import scale001_m4r1_coder as R1  # noqa: E402

POLICY_PY = ROOT.parent / "external/scale001/policy-venv/bin/python"
needs_policy = pytest.mark.skipif(not POLICY_PY.exists(), reason="policy environment not present")
BUDGET = {"authorized_by": "test", "api_usd": 4.4, "gpu_h": 13.7, "simulator_runs": 64}
CAP = M2.CEILINGS["storage_gb"]                                                        # 0.70 GB (storage amendment 1)
S1_CAP = 0.34


def _factory(log, saves=2):
    def factory(cfg):
        seq = [R1.T("save_program", code=M2.R.MOCK_CAPABILITY + f"\n# variant {k}\n", note=f"v{k}") for k in range(1, saves + 1)] + [R1.T("finish", summary="done")]
        it = iter(seq)

        def step(system, messages, tools, plan):
            r = C1.fake_response(next(it))
            u = {"input_tokens": 5, "output_tokens": 400, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 2000,
                 "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 2000}}
            r.usage, r.id, r.model = SimpleNamespace(**u, model_dump=lambda: dict(u)), f"msg_{time.time_ns()}", cfg["model"]
            with open(log, "a") as f:
                f.write(json.dumps({"t": time.time(), "id": r.id, "model": cfg["model"], "requested_model": cfg["model"], "stop_reason": r.stop_reason, "refused_attempts": 0, "max_tokens": plan["max_tokens"],
                                    "ttl": plan["ttl"], "tools_offered": sorted(t["name"] for t in tools), "tools_called": [b.name for b in r.content if b.type == "tool_use"], "usage": u,
                                    "system_sha256": hashlib.sha256(system.encode()).hexdigest()}) + "\n")
            return r
        return step
    return factory


def test_no_authorization_and_the_gate_refuses(tmp_path, monkeypatch):
    assert not M2.AUTH.exists() and not list(M2.DOCS.glob("*authorization*"))
    monkeypatch.setattr(M2, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit, match="no paid authorization record"):
        M2.run("x")
    assert not (tmp_path / "out").exists()
    p = json.loads(M2.PROTOCOL.read_text())
    assert M2.R._sha(M2.PROTOCOL) == "4d4a6eef2022a7920e718e05d37b6c39e7615defa31f6a6c8ea67fa601029714"            # the base protocol is kept unchanged
    assert p["status"] == M2.FROZEN_STATUS and p["methodology"]["request"] == {"max_output_tokens": 16000} and p["ceilings"] == M2.S1_CEILINGS and p["resource_decision"] == M2.RESOURCE_DECISION
    a = json.loads(M2.AMENDMENT.read_text())
    assert a["status"] == M2.AMENDMENT_STATUS and a["base_protocol_sha256"] == M2.R._sha(M2.PROTOCOL) and a["ceilings"] == M2.CEILINGS
    assert a["implementation_sha256"] == M2.implementation() and all(a["unchanged_from_the_base_protocol"].values())   # frozen and still describing this code
    assert a["changed_from_the_base_protocol"] == ["ceilings", "implementation_sha256", "reservation"] and a["storage_walk_at_the_ceiling"]["both_complete_sessions_guaranteed"] is True


def test_the_gate_refuses_an_authorization_without_the_storage_amendment(tmp_path, monkeypatch):
    rec = {"authorized": True, "authorized_by": "test", "run": "x", "api_usd_cap": 4.4, "gpu_h_cap": 13.7, "simulator_runs_cap": 64, "storage_gb_cap": 0.7,
           "protocol_sha256": M2.IN.protocol()["sha256"], "m9r2_protocol_sha256": M2.R._sha(M2.PROTOCOL)}
    (tmp_path / "auth.json").write_text(json.dumps(rec))
    monkeypatch.setattr(M2, "AUTH", tmp_path / "auth.json")
    monkeypatch.setattr(M2, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit, match="storage amendment"):
        M2.run("x")
    (tmp_path / "auth.json").write_text(json.dumps({**rec, "m9r2_amendment_sha256": M2.R._sha(M2.AMENDMENT), "storage_gb_cap": 0.71}))
    with pytest.raises(SystemExit, match="capped at"):
        M2.run("x")
    assert not (tmp_path / "out").exists()


@needs_policy
def test_the_pilot_runs_f0_then_f1_and_meets_its_engineering_criteria_on_stand_ins(tmp_path):
    d = tmp_path / "a"
    out = M2._stage(d, M2.IN.protocol(), BUDGET, _factory(d / "provider_usage.jsonl"), CAP, episode="fake")
    assert out["stopped"] == "all planned sessions ran" and [s["arm"] for s in out["sessions"]] == ["f0", "f1"]
    for s in out["sessions"]:
        a = s["acceptance"]
        assert a["pass"] and a["target_met"], (s["arm"], a["checks"], a["levels"], s["reconciliation"]["checks"])
        assert a["levels"] == {"L1_one_request_with_valid_score_feedback": True, "L2_feedback_of_two_distinct_valid_scores": True} and a["L3_exploratory"]["gate"] is False
        assert a["L3_exploratory"]["valid_scores_of_versions_saved_after_it"] == [2]                # the second save came after the first feedback was read
        assert len(a["feedback_requests"]) == 2 and a["distinct_valid_scores_exposed"] == [1, 2] and s["first_call_checkpoint"]["pass"] is True
        assert s["reconciliation"]["usage_categories"]["cache_write_1h"] > 0 and s["reconciliation"]["unpriced_responses"] == 0
    assert out["acceptance"]["pass"] and out["acceptance"]["target_met"] and out["acceptance"]["stage"] == {"both_sessions_ran": True, "identical_rules_in_both_arms": True, "within_the_ceilings": True}
    f0, f1 = out["sessions"]
    assert f1["added_feedback"] and all(j["status"] == "ok" for j in f1["added_feedback"]) and f0["added_feedback"] == []
    sent = [json.loads(l) for l in (d / "provider_usage.jsonl").read_text().splitlines()]
    assert {x["max_tokens"] for x in sent} == {16000} and {x["ttl"] for x in sent} == {"1h"} and {x["system_sha256"] for x in sent} == {M2.system_sha256(M2.IN.protocol())}


@needs_policy
def test_one_valid_score_meets_l1_not_l2_and_is_not_a_scientific_result(tmp_path):
    d = tmp_path / "b"
    out = M2._stage(d, M2.IN.protocol(), BUDGET, _factory(d / "provider_usage.jsonl", saves=1), CAP, episode="fake")
    for s in out["sessions"]:
        a = s["acceptance"]
        assert a["levels"] == {"L1_one_request_with_valid_score_feedback": True, "L2_feedback_of_two_distinct_valid_scores": False}
        assert a["pass"] is True and a["target_met"] is False and a["checks"]["accounting_reconciles"] and a["checks"]["first_call_checkpoint_passed"]
    acc = out["acceptance"]
    assert acc["pass"] is True and acc["target_met"] is False and acc["sessions"] == {"f0": {"L1_pass": True, "L2_target_met": False}, "f1": {"L1_pass": True, "L2_target_met": False}}
    assert "not that feedback is ineffective" in acc["reading"] and "not that it was effective" in acc["reading"]


@needs_policy
def test_no_valid_score_fails_l1(tmp_path):
    d = tmp_path / "c"
    out = M2._stage(d, M2.IN.protocol(), BUDGET, _factory(d / "provider_usage.jsonl", saves=0), CAP, episode="fake")
    assert all(s["acceptance"]["levels"]["L1_one_request_with_valid_score_feedback"] is False and s["acceptance"]["pass"] is False for s in out["sessions"]) and out["acceptance"]["pass"] is False


def test_the_working_order_paragraph_is_in_the_one_system_prompt_of_both_arms():
    with M2.tempfile.TemporaryDirectory() as t:
        items = M2.IN.items("acquisition_practice", M2.IN.protocol())
        cfg = {**M2.H.A1.DEFAULTS, "precheck_cases": list(items)[:2], **M2.session_cfg()}
        h = M2.harness_class()(M2.Path(t) / "s", M2.H.H0, model_step=lambda *a: None, host=M2.IN.FakeHost(), items=items, cases=items, **cfg)
        text = h.system()
    assert text.endswith(M2.BASELINE_TEXT) and text.count("WORKING ORDER") == 1 and "feedback" in M2.BASELINE_TEXT
    for w in ("F1", "trusted-measurement", "richer", "arm"):
        assert w not in M2.BASELINE_TEXT                                                           # nothing that differs between the arms
    p = json.loads(M2.PROTOCOL.read_text())
    assert p["working_order_text_both_arms"] == M2.BASELINE_TEXT.strip() and p["methodology"]["system_prompt_sha256_both_arms"] == hashlib.sha256(text.encode()).hexdigest()
    assert set(p["acceptance_criteria_fixed_in_advance"]["levels"]) == {"L1", "L2", "L3", "delivery_is_not_effectiveness"}


def test_the_users_resource_decision_and_both_sessions_guaranteed():
    r = M2.reservation()
    assert r["every_session_guaranteed_by_the_ceilings"] == {"api_usd": True, "gpu_h": True, "simulator_runs": True}
    assert r["cold_bound_of_one_request_at_the_largest_archived_prompt_usd"]["bound"] == round(94_510 * 8 / 1e6 + 16000 * 20 / 1e6, 4)
    assert M2.session_cfg()["max_tokens"] == 16000 and M2.session_cfg()["max_cost_usd"] == 2.2 and M2.session_cfg()["max_score_calls"] == 4
    assert AH.VERSION in json.dumps(M2.protocol_record())
    o = r["resource_options"]
    assert o["gpu"]["options"][0] == {**o["gpu"]["options"][0], "id": "G1", "gpu_h_ceiling": 13.7} and o["storage"]["options"][0]["storage_gb_ceiling"] == 0.34
    assert M2.CEILINGS == {"api_usd": 4.4, "gpu_h": 13.7, "simulator_runs": 64, "storage_gb": 0.7} and M2.RESOURCE_DECISION["gpu"] == "G1" and M2.RESOURCE_DECISION["storage"] == "S1"
    assert M2.STORAGE_AMENDMENT["storage_gb"] == 0.7 and M2.STORAGE_AMENDMENT["supersedes_storage_gb"] == M2.S1_CEILINGS["storage_gb"]
    assert M2.CEILINGS["gpu_h"] >= r["worst_case_for_both_sessions"]["gpu_h"] and M2.CEILINGS["simulator_runs"] >= r["worst_case_for_both_sessions"]["simulator_runs"]
    p = json.loads(M2.PROTOCOL.read_text())
    assert "not calibrated probabilities and not guaranteed lower bounds" in p["replay_feasibility"]["status"] and "lower bounds:" not in json.dumps(p["replay_feasibility"])


def test_storage_bounds_cover_two_trace_directories_and_fit_one_session_start():
    b = M2.storage_bounds()
    assert b["episode_gb"] == 0.01 and b["collect"] == b["score"] == 0.04 and b["development"] == 0.12 and b["start_session"] == 0.22
    assert b["start_session"] <= M2.CEILINGS["storage_gb"] and 2 * M2.M9.TRACE_LIMITS["directory_bytes"] / 1e9 > M2.S1_CEILINGS["storage_gb"] / 2   # why the S1 cap was enforced per operation
    st = M2.reservation()["storage"]
    assert st["second_session_guaranteed"] is True and st["one_session_worst_case_gb"] == 0.34 and "records/_work" in st["outside_the_formulas"]   # the residual condition is disclosed


def test_the_storage_walk_guarantees_both_complete_sessions_only_from_0_70_gb():
    full = ["collect", "score", "score", "score", "score", "development"]
    w = M2.storage_walk(0.7)
    assert w["runs"] == {"f0": full, "f1": full} and w["both_complete_sessions_guaranteed"] and w["worst_case_total_gb"] == 0.68 and w["end_of_stage_check_holds"]
    assert M2.storage_walk(0.6)["runs"]["f1"] == ["collect", "score", "development"]                    # docs/scale001/m9r2/m9r2_storage_check_0_60.json
    assert M2.storage_walk(0.68)["runs"]["f1"] == ["collect", "score", "score", "score", "development"]
    assert not M2.storage_walk(0.69)["both_complete_sessions_guaranteed"] and M2.storage_walk(0.34)["runs"]["f1"] == []


class _Host:
    def __init__(self):
        self.calls, self.episode = [], "fake"

    def __call__(self, op, **kw):
        self.calls.append(op)
        return {"result": {"selection_D": 1.0}, "wall_s": 1.0, "episodes": 4}

    def close(self):
        self.calls.append("close")


def test_storage_guard_refuses_before_any_episode_and_ends_the_session(tmp_path):
    import scale001_m4a1_coder as A1
    (tmp_path / "f.bin").write_bytes(b"x" * 1000)
    inner, log = _Host(), []
    g = M2.StorageGuard(inner, tmp_path, cap_gb=0.2, episodes=4, after_gb=0.12, log=log)       # 1 kB + 0.04 + 0.12 + 0.02 GB fits under 0.2
    assert g("score", program="p")["result"] is not None and inner.calls == ["score"] and g.episode == "fake"
    g = M2.StorageGuard(inner, tmp_path, cap_gb=0.18, episodes=4, after_gb=0.12, log=log)      # 1 kB over: refused
    r = g("score", program="p")
    assert r["result"] is None and inner.calls == ["score"] and len(log) == 1 and any(k in r["detail"] for k in A1.STOPS)
    assert g("run_python", code="")["result"] is not None and g("bounds")["result"] is not None   # nothing that starts no episode is refused
    meter = M2.MT.Meter(tmp_path / "m" / "meter.jsonl", BUDGET)
    out = M2.R.MeteredHost(g, meter, "t", 4, 810.0)("score", program="p")
    s = [x for x in M2.MT.read(meter.path)[0] if x["event"] == "settle"]
    assert out["result"] is None and s[-1]["charged"]["gpu_h"] == 0 and s[-1]["charged"]["simulator_runs"] == 0 and "disk guard" in s[-1]["note"]


@needs_policy
def test_the_disk_guard_stops_a_session_within_the_cap_on_stand_ins(tmp_path, monkeypatch):
    d = tmp_path / "g"
    real = M2.storage_gb
    monkeypatch.setattr(M2, "storage_gb", lambda x: real(x) + (0.2 if list(Path(d).glob("s*/records/acquisition/*/index.jsonl")) else 0.0))   # as if the first score had written 0.2 GB
    out = M2._stage(d, M2.IN.protocol(), BUDGET, _factory(d / "provider_usage.jsonl"), S1_CAP, episode="fake")
    f0 = out["sessions"][0]
    assert f0["refused_by_the_disk_guard"] and f0["refused_by_the_disk_guard"][0]["op"] == "score"
    assert f0["execution_record"]["end"].startswith("GPU or disk allowance") and f0["acceptance"]["levels"]["L1_one_request_with_valid_score_feedback"] is True
    assert out["stopped"].startswith("stopped before session 2") and "needed to start a session" in out["stopped"]
