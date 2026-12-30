"""AG011-Q: the harness side of a Qwen-initiated repair (no model call, no simulator)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import ag006_agent as G6  # noqa: E402
import ag011q_stream as Q  # noqa: E402

OLD = "class SkillApproach:\n    def reset(self, task):\n        pass\n\n    def act(self, observation, last_result):\n        return {'stop': True, 'reason': 'old'}\n"
NEW = OLD.replace("'old'", "'new'")


def episode(aid, ok, asked):
    return {"family": "clutter", "size": 3, "seed": 1, "success": ok, "artifacts_used": [aid], "executed_by_proposal": 80, "end_class": "goal_verified" if ok else "repair_request_recorded" if asked else "limit", "repair_request_recorded": asked and not ok, "capability_requests": []}


def val(done):
    return "".join(json.dumps({"size": 3, "seed": s, "success": s in done, "program_error": None, "invalid_actions": 0}) + "\n" for s in range(10))


def setup(tmp_path, cand_done, selected=2):
    reg = tmp_path / "reg"
    aid = G6.register(reg, OLD, "clutter", "stores blocks", "test", "5 of 10")["artifact_id"]
    ledger, budget = tmp_path / "ledger.json", tmp_path / "budget.json"
    calls = []

    def synthesize(run_dir, request, cap, ledger_):
        calls.append(cap)
        d = Path(run_dir) / "programs"
        d.mkdir(parents=True)
        (d / "v1.py").write_text(OLD)
        (d / "v2.py").write_text(NEW)
        (Path(run_dir) / "validation_v1.jsonl").write_text(val({0, 1, 2, 3, 4}))
        (Path(run_dir) / "validation_v2.jsonl").write_text(val(cand_done))
        return {"end": "finished", "turns": 3, "estimated_cost_usd": 1.0, "versions": [1, 2], "selection": {"selected": selected}, "model": "stub"}
    return reg, aid, str(ledger), synthesize, calls


def test_requests_are_recorded_until_the_harness_validates_a_deficiency(tmp_path, monkeypatch):
    reg, aid, ledger, synth, calls = setup(tmp_path, set(range(9)))
    monkeypatch.setattr(Q.ag006_budget, "authorize", lambda *a, **k: None)
    req = {"artifact_id": aid, "family": "clutter", "qwen_requests": []}
    d = Q.harness_decision(reg, [episode(aid, False, True), episode(aid, True, False)], req, tmp_path / "r1", ledger, 4.5, synth)
    assert d["outcome"] == "recorded; deficiency not validated yet" and calls == []                                    # one failed task is not a deficiency
    d = Q.harness_decision(reg, [episode(aid, False, False)] * 3 + [episode(aid, False, True)], req, tmp_path / "r2", ledger, 4.5, synth)
    assert d["outcome"] == "recorded; deficiency not validated yet" and calls == []                                    # failures without Qwen's requests do not start a Qwen-initiated repair
    d = Q.harness_decision(reg, [episode(aid, False, True)] * 3, req, tmp_path / "r3", ledger, 4.5, synth)
    assert d["outcome"] == "promoted" and calls == [4.5] and [s["step"] for s in d["steps"]][:4] == ["deficiency validation", "alternative providers", "repair limits", "budget"]
    idx = G6.load_registry(reg)
    assert list(idx) == [d["promoted"]] and idx[d["promoted"]]["supersedes"] == [aid] and (reg / "providers" / f"{aid}.py").read_text() == OLD
    d = Q.harness_decision(reg, [episode(d["promoted"], False, True)] * 3, {**req, "artifact_id": d["promoted"]}, tmp_path / "r4", ledger, 4.5, synth)
    assert d["outcome"].startswith("no repair: the repair budget for this provider's lineage") and calls == [4.5]         # the lineage limit holds for the promoted provider


def test_budget_refusal_and_gate_refusal_keep_the_incumbent(tmp_path, monkeypatch):
    reg, aid, ledger, synth, calls = setup(tmp_path, {0, 1, 2, 3, 4, 5})
    req = {"artifact_id": aid, "family": "clutter", "qwen_requests": []}
    recs = [episode(aid, False, True)] * 3

    def refuse(*a, **k):
        raise SystemExit("budget: ceiling would be exceeded")
    monkeypatch.setattr(Q.ag006_budget, "authorize", refuse)
    d = Q.harness_decision(reg, recs, req, tmp_path / "r1", ledger, 4.5, synth)
    assert d["outcome"] == "no repair: budget" and calls == [] and list(G6.load_registry(reg)) == [aid]
    reg2, aid2, ledger2, synth2, calls2 = setup(tmp_path / "b", {0, 1, 2, 3, 4, 5})
    monkeypatch.setattr(Q.ag006_budget, "authorize", lambda *a, **k: None)
    d = Q.harness_decision(reg2, recs, {**req, "artifact_id": aid2}, tmp_path / "r2", ledger2, 4.5, synth2)
    assert d["outcome"].startswith("candidate not promoted") and list(G6.load_registry(reg2)) == [aid2] and calls2 == [4.5]     # one more episode is not a meaningful improvement
    reg3, aid3, ledger3, synth3, calls3 = setup(tmp_path / "c", set(range(9)), selected=1)
    d = Q.harness_decision(reg3, recs, {**req, "artifact_id": aid3}, tmp_path / "r3", ledger3, 4.5, synth3)
    assert d["outcome"].startswith("no candidate better than the incumbent") and list(G6.load_registry(reg3)) == [aid3]
