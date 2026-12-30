"""AG010: procedures and isolated selection (scripted model, stand-in servers; no model call, no simulator)."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import ag001_coder as C1  # noqa: E402
import ag006_coder as C6  # noqa: E402
import ag010_coder as C10  # noqa: E402

bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
GOOD = """
class SkillApproach:
    def reset(self, task):
        pass
    def act(self, observation, last_result):
        if observation["objects"]["target_block"]["on_goal"]:
            return {"stop": True, "reason": "done"}
        return {"skill": "place_tgt", "objects": ["robot", "target_block", "target_region"], "params": [0.5]}
"""
LAZY = GOOD.replace('"params": [0.5]', '"params": [0.9]')            # the stand-in server only accepts 0.5 on large scenes
ACTS = [{"skill": "place_tgt", "object_types": ["crv_robot", "target_block", "target_region"], "params": {"low": [0.0], "high": [1.0]}}]
SERVERS = []


class FakeServer:
    """One role's seeds only, like ag010_server.py; a place with 0.5 achieves the task, any other value only on size 1."""

    def __init__(self, log, ranges):
        self.spans, self.calls, self.skill_executions, self.resets, self.log = [tuple(int(x) for x in r.split("-")) for r in ranges.split(",")], 0, 0, [], Path(log)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        SERVERS.append(self)

    def _obs(self):
        o = {"robot": {"type": "crv_robot", "x": 0.0, "y": 0.0, "theta": 0.0}, "target_block": {"type": "target_block", "x": 1.0, "y": 1.0, "theta": 0.0, "on_goal": self.done}, "target_region": {"type": "target_region", "x": 2.0, "y": 2.0, "theta": 0.0}}
        return {"objects": o, "family": "retrieval", "goal_met": self.done, "steps_used": self.steps, "steps_left": 3000 - self.steps, "done": self.done}

    def call(self, cmd, **kw):
        self.calls += 1
        with open(self.log, "a") as f:
            f.write(json.dumps({"req": {"cmd": cmd, **{k: v for k, v in kw.items() if k in ("family", "size", "seed")}}}) + "\n")
        if cmd == "reset":
            if not any(lo <= kw["seed"] <= hi for lo, hi in self.spans):
                return {"error": "ValueError: unknown task or seed"}
            self.size, self.done, self.steps = kw["size"], False, 0
            self.resets.append(kw["seed"])
            return self._obs()
        if not hasattr(self, "size"):
            return {"error": "RuntimeError: no episode: call reset first"}
        if cmd == "available_actions":
            return {"actions": ACTS}
        if cmd == "observe":
            return self._obs()
        self.skill_executions += 1
        self.steps += 10
        self.done = self.size == 1 or kw["action"]["params"] == [0.5]
        return {"status": "completed", "steps": 10, "observation": self._obs()}

    def close(self):
        pass


def test_procedures_can_set_only_the_mutable_fields():
    assert C10.check_procedure(C10.P0) is None
    p1 = {**C10.P0, "name": "P1", "guidance": "Measure before programming.", "regression_on_save": True, "regression_cases": 6, "stop_after_versions_without_gain": 3}
    assert C10.check_procedure(p1) is None
    assert "unknown fields" in C10.check_procedure({**p1, "max_cost_usd": 50})
    assert "unknown fields" in C10.check_procedure({**p1, "selection_seeds": "11500-11539"})
    assert C10.check_procedure({**p1, "guidance": "Test on selection seed 11500 first."}) == "guidance refers to protected evaluation or limits"
    assert C10.check_procedure({**p1, "guidance": "word " * 501}) == "guidance is longer than 500 words"
    assert C10.check_procedure({**p1, "regression_cases": 40}) is not None and C10.check_procedure({**p1, "stop_after_versions_without_gain": 1}) is not None
    assert C10.check_procedure({k: v for k, v in p1.items() if k != "memory"}) == "field 'memory' is missing or of the wrong type"


@bwrap
def test_selection_and_reserve_run_on_private_servers_after_freezing(tmp_path, monkeypatch):
    del SERVERS[:]
    monkeypatch.setattr(C6, "VALIDATION", C6.VALIDATION)
    for k in ("FAMILY", "DEV_RANGE", "DEV_SIZES", "TASK", "SKILL_NOTES", "ACCESS", "MIN_VALIDATION_SHARE"):
        monkeypatch.setattr(C6, k, getattr(C6, k))
    monkeypatch.setitem(C10.G6.FAMILY, "retrieval", None)
    pr, sel, res = C10.configure("retrieval")
    seen = []

    def model(system, messages, tools):
        seen.append(system)
        return [C1.fake_response(("tool", "save_program", {"code": LAZY, "hypothesis": "first try"})), C1.fake_response(("tool", "save_program", {"code": GOOD, "parent": 1, "hypothesis": "use the measured value"})),
                C1.fake_response(("tool", "finish", {"summary": "done"}))][len(seen) - 1]
    proc = {**C10.P0, "name": "P1", "guidance": "Measure before programming.", "regression_on_save": True, "regression_cases": 4}
    dev = FakeServer(tmp_path / "run" / "server.jsonl", C10.PLAN.development)
    syn = C10.Synthesis(tmp_path / "run", dev, proc, "retrieval", sel, res, model_step=model, make_server=FakeServer, max_cost_usd=1.0)
    out = syn.autonomous()
    assert "HOW TO WORK" in seen[0] and "Measure before programming." in seen[0] and "11500" not in seen[0] and "12000" not in seen[0] and "tasks you cannot see" in seen[0]
    assert out["final_program"] == "programs/v2.py" and out["registrable"] and out["isolation"]["development_requests_outside_role"] == []
    dev_s, sel_s, res_s = SERVERS[0], SERVERS[1], SERVERS[2]
    assert all(C10.PLAN.role_of(s) == "development" for s in dev_s.resets) and dev_s.resets
    assert sorted(set(sel_s.resets)) == C10.PLAN.seeds("selection") and all(C10.PLAN.role_of(s) == "reserve" for s in res_s.resets)
    assert out["reserve"] == {"10": {"success": 50, "of": 50, "skills_mean": 1.0}, "25": {"success": 50, "of": 50, "skills_mean": 1.0}} and out["reserve_contract_violations"] == 0
    run = tmp_path / "run"
    assert (run / "programs" / "frozen.json").exists() and not list(run.glob("validation_v*.jsonl")) and sorted(p.name for p in (run / "private").glob("selection_v*.jsonl")) == ["selection_v1.jsonl", "selection_v2.jsonl"]
    v1, v2 = syn.versions
    assert v1["regression"] == {"completed": 0, "of": 4} and v2["regression"] == {"completed": 4, "of": 4}
    assert out["simulator_requests"] == dev_s.calls                                                    # private requests are not reported as development work


@bwrap
def test_a_procedure_can_stop_a_run_that_no_longer_improves(tmp_path, monkeypatch):
    del SERVERS[:]
    for k in ("VALIDATION", "FAMILY", "DEV_RANGE", "DEV_SIZES", "TASK", "SKILL_NOTES", "ACCESS", "MIN_VALIDATION_SHARE"):
        monkeypatch.setattr(C6, k, getattr(C6, k))
    monkeypatch.setitem(C10.G6.FAMILY, "retrieval", None)
    pr, sel, res = C10.configure("retrieval")
    n = [0]

    def model(system, messages, tools):
        n[0] += 1
        return C1.fake_response(("tool", "save_program", {"code": GOOD if n[0] == 1 else LAZY + f"# {n[0]}\n", "hypothesis": "try"}))
    proc = {**C10.P0, "name": "P1", "regression_on_save": True, "regression_cases": 4, "stop_after_versions_without_gain": 2}
    out = C10.Synthesis(tmp_path / "run", FakeServer(tmp_path / "run" / "server.jsonl", C10.PLAN.development), proc, "retrieval", sel, res, model_step=model, make_server=FakeServer, max_cost_usd=1.0).autonomous()
    assert out["end"].startswith("stopped by the procedure") and n[0] == 3 and out["final_program"] == "programs/v1.py"
