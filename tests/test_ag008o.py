"""AG008-O / AG008-Q: bounded capability executor and dry-run repair request (no model call, no simulator)."""
import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("t6", ROOT / "tests/test_ag006.py")
t6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t6)
import ag006_agent as G6  # noqa: E402
import ag008o_agent as O  # noqa: E402

bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")


class Stuck(t6.Fake6):
    """Skills run to completion and achieve nothing."""

    def call(self, cmd, **kw):
        if cmd == "execute_action":
            self.calls += 1
            self.executed.append(kw["action"])
            self.steps += 10
            return {"status": "completed", "steps": 10, "observation": self._obs()}
        return super().call(cmd, **kw)


def script(*calls):
    it = iter(calls)
    return t6.Scripted(lambda n, m: [next(it)])


def regs(tmp_path):
    reg = tmp_path / "reg"
    sb = G6.register(reg, t6.PRESS, "stickbutton", "presses buttons", "test", "ok")["artifact_id"]
    cl = G6.register(reg, t6.STORE, "clutter", "stores blocks", "test", "ok")["artifact_id"]
    return reg, sb, cl


@bwrap
def test_executor_completes_in_two_qwen_turns_and_every_action_is_a_consumed_proposal(tmp_path):
    reg, sb, cl = regs(tmp_path)
    srv = t6.Fake6()
    r = O.episode(srv, script(("run_capability", {"artifact_id": cl}), ("finish", {"summary": "done"})), reg, "clutter", 7, 0)
    assert r["success"] and r["turns"] <= 2 and r["skill_executions"] == 7 == len(srv.executed) and r["executed_by_proposal"] == 7 and r["executed_directly"] == 0
    assert r["proposals_issued"] == 7 and all(p["state"] != "open" and p["outcome"] == "completed" for p in r["proposal_log"]) and r["artifacts_used"] == [cl]
    assert [x["executed_action"] for x in r["executed_actions"]] == srv.executed                                         # what ran is exactly what was proposed


@bwrap
def test_executor_budget_and_no_progress_bound_the_run(tmp_path):
    reg, sb, cl = regs(tmp_path)
    r = O.episode(t6.Fake6(), script(("run_capability", {"artifact_id": cl}), ("run_capability", {"artifact_id": cl}), ("finish", {"summary": "done"})), reg, "clutter", 7, 0, max_skills=4)
    assert r["success"] and r["run_capability_calls"] == 2 and r["skill_executions"] == 7 and r["steps"][0]["executor"]["ended_because"] == "executor budget used"
    srv = Stuck()
    r = O.episode(srv, script(("run_capability", {"artifact_id": cl}), ("stop_task", {"reason": "no progress"})), reg, "clutter", 3, 0)
    assert not r["success"] and len(srv.executed) == O.NO_PROGRESS_LIMIT and "made no progress" in r["steps"][0]["executor"]["ended_because"] and r["end_class"] != "goal_verified"


@bwrap
def test_wrong_family_capability_executes_nothing(tmp_path):
    reg, sb, cl = regs(tmp_path)
    srv = t6.Fake6()
    r = O.episode(srv, script(("run_capability", {"artifact_id": sb}), ("run_capability", {"artifact_id": cl}), ("finish", {"summary": "done"})), reg, "clutter", 3, 0)
    assert r["wrong_family_invocations"] == 1 and r["steps"][0]["executor"]["skills_executed"] == 0 and r["success"] and r["artifacts_used"] == [cl]


@bwrap
def test_a_changed_registered_file_is_refused(tmp_path):
    reg, sb, cl = regs(tmp_path)
    (reg / f"{cl}.py").write_text(t6.STORE + "\n# changed\n")
    srv = t6.Fake6()
    r = O.episode(srv, script(("run_capability", {"artifact_id": cl}), ("stop_task", {"reason": "x"})), reg, "clutter", 3, 0, max_turns=2)
    assert srv.executed == [] and "does not match its recorded hash" in r["steps"][0]["tool_result"]["error"]


@bwrap
def test_repair_request_needs_use_and_failure_and_is_only_recorded(tmp_path):
    reg, sb, cl = regs(tmp_path)
    rep = {"artifact_id": cl, "observed_failure": "blocks are not stored", "evidence": "eight skills without progress"}
    r = O.episode(Stuck(), script(("request_capability_repair", rep), ("request_capability_repair", {**rep, "artifact_id": sb}), ("run_capability", {"artifact_id": cl}), ("request_capability_repair", rep)), reg, "clutter", 3, 0)
    d = [x["decision"] for x in r["repair_requests"]]
    assert d[0].startswith("rejected: the capability has not been shown") and d[1].startswith("rejected: not a registered capability for this kind") and d[2].startswith("recorded (dry run)")
    assert r["end_class"] == "repair_request_recorded" and r["repair_request_recorded"] and r["repair_requests"][2]["harness_evidence"] == {"skills_executed_by_this_capability": 8, "runs_that_ended_without_completing": 1, "task_achieved": False}
    assert sorted(G6.load_registry(reg)) == sorted([sb, cl])                                                            # nothing was synthesized, replaced or removed
    ok = O.episode(t6.Fake6(), script(("run_capability", {"artifact_id": cl}), ("request_capability_repair", rep), ("finish", {"summary": "done"})), reg, "clutter", 3, 0)
    assert ok["success"] and not ok["repair_request_recorded"]
