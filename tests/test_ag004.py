"""AG004: the stop gate (with AG002's recorded stop decisions as regression cases), skill proposals, and the Qwen adapter
for a skill backend driven by a FAKE skill server and a SCRIPTED model (no simulator, no model server, no API call)."""
import json
import shutil
from pathlib import Path

import pytest

import ag004_agent as G
from robot_agent.llm import AssistantTurn, call
from robot_agent.termination import INSIST, NO_PROGRESS, StopGate

ROOT = Path(__file__).resolve().parents[1]
bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
ACTIONS = [{"skill": "robot_press_button", "object_types": ["crv_robot", "circle"], "params": {"low": [0.0], "high": [0.0]}}, {"skill": "pick_stick", "object_types": ["crv_robot", "rectangle"], "params": {"low": [0.0, 0.0], "high": [1.0, 1.0]}},
           {"skill": "stick_press_button", "object_types": ["crv_robot", "rectangle", "circle"], "params": {"low": [0.0], "high": [0.0]}}, {"skill": "place_stick", "object_types": ["crv_robot", "rectangle"], "params": {"low": [0.0], "high": [0.0]}}]
PRESS_ALL = """
class SkillApproach:
    def reset(self, task):
        pass
    def act(self, observation, last_result):
        left = sorted(n for n, x in observation["objects"].items() if n.startswith("button") and not x["pressed"])
        if not left:
            return {"stop": True, "reason": "all pressed"}
        return {"skill": "robot_press_button", "objects": ["robot", left[0]], "params": [0.0]}
"""


# ---------------------------------------------------------------- the stop gate

def test_one_failed_tool_call_is_not_evidence_and_three_in_a_row_are():
    g = StopGate()
    g.tool_result("invoke_registered_tool", False)
    d = g.request()
    assert not d["accepted"] and "STOP_NOT_JUSTIFIED" in d["missing"] and "1 of 3 consecutive tool failures" in d["missing"]
    g.tool_result("invoke_registered_tool", False)
    g.tool_result("invoke_registered_tool", True)                    # a success in between resets the count
    g.tool_result("invoke_registered_tool", False)
    assert not g.request()["accepted"]
    g = StopGate()
    for _ in range(3):
        g.tool_result("invoke_registered_tool", False)
    assert g.request() == {"accepted": True, "class": "agent_stop", "evidence": "invoke_registered_tool failed 3 times in a row"}


def test_refusal_streaks_program_stop_no_progress_and_budget_are_evidence_and_progress_clears_them():
    g = StopGate()
    g.execution("cube", "refused", False)
    g.execution("cube", "refused", False)
    assert g.evidence() is None
    g.execution("other", "completed", True)                           # another object moving does not clear cube's streak
    g.execution("cube", "refused", False)
    assert g.evidence() == "cube was refused 3 times in a row"
    g = StopGate()
    g.program_said_stop()
    assert g.request()["evidence"] == "the registered program has nothing left to try"
    g.execution("x", "completed", True)                               # progress afterwards: the old stop no longer stands
    assert g.evidence() is None
    for _ in range(NO_PROGRESS):
        g.execution("x", "completed", False)
    assert "made no progress" in g.evidence()
    g = StopGate()
    g.budget(True)
    assert g.request()["evidence"] == "the budget is exhausted"


def test_an_insisting_agent_is_not_forced_to_loop_and_the_stop_is_labelled_unsupported():
    g = StopGate()
    ds = [g.request() for _ in range(INSIST)]
    assert [d["accepted"] for d in ds] == [False] * (INSIST - 1) + [True] and ds[-1]["class"] == "agent_stop_unsupported" and ds[-1]["evidence"] is None


def test_ag002s_recorded_stop_decisions_through_the_gate():
    """AG002's 19 stop_task episodes. The 12 unrecoverable ones stay accepted. Of the 4 early stops in episodes that were
    still solvable, the 2 made after a SINGLE tool failure are now rejected; the other 2 came after three invalid
    proposals in a row from the hand-written program, which is evidence by the gate's rule, so they stay accepted."""
    cases = json.loads((ROOT / "docs/agent_ag004/ag002_stop_cases.json").read_text())["cases"]
    assert len(cases) == 19

    def decision(c):
        g = StopGate()
        for e in c["events"]:
            if e[0] == "tool":
                g.tool_result(e[1], e[2])
            elif e[0] == "program_stop":
                g.program_said_stop()
            elif e[0] == "execution":
                g.execution(e[1], e[2], e[3])
            elif e[0] == "stop_request":
                return g.request()
    out = [(c, decision(c)) for c in cases]
    assert all(d["accepted"] and d["class"] == "agent_stop" for c, d in out if c["unrecoverable_by_construction"]) and sum(c["unrecoverable_by_construction"] for c in cases) == 12
    early = [(c, d) for c, d in out if not c["unrecoverable_by_construction"]]
    solvable = [(c, d) for c, d in early if c["scripted_follower_completed"] is not False]      # the follower completed it, or (phase A) the program alone does
    rejected = {c["run"].split("_", 3)[-1] + "/" + c["scenario"] for c, d in solvable if not d["accepted"]}
    assert len(early) == 7 and len(solvable) == 4 and rejected == {"claude_sandbox_once/heldout_00", "claude_sandbox_once/heldout_14"}
    assert all(d["evidence"] == "invoke_registered_tool failed 3 times in a row" for c, d in solvable if d["accepted"])
    assert all(d["accepted"] for c, d in early if c["scripted_follower_completed"] is False)          # the cases a scripted orchestrator fails too


# ---------------------------------------------------------------- skill proposals

OBS = {"objects": {"robot": {"x": 1.0, "y": 0.5, "theta": 0.0}, "stick": {"x": 2.0, "y": 0.7, "theta": 0.0}, "button0": {"x": 0.5, "y": 0.5, "theta": 0.0, "pressed": False}, "button1": {"x": 0.5, "y": 2.0, "theta": 0.0, "pressed": False}}}


def test_skill_proposals_keep_ag002s_contract():
    s = G.SkillProposalStore()
    pub = s.issue("e1", 0, OBS, "prog", "h", {"skill": "pick_stick", "objects": ["robot", "stick"], "params": [0.5, 0.1], "junk": 1}, ACTIONS)
    pid = pub["proposal_id"]
    assert set(pub) == {"proposal_id", "summary", "from", "valid_for"} and "pick_stick(robot, stick)" in pub["summary"]
    a, err = s.take(pid, "e1", 0, OBS, "h")
    assert err is None and a == {"skill": "pick_stick", "objects": ["robot", "stick"], "params": [0.5, 0.1]}
    a["params"][0] = 0.9
    assert s.take(pid, "e1", 0, OBS, "h")[0]["params"] == [0.5, 0.1]                                   # a copy: the stored action cannot be edited
    assert s.take(pid, "e2", 0, OBS, "h")[1]["code"] == "CROSS_EPISODE" and s.take("p-x", "e1", 0, OBS, "h")[1]["code"] == "UNKNOWN_PROPOSAL"
    pressed = {"objects": {**OBS["objects"], "button0": {**OBS["objects"]["button0"], "pressed": True}}}
    assert s.take(pid, "e1", 0, pressed, "h")[1]["code"] == "STALE_PROPOSAL" and s.take(pid, "e1", 0, OBS, "h")[1]["code"] == "PROPOSAL_CONSUMED"
    new = lambda: s.issue("e1", 0, OBS, "prog", "h", {"skill": "place_stick", "objects": ["robot", "stick"], "params": [0.0]}, ACTIONS)["proposal_id"]  # noqa: E731
    assert s.take(new(), "e1", 1, OBS, "h")[1]["code"] == "STALE_PROPOSAL" and s.take(new(), "e1", 0, OBS, "h2")[1]["code"] == "PROGRAM_CHANGED"
    p = new()
    s.consumed(p, "completed")
    assert s.take(p, "e1", 0, OBS, "h")[1]["code"] == "PROPOSAL_CONSUMED"
    for bad, word in (({"skill": "fly", "objects": [], "params": []}, "unknown skill"), ({"skill": "pick_stick", "objects": ["robot", "button0"], "params": [0.5, 0.1]}, "wrong kind"),
                      ({"skill": "pick_stick", "objects": ["robot", "stick"], "params": [0.5, 2.0]}, "params must be"), ({"skill": "pick_stick", "objects": ["robot", "ghost"], "params": [0.5, 0.1]}, "object names from the scene"), ("x", "not a dict")):
        assert word in G.check_skill_action(bad, OBS, ACTIONS)
        with pytest.raises(ValueError):
            s.issue("e1", 0, OBS, "prog", "h", bad, ACTIONS)


# ---------------------------------------------------------------- the adapter with a fake skill server

class FakeServer:
    """Three buttons; robot_press_button presses its button unless it is `blocked`; nothing else presses anything."""

    def __init__(self, blocked=()):
        self.blocked, self.executed = set(blocked), []

    def _obs(self):
        o = {"robot": {"type": "crv_robot", "x": 1.0, "y": 0.5, "theta": 0.0}, "stick": {"type": "rectangle", "x": 2.0, "y": 0.7, "theta": 0.0, "height": 1.25}}
        o.update({f"button{i}": {"type": "circle", "x": 0.5 + i, "y": 0.5, "theta": 0.0, "pressed": p} for i, p in enumerate(self.pressed)})
        return {"objects": o, "goal_met": all(self.pressed), "steps_used": self.steps, "steps_left": 3000 - self.steps, "done": all(self.pressed)}

    def call(self, cmd, **kw):
        if cmd == "reset":
            self.pressed, self.steps = [False] * kw["buttons"], 0
            return self._obs()
        if cmd == "available_actions":
            return {"actions": ACTIONS}
        if cmd == "observe":
            return self._obs()
        a = kw["action"]
        self.executed.append(a)
        self.steps += 10
        if a["skill"] == "robot_press_button" and a["objects"][1] not in self.blocked:
            self.pressed[int(a["objects"][1][-1])] = True
        return {"status": "completed", "steps": 10, "observation": self._obs()}


class Scripted:
    def __init__(self, policy):
        self.policy, self.n = policy, 0

    def step(self, system, messages, tools):
        self.tools = [t["name"] for t in tools]
        calls = self.policy(self.n, next((m for m in reversed(messages) if m["role"] == "tool"), None))
        self.n += 1
        return AssistantTurn(tool_calls=[call(n, **a) for n, a in calls])


def registry(tmp_path, code=PRESS_ALL):
    (tmp_path / "prog.py").write_text(code)
    e = G.make_registry(tmp_path / "reg", tmp_path / "prog.py", "test", "test")
    return G.load_registry(tmp_path / "reg"), tmp_path / "reg", e["artifact_id"]


@bwrap
def test_the_follower_completes_through_proposals_and_recovers_from_one_tool_failure(tmp_path):
    reg, reg_dir, aid = registry(tmp_path)
    srv = FakeServer()
    r = G.episode(srv, G.Follower(aid), "follower", reg, reg_dir, 3, 0)
    assert r["success"] and r["end_class"] == "goal_verified" and r["executed_by_proposal"] == r["skill_executions"] == 3 and r["executed_directly"] == 0
    assert [p["action"] for p in r["proposal_log"]] == srv.executed and all(p["state"] == "consumed" for p in r["proposal_log"])
    r = G.episode(FakeServer(), G.Follower(aid), "follower", reg, reg_dir, 3, 0, event="sandbox_once", at=1)
    assert r["success"] and r["tool_failures"] == 1 and r["stop_requests"] == 0 and r["event_applied"] == 1


@bwrap
def test_a_stop_after_one_tool_failure_is_rejected_and_the_episode_still_completes(tmp_path):
    reg, reg_dir, aid = registry(tmp_path)

    def hasty(n, m):                                 # AG002's failure: give up at the first failed tool call
        if m and m["name"] == "invoke_registered_tool" and m["content"]["status"] == "failed":
            return [("stop_task", {"reason": "the planning tool failed"})]
        if m and m["name"] == "invoke_registered_tool" and m["content"]["status"] == "ok" and "proposal_id" in m["content"]["result"]:
            return [("execute_proposal", {"proposal_id": m["content"]["result"]["proposal_id"]})]
        return [("invoke_registered_tool", {"artifact_id": aid})]
    r = G.episode(FakeServer(), Scripted(hasty), "helper", reg, reg_dir, 3, 0, event="sandbox_once", at=0)
    assert r["success"] and r["end_class"] == "goal_verified" and r["stop_requests"] == 1 and r["stop_rejected"] == 1
    rej = next(s for s in r["steps"] if s["selected_tool"] == "stop_task")
    assert rej["tool_result"]["status"] == "rejected" and "STOP_NOT_JUSTIFIED" in rej["tool_result"]["error"] and rej["stop_decision"]["accepted"] is False


@bwrap
def test_a_tool_that_stays_down_and_a_program_that_says_stop_are_accepted_as_agent_stops(tmp_path):
    reg, reg_dir, aid = registry(tmp_path)
    r = G.episode(FakeServer(), G.Follower(aid), "follower", reg, reg_dir, 3, 0, event="tool_down")
    assert not r["success"] and r["end_class"] == "agent_stop" and r["tool_failures"] == 3 and r["stop_rejected"] == 0 and r["skill_executions"] == 0
    assert r["steps"][2]["tool_result"]["error"].startswith("the program could not run") and next(s for s in r["steps"] if s["selected_tool"] == "stop_task")["stop_decision"]["evidence"] == "invoke_registered_tool failed 3 times in a row"
    code = PRESS_ALL.replace('return {"skill": "robot_press_button"', 'return {"stop": True, "reason": "cannot"} if last_result else {"skill": "robot_press_button"')
    (tmp_path / "b").mkdir()
    reg, reg_dir, aid = registry(tmp_path / "b", code)
    r = G.episode(FakeServer(blocked={"button0"}), G.Follower(aid), "follower", reg, reg_dir, 3, 0)
    assert not r["success"] and r["end_class"] == "agent_stop" and r["skill_executions"] == 1 and r["pressed"] == 0


@bwrap
def test_direct_skills_are_validated_and_cannot_override_an_open_proposal(tmp_path):
    reg, reg_dir, aid = registry(tmp_path)

    def p(n, m):
        return [[("invoke_registered_tool", {"artifact_id": aid})], [("execute_skill", {"skill": "robot_press_button", "objects": ["robot", "button2"], "params": [0.0]})],
                [("decline_proposal", {"proposal_id": "?", "reason": "x"})], [("execute_skill", {"skill": "pick_stick", "objects": ["robot", "stick"], "params": [0.5, 7.0]})],
                [("finish", {"summary": "done"})], [("stop_task", {"reason": "x"})], [("stop_task", {"reason": "x"})], [("stop_task", {"reason": "x"})]][n]
    srv = FakeServer()
    r = G.episode(srv, Scripted(p), "helper", reg, reg_dir, 3, 0)
    st = [(s["selected_tool"], s["tool_result"]["status"], (s["tool_result"]["error"] or "").split(":")[0]) for s in r["steps"]]
    assert st[1] == ("execute_skill", "rejected", "PROPOSAL_PENDING") and st[2][1] == "rejected" and st[3] == ("execute_skill", "rejected", "PROPOSAL_PENDING") and st[4] == ("finish", "rejected", "GOAL_NOT_MET")
    assert srv.executed == [] and r["end_class"] == "agent_stop_unsupported" and r["stop_rejected"] == 2 and not r["success"]
    alone = G.episode(FakeServer(), Scripted(lambda n, m: [("execute_skill", {"skill": "robot_press_button", "objects": ["robot", f"button{n}"], "params": [0.0]})] if n < 3 else [("finish", {"summary": "done"})]), "alone", {}, None, 3, 0)
    assert alone["success"] and alone["end_class"] == "goal_verified" and alone["executed_directly"] == 3 and "invoke_registered_tool" not in alone["steps"][0]["available_tools"]


def test_the_reference_program_passes_the_static_check_and_is_not_importing_the_environment():
    src = (ROOT / "ag004_reference_program.py").read_text()
    assert G.static_check(src) == [] and "kinder" not in src.replace("KinDER", "") and "MUST NOT BE SHOWN TO A CODING AGENT" in src
    assert "import os" in G.static_check("import os\nclass SkillApproach:\n    def reset(self, t):\n        pass\n    def act(self, o, l):\n        return {}\n")[0]
