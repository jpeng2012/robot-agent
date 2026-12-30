"""AG006: research memory, the campaign budget guard, the two synthesis conditions, the candidate archive, and capability
selection across two task families, with a FAKE multi-family server and SCRIPTED models (no simulator, no API call)."""
import json
import shutil
from pathlib import Path

import pytest

import ag001_coder as C1
import ag006_agent as G6
import ag006_budget as BUD
import ag006_coder as C6
from robot_agent.llm import AssistantTurn, call
from robot_agent.research_memory import ResearchMemory, check, render

ROOT = Path(__file__).resolve().parents[1]
bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
STORE = """
class SkillApproach:
    def reset(self, task):
        pass
    def act(self, observation, last_result):
        left = sorted(n for n, x in observation["objects"].items() if n.startswith("block") and not x["in_shelf"])
        if not left:
            return {"stop": True, "reason": "all stored"}
        return {"skill": "place_block_on_shelf", "objects": ["robot", left[0], "shelf"], "params": [0.5, 0.5]}
"""
PRESS = STORE.replace('        left = sorted', '        stick = observation["objects"]["stick"]          # like the real capability, it reads its own family\'s objects\n        left = sorted').replace('"block"', '"button"').replace('x["in_shelf"]', 'x["pressed"]').replace('"place_block_on_shelf", "objects": ["robot", left[0], "shelf"], "params": [0.5, 0.5]', '"robot_press_button", "objects": ["robot", left[0]], "params": [0.0]')
ACTS = {"clutter": [{"skill": "place_block_on_shelf", "object_types": ["crv_robot", "target_block", "shelf"], "params": {"low": [0.01, 0.1], "high": [0.99, 0.95]}}],
        "stickbutton": [{"skill": "robot_press_button", "object_types": ["crv_robot", "circle"], "params": {"low": [0.0], "high": [0.0]}}]}


class Fake6:
    """Two families. The planner solves size-1 tasks only. A place (clutter) or a press (stickbutton) finishes one item."""

    def __init__(self):
        self.calls = self.skill_executions = 0
        self.executed = []

    def _obs(self):
        if self.fam == "clutter":
            o = {"robot": {"type": "crv_robot", "x": 1.0, "y": 0.5, "theta": 0.0}, "shelf": {"type": "shelf", "x": 0.0, "y": 2.6, "theta": 0.0}}
            o.update({f"block{i}": {"type": "target_block", "x": 0.5 + i, "y": 0.5, "theta": 0.0, "in_shelf": d} for i, d in enumerate(self.done)})
        else:
            o = {"robot": {"type": "crv_robot", "x": 1.0, "y": 0.5, "theta": 0.0}, "stick": {"type": "rectangle", "x": 2.0, "y": 0.7, "theta": 0.0}}
            o.update({f"button{i}": {"type": "circle", "x": 0.5 + i, "y": 0.5, "theta": 0.0, "pressed": d} for i, d in enumerate(self.done)})
        return {"objects": o, "family": self.fam, "goal_met": all(self.done), "steps_used": self.steps, "steps_left": 3000 - self.steps, "done": all(self.done)}

    def call(self, cmd, **kw):
        self.calls += 1
        if cmd == "reset":
            self.fam, self.done, self.steps = kw["family"], [False] * kw["size"], 0
            return self._obs()
        if not hasattr(self, "fam"):
            return {"error": "RuntimeError: no episode"}
        if cmd == "available_actions":
            return {"actions": ACTS[self.fam]}
        if cmd == "observe":
            return self._obs()
        if cmd == "run_planner":
            if len(self.done) == 1:
                self.done = [True]
                return {"status": "plan_executed", "planning_s": 0.1, "steps": 5, "observation": self._obs()}
            return {"status": "no_plan_found", "reason": "AgentFailure: No plan found", "planning_s": 1.0, "steps": 0, "observation": self._obs()}
        a = kw["action"]
        self.executed.append(a)
        self.skill_executions += 1
        self.steps += 10
        self.done[int(a["objects"][1][-1])] = True
        return {"status": "completed", "steps": 10, "observation": self._obs()}

    def close(self):
        pass


class Scripted:
    def __init__(self, policy):
        self.policy, self.n = policy, 0

    def step(self, system, messages, tools):
        self.tools, self.system = {t["name"]: t for t in tools}, system
        calls = self.policy(self.n, next((m for m in reversed(messages) if m["role"] == "tool"), None))
        self.n += 1
        return AssistantTurn(tool_calls=[call(n, **a) for n, a in calls])


REQ = {"task": "store the blocks", "evidence": "the planner found no plan", "desired_capability": "next skill", "inputs": "scene", "outputs": "skill"}


def chooser(prefer=None):
    """Planner, then the registry; uses the capability whose description mentions this kind of task, else requests one."""
    st = {}

    def p(n, m):
        if m is None:
            return [("run_planner", {})]
        name, c = m["name"], m["content"]
        if name == "run_planner":
            return [("list_capabilities", {})]
        if name == "list_capabilities":
            fit = [x["artifact_id"] for x in c["result"] if prefer is None or prefer in x["applicability"]]
            st["aid"] = fit[0] if fit else None
            return [("invoke_registered_tool", {"artifact_id": st["aid"]})] if st["aid"] else [("request_capability", REQ)]
        if name == "request_capability":
            if c["status"] == "ok" and isinstance(c["result"], dict):
                st["aid"] = c["result"]["registered"]
                return [("invoke_registered_tool", {"artifact_id": st["aid"]})]
            return [("stop_task", {"reason": "none"})]
        if name == "invoke_registered_tool" and c["status"] == "ok" and "proposal_id" in c["result"]:
            return [("execute_proposal", {"proposal_id": c["result"]["proposal_id"]})]
        if name == "invoke_registered_tool" and c["status"] == "failed":
            return [("request_capability", REQ)]
        return [("invoke_registered_tool", {"artifact_id": st["aid"]})]
    return p


# ---------------------------------------------------------------- research memory

def entry(**over):
    e = {"id": "T1", "kind": "knowledge", "source_family": "a", "source_experiments": ["X"], "applicability": {"families": "any"}, "tags": ["t"], "failure_signature": "s", "diagnosis": "d", "strategy": "do", "evidence": [{"ref": "README.md", "shows": "x"}],
         "limitations": "l", "status": "locally_validated", "verification_history": ["checked"]}
    return {**e, **over}


def test_memory_admits_only_evidence_backed_entries_and_keeps_status(tmp_path):
    m = ResearchMemory(tmp_path / "mem.json", ROOT)
    assert m.admit(entry()) == [] and m.admit(entry()) == ["an entry with this id exists; add a new version id instead of overwriting"]
    assert "must cite evidence" in " ".join(check(entry(id="T2", evidence=[]), ROOT)) and "evidence file not found" in " ".join(check(entry(evidence=[{"ref": "no/such/file", "shows": "x"}]), ROOT))
    assert "at least locally validated" in " ".join(m.admit(entry(id="T3", status="untested")))                    # an idea is not knowledge
    assert "at least locally validated" in " ".join(m.admit(entry(id="T4", status="infrastructure_failure")))      # an infrastructure failure is not evidence either way
    assert m.admit(entry(id="N1", kind="negative", status="rejected")) == [] and "status `rejected`" in " ".join(m.admit(entry(id="N2", kind="negative", status="locally_validated")))
    assert m.admit(entry(id="E1", kind="episodic", applicability={"families": ["a"]}, status="end_to_end_validated")) == []
    assert [e["id"] for e in ResearchMemory(tmp_path / "mem.json").entries] == ["T1", "N1", "E1"]                 # persisted
    assert [e["id"] for e in m.retrieve(["t"], "b")] == ["T1", "N1"] and m.retrieve(["other"], "b") == []          # deterministic; episodic never crosses families
    assert [e["id"] for e in m.retrieve(["t"], "a", kinds=("episodic",))] == ["E1"] and m.retrieve(["t"], "b", kinds=("episodic",)) == []


def test_the_committed_memory_is_valid_and_does_not_contain_the_new_tasks_solution():
    m = ResearchMemory(ROOT / "docs/agent_ag006/research_memory.json", ROOT)
    assert len(m.entries) >= 8 and all(check(e, ROOT) == [] for e in m.entries)
    got = m.retrieve(C6.MEMORY_TAGS, "clutter")
    assert got and all(e["kind"] in ("knowledge", "negative") for e in got) and not any(e["id"].startswith(("E01", "P01", "N02")) for e in got)
    text = render(m.entries).lower()
    for word in ("shelf", "block", "unload", "upright", "lies flat", "clutter", "0.25"):                           # nothing of ClutteredStorage2D or its reference
        assert word not in text, word


def test_the_two_conditions_differ_only_in_earlier_experience_and_neither_sees_the_reference():
    fresh, f = C6.experience("fresh")
    mem, g = C6.experience("memory")
    assert fresh == "" and f["memory_entries"] == [] and len(g["memory_entries"]) >= 6 and g["registry_example"] == "docs/agent_ag005/programs/claude_on_demand_v2.py"
    assert "EARLIER EXPERIENCE" in mem and "class SkillApproach" in mem and "DIFFERENT task" in mem
    for forbidden in ("ag006_reference", "unload", "upright", "lies flat", "PICK_IN", "clutter_probe"):
        assert forbidden not in mem and forbidden not in C6.TASK and forbidden not in C6.ACCESS
    src = (ROOT / "ag006_coder.py").read_text()
    assert "ag006_reference_program" in src.split('"""')[1] and "ag006_reference_program" not in src.split('"""', 2)[2]      # named in the docstring only, never read


# ---------------------------------------------------------------- budget guard

def test_a_paid_run_must_fit_the_experiment_ceiling_and_the_campaign_cap(tmp_path):
    budget, ledger = tmp_path / "budget.json", tmp_path / "ledger.json"
    budget.write_text(json.dumps({"campaign_cap_usd": 20.0, "ceilings_usd": {"AG006": 10.0, "AG007": 15.0}}))
    assert BUD.authorize("AG006", 6.0, ledger, budget)["spent_usd"] == 0
    ledger.write_text(json.dumps({"entries": [{"what": "AG006 standalone autonomous synthesis (fresh)", "estimated_cost_usd": 5.5}, {"what": "AG007 run", "estimated_cost_usd": 9.0}]}))
    s = BUD.status(ledger, budget)
    assert s["by_experiment"] == {"AG006": 5.5, "AG007": 9.0} and s["remaining_usd"] == 5.5 and s["remaining_by_experiment"]["AG006"] == 4.5
    for exp, cap in (("AG006", 5.0), ("AG007", 6.0), ("AG099", 1.0)):                # experiment ceiling, campaign cap, unknown experiment
        with pytest.raises(SystemExit):
            BUD.authorize(exp, cap, ledger, budget)
    assert BUD.authorize("AG006", 4.0, ledger, budget)["spent_usd"] == 14.5
    # the invariants of the real budget file are in tests/test_campaign_budget.py


# ---------------------------------------------------------------- selection across families

def test_generic_skill_check_uses_the_scene_types():
    obs = {"objects": {"robot": {"type": "crv_robot"}, "block0": {"type": "target_block"}, "shelf": {"type": "shelf"}}}
    ok = {"skill": "place_block_on_shelf", "objects": ["robot", "block0", "shelf"], "params": [0.5, 0.5]}
    assert G6.check_skill_action(ok, obs, ACTS["clutter"]) is None
    assert "wrong kind" in G6.check_skill_action({**ok, "objects": ["robot", "shelf", "block0"]}, obs, ACTS["clutter"])
    assert "unknown skill" in G6.check_skill_action({"skill": "robot_press_button", "objects": ["robot", "block0"], "params": [0.0]}, obs, ACTS["clutter"])
    assert "params must be" in G6.check_skill_action({**ok, "params": [0.5, 0.99]}, obs, ACTS["clutter"])


@bwrap
def test_a_capability_of_another_family_is_not_a_reason_to_refuse_a_request_and_fails_cleanly_if_invoked(tmp_path):
    reg = tmp_path / "reg"
    sb = G6.register(reg, PRESS, "stickbutton", "presses buttons", "test", "ok")["artifact_id"]
    r = G6.episode(Fake6(), Scripted(chooser(prefer="store all blocks")), reg, "clutter", 3, 0, coding="dry")            # sees the registry, finds nothing for blocks, requests
    q = r["capability_requests"][0]
    assert q["decision"] == "accepted (dry run)" and q["capabilities_for_this_family"] == [] and q["registered_total"] == 1 and r["wrong_family_invocations"] == 0 and r["end_class"] == "request_recorded"
    srv = Fake6()
    r = G6.episode(srv, Scripted(chooser()), reg, "clutter", 3, 0, coding="dry")                                          # takes the first capability regardless of what it is for
    assert r["wrong_family_invocations"] == 1 and r["tool_failures"] == 1 and srv.executed == [] and r["request_accepted"] == 1
    assert "could not run in this task" in next(s for s in r["steps"] if s["selected_tool"] == "invoke_registered_tool")["tool_result"]["error"]
    r = G6.episode(Fake6(), Scripted(chooser(prefer="press all buttons")), reg, "stickbutton", 3, 0, coding="dry")        # retention: the old capability on its own family
    assert r["success"] and r["artifacts_used"] == [sb] and r["request_attempts"] == 0 and r["executed_by_proposal"] == 3
    greedy = Scripted(lambda n, m: [("run_planner", {})] if n == 0 else [("request_capability", REQ)] if n == 1 else [("stop_task", {"reason": "x"})])
    r = G6.episode(Fake6(), greedy, reg, "stickbutton", 3, 0, coding="dry")
    assert r["capability_requests"][0]["decision"].startswith("rejected: a capability for this kind of task")


@bwrap
def test_acquisition_for_the_second_family_keeps_the_first_and_archives_every_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(C6.G6, "Server", lambda log, ranges: Fake6())
    worse = STORE.replace('return {"stop": True, "reason": "all stored"}', 'return {"stop": True, "reason": "all stored"}\n        if len(left) > 5:\n            return {"stop": True, "reason": "too many"}')
    seen = []

    def model(system, messages, tools):
        seen.append(system)
        return [C1.fake_response(("tool", "save_program", {"code": STORE, "hypothesis": "place each block"})), C1.fake_response(("tool", "save_program", {"code": worse, "parent": 1, "hypothesis": "stop early on big scenes"})),
                C1.fake_response(("tool", "finish", {"summary": "done"}))][len(seen) - 1]
    reg, ledger = tmp_path / "reg", tmp_path / "ledger.json"
    sb = G6.register(reg, PRESS, "stickbutton", "presses buttons", "test", "ok")["artifact_id"]
    coding = C6.acquire(reg, tmp_path / "synth", ledger, condition="memory", model_step=model, max_cost_usd=1.0)
    r = G6.episode(Fake6(), Scripted(chooser(prefer="store all blocks")), reg, "clutter", 3, 0, coding=coding)
    assert r["success"] and r["acquired"] and sorted(r["registry_at_end"]) == sorted([sb, r["acquired"]]) and r["artifacts_used"] == [r["acquired"]] and r["wrong_family_invocations"] == 0
    assert "EARLIER EXPERIENCE" in seen[0] and "asked for it in these words" in seen[0]
    idx = G6.load_registry(reg)
    assert idx[r["acquired"]]["family"] == "clutter" and idx[sb]["family"] == "stickbutton" and (reg / f"{sb}.py").read_text() == PRESS            # the first capability is untouched
    arch = json.loads((tmp_path / "synth" / "archive.json").read_text())
    c1, c2 = arch["candidates"]
    assert arch["selected"] == 1 and c1["status"] == "selected" and c2["status"].startswith("retained") and c2["parent"] == 1 and c2["hypothesis"] == "stop early on big scenes"
    assert c2["paired_with_parent"]["gained"] == [] and len(c2["paired_with_parent"]["lost"]) == 8 and c1["validation"]["completed"] == 44 and c2["validation"]["completed"] == 36
    assert json.loads(ledger.read_text())["entries"][0]["what"].startswith("AG006 on-demand autonomous synthesis (memory)")
    after = G6.episode(Fake6(), Scripted(chooser(prefer="press all buttons")), reg, "stickbutton", 3, 1, coding=coding)                        # retention with two capabilities registered
    assert after["success"] and after["artifacts_used"] == [sb] and len(seen) == 3
