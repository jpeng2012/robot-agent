"""AG005: capability-gap recognition, the request gate, synthesis with version selection, registration and reuse, with a
FAKE skill server and SCRIPTED models (no simulator, no model server, no API call)."""
import json
import shutil
from pathlib import Path

import pytest

import ag001_coder as C1
import ag005_agent as G5
import ag005_coder as C5
from robot_agent.llm import AssistantTurn, call
from test_ag004 import PRESS_ALL, FakeServer, Scripted

ROOT = Path(__file__).resolve().parents[1]
bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
BAD = PRESS_ALL.replace('"params": [0.0]', '"params": [5.0]')            # outside the declared range: an invalid action every time
REQ = {"task": "press all buttons", "evidence": "the planner found no plan", "desired_capability": "choose the next skill", "inputs": "scene", "outputs": "skill call"}


class Fake5(FakeServer):
    """AG005's server protocol on the fake: the planner solves one-button tasks only."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls = self.skill_executions = 0

    def call(self, cmd, **kw):
        self.calls += 1
        if cmd == "run_planner":
            if len(self.pressed) == 1:
                self.pressed = [True]
                return {"status": "plan_executed", "planning_s": 0.1, "steps": 5, "observation": self._obs()}
            return {"status": "no_plan_found", "reason": "AgentFailure: No plan found", "planning_s": 1.0, "steps": 0, "observation": self._obs()}
        if cmd == "observe" and not hasattr(self, "pressed"):
            return {"error": "RuntimeError: no episode"}
        if cmd == "available_actions" and not hasattr(self, "pressed"):
            return {"error": "RuntimeError: no episode"}
        r = super().call(cmd, **kw)
        self.skill_executions += cmd == "execute_action"
        return r

    def close(self):
        pass


def qwen_like(n, m):
    """Planner first; registry; a registered tool if there is one, else a capability request; then proposals."""
    if m is None:
        return [("run_planner", {})]
    name, c = m["name"], m["content"]
    if name == "run_planner":
        return [("list_capabilities", {})]
    if name == "list_capabilities":
        return [("invoke_registered_tool", {"artifact_id": c["result"][0]["artifact_id"]})] if c["result"] else [("request_capability", REQ)]
    if name == "request_capability":
        return [("invoke_registered_tool", {"artifact_id": c["result"]["registered"]})] if c["status"] == "ok" and isinstance(c["result"], dict) else [("stop_task", {"reason": "no capability"})]
    if name == "invoke_registered_tool" and c["status"] == "ok" and "proposal_id" in c["result"]:
        qwen_like.aid = m["content"]["result"]["from"]
        return [("execute_proposal", {"proposal_id": c["result"]["proposal_id"]})]
    return [("invoke_registered_tool", {"artifact_id": qwen_like.aid})]


def test_the_planner_solves_an_ordinary_task_and_no_capability_is_requested(tmp_path):
    r = G5.episode(Fake5(), Scripted(qwen_like), tmp_path / "reg", 1, 0, coding="dry")
    assert r["success"] and r["end_class"] == "goal_verified" and r["planner_calls"] == 1 and r["request_attempts"] == 0


def test_a_request_needs_evidence_and_is_recorded_with_where_it_came_from(tmp_path):
    hasty = Scripted(lambda n, m: [("request_capability", REQ)] if n == 0 else [("run_planner", {})] if n == 1 else [("request_capability", REQ)])
    r = G5.episode(Fake5(), hasty, tmp_path / "reg", 3, 0, coding="dry")
    a, b = r["capability_requests"]
    assert a["decision"] == "rejected: no evidence yet" and a["harness_evidence"] is None and r["steps"][0]["tool_result"]["error"].startswith("REQUEST_NOT_JUSTIFIED")
    assert b["decision"] == "accepted (dry run)" and b["harness_evidence"] == "the planner found no plan" and b["request"] == REQ
    assert r["end_class"] == "request_recorded" and r["request_attempts"] == 2 and r["request_accepted"] == 1 and r["first_request_turn"] == 1 and not r["success"]
    assert "request_capability" not in G5.episode(Fake5(), Scripted(lambda n, m: [("stop_task", {"reason": "x"})]), tmp_path / "reg", 3, 0, coding=None)["steps"][0]["available_tools"]
    slow = Scripted(lambda n, m: [("execute_skill", {"skill": "place_stick", "objects": ["robot", "stick"], "params": [0.0]})] if n < G5.NO_PROGRESS_FOR_REQUEST else [("request_capability", REQ)])
    r = G5.episode(Fake5(), slow, tmp_path / "reg", 3, 0, coding="dry")
    assert r["capability_requests"][0]["harness_evidence"] == f"{G5.NO_PROGRESS_FOR_REQUEST} executions made no progress" and r["executions_before_first_request"] == G5.NO_PROGRESS_FOR_REQUEST


@bwrap
def test_a_frozen_program_alone_is_scored_in_the_sandbox_and_invalid_actions_never_reach_the_server(tmp_path):
    srv = Fake5()
    r = G5.run_program_episode(srv, PRESS_ALL, 3, 0)
    assert r["success"] and r["skills"] == 3 and r["invalid_actions"] == 0 and r["end"] == "goal" and len(srv.executed) == 3
    srv = Fake5()
    r = G5.run_program_episode(srv, BAD, 3, 0)
    assert not r["success"] and r["skills"] == 0 and r["invalid_actions"] == G5.MAX_DECISIONS_FACTOR * 5 and srv.executed == [] and r["end"] == "decision limit"
    r = G5.run_program_episode(Fake5(), PRESS_ALL.replace("left = sorted", "raise RuntimeError('boom')\n        left = sorted"), 3, 0)
    assert not r["success"] and "boom" in r["program_error"] and r["end"] == "program error"


def fake_claude(script):
    seen = []

    def model(system, messages, tools):
        seen.append({"system": system, "tools": tools})
        return script[len(seen) - 1]
    model.seen = seen
    return model


@bwrap
def test_synthesis_selects_on_the_validation_suite_and_refuses_to_register_a_program_that_breaks_the_contract(tmp_path):
    model = fake_claude([C1.fake_response(("tool", "run_python", {"code": "o = sim.reset('b3_2000'); print(sorted(o['objects'])); print(sim.execute_skill('robot_press_button', {'objects': ['robot', 'button0'], 'params': [0.0]})['status']); print(sim.check_skill('a', 'b'))"})),
                         C1.fake_response(("tool", "save_program", {"code": PRESS_ALL, "note": "works"}), ("tool", "test_program", {"scenarios": ["b3_2000", "b5_2001", "b3_9999"]})),
                         C1.fake_response(("tool", "save_program", {"code": BAD, "note": "regression"}), ("tool", "test_program", {"scenarios": ["b3_2000"], "version": 1})),
                         C1.fake_response(("tool", "finish", {"summary": "done"}))])
    out = C5.Synthesis(tmp_path / "run", Fake5(), model_step=model, request=REQ, max_cost_usd=1.0).autonomous()
    sysmsg, tools = model.seen[0]["system"], model.seen[0]["tools"]
    assert "pick_stick" in sysmsg and "sim.execute_skill(skill" in sysmsg and "asked for it in these words" in sysmsg and "{skills}" not in sysmsg and "{access}" not in sysmsg
    for forbidden in ("far end", "reach", "0.2", "ag004", "offset", "regrasp", "calibrat"):                # nothing of the reference's method or constants is in the prompt
        assert forbidden not in sysmsg.lower().replace("arm_length", ""), forbidden
    assert "version" in next(t for t in tools if t["name"] == "test_program")["input_schema"]["properties"]
    log = [json.loads(x) for x in (tmp_path / "run" / "transcript.jsonl").read_text().splitlines() if '"kind": "tool"' in x]
    assert "['button0', 'button1', 'button2', 'robot', 'stick']" in log[0]["result"] and "completed" in log[0]["result"] and "'available': False" in log[0]["result"] and "[used: $" in log[0]["result"]
    assert json.loads(log[2]["result"].split("\n[used")[0])["completed"] == 2                                 # the unknown task id was not run
    assert out["end"] == "finished by the agent" and out["complete"] and out["last_saved_program"] == "programs/v2.py" and out["final_program"] == "programs/v1.py"
    t = out["selection"]["table"]
    assert t[1]["completed"] == 90 and t[1]["invalid_actions"] == 0 and t[2]["completed"] == 0 and t[2]["invalid_actions"] > 0 and out["selection"]["changed_the_outcome"] and out["registrable"]
    assert [len(v["tests"]) for v in out["versions"]] == [3, 0] and (tmp_path / "run" / "validation_v2.jsonl").exists()
    only_bad = C5.Synthesis(tmp_path / "bad", Fake5(), model_step=fake_claude([C1.fake_response(("text", "```python\n" + BAD + "```"))])).oneshot()
    assert only_bad["mode"] == "oneshot" and not only_bad["registrable"] and "invalid actions" in only_bad["not_registrable_because"]
    none = C5.Synthesis(tmp_path / "none", Fake5(), model_step=fake_claude([C1.fake_response(("tool", "finish", {"summary": "nothing"}))])).autonomous()
    assert not none["registrable"] and none["not_registrable_because"] == "no program was saved"


def test_selection_rule_orders_validity_then_completion_then_cost_then_age():
    row = lambda ok, skills=4, inv=0, err=None, b=3: {"success": ok, "skills": skills, "invalid_actions": inv, "program_error": err, "buttons": b, "seed": 0}  # noqa: E731
    assert C5.select({1: [row(True), row(False)], 2: [row(True), row(True, inv=1)]})["selected"] == 1          # an invalid action outranks a higher score
    assert C5.select({1: [row(True), row(False)], 2: [row(True), row(True)]})["selected"] == 2
    assert C5.select({1: [row(True, 9)], 2: [row(True, 4)]})["selected"] == 2                                  # same completion: cheaper
    assert C5.select({1: [row(True)], 2: [row(True)]})["selected"] == 1 and C5.select({1: [row(True, err="x")], 2: [row(False)]})["selected"] == 2


@bwrap
def test_the_whole_loop_acquires_once_registers_and_reuses_without_another_synthesis(tmp_path, monkeypatch):
    monkeypatch.setattr(C5.G5, "Server", lambda log, ranges: Fake5())
    model = fake_claude([C1.fake_response(("tool", "save_program", {"code": PRESS_ALL, "note": "v1"})), C1.fake_response(("tool", "finish", {"summary": "done"}))])
    reg, ledger = tmp_path / "reg", tmp_path / "ledger.json"
    coding = C5.acquire(reg, tmp_path / "synth", ledger, model_step=model, max_cost_usd=1.0)
    qwen_like.aid = None
    first = G5.episode(Fake5(), Scripted(qwen_like), reg, 3, 0, coding=coding)
    assert first["success"] and first["registry_at_start"] == [] and len(first["registry_at_end"]) == 1 and first["acquired"] == first["registry_at_end"][0]
    assert first["request_accepted"] == 1 and first["executed_by_proposal"] == 3 and first["executed_directly"] == 0 and first["api_cost_usd"] > 0
    entry = G5.load_registry(reg)[first["acquired"]]
    assert entry["status"] == "validated" and entry["requested_as"] == REQ and "90 of 90" in entry["validation"] and entry["origin"].startswith("Claude autonomous synthesis")
    assert json.loads(ledger.read_text())["total_estimated_usd"] == pytest.approx(first["api_cost_usd"])
    calls = len(model.seen)
    again = G5.episode(Fake5(), Scripted(qwen_like), reg, 5, 1, coding=coding)                                # a new task: the capability is found in the registry
    assert again["success"] and again["registry_at_start"] == first["registry_at_end"] and again["request_attempts"] == 0 and again["executed_by_proposal"] == 5 and len(model.seen) == calls
    greedy = Scripted(lambda n, m: [("run_planner", {})] if n == 0 else [("request_capability", REQ)] if n == 1 else [("stop_task", {"reason": "x"})])
    r = G5.episode(Fake5(), greedy, reg, 3, 2, coding=coding)
    assert r["capability_requests"][0]["decision"] == "rejected: a capability is registered" and len(model.seen) == calls      # no regeneration
    failing = C5.acquire(tmp_path / "reg2", tmp_path / "synth2", ledger, model_step=fake_claude([C1.fake_response(("tool", "finish", {"summary": "nothing"}))]))
    r = G5.episode(Fake5(), Scripted(qwen_like), tmp_path / "reg2", 3, 0, coding=failing)
    assert not r["success"] and r["acquired"] is None and r["capability_requests"][0]["result"]["status"] == "failed" and G5.load_registry(tmp_path / "reg2") == {}


def test_ag005_never_reads_the_human_reference():
    for f in ("ag005_coder.py", "ag005_agent.py", "ag005_server.py"):
        src = (ROOT / f).read_text()
        assert "ag004_reference_program" not in src and "calibration.json" not in src and "ag004_stickbutton" not in src


KINDER_PY = Path("/home/user/workspace/robot_policy/external/ag003/.venv/bin/python")
ARM_CODE = """
import json, sys, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, %r)
import ag003_adapter as A
env = A.KinderSkillEnv("kinder/StickButton2D-b3-v0")
def moves_with_robot(arm):
    env.reset(seed=1)
    o = env.execute_action({"skill": "pick_stick", "objects": ["robot", "stick"], "params": [0.5, arm]})
    y0 = o["observation"]["objects"]["stick"]["y"]
    import numpy as np
    for _ in range(2):
        env.obs, *_ = env.env.step(np.array([0, -0.05, 0, 0, 1.0], dtype=np.float32))
    return o["status"], abs(env.observe()["objects"]["stick"]["y"] - y0) > 1e-6
ok, bad = moves_with_robot(0.15), moves_with_robot(0.6)
print("RESULT " + json.dumps({"declared": env.available_actions()[1]["params"], "arm_length": env.observe()["objects"]["robot"]["arm_length"], "at_0.15": ok, "at_0.6": bad}))
""" % str(ROOT)


@pytest.mark.skipif(not KINDER_PY.exists(), reason="the isolated KinDER environment is not installed")
def test_regression_a_declared_arm_value_beyond_the_arm_length_reports_completed_and_holds_nothing():
    """AG003's mistake, kept as a regression example of causal attribution: the declared range admits the value, the
    skill says `completed`, and the failure surfaces later as presses that press nothing."""
    import subprocess
    p = subprocess.run([str(KINDER_PY), "-c", ARM_CODE], capture_output=True, text=True, timeout=300)
    line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT ")), None)
    assert line, p.stderr[-600:]
    r = json.loads(line[7:])
    assert r["declared"] == {"low": [0.0, 0.0], "high": [1.0, 1.0]} and r["arm_length"] == 0.2
    assert r["at_0.15"] == ["completed", True] and r["at_0.6"] == ["completed", False]
