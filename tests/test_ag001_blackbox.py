"""AG001: the black-box boundary, the frozen-program runner and the autonomous coding-agent loop, with a FAKE simulator
and a SCRIPTED model (no robot simulator, no API call)."""
import json
import shutil
from pathlib import Path

import pytest

import ag001_blackbox as B
import ag001_coder as C

bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
REFERENCE = (Path(__file__).resolve().parents[1] / "ag001_reference_program.py").read_text()


class FakeSim:
    """Two objects that must swap places on a line; a move to an occupied spot is refused; moves always complete."""

    def __init__(self):
        self.calls, self.skill_executions, self.pos = 0, 0, {}

    def _obs(self):
        sat = {n: abs(self.pos[n][0] - self.goal[n][0]) < 0.02 and abs(self.pos[n][1] - self.goal[n][1]) < 0.02 for n in self.pos}
        return {"scenario": "dev_00", "objects": {n: {"x": p[0], "y": p[1], "yaw": 0.0, "radius": 0.02, "quarter_turn_symmetric": True} for n, p in self.pos.items()},
                "goals": {n: {"x": g[0], "y": g[1], "yaw": 0.0, "xy_tolerance": 0.02, "yaw_tolerance": 0.26} for n, g in self.goal.items()}, "satisfied": sat,
                "workspace": {"x": [-0.06, 0.12], "y": [-0.18, 0.18], "min_carry_distance": 0.08}, "moves_left": 8 - self.moves, "steps_left": 1000, "done": all(sat.values()), "success": all(sat.values())}

    def call(self, cmd, **kw):
        self.calls += 1
        if cmd == "scenarios":
            return {"scenarios": ["dev_00"]}
        if cmd == "reset":
            if kw["scenario"] != "dev_00":
                return {"error": "KeyError: unknown scenario"}
            self.pos, self.goal, self.moves = {"a": [0.0, -0.1], "b": [0.0, 0.1]}, {"a": [0.0, 0.1], "b": [0.0, -0.1]}, 0
            return self._obs()
        if cmd == "observe":
            return self._obs()
        t = kw["target"]
        xy = self.goal[kw["object"]] if t == "goal" else [t["x"], t["y"]]
        clash = any(n != kw["object"] and abs(p[0] - xy[0]) < 0.05 and abs(p[1] - xy[1]) < 0.05 for n, p in self.pos.items())
        if cmd == "check_skill":
            return {"feasible": not clash, "reason": "too close" if clash else None}
        if clash:
            return {"status": "refused", "reason": "no clear placement at the target", "steps": 0, "observation": self._obs()}
        self.pos[kw["object"]], self.moves, self.skill_executions = list(xy), self.moves + 1, self.skill_executions + 1
        return {"status": "completed", "reason": None, "steps": 150, "observation": self._obs()}


def test_the_static_check_names_what_a_frozen_program_may_not_do():
    assert B.static_check(REFERENCE) == []
    bad = B.static_check("import os\nimport numpy\nclass RearrangementApproach:\n    def reset(self, t):\n        pass\n    def act(self, o, l):\n        return sim.observe()\n")
    assert len(bad) == 3 and "import os" in bad[0] and "no simulator" in bad[2]
    assert "must define one class" in B.static_check("def act(o, l):\n    return {}")[0]


@bwrap
def test_a_frozen_program_has_no_simulator_files_network_or_arbitrary_imports():
    s = B.ProgramSession(sim=None)
    try:
        assert s.load(REFERENCE) is None
        for code, word in (("sim.observe()", "no simulator is attached"), ("import os", "not available"), ("import socket", "not available"), ("open('/etc/passwd')", "NameError"),
                           ("__import__('subprocess')", "not available"), ("import json; print(json.dumps(1))", None)):
            err = s.run(code)["error"]
            assert (err is None) if word is None else (word in err), code
    finally:
        s.close()


@bwrap
def test_a_development_session_reaches_the_simulator_only_through_the_documented_commands_and_a_budget():
    sim = FakeSim()
    s = B.ProgramSession(sim=sim, max_sim_calls=3)
    try:
        assert "dev_00" in s.run("print(sim.scenarios())")["stdout"]
        assert s.run("o = sim.reset('dev_00'); print(sorted(o['objects']))")["stdout"].strip() == "['a', 'b']"
        assert "unknown scenario" in s.run("sim.reset('heldout_00')")["error"]                    # only what this server holds
        assert "budget exhausted" in s.run("sim.observe()")["error"] and sim.calls == 3
    finally:
        s.close()


@bwrap
def test_the_reference_program_solves_the_swap_by_reacting_to_a_refusal_free_buffer_sequence():
    sim = FakeSim()
    r = B.run_episode(sim, REFERENCE, "dev_00")
    assert r["success"] and r["moves"] == 3 and r["program_error"] is None and [d["status"] for d in r["decisions"]] == ["completed"] * 3
    assert r["decisions"][0]["action"]["target"] != "goal" and r["decisions"][1]["action"]["target"] == "goal"      # a temporary spot first
    broken = "class RearrangementApproach:\n    def reset(self, t):\n        pass\n    def act(self, o, l):\n        return {'object': 'a', 'target': 'goal'}\n"
    r2 = B.run_episode(FakeSim(), broken, "dev_00")
    assert not r2["success"] and r2["refusals"] > 0 and r2["moves"] == 0 and r2["end"] == "decision limit"            # refused every time; nothing executed


@bwrap
def test_the_coding_agent_loop_runs_the_models_own_choice_of_tools_and_stops_at_its_limits(tmp_path):
    script = [C.fake_response(("tool", "run_python", {"code": "o = sim.reset('dev_00'); print(sim.check_skill('a', 'goal'))"})),
              C.fake_response(("tool", "save_program", {"code": "import os\n"})),
              C.fake_response(("tool", "save_program", {"code": REFERENCE, "note": "first version"}), ("tool", "test_program", {"scenarios": ["dev_00", "heldout_03"]})),
              C.fake_response(("tool", "finish", {"summary": "works on the development scenario"}))]
    seen = []

    def model(system, messages, tools):
        seen.append((len(messages), [t["name"] for t in tools]))
        return script[len(seen) - 1]
    sim = FakeSim()
    out = C.Synthesis(tmp_path / "run", sim, model_step=model, max_cost_usd=1.0).autonomous()
    assert out["end"] == "finished by the agent" and out["turns"] == 4 and out["tool_calls"]["saved_rejected"] == 1 and len(out["versions"]) == 1
    assert out["estimated_cost_usd"] == pytest.approx(4 * (2000 * 4 + 500 * 20) / 1e6) and out["final_sha256"] == out["versions"][0]["sha256"]
    t = [json.loads(x) for x in (tmp_path / "run" / "dev_tests.jsonl").read_text().splitlines()]
    assert t == [{"origin": "agent test_program", "scenario": "dev_00", "program_version": 1, "success": True, "failure_class": None, "moves": 3, "refusals": 0}]      # the unknown id was not run
    log = [json.loads(x) for x in (tmp_path / "run" / "transcript.jsonl").read_text().splitlines()]
    assert "'feasible': False" in next(e for e in log if e["kind"] == "tool")["result"] and (tmp_path / "run" / "programs" / "v1.py").read_text() == REFERENCE
    assert "RearrangementApproach" in C.Synthesis(tmp_path / "x", sim, model_step=model).system() and "{imports}" not in C.Synthesis(tmp_path / "y", sim, model_step=model).system()
    looping = C.Synthesis(tmp_path / "cap", FakeSim(), model_step=lambda s, m, t: C.fake_response(("tool", "run_python", {"code": "print(1)"}), usage=(100000, 5000)), max_cost_usd=1.0).autonomous()
    assert looping["end"] == "cost limit" and looping["turns"] == 2 and looping["final_program"] is None            # stops between requests; never an exception


@bwrap
def test_one_shot_mode_takes_the_program_from_a_single_reply_without_tools(tmp_path):
    calls = []

    def model(system, messages, tools):
        calls.append(tools)
        return C.fake_response(("text", "Here it is.\n```python\n" + REFERENCE + "```\n"))
    out = C.Synthesis(tmp_path / "one", FakeSim(), model_step=model).oneshot()
    assert calls == [None] and out["mode"] == "oneshot" and out["turns"] == 1 and len(out["versions"]) == 1 and out["skill_executions"] == 0
