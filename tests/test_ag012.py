"""AG012 D1 (direct frontier execution): interpreter persistence and isolation, checked actions, limits, budget, logging.
No model call and no simulator: a scripted model and a stand-in server with the real reply shapes."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import ag001_coder as C1  # noqa: E402
import ag012_direct as D  # noqa: E402

bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
ACTS = [{"skill": "place_block_on_shelf", "object_types": ["robot", "block", "shelf"], "params": {"low": [0.0, 0.0], "high": [1.0, 1.0]}}]


class FakeStorage:
    """One role's seeds; a block is stored by a placement with a first parameter above 0.9."""

    def __init__(self, ranges="6000-6003", blocks=1):
        self.spans, self.calls, self.skill_executions, self.resets, self.blocks, self.seen = [tuple(int(x) for x in r.split("-")) for r in ranges.split(",")], 0, 0, [], blocks, []

    def _obs(self):
        objs = {"robot": {"type": "robot", "x": 1.0}, "shelf": {"type": "shelf", "x1": 2.0}, **{f"block{i}": {"type": "block", "in_shelf": i < self.stored} for i in range(self.blocks)}}
        done = self.stored >= self.blocks or self.steps >= 3000
        return {"objects": objs, "goal_met": self.stored >= self.blocks, "steps_used": self.steps, "steps_left": 3000 - self.steps, "done": done}

    def call(self, cmd, **kw):
        self.calls += 1
        if cmd == "reset":
            if not any(lo <= kw["seed"] <= hi for lo, hi in self.spans):
                return {"error": "ValueError: unknown task or seed"}
            self.stored, self.steps = 0, 0
            self.resets.append((kw["size"], kw["seed"]))
            return self._obs()
        if cmd == "available_actions":
            return {"actions": ACTS}
        if cmd == "observe":
            return self._obs()
        self.seen.append(kw["action"])
        self.skill_executions += 1
        self.steps += 40
        self.stored += kw["action"]["params"][0] > 0.9
        return {"status": "completed", "steps": 40, "wall_s": 0.01, "observation": self._obs()}


def scripted(cells, usage=(2000, 500)):
    """A model that sends the given cells in turn, then finishes."""
    state = {"i": 0, "seen": []}

    def step(system, messages, tools):
        state["seen"].append((system, list(messages)))
        i = state["i"]
        state["i"] += 1
        if i < len(cells):
            return C1.fake_response(("tool", "run_python", {"code": cells[i]}), usage=usage)
        return C1.fake_response(("tool", "finish", {"summary": "done"}), usage=usage)
    step.state = state
    return step


PLACE = 'sim.execute_skill("place_block_on_shelf", {"objects": ["robot", "block0", "shelf"], "params": [%s, 0.5]})'


def test_the_briefing_gives_generic_documentation_and_withholds_solutions_results_and_other_scenes():
    text = D.briefing(ACTS)
    low = text.lower()
    assert "place_block_on_shelf" in text and "12 x (blocks + 2)" in text and "3000 simulator steps" in text and "sim.execute_skill" in text
    for w in ("7300", "reserve", "provider", "cap_e0d0", "incumbent", "promoted", "skillapproach", "sim.reset", "scenarios", "selection", "294", "amp"):
        assert w not in low, w
    assert "{" not in text.replace('{"objects"', "").replace("{name: {feature: value}}", "").replace('{"status"', "")      # every placeholder was filled
    assert D.ORDER == [(n, s) for s in range(7300, 7305) for n in (3, 7)] and len(D.ORDER) == 10
    assert D.LIMITS["aggregate_cap_usd"] == 6.0 and D.LIMITS["episode_cap_usd"] * len(D.ORDER) <= D.LIMITS["aggregate_cap_usd"]


def test_the_episode_checks_counts_and_bounds_every_skill_request_and_reaches_one_scene_only():
    from robot_agent.deadlines import Deadline
    srv = FakeStorage(blocks=1)
    ep = D.Episode(srv, 1, 6000, Deadline(60))
    assert ep.limit == 36 and "error" in ep.call("reset", scenario="clutter1_6001") and "error" in ep.call("scenarios") and "error" in ep.call("check_skill")
    bad = ep.call("execute_skill", object="place_block_on_shelf", target={"objects": ["robot", "block0", "shelf"], "params": [2.0, 0.5]})
    assert bad["status"] == "invalid" and ep.invalid == 1 and ep.decisions == 1 and srv.seen == []                          # not forwarded, and it counts
    assert ep.call("execute_skill", object="sim.reset", target={})["status"] == "invalid"
    ok = ep.call("execute_skill", object="place_block_on_shelf", target={"objects": ["robot", "block0", "shelf"], "params": [0.5, 0.5]})
    assert ok["status"] == "completed" and ep.skills == 1 and ep.decisions == 3 and not ep.over
    for _ in range(33):
        ep.call("execute_skill", object="place_block_on_shelf", target={"objects": ["robot", "block0", "shelf"], "params": [0.5, 0.5]})
    assert ep.decisions == 36 and ep.end == "decision limit" and ep.over
    n = len(srv.seen)
    late = ep.call("execute_skill", object="place_block_on_shelf", target={"objects": ["robot", "block0", "shelf"], "params": [0.95, 0.5]})
    assert late["status"] == "episode_over" and len(srv.seen) == n and ep.decisions == 36                                   # nothing reaches the robot after the limit
    ep2 = D.Episode(FakeStorage(blocks=1), 1, 6000, Deadline(60))
    ep2.call("execute_skill", object="place_block_on_shelf", target={"objects": ["robot", "block0", "shelf"], "params": [0.95, 0.5]})
    assert ep2.end == "goal" and ep2.call("execute_skill", object="place_block_on_shelf", target={"objects": ["robot", "block0", "shelf"], "params": [0.95, 0.5]})["status"] == "episode_over"
    assert "error" in D.Episode(FakeStorage(), 1, 7300, Deadline(60)).obs                                                   # a seed outside the served range


@bwrap
def test_the_interpreter_persists_within_an_episode_runs_loops_of_checked_skills_and_is_gone_in_the_next(tmp_path):
    srv = FakeStorage(blocks=2)
    cells = ["tries = [0.2, 0.5, 5.0]\ndef put(b, p):\n    return sim.execute_skill('place_block_on_shelf', {'objects': ['robot', b, 'shelf'], 'params': [p, 0.5]})['status']\nprint([put('block0', p) for p in tries])",
             "print(len(tries), put('block0', 0.95), put('block1', 0.95), sim.observe()['goal_met'])"]
    m = scripted(cells)
    r = D.run_direct(srv, 2, 6000, m, tmp_path / "a")
    assert r["success"] and r["end"] == "goal" and r["turns"] == 2 and r["cells"] == 2 and r["cell_errors"] == 0                    # ended by the scene, without a further model call
    assert r["skills"] == 4 and r["decisions"] == 5 and r["invalid_actions"] == 1 and r["simulator_steps"] == 160 and r["blocks_in_shelf"] == 2
    t = [json.loads(x) for x in (tmp_path / "a" / "transcript_2_6000.jsonl").read_text().splitlines()]
    tools = [x for x in t if x["kind"] == "tool"]
    assert "['completed', 'completed', 'invalid']" in tools[0]["result"] and "3 completed completed True" in tools[1]["result"]      # one call: a loop, a helper, three requests
    assert "skill requests 3 of 48" in tools[0]["result"] and "replies 1 of 12" in tools[0]["result"]
    assert r["usage"] == {"input_tokens": 4000, "output_tokens": 1000, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    assert r["estimated_cost_usd"] == pytest.approx(2 * (2000 * 4 + 500 * 20) / 1e6) and r["model_s"] >= 0 and r["physical_s"] >= 0 and len(r["skill_log"]) == 5
    m2 = scripted(["print(tries)"])                                                                                               # the next episode: nothing is left
    r2 = D.run_direct(srv, 2, 6001, m2, tmp_path / "a")
    t2 = [json.loads(x) for x in (tmp_path / "a" / "transcript_2_6001.jsonl").read_text().splitlines()]
    assert "NameError" in [x for x in t2 if x["kind"] == "tool"][0]["result"] and r2["cell_errors"] == 1 and not r2["success"] and r2["end"] == "finished by the model"
    assert len(m2.state["seen"][0][1]) == 1 and "Begin" in m2.state["seen"][0][1][0]["content"]                                     # a new conversation too
    assert srv.resets == [(2, 6000), (2, 6001)]


@bwrap
def test_turn_cost_and_time_limits_end_an_episode_with_their_own_cause(tmp_path):
    lim = {**D.LIMITS, "max_turns": 2}
    r = D.run_direct(FakeStorage(), 1, 6000, scripted(["print(1)"] * 5), tmp_path / "t", lim)
    assert r["end"] == "turn limit" and r["turns"] == 2 and not r["success"]
    big = scripted(["print(1)"] * 9, usage=(20000, 6000))                                                                         # $0.20 a turn
    r = D.run_direct(FakeStorage(), 1, 6001, big, tmp_path / "t")
    assert r["end"] == "cost cap" and r["estimated_cost_usd"] <= D.LIMITS["episode_cap_usd"] + 1e-9 and r["turns"] == 3               # a fourth call could pass the cap, so it is not made
    r = D.run_direct(FakeStorage(), 1, 6002, scripted(["print(1)"]), tmp_path / "t", {**D.LIMITS, "conversation_s": 0.0})
    assert r["end"] == "conversation deadline" and r["turns"] == 0 and r["estimated_cost_usd"] == 0
    r = D.run_direct(FakeStorage(), 1, 6003, scripted(["while True:\n    pass"]), tmp_path / "t", {**D.LIMITS, "cell_s": 1.0})
    t = [json.loads(x) for x in (tmp_path / "t" / "transcript_1_6003.jsonl").read_text().splitlines()]
    assert "interpreter ended" in [x for x in t if x["kind"] == "tool"][0]["result"] and r["cell_errors"] == 1


@bwrap
def test_the_series_authorizes_each_episode_books_it_and_lists_refused_episodes_as_not_executed(tmp_path):
    ledger, budget = tmp_path / "ledger.json", tmp_path / "budget.json"
    budget.write_text(json.dumps({"campaign_cap_usd": 75.0, "ceilings_usd": {"AG012": 0.63}}))
    srv = FakeStorage(blocks=1)
    rows = D.run_series(srv, [(1, 6000), (1, 6001), (1, 6002)], scripted([PLACE % 0.95], usage=(2000, 500)), tmp_path / "s", str(ledger), budget=str(budget))
    # the scripted model is shared: episode 1 stores the block; episodes 2 and 3 get "finish" at once
    assert [r["executed"] for r in rows] == [True, True, False] and rows[0]["success"] and rows[1]["end"] == "finished by the model"
    assert "ceiling would be exceeded" in rows[2]["not_executed_because"] and "success" not in rows[2] and srv.resets == [(1, 6000), (1, 6001)]   # refused before it started; not a failure
    led = json.loads(ledger.read_text())
    assert [e["what"] for e in led["entries"]] == ["AG012 direct execution (clutter 1, seed 6000)", "AG012 direct execution (clutter 1, seed 6001)"]
    assert led["total_estimated_usd"] == pytest.approx(sum(r["estimated_cost_usd"] for r in rows[:2]), abs=1e-4)
    assert len((tmp_path / "s" / "rows.jsonl").read_text().splitlines()) == 3


def test_the_paid_pilot_refuses_without_a_frozen_protocol_and_the_provider_is_pinned(tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setattr(D, "PROTOCOL", tmp_path / "protocol.json")
    with pytest.raises(SystemExit):
        D.frozen_protocol()
    (tmp_path / "protocol.json").write_text(json.dumps({"status": "PREPARED"}))
    with pytest.raises(SystemExit):
        D.frozen_protocol()
    (tmp_path / "protocol.json").write_text(json.dumps({"status": "FROZEN", "files_sha256": {"ag012_direct.py": "0" * 64}, "limits": D.LIMITS, "episode_order": [list(x) for x in D.ORDER], "provider": D.PROVIDER}))
    with pytest.raises(SystemExit):
        D.frozen_protocol()
    assert hashlib.sha256((ROOT / D.PROVIDER["path"]).read_bytes()).hexdigest() == D.PROVIDER["sha256"]
    src = (ROOT / "ag012_direct.py").read_text()
    assert src.count("C1.claude_step(") == 1 and "frozen_protocol()\n        if (OUT" in src                                         # one place can call the model, behind the freeze check
