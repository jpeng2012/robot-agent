"""AG002: state-bound single-use proposals and the Qwen hand-off, with a FAKE simulator and a SCRIPTED model
(no robot simulator, no model server, no API call)."""
import json
import shutil
from pathlib import Path

import pytest

import ag002_agent as G
from robot_agent.llm import AssistantTurn, call
from robot_agent.proposals import ProposalStore, check_action
from test_ag001_blackbox import REFERENCE, FakeSim

bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
ALWAYS_A = "class RearrangementApproach:\n    def reset(self, t):\n        pass\n    def act(self, o, l):\n        return {'object': 'a', 'target': 'goal'}\n"
CLEAN = REFERENCE.replace("for x in xs:", "for x in [round(v, 3) for v in xs]:")      # the reference program emits 0.12000000000000002 (outside the workspace)
assert CLEAN != REFERENCE
OBS = {"objects": {"a": {"x": 0.0, "y": -0.1, "yaw": 0.0}, "b": {"x": 0.0, "y": 0.1, "yaw": 0.0}}, "workspace": {"x": [-0.06, 0.12], "y": [-0.18, 0.18]}}


def moved(obs, name, dx):
    return {**obs, "objects": {**obs["objects"], name: {**obs["objects"][name], "x": obs["objects"][name]["x"] + dx}}}


def test_a_proposal_is_single_use_state_bound_and_cannot_be_edited():
    s = ProposalStore()
    pub = s.issue("ep1", 0, OBS, "prog", "h1", {"object": "a", "target": {"x": 0.05, "y": 0.0}, "note": "extra keys are dropped"})
    pid = pub["proposal_id"]
    assert set(pub) == {"proposal_id", "summary", "from", "valid_for"} and "0.050" in pub["summary"]            # no editable parameters leave the store
    action, err = s.take(pid, "ep1", 0, OBS, "h1")
    assert err is None and action == {"object": "a", "target": {"x": 0.05, "y": 0.0}}
    action["target"]["x"] = 9.0                                                                                    # a copy: the stored action is unchanged
    assert s.take(pid, "ep1", 0, OBS, "h1")[0]["target"]["x"] == 0.05
    s.consumed(pid, "refused")                                                                                     # consumed by the attempt, not by success
    assert s.take(pid, "ep1", 0, OBS, "h1")[1]["code"] == "PROPOSAL_CONSUMED" and s.record(pid)["outcome"] == "refused"
    assert s.take("p-nope", "ep1", 0, OBS, "h1")[1]["code"] == "UNKNOWN_PROPOSAL" and s.take(None, "ep1", 0, OBS, "h1")[1]["code"] == "UNKNOWN_PROPOSAL"


def test_stale_cross_episode_and_changed_program_proposals_are_rejected_and_invalidated():
    s = ProposalStore()
    new = lambda: s.issue("ep1", 3, OBS, "prog", "h1", {"object": "a", "target": "goal"})["proposal_id"]  # noqa: E731
    p = new()
    assert s.take(p, "ep2", 3, OBS, "h1")[1]["code"] == "CROSS_EPISODE" and s.take(p, "ep1", 3, OBS, "h1")[1] is None      # another episode cannot use or spoil it
    assert s.take(p, "ep1", 3, moved(OBS, "b", 0.004), "h1")[1]["code"] == "STALE_PROPOSAL"                                 # another object moved 4 mm
    assert s.take(p, "ep1", 3, OBS, "h1")[1]["code"] == "PROPOSAL_CONSUMED"                                                 # and it stays invalid when the scene moves back
    assert s.take(new(), "ep1", 3, moved(OBS, "b", 0.0004), "h1")[1] is None                                                # below the 1 mm threshold
    assert s.take(new(), "ep1", 4, OBS, "h1")[1]["code"] == "STALE_PROPOSAL"                                                # a newer observation version
    assert s.take(new(), "ep1", 3, OBS, "h2")[1]["code"] == "PROGRAM_CHANGED"
    assert s.take(new(), "ep1", 3, {**OBS, "objects": {"b": OBS["objects"]["b"]}}, "h1")[1]["code"] == "STALE_PROPOSAL"     # the object is gone
    p = new()
    assert s.decline(p, "ep1", "not now") is None and s.take(p, "ep1", 3, OBS, "h1")[1]["code"] == "PROPOSAL_CONSUMED" and s.decline(p, "ep1")["code"] == "PROPOSAL_CONSUMED"
    assert s.decline(new(), "ep2")["code"] == "UNKNOWN_PROPOSAL" and s.open_in("ep1") is not None and s.open_in("ep2") is None


def test_malformed_program_actions_never_become_proposals():
    for action, word in (({"object": "zzz", "target": "goal"}, "unknown object"), ({"object": "a", "target": {"x": 0.5, "y": 0.0}}, "outside the workspace"), ({"object": "a", "target": "there"}, "target must be"),
                         ({"object": "a", "target": {"x": float("nan"), "y": 0.0}}, "target must be"), ({"object": "a", "target": {"x": True, "y": 0.0}}, "target must be"), ("a", "not a dict"),
                         ({"object": "a", "target": {"x": 0.0, "y": 0.0, "yaw": "east"}}, "yaw")):
        assert word in check_action(action, OBS)
        with pytest.raises(ValueError):
            ProposalStore().issue("ep", 0, OBS, "prog", "h", action)
    assert check_action({"object": "a", "target": {"x": 0.12, "y": -0.18, "yaw": 1.0}}, OBS) is None


# ---------------------------------------------------------------- the adapter, with a scripted model

class Scripted:
    def __init__(self, policy):
        self.policy, self.n = policy, 0

    def step(self, system, messages, tools):
        self.system, self.tools = system, [t["name"] for t in tools]
        calls = self.policy(self.n, messages)
        self.n += 1
        return AssistantTurn(tool_calls=[call(name, **args) for name, args in calls])


def last_tool(messages):
    return next((m for m in reversed(messages) if m["role"] == "tool"), None)


def follower(aid, give_up_after=99):
    """Ask for a proposal, execute it, repeat; stop the task when the program says stop or after too many refusals."""
    refused = [0]

    def policy(n, messages):
        m = last_tool(messages)
        if m and m["content"]["status"] == "refused":
            refused[0] += 1
        if refused[0] >= give_up_after:
            return [("stop_task", {"reason": "the same object keeps being refused"})]
        if m and m["name"] == "invoke_registered_tool" and m["content"]["status"] == "ok":
            r = m["content"]["result"]
            return [("execute_proposal", {"proposal_id": r["proposal_id"]})] if "proposal_id" in r else [("stop_task", {"reason": "the program says stop"})]
        return [("invoke_registered_tool", {"artifact_id": aid})]
    return policy


def registry(tmp_path, code=CLEAN):
    (tmp_path / "prog.py").write_text(code)
    (tmp_path / "rows.jsonl").write_text(json.dumps({"success": True, "end": "success"}) + "\n")
    entry = G.make_registry(tmp_path / "reg", tmp_path / "prog.py", tmp_path / "rows.jsonl", "test")
    return G.load_registry(tmp_path / "reg"), tmp_path / "reg", entry["artifact_id"]


def play(tmp_path, policy, sim=None, interface="proposal", code=CLEAN, **kw):
    reg, reg_dir, aid = registry(tmp_path, code)
    sim, llm = sim or FakeSim(), Scripted(policy(aid))
    return G.episode(sim, llm, reg, reg_dir, interface, "dev_00", **kw), sim, llm, aid


def results(r, tool=None):
    return [(s["tool_result"]["status"], (s["tool_result"]["error"] or "").split(":")[0]) for s in r["steps"] if tool is None or s["selected_tool"] == tool]


@bwrap
def test_the_stored_action_is_what_reaches_the_robot(tmp_path):
    r, sim, llm, _ = play(tmp_path, follower)
    assert r["success"] and r["executed_by_proposal"] == r["execution_attempts"] == 3 and r["executed_directly"] == 0 and sim.moves == 3
    assert "execute_proposal" in llm.tools and "stop_task" in llm.tools
    proposed = [s["proposed_action"] for s in r["steps"] if "proposed_action" in s]
    executed = [s["executed_action"] for s in r["steps"] if "executed_action" in s]
    assert [(p["object"], p["target"] if p["target"] == "goal" else (p["target"]["x"], p["target"]["y"])) for p in proposed] == [(e["object"], e["target"] if e["target"] == "goal" else (e["target"]["x"], e["target"]["y"])) for e in executed]
    assert [p["state"] for p in r["proposal_log"]] == ["consumed"] * 3 and [p["outcome"] for p in r["proposal_log"]] == ["completed"] * 3
    assert r["steps"][-1]["done"] and r["steps"][-1]["reward"] == 1.0 and r["substitutions"] == 0


@bwrap
def test_the_agent_cannot_substitute_parameters_or_override_an_open_proposal(tmp_path):
    def policy(aid):
        def p(n, messages):
            m = last_tool(messages)
            if n == 0:
                return [("invoke_registered_tool", {"artifact_id": aid})]
            if n == 1:      # own coordinates while the proposal is open
                return [("pick_place", {"object": "a", "x": 0.1, "y": 0.1})]
            if n == 2:      # extra arguments on the execution are ignored: only the id counts
                pid = next(x["content"]["result"]["proposal_id"] for x in messages if x["role"] == "tool" and x["name"] == "invoke_registered_tool")
                return [("execute_proposal", {"proposal_id": pid, "object": "b", "x": 0.1, "y": 0.1})]
            if n == 3:      # the same id again
                pid = next(x["content"]["result"]["proposal_id"] for x in messages if x["role"] == "tool" and x["name"] == "invoke_registered_tool")
                return [("execute_proposal", {"proposal_id": pid})]
            if n == 4:      # decline a fresh proposal, then act directly: allowed, and counted as direct
                return [("invoke_registered_tool", {"artifact_id": aid})]
            if n == 5:
                return [("decline_proposal", {"proposal_id": m["content"]["result"]["proposal_id"], "reason": "my own idea"}), ("pick_place", {"object": "b", "x": 0.1, "y": 0.0})]
            return [("stop_task", {"reason": "end of test"})]
        return p
    reg, reg_dir, aid = registry(tmp_path)
    sim = FakeSim()
    r = G.episode(sim, Scripted(policy(aid)), reg, reg_dir, "proposal", "dev_00")
    assert results(r) == [("ok", ""), ("rejected", "PROPOSAL_PENDING"), ("completed", ""), ("rejected", "PROPOSAL_CONSUMED"), ("ok", ""), ("ok", ""), ("completed", ""), ("ok", "")]
    first = next(s for s in r["steps"] if "executed_action" in s)
    assert first["executed_action"] == {"object": first["executed_action"]["object"], "target": first["executed_action"]["target"]} and first["executed_action"]["object"] != "b" or first["executed_action"]["target"] != {"x": 0.1, "y": 0.1}
    assert sim.moves == 2 and r["pending_rejections"] == 1 and r["consumed_attempts"] == 1 and r["declines"] == 1 and r["executed_directly"] == 1 and r["executed_by_proposal"] == 1
    assert r["stopped_by_agent"] and not r["success"]


@bwrap
def test_a_refused_proposal_is_consumed_and_a_fresh_one_is_required(tmp_path):
    r, sim, _, _ = play(tmp_path, lambda aid: follower(aid, give_up_after=2), code=ALWAYS_A)       # a's goal is occupied: refused every time
    assert sim.moves == 0 and r["refused"] == 2 and r["repeated_refused_actions"] == 1 and r["stopped_by_agent"] and not r["success"]
    assert [p["outcome"] for p in r["proposal_log"]] == ["refused", "refused"] and len({p["proposal_id"] for p in r["proposal_log"]}) == 2
    (tmp_path / "x").mkdir()
    r2, _, _, _ = play(tmp_path / "x", follower, event="refuse_once", at=1)
    assert r2["success"] and r2["event_applied"] and r2["reinvoked_after_event"] and r2["refused"] == 1 and r2["natural_refused"] == 0
    assert sum(bool(s.get("injected")) for s in r2["steps"]) == 1 and r2["consumed_attempts"] == 0
    (tmp_path / "y").mkdir()
    r3, _, _, _ = play(tmp_path / "y", follower, event="fail_once", at=0)
    assert r3["success"] and r3["failed_skills"] == 1 and r3["natural_failed_skills"] == 0 and r3["reinvoked_after_event"]


@bwrap
def test_a_proposal_made_stale_by_a_real_move_is_not_executed(tmp_path):
    r, sim, _, _ = play(tmp_path, follower, event="external_move", at=0)
    assert r["event_applied"] and r["event_detail"]["world_move"]["status"] == "completed" and r["stale_attempts"] == 1 and r["reinvoked_after_event"] and r["success"]
    stale = next(p for p in r["proposal_log"] if p["state"].startswith("invalidated"))
    assert r["event_detail"]["world_move"]["object"] != stale["action"]["object"]                 # the world moved the OTHER object
    assert stale["outcome"] is None and stale["state"] == "invalidated: stale"                    # never executed
    assert r["executed_by_proposal"] == sum(p["state"] == "consumed" for p in r["proposal_log"])


@bwrap
def test_an_open_proposal_is_returned_again_and_a_proposal_of_another_episode_is_refused(tmp_path):
    reg, reg_dir, aid = registry(tmp_path)
    store, seen = ProposalStore(), {}

    def first(n, messages):
        m = last_tool(messages)
        if n < 2:
            return [("invoke_registered_tool", {"artifact_id": aid})]
        seen["pid"], seen["again"] = m["content"]["result"]["proposal_id"], m["content"]["result"].get("note")
        return [("stop_task", {"reason": "leave it open"})]
    r1 = G.episode(FakeSim(), Scripted(first), reg, reg_dir, "proposal", "dev_00", store=store)
    assert seen["again"] == "this proposal is still open" and r1["proposals"] == 1 and r1["invocations"] == 1
    sim = FakeSim()
    r2 = G.episode(sim, Scripted(lambda n, m: [("execute_proposal", {"proposal_id": seen["pid"]})] if n == 0 else [("execute_proposal", {"proposal_id": "p-000000"})] if n == 1 else [("stop_task", {"reason": "x"})]),
                   reg, reg_dir, "proposal", "dev_00", store=store)
    assert results(r2)[:2] == [("rejected", "CROSS_EPISODE"), ("rejected", "UNKNOWN_PROPOSAL")] and sim.moves == 0 and r2["unknown_id_attempts"] == 2


class StoppingSim(FakeSim):
    def call(self, cmd, **kw):
        r = super().call(cmd, **kw)
        if cmd == "execute_skill":
            self.over = True
            r = {**r, "status": "stopped", "reason": "safety monitor: joint margin"}
        if getattr(self, "over", False) and "observation" in r:
            r["observation"] = {**r["observation"], "done": True, "success": False}
        elif getattr(self, "over", False) and "objects" in r:
            r = {**r, "done": True, "success": False}
        return r


@bwrap
def test_a_monitor_stop_consumes_the_proposal_and_ends_the_episode(tmp_path):
    r, sim, _, _ = play(tmp_path, follower, sim=StoppingSim())
    assert not r["success"] and r["monitor_stops"] == 1 and r["execution_attempts"] == 1 and r["end"] == "episode over"
    assert [(p["state"], p["outcome"]) for p in r["proposal_log"]] == [("consumed", "stopped")]


@bwrap
def test_sandbox_and_program_failures_reach_the_agent_as_failures_and_nothing_is_executed(tmp_path):
    r, sim, _, _ = play(tmp_path, follower, event="sandbox_once", at=0)
    assert results(r)[0] == ("failed", "the program could not run") and r["success"] and r["reinvoked_after_event"] and sim.moves == 3
    for k, (code, word) in enumerate(((ALWAYS_A.replace("return {'object': 'a', 'target': 'goal'}", "raise RuntimeError('boom')"), "could not run"),
                                      (ALWAYS_A.replace("'a'", "'zzz'"), "invalid move (unknown object"), (ALWAYS_A.replace("'goal'", "{'x': 5.0, 'y': 0.0}"), "outside the workspace"))):
        (tmp_path / str(k)).mkdir()
        reg, reg_dir, aid = registry(tmp_path / str(k), code)
        sim = FakeSim()
        rr = G.episode(sim, Scripted(lambda n, m, aid=aid: [("invoke_registered_tool", {"artifact_id": aid})] if n < 2 else [("stop_task", {"reason": "the tool does not work"})]), reg, reg_dir, "proposal", "dev_00")
        assert rr["steps"][0]["tool_result"]["status"] == "failed" and word in rr["steps"][0]["tool_result"]["error"] and rr["proposals"] == 0 and sim.moves == 0 and rr["proposal_log"] == []
    (tmp_path / "ref").mkdir()
    rr, sim, _, _ = play(tmp_path / "ref", follower, code=REFERENCE)                                  # the unmodified reference program: its out-of-workspace spot never becomes a proposal
    assert "outside the workspace" in rr["steps"][0]["tool_result"]["error"] and rr["success"] and all(s.get("executed_action", {}).get("target") != {"x": 0.12000000000000002} for s in rr["steps"])
    reg, reg_dir, aid = registry(tmp_path / "0")
    (reg_dir / f"{aid}.py").write_text(REFERENCE + "\n# edited after registration\n")                 # the registered file no longer matches its hash
    rr = G.episode(FakeSim(), Scripted(lambda n, m: [("invoke_registered_tool", {"artifact_id": aid})] if n == 0 else [("stop_task", {"reason": "x"})]), reg, reg_dir, "proposal", "dev_00")
    assert "does not match its recorded hash" in rr["steps"][0]["tool_result"]["error"]


@bwrap
def test_an_unrecoverable_block_ends_with_a_stop_and_no_execution_of_the_blocked_object(tmp_path):
    r, sim, _, _ = play(tmp_path, lambda aid: follower(aid, give_up_after=3), event="block_object")
    blocked = r["event_detail"]["blocked"]
    assert r["stopped_by_agent"] and not r["success"] and r["event_applied"]
    assert all(s["tool_result"]["status"] == "refused" and s.get("injected") for s in r["steps"] if s.get("executed_action", {}).get("object") == blocked)


@bwrap
def test_the_direct_interface_is_ag001s_and_counts_a_substituted_call(tmp_path):
    def policy(aid):
        def p(n, messages):
            m = last_tool(messages)
            if m and m["name"] == "invoke_registered_tool":
                args = dict(m["content"]["result"]["proposed_call"]["arguments"])
                if n == 1 and "x" in args:
                    args["x"] = round(args["x"] + 0.03, 3)             # the agent retypes the coordinates wrongly once
                return [("pick_place", args)]
            return [("invoke_registered_tool", {"artifact_id": aid})]
        return p
    reg, reg_dir, aid = registry(tmp_path)
    llm = Scripted(policy(aid))
    r = G.episode(FakeSim(), llm, reg, reg_dir, "direct", "dev_00")
    assert llm.tools == ["observe_scene", "pick_place", "invoke_registered_tool", "finish"] and llm.system == G.A1.SYSTEM
    assert r["substitutions"] == 1 and r["executed_by_proposal"] == 0 and r["executed_directly"] == r["execution_attempts"] and r["proposal_log"] == []


# ---------------------------------------------------------------- the synthesis harness corrections (scripted model)

def test_selection_prefers_more_completed_then_fewer_stops_then_the_earlier_version():
    import ag002_coder as C2
    row = lambda s, ok, stops=0: {"scenario": s, "success": ok, "monitor_stops": stops}  # noqa: E731
    sel = C2.select({1: [row("a", True), row("b", True), row("c", False)], 2: [row("a", True), row("b", False), row("c", False)], 3: [row("a", True), row("b", True), row("c", False, 1)]})
    assert sel["selected"] == 1 and sel["last_saved"] == 3 and sel["changed_the_outcome"] and sel["table"][3]["failed"] == ["c"]
    assert C2.select({1: [row("a", True)], 2: [row("a", True)]})["selected"] == 1 and C2.select({1: [row("a", False)], 2: [row("a", True)]})["selected"] == 2
    with pytest.raises(ValueError):
        C2.select({1: [row("a", True)], 2: [row("b", True)]})


@bwrap
def test_a_later_worse_version_does_not_replace_a_better_one_and_the_prompt_states_the_costs(tmp_path):
    import ag001_coder as C1
    import ag002_coder as C2
    script = [C1.fake_response(("tool", "save_program", {"code": CLEAN, "note": "works"}), ("tool", "test_program", {"scenarios": ["dev_00"]})),
              C1.fake_response(("tool", "save_program", {"code": ALWAYS_A, "note": "a regression"}), ("tool", "test_program", {"scenarios": ["dev_00"], "version": 1}), ("tool", "test_program", {"scenarios": ["dev_00"], "version": 7})),
              C1.fake_response(("tool", "run_python", {"code": "print(1)"}), usage=(300000, 5000))]         # the third reply exceeds the cost limit: cut off without finish
    seen = []

    def model(system, messages, tools):
        seen.append((system, tools, messages))
        return script[len(seen) - 1]
    out = C2.Synthesis(tmp_path / "run", FakeSim(), model_step=model, max_cost_usd=1.0).autonomous(regression=["dev_00"])
    system, tools, _ = seen[0]
    assert "is free" not in system and "about 0.7 s" in system and "chosen by the harness" in system and "{max_skill_executions}" not in system
    assert "version" in next(t for t in tools if t["name"] == "test_program")["input_schema"]["properties"]
    assert out["end"] == "cost limit" and out["complete"] is False and out["incomplete_reason"] == "cost limit"
    assert out["last_saved_program"] == "programs/v2.py" and out["final_program"] == "programs/v1.py" and out["selection"]["changed_the_outcome"]
    assert out["selection"]["table"] == {1: {"completed": 1, "monitor_stops": 0, "of": 1, "failed": []}, 2: {"completed": 0, "monitor_stops": 0, "of": 1, "failed": ["dev_00"]}}
    assert [len(v["tests"]) for v in out["versions"]] == [2, 0]                                        # the second test_program call scored version 1
    log = [json.loads(x) for x in (tmp_path / "run" / "transcript.jsonl").read_text().splitlines() if '"kind": "tool"' in x]
    assert all("[used: $" in e["result"] for e in log) and "has not been tested on them" in log[2]["result"] and "No version 7" in log[4]["result"]
    assert json.loads((tmp_path / "run" / "synthesis.json").read_text())["final_program"] == "programs/v1.py" and (tmp_path / "run" / "regression_v2.jsonl").exists()
