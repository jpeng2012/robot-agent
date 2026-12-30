"""VABAR-002: 3D proposal binding and the witness/runner plumbing (no simulator, no model call)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import vabar002_proposals as VP  # noqa: E402


def obs(dx=0.0, grip=0.2, q=(0.7071, 0.0, 0.7071, 0.0), wz=0.738):
    return {"objects": {"arm0": {"type": "arm", "x": 0.675 + dx, "y": 0.17, "z": 1.159, "qw": q[0], "qx": q[1], "qy": q[2], "qz": q[3], "gripper_position": grip},
                        "wrench_1": {"type": "tool", "x": 0.6, "y": 0.0, "z": wz, "qw": 0.7071, "qx": 0.7071, "qy": 0.0, "qz": 0.0}}}


ACTION = {"skill": "move_arm", "objects": ["arm0"], "params": [0.69, 0.0, 0.87, 0.0, 0.0, 1.0, 0.0]}


def issue(store, o, version=0, ep="ep1", sha="h1"):
    return store.issue(ep, version, o, "cap_x", sha, ACTION)["proposal_id"]


def test_key_tolerates_float_noise_and_quaternion_sign_but_not_real_motion():
    a = VP.scene_key3d(obs())
    assert VP.same_scene(a, VP.scene_key3d(obs(dx=0.0004)))                                       # sub-millimetre noise
    assert VP.same_scene(a, VP.scene_key3d(obs(q=(-0.7071, -0.0, -0.7071, -0.0))))                # q and -q
    assert VP.same_scene(a, VP.scene_key3d(obs(dx=0.0019)))                                       # a value on a grid boundary does not flip the key
    assert not VP.same_scene(a, VP.scene_key3d(obs(dx=0.01)))                                     # the arm moved a centimetre
    assert not VP.same_scene(a, VP.scene_key3d(obs(wz=0.80)))                                     # the tool was lifted
    assert not VP.same_scene(a, VP.scene_key3d(obs(grip=0.9)))                                    # the gripper moved
    assert not VP.same_scene(a, VP.scene_key3d(obs(q=(1.0, 0.0, 0.0, 0.0))))                      # the hand turned


def test_a_proposal_is_single_use_and_bound_to_episode_version_scene_and_provider():
    s = VP.PoseProposalStore()
    p = issue(s, obs())
    got, err = s.take(p, "ep1", 0, obs(dx=0.0003), "h1")
    assert err is None and got == ACTION
    s.consumed(p, "completed")
    assert s.take(p, "ep1", 0, obs(), "h1")[1]["code"] == "PROPOSAL_CONSUMED"                   # single use
    assert s.take(issue(s, obs()), "ep2", 0, obs(), "h1")[1]["code"] == "CROSS_EPISODE"           # after a reset to another episode
    assert s.take(issue(s, obs()), "ep1", 1, obs(), "h1")[1]["code"] == "STALE_PROPOSAL"          # the state version advanced: an action, or an operation that timed out part-way
    assert s.take(issue(s, obs()), "ep1", 0, obs(dx=0.02), "h1")[1]["code"] == "STALE_PROPOSAL"   # the scene moved without the version being told (a partly executed motion)
    assert s.take(issue(s, obs()), "ep1", 0, obs(), "h2")[1]["code"] == "PROGRAM_CHANGED"         # provider replaced
    assert s.take(issue(s, obs()), "ep1", 0, obs(), None)[1]["code"] == "PROGRAM_CHANGED"         # provider superseded (file gone)
    assert s.take("p-nope", "ep1", 0, obs(), "h1")[1]["code"] == "UNKNOWN_PROPOSAL"


def test_witness_program_is_marked_and_uses_only_exposed_skills():
    src = (ROOT / "vabar002_witness_program.py").read_text()
    assert "MUST NOT BE SHOWN TO A CODING AGENT" in src
    exposed = {"move_arm", "move_arm_linear", "set_gripper", "wait", "go_home", "query_ik", "query_grasp_candidates", "query_grasp", "query_obb", "query_grasp_frame", "query_fk", "query_gripper", "query_arm"}
    import re
    assert set(re.findall(r'"skill": "(\w+)"', src)) <= exposed
    server = (ROOT / "vabar002_server.py").read_text()
    assert "suite_tools=False" in server and set(re.findall(r'\{"skill": "(\w+)"', server)) == exposed
    for withheld in ("sim.plan_pick", "sim.plan_place", "sim.get_phase", "TOOL_STATIONS", "sim.next_job"):
        assert withheld not in server.split('"""', 2)[2]                                          # not reachable from the adapter's code


VABAR = ROOT.parent / "external/vabar_study/VABAR"


def test_idle_time_costs_no_steps_and_an_overlong_operation_ends_the_episode(tmp_path):
    """Against the real simulator (skipped where VABAR is not installed): the lockstep clock and the hard interrupt."""
    import time

    import pytest
    if not (VABAR / ".venv").exists():
        pytest.skip("VABAR is not installed")
    import vabar002_runner as VR
    srv = VR.Server(str(tmp_path / "s.jsonl"), "1-2", 0.4)
    try:
        o = srv.call("reset", family="wrench", size=1, seed=1)
        assert {"center", "normal", "inner_r"} <= set(o["features"]["wrench_1.ring"]) and "axis" in o["features"]["wrench_hook_1.shank"]      # the goal's features, live
        a = srv.call("observe")["steps_used"]
        time.sleep(2.0)
        b = srv.call("observe")["steps_used"]
        assert b - a <= 10                                                    # a query costs a few hold steps; waiting costs none (the free clock ran about 200 steps a second)
        r = srv.call("execute_action", action={"skill": "wait", "objects": [], "params": [240.0]})
        assert r["status"] == "operation_timeout" and r["steps"] < 240 and r["observation"]["done"]
        s1 = srv.call("observe")["steps_used"]
        time.sleep(1.5)
        assert srv.call("observe")["steps_used"] == s1                        # nothing moves after the interrupt
        assert srv.call("execute_action", action={"skill": "wait", "objects": [], "params": [5.0]})["status"] == "episode_over"
        o2 = srv.call("reset", family="wrench", size=1, seed=2)               # a reset gives a fresh scene
        assert o2["steps_used"] <= 10 and not o2["done"] and o2["objects"]["wrench_1"]["x"] != o["objects"]["wrench_1"]["x"]
        assert srv.call("execute_action", action={"skill": "wait", "objects": [], "params": [2.0]})["status"] == "completed"
    finally:
        srv.close()


# ---- Phase B harness (scripted model, stand-in servers; no model call, no simulator)
import inspect  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402

import pytest  # noqa: E402

bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
PROG = """
class SkillApproach:
    def reset(self, task):
        pass
    def act(self, observation, last_result):
        return {"skill": "set_gripper", "objects": ["arm0"], "params": [WIDTH]}
"""
ACTS = [{"skill": "set_gripper", "object_types": ["arm"], "params": {"low": [0.0], "high": [0.12]}, "doc": "drive this arm's jaws to a width in metres"}]
SERVERS = []


class FakeWrench:
    """One role's indices only, with the real server's reply shapes; closing the jaws to 0.05 achieves the task."""

    def __init__(self, log, ranges):
        self.spans, self.calls, self.skill_executions, self.resets, self.log, self.ready = [tuple(int(x) for x in r.split("-")) for r in ranges.split(",")], 0, 0, [], Path(log), {"op_timeout_s": 60.0}
        self.log.parent.mkdir(parents=True, exist_ok=True)
        SERVERS.append(self)

    def _obs(self):
        return {**obs(), "features": {"wrench_1.ring": {"center": [0.77, 0.0, 0.74]}}, "family": "wrench", "goal_met": self.done, "steps_used": self.steps, "steps_left": 6000 - self.steps, "done": self.done}

    def call(self, cmd, **kw):
        self.calls += 1
        with open(self.log, "a") as f:
            f.write(json.dumps({"req": {"cmd": cmd, **{k: v for k, v in kw.items() if k in ("family", "size", "seed")}}}) + "\n")
        if cmd == "reset":
            if not any(lo <= kw["seed"] <= hi for lo, hi in self.spans):
                return {"error": "ValueError: unknown task or seed"}
            self.done, self.steps = False, 0
            self.resets.append(kw["seed"])
            return self._obs()
        if not self.resets:
            return {"error": "RuntimeError: no episode: call reset first"}
        if cmd == "available_actions":
            return {"actions": ACTS}
        if cmd == "observe":
            return self._obs()
        self.steps += 10
        self.done = kw["action"]["params"] == [0.05]
        return {"status": "completed", "steps": 10, "result": {"command_width_m": kw["action"]["params"][0]}, "observation": self._obs(), "wall_s": 0.01}

    def close(self):
        pass


def test_the_runner_starts_only_the_adapter_and_the_action_check_rejects_malformed_actions():
    import vabar002_runner as VR
    sig = inspect.signature(VR.Server.__init__).parameters
    assert list(sig) == ["self", "log", "ranges", "op_timeout_s"] and sig["op_timeout_s"].default == 60.0                 # no way to start another script or pass it arguments
    assert inspect.getsource(VR.Server.__init__).count("vabar002_server.py") == 1
    o = obs()
    acts = [{"skill": "query_grasp", "object_types": ["arm", "tool"], "params": {"low": [], "high": []}}, {"skill": "set_gripper", "object_types": ["arm"], "params": {"low": [0.0], "high": [0.12]}}]
    assert VR.check({"skill": "query_grasp", "objects": ["arm0", "wrench_1"], "params": []}, o, acts) is None
    for bad in ({"skill": "query_grasp", "objects": [["arm0"], "wrench_1"], "params": []}, {"skill": "query_grasp", "objects": ["wrench_1", "arm0"], "params": []}, {"skill": "set_gripper", "objects": ["arm0"], "params": [True]},
                {"skill": "set_gripper", "objects": ["arm0"], "params": [float("nan")]}, {"skill": "set_gripper", "objects": ["arm0"], "params": [0.5]}, {"skill": "sim.plan_pick", "objects": [], "params": []}):
        assert VR.check(bad, o, acts) is not None


def _configured(monkeypatch):
    import ag006_coder as C6
    import ag010_coder as C10
    import ag012_runtime as RT
    import vabar002_coder as VC
    for k in ("VALIDATION", "FAMILY", "DEV_RANGE", "DEV_SIZES", "TASK", "SKILL_NOTES", "ACCESS", "MIN_VALIDATION_SHARE", "score"):
        monkeypatch.setattr(C6, k, getattr(C6, k))
    monkeypatch.setattr(C10, "PLAN", C10.PLAN)
    monkeypatch.setattr(RT, "MAX_DECISIONS_FACTOR", RT.MAX_DECISIONS_FACTOR)
    monkeypatch.setitem(C10.PROBLEMS, "wrench", None)
    monkeypatch.setitem(C10.G6.FAMILY, "wrench", None)
    monkeypatch.setitem(VC.CLOCK, "deadline", None)
    monkeypatch.setitem(VC.CLOCK, "suite_s", None)
    return VC, VC.configure()


def test_the_briefing_names_no_withheld_material_and_the_protocol_matches_the_code(monkeypatch):
    VC, (sel, res) = _configured(monkeypatch)
    import ag006_coder as C6
    text = (C6.TASK + C6.ACCESS).lower()
    for w in ("witness", "routine", "reference", "station", "waypoint", "0.092", "0.045", "0.008", "past the", "tip", "2000", "3000", "selection", "reserve", "vabar", "level"):
        assert w not in text, w
    assert "tasks you cannot see" in text and "60 seconds" in text and "150 decisions" in text and "300 seconds" in text
    assert [s for _, s in sel] == list(range(2000, 2006)) and [s for _, s in res] == list(range(3000, 3012))
    proto = json.loads((ROOT / "docs/vabar_002/protocol.json").read_text())
    assert proto["limits"] == VC.LIMITS and proto["plan"] == {"development": VC.PLAN.development, "selection": VC.PLAN.selection, "reserve": VC.PLAN.reserve}
    import hashlib
    for name, h in proto["frozen_files_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == h, name


@bwrap
def test_acquisition_books_its_cost_then_selects_and_evaluates_on_private_servers_under_the_frozen_limits(tmp_path, monkeypatch):
    del SERVERS[:]
    VC, (sel, res) = _configured(monkeypatch)
    import ag001_coder as C1
    from robot_agent.deadlines import Deadline
    seen, ledger = [], tmp_path / "ledger.json"
    replies = [("tool", "save_program", {"code": PROG.replace("WIDTH", "0.09"), "hypothesis": "open"}), ("tool", "save_program", {"code": PROG.replace("WIDTH", "0.05"), "parent": 1, "hypothesis": "close"}),
               ("tool", "test_program", {"version": 2, "scenarios": ["wrench1_1000", "wrench1_1011", "wrench1_2000"]}), ("tool", "finish", {"summary": "done"})]

    def model(system, messages, tools):
        seen.append((system, messages[-1]["content"]))
        return C1.fake_response(replies[len(seen) - 1])

    def private_server(log, ranges):
        assert json.loads(ledger.read_text())["entries"][0]["what"].startswith("VABAR002 ")          # the cost was booked before any private evaluation
        return FakeWrench(log, ranges)
    out = VC.Synthesis(tmp_path / "run", FakeWrench(tmp_path / "run" / "server.jsonl", VC.PLAN.development), sel, res, model_step=model, make_server=private_server, ledger=str(ledger)).autonomous()
    assert "2000" not in seen[0][0] and "3000" not in seen[0][0] and "tasks you cannot see" in seen[0][0]
    tested = json.loads(seen[3][1][0]["content"].split("\n[used")[0])
    assert tested["completed"] == 2 and [r["task"] for r in tested["rows"]] == ["wrench1_1000", "wrench1_1011"] and tested["rows"][0]["end"] == "goal"      # a protected index is not a development task
    dev_s, sel_s, res_s = SERVERS
    assert set(dev_s.resets) <= set(VC.PLAN.seeds("development")) and sorted(set(sel_s.resets)) == VC.PLAN.seeds("selection") and res_s.resets == VC.PLAN.seeds("reserve")
    assert out["final_program"] == "programs/v2.py" and out["reserve"] == {"1": {"success": 12, "of": 12, "skills_mean": 1.0}} and out["isolation"]["development_requests_outside_role"] == []
    assert out["selection"]["table"][1]["completed"] == 0 and out["selection"]["table"][1]["skills_mean"] == 150.0                                           # the decision limit ended every episode of the idle version
    assert out["limits_frozen"] == VC.LIMITS and out["limits"]["max_cost_usd"] == 3.6 and set(out["evaluation_cost"]) == {"selection_v1", "selection_v2", "reserve"}
    assert len(json.loads(ledger.read_text())["entries"]) == 1 and (tmp_path / "run" / "programs" / "frozen.json").exists()
    monkeypatch.setitem(VC.CLOCK, "deadline", Deadline(0.0))                                                                                              # an expired deadline: episodes are listed as not run, never dropped
    rows = VC.score(FakeWrench(tmp_path / "late.jsonl", VC.PLAN.development), PROG.replace("WIDTH", "0.05"), [(1, 1000), (1, 1001)])
    assert [r["end"] for r in rows] == ["not run: suite deadline"] * 2 and all(r["success"] is False and r["skills"] == 0 for r in rows)
