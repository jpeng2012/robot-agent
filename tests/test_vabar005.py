"""VABAR-005 preparation: the in-hand object pose measure used for physical hold verification."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import vabar005_diag as D  # noqa: E402

S = math.sqrt(0.5)
HAND = [0.56, -0.14, 0.90, 0.0, 0.0, 1.0, 0.0]
OBJ = [0.50, -0.14, 0.89, S, S, 0.0, 0.0]


def moved(pose, q, t):
    """A world pose after a rigid motion: rotation q (w, x, y, z), then translation t."""
    p = D.qmul(D.qmul(q, [0.0] + pose[:3]), [q[0], -q[1], -q[2], -q[3]])[1:]
    return [a + b for a, b in zip(p, t)] + D.qmul(q, pose[3:])


def test_a_rigidly_held_object_shows_no_change_whatever_the_hand_does():
    q, t = [S, 0.0, S, 0.0], [0.2, 0.08, 0.2]                      # the reorientation to the threading posture, and a carry
    mm, deg = D.hold_change(HAND, OBJ, moved(HAND, q, t), moved(OBJ, q, t))
    assert mm == pytest.approx(0.0, abs=1e-9) and deg == pytest.approx(0.0, abs=0.01)


def test_sliding_and_tipping_in_the_hand_are_measured():
    q, t = [S, 0.0, S, 0.0], [0.2, 0.08, 0.2]
    hand, obj = moved(HAND, q, t), moved(OBJ, q, t)
    slid = [obj[0], obj[1], obj[2] - 0.006] + obj[3:]               # 6 mm down through the jaws
    assert D.hold_change(HAND, OBJ, hand, slid)[0] == pytest.approx(0.006, abs=1e-9)
    c, s = math.cos(math.radians(10)), math.sin(math.radians(10))
    tipped = obj[:3] + D.qmul([c, s, 0.0, 0.0], obj[3:])            # 20 degrees about world x
    assert D.hold_change(HAND, OBJ, hand, tipped)[1] == pytest.approx(20.0, abs=0.01)


def test_an_object_left_on_the_table_is_far_from_a_lifted_hand():
    lifted = [HAND[0], HAND[1], HAND[2] + 0.15] + HAND[3:]
    assert D.hold_change(HAND, OBJ, lifted, OBJ)[0] == pytest.approx(0.15, abs=1e-9)


# ---- the fourteen-tool server (P1) and the goal contract (P4)
import collections  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
import vabar005_server as S5  # noqa: E402

VABAR = ROOT.parent / "external/vabar_study/VABAR"
sim = pytest.mark.skipif(not (VABAR / ".venv").exists(), reason="VABAR is not installed")
bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
STALL = {"skill": "move_arm_until_stall", "objects": ["arm0"], "params": [0.55, 0.05, 0.80, 0.0, 0.0, 1.0, 0.0]}
OBS = {"objects": {"arm0": {"type": "arm", "x": 0.675, "y": 0.17, "z": 1.159, "qw": S, "qx": 0.0, "qy": S, "qz": 0.0, "gripper_position": 0.2},
                   "tool_a": {"type": "tool", "x": 0.6, "y": 0.0, "z": 0.738, "qw": S, "qx": S, "qy": 0.0, "qz": 0.0}}}


def test_the_new_server_has_the_thirteen_skills_unchanged_plus_one_and_no_suite_tool():
    import vabar002_server as S2
    assert [s for s in S5.SKILLS if s["skill"] != "move_arm_until_stall"] == S2.SKILLS                      # signatures, tools and descriptions of the thirteen
    new = [s for s in S5.SKILLS if s["skill"] == "move_arm_until_stall"]
    assert len(S5.SKILLS) == 14 and len(new) == 1 and new[0]["tool"] == "robot.move_cartesian_until_contact" and new[0]["params"] == S5.POSE
    assert "No collision checking" in new[0]["doc"] and "stalled is not arrived" in new[0]["doc"]
    src = (ROOT / "vabar005_server.py").read_text()
    assert "suite_tools=False" in src and "NO INDEPENDENT" in src and "COLLISION CHECKING" in src
    assert new[0]["optional_params"] == {"names": ["speed"], "low": [0.1], "high": [1.0]} and all("optional_params" not in s for s in S5.SKILLS if s is not new[0])   # P3: one optional number, on this skill only
    assert 'if speed["next"] is not None and k.get("stop_on_stall"):' in src and 'speed["next"] = ps[7] if len(ps) > 7 else None' in src          # nothing reaches the servo unless a speed was given for this call
    for hint in ("half", "0.5", "set down", "set-down", "lower the ring", "slow"):
        assert hint not in " ".join(s["doc"] for s in S5.SKILLS).lower(), hint                              # the contract only: no withheld strategy in what an agent reads
    for withheld in ("sim.plan_pick", "sim.plan_place", "sim.get_phase", "TOOL_STATIONS", "sim.next_job", "routine", "whatif", "tolerance="):
        assert withheld not in src.split('"""', 2)[2], withheld                                              # nothing of the suite, no what-if, no changed tolerance
    assert S5.TASKS == {1: ("tool_hanging/wrenches_level1", 6000), 2: ("tool_hanging/wrenches", 2400)}       # the official budget is a constant of the file
    proto = json.loads((ROOT / "docs/vabar_002/protocol.json").read_text())
    assert hashlib.sha256((ROOT / "vabar002_server.py").read_bytes()).hexdigest() == proto["frozen_files_sha256"]["vabar002_server.py"]
    assert set(re.findall(r'"tool": "([\w.]+)"', src)) - {"robot.move_cartesian_until_contact"} == {s["tool"] for s in S2.SKILLS}


Ref = collections.namedtuple("Ref", "base path arg")
Cond = collections.namedtuple("Cond", "head args op value modal modal_arg children")


def leaf(head, *args, op="", value=None):
    return Cond(head, tuple(args), op, value, "", None, ())


def group(obj, hook, clear):
    return Cond("and", (), "", None, "", None, (leaf("encloses", Ref(obj, ("ring",), None), Ref(hook, ("shank",), None)), leaf("contact-force", Ref(obj, (), None), Ref(hook, (), None), op=">=", value=0.2),
                                                leaf("speed", Ref(obj, (), None), op="<=", value=0.05), leaf("hands-clear", Ref(obj, (), None), op=">", value=clear)))


def test_the_goal_contract_names_objects_features_fixtures_relations_and_only_the_documents_thresholds():
    two = Cond("hold-for", (), "", None, "hold-for", 2.0, (Cond("and", (), "", None, "", None, (group("tool_a", "hook_2", 0.14), group("tool_b", "hook_1", 0.17))),))
    c = S5.goal_contract(two)
    assert [(x["object"], x["feature"], x["fixture"], x["fixture_feature"], x["hold_s"]) for x in c] == [("tool_a", "tool_a.ring", "hook_2", "hook_2.shank", 2.0), ("tool_b", "tool_b.ring", "hook_1", "hook_1.shank", 2.0)]
    r = c[1]["requirements"]
    assert [x["relation"] for x in r] == ["encloses", "contact-force", "speed", "hands-clear"]
    assert "value" not in r[0] and "op" not in r[0]                                                        # enclosure has no number in the task document, and none is added
    assert [(x["op"], x["value"]) for x in r[1:]] == [(">=", 0.2), ("<=", 0.05), (">", 0.17)]
    assert r[0]["feedback"] == ["goal.0.1.0.encloses", "goal.0.1.0.offset", "goal.0.1.0.clearance"] and r[3]["feedback"] == ["goal.0.1.3.distance"]
    one = S5.goal_contract(Cond("hold-for", (), "", None, "hold-for", 1.0, (group("w", "h", 0.21),)))
    assert one[0]["requirements"][2]["feedback"] == ["goal.0.2.speed"] and one[0]["hold_s"] == 1.0          # the one-object task: same contract, its own key depth
    text = json.dumps(c)
    assert "tol" not in text and "reference" not in text and set(S5.FEATURE_KEYS) == {"center", "normal", "inner_r", "axis", "radius", "frame"}   # as in VABAR-002: geometry only


def test_the_action_check_and_the_proposal_binding_cover_the_new_skill():
    import vabar002_proposals as VP
    import vabar002_runner as VR
    acts = [{k: s[k] for k in ("skill", "object_types", "params", "optional_params", "doc") if k in s} for s in S5.SKILLS]
    assert VR.check(STALL, OBS, acts) is None
    for bad in ({**STALL, "objects": ["tool_a"]}, {**STALL, "params": STALL["params"][:6]}, {**STALL, "params": [0.55, 0.05, 3.0, 0.0, 0.0, 1.0, 0.0]}, {**STALL, "params": [float("nan")] + STALL["params"][1:]},
                {**STALL, "objects": ["arm0", "tool_a"]}, {"skill": "robot.move_cartesian_until_contact", "objects": ["arm0"], "params": STALL["params"]}):
        assert VR.check(bad, OBS, acts) is not None
    store = VP.PoseProposalStore()
    with pytest.raises(ValueError):
        store.issue("ep1", 0, OBS, "cap", "h1", {**STALL, "objects": ["tool_a"]}, acts, VR.check)           # an invalid action is never issued
    pid = store.issue("ep1", 0, OBS, "cap", "h1", STALL, acts, VR.check)["proposal_id"]
    moved = json.loads(json.dumps(OBS))
    moved["objects"]["arm0"]["z"] -= 0.02                                                                    # a stalled move leaves the hand somewhere else
    assert store.take(pid, "ep1", 0, moved, "h1")[1]["code"] == "STALE_PROPOSAL"
    pid = store.issue("ep1", 0, OBS, "cap", "h1", STALL, acts, VR.check)["proposal_id"]
    got, err = store.take(pid, "ep1", 0, OBS, "h1")
    assert err is None and got == STALL
    store.consumed(pid, "completed")
    assert store.take(pid, "ep1", 0, OBS, "h1")[1]["code"] == "PROPOSAL_CONSUMED"
    assert store.take(store.issue("ep1", 0, OBS, "cap", "h1", STALL)["proposal_id"], "ep1", 1, OBS, "h1")[1]["code"] == "STALE_PROPOSAL"   # the version advanced: e.g. an interrupted operation


class Fake14:
    """A stand-in server with the real reply shapes: the new skill stalls once, then arrives."""

    def __init__(self):
        self.calls, self.seen = 0, []

    def _obs(self):
        return {**OBS, "goal": [{"object": "tool_a"}], "goal_met": len(self.seen) >= 2, "done": len(self.seen) >= 2, "steps_used": 50 * len(self.seen)}

    def call(self, cmd, **kw):
        self.calls += 1
        if cmd == "reset":
            return self._obs()
        if cmd == "available_actions":
            return {"actions": [{k: s[k] for k in ("skill", "object_types", "params", "doc")} for s in S5.SKILLS]}
        self.seen.append(kw["action"])
        out = "stalled" if len(self.seen) == 1 else "arrived"
        return {"status": "completed", "steps": 50, "wall_s": 0.01, "result": {"outcome": out, "arrived": out == "arrived", "position_error_m": 0.007, "steps": 50, "collision_checked": False}, "observation": self._obs()}


@bwrap
def test_a_sandboxed_program_uses_the_new_skill_through_the_checked_runtime_and_sees_stalled_apart_from_arrived():
    import ag012_runtime as RT
    import vabar002_coder as VC
    import vabar002_runner as VR
    from robot_agent.deadlines import Deadline
    prog = '''
class SkillApproach:
    def reset(self, task):
        self.obj = task["goal"][0]["object"]              # the name comes from the contract
        self.log = []
    def act(self, observation, last_result):
        if last_result is not None:
            self.log.append(last_result["result"]["outcome"])
        if self.log == ["stalled"]:                        # a stalled move is not treated as arrived: one more, corrected, command
            return {"skill": "move_arm_until_stall", "objects": ["arm0"], "params": [0.55, 0.05, 0.807, 0.0, 0.0, 1.0, 0.0]}
        if not self.log:
            return {"skill": "move_arm_until_stall", "objects": ["arm0"], "params": [0.55, 0.05, 0.80, 0.0, 0.0, 1.0, 0.0]}
        return {"skill": "sim.plan_pick", "objects": [self.obj], "params": []}
'''
    srv, sess = Fake14(), VC.Loaded(prog)
    try:
        r = RT.run_episode(srv, sess, VR.check, "wrench", 2, 0, Deadline(60), 30)
    finally:
        sess.close()
    assert r["success"] and r["end"] == "goal" and r["skills"] == 2 and r["invalid_actions"] == 0 and r["program_error"] is None
    assert [a["params"][2] for a in srv.seen] == [0.80, 0.807] and all(a["skill"] == "move_arm_until_stall" for a in srv.seen)


def start(tmp_path, ranges, *opts):
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_") and k != "VIRTUAL_ENV"}
    p = subprocess.Popen(["/home/user/miniconda3/bin/uv", "run", "python", str(ROOT / "vabar005_server.py"), "serve", str(tmp_path / "s.jsonl"), ranges, *opts], cwd=str(VABAR), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=open(tmp_path / "s.err", "a"), text=True, env=env)
    line = p.stdout.readline()
    return p, (json.loads(line) if line.strip() else None)


def ask(p, cmd, **kw):
    p.stdin.write(json.dumps({"cmd": cmd, **kw}) + "\n")
    p.stdin.flush()
    return json.loads(p.stdout.readline())


@sim
def test_on_the_simulator_the_new_skill_is_interrupted_at_the_operation_limit_and_the_budget_and_ranges_hold(tmp_path):
    """Against the real simulator: the official budget, the served range, the contract, and the hard interrupt of the new skill."""
    bad, ready = start(tmp_path, "0-1", "size=3")
    assert ready is None and bad.wait(timeout=60) != 0                                                       # no other task, and no way to pass a budget
    p, ready = start(tmp_path, "0-1", "size=2", "op_timeout_s=0.3")
    try:
        assert ready["max_steps"] == 2400 and ready["skills"] == 14 and ready["suite_tools"] is False and ready["task"] == "tool_hanging/wrenches"
        assert "error" in ask(p, "reset", family="wrench", size=2, seed=5) and "error" in ask(p, "reset", family="wrench", size=1, seed=0)
        o = ask(p, "reset", family="wrench", size=2, seed=0)
        assert o["steps_used"] + o["steps_left"] == 2400 and {g["object"] for g in o["goal"]} == {k for k, v in o["objects"].items() if v["type"] == "tool"}
        assert all(g["feature"] in o["features"] and g["fixture_feature"] in o["features"] for g in o["goal"])
        assert ask(p, "execute_action", action={**STALL, "objects": [o["goal"][0]["object"]]})["status"] == "invalid"
        r = ask(p, "execute_action", action={**STALL, "params": [0.55, 0.05, 0.73, 0.0, 0.0, 1.0, 0.0]})     # toward a pose under the table: longer than the limit
        assert r["status"] == "operation_timeout" and r["observation"]["done"] and "result" not in r
        import time
        s1 = ask(p, "observe")["steps_used"]
        assert ask(p, "execute_action", action=STALL)["status"] == "episode_over"                            # a later action is refused, not run
        s2 = ask(p, "observe")["steps_used"]
        time.sleep(1.5)
        # Inherited from the VABAR-002 server (known, intermittent): the simulator step that was in flight at the
        # interrupt may still complete, so the counter can advance by ONE; after that nothing moves.
        assert s2 - s1 <= 1 and ask(p, "observe")["steps_used"] == s2
        o2 = ask(p, "reset", family="wrench", size=2, seed=1)
        assert not o2["done"] and o2["steps_used"] <= 10
        r = ask(p, "execute_action", action={"skill": "query_obb", "objects": [o2["goal"][0]["object"]], "params": []})
        assert r["status"] == "completed" and "obb" in r["result"]
    finally:
        p.stdin.write(json.dumps({"cmd": "close"}) + "\n")
        p.stdin.flush()
        p.wait(timeout=60)


def test_the_optional_speed_is_validated_and_bound_like_every_other_parameter():
    import vabar002_proposals as VP
    import vabar005_runner as R5
    acts = [{k: s[k] for k in ("skill", "object_types", "params", "optional_params", "doc") if k in s} for s in S5.SKILLS]
    slow = {**STALL, "params": STALL["params"] + [0.5]}
    assert R5.check(STALL, OBS, acts) is None and R5.check(slow, OBS, acts) is None                          # with and without a speed
    assert R5.check({**STALL, "params": STALL["params"] + [0.1]}, OBS, acts) is None and R5.check({**STALL, "params": STALL["params"] + [1.0]}, OBS, acts) is None
    for bad in (0.05, 0.0, -0.5, 1.01, float("nan"), True, "0.5"):
        assert R5.check({**STALL, "params": STALL["params"] + [bad]}, OBS, acts) is not None, bad
    assert R5.check({**STALL, "params": STALL["params"] + [0.5, 0.5]}, OBS, acts) is not None                # one optional number only
    assert R5.check({**slow, "params": [9.0] + slow["params"][1:]}, OBS, acts) is not None                   # the pose is still checked
    for other in ("move_arm", "move_arm_linear"):
        assert R5.check({"skill": other, "objects": ["arm0"], "params": slow["params"]}, OBS, acts) is not None   # no other skill takes a speed
    store = VP.PoseProposalStore()
    with pytest.raises(ValueError):
        store.issue("ep1", 0, OBS, "cap", "h1", {**STALL, "params": STALL["params"] + [2.0]}, acts, R5.check)
    pid = store.issue("ep1", 0, OBS, "cap", "h1", slow, acts, R5.check)["proposal_id"]
    got, err = store.take(pid, "ep1", 0, OBS, "h1")
    assert err is None and got == slow                                                                    # the speed is part of the frozen action
    store.consumed(pid, "completed")
    assert store.take(pid, "ep1", 0, OBS, "h1")[1]["code"] == "PROPOSAL_CONSUMED"


@sim
def test_on_the_simulator_the_speed_slows_one_move_only_and_leaves_the_default_alone(tmp_path):
    p, ready = start(tmp_path, "0-0", "size=2", "op_timeout_s=0.3")
    try:
        ask(p, "reset", family="wrench", size=2, seed=0)
        r = ask(p, "execute_action", action={**STALL, "params": [0.55, 0.05, 0.73, 0.0, 0.0, 1.0, 0.0, 0.2]})   # slow, toward a pose under the table
        assert r["status"] == "operation_timeout" and r["observation"]["done"]                             # the interrupt holds with a speed
    finally:
        p.stdin.write(json.dumps({"cmd": "close"}) + "\n")
        p.stdin.flush()
        p.wait(timeout=60)
    p, ready = start(tmp_path, "0-0", "size=2")
    try:
        assert ready["max_steps"] == 2400
        acts = {a["skill"]: a for a in ask(p, "available_actions")["actions"]} if ask(p, "reset", family="wrench", size=2, seed=0) else {}
        assert acts["move_arm_until_stall"]["optional_params"]["names"] == ["speed"] and "optional_params" not in acts["move_arm"]
        A, B = [0.55, 0.05, 0.90, 0.0, 0.0, 1.0, 0.0], [0.55, 0.05, 0.78, 0.0, 0.0, 1.0, 0.0]

        def go(ps):
            return ask(p, "execute_action", action={**STALL, "params": ps})
        go(A)
        fast = go(B)
        go(A)
        slow = go(B + [0.3])
        go(A)
        again = go(B)
        assert fast["result"]["arrived"] and slow["result"]["arrived"] and again["result"]["arrived"]
        assert fast["result"]["speed"] is None and slow["result"]["speed"] == 0.3 and slow["result"]["collision_checked"] is False
        assert slow["steps"] > 1.5 * fast["steps"] and abs(again["steps"] - fast["steps"]) <= 0.25 * fast["steps"]      # slower when asked; the default is back on the next move
        assert slow["result"]["position_error_m"] < 0.004 and fast["result"]["position_error_m"] < 0.004              # the same arrival ball
        for bad in (B + [0.05], B + [1.5], B + [0.5, 0.5]):
            assert go(bad)["status"] == "invalid"
        assert ask(p, "execute_action", action={"skill": "move_arm", "objects": ["arm0"], "params": B + [0.5]})["status"] == "invalid"
    finally:
        p.stdin.write(json.dumps({"cmd": "close"}) + "\n")
        p.stdin.flush()
        p.wait(timeout=60)
