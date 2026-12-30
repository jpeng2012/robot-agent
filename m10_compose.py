#!/usr/bin/env python3
"""SCALE001-M10 C1 turn 42, stage 1: what connects the generic runner (src/robot_agent/compose.py) to this project.

  from_sandbox()   an agent-written component run by the COMP1 sandbox tools, as a capability
  from_library()   an M7 library record as a capability, if a named registry has validated it
  peg(), block()   two MOCKED scenarios with the same runner and contract (demonstration; not stage 2 hidden cases)

  .venv/bin/python m10_compose.py      every case in both scenarios, with check-then-abstain beside the tree

Everything is mocked: no image, simulator, robot, model call or GPU. Nothing here says how often a case occurs."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from robot_agent import compose as C  # noqa: E402

F = frozenset


# ------------------------------------------------------------------ existing pieces as capabilities

def from_sandbox(name, tools, src, inputs, output, **declared):
    """Each call is one fresh M3 sandbox. The input value must be {"item": id in tools.items}. Never trusted."""
    def fn(obs):
        r = tools.call(src, [obs["item"]])[0]
        if "error" in r:
            raise RuntimeError(r["error"])
        return r["out"]
    return C.Capability(name, inputs, output, fn, trusted=False, **declared)


def from_library(lib, pid, registry, fn, inputs, output, **declared):
    """Raises m7_library_access.Refused unless the record is validated in the registry. Its results stay unproven."""
    rec = lib.get(pid, "candidate_composition", registry)
    return C.Capability(rec["id"], inputs, output, fn, version=pid, trusted=False, **declared)


# ------------------------------------------------------------------ mocked scenarios

# One row per look: (value error, what the check measures). None = no answer, "crash" = the step raises.
CASES = {
    "reliable": [(0.1, 1.0)],
    "clears after a look": [(3.0, 6.0), (0.1, 1.0), (0.1, 1.0)],
    "stays doubtful": [(3.0, 6.0), (2.0, 5.0), (4.0, 6.0)],
    "no answer, then clear": [(None, 0), (0.1, 1.0), (0.1, 1.0)],
    "a step crashes": ["crash", "crash", "crash"],
    "gate refuses": [(0.1, 1.0)],
    "world changes during the look": [(3.0, 6.0), (0.1, 1.0), (0.1, 1.0)],
    "confidently wrong": [(5.0, 1.0)],
}


def _rows(case):
    return CASES[case] + [CASES[case][-1]] * 3


def _mock(case, world, look_event, upset, make_value):
    """The shared mock: a camera whose n-th image is row n of the case, and an estimator and a check that read it."""
    rows, seen = _rows(case), [0]

    def observe():
        seen[0] += 1
        return {"value": {"view": seen[0] - 1}}

    def estimate(view):
        row = rows[view["view"]]
        if row == "crash":
            raise RuntimeError("mocked crash")
        return {"value": None if row[0] is None else make_value(row[0])}

    def check(value, view):
        err, gap = rows[view["view"]]
        return {"value": value, "evidence": {"gap": gap if err is not None and value == make_value(err) else 9.0}}      # a value that this view does not show fails

    def motor(name, action):
        if name.startswith("look"):
            world.log(look_event)
            if case == "world changes during the look":
                world.log(upset)
        else:
            world.log("task_motion")
        return True
    return observe, estimate, check, motor


def peg(case):
    """Correct the tilt of a held peg. Value: tilt in degrees. (registry, world, planners, motor)"""
    world = C.World({"peg": {"x": 0.0, "y": 0.0}})
    observe, estimate, check, motor = _mock(case, world, "wrist_turn", "slip", lambda err: {"tilt_deg": 2.0 + err})
    ok = F({"wrist_turn"})                                     # a direction in the hand survives turning the wrist, not a slip
    tilt = lambda v: None if abs(v["tilt_deg"]) < 45 else "not a tilt"  # noqa: E731
    reg = [C.Capability("observe_peg", (), "peg_view", observe, observes=True, survives=ok, assumptions=F({"camera calibration"})),
           C.Capability("look_from_new_heading", (), "peg_view", observe, observes=True, motion="look", survives=ok, assumptions=F({"camera calibration"})),
           C.Capability("estimate_tilt", ("peg_view",), "peg_tilt", estimate, trusted=False, survives=ok, assumptions=F({"peg colour"}), doubts=F({"peg colour"}), valid=tilt),
           C.Capability("check_outline", ("peg_tilt", "peg_view"), "peg_tilt", check, verifies=True, requires={"gap": ("<=", 2.0)}, survives=ok, assumptions=F({"camera calibration", "peg shape"}), valid=tilt),
           C.Capability("correct_tilt", ("peg_tilt",), None, motion="task")]

    def correct(v, w):
        return "too little free space" if case == "gate refuses" else {"object": "peg", "target": {"tilt_deg": -v["tilt_deg"]}}
    return {c.name: c for c in reg}, world, {"look_from_new_heading": lambda w: {"object": "peg", "target": {"turn_deg": 60}}, "correct_tilt": correct}, motor


def block(case):
    """Place a held block on a stack. Value: stack position in metres."""
    world = C.World({"stack": {"x": 0.4, "y": 0.1}, "block": {"x": 0.2, "y": 0.0}})
    observe, estimate, check, motor = _mock(case, world, "camera_move", "push", lambda err: {"x": 0.4 + err / 100, "y": 0.1})
    ok = F({"camera_move"})                                    # a position in the world survives moving the camera, not a push
    pos = lambda v: None if 0 < v["x"] < 1 and -1 < v["y"] < 1 else "off the table"  # noqa: E731

    def agree(a, b):
        return {"value": b, "evidence": {"apart_mm": 1000 * max(abs(a["x"] - b["x"]), abs(a["y"] - b["y"]))}}
    reg = [C.Capability("observe_table", (), "table_view", observe, observes=True, survives=ok, assumptions=F({"camera calibration"})),
           C.Capability("look_from_other_side", (), "table_view", observe, observes=True, motion="look", survives=ok, assumptions=F({"camera calibration"})),
           C.Capability("locate_stack", ("table_view",), "stack_position", estimate, trusted=False, survives=ok, assumptions=F({"block colour"}), doubts=F({"block colour"}), valid=pos),
           C.Capability("check_support", ("stack_position", "table_view"), "stack_position", check, verifies=True, requires={"gap": ("<=", 2.0)}, survives=ok, assumptions=F({"camera calibration", "table is flat"}), valid=pos),
           C.Capability("two_views_agree", ("stack_position", "stack_position"), "stack_position", agree, verifies=True, requires={"apart_mm": ("<=", 5.0)}, survives=ok, assumptions=F({"stack did not move"}), valid=pos),
           C.Capability("place_on_stack", ("stack_position",), None, motion="task")]

    def place(v, w):
        return "too little clearance" if case == "gate refuses" else {"object": "block", "target": dict(v)}
    return {c.name: c for c in reg}, world, {"look_from_other_side": lambda w: {"object": "stack", "target": {"side": "left"}}, "place_on_stack": place}, motor


DOUBT = ["use", "doubtful"]


def _tree(observe, look, estimate, check, act):
    """Estimate and check; if that fails, look again (twice at most); act on what passed."""
    def once(source, n):
        return [{"call": source, "out": f"v{n}"}, {"call": estimate, "in": [f"v{n}"], "out": f"e{n}", "accept": DOUBT}, {"call": check, "in": [f"e{n}", f"v{n}"], "out": "best"}]
    return {"sequence": [{"fallback": [{"sequence": once(observe, 0)}, {"retry": 1, "node": {"sequence": once(look, 1)}}]}, {"call": act, "in": ["best"]}]}


PEG_TREE = _tree("observe_peg", "look_from_new_heading", "estimate_tilt", "check_outline", "correct_tilt")
BLOCK_TREE = {"sequence": [                                    # a different shape: two views must agree
    {"fallback": [
        {"sequence": [
            {"call": "observe_table", "out": "v0"}, {"call": "locate_stack", "in": ["v0"], "out": "p0", "accept": DOUBT},
            {"fallback": [
                {"call": "check_support", "in": ["p0", "v0"], "out": "best"},
                {"sequence": [{"call": "look_from_other_side", "out": "v1"}, {"call": "locate_stack", "in": ["v1"], "out": "p1", "accept": DOUBT}, {"call": "two_views_agree", "in": ["p0", "p1"], "out": "best"}]}]}]},
        {"sequence": [{"call": "look_from_other_side", "out": "v2"}, {"call": "locate_stack", "in": ["v2"], "out": "p2", "accept": DOUBT}, {"call": "check_support", "in": ["p2", "v2"], "out": "best"}]}]},
    {"call": "place_on_stack", "in": ["best"]}]}


def _check_only(tree_of, observe, estimate, check, act):
    return {"sequence": tree_of(observe, observe, estimate, check, act)["sequence"][0]["fallback"][0]["sequence"] + [{"call": act, "in": ["best"]}]}


SCENARIOS = {
    "peg": (peg, PEG_TREE, _check_only(_tree, "observe_peg", "estimate_tilt", "check_outline", "correct_tilt")),
    "block": (block, BLOCK_TREE, _check_only(_tree, "observe_table", "locate_stack", "check_support", "place_on_stack"))}


def run(scenario, case, tree=None):
    make, default, _ = SCENARIOS[scenario]
    return C.run(json.dumps(tree or default), *make(case))


def main():
    for s, (_, tree, check_only) in SCENARIOS.items():
        print(f"\n{s}\n| case | check only | tree | looks | reason |\n|---|---|---|---|---|")
        for case in CASES:
            a, b = run(s, case, check_only), run(s, case, tree)
            print(f"| {case} | {a['outcome']} | {b['outcome']} | {b['looks']} | {b['reason']} |")


if __name__ == "__main__":
    main()
