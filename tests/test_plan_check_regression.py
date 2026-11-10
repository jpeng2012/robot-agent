"""F029 regression: the current plan_check reproduces the frozen F028 checker (docs/f028/frozen_src, sha 928697f2…)."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from robot_agent import plan_check
from test_plan_check import CASES, PLAN_ONLY, initial, task

SNAPSHOT = Path(__file__).resolve().parents[1] / "docs" / "f028" / "frozen_src" / "plan_check.py"
SNAPSHOT_SHA256 = "928697f2d1baa0ab070fc4b0639d6b8b9ab59d43d9b539bf7298559952e93d19"  # pinned in traces/f028_v1/manifest.json
SWIFT_F028 = {  # Swift's recorded F028 plans (v0, v1: frozen run; v2: second-revision continuation)
    "v0": [{"op": "open", "container_id": "box"}, {"op": "pick", "object_id": "cube_red"},
           {"op": "place", "object_id": "cube_red", "destination": {"region": "delivery"}}, {"op": "finish"}],
    "v1": [{"op": "open", "container_id": "box"}, {"op": "pick", "object_id": "cube_red"},
           {"op": "pick", "object_id": "cube_blue"}, {"op": "place", "object_id": "cube_blue", "destination": {"x": 0.3, "y": 0.3}},
           {"op": "pick", "object_id": "cube_red"}, {"op": "place", "object_id": "cube_red", "destination": {"region": "delivery"}},
           {"op": "finish"}],
    "v2": [{"op": "open", "container_id": "box"}, {"op": "pick", "object_id": "cube_red"},
           {"op": "place", "object_id": "cube_red", "destination": {"x": 0.3, "y": 0.3}}, {"op": "pick", "object_id": "cube_blue"},
           {"op": "place", "object_id": "cube_blue", "destination": {"x": 0.3, "y": 0.4}}, {"op": "pick", "object_id": "cube_red"},
           {"op": "place", "object_id": "cube_red", "destination": {"region": "delivery"}}, {"op": "finish"}],
}


def frozen():
    assert hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest() == SNAPSHOT_SHA256
    spec = importlib.util.spec_from_file_location("plan_check_f028", SNAPSHOT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PLANS = {**{k: v[0] for k, v in CASES.items()}, **{k: v[0] for k, v in PLAN_ONLY.items()}, **SWIFT_F028}


@pytest.mark.parametrize("name", PLANS)
def test_current_checker_matches_the_f028_snapshot(name):
    old, text = frozen(), json.dumps({"plan": PLANS[name]})
    a = old.check_plan(old.parse_plan(text)[0], task(), initial())
    b = plan_check.check_plan(plan_check.parse_plan(text)[0], task(), initial())
    assert b.pop("predicted_states") is not None  # the only addition (F029)
    assert a == b
    if a["failure"] is not None:
        assert old.feedback(a) == plan_check.feedback(b)


def test_recorded_f028_verdicts():
    v = {k: plan_check.check_plan(plan_check.parse_plan(json.dumps({"plan": p}))[0], task(), initial())
         for k, p in SWIFT_F028.items()}
    assert (v["v0"]["valid"], v["v0"]["failure"]["code"], v["v0"]["failure"]["blockers"]) == (False, "DESTINATION_OCCUPIED", ["cube_blue"])
    assert (v["v1"]["valid"], v["v1"]["failure"]["code"], v["v1"]["failure"]["reasons"]) == (False, "ALREADY_HOLDING", ["gripper_full"])
    assert (v["v2"]["valid"], v["v2"]["physical_actions"]) == (True, 7)
