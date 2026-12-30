"""VABAR-004 (geometric transfer): the name aliasing shows one wrench truthfully, and the per-wrench outcome uses the task's thresholds."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import vabar004_eval as V  # noqa: E402

OBS = {"objects": {"arm0": {"type": "arm", "y": 0.17}, "arm1": {"type": "arm", "y": -0.17}, "ring_spanner_17": {"type": "tool", "x": 0.479, "y": -0.14}, "ring_spanner_19": {"type": "tool", "x": 0.5, "y": 0.14}},
       "features": {"ring_spanner_17.ring": {"center": [0.61, -0.14, 0.735], "inner_r": 0.01088}, "ring_spanner_19.ring": {"center": [0.61, 0.14, 0.734], "inner_r": 0.00816},
                    "wrench_hook_1.shank": {"axis": [[0.82, -0.06, 1.13], [0.88, -0.06, 1.13]]}, "wrench_hook_2.shank": {"axis": [[0.82, 0.06, 1.13], [0.88, 0.06, 1.13]]}},
       "goal_feedback": {"goal.0.0.0.encloses": True, "goal.0.0.0.offset": 0.003, "goal.0.0.1.force": 2.9, "goal.0.0.2.speed": 0.001, "goal.0.0.3.distance": 0.3,
                         "goal.0.1.0.encloses": False, "goal.0.1.0.offset": 0.45, "goal.0.1.1.force": 0.0, "goal.0.1.2.speed": 0.0, "goal.0.1.3.distance": 0.46, "held_s": 0.0, "encloses": True, "offset": 0.003},
       "goal_met": False, "done": False}


def test_cells_are_one_native_and_each_wrench_with_both_arm_namings():
    assert V.cells() == [("native", None, False), ("aliased", "ring_spanner_19", False), ("aliased", "ring_spanner_19", True), ("aliased", "ring_spanner_17", False), ("aliased", "ring_spanner_17", True)]


def test_aliasing_shows_one_wrench_with_its_own_hook_and_feedback_and_hides_the_other():
    o = V.alias_obs(OBS, "ring_spanner_17", False)
    assert set(o["objects"]) == {"arm0", "arm1", "wrench_1"} and o["objects"]["wrench_1"] == OBS["objects"]["ring_spanner_17"]
    assert o["features"] == {"wrench_1.ring": OBS["features"]["ring_spanner_17.ring"], "wrench_hook_1.shank": OBS["features"]["wrench_hook_1.shank"]}
    assert o["goal_feedback"]["encloses"] is False and o["goal_feedback"]["goal.0.0.encloses"] is False and o["goal_feedback"]["goal.0.3.distance"] == 0.46
    o = V.alias_obs(OBS, "ring_spanner_19", True)                                      # the 150 mm wrench goes on hook 2; arms under each other's names
    assert o["features"]["wrench_hook_1.shank"] == OBS["features"]["wrench_hook_2.shank"] and o["goal_feedback"]["encloses"] is True
    assert o["objects"]["arm0"]["y"] == -0.17 and o["objects"]["arm1"]["y"] == 0.17
    assert "ring_spanner_17" not in json.dumps(o) and OBS["objects"]["arm0"]["y"] == 0.17


def test_actions_are_mapped_back_to_the_true_names():
    a = {"skill": "query_grasp", "objects": ["arm0", "wrench_1"], "params": []}
    assert V.unalias_action(a, "ring_spanner_19", False)["objects"] == ["arm0", "ring_spanner_19"]
    assert V.unalias_action(a, "ring_spanner_19", True)["objects"] == ["arm1", "ring_spanner_19"] and a["objects"] == ["arm0", "wrench_1"]


def test_a_wrench_counts_as_hung_only_with_all_four_clauses_at_the_task_thresholds():
    assert V.hung(OBS, "ring_spanner_19") is True and V.hung(OBS, "ring_spanner_17") is False
    for k, bad in (("goal.0.0.1.force", 0.1), ("goal.0.0.2.speed", 0.06), ("goal.0.0.3.distance", 0.14), ("goal.0.0.0.encloses", False)):
        assert V.hung({"goal_feedback": {**OBS["goal_feedback"], k: bad}}, "ring_spanner_19") is False
    assert V.hung({"goal_feedback": {}}, "ring_spanner_19") is None


def test_the_run_refuses_without_a_frozen_protocol(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "PROTOCOL", tmp_path / "protocol.json")
    with pytest.raises(SystemExit):
        V.frozen_protocol()
