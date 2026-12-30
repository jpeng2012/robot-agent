"""VABAR-003 (observation sensitivity): what the perturbation changes, what it must not leave true, and matching."""
import io
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import vabar003_eval as E  # noqa: E402

OBS = {"objects": {"arm0": {"type": "arm", "x": 0.67, "y": 0.17, "z": 1.16, "qw": 0.7, "qx": 0.0, "qy": 0.7, "qz": 0.0, "gripper_position": 0.18},
                   "wrench_1": {"type": "tool", "category": "wrench_adjustable_260", "x": 0.6, "y": 0.004, "z": 0.737, "qw": 0.7, "qx": 0.7, "qy": 0.0, "qz": 0.0}},
       "features": {"wrench_1.ring": {"center": [0.77, 0.004, 0.737], "normal": [0.0, 0.0, 1.0], "inner_r": 0.01414, "frame": "world"},
                    "wrench_hook_1.shank": {"axis": [[0.8189, 0.0, 1.13272], [0.88, 0.0, 1.13272]], "radius": 0.00249, "frame": "world"}},
       "goal_met": False, "goal_feedback": {"goal.0.0.encloses": False, "goal.0.0.offset": 0.02, "goal.0.0.clearance": -0.001, "goal.0.1.force": 0.0, "goal.0.2.speed": 0.0, "goal.0.3.distance": 0.03,
                                            "held_s": 0.0, "hold_progress": 0.0, "encloses": False, "offset": 0.02, "clearance": -0.001},
       "steps_used": 5, "steps_left": 5995, "done": False}
OBB = {"name": "wrench_1", "obb": {"center": {"x": 0.66, "y": 0.004, "z": 0.737}, "extent": {"x": 0.13, "y": 0.01, "z": 0.02}, "orientation": {"w": 0.7, "x": 0.7, "y": 0.0, "z": 0.0}},
       "grasp_position": {"x": 0.66, "y": 0.004, "z": 0.737}, "grasp_heading_deg": 90.0, "top_z": 0.747, "bottom_z": 0.727,
       "candidates": [{"position": {"x": 0.77, "y": 0.004, "z": 0.74}, "rotation": {"w": 0.0, "x": 0.87, "y": 0.49, "z": 0.0}, "width": 0.045}]}


def norm(v):
    return math.sqrt(sum(c * c for c in v))


def test_grid_is_the_unperturbed_cell_and_five_conditions_at_five_levels():
    g = E.cells()
    assert g[0] == ("none", "none", 0) and len(g) == 26 and len(set(g)) == 26
    assert {mm for _, _, mm in g[1:]} == {1, 2, 4, 8, 16}


def test_bias_has_the_stated_length_one_direction_per_episode_and_scales_with_the_level():
    a, b = E.offsets(("ring", "bias", 4), 4003, 0), E.offsets(("ring", "bias", 4), 4003, 9)
    assert a == b and a["hook"] == E.ZERO and norm(a["ring"]) == pytest.approx(0.004)
    c = E.offsets(("ring", "bias", 16), 4003, 0)
    assert [x * 4 for x in a["ring"]] == pytest.approx(list(c["ring"]))                       # the same direction at every level
    assert E.offsets(("ring", "bias", 4), 4004, 0)["ring"] != a["ring"]                        # another configuration, another direction
    both = E.offsets(("both", "bias", 8), 4003, 0)
    assert both["ring"] == both["hook"] and norm(both["ring"]) == pytest.approx(0.008)


def test_noise_changes_with_every_observation_and_has_the_stated_rms():
    draws = [E.offsets(("hook", "noise", 2), 4000, k)["hook"] for k in range(4000)]
    assert draws[0] != draws[1] and E.offsets(("hook", "noise", 2), 4000, 1)["hook"] == draws[1]
    assert math.sqrt(sum(norm(d) ** 2 for d in draws) / len(draws)) == pytest.approx(0.002, rel=0.05)
    assert all(E.offsets(("hook", "noise", 2), 4000, k)["ring"] == E.ZERO for k in range(3))


def test_ring_error_moves_every_wrench_position_together_and_leaves_arm_hook_and_shapes_alone():
    off = {"ring": (0.004, -0.002, 0.001), "hook": E.ZERO}
    o = E.perturb_obs(OBS, off)
    ring, body = o["features"]["wrench_1.ring"]["center"], o["objects"]["wrench_1"]
    assert ring == pytest.approx([0.774, 0.002, 0.738]) and (body["x"], body["y"], body["z"]) == pytest.approx((0.604, 0.002, 0.738))
    # the body frame may not give the true ring centre back: ring minus body is unchanged, both are displaced
    assert [r - body[k] for r, k in zip(ring, "xyz")] == pytest.approx([0.17, 0.0, 0.0])
    assert o["objects"]["arm0"] == OBS["objects"]["arm0"] and o["features"]["wrench_hook_1.shank"] == OBS["features"]["wrench_hook_1.shank"]
    assert o["features"]["wrench_1.ring"]["normal"] == [0.0, 0.0, 1.0] and o["features"]["wrench_1.ring"]["inner_r"] == 0.01414
    assert all(body[k] == OBS["objects"]["wrench_1"][k] for k in ("qw", "qx", "qy", "qz"))
    assert OBS["features"]["wrench_1.ring"]["center"] == [0.77, 0.004, 0.737]                  # the true observation is not changed


def test_hook_error_moves_both_end_points_and_nothing_else():
    o = E.perturb_obs(OBS, {"ring": E.ZERO, "hook": (0.0, 0.008, 0.0)})
    assert o["features"]["wrench_hook_1.shank"]["axis"] == [[0.8189, 0.008, 1.13272], [0.88, 0.008, 1.13272]]
    assert o["features"]["wrench_1.ring"] == OBS["features"]["wrench_1.ring"] and o["objects"] == OBS["objects"]


def test_true_metric_measurements_are_withheld_in_every_condition_and_effect_flags_are_kept():
    for off in ({"ring": E.ZERO, "hook": E.ZERO}, {"ring": (0.01, 0.0, 0.0), "hook": E.ZERO}):
        fb = E.perturb_obs(OBS, off)["goal_feedback"]
        assert not [k for k in fb if k.split(".")[-1] in ("offset", "clearance", "distance")]
        assert fb["encloses"] is False and "goal.0.1.force" in fb and "held_s" in fb and "goal.0.2.speed" in fb
    assert E.perturb_obs(OBS, {"ring": E.ZERO, "hook": E.ZERO})["features"] == OBS["features"]  # zero error shows the true features


def test_query_answers_about_the_wrench_move_with_it():
    r = E.perturb_result(OBB, (0.01, 0.0, -0.002))
    assert r["obb"]["center"] == {"x": 0.67, "y": 0.004, "z": 0.735} and r["grasp_position"]["x"] == 0.67
    assert r["candidates"][0]["position"] == {"x": 0.78, "y": 0.004, "z": 0.738}
    assert r["top_z"] == 0.745 and r["bottom_z"] == 0.725
    assert r["obb"]["extent"] == OBB["obb"]["extent"] and r["obb"]["orientation"] == OBB["obb"]["orientation"] and r["candidates"][0]["rotation"] == OBB["candidates"][0]["rotation"]


class FakeServer:
    calls = 0

    def call(self, cmd, **kw):
        self.calls += 1
        if cmd == "reset":
            return dict(OBS)
        if cmd == "available_actions":
            return {"actions": []}
        return {"status": "completed", "steps": 0, "result": OBB, "observation": dict(OBS)}


def test_the_view_gives_matched_realizations_to_any_policy_and_keeps_the_true_state_in_the_harness_trace():
    seen = []
    for _ in range(2):                                                                         # two "policies" on the same configuration
        trace = io.StringIO()
        v = E.Perturbed(FakeServer(), trace)
        v.cell, v.tag = ("ring", "noise", 8), {"cell": ["ring", "noise", 8]}
        a = v.call("reset", family="wrench", size=1, seed=4001)
        v.call("available_actions")
        b = v.call("execute_action", action={"skill": "query_obb", "objects": ["wrench_1"], "params": []})
        seen.append((a["features"]["wrench_1.ring"]["center"], b["observation"]["features"]["wrench_1.ring"]["center"], b["result"]["obb"]["center"]))
        recs = [json.loads(x) for x in trace.getvalue().splitlines()]
        assert [r["k"] for r in recs] == [0, 1] and all(r["true"]["features"]["wrench_1.ring"]["center"] == [0.77, 0.004, 0.737] for r in recs)
        assert "offset" in recs[0]["true"]["goal_feedback"]                                    # the trace keeps what the program is not shown
    assert seen[0] == seen[1] and seen[0][0] != seen[0][1] != [0.77, 0.004, 0.737]
    e = E.offsets(("ring", "noise", 8), 4001, 1)["ring"]
    assert seen[0][2]["x"] == pytest.approx(0.66 + e[0], abs=1e-5)                             # the query answer uses the same realization as its observation


def test_the_run_refuses_without_a_frozen_protocol(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "PROTOCOL", tmp_path / "protocol.json")
    with pytest.raises(SystemExit):
        E.frozen_protocol()
    (tmp_path / "protocol.json").write_text(json.dumps({"status": "draft", "files_sha256": {}}))
    with pytest.raises(SystemExit):
        E.frozen_protocol()
    (tmp_path / "protocol.json").write_text(json.dumps({"status": "frozen", "files_sha256": {"vabar003_eval.py": "0" * 64}}))
    with pytest.raises(SystemExit):
        E.frozen_protocol()
