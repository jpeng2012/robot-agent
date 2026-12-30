"""PER004-D: the offset rule, the declared order and the scoring geometry. No simulator."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import per004_adapter as AD  # noqa: E402
import per004d_run as D  # noqa: E402
import per004d_score as S  # noqa: E402

AXIS = [[0.8189, 0.0, 1.132716], [0.88, 0.0, 1.132716]]


def obs():
    return {"objects": {"arm0": {"type": "arm", "x": 0.0, "y": 0.0, "z": 1.0}, "wrench_1": {"type": "tool", "x": 0.7, "y": 0.0, "z": 0.73}},
            "features": {S.RING: {"center": [0.7, 0.0, 0.74], "normal": [0, 0, 1], "inner_r": 0.014}, S.SHANK: {"axis": [list(p) for p in AXIS], "radius": 0.00249}},
            "goal_met": False, "done": False, "goal_feedback": {"goal.0.encloses": True, "goal.0.offset": 0.01, "goal.1.force": 1.0}}


def test_only_the_vertical_component_varies_and_the_end_offset_is_g0v():
    views = {mm: D.shown(obs(), mm) for mm in D.OFFSETS_MM}
    assert views[-1.721]["features"][S.SHANK]["axis"] == AD.view(obs(), "G0v")[0]["features"][S.SHANK]["axis"]
    for mm, v in views.items():
        for p, q in zip(v["features"][S.SHANK]["axis"], AXIS):
            assert [round(a - b, 6) for a, b in zip(p, q)] == [0.000008, -0.000003, round(mm / 1000.0, 6)]
        assert v["features"][S.RING]["center"] == [0.7, 0.0, 0.74] and v["goal_feedback"] == {"goal.1.force": 1.0} and v["objects"]["wrench_1"]["x"] == 0.7
    assert D.OFFSETS_MM == (0.0, -0.4, -0.8, -1.2, -1.721) and D.LAYOUTS == (5000, 5001, 5002, 5003) and D.REPS == 5


def test_the_order_is_one_fixed_shuffle_with_every_configuration_five_times():
    o = D.order()
    assert o == D.order() and len(o) == 100 and len(set(o)) == 100
    assert all(sum(1 for c in o if c[:2] == (layout, mm)) == 5 for layout in D.LAYOUTS for mm in D.OFFSETS_MM)
    assert o != sorted(o)


def test_run_refuses_without_a_declaration(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "DECL", tmp_path / "none.json")
    with pytest.raises(SystemExit):
        D.run(0, 0)


def step(k, action, ring, hand, z, enc, shown_z):
    return {"k": k, "action": action, "wall_s": 0.5, "shown_axis": [[0.8189, 0.0, shown_z], [0.88, 0.0, shown_z]],
            "true": {"objects": {"arm0": dict(zip("xyz", hand)), "wrench_1": {"z": z}}, "features": {S.RING: {"center": ring}, S.SHANK: {"axis": AXIS}}, "goal_feedback": {"goal.0.encloses": enc}, "steps_used": 10 * k}}


def test_episode_geometry_and_categories():
    g, mv = lambda w: {"skill": "set_gripper", "objects": ["arm0"], "params": [w]}, lambda p: {"skill": "move_arm", "objects": ["arm0"], "params": p + [1, 0, 0, 0]}
    vis_z = 1.132716 - 0.001721
    steps = [step(0, None, [0.7, 0, 0.74], [0, 0, 1], 0.73, False, vis_z), step(1, g(0.08), [0.7, 0, 0.74], [0, 0, 1], 0.73, False, vis_z), step(2, g(0.0), [0.7, 0, 0.74], [0.7, 0, 0.75], 0.73, False, vis_z),
             step(3, mv([0.7, 0, 0.9]), [0.7, 0, 0.9], [0.7, 0, 0.9], 0.89, False, vis_z), step(4, mv([0.75, 0.0, 1.0]), [0.8489, 0.0, vis_z + 0.002], [0.751, 0.0, 0.997], 1.1, True, vis_z),
             step(5, g(0.08), [0.8489, 0.0, vis_z - 0.003], [0.751, 0.0, 0.997], 1.09, True, vis_z)]
    e = S.episode(steps, True)
    assert e["category"] == "success" and e["released"] and e["enclosed_at_release"] and e["ring_at_release"]["depth_mm"] == pytest.approx(29.992, abs=0.01) and e["ring_at_release"]["height_mm"] == pytest.approx(2.0, abs=0.01)
    assert e["last_command_before_release"]["commanded_xyz"] == [0.75, 0.0, 1.0] and e["vertical_tracking_error_mm"]["last"] == pytest.approx(-3.0, abs=0.01) and e["holding_moves"] == 1
    steps[4]["true"]["goal_feedback"]["goal.0.encloses"] = False
    steps[5]["true"]["goal_feedback"]["goal.0.encloses"] = False
    steps[5]["true"]["objects"]["wrench_1"]["z"] = 0.73
    assert S.episode(steps, False)["category"] == "not threaded at release, dropped"
    assert S.episode(steps[:5], False)["category"] == "no release"
    assert S.wilson(20, 20)[1] == 1.0
