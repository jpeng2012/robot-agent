"""V2-F043: drawer-task skill contracts and the protocol's gate ordering (no simulator)."""
import pytest

np = pytest.importorskip("numpy")

import v2_dataset as DS  # noqa: E402
import v2_f043_contracts as C  # noqa: E402
import v2_f043_study as S  # noqa: E402


def test_every_level_names_contracted_skills_and_chains():
    for level, seq in C.LEVELS.items():
        assert all(s in C.SKILLS for s in seq)
    assert C.LEVELS[1] == C.LEVELS[2][:2] and C.LEVELS[3][1:] == C.LEVELS[2]
    for s in C.SKILLS.values():
        c = s.contract
        assert c.goal_schema and c.preconditions and c.expected_effects and c.termination and c.failure_conditions and c.safety and c.max_steps > 0
        assert s.allowed_contacts and s.observable_completion and s.status


def test_contracts_quote_the_frozen_monitor_limits():
    text = " ".join(C.SKILLS["extract_object"].contract.safety)
    for key in ("cup_clear_m", "slip_m", "joint_margin_rad", "arm_clear_m"):
        assert str(DS.MONITOR_LIMITS[key]) in text
    assert not any("any fixture" in a for s in C.SKILLS.values() for a in s.allowed_contacts)       # no skill is allowed robot-fixture contact in general
    assert "handle" in C.SKILLS["open_drawer"].allowed_contacts[0]


def test_gate_thresholds_and_held_out_block():
    assert S.GATES["A1_min_extracted_of_attempted"] == 0.80 and S.GATES["A2_min_native_of_extracted"] == 0.60 and S.GATES["B_min_success"] == 0.80
    lo, hi = S.HELD_OUT
    assert DS.split_of(lo) == DS.split_of(hi) == "test"


def test_stage_record_from_a_trace():
    step = lambda phase, z, cmd: {"phase": phase, "eef": [0.0, 0.0, z], "cmd_pos": [0.0, 0.0, cmd], "action_dpos": [0.0, 0.0, 0.004], "pos_err_m": abs(cmd - z), "te_m": 0.001, "rot_err_rad": 0.01, "joint_margins": [0.5, 0.3],     # noqa: E731
                                 "arm_clear_m": 0.04, "cup_clear_m": 0.02, "pads": ["l", "r"], "robot_fixture_contacts": []}
    tr = [step("lift_off", 0.9 + 0.001 * i, 0.9 + 0.004 * i) for i in range(10)] + [step("carry", 0.910, 0.910)]
    st, ratio = S._stages(tr)
    assert set(st) == {"extract", "place"} and st["extract"]["steps"] == 10 and st["extract"]["joint_margin_min_rad"] == 0.3
    assert abs(ratio - 0.25) < 0.03                                      # the hand achieved a quarter of each commanded step
