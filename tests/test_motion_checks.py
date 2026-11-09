"""F023: pre-motion safety checks (pure; the same module the robosuite worker loads)."""

import math

import pytest

from robot_agent import motion_checks as mc

TABLE = -0.0211
H = 0.021
CUBE = {"position": [0.05, 0.20, 0.0], "half_size": H, "yaw": 0.0}
OTHER = {"position": [-0.05, 0.05, 0.0], "half_size": H, "yaw": 0.0}
CUBES = {"red": CUBE, "blue": OTHER}
ABOVE = [0.05, 0.20, 0.12]
HELD = {"rel": [0.0, 0.0, -0.006], "rel_yaw": 0.0, "half_size": H}


def sweep(p0, p1, gripper="open", yaw0=0.0, yaw1=0.0, cubes=CUBES, held_id=None, held=None):
    return mc.check_sweep(p0, yaw0, p1, yaw1, gripper, cubes, held_id, held, TABLE)


def code(r):
    return None if r is None else r["code"]


@pytest.mark.parametrize("pos, yaw, expect", [
    ([0.0, 0.1, 0.1], None, None),
    ([0.16, 0.1, 0.1], None, "SAFETY_WORKSPACE"),
    ([0.0, -0.13, 0.1], None, "SAFETY_WORKSPACE"),
    ([0.0, 0.37, 0.1], None, "SAFETY_WORKSPACE"),
    ([0.0, 0.1, 0.26], None, "SAFETY_WORKSPACE"),
    ([0.0, 0.1, -0.006], None, "SAFETY_WORKSPACE"),
    ([0.0, 0.1, 0.1], 1.6, "SAFETY_WORKSPACE"),
    ([0.0, 0.1], None, "SAFETY_ARGS"),
    ([0.0, float("nan"), 0.1], None, "SAFETY_ARGS"),
    ([0.0, True, 0.1], None, "SAFETY_ARGS"),
    ("0,0,0", None, "SAFETY_ARGS"),
    ([0.0, 0.1, 0.1], float("inf"), "SAFETY_ARGS"),
])
def test_target_bounds_and_arguments(pos, yaw, expect):
    assert code(mc.check_target(pos, yaw)) == expect


@pytest.mark.parametrize("dist, dyaw, dur, expect", [
    (0.10, 0.0, 1.0, None),
    (0.10, 0.0, 0.4, "SAFETY_DURATION"),
    (0.10, 0.0, 10.5, "SAFETY_DURATION"),
    (0.30, 0.0, 1.0, "SAFETY_SPEED"),            # peak 0.5625 m/s
    (0.0, 1.0, 1.0, "SAFETY_SPEED"),             # peak 1.875 rad/s
    (0.10, 0.0, float("nan"), "SAFETY_ARGS"),
    (0.10, 0.0, "1", "SAFETY_ARGS"),
])
def test_timing_limits(dist, dyaw, dur, expect):
    assert code(mc.check_timing(dist, dyaw, dur)) == expect


@pytest.mark.parametrize("dist, dyaw", [(0.0, 0.0), (0.01, 0.0), (0.35, 0.0), (0.6, 0.0), (0.1, 1.5), (0.6, 3.1)])
def test_default_duration_always_satisfies_the_limits(dist, dyaw):
    d = mc.default_duration(dist, dyaw)
    assert mc.check_timing(dist, dyaw, d) is None


def test_open_descent_onto_aligned_cube_is_allowed():
    assert sweep(ABOVE, [0.05, 0.20, 0.008]) is None


def test_descent_too_low_brings_the_hand_onto_the_cube():
    r = sweep(ABOVE, [0.05, 0.20, 0.006])  # hand bottom 0.0266 < cube top 0.021 + margin 0.006
    assert code(r) == "SAFETY_COLLISION" and "hand" in r["detail"]


def test_off_centre_descent_hits_a_finger():
    r = sweep([0.05, 0.21, 0.12], [0.05, 0.21, 0.008])  # 1 cm along the opening axis
    assert code(r) == "SAFETY_COLLISION" and "finger" in r["detail"]


def test_misaligned_yaw_hits_a_finger():
    assert code(sweep(ABOVE, [0.05, 0.20, 0.008], yaw0=0.5, yaw1=0.5)) == "SAFETY_COLLISION"
    rotated = {"red": {**CUBE, "yaw": 0.5}, "blue": OTHER}
    assert sweep(ABOVE, [0.05, 0.20, 0.008], yaw0=0.5, yaw1=0.5, cubes=rotated) is None


def test_closed_gripper_descent_onto_cube_is_refused():
    assert code(sweep(ABOVE, [0.05, 0.20, 0.008], gripper="closed")) == "SAFETY_COLLISION"


def test_low_sweep_across_a_cube_is_refused_but_the_endpoints_are_clear():
    p0, p1 = [0.05, 0.08, 0.008], [0.05, 0.32, 0.008]  # both ends far from the cube, path through it
    assert code(sweep(p0, p0)) is None and code(sweep(p1, p1)) is None
    r = sweep(p0, p1)
    assert code(r) == "SAFETY_COLLISION" and "sweep sample" in r["detail"]


def test_yaw_only_rotation_is_swept():
    at = [0.05, 0.20, 0.008]
    assert code(sweep(at, at, yaw0=0.0, yaw1=0.8)) == "SAFETY_COLLISION"


def test_finger_below_table_is_refused():
    r = sweep([-0.1, -0.1, 0.05], [-0.1, -0.1, -0.005], cubes={})
    assert code(r) == "SAFETY_TABLE"


def test_held_cube_is_swept_against_other_cubes_and_the_table():
    held_cubes = {"red": {"position": [0.0, 0.0, 0.1], "half_size": H}, "blue": OTHER}
    # at z=0.043 over blue the fingers clear it (bottom 0.029 > top 0.021 + margin) but the held cube (bottom 0.016) does not
    r = sweep([-0.05, -0.05, 0.043], [-0.05, 0.15, 0.043], gripper="holding", cubes=held_cubes, held_id="red", held=HELD)
    assert code(r) == "SAFETY_COLLISION" and r["detail"].startswith("held cube")
    assert sweep([-0.05, -0.05, 0.043], [-0.05, 0.15, 0.043], gripper="open", cubes={"blue": OTHER}) is None
    assert sweep([-0.05, -0.05, 0.06], [-0.05, 0.15, 0.06], "holding", cubes=held_cubes, held_id="red", held=HELD) is None
    # placing: the held cube may touch the table, not sink into it
    assert sweep([0.1, 0.3, 0.1], [0.1, 0.3, 0.008], "holding", cubes=held_cubes, held_id="red", held=HELD) is None
    r = sweep([0.1, 0.3, 0.1], [0.1, 0.3, 0.0], "holding", cubes=held_cubes, held_id="red", held=HELD)
    assert code(r) == "SAFETY_TABLE" and "held" in r["detail"]


def test_escape_rule_allows_only_a_vertical_rise_from_an_overlapping_pose():
    stuck = [0.05, 0.21, 0.008]  # 1 cm off centre: the left finger is inside the clearance margin
    assert code(sweep(stuck, [0.05, 0.21, 0.12])) is None
    assert code(sweep(stuck, [0.10, 0.21, 0.12])) == "SAFETY_COLLISION"
    assert code(sweep(stuck, [0.05, 0.21, 0.003])) == "SAFETY_COLLISION"


def test_sweep_samples_are_dense():
    poses = mc.sweep([0, 0, 0], 0.0, [0.1, 0, 0], 0.3)
    steps = [math.dist(a[0], b[0]) for a, b in zip(poses, poses[1:])]
    assert max(steps) <= mc.SWEEP_STEP + 1e-12 and poses[-1][0] == [0.1, 0, 0] and abs(poses[-1][1] - 0.3) < 1e-12
    assert max(abs(a[1] - b[1]) for a, b in zip(poses, poses[1:])) <= mc.SWEEP_YAW_STEP + 1e-12


def test_release_only_near_the_table():
    assert mc.check_release(None, [0, 0, 0.2], 0.0, TABLE) is None
    assert mc.check_release(HELD, [0, 0, 0.008], 0.0, TABLE) is None
    assert code(mc.check_release(HELD, [0, 0, 0.05], 0.0, TABLE)) == "SAFETY_RELEASE"


def test_overlap_primitive():
    a = mc.Box(0, 0, 0.01, 0.01, 0, 0, 0.01)
    assert mc.overlaps(a, mc.Box(0.019, 0, 0.01, 0.01, 0, 0, 0.01))
    assert not mc.overlaps(a, mc.Box(0.021, 0, 0.01, 0.01, 0, 0, 0.01))
    assert mc.overlaps(a, mc.Box(0.021, 0, 0.01, 0.01, 0, 0, 0.01), margin=0.002)
    assert not mc.overlaps(a, mc.Box(0, 0, 0.01, 0.01, 0, 0.011, 0.02))
    assert mc.overlaps(a, mc.Box(0.0235, 0, 0.01, 0.01, math.pi / 4, 0, 0.01))     # rotated corner reaches in
    assert not mc.overlaps(a, mc.Box(0.0245, 0, 0.01, 0.01, math.pi / 4, 0, 0.01))
