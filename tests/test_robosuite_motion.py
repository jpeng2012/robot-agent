"""F023: robosuite motion API (two_cube scene). Needs ROBOT_AGENT_ROBOSUITE_PYTHON."""

import os

import pytest

from robot_agent.goals import InRegion, TaskSpec, check_goal
from robot_agent.skills import PickArgs
from robot_agent.world import REGION_HALF

sim = pytest.mark.skipif(not os.environ.get("ROBOT_AGENT_ROBOSUITE_PYTHON"), reason="ROBOT_AGENT_ROBOSUITE_PYTHON not set")
pytestmark = sim

RED, BLUE, TARGET, PARK = (0.054, 0.215), (0.107, -0.025), (-0.086, -0.009), (-0.078, 0.114)  # frozen dev0
TASK = TaskSpec(name="t1", instruction="Put the red cube in the target region.",
                layout={"cube_red": ("cube", *RED), "cube_blue": ("cube", *BLUE), "target": ("target_region", *TARGET),
                        "parking": ("target_region", *PARK)},
                goal=[InRegion(obj="cube_red", region="target", half_x=REGION_HALF, half_y=REGION_HALF)])


@pytest.fixture(scope="module")
def env_():
    from robot_agent.robosuite_env import RobosuiteEnv
    with RobosuiteEnv(scene="two_cube") as e:
        yield e


@pytest.fixture
def env(env_):
    env_.reset(TASK, seed=1000)
    return env_


class Arm:
    def __init__(self, env):
        self.env = env
        self.seq = env.motion("get_robot_state")["seq"]

    def move(self, p, **kw):
        r = self.env.motion("move_ee", position=list(p), seq=kw.pop("seq", self.seq), **kw)
        self.seq = r["seq"]
        return r

    def grip(self, c):
        r = self.env.motion("set_gripper", command=c, seq=self.seq)
        self.seq = r["seq"]
        return r

    def grasp_red(self):
        assert self.move([*RED, 0.12])["ok"] and self.move([*RED, 0.008])["ok"]
        r = self.grip("close")
        assert r["ok"] and r["holding"] == "cube_red"


def place_z(env):
    """eef height that leaves the held red cube 3 mm above the table (the grasp offset is measured, not assumed)."""
    s = env.motion("observe_scene")
    c = s["objects"]["cube_red"]
    return s["table_z"] + s["robot"]["ee_position"][2] - (c["position"][2] - c["half_size"]) + 0.003


def snapshot(env):
    s = env.motion("observe_scene")
    return s["objects"], s["robot"]["ee_position"], s["seq"], s["robot"]["budget"]


@pytest.mark.parametrize("args, code", [
    ({"position": [0.2, 0.1, 0.1]}, "SAFETY_WORKSPACE"),
    ({"position": [0.0, 0.1, 0.1], "yaw": 2.0}, "SAFETY_WORKSPACE"),
    ({"position": [0.0, 0.1, 0.1], "duration": 0.2}, "SAFETY_DURATION"),
    ({"position": [0.1, 0.3, 0.02], "duration": 0.5}, "SAFETY_SPEED"),
    ({"position": [BLUE[0], BLUE[1], 0.0]}, "SAFETY_COLLISION"),                 # hand onto the blue cube
    ({"position": [-0.12, -0.10, -0.004]}, "SAFETY_TABLE"),
    ({"position": [0.0, 0.1, 0.1], "seq": 7}, "SAFETY_STALE"),
    ({"position": [0.0, 0.1, 0.1], "seq": None}, "SAFETY_STALE"),
])
def test_refusals_execute_nothing(env, args, code):
    before = snapshot(env)
    r = env.motion("move_ee", **{"seq": 0, **args})
    assert (r["ok"], r["code"], r["category"], r["executed"], r["steps"]) == (False, code, "safety_refusal", False, 0)
    assert snapshot(env) == before


def test_swept_path_through_a_cube_is_refused_before_moving(env):
    arm = Arm(env)
    assert arm.move([RED[0], RED[1] - 0.10, 0.12])["ok"] and arm.move([RED[0], RED[1] - 0.10, 0.008])["ok"]
    before = snapshot(env)
    r = arm.move([RED[0], RED[1] + 0.10, 0.008])             # endpoint is clear; the path crosses the red cube
    assert r["code"] == "SAFETY_COLLISION" and "sweep sample" in r["detail"] and not r["executed"]
    assert snapshot(env) == before


def test_pick_and_place_through_the_motion_api_meets_the_goal(env):
    arm = Arm(env)
    arm.grasp_red()
    for p in ([*RED, 0.12], [*TARGET, 0.12], [*TARGET, None]):
        r = arm.move([p[0], p[1], place_z(env)] if p[2] is None else p)
        assert r["ok"] and r["holding"] == "cube_red" and r["position_error_m"] < 0.005 and r["max_off_path_m"] <= 0.006
    assert arm.grip("open")["holding"] is None and arm.move([*TARGET, 0.12])["ok"]
    s = env.observe()
    assert check_goal(TASK, s) == [] and abs(s.objects["cube_blue"].pose.x - BLUE[0]) < 1e-3


def test_yaw_is_tracked_and_held(env):
    arm = Arm(env)
    r = arm.move([0.0, 0.1, 0.15], yaw=0.6)
    assert r["ok"] and abs(r["ee_yaw"] - 0.6) < 0.05
    r = arm.move([0.05, 0.1, 0.15])
    assert r["ok"] and abs(r["ee_yaw"] - 0.6) < 0.05


def test_stale_seq_after_motion(env):
    arm = Arm(env)
    old = arm.seq
    assert arm.move([0.0, 0.1, 0.15])["ok"]
    r = arm.move([0.0, 0.1, 0.12], seq=old)
    assert r["code"] == "SAFETY_STALE" and not r["executed"]


def test_release_above_the_table_is_refused(env):
    arm = Arm(env)
    arm.grasp_red()
    assert arm.move([*RED, 0.1])["ok"]
    r = arm.grip("open")
    assert r["code"] == "SAFETY_RELEASE" and r["holding"] == "cube_red" and not r["executed"]


def test_tracking_failure_aborts(env):
    arm = Arm(env)
    env.motion_test_fault({"stall_at": 2})
    r = arm.move([0.0, 0.25, 0.15], duration=3.0)  # 0.27 m: peak 0.17 m/s
    assert (r["code"], r["category"], r["executed"]) == ("SAFETY_ABORT_TRACKING", "safety_abort", True)
    assert r["steps"] < 15 and r["seq"] == 1


def test_unexpected_displacement_aborts(env):
    arm = Arm(env)
    env.motion_test_fault({"perturb_at": 3, "cube": "cube_blue", "dx": -0.02, "dy": 0.0})
    r = arm.move([0.0, 0.1, 0.15], duration=2.0)
    assert r["code"] == "SAFETY_ABORT_DISPLACEMENT" and "cube_blue" in r["detail"] and r["steps"] <= 3 + 2


def test_contact_after_validation_aborts(env):
    """The world changes after the swept check passed: a cube appears under a finger; the contact monitor stops."""
    arm = Arm(env)
    assert arm.move([0.0, 0.25, 0.12])["ok"]
    # move blue under the right finger (local +y, centre ~0.048 from the eef) just before the descent starts
    env.motion_test_fault({"perturb_at": 0, "cube": "cube_blue", "dx": 0.0 - BLUE[0], "dy": 0.25 + 0.048 - BLUE[1]})
    r = arm.move([0.0, 0.25, 0.015], duration=2.0)
    assert (r["category"], r["code"], r["detail"]) == ("safety_abort", "SAFETY_ABORT_CONTACT", "gripper touched cube_blue")
    assert r["final_ee"][2] > 0.015 + 0.01  # stopped well above the commanded depth
    blue = env.motion("observe_scene")["objects"]["cube_blue"]["position"]
    assert abs(blue[1] - 0.298) < 0.005 and abs(blue[2]) < 0.005  # not pushed or tipped


def test_command_budget(env):
    arm = Arm(env)
    for i in range(30):
        r = arm.grip("open")
        assert r["ok"], (i, r)
    r = arm.grip("open")
    assert r["code"] == "SAFETY_BUDGET" and not r["executed"] and r["budget"]["commands_left"] == 0


def test_step_budget(env):
    arm = Arm(env)
    a, b = [-0.05, 0.1, 0.15], [0.05, 0.1, 0.15]
    for i in range(20):
        r = arm.move(b if i % 2 == 0 else a, duration=10.0)
        if not r["ok"]:
            break
    assert r["code"] == "SAFETY_BUDGET" and not r["executed"] and r["budget"]["steps_left"] < 122 and i >= 10


def test_skill_execute_invalidates_motion_seq(env):
    assert env.motion("get_robot_state")["seq"] == 0
    assert env.execute("pick", PickArgs(object_id="cube_red", x=RED[0], y=RED[1])).ok
    st = env.motion("get_robot_state")
    assert st["seq"] == 1 and st["gripper"] == "closed" and st["holding"] == "cube_red"
    assert env.motion("move_ee", position=[0.0, 0.1, 0.15], seq=0)["code"] == "SAFETY_STALE"


def test_unknown_command_and_arguments_are_worker_errors(env):
    with pytest.raises(RuntimeError, match="unknown motion command"):
        env.motion("teleport")
    with pytest.raises(RuntimeError, match="unexpected arguments"):
        env.motion("move_ee", position=[0, 0.1, 0.1], seq=0, speed=9)


def test_motion_api_is_two_cube_only():
    from robot_agent.robosuite_env import RobosuiteEnv
    with RobosuiteEnv(scene="constrained") as e:
        with pytest.raises(RuntimeError, match="two_cube"):
            e.motion("get_robot_state")


def test_lifted_cube_is_a_vertical_displacement_and_the_abort_settles(env):
    arm = Arm(env)
    env.motion_test_fault({"perturb_at": 0, "cube": "cube_blue", "dx": 0.0, "dy": 0.0, "dz": 0.05})
    r = arm.grip("close")
    assert (r["code"], r["category"]) == ("SAFETY_ABORT_DISPLACEMENT", "safety_abort") and r["settled"]
    blue = env.motion("observe_scene")["objects"]["cube_blue"]
    assert blue["speed"] < 0.02 and abs(blue["position"][2]) < 0.005  # fell back and came to rest


def test_skill_before_the_first_motion_call_keeps_the_gripper_closed(env_):
    """Motion state is created after a fixed pick: the gripper must be modelled (and commanded) closed."""
    from robot_agent.robosuite_env import RobosuiteEnv
    with RobosuiteEnv(scene="two_cube") as e:
        e.reset(TASK, seed=1000)
        assert e.execute("pick", PickArgs(object_id="cube_red", x=RED[0], y=RED[1])).ok
        st = e.motion("get_robot_state")
        assert st["gripper"] == "closed" and st["holding"] == "cube_red"
        r = e.motion("move_ee", position=[0.0, 0.1, 0.15], seq=st["seq"])
        assert r["ok"] and r["holding"] == "cube_red"


def test_fixed_skills_are_refused_after_motion_commands(env):
    arm = Arm(env)
    assert arm.move([0.0, 0.1, 0.15])["ok"]
    with pytest.raises(RuntimeError, match="cannot follow motion commands"):
        env.execute("pick", PickArgs(object_id="cube_red", x=RED[0], y=RED[1]))


@pytest.mark.parametrize("fault", [{"stall_at": "2"}, {"perturb_at": 1, "cube": "nope"}, {"perturb_at": 1, "cube": "cube_blue",
                                    "dx": 1e9}, {"stall_at": True}, {"teleport": 1}])
def test_malformed_test_faults_are_rejected(env, fault):
    with pytest.raises(RuntimeError):
        env.motion_test_fault(fault)
