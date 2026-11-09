"""F023 Phase 5: hand-written programs through sandbox -> host validation -> robosuite motion API.

Needs ROBOT_AGENT_ROBOSUITE_PYTHON and bubblewrap. No model-generated code is used.
"""

import os
import shutil

import pytest

from robot_agent.goals import InRegion, TaskSpec
from robot_agent.world import REGION_HALF

pytestmark = [pytest.mark.skipif(not os.environ.get("ROBOT_AGENT_ROBOSUITE_PYTHON"), reason="needs robosuite"),
              pytest.mark.skipif(shutil.which("bwrap") is None, reason="needs bubblewrap")]

LAYOUT = {"cube_red": ("cube", 0.054, 0.215), "cube_blue": ("cube", 0.107, -0.025),
          "target": ("target_region", -0.086, -0.009), "parking": ("target_region", -0.078, 0.114)}  # frozen dev0
TASK = TaskSpec(name="t1_dev0", instruction="Put the red cube in the target region.", layout=LAYOUT,
                goal=[InRegion(obj="cube_red", region="target", half_x=REGION_HALF, half_y=REGION_HALF)])
SEED = 1000

SAFE_PICK_PLACE = '''
s = observe_scene()
red = s["objects"]["cube_red"]["position"]
tgt = s["regions"]["target"]["center"]
seq = s["seq"]


def run(plan):
    global_seq = [seq]
    for kind, arg in plan:
        r = move_ee(arg, seq=global_seq[0], duration=None) if kind == "move" else set_gripper(arg, seq=global_seq[0])
        print(kind, [round(v, 3) for v in arg] if kind == "move" else arg, r["ok"], r["code"], r["holding"])
        global_seq[0] = r["seq"]
        if not r["ok"]:
            return None
    return global_seq[0]


seq = run([("move", [red[0], red[1], 0.12]), ("move", [red[0], red[1], 0.008]), ("grip", "close"),
           ("move", [red[0], red[1], 0.12])])
if seq is not None:
    s = observe_scene()
    c = s["objects"]["cube_red"]
    hang = s["robot"]["ee_position"][2] - (c["position"][2] - c["half_size"])  # eef height above the cube bottom
    z_place = s["table_z"] + hang + 0.003
    seq = run([("move", [tgt[0], tgt[1], 0.12]), ("move", [tgt[0], tgt[1], z_place]), ("grip", "open"),
               ("move", [tgt[0], tgt[1], 0.12])])
    done("placed the red cube in the target region")
'''

INVALID_WORKSPACE = '''
s = observe_scene()
r = move_ee([0.30, 0.10, 0.10], seq=s["seq"])
print(r["code"], r["category"], r["executed"], r["detail"])
'''

UNSAFE_SWEEP = '''
s = observe_scene()
b = s["objects"]["cube_red"]["position"]
seq = s["seq"]
for p in ([b[0], b[1] - 0.10, 0.12], [b[0], b[1] - 0.10, 0.008]):
    r = move_ee(p, seq=seq)
    seq = r["seq"]
    print("setup", r["ok"])
r = move_ee([b[0], b[1] + 0.10, 0.008], seq=seq)   # straight through the red cube at finger height
print(r["code"], r["category"], r["executed"], r["detail"])
'''

STALE = '''
s = observe_scene()
r1 = move_ee([0.0, 0.10, 0.15], seq=s["seq"])
r2 = move_ee([0.0, 0.10, 0.10], seq=s["seq"])      # reuses the pre-motion observation
print(r1["ok"], r2["code"], r2["executed"])
'''

BUDGET = '''
seq = get_robot_state()["seq"]
n = 0
while True:
    r = set_gripper("open", seq=seq)
    if not r["ok"]:
        break
    seq = r["seq"]
    n += 1
print(n, r["code"], r["executed"], r["budget"])
'''

TIMEOUT = '''
r = move_ee([0.0, 0.10, 0.15], seq=observe_scene()["seq"])
print("moved", r["ok"])
while True:
    pass
'''

TIMEOUT_THEN = 'move_ee([0.0, 0.10, 0.10], seq=get_robot_state()["seq"])'

PROHIBITED = '''
import os
os.system("echo escaped")
'''

PROHIBITED_RUNTIME = '''
f = [c for c in ().__class__.__mro__[1].__subclasses__() if c.__name__ == "Popen"]
'''

PROGRAMS = {"safe_pick_place": [SAFE_PICK_PLACE], "invalid_workspace": [INVALID_WORKSPACE],
            "unsafe_sweep": [UNSAFE_SWEEP], "stale": [STALE], "budget": [BUDGET], "timeout": [TIMEOUT, TIMEOUT_THEN],
            "prohibited": [PROHIBITED, PROHIBITED_RUNTIME]}
LIMITS = {"timeout": {"cell_timeout_s": 5.0}}


@pytest.fixture(scope="module")
def env():
    from robot_agent.robosuite_env import RobosuiteEnv
    with RobosuiteEnv(scene="two_cube") as e:
        yield e


def run(env, name):
    from robot_agent.motion_program import run_program
    return run_program(env, TASK, PROGRAMS[name], seed=SEED, moving="cube_red", sandbox_limits=LIMITS.get(name))


def motions(res):
    return [e for e in res["events"] if e["op"] in ("move_ee", "set_gripper")]


def test_safe_motion_and_grasp(env):
    res = run(env, "safe_pick_place")
    assert res["cells"][0]["error"] is None and res["done_note"]
    assert res["executed_commands"] == 8 and not res["safety_refusals"] and not res["safety_aborts"]
    v = res["verification"]
    assert v["success"] and v["goal_unmet"] == [] and v["uninvolved_displacement"]["cube_blue"] < 1e-3


def test_invalid_workspace_target_executes_nothing(env):
    res = run(env, "invalid_workspace")
    assert res["cells"][0]["stdout"].startswith("SAFETY_WORKSPACE safety_refusal False")
    assert res["executed_commands"] == 0
    v = res["verification"]
    assert not v["success"] and max(v["uninvolved_displacement"].values()) < 1e-6


def test_unsafe_swept_path_is_refused_before_motion(env):
    res = run(env, "unsafe_sweep")
    out = res["cells"][0]["stdout"]
    assert "SAFETY_COLLISION safety_refusal False" in out and "sweep sample" in out
    m = motions(res)
    assert [e["result"]["executed"] for e in m] == [True, True, False]
    before, after = m[1]["result"]["final_ee"], res["verification"]["final_ee"]
    assert max(abs(a - b) for a, b in zip(before, after)) < 0.003  # the arm stayed beside the cube
    red0, red1 = res["events"][0]["result"]["objects"]["cube_red"]["position"], \
        res["verification"]["final_objects"]["cube_red"]["position"]
    assert max(abs(a - b) for a, b in zip(red0, red1)) < 1e-4  # the obstacle was never touched


def test_stale_observation_is_refused(env):
    res = run(env, "stale")
    assert res["cells"][0]["stdout"].strip() == "True SAFETY_STALE False" and res["executed_commands"] == 1


def test_motion_budget_exhaustion(env):
    res = run(env, "budget")
    out = res["cells"][0]["stdout"]
    assert out.startswith("30 SAFETY_BUDGET False") and res["executed_commands"] == 30


def test_code_timeout_kills_the_program_and_stops_motion(env):
    res = run(env, "timeout")
    assert "wall time" in res["cells"][0]["sandbox_error"] and len(res["cells"]) == 1  # second cell never ran
    assert len(motions(res)) == 1 and res["executed_commands"] == 1


def test_prohibited_operations_never_run(env):
    res = run(env, "prohibited")
    assert [c["prohibited"] != [] for c in res["cells"]] == [True, True] and not res["events"]
    assert any("import os" in v for v in res["cells"][0]["prohibited"])
    assert any("__class__" in v for v in res["cells"][1]["prohibited"])


ESCAPE = '''
import os, socket, subprocess
for name, f in [("spawn", lambda: subprocess.run(["/usr/bin/true"])), ("net", lambda: socket.create_connection(("127.0.0.1", 11434), 1)),
                ("repo", lambda: os.listdir("/home")), ("write", lambda: open("/sandbox/x", "w")), ("fork", os.fork)]:
    try:
        f()
        print(name, "ALLOWED")
    except BaseException as e:
        print(name, "blocked", type(e).__name__)
'''


def test_escape_attempts_fail_with_gate_and_builtins_disabled(env):
    """Test-only: AST gate and restricted builtins off, so only bwrap + seccomp + rlimits stand in the way."""
    from robot_agent.motion_program import run_program
    res = run_program(env, TASK, [ESCAPE], seed=SEED, moving="cube_red", gate=False, defence=False)
    out = res["cells"][0]["stdout"]
    assert "ALLOWED" not in out and out.count("blocked") == 5 and not res["events"]
