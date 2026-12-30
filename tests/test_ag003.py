"""AG003: the KinDER skill-level adapter smoke test. KinDER lives in an isolated environment outside this project, so
the adapter runs in a subprocess under that interpreter; the test is skipped where the environment does not exist."""
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PY = Path("/home/user/workspace/robot_policy/external/ag003/.venv/bin/python")
CODE = """
import json, sys, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, %r)
import ag003_adapter as A
env = A.KinderSkillEnv("kinder/StickButton2D-b1-v0")
o1, o2 = env.reset(seed=4), env.reset(seed=4)
bad = env.execute_action({"skill": "pick_stick", "objects": ["robot", "button0"], "params": [0.5, 0.5]})
out_of_range = env.execute_action({"skill": "pick_stick", "objects": ["robot", "stick"], "params": [2.0, 0.5]})
steps_before = env.steps
r = env.execute_action({"skill": "pick_stick", "objects": ["robot", "stick"], "params": [0.75, 0.2]})
print("RESULT " + json.dumps({"same": o1 == o2, "objects": sorted(o1["objects"]), "skills": [a["skill"] for a in env.available_actions()], "check": env.check_action({}), "bad": bad["status"], "bad_steps": bad["steps"],
      "range": out_of_range["status"], "steps_before": steps_before, "status": r["status"], "steps": r["steps"], "bounded": r["steps"] <= A.MAX_SKILL_STEPS, "moved": r["observation"]["objects"]["robot"] != o1["objects"]["robot"]}))
""" % str(ROOT)


@pytest.mark.skipif(not PY.exists(), reason="the isolated KinDER environment is not installed")
def test_the_skill_adapter_is_deterministic_validates_actions_and_invents_no_feasibility_check():
    p = subprocess.run([str(PY), "-c", CODE], capture_output=True, text=True, timeout=300)
    line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT ")), None)
    assert line, p.stderr[-800:]
    r = json.loads(line[7:])
    assert r["same"] and r["objects"] == ["button0", "robot", "stick"] and r["skills"] == ["robot_press_button", "pick_stick", "stick_press_button", "place_stick"]
    assert r["check"]["available"] is False                                   # KinDER has no feasibility check; the adapter does not make one up
    assert r["bad"] == "invalid" and r["range"] == "invalid" and r["bad_steps"] == 0 and r["steps_before"] == 0      # nothing executed for a malformed action
    assert r["status"] == "completed" and 0 < r["steps"] and r["bounded"] and r["moved"]


def test_ag003_imports_nothing_of_v2_or_the_agent():
    for f in ("ag003_probe.py", "ag003_adapter.py"):
        src = (ROOT / f).read_text()
        assert "robot_agent" not in src and "import v2_" not in src and "ag001_" not in src and "ag002_" not in src and "arl000" not in src
