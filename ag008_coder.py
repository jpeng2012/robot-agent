#!/usr/bin/env python3
"""AG008: the AG006 synthesis harness pointed at a third task family, `hook` (DynPushPullHook2D: contact dynamics and
tool use). Nothing of the harness logic is new: this module sets the family's task text, development seeds and
validation suite on ag006_coder and starts the three-family server. The assistant's retry baseline
(ag008_retry_program.py) and the probe results are never read here.

  uv run --extra claude python ag008_coder.py synthesize <run_dir> condition=fresh|memory [max_cost_usd=6] experiment=AG008
  uv run python ag008_coder.py validate <program.py> <out.jsonl>
  uv run python ag008_coder.py program <program.py> <out.jsonl> <ranges> sizes=0,1,5 seeds=9500-9599"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag004_agent as G4  # noqa: E402
import ag006_agent as G6  # noqa: E402
import ag006_coder as C6  # noqa: E402

G6.FAMILY["hook"] = {"sizes": (0, 1, 5), "task": lambda n: "bring the target block onto the middle wall" + (f" ({n} other blocks are in the way)" if n else ""),
                     "about": "The room has an upper region and a lower region separated by a middle wall. The target block lies in the upper region, possibly among other loose blocks. An L-shaped hook lies in the room; the robot can hold it and use it to move things. Objects are pushed by contact and keep moving.",
                     "items": lambda o: ["target_block"], "done": lambda x: bool(x.get("on_goal"))}


class Server(G6.Server):
    """Client of ag008_server.py (the same protocol, three families)."""

    def __init__(self, log, ranges):
        import os
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        self.err = open(str(log) + ".stderr", "a")
        self.proc = subprocess.Popen([G4.KINDER_PY, str(ROOT / "ag008_server.py"), "serve", str(log), ranges], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env, cwd=str(ROOT))
        self.ready, self.calls, self.skill_executions = json.loads(self.proc.stdout.readline()), 0, 0


TASK = """\
You are writing a reusable program tool for a robot agent. The robot works in a 2D room with contact physics: loose
objects are pushed by whatever touches them and keep moving until friction stops them. A middle wall separates an
upper region from a lower region. A target block lies in the upper region; in some tasks other loose blocks lie around
it. An L-shaped hook lies in the room. The robot has a circular base, an arm that extends, and a two-finger gripper;
it can take hold of the hook and use it as a tool. The task: bring the target block onto the middle wall (it counts as
soon as the block touches the middle wall).

The robot acts only through four parameterized SKILLS. Each skill runs to its end. Its status is "completed" whether or
not it achieved anything, or "failed" when the skill could not be carried out. The only evidence of what happened is the
next observation.

{skills}

`objects` are object names from the observation. `params` must lie in the declared ranges; values outside are rejected
as invalid. The declared ranges are the skill library's own; not every declared value need be useful.

Deliverable: Python source defining

    class SkillApproach:
        def reset(self, task): ...                  # called once per episode with the first observation
        def act(self, observation, last_result):    # called before every skill
            return {"skill": name, "objects": [...], "params": [...]}        # or {"stop": True, "reason": "..."}

`last_result` is None at first, then {"status", "steps", "action"} of your previous skill ("status" is "completed",
"failed", "step_limit" or "invalid"). The program must work for scenes it has never seen: 0, 1 or 5 other blocks, other
layouts. It is scored with NO simulator access: it sees observations and results only, and every action it returns is
checked against the skill signatures and executed by the system. It may import only: {imports}. An episode ends when
the block is on the middle wall, after 3000 simulator steps, or after 12 x (other blocks + 2) decisions.

An observation is a dict:
  objects    {name: {feature: value}}    "robot": x, y, theta, base_radius, arm_joint, arm_length, finger_gap, ...;
             "hook": x, y, theta, width, length_side1, length_side2, held, vx, vy, omega;
             "target_block": x, y, theta, width, height, vx, vy, omega, on_goal;  "obstructionN": the same features as a block
  goal_met, steps_used, steps_left, done
{access}"""
SKILL_NOTES = {"grasp_hook": "go to the hook and take hold of it; params: (arm extension)", "prehook": "with the hook held, bring the hook to the target block; params: (hook angle, offset in x, offset in y)",
               "hookdown": "with the hook held, move straight down; params: (one unused number)", "move": "move the robot; params: (x, y, heading, arm extension, finger gap, each as a share of its range)"}

C6.FAMILY, C6.DEV_RANGE, C6.DEV_SIZES = "hook", "9000-9099", (0, 1, 5)
C6.VALIDATION = [(0, s) for s in range(9070, 9080)] + [(1, s) for s in range(9070, 9090)] + [(5, s) for s in range(9070, 9090)]          # 50 episodes, fixed
C6.MIN_VALIDATION_SHARE = 0.3
C6.TASK, C6.SKILL_NOTES = TASK, SKILL_NOTES
C6.ACCESS = C6.ACCESS.replace('"clutter3_6000"', '"hook5_9000"').replace("clutterN = N blocks", "hookN = N other blocks").replace("a skill takes about 0.05 to 1 s; a whole seven-block episode can take a minute", "a skill takes about 0.1 to 1 s")
C6.G6.Server = Server
_system = C6.Synthesis.system


def system(self):
    if self.raw.call("available_actions").get("actions") is None:        # ag006_coder opens a three-block task here; this family has none
        self.raw.call("reset", family="hook", size=1, seed=G6.parse_seeds(C6.DEV_RANGE)[0])
    return _system(self)


C6.Synthesis.system = system
_register = G6.register


def register(reg_dir, code, family, description, *a, **k):
    return _register(reg_dir, code, family, "proposes the next skill for bringing the target block onto the middle wall with the hook, one decision at a time, from the current scene (written by a coding agent on request)", *a, **k)


G6.register = register

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "program":
        a = [x for x in sys.argv[2:] if "=" not in x]
        kw = dict(x.split("=", 1) for x in sys.argv[2:] if "=" in x)
        G6.Server = Server
        G6.evaluate_program(a[0], a[1], a[2], family="hook", **kw)
    else:
        import runpy
        sys.argv[0] = str(ROOT / "ag006_coder.py")
        ns = {k: v for k, v in vars(C6).items() if not k.startswith("__")}
        exec(compile(Path(C6.__file__).read_text().split('if __name__ == "__main__":')[1].replace("\n    ", "\n"), "ag006_coder_main", "exec"), ns)        # ag006_coder's own command line, with this family's settings
