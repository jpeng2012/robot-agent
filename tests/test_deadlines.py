"""Hierarchical deadlines (robot_agent.deadlines, ag012_runtime): blocking work is really interrupted."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import ag012_runtime as RT  # noqa: E402
from robot_agent.deadlines import Deadline, call_with_timeout, classify, suite_cost  # noqa: E402

STANDIN = '''
import sys, time
sys.path.insert(0, %r)
import ag012_runtime as RT

class Env:
    """A skill "slow" blocks for a minute inside a broad except, like a planner; "ok" finishes the task."""
    def __init__(self, n): self.steps = 0; self.done = False
    def reset(self, seed=0): self.steps = 0; self.done = False
    def observe(self): return {"objects": {"robot": {"type": "robot", "x": 0.0, "y": 0.0}}, "goal_met": self.done}
    def available_actions(self): return [{"skill": k, "object_types": ["robot"], "params": {"low": [0.0], "high": [1.0]}} for k in ("slow", "ok", "nothing")]
    def verify_goal(self): return self.done
    def execute_action(self, a):
        try:
            if a["skill"] == "slow":
                time.sleep(60)
            self.steps += 1
            self.done = a["skill"] == "ok"
            return {"status": "completed", "steps": 1}
        except BaseException as e:          # as the real adapters do around a skill
            return {"status": "failed", "steps": 0, "reason": f"{type(e).__name__}: {e}"}

RT.serve(sys.argv[1], sys.argv[2], op_timeout_s=float(sys.argv[3]), families={"toy": {"sizes": (1,), "make": Env}})
'''


class Client:
    def __init__(self, tmp_path, op=0.5):
        script = tmp_path / "standin.py"
        script.write_text(STANDIN % str(ROOT))
        self.proc = subprocess.Popen([sys.executable, str(script), str(tmp_path / "server.jsonl"), "0-9", str(op)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.ready, self.calls = json.loads(self.proc.stdout.readline()), 0

    def call(self, cmd, **kw):
        self.calls += 1
        self.proc.stdin.write(json.dumps({"cmd": cmd, **kw}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def close(self):
        self.proc.kill()


class Session:
    def __init__(self, plan):
        self.plan = list(plan)

    def reset(self, obs):
        return None

    def act(self, obs, last):
        return ({"skill": self.plan.pop(0) if self.plan else "nothing", "objects": ["robot"], "params": [0.5]}, None)


check = lambda a, o, acts: None  # noqa: E731


def test_deadlines_nest_and_a_blocked_call_is_interrupted():
    top = Deadline(0.3)
    kid = top.child(100.0)
    assert 0 < kid.left() <= 0.3 and not kid.expired()
    t = time.monotonic()
    assert call_with_timeout(lambda: time.sleep(30), 0.2) == (None, "operation timeout") and time.monotonic() - t < 2
    assert call_with_timeout(lambda: 7, 1.0) == (7, None)
    time.sleep(0.35)
    assert kid.expired() and call_with_timeout(lambda: 7, kid.left()) == (None, "operation timeout")


def test_server_interrupts_a_blocking_skill_and_ends_stay_distinct(tmp_path):
    c = Client(tmp_path, op=0.5)
    try:
        assert c.ready["op_timeout_s"] == 0.5
        t = time.monotonic()
        r = RT.run_episode(c, Session(["slow", "ok"]), check, "toy", 1, 0, Deadline(60), episode_s=30)
        assert r["success"] and r["end"] == "goal" and r["operation_timeouts"] == 1 and r["skills"] == 2 and time.monotonic() - t < 5       # the minute-long skill cost half a second
        r = RT.run_episode(c, Session([]), check, "toy", 1, 1, Deadline(60), episode_s=30)
        assert not r["success"] and r["end"] == "decision limit" and r["decisions"] == 36
        r = RT.run_episode(c, Session(["slow"] * 40), check, "toy", 1, 2, Deadline(60), episode_s=1.2)
        assert r["end"] == "wall-clock timeout" and 1.0 <= r["wall_s"] < 3 and classify(r) == "wall-clock timeout"                   # the episode deadline, not the decision limit
        r = RT.run_episode(c, Session(["ok"]), check, "toy", 1, 99, Deadline(60))
        assert r["end"].startswith("infrastructure error") and classify(r) == "infrastructure error"                                # a seed the server does not serve
    finally:
        c.close()


def test_suite_deadline_lists_episodes_that_did_not_run_and_staging_skips_the_large_stage(tmp_path):
    c = Client(tmp_path, op=0.3)
    try:
        rows = RT.run_suite(c, lambda: Session(["slow"] * 40), check, "toy", [(1, s) for s in range(6)], Deadline(60), suite_s=1.5, episode_s=1.0)
        cost = suite_cost(rows)
        assert len(rows) == 6 and cost["not_run"] >= 3 and cost["ends"]["wall-clock timeout"] >= 1 and cost["wall_s"] < 4 and all(not r["success"] for r in rows)
        st = RT.staged_suite(c, lambda: Session([]), check, "toy", [(1, 0)], [(1, s) for s in range(1, 6)], Deadline(60), suite_s=20)
        assert st["stage"] == "smoke only" and st["full"] is None                                                                  # a program that fails the smoke task is not run on the large stage
        st = RT.staged_suite(c, lambda: Session(["ok"]), check, "toy", [(1, 0)], [(1, s) for s in range(1, 4)], Deadline(60), suite_s=20)
        assert st["stage"] == "smoke and full" and sum(r["success"] for r in st["full"]) == 3
        run = Deadline(0.0)
        assert all(r["end"] == "not run: suite deadline" for r in RT.run_suite(c, lambda: Session(["ok"]), check, "toy", [(1, 0), (1, 1)], run, suite_s=20))  # an expired acquisition deadline stops everything below it
    finally:
        c.close()
