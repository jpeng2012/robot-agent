"""Forward development version of P1b's host-test step (`p1b_pilot.p1b_tests`), for future use. The frozen files, their
hashes and the P1b records are unchanged; no P1b phase can start again (its GO is consumed).

Defect: `tests/test_m10_att3_p1b.py::test_round_job_plans` plans the deferred early round from the LIVE stage directory and
expects no pinned artifact, so it fails for good once `develop` has pinned them. The launch check of the next phase then
fails although nothing is wrong.
Fix: that one test is replaced by a version that gives the planner an empty stage of its own, plus the case the old test
could not cover (a stage WITH pinned artifacts). Every other frozen host test runs unchanged.

  python p1b_host_tests_v2.py"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "p1a"), str(HERE.parent / "p1b")]
import p1b_pilot as PI  # noqa: E402

REPLACED = "tests/test_m10_att3_p1b.py::test_round_job_plans"
FORWARD = "tests/test_m10_att3_p1b_host_v2.py"


def command():
    return [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rs", *PI.P1B_TESTS, FORWARD, "--deselect", REPLACED]


def p1b_tests():
    env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_CODE_MESSAGING_TOKEN", "ANTHROPIC_API_KEY")}
    r = subprocess.run(command(), cwd=PI.ROOT, capture_output=True, text=True, timeout=1800, env={**env, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "."})
    tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    return {"rc": r.returncode, "summary": tail, "ok": r.returncode == 0 and "passed" in tail and "1 deselected" in tail and "failed" not in tail and "skipped" not in tail}


if __name__ == "__main__":
    res = p1b_tests()
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["ok"] else 1)
