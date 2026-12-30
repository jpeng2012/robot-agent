"""The launch-classification falsification cases of the two attempt-3 audits (Codex and Neon, commit 40de819), as launch folders
(tests/m10_ts3_fixtures.py). Each case: the folder, what the corrected launcher/adapter would report (new), what the original
40de819 code saw (old: its launcher always returned 0 and its classify took rc and cleanup), and the corrected expectation.
Run by tests/test_m10_ts3_remediation.py (corrected code) and docs/.../s3/remediation/falsify.py (both versions)."""
import json
from pathlib import Path

import m10_ts3_fixtures as F

OK = F.DONE
SF = ["success", "failure"]
FATAL_BARE = 'Traceback (most recent call last):\n  File "/x/lerobot_eval.py", line 9, in main\n    run()\nMemoryError\n'


def _ins_all(ins, plan):
    return {p["env_seed"]: ins[p["env_seed"]] for p in plan}


def _guard_only(run, i):
    F.jl(Path(run) / "record/events.jsonl", [{"kind": "guard", "episode": i, "ok": True, "why": []}])


def _sigterm_mid_call(run, plan, ins):
    """Neon D1: SIGTERM kills the client while episode 2 runs a program call; Python's finally never runs (no summary, no exit event)."""
    F.start(run)
    for i in range(2):
        F.episode(run, i, plan[i], ins[plan[i]["env_seed"]], SF[i % 2])
    F.episode(run, 2, plan[2], ins[plan[2]["env_seed"]], "interrupted", 250, summary=False, calls=[{"start_step": 200, "end": "open"}])
    (Path(run) / "eval.log").write_text("Running rollout 250/1200\n")


def _malformed_tail(run, plan, ins):
    F.launch(run, plan, ins, (SF * 5)[:9] + ["success"])
    p = Path(run) / "record/episodes.jsonl"
    lines = p.read_text().splitlines(keepends=True)
    p.write_text("".join(lines[:-1]) + lines[-1][:40])             # the last summary cut mid-write


def _missing_last_summary(run, plan, ins):
    """Codex: a cleanly shortened episode index; the omitted final episode has reset, step and server evidence."""
    F.launch(run, plan, ins, (SF * 5)[:9] + ["success"], rc=1, log=F.TB)
    p = Path(run) / "record/episodes.jsonl"
    p.write_text("".join(p.read_text().splitlines(keepends=True)[:-1]))


def _official_then_reset_timeout(run, plan, ins):
    """Codex positive control: the client recorded success, then the next reset request failed in the transport."""
    F.start(run)
    F.episode(run, 0, plan[0], ins[plan[0]["env_seed"]], "success", 23)
    _guard_only(run, 1)
    F.finish(run, 1, F.TB)


def build(case, run, plan, ins):
    run = Path(run)
    b = case["build"]
    if callable(b):
        b(run, plan, ins)
    else:
        F.launch(run, plan, ins, b["ends"], rc=b.get("rc"), log=b.get("log"), exit_event=b.get("exit_event", True), per=b.get("per"))
    for k, v in case.get("marker", {}).items():
        (run / "markers.txt").write_text(f"1 eval_exit={v}\n")


TEN = (SF * 5)
CASES = [
    # ---------------------------------------------------------------- positive controls
    {"name": "control: all official (successes and budget failures, a success inside a program call)", "source": "both (positive control)",
     "build": {"ends": TEN, "per": {2: {"calls": [{"kind": "partial", "start_step": 100, "end_step": 120, "end": "episode_end", "steps": 20}]}}},
     "new": {"rc": 0, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK}, "expect": "complete"},
    {"name": "control: verified transport interruption mid-launch", "source": "both (positive control)",
     "build": {"ends": ["success", "failure", "interrupted"] + [None] * 7}, "new": {"rc": 1, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK},
     "expect": "engineering", "rerun_from": 2, "retry_index": 2},
    {"name": "control: client recorded success, the next reset failed in the transport", "source": "Codex (positive control)",
     "build": _official_then_reset_timeout, "new": {"rc": 1, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK}, "expect": "engineering", "rerun_from": 1, "retry_index": None},
    # ---------------------------------------------------------------- official outcomes without consistent terminal evidence
    {"name": "short truncated record (23 steps)", "source": "Codex critical; Neon D4 A3b",
     "build": {"ends": TEN[:9] + ["interrupted"], "rc": 0, "log": "", "per": {9: {"patch": {"closed_by": "truncated"}}}}, "new": {"rc": 0, "cleanup": OK},
     "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "ambiguous"},
    {"name": "terminated record without success", "source": "Codex critical; Neon D4 A3a",
     "build": {"ends": TEN, "per": {8: {"patch": {"success_signal_seen": False}}}}, "new": {"rc": 0, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK},
     "expect": "stop", "why": "ambiguous"},
    {"name": "missing privileged record", "source": "Neon D4 A3c", "build": {"ends": TEN, "per": {3: {"priv": "none"}}},
     "new": {"rc": 0, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "privileged record missing"},
    {"name": "header-only privileged record", "source": "Neon D4 A3d", "build": {"ends": TEN, "per": {3: {"priv": "header_only"}}},
     "new": {"rc": 0, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "privileged rows"},
    {"name": "missing terminal client step (rows end before N)", "source": "Codex critical; Neon D4",
     "build": {"ends": TEN, "per": {4: {"client_rows": lambda r: r[:-1]}}}, "new": {"rc": 0, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK},
     "expect": "stop", "why": "client step rows"},
    {"name": "truncated record whose server rows stop short of 1,200", "source": "Codex critical",
     "build": {"ends": TEN, "per": {5: {"server_extra": -600}}}, "new": {"rc": 0, "cleanup": OK},
     "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "ambiguous"},
    {"name": "malformed JSON tail in the episode summaries", "source": "Codex; Neon (fail-closed control)", "build": _malformed_tail,
     "new": {"rc": 0, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "malformed"},
    # ---------------------------------------------------------------- recovery eligibility
    {"name": "SIGTERM during an active program call (no summary, no exit event)", "source": "Neon D1 (blocker); Codex",
     "build": _sigterm_mid_call, "new": {"rc": "timeout", "cleanup": OK}, "old": {"rc": "timeout", "cleanup": OK}, "expect": "stop", "why": "no episode summary"},
    {"name": "server-side success, then the client's reply was lost", "source": "Neon D2a (blocker); Codex critical",
     "build": {"ends": ["interrupted"] + [None] * 9, "per": {0: {"n": 316, "server_extra": 1, "server_success_at": 317}}},
     "new": {"rc": 1, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "success or termination evidence"},
    {"name": "server-side step 1,200, then the client's reply was lost", "source": "Neon D2b (blocker); Codex critical",
     "build": {"ends": ["interrupted"] + [None] * 9, "per": {0: {"n": 1199, "server_extra": 1}}}, "new": {"rc": 1, "cleanup": OK},
     "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "budget was reached"},
    {"name": "missing summary despite reset, step and server evidence (shortened episode index)", "source": "Codex critical",
     "build": _missing_last_summary, "new": {"rc": 1, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "no episode summary"},
    {"name": "earlier handled TimeoutError, then a bare fatal MemoryError", "source": "Neon D3",
     "build": {"ends": ["interrupted"] + [None] * 9, "log": F.TB + FATAL_BARE}, "new": {"rc": 1, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK},
     "expect": "stop", "why": "no verified infrastructure failure"},
    {"name": "ValueError traceback followed by an unrelated 'TimeoutError:' line", "source": "Codex high",
     "build": {"ends": ["interrupted"] + [None] * 9, "log": "Traceback (most recent call last):\n  File \"recorder.py\", line 1\nValueError: broken recorder\n\nTimeoutError: unrelated text\n"},
     "new": {"rc": 1, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "no verified infrastructure failure"},
    {"name": "TimeoutError raised outside the environment-server transport", "source": "Codex high (association)",
     "build": {"ends": ["interrupted"] + [None] * 9, "log": "Traceback (most recent call last):\n  File \"/x/policy.py\", line 3, in act\nTimeoutError: lock\n"},
     "new": {"rc": 1, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "no verified infrastructure failure"},
    {"name": "generic watchdog timeout between episodes (no recorder evidence)", "source": "Codex high; Neon D1",
     "build": {"ends": ["success", "failure"] + [None] * 8, "rc": "timeout", "log": "Running rollout\n", "exit_event": False},
     "new": {"rc": "timeout", "cleanup": OK}, "old": {"rc": "timeout", "cleanup": OK}, "expect": "stop", "why": "watchdog timeout"},
    {"name": "program call running at the evaluator exit", "source": "both (control: the original also stopped)",
     "build": {"ends": ["interrupted"] + [None] * 9, "per": {0: {"n": 230, "calls": [{"kind": "partial", "start_step": 200, "end_step": 230, "end": "episode_end", "steps": 30}]}}},
     "new": {"rc": 1, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "program call was running"},
    {"name": "recorder guard refusal", "source": "both (control)", "build": {"ends": ["success"] + ["interrupted"] + [None] * 8, "per": {1: {"guard_ok": False}}},
     "new": {"rc": 1, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "guard refused"},
    # ---------------------------------------------------------------- launcher status and lifecycle
    {"name": "hidden evaluator failure after complete summaries (status 1, traceback)", "source": "Codex high; Neon D5",
     "build": {"ends": TEN, "rc": 1, "log": F.TB}, "new": {"rc": 1, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "every episode official"},
    {"name": "launcher status differs from its eval_exit marker", "source": "Neon D5", "build": {"ends": TEN}, "marker": {"eval_exit": 1},
     "new": {"rc": 0, "cleanup": OK}, "old": {"rc": 0, "cleanup": OK}, "expect": "stop", "why": "marker"},
    {"name": "harness client still running after the launch", "source": "Neon D5; Codex medium", "build": {"ends": TEN},
     "new": {"rc": 0, "cleanup": {"container_removed": True, "clients_left": [4242]}}, "old": {"rc": 0, "cleanup": {"container_removed": True, "clients_left": [4242]}},
     "expect": "stop", "why": "cleanup failure"},
]


def result_json(c):
    return json.loads(json.dumps({k: c.get(k) for k in ("state", "why", "retry_seed", "official")}, default=str))
