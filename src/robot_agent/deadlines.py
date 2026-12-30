"""Hierarchical wall-clock deadlines for capability acquisition and evaluation.

  operation   one simulator request (a skill, a planner call)          interrupted inside the server process
  episode     one scored episode of a frozen program
  suite       one evaluation suite (regression, selection, reserve)
  acquisition one whole synthesis run

Each level gets the time left at the level above, so a blocked operation cannot make an episode, a suite or a run
overrun by more than one operation timeout. Ends are kept apart: a task failure, a decision limit, a wall-clock
timeout and an infrastructure error are different outcomes and are never merged.

AG010's retrieval runs overran their three-hour limit because the limit was checked only between model turns and no
level below it had a limit (docs/agent_ag010/protocol.json). This module is for experiments after AG010."""
import signal
import time
from dataclasses import dataclass, field

ENDS = ("goal", "program stopped", "decision limit", "step budget", "wall-clock timeout", "infrastructure error", "program error")


class OperationTimeout(BaseException):
    """Raised inside a blocked operation by the interval timer. Not an Exception, so that code which catches broad
    exceptions around a planner does not swallow it silently; callers name it explicitly."""


@dataclass
class Deadline:
    seconds: float
    parent: "Deadline | None" = None
    started: float = field(default_factory=time.monotonic)

    def left(self):
        own = self.seconds - (time.monotonic() - self.started)
        return max(0.0, own if self.parent is None else min(own, self.parent.left()))

    def expired(self):
        return self.left() <= 0.0

    def child(self, seconds):
        return Deadline(float(seconds), self)


def call_with_timeout(fn, seconds):
    """Run fn() in this (main) thread and interrupt it after `seconds` of wall-clock. Returns (result, None), or
    (None, "operation timeout") when it was interrupted. Works for Python-level blocking code (planners, loops)."""
    if seconds <= 0:
        return None, "operation timeout"

    def on_alarm(signum, frame):
        raise OperationTimeout()
    old = signal.signal(signal.SIGALRM, on_alarm)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        return fn(), None
    except OperationTimeout:
        return None, "operation timeout"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)


def classify(record):
    """One of ENDS for an episode record of the deadline-aware runner."""
    e = str(record.get("end", ""))
    return next((k for k in ENDS if e.startswith(k)), "infrastructure error")


def suite_cost(rows):
    """What an evaluation suite cost: episodes run and not run, wall-clock, simulator requests, operation latency."""
    lat = sorted(x for r in rows for x in r.get("operation_s", []))
    return {"episodes": len(rows), "not_run": sum(r.get("end") == "not run: suite deadline" for r in rows), "wall_s": round(sum(r.get("wall_s", 0.0) for r in rows), 1), "simulator_requests": sum(r.get("simulator_requests", 0) for r in rows),
            "operation_timeouts": sum(r.get("operation_timeouts", 0) for r in rows), "ends": {k: sum(classify(r) == k for r in rows if r.get("end") != "not run: suite deadline") for k in ENDS},
            "operation_s_median": lat[len(lat) // 2] if lat else None, "operation_s_max": lat[-1] if lat else None, "episode_s_max": max((r.get("wall_s", 0.0) for r in rows), default=None)}
