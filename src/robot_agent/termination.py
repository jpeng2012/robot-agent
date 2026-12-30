"""AG004: when an agent's request to give up is accepted (harness side).

AG002 gave the agent a `stop_task` tool and the agent used it after a single failed tool call in episodes that were
still solvable. This gate keeps the tool and asks for evidence. Four ways an episode ends, kept distinct:

  goal_verified      the backend's own goal check holds                      (never decided here)
  safety_stop        the backend ended the episode, e.g. a safety monitor    (never decided here, never overridden here)
  agent_stop         the agent asked to stop and the evidence supports it, or it insisted (labelled as such)
  limit              a turn, step or move budget ran out

Evidence that a task cannot be completed, any one of:
  - a registered program answered that nothing is left to try;
  - the same action target was refused REFUSALS times in a row;
  - TOOL_FAILURES consecutive invocations of the same tool failed, with no success of it in between;
  - NO_PROGRESS consecutive executions changed nothing toward the goal;
  - the backend reports its budget exhausted.
One failed tool call is not evidence. A request without evidence is rejected with what is missing; the agent can
retry, act differently, or ask again. After INSIST rejected requests the stop is accepted and recorded as unsupported:
the agent is never forced to loop."""

REFUSALS, TOOL_FAILURES, NO_PROGRESS, INSIST = 3, 3, 8, 3


class StopGate:
    def __init__(self):
        self.refused, self.tool_failures = {}, {}
        self.no_progress = self.rejected = 0
        self.program_stop = self.budget_exhausted = False

    # ---- what the harness reports
    def tool_result(self, tool: str, ok: bool):
        self.tool_failures[tool] = 0 if ok else self.tool_failures.get(tool, 0) + 1

    def program_said_stop(self, said: bool = True):
        self.program_stop = bool(said)

    def execution(self, key: str, status: str, progress: bool):
        """One execution attempt of an action on `key` (an object, a skill target). status: completed | refused | failed | ..."""
        self.refused[key] = self.refused.get(key, 0) + 1 if status == "refused" else 0
        self.no_progress = 0 if progress else self.no_progress + 1
        if progress:
            self.program_stop = False

    def budget(self, exhausted: bool):
        self.budget_exhausted = bool(exhausted)

    # ---- the decision
    def evidence(self) -> str | None:
        if self.budget_exhausted:
            return "the budget is exhausted"
        if self.program_stop:
            return "the registered program has nothing left to try"
        k = max(self.refused, key=self.refused.get, default=None)
        if k is not None and self.refused[k] >= REFUSALS:
            return f"{k} was refused {self.refused[k]} times in a row"
        t = max(self.tool_failures, key=self.tool_failures.get, default=None)
        if t is not None and self.tool_failures[t] >= TOOL_FAILURES:
            return f"{t} failed {self.tool_failures[t]} times in a row"
        if self.no_progress >= NO_PROGRESS:
            return f"{self.no_progress} executions in a row made no progress"
        return None

    def request(self) -> dict:
        """The agent asks to stop. -> {"accepted", "class", "evidence" | "missing"}"""
        ev = self.evidence()
        if ev:
            return {"accepted": True, "class": "agent_stop", "evidence": ev}
        self.rejected += 1
        if self.rejected >= INSIST:
            return {"accepted": True, "class": "agent_stop_unsupported", "evidence": None}
        worst_tool = max(self.tool_failures.values(), default=0)
        worst_ref = max(self.refused.values(), default=0)
        return {"accepted": False, "class": None,
                "missing": f"STOP_NOT_JUSTIFIED: one failed call is not evidence that the task cannot be done ({worst_tool} of {TOOL_FAILURES} consecutive tool failures, "
                           f"{worst_ref} of {REFUSALS} consecutive refusals, {self.no_progress} of {NO_PROGRESS} executions without progress). Retry the tool or act differently."}
