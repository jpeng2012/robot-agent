#!/usr/bin/env python3
"""SCALE001-M4-RC-R0 action/event provenance and the proposed execution-ownership contract (pure Python; no numpy,
no simulator; usable from .venv and policy-venv).

Two parts:

1. Provenance of recorded events (retrospective, V1 records). Every executed step in steps.jsonl carries the frozen
   recorder's `source` field ("policy" = frozen pi0.5, "capability" = acquired provider, "replay" = smoke replay). A
   commanded gripper opening at step s is attributed to the source of the action executed at step s. The recorder's
   queue clear (arm R / B) is not an action: retry actions are pi0.5 actions after a trusted orchestration event, so
   they are "policy" by source and "retry" by context (after an R intervention).

2. The proposed ownership contract for restore_and_complete_stack/1 (design, docs/scale001/m4rc/contract.md), as a
   pure state machine `Ownership` so the same rules can be replayed over V1 events (counterfactual, consumed
   development evidence only) and unit-tested. Nothing here changes the frozen recorder or the frozen provider."""

POLICY, CAPABILITY, REPLAY, ORCHESTRATION = "policy", "capability", "replay", "orchestration"
VLA_SOURCES = (POLICY, REPLAY)          # "replay" = recorded frozen-pi0.5 actions re-executed in diagnostics only


def external_eligible(source):
    """Only a gripper opening executed by the frozen VLA may create an external initiation."""
    return source in VLA_SOURCES


def continue_after(mode, end_reason, n_continuations, invocations_used, max_invocations, remaining_steps, max_continuations=1):
    """Internal continuation rule of the proposed contract: only in mode "continuation", only after an invocation the
    PROVIDER ended "completed" (its declared subgoal verified), at most `max_continuations` per recovery episode, never
    beyond the frozen per-episode invocation limit and never with no episode steps left."""
    return (mode == "continuation" and end_reason == "completed" and n_continuations < max_continuations
            and invocations_used < max_invocations and remaining_steps > 0)


def load_steps(path):
    """{step: source} from a recorder steps.jsonl (the step-0 header line has no source)."""
    import json
    out = {}
    for line in open(path):
        r = json.loads(line)
        if "source" in r:
            out[r["step"]] = r["source"]
    return out


def release_source(sources, release_step):
    """Source of the action whose execution produced the gripper opening recorded at `release_step`."""
    return sources.get(release_step, "unknown")


def classify_triggers(episode, sources):
    """Each runtime trigger candidate of a recorded episode with the source of the release that created it."""
    return [{"trigger_step": c["trigger_step"], "release_step": c["release_step"], "release_index": c["release_index"],
             "release_source": release_source(sources, c["release_step"]), "acted": c["acted"],
             "not_acted_because": c.get("not_acted_because"), "oracle": c["oracle"]["status"]} for c in episode["trigger_candidates"]]


# ------------------------------------------------------------------ proposed ownership contract

IDLE, ACTIVE = "idle", "active"
# provider statuses (frozen M3 runtime STATUSES) -> what the ownership layer does with them
TERMINAL = {"abstain": "abort_abstain", "failed": "abort_failed", "handoff": "handoff"}


class Ownership:
    """Execution ownership for one episode.

    mode "restore_only"  (arm C of the proposed comparison): one external initiation -> one provider invocation;
                         any end (completed / failed / abstain / bound) -> handoff to pi0.5. Provider-generated releases
                         never create an external initiation.
    mode "continuation"  (arm D): one external initiation opens a RECOVERY EPISODE owned by the capability. When an
                         invocation ends "completed" (its declared subgoal verified by the provider) and the episode
                         budget allows, the orchestrator issues an INTERNAL CONTINUATION (a fresh invocation inside the
                         same recovery episode, provenance "internal_continuation"), at most `max_continuations` times,
                         sharing one step and compute budget. Any other end, the task-success signal, or an exhausted
                         budget closes the recovery episode (handoff / task_complete / abort).

    External initiation (both modes): only from a release whose source is POLICY, only while IDLE, at most
    `max_external` per episode. While ACTIVE, every trigger is logged and refused ("capability owns execution");
    after the recovery episode closes, releases produced by the capability remain ineligible."""

    def __init__(self, mode, max_external=1, max_continuations=1, episode_steps=600):
        assert mode in ("restore_only", "continuation")
        self.mode, self.max_external, self.max_cont, self.budget = mode, max_external, max_continuations, episode_steps
        self.state, self.n_external, self.n_cont, self.used = IDLE, 0, 0, 0
        self.events = []

    def _log(self, kind, step, **kw):
        self.events.append({"kind": kind, "step": step, **kw})

    def on_trigger(self, step, release_source_):
        """A runtime trigger came due. Returns True when it starts a recovery episode (external initiation)."""
        if self.state == ACTIVE:
            self._log("trigger_refused", step, why="capability owns execution", release_source=release_source_)
            return False
        if not external_eligible(release_source_):
            self._log("trigger_refused", step, why="release not produced by the frozen policy", release_source=release_source_)
            return False
        if self.n_external >= self.max_external:
            self._log("trigger_refused", step, why="external initiation limit", release_source=release_source_)
            return False
        self.state, self.n_external = ACTIVE, self.n_external + 1
        self._log("external_initiation", step, release_source=release_source_)
        return True

    def on_invocation_end(self, step, status, steps_used, task_success=False):
        """The provider ended an invocation. Returns "continue" (start an internal continuation) or the closing reason."""
        assert self.state == ACTIVE
        self.used += steps_used
        if task_success:
            return self._close(step, "task_complete")
        if continue_after(self.mode, status, self.n_cont, 1 + self.n_cont, 1 + self.max_cont, self.budget - self.used, self.max_cont):
            self.n_cont += 1
            self._log("internal_continuation", step, after=status, budget_left=self.budget - self.used)
            return "continue"
        if status == "completed":
            return self._close(step, "handoff")
        if self.used >= self.budget:
            return self._close(step, "abort_budget")
        return self._close(step, TERMINAL.get(status, "abort_" + str(status)))

    def _close(self, step, why):
        self.state = IDLE
        self._log("recovery_closed", step, why=why)
        return why
