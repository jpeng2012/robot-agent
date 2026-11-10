"""F027: read-only action feasibility query (opt-in tool `check_feasibility`).

Answers "could this action succeed, and what blocks it?" from an authoritative WorldState, using the same rules the
robot enforces: the skill preconditions (skills._pick_pre / _open_pre) and world.placement_conflict (the rule behind
_place_pre and the env's live-scene place check). Nothing is executed and the state is never mutated; the result
reports reasons and blocking objects only, never suggested actions.

Two levels:
- feasible:        no other object blocks the action (destination/target-level; ignores what the robot holds);
- executable_now:  feasible AND the robot's own state allows it right now (e.g. the object is held for a place).
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from robot_agent.skills import OpenArgs, PickArgs, _open_pre, _pick_pre
from robot_agent.world import WORKSPACE, FailureCode, WorldState, placement_conflict

NAME = "check_feasibility"
DESCRIPTION = ("Read-only check of whether a proposed action is possible in the current world state, using the same "
               "rules the robot enforces. Returns whether it is feasible, whether it is executable right now, the "
               "reasons, and the blocking objects. Does not move anything.")


class FeasibilityArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["pick", "place", "open"] = Field(description="The action to check.")
    object_id: str = Field(description="Object to pick or place, or container to open.")
    target: str | None = Field(default=None, description="For place: a target_region id (its centre is used).")
    x: float | None = Field(default=None, description="For place without a target: destination x (m).")
    y: float | None = Field(default=None, description="For place without a target: destination y (m).")


TOOL_SCHEMA = {"name": NAME, "description": DESCRIPTION, "input_schema": FeasibilityArgs.model_json_schema()}

_REASON = {FailureCode.CONTAINER_CLOSED: "container_closed", FailureCode.ALREADY_HOLDING: "gripper_full",
           FailureCode.ALREADY_OPEN: "already_open", FailureCode.UNKNOWN_OBJECT: "unknown_object"}


def _empty_handed(s: WorldState) -> WorldState:
    return s.model_copy(update={"gripper": s.gripper.model_copy(update={"holding": None})})


def _only(s: WorldState, keep: str, moving: str) -> WorldState:
    """`s` with every cube except `keep` and `moving` removed (regions/containers kept), to attribute a conflict."""
    objs = {k: o for k, o in s.objects.items() if o.kind != "cube" or k in (keep, moving)}
    return s.model_copy(update={"objects": objs})


def _result(a, feasible, executable, reasons, blockers, **extra):
    return {"action": a.action, "object": a.object_id, **extra, "feasible": feasible, "executable_now": executable,
            "reasons": reasons, "blockers": blockers}


def check(state: WorldState, a: FeasibilityArgs) -> dict:
    s = state
    obj = s.objects.get(a.object_id)
    if obj is None:
        return _result(a, False, False, ["unknown_object"], [])
    if a.action in ("pick", "open"):
        args = (PickArgs(object_id=a.object_id, x=obj.pose.x, y=obj.pose.y) if a.action == "pick"
                else OpenArgs(container_id=a.object_id))
        pre = _pick_pre if a.action == "pick" else _open_pre
        if a.action == "pick" and obj.kind != "cube":
            return _result(a, False, False, ["not_graspable"], [])
        world = pre(_empty_handed(s), args)  # world-level: ignore what the gripper holds
        now = pre(s, args)
        world_reason = [_REASON.get(world.code, world.code.value.lower())] if world else []
        blockers = [obj.inside] if world and world.code == FailureCode.CONTAINER_CLOSED else []
        exec_reasons = list(world_reason)
        if world is None and now is not None:
            exec_reasons = [_REASON.get(now.code, now.code.value.lower())]
            if now.code == FailureCode.ALREADY_HOLDING:
                exec_reasons = ["already_holding_object"] if s.gripper.holding == a.object_id else ["gripper_full"]
        return _result(a, world is None, now is None, exec_reasons, blockers,
                       **({"robot_holding": s.gripper.holding} if now is not None and s.gripper.holding else {}))
    # place
    if obj.kind != "cube":
        return _result(a, False, False, ["not_graspable"], [])
    if a.target is not None:
        r = s.objects.get(a.target)
        if r is None or r.kind != "target_region":
            return _result(a, False, False, ["unknown_target"], [], target=a.target)
        x, y, where = r.pose.x, r.pose.y, {"target": a.target}
    elif a.x is not None and a.y is not None:
        x, y, where = a.x, a.y, {"x": a.x, "y": a.y}
    else:
        return _result(a, False, False, ["missing_destination"], [])
    x0, x1, y0, y1 = WORKSPACE
    if not (x0 <= x <= x1 and y0 <= y <= y1):
        return _result(a, False, False, ["out_of_workspace"], [], **where)
    # a carried cube is not resting on the table, so it is not an obstacle (as in env._perturb_conflict / with_structure)
    held = s.gripper.holding
    if held is not None and held != a.object_id:
        s = s.model_copy(update={"objects": {k: o for k, o in s.objects.items() if k != held}})
    why = placement_conflict(s, a.object_id, x, y)  # the rule _place_pre and the env enforce
    reasons, blockers = [], []
    if why is not None:
        reasons = ["destination_occupied" if why.startswith("region occupied") else "destination_overlap"]
        blockers = sorted(k for k, o in s.objects.items() if o.kind == "cube" and k != a.object_id
                          and placement_conflict(_only(s, k, a.object_id), a.object_id, x, y) is not None)
    feasible = why is None
    exec_reasons = list(reasons)
    if held != a.object_id:
        exec_reasons.append("not_holding_object")
    return _result(a, feasible, feasible and held == a.object_id, exec_reasons, blockers,
                   **where, **({"robot_holding": held} if held != a.object_id else {}))
