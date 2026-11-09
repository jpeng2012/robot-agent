"""Skill (tool) definitions: argument schemas, validation, preconditions, postconditions.

Skill-level checks only answer "did this action do what it claims?". Whether the
task is done is decided separately by goals.check_goal.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from robot_agent.env import GRASP_TOL
from robot_agent.world import WORKSPACE, Failure, FailureCode, SkillOutcome, WorldState, placement_conflict

PLACE_TOL = 0.02
CARRY_XY_TOL = 0.05  # max XY distance between held object and gripper, metres
MIN_CARRY_Z = 0.05   # min z-height for held object (agent frame: z=0 is resting), metres


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ObserveArgs(_Args):
    pass


class PickArgs(_Args):
    object_id: str = Field(description="ID of the object to grasp, from the latest world state.")
    x: float = Field(description="Commanded grasp x (m); use the object's latest observed pose.")
    y: float = Field(description="Commanded grasp y (m); use the object's latest observed pose.")


class PlaceArgs(_Args):
    x: float = Field(description="Target x (m) for the held object.")
    y: float = Field(description="Target y (m) for the held object.")


class OpenArgs(_Args):
    container_id: str = Field(description="ID of the container to open, from the latest world state.")


class FinishArgs(_Args):
    summary: str = Field(description="Why you believe the task is complete.")


Check = Callable[[WorldState, Any], Failure | None]
PostCheck = Callable[[WorldState, WorldState, Any], Failure | None]


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    args: type[_Args]
    precondition: Check | None = None
    postcondition: PostCheck | None = None


def _pick_pre(s: WorldState, a: PickArgs) -> Failure | None:
    if s.gripper.holding is not None:
        return Failure(code=FailureCode.ALREADY_HOLDING, detail=f"already holding {s.gripper.holding}")
    c = s.objects[a.object_id].inside
    if c is not None and c in s.objects and s.objects[c].open is False:
        return Failure(code=FailureCode.CONTAINER_CLOSED, detail=f"{a.object_id} is inside {c}, which is closed")
    err = s.objects[a.object_id].pose.dist_xy(a.x, a.y)
    if err > GRASP_TOL:
        return Failure(
            code=FailureCode.OBJECT_NOT_AT_POSE,
            detail=f"latest observation puts {a.object_id} {err:.3f} m from ({a.x:.3f}, {a.y:.3f})",
        )
    return None


def _pick_post(before: WorldState, after: WorldState, a: PickArgs) -> Failure | None:
    if after.gripper.holding != a.object_id:
        return Failure(
            code=FailureCode.POSTCONDITION_FAILED,
            detail=f"expected to hold {a.object_id}, holding {after.gripper.holding}",
        )

    # Spatial consistency: held object should be near gripper
    obj_pose = after.objects[a.object_id].pose
    gripper_pose = after.gripper.pose
    xy_err = obj_pose.dist_xy(gripper_pose.x, gripper_pose.y)
    if xy_err > CARRY_XY_TOL:
        return Failure(
            code=FailureCode.POSTCONDITION_FAILED,
            detail=f"holding {a.object_id} but object is {xy_err:.3f} m from gripper in XY "
                   f"(object at ({obj_pose.x:.3f}, {obj_pose.y:.3f}), "
                   f"gripper at ({gripper_pose.x:.3f}, {gripper_pose.y:.3f}))",
        )

    # Spatial consistency: held object should be elevated, not resting
    if obj_pose.z < MIN_CARRY_Z:
        return Failure(
            code=FailureCode.POSTCONDITION_FAILED,
            detail=f"holding {a.object_id} but object z={obj_pose.z:.3f} < {MIN_CARRY_Z} "
                   f"(appears to be resting on table, not carried)",
        )

    return None


def _place_pre(s: WorldState, a: PlaceArgs) -> Failure | None:
    if s.gripper.holding is None:
        return Failure(code=FailureCode.NOT_HOLDING, detail="gripper is empty")
    if (why := placement_conflict(s, s.gripper.holding, a.x, a.y)) is not None:
        return Failure(code=FailureCode.DESTINATION_OCCUPIED, detail=why)
    return None


def _place_post(before: WorldState, after: WorldState, a: PlaceArgs) -> Failure | None:
    oid = before.gripper.holding
    if after.gripper.holding is not None:
        return Failure(code=FailureCode.POSTCONDITION_FAILED, detail=f"still holding {after.gripper.holding}")
    err = after.objects[oid].pose.dist_xy(a.x, a.y)
    if err > PLACE_TOL:
        p = after.objects[oid].pose
        return Failure(
            code=FailureCode.POSTCONDITION_FAILED,
            detail=f"{oid} ended at ({p.x:.3f}, {p.y:.3f}), {err:.3f} m from the commanded place point",
        )
    return None


def _open_pre(s: WorldState, a: OpenArgs) -> Failure | None:
    o = s.objects.get(a.container_id)
    if o is None or o.kind != "container":
        return Failure(code=FailureCode.UNKNOWN_OBJECT, detail=f"{a.container_id!r} is not a container")
    if s.gripper.holding is not None:
        return Failure(code=FailureCode.ALREADY_HOLDING, detail=f"opening needs an empty gripper; holding {s.gripper.holding}")
    if o.open:
        return Failure(code=FailureCode.ALREADY_OPEN, detail=f"{a.container_id} is already open")
    return None


def _open_post(before: WorldState, after: WorldState, a: OpenArgs) -> Failure | None:
    if after.objects[a.container_id].open is not True:
        return Failure(code=FailureCode.POSTCONDITION_FAILED, detail=f"{a.container_id} is still closed")
    return None


SKILLS: dict[str, Skill] = {
    s.name: s
    for s in [
        Skill("observe", "Return the current world state.", ObserveArgs),
        Skill("pick", "Move to (x, y) and grasp the object.", PickArgs, _pick_pre, _pick_post),
        Skill("place", "Move the held object to (x, y) and release it.", PlaceArgs, _place_pre, _place_post),
        Skill("finish", "Declare the task complete. The goal is verified independently.", FinishArgs),
        Skill("open", "Open a closed container so the objects inside it can be picked.", OpenArgs, _open_pre, _open_post),
    ]
}


CONTAINER_SKILLS = ("open",)  # offered only for tasks that have containers (F021)


def tool_schemas(task=None) -> list[dict]:
    """Provider-neutral tool definitions (name, description, JSON Schema input).

    Without a container task the list is exactly the original four tools, so rearrangement requests are unchanged."""
    with_containers = task is not None and any(k == "container" for k, _, _ in task.layout.values())
    return [
        {"name": s.name, "description": s.description, "input_schema": s.args.model_json_schema()}
        for s in SKILLS.values() if with_containers or s.name not in CONTAINER_SKILLS
    ]


def validate_call(name: str, raw_args: Any, state: WorldState) -> _Args | Failure:
    """Parse and check a tool call against the fresh world state before it can reach the env."""
    # Container skills exist only where containers do (as in tool_schemas), so rearrangement errors are unchanged.
    offered = [k for k in SKILLS if k not in CONTAINER_SKILLS or any(o.kind == "container" for o in state.objects.values())]
    skill = SKILLS.get(name) if name in offered else None
    if skill is None:
        return Failure(code=FailureCode.UNKNOWN_TOOL, detail=f"unknown tool {name!r}; valid: {sorted(offered)}")
    try:
        args = skill.args.model_validate(raw_args)
    except ValidationError as e:
        errs = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'args'}: {err['msg']}" for err in e.errors())
        return Failure(code=FailureCode.INVALID_ARGS, detail=errs)
    if (oid := getattr(args, "object_id", None)) is not None and oid not in state.objects:
        return Failure(code=FailureCode.UNKNOWN_OBJECT, detail=f"no object {oid!r}; known: {sorted(state.objects)}")
    if hasattr(args, "x"):
        x0, x1, y0, y1 = WORKSPACE
        if not (x0 <= args.x <= x1 and y0 <= args.y <= y1):
            return Failure(
                code=FailureCode.OUT_OF_WORKSPACE,
                detail=f"({args.x}, {args.y}) outside workspace x∈[{x0}, {x1}], y∈[{y0}, {y1}]",
            )
    return precondition(name, args, state) or args


def precondition(name: str, args: _Args, state: WorldState) -> Failure | None:
    check = SKILLS[name].precondition
    return check(state, args) if check else None


def verify(name: str, args: _Args, before: WorldState, outcome: SkillOutcome, after: WorldState) -> Failure | None:
    """Combine the env's report with a postcondition check on the refreshed state."""
    if not outcome.ok:
        return outcome.failure
    check = SKILLS[name].postcondition
    return check(before, after, args) if check else None


def requires_grounding(name: str) -> bool:
    """Pose-dependent skills: any skill whose arguments include commanded coordinates."""
    skill = SKILLS.get(name)
    return skill is not None and "x" in skill.args.model_fields


def grounding_failure(name: str, args: _Args, delivered: WorldState | None, live: WorldState) -> Failure | None:
    """Check that a pose-dependent call rests on a world state the LLM was actually shown.

    `delivered` is the latest authoritative world_state returned to the LLM in a tool result of the
    current episode, as it stood when the LLM produced this call; `live` is the env state now.
    pick: the target object must be in `delivered` and must not have moved since (within GRASP_TOL).
    place: the gripper's holding state must be the one the LLM was shown. The destination/support
    pose is not grounded here (out of scope).
    """
    if not requires_grounding(name):
        return None
    if delivered is None:
        return Failure(code=FailureCode.UNGROUNDED_ACTION,
                       detail="no world state has been returned to you in this episode; call observe first")
    if name == "pick":
        oid = args.object_id
        if oid not in delivered.objects:
            return Failure(code=FailureCode.UNGROUNDED_ACTION,
                           detail=f"{oid} is not in the last world state returned to you; observe first")
        seen = delivered.objects[oid].pose
        moved = live.objects[oid].pose.dist_xy(seen.x, seen.y)
        if moved > GRASP_TOL:
            return Failure(code=FailureCode.UNGROUNDED_ACTION,
                           detail=f"{oid} moved {moved:.3f} m since the last world state returned to you; observe first")
    if name == "place" and delivered.gripper.holding != live.gripper.holding:
        return Failure(code=FailureCode.UNGROUNDED_ACTION,
                       detail=(f"gripper holding changed since the last world state returned to you "
                               f"({delivered.gripper.holding!r} -> {live.gripper.holding!r}); observe first"))
    return None
