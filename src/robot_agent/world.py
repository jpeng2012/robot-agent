"""Symbolic world state shared by every env backend, the skills, and the agent loop."""

from enum import StrEnum
import math
from typing import Any

from pydantic import BaseModel, model_serializer

# Reachable tabletop region (x_min, x_max, y_min, y_max), metres.
WORKSPACE = (-0.5, 0.5, -0.5, 0.5)


class Pose(BaseModel):
    x: float
    y: float
    z: float = 0.0

    def dist_xy(self, x: float, y: float) -> float:
        return math.hypot(self.x - x, self.y - y)

    def dist_xyz(self, other: "Pose") -> float:
        """Euclidean distance in 3D."""
        return math.sqrt((self.x - other.x)**2 + (self.y - other.y)**2 + (self.z - other.z)**2)


class ObjectObs(BaseModel):
    id: str
    kind: str
    pose: Pose
    visible: bool = True
    confidence: float = 1.0
    observed_at: float = 0.0  # env time of the observation that produced this estimate
    # F021 containers (optional; omitted from serialized output when unset, so other tasks are unchanged):
    open: bool | None = None   # containers only: True open, False closed
    inside: str | None = None  # objects only: id of the container holding this object

    @model_serializer(mode="wrap")
    def _drop_unset_container_fields(self, handler):
        d = handler(self)
        for k in ("open", "inside"):
            if d.get(k) is None:
                d.pop(k, None)
        return d


class GripperObs(BaseModel):
    pose: Pose
    holding: str | None = None
    capacity: int | None = None  # F026 structured observations (opt-in); omitted when unset

    @model_serializer(mode="wrap")
    def _drop_unset_capacity(self, handler):
        d = handler(self)
        if d.get("capacity") is None:
            d.pop("capacity", None)
        return d


class RegionObs(BaseModel):
    """F026: target_region occupancy, derived from the same rule placement_conflict enforces (R2)."""
    center: list[float]
    half: list[float]
    capacity: int
    occupants: list[str]


class ContainerObs(BaseModel):
    """F026: container state and contents (the per-object `open` / `inside` fields, collected)."""
    open: bool
    contents: list[str]


class WorldState(BaseModel):
    t: float  # env time when this snapshot was taken
    step: int  # number of skills executed so far
    objects: dict[str, ObjectObs]
    gripper: GripperObs
    # F026 structured observations (opt-in, see with_structure); omitted from serialized output when unset
    regions: dict[str, RegionObs] | None = None
    containers: dict[str, ContainerObs] | None = None

    @model_serializer(mode="wrap")
    def _drop_unset_structure(self, handler):
        d = handler(self)
        for k in ("regions", "containers"):
            if d.get(k) is None:
                d.pop(k, None)
        return d


class FailureCode(StrEnum):
    INVALID_ARGS = "INVALID_ARGS"
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    UNKNOWN_OBJECT = "UNKNOWN_OBJECT"
    OUT_OF_WORKSPACE = "OUT_OF_WORKSPACE"
    NOT_HOLDING = "NOT_HOLDING"
    ALREADY_HOLDING = "ALREADY_HOLDING"
    OBJECT_NOT_AT_POSE = "OBJECT_NOT_AT_POSE"
    GRASP_SLIP = "GRASP_SLIP"
    POSTCONDITION_FAILED = "POSTCONDITION_FAILED"
    GOAL_NOT_MET = "GOAL_NOT_MET"
    SKIPPED = "SKIPPED"  # not executed: an earlier call in the same turn failed
    UNGROUNDED_ACTION = "UNGROUNDED_ACTION"  # pose-dependent call not grounded in a delivered current state
    DESTINATION_OCCUPIED = "DESTINATION_OCCUPIED"  # place would overlap a cube or fill an occupied region
    CONTAINER_CLOSED = "CONTAINER_CLOSED"  # F021: pick of an object inside a closed container
    ALREADY_OPEN = "ALREADY_OPEN"          # F021: open of a container that is already open


# Failures that are safe to retry with identical arguments (if preconditions still hold).
TRANSIENT = frozenset({FailureCode.GRASP_SLIP})

# Occupancy model (F011). Only cubes are solid; plates and regions are never obstacles. A
# target_region holds at most one cube, judged by cube centre with the same strict box test as
# goals.InRegion.
CUBE_HALF = 0.02    # cube half-size (m)
REGION_HALF = 0.045  # target_region half-size (m)


REGION_CAPACITY = 1  # cubes per target_region: rule R2 of placement_conflict
GRIPPER_CAPACITY = 1  # objects the gripper can hold (pick refuses ALREADY_HOLDING)


def in_region(region: "ObjectObs", x: float, y: float) -> bool:
    """The strict box test placement_conflict (R2) and goals.InRegion use for a cube centre."""
    return abs(x - region.pose.x) < REGION_HALF and abs(y - region.pose.y) < REGION_HALF


def with_structure(state: "WorldState") -> "WorldState":
    """F026: the same state plus derived region occupancy, container contents and gripper capacity.

    Derived only from `state` itself (backend-independent, nothing layout-specific). Occupants are resting cubes whose
    centre is in the region (the held cube is excluded, as in placement_conflict); contents come from `inside`."""
    cubes = {oid: o for oid, o in state.objects.items() if o.kind == "cube" and oid != state.gripper.holding}
    regions = {rid: RegionObs(center=[r.pose.x, r.pose.y], half=[REGION_HALF, REGION_HALF], capacity=REGION_CAPACITY,
                              occupants=sorted(oid for oid, c in cubes.items() if in_region(r, c.pose.x, c.pose.y)))
               for rid, r in state.objects.items() if r.kind == "target_region"}
    containers = {cid: ContainerObs(open=bool(c.open), contents=sorted(o.id for o in state.objects.values() if o.inside == cid))
                  for cid, c in state.objects.items() if c.kind == "container"}
    return state.model_copy(update={"regions": regions, "containers": containers or None,
                                    "gripper": state.gripper.model_copy(update={"capacity": GRIPPER_CAPACITY})})


def placement_conflict(state: "WorldState", held: str, x: float, y: float) -> str | None:
    """Why placing the held object with its centre at (x, y) is impossible, or None if it is free.

    R2 capacity (reported first, the more useful reason for planning): (x, y) lies in a
    target_region that already contains another cube's centre.
    R1 non-overlap: the cube footprint would overlap another resting cube.
    The held object is ignored, so it can always be put back where it came from.
    """
    cubes = {oid: o.pose for oid, o in state.objects.items() if o.kind == "cube" and oid != held}
    for rid, r in state.objects.items():
        if r.kind != "target_region":
            continue
        inside = lambda px, py: abs(px - r.pose.x) < REGION_HALF and abs(py - r.pose.y) < REGION_HALF  # noqa: E731
        if inside(x, y):
            for oid, p in cubes.items():
                if inside(p.x, p.y):
                    return f"region occupied: {rid} already contains {oid}"
    for oid, p in cubes.items():
        if abs(p.x - x) < 2 * CUBE_HALF and abs(p.y - y) < 2 * CUBE_HALF:
            return f"cube overlap: ({x:.3f}, {y:.3f}) overlaps {oid} at ({p.x:.3f}, {p.y:.3f})"
    return None


class Failure(BaseModel):
    code: FailureCode
    detail: str


class SkillOutcome(BaseModel):
    """What the env reports about its own execution. Not trusted on its own; see skills.verify."""

    ok: bool
    failure: Failure | None = None
    info: dict[str, Any] = {}  # backend diagnostics (controller steps, termination, ...), traced verbatim
