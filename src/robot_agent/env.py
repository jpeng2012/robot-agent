"""Env interface and a deterministic kinematic mock tabletop.

A future robosuite backend implements the same three methods of `RobotEnv`.
"""

from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel

from robot_agent.goals import TaskSpec
from robot_agent.world import (
    Failure,
    FailureCode,
    GripperObs,
    ObjectObs,
    Pose,
    SkillOutcome,
    WorldState,
    placement_conflict,
    with_structure,
)

GRASP_TOL = 0.02  # max xy error between commanded pick point and object, metres
CARRY_Z = 0.10
SKILL_DURATION = 0.5  # env seconds consumed per executed skill


class RobotEnv(Protocol):
    def reset(self, task: TaskSpec, seed: int | None = None) -> WorldState: ...
    def observe(self) -> WorldState: ...
    def execute(self, name: str, args: BaseModel) -> SkillOutcome: ...


class InvalidFault(ValueError):
    """A scheduled fault would create a physically impossible state (B006); the fixture is refused."""


@dataclass
class Faults:
    """Deterministic, scheduled fault injection for the mock.

    Faults may only produce physically valid states (B006): a perturbation or silent-drop landing point
    must respect cube non-overlap and region capacity (world.placement_conflict), and a held object is
    never perturbed. Otherwise execute() raises InvalidFault instead of creating the state.
    """

    # skill name (pick, place or open) -> failure returned on the first call of that skill (consumed once);
    # the scene is left as it was (a failed place keeps the cube held)
    fail_once: dict[str, FailureCode] = field(default_factory=dict)
    # execute-call index -> (cube id, x, y): the resting cube is moved just before that call runs
    perturb_at: dict[int, tuple[str, float, float]] = field(default_factory=dict)
    # first place reports ok, but the object actually lands at this xy (consumed once)
    silent_drop_on_place: tuple[float, float] | None = None
    # F021: execute-call index -> container id: that container closes just before the call runs
    close_at: dict[int, str] = field(default_factory=dict)
    # F025: (held id, cube id, x, y): at the start of the first execute call during which `held id` is held, the
    # resting `cube id` is away from (x, y) and the move is physically valid, it is moved there (consumed once)
    perturb_while_holding: tuple[str, str, float, float] | None = None


class MockTabletopEnv:
    def __init__(self, faults: Faults | None = None, structured_obs: bool = False):
        self.faults = faults or Faults()
        self.structured_obs = structured_obs  # F026 opt-in: add region occupancy / containers / gripper capacity
        self.execute_calls = 0  # every call to execute, including failed ones

    def reset(self, task: TaskSpec, seed: int | None = None) -> WorldState:
        self.seed = seed
        self.t = 0.0
        self.step = 0
        self.execute_calls = 0
        self._fail_once = dict(self.faults.fail_once)
        self._silent_drop = self.faults.silent_drop_on_place
        self._while_holding = self.faults.perturb_while_holding
        self.perturbations: list[dict] = []  # applied state-triggered perturbations (F025)
        self.poses = {oid: Pose(x=x, y=y) for oid, (_, x, y) in task.layout.items()}
        self.kinds = {oid: kind for oid, (kind, _, _) in task.layout.items()}
        self.gripper = Pose(x=0.0, y=0.0, z=0.3)
        self.holding: str | None = None
        self._check_containers(task)  # F021
        self.open = {c: spec.get("open", False) for c, spec in task.containers.items()}
        self.inside = {o: c for c, spec in task.containers.items() for o in spec.get("contents", [])}
        return self.observe()

    def _check_containers(self, task: TaskSpec) -> None:
        """Every layout container has an entry; entries are containers with a bool `open` and cube contents,
        each cube in at most one container."""
        layout_containers = {k for k, v in self.kinds.items() if v == "container"}
        if set(task.containers) != layout_containers:
            raise ValueError(f"task.containers {sorted(task.containers)} must list exactly the layout containers "
                             f"{sorted(layout_containers)} (each needs an open/closed state)")
        seen = set()
        for c, spec in task.containers.items():
            if set(spec) - {"open", "contents"} or not isinstance(spec.get("open", False), bool):
                raise ValueError(f"container {c}: spec must be {{'open': bool, 'contents': [...]}}, got {spec}")
            for o in spec.get("contents", []):
                if self.kinds.get(o) != "cube":
                    raise ValueError(f"container {c}: content {o!r} is not a cube in the layout")
                if o in seen:
                    raise ValueError(f"{o} listed in more than one container")
                seen.add(o)

    def observe(self) -> WorldState:
        # Perfect perception in the mock; a real backend fills visibility/confidence from sensing.
        objects = {
            oid: ObjectObs(
                id=oid,
                kind=self.kinds[oid],
                pose=pose.model_copy(),
                visible=True,
                confidence=1.0,
                observed_at=self.t,
                open=self.open.get(oid) if self.kinds[oid] == "container" else None,
                inside=self.inside.get(oid),
            )
            for oid, pose in self.poses.items()
        }
        state = WorldState(
            t=self.t,
            step=self.step,
            objects=objects,
            gripper=GripperObs(pose=self.gripper.model_copy(), holding=self.holding),
        )
        return with_structure(state) if self.structured_obs else state

    def execute(self, name: str, args: BaseModel) -> SkillOutcome:
        if (p := self.faults.perturb_at.get(self.execute_calls)) is not None:
            oid, x, y = p
            if (why := self._perturb_conflict(oid, x, y)) is not None:
                raise InvalidFault(f"perturb_at[{self.execute_calls}] {oid} -> ({x}, {y}): {why}")
            self.poses[oid] = Pose(x=x, y=y)
        if self._while_holding is not None and self.holding == self._while_holding[0]:
            _, oid, x, y = self._while_holding
            # fires only when it changes the scene, the cube is not inside a container, and the move is physically valid
            if oid not in self.inside and self.poses[oid].dist_xy(x, y) > GRASP_TOL \
                    and self._perturb_conflict(oid, x, y) is None:
                self._while_holding = None
                self.poses[oid] = Pose(x=x, y=y)
                self.perturbations.append({"execute_index": self.execute_calls, "object_id": oid, "to": [x, y]})
        if (c := self.faults.close_at.get(self.execute_calls)) is not None:
            if c not in self.open:
                raise InvalidFault(f"close_at[{self.execute_calls}]: {c!r} is not a container")
            self.open[c] = False
        self.execute_calls += 1
        self.step += 1
        self.t += SKILL_DURATION
        if name == "open":
            return self._open(args.container_id)
        if name == "pick":
            return self._pick(args.object_id, args.x, args.y)
        if name == "place":
            return self._place(args.x, args.y)
        return _fail(FailureCode.UNKNOWN_TOOL, f"mock env has no skill {name!r}")

    def _pick(self, oid: str, x: float, y: float) -> SkillOutcome:
        if self.holding is not None:
            return _fail(FailureCode.ALREADY_HOLDING, f"already holding {self.holding}")
        if oid not in self.poses:
            return _fail(FailureCode.UNKNOWN_OBJECT, f"no object {oid!r}")
        if self.kinds[oid] != "cube":  # same rule and wording as the robosuite worker
            return _fail(FailureCode.UNKNOWN_OBJECT, f"{oid!r} is not graspable")
        if (c := self.inside.get(oid)) is not None and not self.open.get(c, True):
            return _fail(FailureCode.CONTAINER_CLOSED, f"{oid} is inside {c}, which is closed")
        self.gripper = Pose(x=x, y=y, z=0.0)
        err = self.poses[oid].dist_xy(x, y)
        if err > GRASP_TOL:
            self.gripper.z = CARRY_Z
            return _fail(
                FailureCode.OBJECT_NOT_AT_POSE,
                f"closed gripper at ({x:.3f}, {y:.3f}) but {oid} is {err:.3f} m away",
            )
        if self._fail_once.pop("pick", None) is not None:
            self.gripper.z = CARRY_Z
            return _fail(FailureCode.GRASP_SLIP, f"{oid} slipped out of the gripper")
        self.holding = oid
        self.inside.pop(oid, None)  # taken out of its container
        self.gripper.z = CARRY_Z
        self.poses[oid] = Pose(x=x, y=y, z=CARRY_Z)
        return SkillOutcome(ok=True)

    def _open(self, cid: str) -> SkillOutcome:
        if self.kinds.get(cid) != "container":
            return _fail(FailureCode.UNKNOWN_OBJECT, f"{cid!r} is not a container")
        if self.holding is not None:
            return _fail(FailureCode.ALREADY_HOLDING, f"opening needs an empty gripper; holding {self.holding}")
        if self.open.get(cid):
            return _fail(FailureCode.ALREADY_OPEN, f"{cid} is already open")
        p = self.poses[cid]
        self.gripper = Pose(x=p.x, y=p.y, z=CARRY_Z)
        if (code := self._fail_once.pop("open", None)) is not None:
            return _fail(code, f"{cid} did not open (injected)")  # stays closed
        self.open[cid] = True
        return SkillOutcome(ok=True)

    def _place(self, x: float, y: float) -> SkillOutcome:
        if self.holding is None:
            return _fail(FailureCode.NOT_HOLDING, "gripper is empty")
        # Checked on the live scene before releasing, so changes made after validation (e.g. a
        # perturbation inside execute) cannot produce overlapping cubes; the cube stays held.
        if (why := placement_conflict(self.observe(), self.holding, x, y)) is not None:
            return _fail(FailureCode.DESTINATION_OCCUPIED, why)
        if (code := self._fail_once.pop("place", None)) is not None:
            return _fail(code, f"place of {self.holding} failed (injected)")  # cube stays held
        land = (x, y)
        if self._silent_drop is not None:
            land, self._silent_drop = self._silent_drop, None
            if (why := placement_conflict(self.observe(), self.holding, *land)) is not None:
                raise InvalidFault(f"silent_drop_on_place {land}: {why}")
        oid, self.holding = self.holding, None
        self.gripper = Pose(x=x, y=y, z=CARRY_Z)  # the gripper releases at the commanded point
        self.poses[oid] = Pose(x=land[0], y=land[1])
        return SkillOutcome(ok=True)  # reports ok even after a silent drop

    def _perturb_conflict(self, oid: str, x: float, y: float) -> str | None:
        """Why moving `oid` to (x, y) would be physically impossible, or None (B006)."""
        if oid not in self.kinds:
            return f"unknown object {oid!r}"
        if self.kinds[oid] != "cube":
            return f"{oid!r} is a {self.kinds[oid]}; only cubes may be perturbed"
        if oid == self.holding:
            return f"{oid} is held"
        s = self.observe()
        if self.holding is not None:
            del s.objects[self.holding]  # carried above the table, not an obstacle
        return placement_conflict(s, oid, x, y)


def _fail(code: FailureCode, detail: str) -> SkillOutcome:
    return SkillOutcome(ok=False, failure=Failure(code=code, detail=detail))
