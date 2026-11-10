"""F028: check an LLM-written multi-step plan by simulating it in an isolated shadow environment.

No new rules: every step goes through the same checks a real action does (skills.validate_call), is applied by a
fresh fault-free MockTabletopEnv (its own transitions, including the live-scene place check), and is confirmed by
skills.verify. `finish` is judged by goals.check_goal against the task's own goals. At the first rejected step the
reasons and blocking objects come from feasibility.check on the state before that step. Nothing here suggests a fix.

The shadow env is created here and never shared, so a check cannot affect any live env. A passing check is a
prediction under mock semantics, not proof that execution will succeed.
"""

import json
import re
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from robot_agent import feasibility
from robot_agent.env import MockTabletopEnv
from robot_agent.goals import TaskSpec, check_goal
from robot_agent.skills import validate_call, verify
from robot_agent.world import Failure, WorldState


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class OpenOp(_Strict):
    op: Literal["open"]
    container_id: str


class PickOp(_Strict):
    op: Literal["pick"]
    object_id: str


class RegionDest(_Strict):
    region: str


class XYDest(_Strict):
    x: float
    y: float


class PlaceOp(_Strict):
    op: Literal["place"]
    object_id: str
    destination: RegionDest | XYDest


class FinishOp(_Strict):
    op: Literal["finish"]


Op = Annotated[Union[OpenOp, PickOp, PlaceOp, FinishOp], Field(discriminator="op")]


class PlanDoc(_Strict):
    plan: list[Op] = Field(min_length=1)


PLAN_FORMAT = (
    '{"plan": [<operation>, ...]}\n'
    "where each operation is one of:\n"
    '{"op": "open", "container_id": "<container id>"}\n'
    '{"op": "pick", "object_id": "<object id>"}\n'
    '{"op": "place", "object_id": "<id of the held object>", "destination": {"region": "<target_region id>"}}\n'
    '{"op": "place", "object_id": "<id of the held object>", "destination": {"x": <number>, "y": <number>}}\n'
    '{"op": "finish"}'
)

FENCE = re.compile(r"^```(?:json)?\s*\n(.*)\n```$", re.S)  # only a whole-reply fence is stripped (as F011c)


def parse_plan(content: str | None) -> tuple[list | None, dict | None]:
    """(ops, None) or (None, {status: json_invalid | schema_invalid, detail})."""
    text = (content or "").strip()
    if m := FENCE.match(text):
        text = m.group(1).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        return None, {"status": "json_invalid", "detail": str(e)}
    try:
        return PlanDoc.model_validate(obj).plan, None
    except ValidationError as e:
        errs = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'plan'}: {err['msg']}" for err in e.errors())
        return None, {"status": "schema_invalid", "detail": errs}


def _scene(s: WorldState) -> dict:
    d = s.model_dump(mode="json")
    return {"objects": d["objects"], "gripper": d["gripper"]}


def _query(op, **kw) -> feasibility.FeasibilityArgs:
    return feasibility.FeasibilityArgs.model_validate({"action": op.op, **kw})


def _to_call(op, s: WorldState):
    """(tool name, raw args, feasibility query) or a plan-level Failure-like dict."""
    if isinstance(op, OpenOp):
        return "open", {"container_id": op.container_id}, _query(op, object_id=op.container_id)
    if isinstance(op, PickOp):
        p = s.objects[op.object_id].pose if op.object_id in s.objects else None
        return ("pick", {"object_id": op.object_id, "x": p.x if p else 0.0, "y": p.y if p else 0.0},
                _query(op, object_id=op.object_id))
    d = op.destination
    q = _query(op, object_id=op.object_id, **({"target": d.region} if isinstance(d, RegionDest) else {"x": d.x, "y": d.y}))
    held = s.gripper.holding
    if held is not None and held != op.object_id:  # place has no object argument; the plan names the wrong cube
        return {"code": "PLACE_NOT_HELD", "detail": f"plan places {op.object_id} while holding {held}", "query": q}
    if isinstance(d, RegionDest):
        r = s.objects.get(d.region)
        if r is None or r.kind != "target_region":
            return {"code": "UNKNOWN_REGION", "detail": f"{d.region!r} is not a target_region", "query": q}
        x, y = r.pose.x, r.pose.y
    else:
        x, y = d.x, d.y
    return "place", {"x": x, "y": y}, q


def check_plan(ops: list, task: TaskSpec, plan_state: WorldState, seed: int | None = 0) -> dict:
    """Simulate `ops` from `plan_state` in a fresh shadow env. Valid iff every step is accepted and verified, the
    plan ends with finish, and the task goals hold there. Reports only the first failure."""
    shadow = MockTabletopEnv()  # fault-free, private to this call
    s = shadow.reset(task, seed)
    if _scene(s) != _scene(plan_state):
        raise ValueError("plan_state is not the task's initial state; the shadow env cannot reproduce it")
    accepted = 0

    def result(valid, failure=None):
        return {"valid": valid, "plan_length": len(ops),
                "physical_actions": sum(not isinstance(o, FinishOp) for o in ops), "steps_accepted": accepted,
                "goals_met": not check_goal(task, s), "unmet": check_goal(task, s), "failure": failure,
                "shadow_execute_calls": shadow.execute_calls, "final_state": s.model_dump(mode="json")}

    def fail(i, code, detail, fq=None, **extra):
        fr = feasibility.check(s, fq) if fq is not None else None
        return result(False, {"failed_step": i, "operation": ops[i].model_dump() if i < len(ops) else None,
                              "code": str(code), "detail": detail, "reasons": fr["reasons"] if fr else [],
                              "blockers": fr["blockers"] if fr else [], "feasibility": fr,
                              "state_before_step": s.model_dump(mode="json"), **extra})

    for i, op in enumerate(ops):
        if isinstance(op, FinishOp):
            if i != len(ops) - 1:
                return fail(i + 1, "STEPS_AFTER_FINISH", "operations follow finish")
            if unmet := check_goal(task, s):
                return fail(i, "GOAL_NOT_MET", f"unmet: {unmet}", unmet=unmet)
            return result(True)
        call = _to_call(op, s)
        if isinstance(call, dict):  # plan-level inconsistency, found before any skill check
            return fail(i, call["code"], call["detail"], call["query"])
        name, raw, q = call
        args = validate_call(name, raw, s)
        if isinstance(args, Failure):
            return fail(i, args.code, args.detail, q)
        outcome = shadow.execute(name, args)
        after = shadow.observe()
        if (f := verify(name, args, s, outcome, after)) is not None:
            return fail(i, f.code, f.detail, q)
        s = after
        accepted += 1
    return fail(len(ops), "MISSING_FINISH", "plan does not end with finish", unmet=check_goal(task, s))


HEAD_INVALID = "Your plan was checked against the rules without moving the robot. It is not valid."
HEAD_GOALS = "Your plan was checked against the rules without moving the robot. It does not achieve the task goals."
HEAD_FORMAT = "Your reply could not be read as a plan in the required JSON structure."
TAIL = "Write a complete revised plan, starting from the original world state, in the same JSON structure."
TAIL_ACCEPTED = "Steps before failed_step were accepted."


def feedback(check: dict | None, parse_error: dict | None = None) -> str:
    """Facts about the first failure only (F011d wording plus reasons and blockers); never a suggested fix."""
    if parse_error is not None:
        return f"{HEAD_FORMAT}\n{json.dumps({'result': 'format_error', **parse_error})}\n{TAIL}"
    f = check["failure"]
    goals = f["code"] in ("GOAL_NOT_MET", "MISSING_FINISH")
    body = {"result": "goals_not_met" if goals else "constraint_violation", "failed_step": f["failed_step"],
            "operation": f["operation"], "error": {"code": f["code"], "detail": f["detail"]},
            "reasons": f["reasons"], "blockers": f["blockers"], "state_before_step": f["state_before_step"]}
    return f"{HEAD_GOALS if goals else HEAD_INVALID}\n{json.dumps(body, separators=(',', ':'))}\n{TAIL_ACCEPTED} {TAIL}"
