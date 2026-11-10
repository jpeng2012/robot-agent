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
from robot_agent.executor import MOCK_TOLERANCES, Tolerances, deviation
from robot_agent.goals import TaskSpec, check_goal
from robot_agent.llm import AssistantTurn, call, latest_state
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


def shadow_env(task: TaskSpec, state: WorldState, seed: int | None = 0) -> MockTabletopEnv:
    """A fresh, fault-free MockTabletopEnv whose scene is exactly `state` (F029: replanning from the actual state).

    Kinds and container specs come from the task (reset); poses, the held object, open flags, containment, the
    gripper pose and the clock come from `state`. Refused (ValueError) unless the shadow then observes `state`
    exactly, so a state it cannot represent is never silently replaced."""
    env = MockTabletopEnv()
    env.reset(task, seed)
    if {k: o.kind for k, o in state.objects.items()} != env.kinds:
        raise ValueError("state objects/kinds differ from the task layout; the shadow env cannot reproduce it")
    env.poses = {k: o.pose.model_copy() for k, o in state.objects.items()}
    env.open = {k: bool(o.open) for k, o in state.objects.items() if o.kind == "container"}
    env.inside = {k: o.inside for k, o in state.objects.items() if o.inside is not None}
    env.holding = state.gripper.holding
    env.gripper = state.gripper.pose.model_copy()
    env.t, env.step = state.t, state.step
    if _scene(env.observe()) != _scene(state):
        raise ValueError("the shadow env cannot reproduce plan_state")
    return env


def physical_precheck(name: str, raw: dict, s: WorldState, bounds=None, clearance: float = 0.0) -> dict | None:
    """F033 (opt-in): backend geometry the mock does not model, mirroring the robosuite worker's refusals.

    bounds (x0, x1, y0, y1): pick and place points must satisfy x0 <= x <= x1 and y0 <= y <= y1 (worker
    _reach_failure, inclusive). clearance: a place point must be at least `clearance` (Euclidean, centre to centre)
    from every other cube, i.e. refused when distance < clearance (worker _tc_place PLACE_CLEARANCE; callers add a
    landing margin). The held cube is excluded. Returns {code, detail, reasons, blockers} or None."""
    if name not in ("pick", "place"):
        return None
    x, y = raw["x"], raw["y"]
    if bounds is not None:
        x0, x1, y0, y1 = bounds
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return {"code": "OUT_OF_WORKSPACE", "detail": f"({x:.3f}, {y:.3f}) outside backend reach x in [{x0}, {x1}], "
                    f"y in [{y0}, {y1}]", "reasons": ["out_of_reach"], "blockers": []}
    if name == "place" and clearance > 0:
        near = sorted(k for k, o in s.objects.items() if o.kind == "cube" and k != s.gripper.holding
                      and o.pose.dist_xy(x, y) < clearance)
        if near:
            d = min(s.objects[k].pose.dist_xy(x, y) for k in near)
            return {"code": "DESTINATION_OCCUPIED", "detail": f"place at ({x:.3f}, {y:.3f}) is {d:.3f} m from "
                    f"{', '.join(near)}; required clearance {clearance:.3f} m", "reasons": ["insufficient_clearance"],
                    "blockers": near}
    return None


def check_plan(ops: list, task: TaskSpec, plan_state: WorldState, seed: int | None = 0,
               bounds=None, clearance: float = 0.0) -> dict:
    """Simulate `ops` from `plan_state` in a fresh shadow env. Valid iff every step is accepted and verified, the
    plan ends with finish, and the task goals hold there. Reports only the first failure.

    `predicted_states[i]` is the shadow state after op i was accepted (None for finish / unreached ops).
    bounds / clearance (F033, default off): physical_precheck after the normal skill validation, as the worker
    checks after the client. A pass means symbolic/geometric feasibility under these rules, not physical success."""
    shadow = shadow_env(task, plan_state, seed)  # fault-free, private to this call
    s = shadow.observe()
    accepted = 0
    predicted: list = [None] * len(ops)

    def result(valid, failure=None):
        return {"valid": valid, "plan_length": len(ops),
                "physical_actions": sum(not isinstance(o, FinishOp) for o in ops), "steps_accepted": accepted,
                "goals_met": not check_goal(task, s), "unmet": check_goal(task, s), "failure": failure,
                "shadow_execute_calls": shadow.execute_calls, "final_state": s.model_dump(mode="json"),
                "predicted_states": predicted}

    def fail(i, code, detail, fq=None, reasons=None, blockers=None, **extra):
        fr = feasibility.check(s, fq) if fq is not None else None
        return result(False, {"failed_step": i, "operation": ops[i].model_dump() if i < len(ops) else None,
                              "code": str(code), "detail": detail,
                              "reasons": reasons if reasons is not None else (fr["reasons"] if fr else []),
                              "blockers": blockers if blockers is not None else (fr["blockers"] if fr else []),
                              "feasibility": fr,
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
        if (pf := physical_precheck(name, raw, s, bounds, clearance)) is not None:
            return fail(i, pf["code"], pf["detail"], q, reasons=pf["reasons"], blockers=pf["blockers"])
        outcome = shadow.execute(name, args)
        after = shadow.observe()
        if (f := verify(name, args, s, outcome, after)) is not None:
            return fail(i, f.code, f.detail, q)
        s = after
        predicted[i] = s.model_dump(mode="json")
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


# ------------------------------------------------------------------ F029: following a checked plan (scripted client)

def mismatch(expected: dict, actual: WorldState, tol: Tolerances = MOCK_TOLERANCES) -> str | None:
    """Why a delivered state differs from the checker's prediction: executor.deviation (held object, object set,
    kinds, poses) plus container state (open, inside)."""
    e = WorldState.model_validate(expected)
    if (why := deviation(e, actual, tol)) is not None:
        return why
    for k, o in e.objects.items():
        a = actual.objects[k]
        if (o.open, o.inside) != (a.open, a.inside):
            return f"{k}: open/inside {a.open}/{a.inside}, expected {o.open}/{o.inside}"
    return None


def _tool_call(op: dict, s: WorldState):
    if op["op"] == "open":
        return call("open", container_id=op["container_id"])
    if op["op"] == "pick":
        p = s.objects[op["object_id"]].pose if op["object_id"] in s.objects else None
        return call("pick", object_id=op["object_id"], x=p.x if p else 0.0, y=p.y if p else 0.0)
    if op["op"] == "place":
        d = op["destination"]
        r = s.objects.get(d.get("region")) if "region" in d else None
        x, y = (r.pose.x, r.pose.y) if r is not None else (d.get("x", 0.0), d.get("y", 0.0))
        return call("place", x=x, y=y)
    return call("finish", summary="plan complete")


class PlanFollower:
    """Scripted LLMClient that issues a checked plan one op per turn through AgentLoop. It never repairs, reorders or
    adds plan steps: pick xy comes from the latest delivered state, place xy from the plan or the region centre, so
    every call still passes validate_call, F010 grounding, env.execute, verify and goal_check.

    Static (F028): PlanFollower(plan) stops (text-only turns) at the first failed result.
    Closed loop (F029): PlanFollower(source=fn, max_replans=1), where fn(state, reason) returns
    {"ops": [...], "check": check_plan(...)} for a plan already verified from `state`, or None when verification
    failed within its budget. fn is called on the first delivered state. After an unexpected failed result, or an ok
    result whose state differs from the checker's prediction, the follower stops following, calls observe, and
    calls fn on that fresh authoritative state. No fallback: None, or an exhausted replan budget, ends the episode
    with text-only stops (AgentLoop: llm_stopped)."""

    def __init__(self, plan: list[dict] | None = None, source=None, max_replans: int = 0,
                 tolerances: Tolerances = MOCK_TOLERANCES):
        self.plan, self.source, self.max_replans = plan, source, max_replans
        self.tolerances = tolerances  # F033: PHYSICAL_TOLERANCES for robosuite; mock default unchanged
        self.predicted, self.i, self.plan_no, self.replans = None, 0, 0, 0
        self.issued: dict[str, int] = {}  # call id -> plan step index (F028 parity tests read this)
        self._issued_plan: dict[str, int] = {}  # call id -> plan number
        self.reason, self.need_plan, self.stopped = None, source is not None, None
        self.log: list[dict] = []

    def _stop(self, why: str, **meta) -> AssistantTurn:
        if self.stopped is None:
            self.stopped = {"why": why, **meta}
            self.log.append({"event": "stop", **self.stopped})
        return AssistantTurn(text=f"plan follower stopped: {self.stopped['why']}",
                             meta={"plan_follower": "stop", **self.stopped})

    def _unexpected(self, last: dict, s: WorldState) -> dict | None:
        cid = last["tool_call_id"]
        if self._issued_plan.get(cid) != self.plan_no:
            return None
        k = self.issued[cid]
        c = last["content"]
        if not c["ok"]:
            return {"trigger": "EXECUTION_FAILURE", "step": k, "operation": self.plan[k], **c["error"]}
        if self.predicted is not None and self.predicted[k] is not None and (why := mismatch(self.predicted[k], s, self.tolerances)):
            return {"trigger": "STATE_DEVIATION", "step": k, "operation": self.plan[k], "detail": why}
        return None

    def step(self, system, messages, tools) -> AssistantTurn:
        if self.stopped is not None:
            return self._stop(self.stopped["why"])
        s = latest_state(messages)
        if s is None:
            return AssistantTurn(tool_calls=[call("observe")], meta={"plan_follower": "observe"})
        last = next(m for m in reversed(messages) if m["role"] == "tool")
        if self.need_plan:  # the last result is a fresh observation: plan from it
            self.need_plan = False
            got = self.source(s, self.reason)
            self.log.append({"event": "plan", "reason": self.reason, "from_step": s.step, "verified": got is not None})
            if got is None:
                return self._stop("VERIFICATION_FAILED", reason=self.reason)
            self.plan, self.predicted, self.i = list(got["ops"]), got["check"]["predicted_states"], 0
            self.plan_no += 1
        elif (reason := self._unexpected(last, s)) is not None:
            self.log.append({"event": "unexpected", **reason})
            if self.source is None:
                return self._stop("EXECUTION_FAILURE", reason=reason)
            if self.replans >= self.max_replans:
                return self._stop("REPLAN_BUDGET_EXHAUSTED", reason=reason)
            self.replans += 1
            self.reason, self.need_plan = reason, True
            return AssistantTurn(tool_calls=[call("observe")], meta={"plan_follower": "observe_for_replan", "reason": reason})
        if self.i >= len(self.plan):
            return self._stop("PLAN_EXHAUSTED")
        tc = _tool_call(self.plan[self.i], s)
        self.issued[tc.id], self._issued_plan[tc.id] = self.i, self.plan_no
        self.i += 1
        return AssistantTurn(tool_calls=[tc], meta={"plan_follower": "step", "plan_no": self.plan_no,
                                                    "step": self.i - 1})
