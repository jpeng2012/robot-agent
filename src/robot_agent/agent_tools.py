"""Common contract for the agent's non-skill tools (AG001).

A skill (pick, place, open) acts on the robot and is validated, grounded and verified by the loop. A TOOL here is
read-only with respect to the robot: it reasons, plans or asks for help, and returns one envelope:

    {"tool": name, "status": "ok" | "failed" | "refused" | "unavailable", "output": {...} | None,
     "error": {"code", "detail"} | None, "latency_ms": float, "cost_usd": float | None, "artifacts": [ids]}

`AgentLoop(extra_tools=[...])` offers the tools next to the skills and dispatches them without touching the env. A
tool never executes a robot action: a plan it returns is a proposal that the agent carries out through the skills,
where every step is checked as usual.

Reserved interfaces (specified, not implemented; see WORLD_MODEL_PREDICT and RL_POLICY_SUGGEST) keep the envelope."""

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from robot_agent import planner
from robot_agent.goals import InRegion, TaskSpec
from robot_agent.world import REGION_HALF, WorldState

STATUSES = ("ok", "failed", "refused", "unavailable")


@dataclass
class ToolContext:
    """What a tool may read: the task, the current observed state, and the episode's scratch record (shared by the
    tools of one episode: planning failures, call counts). Nothing here reaches the env."""
    task: TaskSpec
    state: WorldState
    episode: dict = field(default_factory=dict)


@dataclass
class AgentTool:
    name: str
    description: str
    input_schema: dict
    handler: Callable[[dict, ToolContext], dict]   # returns {"status", "output"?, "error"?, "cost_usd"?, "artifacts"?}

    @property
    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}

    def run(self, args: Any, ctx: ToolContext) -> dict:
        t0 = time.perf_counter()
        try:
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
            r = self.handler(args, ctx)
        except (ValueError, KeyError, TypeError) as e:   # malformed arguments: a structured failure, never a crash
            r = {"status": "failed", "error": {"code": "INVALID_ARGS", "detail": f"{type(e).__name__}: {e}"[:300]}}
        status = r.get("status")
        assert status in STATUSES, status
        return {"tool": self.name, "status": status, "output": r.get("output"), "error": r.get("error"),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "cost_usd": r.get("cost_usd"),
                "artifacts": list(r.get("artifacts") or [])}


# ------------------------------------------------------------------ goals shared by the planning tools

GOALS_SCHEMA = {"type": "array", "minItems": 1, "items": {
    "type": "object", "additionalProperties": False, "required": ["object_id", "region"],
    "properties": {"object_id": {"type": "string"}, "region": {"type": "string"}}}}


def parse_goals(raw: Any) -> list[InRegion]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("goals must be a non-empty list of {object_id, region}")
    out = []
    for g in raw:
        if not isinstance(g, dict) or set(g) != {"object_id", "region"} or not all(isinstance(v, str) for v in g.values()):
            raise ValueError("each goal must be exactly {object_id: str, region: str}")
        out.append(InRegion(obj=g["object_id"], region=g["region"], half_x=REGION_HALF, half_y=REGION_HALF))
    return out


def plan_ops(steps) -> list[dict]:
    """planner.PlanStep list -> the plan document operations of plan_check.PLAN_FORMAT."""
    ops = []
    for s in steps:
        if s.op == "pick":
            ops.append({"op": "pick", "object_id": s.object_id})
        elif s.op == "place":
            dest = {"region": s.region} if s.region is not None else {"x": s.x, "y": s.y}
            ops.append({"op": "place", "object_id": s.object_id, "destination": dest})
        else:
            ops.append({"op": "finish"})
    return ops


def resolve_calls(ops: list[dict], task: TaskSpec, goals: list[InRegion], state: WorldState) -> list[dict] | None:
    """The plan as the exact tool calls that carry it out, each resolved on the state the earlier operations predict
    (plan_check's shadow simulation): pick with the cube's position at that point, place with the release point.
    None if the plan does not simulate. A convenience for the agent; every call is still checked when it is made."""
    from robot_agent.plan_check import PlanDoc, _tool_call, check_plan
    try:
        c = check_plan(PlanDoc.model_validate({"plan": ops}).plan, task.model_copy(update={"goal": goals}), state)
    except Exception:
        return None
    if not c["valid"]:
        return None
    calls, s = [], state
    for i, op in enumerate(ops):
        tc = _tool_call(op, s)
        calls.append({"tool": tc.name, "arguments": tc.args})
        if c["predicted_states"][i] is not None:
            s = WorldState.model_validate(c["predicted_states"][i])
    return calls


def state_key(state: WorldState) -> str:
    """Identity of a planning situation: object poses (mm), container states and what is held. Not the step count."""
    objs = sorted((k, o.kind, round(o.pose.x, 3), round(o.pose.y, 3), o.open, o.inside) for k, o in state.objects.items())
    return repr((objs, state.gripper.holding))


# ------------------------------------------------------------------ the existing planner as a tool

def _plan_rearrangement(args: dict, ctx: ToolContext) -> dict:
    goals = parse_goals(args.get("goals"))
    p = planner.plan(goals, ctx.state)
    if isinstance(p, planner.Plan):
        ops = plan_ops(p.steps)
        return {"status": "ok", "output": {"plan": ops, "tool_calls": resolve_calls(ops, ctx.task, goals, ctx.state), "physical_actions": p.physical_actions, "staging_moves": p.staging_moves,
                                           "note": "a proposal: make the tool_calls in order and check each result"}}
    failure = {"code": str(p.code), "subcode": p.subcode, "detail": p.detail}
    ctx.episode.setdefault("planning_failures", []).append({"tool": "plan_rearrangement", "state_key": state_key(ctx.state), **failure,
                                                            "goals": [{"object_id": g.obj, "region": g.region} for g in goals]})
    return {"status": "failed", "error": {"code": str(p.code), "detail": f"{p.subcode}: {p.detail}" if p.subcode else p.detail}}


def plan_rearrangement_tool() -> AgentTool:
    return AgentTool(
        name="plan_rearrangement",
        description=("Ask the built-in planner for a sequence of pick/place operations that puts each listed cube in its "
                     "target region from the current world state. Returns a plan to carry out, or a failure code when the "
                     "planner cannot handle the situation."),
        input_schema={"type": "object", "additionalProperties": False, "required": ["goals"], "properties": {"goals": GOALS_SCHEMA}},
        handler=_plan_rearrangement)


# ------------------------------------------------------------------ reserved interfaces (specification only)

WORLD_MODEL_PREDICT = {
    "name": "world_model_predict", "status": "reserved, not implemented in AG001",
    "input_schema": {"type": "object", "required": ["scene_belief", "candidate_actions", "horizon"], "properties": {
        "scene_belief": {"type": "object", "description": "the agent's observed world_state, with per-object confidence and visibility"},
        "candidate_actions": {"type": "array", "description": "plan documents (plan_check.PLAN_FORMAT) to compare"},
        "horizon": {"type": "integer", "minimum": 1}}},
    "output": {"per_candidate": [{"predicted_states": "list of world_state", "success_probability": "float", "failure_modes": "list of {step, code, probability}",
                                  "visibility_changes": "list", "uncertainty": "per-object dispersion"}]},
    "envelope": "as every tool: status, output, error, latency_ms, cost_usd, artifacts"}

RL_POLICY_SUGGEST = {
    "name": "rl_policy_suggest", "status": "reserved, not implemented in AG001",
    "input_schema": {"type": "object", "required": ["observation", "available_tools"], "properties": {
        "observation": {"type": "object", "description": "the trajectory step observation (see trajectory_steps)"},
        "available_tools": {"type": "array", "items": {"type": "string"}}}},
    "output": {"suggestions": [{"tool": "str", "arguments": "object", "score": "float"}]},
    "envelope": "as every tool"}


# ------------------------------------------------------------------ RL-compatible view of a recorded episode

def trajectory_steps(events: list[dict], reward_success: float = 1.0) -> list[dict]:
    """One row per tool call of a traced episode (trace.Tracer events), in the form
    {observation, available_tools, selected_tool, tool_arguments, tool_result, cost, reward, done}.
    observation: the world_state the model had been shown when it chose the call. cost: model latency of the turn
    (attributed to its first call), tool latency and API cost. reward: 0 until the last step, which carries the
    episode outcome. Derived from the trace only; nothing is re-run."""
    start = next((e for e in events if e["event"] == "episode_start"), {})
    tools = start.get("available_tools") or []
    shown = start.get("state")
    steps, pending, turn_latency = [], {}, 0.0
    for e in events:
        if e["event"] == "llm_turn":
            turn_latency = e.get("latency_s") or 0.0
        elif e["event"] == "tool_call":
            pending[e["call_id"]] = {"observation": shown, "available_tools": tools, "selected_tool": e["name"], "tool_arguments": e.get("args"),
                                     "cost": {"llm_latency_s": turn_latency, "tool_latency_ms": None, "api_cost_usd": None}}
            turn_latency = 0.0
        elif e["event"] == "agent_tool":
            p = pending.get(e["call_id"])
            if p:
                p["cost"].update({"tool_latency_ms": e["result"].get("latency_ms"), "api_cost_usd": e["result"].get("cost_usd")})
                p["tool_envelope"] = e["result"]
        elif e["event"] == "tool_result":
            p = pending.pop(e["call_id"], None)
            if p:
                p.update({"tool_result": {"ok": e.get("ok"), "error": e.get("error"), **({"tool": p.pop("tool_envelope")} if "tool_envelope" in p else {})}, "reward": 0.0, "done": False})
                steps.append(p)
                if e.get("world_state") is not None:
                    shown = e["world_state"]
    end = next((e for e in events if e["event"] == "episode_end"), None)
    if steps and end is not None:
        steps[-1]["done"] = True
        steps[-1]["reward"] = reward_success if end["result"]["success"] else 0.0
    return steps
