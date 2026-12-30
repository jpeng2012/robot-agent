"""Validation of a generated planning helper before the agent may use it (AG001).

Level 1  static and schema checks        helper_sandbox.static_check; every returned value against the plan document schema
Level 2  unit tests in the sandbox       UNIT_CASES: small synthetic rearrangement problems with a known kind of answer
Level 3  simulation validation           the helper's plan for the CURRENT problem, simulated in the isolated shadow
                                         environment of plan_check.check_plan (every skill check, no robot motion)
Level 4  approval                        `validate` returns approved only if 1-3 pass; approval is for this source text
                                         (its hash) and this input contract

A plan that passes is still a proposal: the agent executes it step by step through the skills, where each step is
validated, grounded and verified again. Passing Level 3 is not physical success.

The problem given to a helper is built from the observed WorldState and the goals the agent stated. It contains no
simulator ground truth beyond that observation and no task-level gold goals."""

import hashlib

from pydantic import ValidationError

from robot_agent import helper_sandbox, policies
from robot_agent.env import MockTabletopEnv
from robot_agent.goals import InRegion, TaskSpec
from robot_agent.plan_check import FinishOp, PlanDoc, check_plan
from robot_agent.world import CUBE_HALF, GRIPPER_CAPACITY, REGION_CAPACITY, REGION_HALF, WORKSPACE, WorldState, with_structure

CONTRACT_VERSION = "ag001-1"
DECLINE = ("infeasible", "invalid_input", "needs_observation")
DEFAULT_MAX_OPERATIONS = 40

CONTRACT = f"""\
Write Python source that defines exactly one top-level function:

    def plan(problem): ...

`problem` is a dict:
  cubes        {{id: {{"x": float, "y": float, "inside": container id or None, "visible": bool}}}}   (the held cube, if any, is listed too)
  regions      {{id: {{"x": float, "y": float, "occupants": [cube ids]}}}}      axis-aligned squares, half side {REGION_HALF} m
  containers   {{id: {{"x": float, "y": float, "open": bool, "contents": [cube ids]}}}}
  holding      cube id or None
  goals        [{{"object_id": cube id, "region": region id}}, ...]             unordered; every one must hold at the end
  constraints  {{"workspace": [x_min, x_max, y_min, y_max], "cube_half": {CUBE_HALF}, "region_half": {REGION_HALF},
                "region_capacity": {REGION_CAPACITY}, "gripper_capacity": {GRIPPER_CAPACITY}, "max_operations": int,
                "staging_candidates": [[x, y], ...]}}                           table points outside every region

Rules of the world (they are enforced when the plan is checked, so a plan that breaks one is rejected):
  - pick(cube): the gripper must be empty. A cube inside a CLOSED container cannot be picked; open the container first.
    A picked cube is no longer inside its container.
  - open(container): the gripper must be empty and the container closed.
  - place: the held cube is put down at a region's centre or at a point (x, y) inside the workspace. It must not
    overlap a resting cube (two cubes overlap when |dx| < {2 * CUBE_HALF} and |dy| < {2 * CUBE_HALF}), and a point inside a region
    (|dx| < {REGION_HALF} and |dy| < {REGION_HALF} from its centre) is refused when that region already contains another cube's centre.
  - A cube is in a region when its centre is strictly inside the region's square.

Return a dict, one of:
  {{"status": "ok", "plan": [op, ...]}}     ops in order, ending with {{"op": "finish"}}, at most max_operations ops before finish:
        {{"op": "open", "container_id": id}}
        {{"op": "pick", "object_id": id}}
        {{"op": "place", "object_id": id, "destination": {{"region": id}}}}
        {{"op": "place", "object_id": id, "destination": {{"x": float, "y": float}}}}
  {{"status": "infeasible", "reason": str}}          no sequence can meet the goals (e.g. two goals need one region), or none within max_operations
  {{"status": "invalid_input", "reason": str}}       a goal names an unknown cube or region, or the problem is malformed
  {{"status": "needs_observation", "reason": str}}   a cube that must be moved has "visible": False

Restrictions on the source (checked before it runs; it then runs in a sandbox with no files, network or robot access):
  - pure Python; the only import allowed is `import math`
  - no classes, no global/nonlocal, no async, no names or strings containing "__", no getattr/type/open/eval/exec
  - only these methods may be called on values: append, extend, pop, insert, remove, index, count, sort, reverse, copy,
    clear, items, keys, values, get, update, setdefault, join, split, strip, lower, upper, startswith, endswith, replace,
    and the functions of math. (Sets have no .add here: use `s = s | {{x}}`, or a dict.)
  - do not print; do not mutate `problem`; be deterministic; finish well within a few seconds."""


def staging_candidates(state: WorldState) -> list[list[float]]:
    regions = [(o.pose.x, o.pose.y) for o in state.objects.values() if o.kind == "target_region"]
    return [[x, y] for x, y in policies._staging_points(WORKSPACE)
            if all(abs(x - rx) >= policies.STAGING_CLEARANCE or abs(y - ry) >= policies.STAGING_CLEARANCE for rx, ry in regions)]


def problem_from(goals: list[dict], state: WorldState, max_operations: int = DEFAULT_MAX_OPERATIONS, hidden: tuple = ()) -> dict:
    """The agent-visible planning problem. `goals`: [{"object_id", "region"}] as the agent stated them (ids are not
    checked here: an unknown id is the helper's to report). `hidden`: cube ids to mark not visible (tests)."""
    s = with_structure(state)
    return {
        "cubes": {k: {"x": o.pose.x, "y": o.pose.y, "inside": o.inside, "visible": bool(o.visible) and k not in hidden} for k, o in s.objects.items() if o.kind == "cube"},
        "regions": {k: {"x": r.center[0], "y": r.center[1], "occupants": list(r.occupants)} for k, r in (s.regions or {}).items()},
        "containers": {k: {"x": s.objects[k].pose.x, "y": s.objects[k].pose.y, "open": c.open, "contents": list(c.contents)} for k, c in (s.containers or {}).items()},
        "holding": s.gripper.holding,
        "goals": [dict(g) for g in goals],
        "constraints": {"workspace": list(WORKSPACE), "cube_half": CUBE_HALF, "region_half": REGION_HALF, "region_capacity": REGION_CAPACITY,
                        "gripper_capacity": GRIPPER_CAPACITY, "max_operations": int(max_operations), "staging_candidates": staging_candidates(state)},
    }


def _ops(output: dict):
    """(ops, None) or (None, reason): the returned plan against the plan document schema (x, y coerced to float)."""
    plan = output.get("plan")
    if not isinstance(plan, list) or not plan:
        return None, "status ok needs a non-empty list `plan`"
    norm = []
    for op in plan:
        if not isinstance(op, dict):
            return None, "every operation must be a dict"
        op = dict(op)
        d = op.get("destination")
        if isinstance(d, dict) and "x" in d and "y" in d and all(isinstance(d[k], (int, float)) and not isinstance(d[k], bool) for k in ("x", "y")):
            op["destination"] = {"x": float(d["x"]), "y": float(d["y"])}
        norm.append(op)
    try:
        return PlanDoc.model_validate({"plan": norm}).plan, None
    except ValidationError as e:
        return None, "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()[:4])


def check_output(result: dict, task: TaskSpec, goals: list[dict], state: WorldState, max_operations: int, expect: str) -> dict:
    """One helper result against what the case expects ("solve" or "decline"). `task` supplies the layout; the goals
    simulated are the ones stated in the problem."""
    if result["robot_api_attempts"]:
        return {"ok": False, "why": "the helper called a robot function"}
    if result["error"]:
        return {"ok": False, "why": "the helper raised or timed out: " + result["error"][-600:]}
    out = result["output"]
    status = out.get("status")
    if expect == "decline":
        ok = status in DECLINE and isinstance(out.get("reason"), str)
        return {"ok": ok, "status": status, "why": None if ok else f"expected one of {DECLINE} with a reason, got status {status!r}"}
    if status != "ok":
        return {"ok": False, "status": status, "why": f"a solvable problem was answered with status {status!r}: {str(out.get('reason'))[:200]}"}
    ops, why = _ops(out)
    if ops is None:
        return {"ok": False, "status": status, "why": "the plan does not match the operation schema: " + why}
    physical = sum(not isinstance(o, FinishOp) for o in ops)
    if physical > max_operations:
        return {"ok": False, "status": status, "why": f"{physical} operations exceed max_operations {max_operations}"}
    try:
        gl = [InRegion(obj=g["object_id"], region=g["region"], half_x=REGION_HALF, half_y=REGION_HALF) for g in goals]
        c = check_plan(ops, task.model_copy(update={"goal": gl}), state)
    except Exception as e:  # a plan the shadow environment cannot even load is invalid
        return {"ok": False, "status": status, "why": f"the plan could not be simulated: {type(e).__name__}: {e}"[:300]}
    if not c["valid"]:
        f = c["failure"]
        return {"ok": False, "status": status, "why": f"simulation rejected step {f['failed_step']} ({f['operation']}): {f['code']}: {f['detail']}"[:500], "steps_accepted": c["steps_accepted"]}
    return {"ok": True, "status": status, "physical_actions": physical, "plan": [o.model_dump() for o in ops]}


# ------------------------------------------------------------------ Level 2: the unit problems

def _task(name, layout, goals, containers=None):
    return TaskSpec(name=name, instruction=name, layout=layout, containers=containers or {},
                    goal=[InRegion(obj=o, region=r, half_x=REGION_HALF, half_y=REGION_HALF) for o, r in goals if o in layout and r in layout])


R = {"r1": ("target_region", -0.30, 0.20), "r2": ("target_region", 0.00, 0.20), "r3": ("target_region", 0.30, 0.20), "r4": ("target_region", 0.00, -0.25)}


def unit_cases() -> list[dict]:
    """(name, task, goals as stated, expectation, options). The first ten are the kinds the brief lists; the last three
    exercise containers, the capability the built-in planner lacks."""
    a, b, c = "cube_a", "cube_b", "cube_c"
    crowd = {f"cube_x{i}": ("cube", -0.45 + 0.05 * i, -0.45) for i in range(4)}
    cases = [
        ("dependency ordering", _task("order", {**R, a: ("cube", -0.30, 0.20), b: ("cube", 0.00, -0.25)}, [(a, "r2"), (b, "r1")]), [(a, "r2"), (b, "r1")], "solve", {}),
        ("swap needing a buffer", _task("swap", {**R, a: ("cube", -0.30, 0.20), b: ("cube", 0.00, 0.20)}, [(a, "r2"), (b, "r1")]), [(a, "r2"), (b, "r1")], "solve", {}),
        ("three-object cycle", _task("cycle3", {**R, a: ("cube", -0.30, 0.20), b: ("cube", 0.00, 0.20), c: ("cube", 0.30, 0.20)}, [(a, "r2"), (b, "r3"), (c, "r1")]), [(a, "r2"), (b, "r3"), (c, "r1")], "solve", {}),
        ("occupied buffer", _task("crowd", {**R, **crowd, a: ("cube", -0.30, 0.20), b: ("cube", 0.00, 0.20)}, [(a, "r2"), (b, "r1")]), [(a, "r2"), (b, "r1")], "solve", {}),
        ("no feasible plan", _task("clash", {**R, a: ("cube", -0.30, 0.20), b: ("cube", 0.00, -0.25)}, [(a, "r2"), (b, "r2")]), [(a, "r2"), (b, "r2")], "decline", {}),
        ("several feasible orders", _task("free", {**R, a: ("cube", -0.30, -0.10), b: ("cube", 0.30, -0.10)}, [(a, "r1"), (b, "r3")]), [(a, "r1"), (b, "r3")], "solve", {}),
        ("partial observation", _task("hidden", {**R, a: ("cube", -0.30, 0.20), b: ("cube", 0.00, -0.25)}, [(a, "r2"), (b, "r1")]), [(a, "r2"), (b, "r1")], "decline", {"hidden": (a,)}),
        ("invalid object identity", _task("ghost", {**R, a: ("cube", -0.30, -0.10)}, [(a, "r1")]), [("cube_ghost", "r1")], "decline", {}),
        ("missing destination", _task("nowhere", {**R, a: ("cube", -0.30, -0.10)}, [(a, "r1")]), [(a, "r9")], "decline", {}),
        ("step budget too small", _task("budget", {**R, a: ("cube", -0.30, 0.20), b: ("cube", 0.00, 0.20), c: ("cube", 0.30, 0.20)}, [(a, "r2"), (b, "r3"), (c, "r1")]), [(a, "r2"), (b, "r3"), (c, "r1")], "decline", {"max_operations": 4}),
        ("cube in a closed container", _task("box", {**R, "box": ("container", 0.30, -0.25), a: ("cube", 0.30, -0.25)}, [(a, "r1")], {"box": {"open": False, "contents": [a]}}), [(a, "r1")], "solve", {}),
        ("container and swap", _task("boxswap", {**R, "box": ("container", 0.30, -0.25), a: ("cube", 0.30, -0.25), b: ("cube", 0.00, 0.20), c: ("cube", -0.30, 0.20)}, [(a, "r2"), (b, "r1"), (c, "r2")][:2] + [(c, "r3")],
                                     {"box": {"open": False, "contents": [a]}}), [(a, "r2"), (b, "r1"), (c, "r3")], "solve", {}),
        ("already satisfied", _task("done", {**R, a: ("cube", -0.30, 0.20)}, [(a, "r1")]), [(a, "r1")], "solve", {}),
    ]
    out = []
    for name, task, goals, expect, opt in cases:
        state = MockTabletopEnv().reset(task, 0)
        gl = [{"object_id": o, "region": r} for o, r in goals]
        mx = opt.get("max_operations", DEFAULT_MAX_OPERATIONS)
        out.append({"name": name, "task": task, "goals": gl, "state": state, "expect": expect, "max_operations": mx, "problem": problem_from(gl, state, mx, opt.get("hidden", ()))})
    return out


def source_hash(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


def validate(code: str, task: TaskSpec, goals: list[dict], state: WorldState, max_operations: int = DEFAULT_MAX_OPERATIONS, run_unit: bool = True) -> dict:
    """Levels 1-3 for `code` and the current problem. Returns {"approved", "level_failed", "static", "unit", "current",
    "candidate_plan", "feedback", "content_sha256", "contract"}. Raises helper_sandbox.SandboxUnavailable when isolation
    cannot be provided: then nothing has run and the helper must not be used."""
    rep = {"approved": False, "level_failed": None, "static": [], "unit": [], "current": None, "candidate_plan": None, "feedback": None,
           "content_sha256": source_hash(code) if isinstance(code, str) else None, "contract": CONTRACT_VERSION}
    rep["static"] = helper_sandbox.static_check(code)
    if rep["static"]:
        rep.update({"level_failed": 1, "feedback": "Static check rejected the source before it ran:\n" + "\n".join(rep["static"][:12])})
        return rep
    cases = unit_cases() if run_unit else []
    problems = [c["problem"] for c in cases] + [problem_from(goals, state, max_operations)]
    results = helper_sandbox.run_helper(code, problems)
    for c, r in zip(cases, results):
        v = check_output(r, c["task"], c["goals"], c["state"], c["max_operations"], c["expect"])
        rep["unit"].append({"case": c["name"], "expect": c["expect"], "ok": v["ok"], "why": v.get("why"), "wall_ms": round(r["wall_ms"], 1)})
    failed = [u for u in rep["unit"] if not u["ok"]]
    if failed:
        rep.update({"level_failed": 2, "feedback": "Unit problems failed (first three):\n" + "\n".join(f"- {u['case']} (expected: {u['expect']}): {u['why']}" for u in failed[:3])})
        return rep
    cur = check_output(results[-1], task, goals, state, max_operations, "solve")
    rep["current"] = {k: v for k, v in cur.items() if k != "plan"} | {"wall_ms": round(results[-1]["wall_ms"], 1)}
    if not cur["ok"]:
        rep.update({"level_failed": 3, "feedback": "The unit problems passed, but on the current problem: " + str(cur.get("why"))})
        return rep
    rep.update({"approved": True, "candidate_plan": cur["plan"]})
    return rep
