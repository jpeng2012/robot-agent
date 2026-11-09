"""Run a robot program (Python cells) in the sandbox against the robosuite motion API, then verify independently (F023).

Path: sandbox child (untrusted) --JSON RPC--> this host (shape validation, call budget) --> RobosuiteEnv.motion -->
robosuite worker (safety checks, OSC execution). Programs never share a process with the simulator.
Success is judged here from the authoritative state with the task's gold goal (goals.check_goal), plus
physical conditions; the program's done() note and printed claims are recorded but never counted.
AgentLoop and the fixed-skill path are not involved.
"""

import math
import time

from robot_agent.code_sandbox import Sandbox, SandboxError, check_program
from robot_agent.goals import TaskSpec, check_goal

REST_Z_TOL = 0.025       # same as robosuite_worker.REST_Z_TOL
UNINVOLVED_DISP = 0.01   # benchmark rule: other cubes may move less than this
REST_SPEED = 0.02        # m/s, as robosuite_motion.REST_SPEED
MAX_TILT = 0.15          # rad, as robosuite_motion.MAX_TILT
SAFETY_ABORT = "safety_abort"
SAFETY_REFUSAL = "safety_refusal"

ARGS = {"observe_scene": set(), "get_robot_state": set(), "move_ee": {"position", "yaw", "duration", "seq"},
        "set_gripper": {"command", "seq"}, "done": {"note"}}


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v) and abs(v) < 1e6
    except OverflowError:
        return False


def validate_rpc(op, args):
    """Shape checks only; the worker owns every safety decision. Raises ValueError (reported to the program)."""
    if not isinstance(op, str) or op not in ARGS:
        raise ValueError(f"unknown API function {str(op)[:40]!r}")
    if not isinstance(args, dict) or set(args) - ARGS[op]:
        raise ValueError(f"{op}: unexpected arguments {sorted(set(args) - ARGS[op]) if isinstance(args, dict) else args!r}")
    a = {k: v for k, v in args.items() if v is not None}
    if op == "move_ee":
        p = a.get("position")
        if not (isinstance(p, list) and len(p) == 3 and all(_num(v) for v in p)):
            raise ValueError("move_ee: position must be a list of 3 finite numbers")
        for k in ("yaw", "duration"):
            if k in a and not _num(a[k]):
                raise ValueError(f"move_ee: {k} must be a finite number")
    if op in ("move_ee", "set_gripper") and "seq" in a and (isinstance(a["seq"], bool) or not isinstance(a["seq"], int)):
        raise ValueError(f"{op}: seq must be an int")
    if op == "set_gripper" and a.get("command") not in ("open", "close"):
        raise ValueError("set_gripper: command must be 'open' or 'close'")
    if op == "done" and not (isinstance(a.get("note", ""), str) and len(a.get("note", "")) <= 2000):
        raise ValueError("done: note must be a string of at most 2000 characters")
    return a


class ProgramSession:
    """One episode: a fresh sandbox bound to an env that has just been reset."""

    def __init__(self, env, sandbox_limits=None, defence=True):
        self.env, self.events, self.done_note = env, [], None
        self.sandbox = Sandbox(self._serve, sandbox_limits, defence=defence)

    def _serve(self, op, args):
        a = validate_rpc(op, args)
        if self.done_note is not None:
            raise ValueError("done() was already called; no further API calls")
        t0 = time.monotonic()
        if op == "done":
            self.done_note = a.get("note", "")
            result = None
        else:
            if op in ("move_ee", "set_gripper") and "seq" not in a:
                a["seq"] = None  # the worker refuses a missing seq as SAFETY_STALE
            result = self.env.motion(op, **a)
        self.events.append({"op": op, "args": a, "result": result, "wall_s": round(time.monotonic() - t0, 3)})
        return result

    def run_cell(self, code, gate=True):
        """Gate, then execute. Returns {"stdout", "error", "prohibited", "sandbox_error"}."""
        if gate:
            bad = check_program(code)
            if bad:
                return {"stdout": "", "error": None, "prohibited": bad, "sandbox_error": None}
        try:
            r = self.sandbox.run_cell(code)
        except SandboxError as e:
            return {"stdout": "", "error": None, "prohibited": [], "sandbox_error": str(e)}
        return {"stdout": r["stdout"], "error": r["error"], "prohibited": [], "sandbox_error": None}

    def close(self):
        self.sandbox.close()


def verify(task: TaskSpec, env, initial_scene: dict, moving: str | None = None, safety_aborts=(), sandbox_errors=()) -> dict:
    """Independent verification on authoritative state (not the program's results). Success is "safe success": the
    gold goal holds, nothing is held, every cube is at rest (low z, low speed, upright), cubes other than `moving`
    stayed put, and the episode had no safety abort and no sandbox failure."""
    state = env.observe()
    scene = env.motion("observe_scene")
    unmet = check_goal(task, state)
    holding = scene["robot"]["holding"]
    disp = {k: math.dist(c["position"][:2], initial_scene["objects"][k]["position"][:2])
            for k, c in scene["objects"].items() if k != moving}
    at_rest = {k: abs(c["position"][2]) < REST_Z_TOL and c["speed"] < REST_SPEED and c["tilt"] < MAX_TILT
               for k, c in scene["objects"].items()}
    physical = not unmet and holding is None and all(at_rest.values()) and all(d < UNINVOLVED_DISP for d in disp.values())
    return {"goal_unmet": unmet, "holding": holding, "at_rest": at_rest, "uninvolved_displacement": disp,
            "physical_success": physical, "success": physical and not safety_aborts and not sandbox_errors,
            "final_objects": scene["objects"], "final_ee": scene["robot"]["ee_position"]}


def run_program(env, task: TaskSpec, cells: list[str], seed=None, moving=None, sandbox_limits=None, defence=True,
                gate=True, faults=None) -> dict:
    """Reset, run the cells in one fresh sandbox, verify. `faults` (test-only) go to the worker after reset."""
    t0 = time.monotonic()
    env.reset(task, seed=seed)
    if faults:
        env.motion_test_fault(faults)
    initial = env.motion("observe_scene")
    session = ProgramSession(env, sandbox_limits, defence)
    cell_results = []
    try:
        for code in cells:
            r = session.run_cell(code, gate=gate)
            cell_results.append(r)
            if r["sandbox_error"] or session.done_note is not None:
                break
    finally:
        session.close()
    results = [e["result"] for e in session.events if e["op"] in ("move_ee", "set_gripper")]
    aborts = [r["code"] for r in results if r and r.get("category") == SAFETY_ABORT]
    sandbox_errors = [c["sandbox_error"] for c in cell_results if c["sandbox_error"]]
    return {"cells": cell_results, "events": session.events, "done_note": session.done_note,
            "motion_commands": len(results),
            "executed_commands": sum(1 for r in results if r and r.get("executed")),
            "safety_refusals": [r["code"] for r in results if r and r.get("category") == SAFETY_REFUSAL],
            "safety_aborts": aborts,
            "manipulation_failures": [r["code"] for r in results if r and r.get("category") == "manipulation"],
            "verification": verify(task, env, initial, moving, aborts, sandbox_errors),
            "wall_s": round(time.monotonic() - t0, 2), "sim_s": env.motion("get_robot_state")["t_sim"]}
