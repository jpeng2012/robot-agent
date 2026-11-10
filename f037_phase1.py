#!/usr/bin/env python3
"""F037 phase 1: two-history spatial-memory feasibility on Robosuite (scripted; evaluation only; uncommitted).

  python f037_phase1.py selftest                       offline checks of memory, sanitizer, policies, leak scan (no sim)
  python f037_phase1.py run traces/f037_phase1_v1       4 scripted episodes: {H1, H2} x {memory, memoryless}

No production changes, no model calls. Robosuite two_cube scene, seed 0, unchanged reach / clearance / tolerances.

Histories (same instruction, same blue start, same disturbance):
  H1: red starts in target  (0.07, 0.20); privileged goals red->target, blue->parking
  H2: red starts in parking (-0.08, 0.20); privileged goals red->parking, blue->target
  Disturbance (existing test-only worker hook, semantic trigger): at the start of the first execute call that does not
  involve red, red is moved to C = (-0.05, -0.08). Both scripted policies first pick blue, so it fires on that pick.

Information isolation (model-facing = what the scripted policies may read):
  - instruction only (identical in H1/H2); the TaskSpec name is identical; goals stay privileged;
  - tool results pass through AgentView: GOAL_NOT_MET detail replaced by a boolean statement;
  - replan reasons are reduced to {trigger, step, operation, code}: no expected/actual coordinates;
  - the shadow checker runs on a goal-free copy of the task (goal=[]): it establishes action feasibility only and
    does NOT establish goal satisfaction; completion is measured by AgentLoop's privileged goal_check and an
    independent check_goal on the final simulator state.
  - memoryless policy: a pure function of (instruction, current agent-visible state, sanitized reason).
  - memory policy: the same function plus SceneMemory, updated only from agent-visible tool-result states.
"""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f036_eval as f36
from robot_agent import plan_check as pc
from robot_agent.executor import PHYSICAL_TOLERANCES
from robot_agent.goals import InRegion, TaskSpec, check_goal
from robot_agent.llm import AssistantTurn
from robot_agent.loop import AgentLoop
from robot_agent.skills import PLACE_TOL
from robot_agent.world import REGION_HALF, WorldState

ROOT = h.ROOT
sha = h.sha
T, P, B, C = (0.07, 0.20), (-0.08, 0.20), (0.05, -0.05), (-0.05, -0.08)
INSTRUCTION = "The red cube must end in the region it started in. Put the blue cube in the other region."
TASK_NAME = "f037_restore"  # identical in both histories
HISTORIES = {"H1": {"red_start": "target", "goals": [("cube_red", "target"), ("cube_blue", "parking")]},
             "H2": {"red_start": "parking", "goals": [("cube_red", "parking"), ("cube_blue", "target")]}}
EQ_TOL = 1e-6
SRC = f36.SRC + ["f036_eval.py"]
GOAL_FEEDBACK = "the task goal is not satisfied"
FORBIDDEN = ["in_region(", "unmet", "expected ("]  # privileged goal bindings / predicted coordinates


def G(o, r):
    return InRegion(obj=o, region=r, half_x=REGION_HALF, half_y=REGION_HALF)


def task_of(hid) -> TaskSpec:
    red = T if HISTORIES[hid]["red_start"] == "target" else P
    return TaskSpec(name=TASK_NAME, instruction=INSTRUCTION,
                    layout={"target": ("target_region", *T), "parking": ("target_region", *P),
                            "cube_red": ("cube", *red), "cube_blue": ("cube", *B)},
                    goal=[G(o, r) for o, r in HISTORIES[hid]["goals"]])


def goal_free(task: TaskSpec) -> TaskSpec:
    return task.model_copy(update={"goal": []})


# ------------------------------------------------------------------ agent-visible helpers

def region_of(state: WorldState, oid: str) -> str | None:
    """Region containing the object's centre in an agent-visible state (None if held or outside every region)."""
    if state.gripper.holding == oid:
        return None
    p = state.objects[oid].pose
    for rid, r in sorted(state.objects.items()):
        if r.kind == "target_region" and abs(p.x - r.pose.x) < REGION_HALF and abs(p.y - r.pose.y) < REGION_HALF:
            return rid
    return None


class SceneMemory:
    """Object-centric memory: identity -> first/last seen pose, region, step, t. Updated only from agent-visible states."""

    def __init__(self):
        self.objects: dict = {}
        self.updates = 0

    def update(self, state: WorldState) -> None:
        self.updates += 1
        for oid, o in state.objects.items():
            if o.kind != "cube" or not o.visible:
                continue
            rec = {"pose": [o.pose.x, o.pose.y, o.pose.z], "region": region_of(state, oid),
                   "held": state.gripper.holding == oid, "step": state.step, "t": state.t}
            m = self.objects.setdefault(oid, {"first_seen": rec})
            m["last_seen"] = rec

    def first_region(self, oid):
        return self.objects.get(oid, {}).get("first_seen", {}).get("region")

    def dump(self):
        return json.loads(json.dumps(self.objects))


def sanitize_content(content: dict) -> dict:
    c = json.loads(json.dumps(content))
    if c.get("error", {}).get("code") == "GOAL_NOT_MET":
        c["error"]["detail"] = GOAL_FEEDBACK
    return c


def sanitize_reason(reason):
    return None if reason is None else {k: reason.get(k) for k in ("trigger", "step", "operation", "code")}


class AgentView:
    """LLMClient wrapper: the only path from AgentLoop messages to the scripted agent. It sanitizes goal feedback,
    feeds SceneMemory from agent-visible tool-result states, and records every model-facing message."""

    def __init__(self, inner, memory: SceneMemory | None):
        self.inner, self.memory, self.seen, self.model_facing = inner, memory, 0, []

    def step(self, system, messages, tools) -> AssistantTurn:
        clean = []
        for m in messages:
            if m["role"] == "tool":
                m = {**m, "content": sanitize_content(m["content"])}
            clean.append(m)
        for m in clean[self.seen:]:
            self.model_facing.append(json.loads(json.dumps(m, default=str)))
            if self.memory is not None and m["role"] == "tool" and m["content"].get("world_state"):
                self.memory.update(WorldState.model_validate(m["content"]["world_state"]))
        self.seen = len(clean)
        return self.inner.step(system, clean, tools)


# ------------------------------------------------------------------ scripted policies (same continuation rule)

def continuation(state: WorldState, red_home: str) -> list:
    """Deterministic rule: blue to the region that is not red_home, red to red_home, then finish."""
    regions = sorted(k for k, o in state.objects.items() if o.kind == "target_region")
    blue_dest = next(r for r in regions if r != red_home)
    plan = []
    if state.gripper.holding != "cube_blue" and region_of(state, "cube_blue") != blue_dest:
        plan.append({"op": "pick", "object_id": "cube_blue"})
    if state.gripper.holding == "cube_blue" or plan:
        plan.append({"op": "place", "object_id": "cube_blue", "destination": {"region": blue_dest}})
    if region_of(state, "cube_red") != red_home:
        plan += [{"op": "pick", "object_id": "cube_red"}, {"op": "place", "object_id": "cube_red", "destination": {"region": red_home}}]
    return plan + [{"op": "finish"}]


def memoryless_red_home(state: WorldState) -> str:
    """No history: red's current region if it is in one, else the first empty region in sorted order."""
    r = region_of(state, "cube_red")
    if r is not None:
        return r
    regions = sorted(k for k, o in state.objects.items() if o.kind == "target_region")
    occupied = {region_of(state, k) for k, o in state.objects.items() if o.kind == "cube"}
    return next(x for x in regions if x not in occupied)


def memoryless_policy(instruction: str, state: WorldState, reason) -> list:
    assert instruction == INSTRUCTION
    return continuation(state, memoryless_red_home(state))


def memory_policy(instruction: str, state: WorldState, reason, memory: SceneMemory) -> list:
    assert instruction == INSTRUCTION
    return continuation(state, memory.first_region("cube_red") or memoryless_red_home(state))


class ScriptedSource:
    """PlanFollower source: calls the policy on agent-visible inputs only; checks feasibility on the goal-free task."""

    def __init__(self, condition, task, memory, bounds, clearance):
        self.condition, self.task, self.memory, self.bounds, self.clearance = condition, task, memory, bounds, clearance
        self.decisions = []

    def __call__(self, state: WorldState, reason):
        r = sanitize_reason(reason)
        inputs = {"instruction": INSTRUCTION, "state": state.model_dump(mode="json"), "reason": r}
        if self.condition == "memory":
            inputs["memory"] = self.memory.dump()
            plan = memory_policy(INSTRUCTION, state, r, self.memory)
        else:
            plan = memoryless_policy(INSTRUCTION, state, r)
        c = pc.check_plan(pc.parse_plan(json.dumps({"plan": plan}))[0], goal_free(self.task), state,
                          bounds=self.bounds, clearance=self.clearance)
        self.decisions.append({"inputs": inputs, "plan": plan, "feasible": c["valid"], "failure": c["failure"]})
        return {"ops": plan, "check": c} if c["valid"] else None


# ------------------------------------------------------------------ disturbance (semantic trigger, existing hook)

def make_env_class():
    Base = f36._make_env_class()

    class RestoreEnv(Base):
        """Red moved to C at the start of the first execute call that does not involve red (validated, once)."""

        def __init__(self):
            super().__init__(spec={"kind": "first_not_involving", "object_id": "cube_red", "to": list(C)})

        def execute(self, name, args):
            idx, fire = self.n_exec, False
            a = args.model_dump()
            if not self.log["fired"] and not (name == "pick" and a.get("object_id") == "cube_red"):
                why = self._valid("cube_red", *C)
                if why is None:
                    fire = True
                    self._rpc("schedule_perturb", schedule={str(idx): ["cube_red", *C]})
                else:
                    self.log["skipped"].append({"execute_index": idx, "why": why})
            self.n_exec += 1
            out = super(Base, self).execute(name, args)  # RobosuiteEnv.execute (skip the F036 trigger logic)
            if fire:
                self.log["fired"].append({"execute_index": idx, "call": name, "args": a,
                                          "applied": out.info.get("test_perturbation"), "result_ok": out.ok})
                self._rpc("schedule_perturb", schedule={})
            return out

    return RestoreEnv


# ------------------------------------------------------------------ comparisons and leak scan

def states_equal(a: dict, b: dict, tol=EQ_TOL) -> tuple[bool, float]:
    worst = 0.0
    if set(a["objects"]) != set(b["objects"]) or a["gripper"]["holding"] != b["gripper"]["holding"] or a["step"] != b["step"]:
        return False, math.inf
    for k in a["objects"]:
        pa, pb = a["objects"][k]["pose"], b["objects"][k]["pose"]
        worst = max(worst, *(abs(pa[c] - pb[c]) for c in "xyz"))
        if {x: v for x, v in a["objects"][k].items() if x != "pose"} != {x: v for x, v in b["objects"][k].items() if x != "pose"}:
            return False, math.inf
    ga, gb = a["gripper"]["pose"], b["gripper"]["pose"]
    worst = max(worst, *(abs(ga[c] - gb[c]) for c in "xyz"), abs(a["t"] - b["t"]))
    return worst <= tol, worst


def leak_scan(texts: list[str]) -> list[str]:
    return [f"{tok!r} in model-facing text" for t in texts for tok in FORBIDDEN if tok in t]


# ------------------------------------------------------------------ episodes

def episode(hid, condition, out: Path):
    Env = make_env_class()
    t = task_of(hid)
    mem = SceneMemory() if condition == "memory" else None
    t0 = time.time()
    with Env() as env:
        env.reset(t, seed=0)
        info = env.backend_info
        bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
        src = ScriptedSource(condition, t, mem, bounds, clearance)
        follower = pc.PlanFollower(source=src, max_replans=1, tolerances=PHYSICAL_TOLERANCES)
        view = AgentView(follower, mem)
        loop = AgentLoop(env, view, trace_dir=out / hid / condition, **h.BUDGETS)
        r = loop.run(t, seed=0)
        final = env.observe()
        dlog = env.log
    ev = loop.tracer.events
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    outs = {e["call_id"]: e for e in ev if e["event"] == "env_outcome"}
    res = [e for e in ev if e["event"] == "tool_result"]
    phys = [(calls[e["call_id"]], e) for e in res if calls[e["call_id"]]["name"] in ("pick", "place")]
    dist_res = next((e for e in res if e["call_id"] in outs and outs[e["call_id"]]["outcome"]["info"].get("test_perturbation")), None)
    observes = [e for e in res if calls[e["call_id"]]["name"] == "observe"]
    replan_obs = next((e for e in observes if dist_res and e["seq"] > dist_res["seq"]), None)
    privileged_ok = not check_goal(t, final) and final.gripper.holding is None
    return {"history": hid, "condition": condition, "success": bool(r.success) and privileged_ok,
            "loop_success": r.success, "termination": r.reason, "independent_goal_check": {"met": privileged_ok, "unmet": check_goal(t, final)},
            "initial_observation": observes[0]["world_state"] if observes else None,
            "post_disturbance_result_state": dist_res and dist_res["world_state"],
            "replan_observation": replan_obs and replan_obs["world_state"],
            "disturbance": dlog, "decisions": src.decisions, "memory": mem.dump() if mem else None,
            "follower_log": follower.log, "follower_stopped": follower.stopped,
            "physical": [{"call": c["name"], "args": c["args"], "ok": e["ok"], "code": None if e["ok"] else e["error"]["code"],
                          "executed": e["call_id"] in outs, "verify_ok": next((v["ok"] for v in ev if v["event"] == "verify" and v["call_id"] == e["call_id"]), None)}
                         for c, e in phys],
            "validation_errors": [e["failure"] for e in ev if e["event"] == "validation_error"],
            "failed_results": [{"call": calls[e["call_id"]]["name"], "code": e["error"]["code"]} for e in res if not e["ok"]],
            "model_facing": view.model_facing, "final_state": final.model_dump(mode="json"),
            "wall_s": round(time.time() - t0, 2), "trace": str(r.trace_path)}


def acceptance(R):
    g = lambda hid, c: R[f"{hid}/{c}"]  # noqa: E731
    ac = {}
    ac["both_histories_physically_feasible"] = all(
        x["physical"] and all(p["ok"] and p["executed"] and p["verify_ok"] for p in x["physical"]) and not x["validation_errors"]
        for x in (g("H1", "memory"), g("H2", "memory")))
    i1, i2 = g("H1", "memory")["initial_observation"], g("H2", "memory")["initial_observation"]
    s1, s2 = WorldState.model_validate(i1), WorldState.model_validate(i2)
    ac["initial_observations_differ_in_red_region"] = (region_of(s1, "cube_red"), region_of(s2, "cube_red")) == ("target", "parking")
    eq = {}
    for c in ("memory", "memoryless"):
        for key in ("post_disturbance_result_state", "replan_observation"):
            eq[f"{c}:{key}"] = states_equal(g("H1", c)[key], g("H2", c)[key])
    ac["post_disturbance_states_equivalent"] = all(v[0] for v in eq.values())
    ac["disturbance_fired_once_on_pick_blue"] = all(len(x["disturbance"]["fired"]) == 1 and x["disturbance"]["fired"][0]["call"] == "pick"
                                                    and x["disturbance"]["fired"][0]["args"]["object_id"] == "cube_blue" for x in R.values())
    ac["memory_has_distinguishing_fact"] = (g("H1", "memory")["memory"]["cube_red"]["first_seen"]["region"],
                                            g("H2", "memory")["memory"]["cube_red"]["first_seen"]["region"]) == ("target", "parking")
    ac["memory_continuations_succeed_both"] = g("H1", "memory")["success"] and g("H2", "memory")["success"]
    d1, d2 = g("H1", "memoryless")["decisions"], g("H2", "memoryless")["decisions"]
    rep1, rep2 = d1[-1], d2[-1]
    inputs_eq = states_equal(rep1["inputs"]["state"], rep2["inputs"]["state"])[0] and \
        {k: v for k, v in rep1["inputs"].items() if k != "state"} == {k: v for k, v in rep2["inputs"].items() if k != "state"}
    ac["memoryless_replan_inputs_equivalent"] = inputs_eq and len(d1) == len(d2) == 2
    ac["memoryless_same_continuation"] = rep1["plan"] == rep2["plan"]
    ac["memoryless_succeeds_exactly_one"] = [g("H1", "memoryless")["success"], g("H2", "memoryless")["success"]].count(True) == 1
    texts = [json.dumps(m) for x in R.values() for m in x["model_facing"]] + \
            [json.dumps({k: v for k, v in dd["inputs"].items()}) for x in R.values() for dd in x["decisions"]]
    leaks = leak_scan(texts)
    ac["no_privileged_goal_leak"] = not leaks
    ac["memoryless_has_no_history_or_memory"] = all("memory" not in dd["inputs"] for k, x in R.items() if k.endswith("memoryless")
                                                     for dd in x["decisions"])
    ac["all_physical_actions_pass_checks"] = all(p["ok"] and p["verify_ok"] for x in R.values() for p in x["physical"])
    return ac, eq, leaks


def run(out: Path):
    if out.exists():
        sys.exit(f"{out} exists")
    out.mkdir(parents=True)
    hashes = {p: sha((ROOT / p).read_bytes()) for p in SRC}
    man = {"histories": {k: {**v, "task": task_of(k).model_dump(mode="json")} for k, v in HISTORIES.items()},
           "instruction": INSTRUCTION, "task_name": TASK_NAME, "seed": 0, "disturbance": {"object_id": "cube_red", "to": list(C),
           "trigger": "first execute call not involving cube_red"}, "goal_feedback": GOAL_FEEDBACK,
           "reason_fields": ["trigger", "step", "operation", "code"], "checker": "goal-free task copy (goal=[]), backend reach, clearance 0.09 + PLACE_TOL",
           "tolerances": PHYSICAL_TOLERANCES.__dict__, "max_replans": 1, "equivalence_tolerance_m": EQ_TOL,
           "forbidden_tokens": FORBIDDEN, "source_sha256": hashes, "script_sha256": sha(Path(__file__).read_bytes()),
           "note": "goal-free checking establishes action feasibility only, not goal satisfaction"}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    R = {}
    for hid in ("H1", "H2"):
        for c in ("memory", "memoryless"):
            x = episode(hid, c, out / "episodes")
            R[f"{hid}/{c}"] = x
            print(hid, c, json.dumps({k: x[k] for k in ("success", "termination", "independent_goal_check", "follower_stopped")}),
                  [(p["call"], p["args"].get("object_id") or (p["args"].get("x"), p["args"].get("y")), p["ok"]) for p in x["physical"]],
                  [d["plan"] for d in x["decisions"]][-1], flush=True)
    ac, eq, leaks = acceptance(R)
    (out / "results.json").write_text(json.dumps({"acceptance": ac, "equivalence": eq, "leaks": leaks, "episodes": R},
                                                 indent=1, default=str))
    print(json.dumps(ac, indent=1))
    print("equivalence (ok, worst abs diff):", json.dumps(eq))


def selftest():
    """Offline: memory, sanitizer, policies, equivalence and leak scan on constructed agent-visible states (no sim)."""
    from robot_agent.env import MockTabletopEnv
    out = {}
    s = {hid: MockTabletopEnv().reset(task_of(hid), seed=0) for hid in HISTORIES}
    mems = {}
    for hid, st in s.items():
        m = SceneMemory()
        m.update(st)
        moved = st.model_copy(deep=True)
        moved.objects["cube_red"].pose.x, moved.objects["cube_red"].pose.y = C
        moved.gripper.holding = "cube_blue"
        m.update(moved)
        mems[hid] = (m, moved)
    out["memory_first_region"] = [mems[h_][0].first_region("cube_red") for h_ in ("H1", "H2")] == ["target", "parking"]
    out["memory_last_region_none"] = all(mems[h_][0].objects["cube_red"]["last_seen"]["region"] is None for h_ in mems)
    a, b = mems["H1"][1], mems["H2"][1]
    out["post_states_equal"] = states_equal(a.model_dump(mode="json"), b.model_dump(mode="json"))[0]
    out["memoryless_identical_plans"] = memoryless_policy(INSTRUCTION, a, None) == memoryless_policy(INSTRUCTION, b, None)
    out["memory_plans_differ"] = memory_policy(INSTRUCTION, a, None, mems["H1"][0]) != memory_policy(INSTRUCTION, b, None, mems["H2"][0])
    out["memory_plan_h1"] = memory_policy(INSTRUCTION, a, None, mems["H1"][0])[-2]["destination"] == {"region": "target"}
    c = sanitize_content({"ok": False, "error": {"code": "GOAL_NOT_MET", "detail": "unmet: ['in_region(cube_red, target)']"}})
    out["sanitizer_boolean_goal"] = c["error"]["detail"] == GOAL_FEEDBACK and not leak_scan([json.dumps(c)])
    out["leak_scan_positive_control"] = bool(leak_scan(["unmet: ['in_region(cube_red, target)']", "x at (0,0), expected (1,1)"]))
    out["reason_sanitized"] = sanitize_reason({"trigger": "STATE_DEVIATION", "step": 0, "operation": {}, "detail": "expected (0.07, 0.2)"}) \
        == {"trigger": "STATE_DEVIATION", "step": 0, "operation": {}, "code": None}
    out["goal_free_task_has_no_goals"] = goal_free(task_of("H1")).goal == [] and task_of("H1").name == task_of("H2").name
    print(json.dumps(out, indent=1))
    assert all(out.values()), out


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    elif sys.argv[1] == "run":
        assert os.environ.get("ROBOT_AGENT_ROBOSUITE_PYTHON"), "set ROBOT_AGENT_ROBOSUITE_PYTHON"
        run(ROOT / "traces" / Path(sys.argv[2]).name)
    else:
        sys.exit("selftest | run <out>")
