#!/usr/bin/env python3
"""F038 phase 1: scripted temporal-spatial memory feasibility, "undo the tidy-up" (evaluation only; uncommitted).

  python f038_phase1.py selftest                     offline checks of memory, retrieval, policies, leak scan (no sim)
  python f038_phase1.py run traces/f038_phase1_v1     6 scripted episodes: {H1, H2} x {timeline, firstlast, current}

No production changes, no model calls. Robosuite two_cube scene, seed 0, unchanged reach / clearance / tolerances.

Layout: target T (0.07, 0.20), parking P (-0.08, 0.20); blue starts at B0 (0.00, 0.08) in both histories.
  H1: red starts at A1 = ( 0.12, -0.07)        H2: red starts at A2 = (-0.12, -0.07)
History (scripted HistoryClient, identical operations in both histories, issued through the unchanged AgentLoop):
  step 0 observe | 1 pick blue (test-only hook moves red to S = (0.00, -0.07) at its start; F037 semantic trigger:
  first execute call not involving red) | 2 place blue in parking | 3 pick red | 4 place red in target |
  5 pick blue | 6 place blue at F = (-0.10, 0.06) | observe = continuation point (red in T, blue at F, empty gripper).
Delayed instruction (never read during the history): INSTRUCTION below. Answers: red -> A_h, blue -> S.

Memory conditions (scripted policies; one shared retrieval function over a list of records):
  timeline   per-object transitions (pose change > 5 mm or held change), built only from agent-visible tool results
  firstlast  the F037 SceneMemory (unchanged), i.e. records [first_seen, last_seen] per object
  current    the continuation observation only
  retrieval: red start = the object's record at step 0, if present; red before first pick = its last resting record
  before its first held record, if both are present. An undetermined fact is reported as such and that cube is not
  moved (no fallback coordinate). The determinations and the actual completion are recorded separately.
Isolation: the TaskSpec goal is empty (no goal predicate expresses a free-table pose), so the loop's finish is never
rejected and there is no goal feedback; the checker (feasibility: reach + clearance 0.11) therefore establishes
feasibility only. Completion is the separate privileged outcome check: each cube resting within OUTCOME_TOL of its
answer. Policies read only AgentView-recorded tool results and the instruction.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f036_eval as f36
import f037_phase1 as p1
from robot_agent import plan_check as pc
from robot_agent.executor import PHYSICAL_TOLERANCES
from robot_agent.goals import TaskSpec
from robot_agent.llm import AssistantTurn, call, latest_state
from robot_agent.loop import AgentLoop
from robot_agent.skills import PLACE_TOL
from robot_agent.world import WorldState

ROOT = h.ROOT
sha = h.sha
T, P = (0.07, 0.20), (-0.08, 0.20)
A = {"H1": (0.12, -0.07), "H2": (-0.12, -0.07)}
S, B0, F = (0.00, -0.07), (0.00, 0.08), (-0.10, 0.06)
INSTRUCTION = ("Put the red cube back where it was when the task began. Put the blue cube where the red cube was just "
               "before the robot first picked the red cube up.")
TASK_NAME = "f038_undo"  # identical in both histories
HIST = ("H1", "H2")
POLICIES = ("timeline", "firstlast", "current")
CHANGE_EPS = 0.005
OUTCOME_TOL = 0.03
REST_Z = 0.02
WORKER_CLEARANCE = 0.09
EQ_TOL = p1.EQ_TOL
PK = lambda o: {"op": "pick", "object_id": o}  # noqa: E731
PR = lambda o, r: {"op": "place", "object_id": o, "destination": {"region": r}}  # noqa: E731
PX = lambda o, x, y: {"op": "place", "object_id": o, "destination": {"x": x, "y": y}}  # noqa: E731
HISTORY = [PK("cube_blue"), PR("cube_blue", "parking"), PK("cube_red"), PR("cube_red", "target"), PK("cube_blue"),
           PX("cube_blue", *F)]
SRC = p1.SRC + ["f037_phase1.py"]


def task_of(hid) -> TaskSpec:
    return TaskSpec(name=TASK_NAME, instruction=INSTRUCTION,
                    layout={"target": ("target_region", *T), "parking": ("target_region", *P),
                            "cube_red": ("cube", *A[hid]), "cube_blue": ("cube", *B0)}, goal=[])


# Checker task: object kinds only (shadow_env takes every pose from the state), so it carries no history; goal empty.
CHECK_TASK = TaskSpec(name=TASK_NAME, instruction=INSTRUCTION,
                      layout={"target": ("target_region", *T), "parking": ("target_region", *P),
                              "cube_red": ("cube", 0.0, 0.0), "cube_blue": ("cube", *B0)}, goal=[])


# ------------------------------------------------------------------ representations (agent-visible input only)

def record(state: WorldState, oid: str) -> dict:
    o = state.objects[oid]
    return {"pose": [o.pose.x, o.pose.y, o.pose.z], "held": state.gripper.holding == oid, "step": state.step, "t": state.t}


def cubes(state: WorldState) -> list[str]:
    return sorted(k for k, o in state.objects.items() if o.kind == "cube" and o.visible)


def timeline(states: list[WorldState]) -> dict:
    """Per-object transitions: a record when first seen and whenever the pose moves > CHANGE_EPS or held changes."""
    tl: dict = {}
    for s in states:
        for oid in cubes(s):
            r = record(s, oid)
            prev = tl.get(oid, [None])[-1]
            if prev is None or prev["held"] != r["held"] or math.dist(prev["pose"], r["pose"]) > CHANGE_EPS:
                tl.setdefault(oid, []).append(r)
    return tl


def firstlast(states: list[WorldState]) -> dict:
    """The F037 SceneMemory, unchanged, rendered as the record list [first_seen, last_seen] per object."""
    m = p1.SceneMemory()
    for s in states:
        m.update(s)
    return {k: [{x: v[e][x] for x in ("pose", "held", "step", "t")} for e in ("first_seen", "last_seen")]
            for k, v in m.dump().items()}


def current_only(states: list[WorldState]) -> dict:
    s = states[-1]
    return {oid: [record(s, oid)] for oid in cubes(s)}


REPRESENT = {"timeline": timeline, "firstlast": firstlast, "current": current_only}


def retrieve(rep: dict) -> dict:
    """The one retrieval function used by every policy. Returns xy or None per fact, with the reason."""
    recs = rep.get("cube_red", [])
    start = next((r for r in recs if r["step"] == 0 and not r["held"]), None)
    first_held = next((i for i, r in enumerate(recs) if r["held"]), None)
    before = next((r for r in reversed(recs[:first_held]) if not r["held"]), None) if first_held is not None else None
    return {"red_start": start and start["pose"][:2],
            "red_start_why": "record at step 0" if start else "no record at step 0",
            "red_before_first_pick": before and before["pose"][:2],
            "red_before_first_pick_why": ("last resting record before the first held record" if before else
                                          "no held record for cube_red" if first_held is None else "no resting record before it")}


def continuation(det: dict) -> list:
    plan = []
    if det["red_start"] is not None:
        plan += [PK("cube_red"), PX("cube_red", *det["red_start"])]
    if det["red_before_first_pick"] is not None:
        plan += [PK("cube_blue"), PX("cube_blue", *det["red_before_first_pick"])]
    return plan + [{"op": "finish"}]


# ------------------------------------------------------------------ scripted client and policy source

class HistoryClient:
    """Issues the fixed history operations (pick xy from the latest delivered state), observes, then hands control to
    a PlanFollower whose source is the memory policy. Stops (text-only turn) if any history result fails."""

    def __init__(self, view: p1.AgentView, policy: str, bounds, clearance):
        self.view, self.policy, self.bounds, self.clearance = view, policy, bounds, clearance
        self.queue, self.issued, self.observed, self.follower, self.stopped = list(HISTORY), {}, False, None, None
        self.decision = None

    def step(self, system, messages, tools):
        if self.stopped:
            return AssistantTurn(text=f"history stopped: {self.stopped}")
        s = latest_state(messages)
        if s is None:
            return AssistantTurn(tool_calls=[call("observe")])
        if self.follower is not None:
            return self.follower.step(system, messages, tools)
        last = next(m for m in reversed(messages) if m["role"] == "tool")
        if last["tool_call_id"] in self.issued and not last["content"]["ok"]:
            self.stopped = {"history_step": self.issued[last["tool_call_id"]], "error": last["content"]["error"]}
            return AssistantTurn(text=f"history stopped: {self.stopped}")
        if self.queue:
            k = len(HISTORY) - len(self.queue)
            tc = pc._tool_call(self.queue.pop(0), s)
            self.issued[tc.id] = k
            return AssistantTurn(tool_calls=[tc], meta={"history_step": k})
        if not self.observed:
            self.observed = True
            return AssistantTurn(tool_calls=[call("observe")], meta={"history": "continuation_observe"})
        self.follower = pc.PlanFollower(source=self._source, max_replans=0, tolerances=PHYSICAL_TOLERANCES)
        return self.follower.step(system, messages, tools)

    def _source(self, state: WorldState, reason):
        states = [WorldState.model_validate(m["content"]["world_state"]) for m in self.view.model_facing
                  if m["role"] == "tool" and m["content"].get("world_state")]
        assert states[-1] == state, "the decision state must be the last agent-visible observation"
        rep = REPRESENT[self.policy](states)
        det = retrieve(rep)
        plan = continuation(det)
        chk = pc.check_plan(pc.parse_plan(json.dumps({"plan": plan}))[0], CHECK_TASK, state, bounds=self.bounds, clearance=self.clearance)
        self.decision = {"inputs": {"instruction": INSTRUCTION, "representation": rep, "current_state": state.model_dump(mode="json")},
                         "n_agent_visible_states": len(states), "determination": det, "plan": plan,
                         "feasible": chk["valid"], "failure": chk["failure"], "predicted_final": chk["predicted_states"][-2] if chk["valid"] and len(plan) > 1 else None}
        return {"ops": plan, "check": chk} if chk["valid"] else None


def make_env_class():
    """F037 RestoreEnv logic (semantic trigger: first execute call not involving red; validated; once) with target S."""
    Base = f36._make_env_class()

    class UndoEnv(Base):
        def __init__(self):
            super().__init__(spec={"kind": "first_not_involving", "object_id": "cube_red", "to": list(S)})

        def execute(self, name, args):
            idx, fire = self.n_exec, False
            a = args.model_dump()
            if not self.log["fired"] and not (name == "pick" and a.get("object_id") == "cube_red"):
                why = self._valid("cube_red", *S)
                if why is None:
                    fire = True
                    self._rpc("schedule_perturb", schedule={str(idx): ["cube_red", *S]})
                else:
                    self.log["skipped"].append({"execute_index": idx, "why": why})
            self.n_exec += 1
            out = super(Base, self).execute(name, args)  # RobosuiteEnv.execute
            if fire:
                self.log["fired"].append({"execute_index": idx, "call": name, "args": a,
                                          "applied": out.info.get("test_perturbation"), "result_ok": out.ok})
                self._rpc("schedule_perturb", schedule={})
            return out

    return UndoEnv


# ------------------------------------------------------------------ outcome (privileged, separate from feasibility)

def outcome(hid, final: WorldState) -> dict:
    goal = {"cube_red": A[hid], "cube_blue": S}
    per = {}
    for oid, xy in goal.items():
        o = final.objects[oid].pose
        d = math.hypot(o.x - xy[0], o.y - xy[1])
        per[oid] = {"target": list(xy), "final": [o.x, o.y, o.z], "dist": d,
                    "ok": d <= OUTCOME_TOL and final.gripper.holding != oid and abs(o.z) <= REST_Z}
    return {"met": all(v["ok"] for v in per.values()), "per_object": per}


def clearance_report(final: WorldState) -> dict:
    a, b = final.objects["cube_red"].pose, final.objects["cube_blue"].pose
    d = math.hypot(a.x - b.x, a.y - b.y)
    return {"red_blue_dist": d, "ok_worker_0.09": d >= WORKER_CLEARANCE, "ok_checker_0.11": d >= WORKER_CLEARANCE + PLACE_TOL}


def leak_scan(inputs: dict, hid: str) -> list[str]:
    """Privileged-goal tokens (F037 list) plus task metadata in a policy's inputs."""
    text = json.dumps(inputs)
    out = p1.leak_scan([text])
    out += [f"{tok!r} in inputs" for tok in (TASK_NAME, "layout", "goal") if tok in text]
    return out


# ------------------------------------------------------------------ episodes

def episode(hid, policy, out: Path):
    Env = make_env_class()
    t = task_of(hid)
    t0 = time.time()
    with Env() as env:
        env.reset(t, seed=0)
        info = env.backend_info
        bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
        holder = {}
        view = p1.AgentView(None, None)  # sanitizer + model-facing record; memory is rebuilt by each policy
        client = HistoryClient(view, policy, bounds, clearance)
        view.inner = client
        loop = AgentLoop(env, view, trace_dir=out / hid / policy, **h.BUDGETS)
        r = loop.run(t, seed=0)
        final = env.observe()
        dlog = env.log
        holder["info"] = info
    ev = loop.tracer.events
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    outs = {e["call_id"]: e for e in ev if e["event"] == "env_outcome"}
    res = [e for e in ev if e["event"] == "tool_result"]
    phys = [(calls[e["call_id"]], e) for e in res if calls[e["call_id"]]["name"] in ("pick", "place")]
    hist_ids = set(client.issued)
    observes = [e for e in res if calls[e["call_id"]]["name"] == "observe"]
    cont = observes[-1] if len(observes) >= 2 else None
    last_hist = next((e for e in reversed(res) if e["call_id"] in hist_ids), None)
    return {"history": hid, "policy": policy, "termination": r.reason, "loop_success_goal_empty": r.success,
            "history_stopped": client.stopped, "disturbance": dlog,
            "initial_observation": observes[0]["world_state"] if observes else None,
            "last_history_result_state": last_hist and last_hist["world_state"],
            "continuation_observation": cont and cont["world_state"],
            "decision": client.decision, "follower_stopped": client.follower and client.follower.stopped,
            "physical": [{"call": c["name"], "args": c["args"], "ok": e["ok"], "code": None if e["ok"] else e["error"]["code"],
                          "executed": e["call_id"] in outs, "phase": "history" if e["call_id"] in hist_ids else "continuation",
                          "verify_ok": next((v["ok"] for v in ev if v["event"] == "verify" and v["call_id"] == e["call_id"]), None),
                          "result_state": e["world_state"]}
                         for c, e in phys],
            "validation_errors": [e["failure"] for e in ev if e["event"] == "validation_error"],
            "outcome_privileged": outcome(hid, final), "final_clearance": clearance_report(final),
            "final_state": final.model_dump(mode="json"), "backend_info": holder["info"],
            "model_facing": view.model_facing, "wall_s": round(time.time() - t0, 2), "trace": str(r.trace_path)}


def agent_states(x) -> list[WorldState]:
    return [WorldState.model_validate(m["content"]["world_state"]) for m in x["model_facing"]
            if m["role"] == "tool" and m["content"].get("world_state")]


def acceptance(R):
    g = lambda hid, p: R[f"{hid}/{p}"]  # noqa: E731
    ac, ev = {}, {}
    hist = [p for x in R.values() for p in x["physical"] if p["phase"] == "history"]
    ac["1_history_actions_succeed"] = all(len([p for p in x["physical"] if p["phase"] == "history"]) == 6 for x in R.values()) and \
        all(p["ok"] and p["executed"] and p["verify_ok"] for p in hist) and not any(x["history_stopped"] for x in R.values()) and \
        not any(x["validation_errors"] for x in R.values())
    ac["2_disturbance_fired_once"] = all(len(x["disturbance"]["fired"]) == 1 and x["disturbance"]["fired"][0]["execute_index"] == 0
                                         and x["disturbance"]["fired"][0]["args"]["object_id"] == "cube_blue"
                                         and x["disturbance"]["fired"][0]["applied"] is not None for x in R.values())
    eq = {}
    for p in POLICIES:
        for key in ("last_history_result_state", "continuation_observation"):
            eq[f"H1~H2:{p}:{key}"] = p1.states_equal(g("H1", p)[key], g("H2", p)[key])
    for hid in HIST:
        eq[f"{hid}:policies_identical_until_continuation"] = all(
            p1.states_equal(g(hid, "timeline")["continuation_observation"], g(hid, p)["continuation_observation"])[0] for p in POLICIES)
    ev["equivalence"] = eq
    ac["3_final_agent_visible_states_match"] = all(v[0] if isinstance(v, tuple) else v for v in eq.values())
    # 4. timeline only from agent-visible observations: rebuild from the recorded model-facing tool results
    rebuilt = all(REPRESENT[x["policy"]](agent_states(x)[:x["decision"]["n_agent_visible_states"]])
                  == x["decision"]["inputs"]["representation"] for x in R.values())
    ac["4_timeline_from_agent_visible_only"] = rebuilt
    # 5. timeline identifies red's initial pose and its last resting pose before its first pick
    t5 = {}
    for hid in HIST:
        d = g(hid, "timeline")["decision"]["determination"]
        t5[hid] = {"red_start": d["red_start"], "err_start": d["red_start"] and math.dist(d["red_start"], A[hid]),
                   "before_pick": d["red_before_first_pick"], "err_before": d["red_before_first_pick"] and math.dist(d["red_before_first_pick"], S)}
    ev["timeline_determination"] = t5
    ac["5_timeline_identifies_both_facts"] = all(v["red_start"] and v["before_pick"] and v["err_start"] <= CHANGE_EPS and v["err_before"] <= CHANGE_EPS
                                                 for v in t5.values())
    # 6. first/last lacks the intermediate event, established from the stored representation
    t6 = {}
    for hid in HIST:
        rep = g(hid, "firstlast")["decision"]["inputs"]["representation"]
        red = rep["cube_red"]
        tl_red = g(hid, "timeline")["decision"]["inputs"]["representation"]["cube_red"]
        t6[hid] = {"records_per_object": {k: len(v) for k, v in rep.items()}, "red_records": red,
                   "red_has_held_record": any(r["held"] for r in red),
                   "red_poses_near_S": [r["pose"][:2] for r in red if math.dist(r["pose"][:2], S) <= OUTCOME_TOL],
                   "timeline_red_transitions": len(tl_red),
                   "determination": g(hid, "firstlast")["decision"]["determination"]}
    ev["firstlast_representation"] = t6
    ac["6_firstlast_lacks_intermediate_event"] = all(
        not v["red_has_held_record"] and not v["red_poses_near_S"] and v["timeline_red_transitions"] > 2
        and v["determination"]["red_before_first_pick"] is None for v in t6.values())
    # 7. memory-conditioned continuation feasible and reaches both coordinates within 0.03 m
    ac["7_timeline_continuation_feasible_and_reaches"] = all(
        g(hid, "timeline")["decision"]["feasible"] and g(hid, "timeline")["outcome_privileged"]["met"]
        and all(p["ok"] and p["verify_ok"] for p in g(hid, "timeline")["physical"]) for hid in HIST)
    # 8. actual resting positions satisfy clearance
    ev["final_clearance"] = {k: x["final_clearance"] for k, x in R.items()}
    ac["8_final_resting_clearance"] = all(x["final_clearance"]["ok_worker_0.09"] for x in R.values()) and \
        all(x["final_clearance"]["ok_checker_0.11"] for k, x in R.items() if k.endswith("timeline"))
    # 9. memoryless inputs identical across histories, no privileged goal information
    c1, c2 = g("H1", "current")["decision"]["inputs"], g("H2", "current")["decision"]["inputs"]
    same = p1.states_equal(c1["current_state"], c2["current_state"])[0] and json.dumps(c1, sort_keys=True) == json.dumps(c2, sort_keys=True)
    ac["9_current_inputs_identical_no_goal_info"] = same and not leak_scan(c1, "H1") and not leak_scan(c2, "H2") and \
        not any(math.dist(o["pose"][:2], xy) <= OUTCOME_TOL for recs in c1["representation"].values() for o in recs
                for xy in (A["H1"], A["H2"], S))
    # 10. no goal / checker / execution / trace / metadata channel in the model-facing inputs
    leaks = {k: leak_scan(x["decision"]["inputs"], x["history"]) for k, x in R.items()}
    input_keys = all(set(x["decision"]["inputs"]) == {"instruction", "representation", "current_state"} for x in R.values())
    user_msgs = {m["content"] for x in R.values() for m in x["model_facing"] if m["role"] == "user"}
    ev["loop_user_messages"] = sorted(user_msgs)
    facing_leaks = p1.leak_scan([json.dumps(m) for x in R.values() for m in x["model_facing"]])
    no_goal_feedback = all(not (m["role"] == "tool" and (m["content"].get("error") or {}).get("code") == "GOAL_NOT_MET")
                           for x in R.values() for m in x["model_facing"])
    # decision-time inputs = the initial observation + 6 history results + the continuation observation, nothing later
    # (v1 of this check compared against all tool states of the episode, including post-decision continuation results)
    n_dec = 1 + len(HISTORY) + 1
    reps_from_tool_states = all(x["decision"]["n_agent_visible_states"] == n_dec and
                                agent_states(x)[n_dec - 1].model_dump(mode="json") == x["decision"]["inputs"]["current_state"]
                                for x in R.values())
    ev["leaks"] = leaks
    ev["model_facing_leaks"] = facing_leaks
    ac["10_no_channel_leaks"] = not any(leaks.values()) and not facing_leaks and input_keys and no_goal_feedback and \
        reps_from_tool_states and user_msgs == {f"Task: {INSTRUCTION}"}
    ac["all_physical_actions_pass_checks"] = all(p["ok"] and p["verify_ok"] for x in R.values() for p in x["physical"])
    return ac, ev


def run(out: Path):
    if out.exists():
        sys.exit(f"{out} exists")
    out.mkdir(parents=True)
    hashes = {p: sha((ROOT / p).read_bytes()) for p in SRC}
    m1 = json.loads((p1.ROOT / "traces" / "f037_phase1_v1" / "manifest.json").read_text())
    assert sha((ROOT / "f037_phase1.py").read_bytes()) == m1["script_sha256"], "f037_phase1.py changed"
    man = {"histories": {k: {"red_start": list(A[k]), "task": task_of(k).model_dump(mode="json")} for k in HIST},
           "positions": {"T": T, "P": P, "S": S, "B0": B0, "F": F}, "instruction": INSTRUCTION, "task_name": TASK_NAME,
           "seed": 0, "history_ops": HISTORY, "disturbance": {"object_id": "cube_red", "to": list(S),
           "trigger": "first execute call not involving cube_red (F037 rule)"}, "policies": POLICIES,
           "change_eps_m": CHANGE_EPS, "outcome_tol_m": OUTCOME_TOL, "rest_z_m": REST_Z, "equivalence_tol_m": EQ_TOL,
           "checker": "goal-free (TaskSpec goal empty), backend reach, clearance 0.09 + PLACE_TOL: feasibility only",
           "outcome": "privileged evaluation-side check, separate from feasibility", "tolerances": PHYSICAL_TOLERANCES.__dict__,
           "continuation_max_replans": 0, "agentloop_budgets": h.BUDGETS, "source_sha256": hashes,
           "f037_phase1_script_sha256": m1["script_sha256"], "script_sha256": sha(Path(__file__).read_bytes())}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    R = {}
    for hid in HIST:
        for p in POLICIES:
            x = episode(hid, p, out / "episodes")
            R[f"{hid}/{p}"] = x
            print(hid, p, json.dumps({"stopped": x["history_stopped"], "det": x["decision"] and {k: v for k, v in x["decision"]["determination"].items()},
                                      "feasible": x["decision"] and x["decision"]["feasible"], "outcome": x["outcome_privileged"]["met"],
                                      "dist": {k: round(v["dist"], 4) for k, v in x["outcome_privileged"]["per_object"].items()},
                                      "clear": round(x["final_clearance"]["red_blue_dist"], 4), "fired": [f["execute_index"] for f in x["disturbance"]["fired"]],
                                      "wall": x["wall_s"]}),
                  [(q["phase"][0], q["call"], q["args"].get("object_id") or (round(q["args"]["x"], 3), round(q["args"]["y"], 3)), q["ok"]) for q in x["physical"]],
                  flush=True)
    ac, ev = acceptance(R)
    (out / "results.json").write_text(json.dumps({"acceptance": ac, "evidence": ev, "episodes": R}, indent=1, default=str))
    print(json.dumps(ac, indent=1))
    print(json.dumps(ev["equivalence"]))
    assert {p: sha((ROOT / p).read_bytes()) for p in SRC} == hashes, "sources changed during the run"


def reevaluate(out: Path):
    """Recompute acceptance from the stored episodes (no sim); results.json is left unchanged."""
    raw = (out / "results.json").read_bytes()
    R = json.loads(raw)["episodes"]
    ac, ev = acceptance(R)
    (out / "acceptance_reevaluated.json").write_text(json.dumps(
        {"acceptance": ac, "evidence": ev, "results_sha256": sha(raw), "script_sha256": sha(Path(__file__).read_bytes()),
         "note": "criterion 10 sub-check corrected: decision inputs are compared with the agent-visible states available at "
                 "decision time (8), not with all states of the episode; recomputed from the unchanged results.json"},
        indent=1, default=str))
    print(json.dumps(ac, indent=1))


def selftest():
    """Offline: representations, retrieval, policies and leak scan on a constructed agent-visible history (no sim)."""
    from robot_agent.env import MockTabletopEnv

    def hist(hid):
        s = MockTabletopEnv().reset(task_of(hid), seed=0)
        seq = [s]

        def nxt(red=None, blue=None, held=None):
            n = seq[-1].model_copy(deep=True)
            n.step, n.t = n.step + 1, n.t + 1.0
            for o in n.objects.values():
                o.observed_at = n.t
            for oid, xy in (("cube_red", red), ("cube_blue", blue)):
                if xy is not None:
                    n.objects[oid].pose.x, n.objects[oid].pose.y, n.objects[oid].pose.z = (*xy, 0.0) if xy != "held" else (0.0, 0.0, 0.1)
            n.gripper.holding = held
            seq.append(n)
        nxt(red=S, blue="held", held="cube_blue")
        nxt(blue=P)
        nxt(red="held", held="cube_red")
        nxt(red=T)
        nxt(blue="held", held="cube_blue")
        nxt(blue=F)
        c = seq[-1].model_copy(deep=True)
        seq.append(c)  # continuation observe (same state)
        return seq

    out = {}
    H = {hid: hist(hid) for hid in HIST}
    tl = {hid: timeline(H[hid]) for hid in HIST}
    d = {hid: {p: retrieve(REPRESENT[p](H[hid])) for p in POLICIES} for hid in HIST}
    out["timeline_red_start"] = [d[x]["timeline"]["red_start"] for x in HIST] == [list(A["H1"]), list(A["H2"])]
    out["timeline_before_first_pick_is_S"] = all(d[x]["timeline"]["red_before_first_pick"] == list(S) for x in HIST)
    out["timeline_red_transitions"] = [len(tl[x]["cube_red"]) for x in HIST] == [4, 4]
    out["firstlast_start_only"] = all(d[x]["firstlast"]["red_start"] == list(A[x]) and d[x]["firstlast"]["red_before_first_pick"] is None for x in HIST)
    out["current_nothing"] = all(d[x]["current"]["red_start"] is None and d[x]["current"]["red_before_first_pick"] is None for x in HIST)
    out["current_inputs_identical"] = current_only(H["H1"]) == current_only(H["H2"])
    out["continuations"] = continuation(d["H1"]["current"]) == [{"op": "finish"}] and len(continuation(d["H1"]["timeline"])) == 5
    tl1 = continuation(d["H1"]["timeline"])
    chk = pc.check_plan(pc.parse_plan(json.dumps({"plan": tl1}))[0], task_of("H1"), H["H1"][-1], bounds=(-0.15, 0.15, -0.12, 0.36), clearance=0.11)
    out["timeline_plan_feasible_mock"] = chk["valid"]
    out["leak_scan_clean"] = not leak_scan({"instruction": INSTRUCTION, "representation": tl["H1"]}, "H1")
    out["leak_scan_positive_control"] = bool(leak_scan({"x": "unmet: ['in_region(cube_red, target)']"}, "H1")) and bool(leak_scan({"layout": 1}, "H1"))
    out["outcome_check"] = outcome("H1", H["H1"][-1])["met"] is False
    print(json.dumps(out, indent=1))
    assert all(out.values()), out


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    elif sys.argv[1] == "run":
        assert os.environ.get("ROBOT_AGENT_ROBOSUITE_PYTHON"), "set ROBOT_AGENT_ROBOSUITE_PYTHON"
        run(ROOT / "traces" / Path(sys.argv[2]).name)
    elif sys.argv[1] == "reevaluate":
        reevaluate(ROOT / "traces" / Path(sys.argv[2]).name)
    else:
        sys.exit("selftest | run <out> | reevaluate <out>")
