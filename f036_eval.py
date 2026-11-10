#!/usr/bin/env python3
"""F036: reactive vs verified-plan Swift on six paired Robosuite scenarios (evaluation only; uncommitted).

  python f036_eval.py preflight traces/f036_v1      scripted validation of every scenario + frozen matrix (no model)
  F036_ALLOW=1 python f036_eval.py run traces/f036_v1   R then V on each registered scenario, once each

Both arms: swift15-27b:iq3xxs-ctx16k (16K verified), temperature 0, thinking off, P-call isolation, finish_reason
length aborts; the same task goals and instruction (frozen F011c sentence) and the same F033 Robosuite action
contracts; the same worker, AgentLoop validation, F010 grounding, verify and goal_check.
  R reactive: production AgentLoop + SYSTEM_PROMPT + tools; contracts appended to the task message (F032 pattern);
              Swift selects every tool call (budgets 20 turns / 8 failures / 2 retries).
  V verified: f033_swift.RobosuiteSource (F029 planning message with the contracts after the tool list; physical
              checker, reach + 0.11 m) and closed-loop PlanFollower (PHYSICAL_TOLERANCES); <= 2 revisions per cycle,
              <= 1 execution-triggered replan; unverified plans are never executed; scripted plan execution.
Disturbances are semantic, not execute-index based (SemanticDisturbanceEnv, evaluation-side only): the existing
test-only worker hook (schedule_perturb) is scheduled for the current execute call at the moment the event occurs,
after the move was checked with the worker's own validity rules; an invalid or missing event is an alignment failure.
  pre_pick:     red is moved to (-0.05, -0.08) at the start of the first execute call that picks red (F017 C1 / F034).
  post_success: after a successful place leaves blue resting in parking, blue is moved to (-0.05, -0.08) at the start
                of the next execute call that does not involve blue (F035).
Note: F033-F035 Swift episodes received an empty task instruction (the F015/F017 TaskSpecs have instruction="");
F036 supplies the instruction to both arms.
"""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f031_ctx16k as c16
import f033_eval as f33
import f033_swift as s33
from f024_harness import unload_all
from f032_eval import guarded_chat, load_only_context_check
from robot_agent import plan_check as pc
from robot_agent.executor import PHYSICAL_TOLERANCES
from robot_agent.goals import InRegion, TaskSpec, check_goal
from robot_agent.llm import ScriptedLLM, call
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop
from robot_agent.skills import PLACE_TOL, tool_schemas
from robot_agent.world import REGION_HALF

ROOT = h.ROOT
sha = h.sha
MODEL = c16.MODEL
INSTRUCTION = h.UNHINTED_RED_FIRST  # "Put the red cube in the target region and the blue cube in the parking region."
REACH = (-0.15, 0.15, -0.12, 0.36)
CUBE_OVERLAP = 0.04
MOVED = (-0.05, -0.08)
SRC = f33.SRC + ["f033_swift.py", "f033_eval.py", "f032_eval.py", "f031_ctx16k.py", "f030_eval.py", "f029_eval.py"]


def lay(target, parking, red, blue):
    return {"target": ["target_region", *target], "cube_blue": ["cube", *blue],
            "parking": ["target_region", *parking], "cube_red": ["cube", *red]}


T0, P0 = (0.07, 0.20), (-0.08, 0.20)
CLEAR0 = lay(T0, P0, (0.05, -0.05), T0)
SWAP0 = lay(T0, P0, P0, T0)
A3 = lay((0.06, 0.22), (-0.09, 0.18), (0.08, -0.08), (0.06, 0.22))
A4 = lay((0.08, 0.24), (-0.06, 0.22), (-0.06, 0.22), (0.08, 0.24))
PK = lambda o: {"op": "pick", "object_id": o}  # noqa: E731
PR = lambda o, r: {"op": "place", "object_id": o, "destination": {"region": r}}  # noqa: E731
PX = lambda o, x, y: {"op": "place", "object_id": o, "destination": {"x": x, "y": y}}  # noqa: E731
FIN = {"op": "finish"}
CLEAR_SOL = [PK("cube_blue"), PR("cube_blue", "parking"), PK("cube_red"), PR("cube_red", "target"), FIN]


def swap_sol(stage):
    return [PK("cube_red"), PX("cube_red", *stage), PK("cube_blue"), PR("cube_blue", "parking"), PK("cube_red"),
            PR("cube_red", "target"), FIN]


# Registered matrix (frozen by preflight). Solutions/recoveries are validation-only and never shown to the model.
SCENARIOS = [
    {"id": "N-CLEAR-1", "source": "F017 A1s1", "layout": CLEAR0, "seed": 1, "disturbance": None, "min_physical": 4,
     "solution": CLEAR_SOL},
    {"id": "N-CLEAR-2", "source": "F017 A3", "layout": A3, "seed": 3, "disturbance": None, "min_physical": 4,
     "solution": CLEAR_SOL},
    {"id": "N-SWAP-1", "source": "F017 A2s0", "layout": SWAP0, "seed": 0, "disturbance": None, "min_physical": 6,
     "solution": swap_sol((-0.10, 0.08))},
    {"id": "N-SWAP-2", "source": "F017 A4", "layout": A4, "seed": 4, "disturbance": None, "min_physical": 6,
     "solution": swap_sol((-0.05, 0.33))},
    {"id": "D-PRE", "source": "F017 C1 / F034 (semantic)", "layout": CLEAR0, "seed": 0,
     "disturbance": {"kind": "pre_pick", "object_id": "cube_red", "to": list(MOVED)}, "min_physical": 5,
     "solution": CLEAR_SOL, "recovery": [PK("cube_red"), PR("cube_red", "target"), FIN]},
    {"id": "D-POST", "source": "F035 (semantic), seed 2", "layout": CLEAR0, "seed": 2,
     "disturbance": {"kind": "post_success", "object_id": "cube_blue", "to": list(MOVED)}, "min_physical": 6,
     "solution": CLEAR_SOL, "recovery": [PR("cube_red", "target"), PK("cube_blue"), PR("cube_blue", "parking"), FIN]},
]
MIN_RATIONALE = {"CLEAR": "each cube once (4)", "SWAP": "each cube once + one staging pick/place (6)",
                 "D-PRE": "4 + the disturbed pick, which fails by construction (5)",
                 "D-POST": "4 + blue must be moved again after its displacement (6)"}


def G(o, r):
    return InRegion(obj=o, region=r, half_x=REGION_HALF, half_y=REGION_HALF)


def task_of(sc, instruction=INSTRUCTION):
    return TaskSpec(name=f"f036_{sc['id'].lower().replace('-', '_')}", instruction=instruction,
                    layout={k: tuple(v) for k, v in sc["layout"].items()},
                    goal=[G("cube_red", "target"), G("cube_blue", "parking")])


def contracts():
    w = f33.worker_constants()
    return f33.contracts(w["REACH"], w["PLACE_CLEARANCE"])


# ------------------------------------------------------------------ semantic disturbance (evaluation-side only)

def _make_env_class():
    from robot_agent.robosuite_env import RobosuiteEnv

    class SemanticDisturbanceEnv(RobosuiteEnv):
        """Schedules the existing test-only worker perturbation for the current execute call when the registered
        semantic event occurs. Read-only observe() is used for the validity check (worker rules)."""

        def __init__(self, spec=None, **kw):
            super().__init__(scene="two_cube", **kw)
            self.spec = spec

        def reset(self, task, seed=None):
            self.n_exec, self.armed, self.log = 0, False, {"fired": [], "skipped": [], "armed_at": None}
            return super().reset(task, seed)

        def _valid(self, oid, x, y):
            s = self.observe()
            if s.gripper.holding == oid:
                return f"{oid} is held"
            if not (REACH[0] <= x <= REACH[1] and REACH[2] <= y <= REACH[3]):
                return "outside REACH"
            for k, o in s.objects.items():
                if o.kind == "cube" and k != oid and abs(o.pose.x - x) < CUBE_OVERLAP and abs(o.pose.y - y) < CUBE_OVERLAP:
                    return f"overlaps {k}"
            for rid, r in s.objects.items():
                if r.kind == "target_region" and abs(x - r.pose.x) < REGION_HALF and abs(y - r.pose.y) < REGION_HALF:
                    if any(o.kind == "cube" and k != oid and abs(o.pose.x - r.pose.x) < REGION_HALF
                           and abs(o.pose.y - r.pose.y) < REGION_HALF for k, o in s.objects.items()):
                        return f"region {rid} occupied"
            return None

        def execute(self, name, args):
            sp, idx = self.spec, self.n_exec
            fire = False
            if sp and not self.log["fired"]:
                a = args.model_dump()
                if sp["kind"] == "pre_pick":
                    fire = name == "pick" and a.get("object_id") == sp["object_id"]
                elif sp["kind"] == "post_success" and self.armed:
                    if name == "pick" and a.get("object_id") == sp["object_id"]:
                        self.log["skipped"].append({"execute_index": idx, "why": "next action involves the cube"})
                        self.armed = False
                    else:
                        fire = True
            if fire:
                why = self._valid(sp["object_id"], *sp["to"])
                if why is not None:
                    self.log["skipped"].append({"execute_index": idx, "why": why})
                    fire = False
                    self.armed = False
                else:
                    self._rpc("schedule_perturb", schedule={str(idx): [sp["object_id"], *sp["to"]]})
            self.n_exec += 1
            out = super().execute(name, args)
            if fire:
                tp = out.info.get("test_perturbation")
                self.log["fired"].append({"execute_index": idx, "call": name, "args": args.model_dump(), "applied": tp,
                                          "result_ok": out.ok})
                self._rpc("schedule_perturb", schedule={})
            if sp and sp["kind"] == "post_success" and not self.log["fired"] and name == "place" and out.ok:
                inreg = (out.info or {}).get("in_region", {})
                if inreg.get(sp["object_id"]) == "parking" and (out.info or {}).get("grasped") != sp["object_id"]:
                    self.armed, self.log["armed_at"] = True, idx
            return out

    return SemanticDisturbanceEnv


# ------------------------------------------------------------------ episode metrics

def metrics(ev, env, t, sc):
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    outs = {e["call_id"]: e for e in ev if e["event"] == "env_outcome"}
    res = [e for e in ev if e["event"] == "tool_result"]
    fired = env.log["fired"]
    dist_call = None
    if fired:
        dist_call = next((e["call_id"] for e in ev if e["event"] == "env_outcome" and e["outcome"]["info"].get("test_perturbation")), None)
    phys = [(calls[e["call_id"]], e) for e in res if calls[e["call_id"]]["name"] in ("pick", "place")]
    executed = [(c, e) for c, e in phys if e["call_id"] in outs]
    client_rejected = [(c, e) for c, e in phys if e["call_id"] not in outs]
    induced = [(c, e) for c, e in executed if not e["ok"] and e["call_id"] == dist_call]
    model_physical = [(c, e) for c, e in executed if not e["ok"] and e["call_id"] != dist_call]
    final = env.observe()
    end = [e for e in ev if e["event"] == "episode_end"][-1]
    ok = bool(end["result"]["success"]) and not check_goal(t, final) and final.gripper.holding is None
    f = lambda pairs: [{"call": c["name"], "args": c["args"], "code": e["error"]["code"]} for c, e in pairs]  # noqa: E731
    after = []
    if dist_call:
        seq = [e["seq"] for e in ev if e["event"] == "tool_result" and e["call_id"] == dist_call][0]
        after = [{"call": c["name"], "args": c["args"], "ok": e["ok"]} for c, e in phys if e["seq"] > seq]
    return {"success": ok, "termination": end["result"]["reason"], "unmet_at_end": check_goal(t, final),
            "physical_attempts": len(phys), "physical_executed": len(executed),
            "physical_successful": sum(1 for _, e in executed if e["ok"]), "min_physical": sc["min_physical"],
            "excess_physical_attempts": len(phys) - sc["min_physical"] if ok else None,
            "model_caused_rejections": {"client_rejected": f(client_rejected), "physical_failed": f(model_physical),
                                        "count": len(client_rejected) + len(model_physical)},
            "disturbance_induced_failures": f(induced),
            "other_failed_results": [{"call": calls[e["call_id"]]["name"], "code": e["error"]["code"]} for e in res
                                     if not e["ok"] and calls[e["call_id"]]["name"] not in ("pick", "place")],
            "disturbance": {"spec": sc["disturbance"], **env.log}, "actions_after_disturbance": after,
            "goal_check": [{"passed": g["passed"], "unmet": g["unmet"]} for g in ev if g["event"] == "goal_check"],
            "actions": [{"call": calls[e["call_id"]]["name"], "args": calls[e["call_id"]]["args"], "ok": e["ok"],
                         "code": None if e["ok"] else e["error"]["code"]} for e in res],
            "final_state": final.model_dump(mode="json")}


def llm_stats(rows):
    return {"llm_calls": len(rows), "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rows),
            "completion_tokens": sum(r["completion_tokens"] or 0 for r in rows),
            "model_latency_s": round(sum(r["request_s"] for r in rows), 2),
            "finish_reasons": [r["finish_reason"] for r in rows], "reasoning_chars": sum(len(r.get("reasoning") or "") for r in rows),
            "max_context": max(((r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0) for r in rows), default=0)}


# ------------------------------------------------------------------ arms

def reactive(sc, d, client_factory):
    Env = _make_env_class()
    t, tr = task_of(sc), task_of(sc, f"{INSTRUCTION}\n\n{contracts()}")
    t0 = time.time()
    with Env(spec=sc["disturbance"]) as env:
        client = client_factory(d)
        loop = AgentLoop(env, client, trace_dir=d, **h.BUDGETS)
        r, err = None, None
        try:
            r = loop.run(tr, seed=sc["seed"])
        except Exception as e:
            err = repr(e)
        assert tuple(env.backend_info["reach"]) == REACH and env.backend_info["place_clearance"] == 0.09
        m = metrics(loop.tracer.events, env, t, sc) if r else {"success": False, "termination": "harness_error"}
    rows = getattr(client, "rows", [])
    return {"arm": "R", "scenario": sc["id"], "error": err, **m, **llm_stats(rows), "episode_wall_s": round(time.time() - t0, 2),
            "trace": str(r.trace_path) if r else None}, rows


def verified(sc, d, chat_factory, rows):
    Env = _make_env_class()
    t = task_of(sc)
    s33.TASK = t  # module global used by s33.planning_message / RobosuiteSource (this process only)
    t0 = time.time()
    with Env(spec=sc["disturbance"]) as env:
        s0 = env.reset(t, seed=sc["seed"])
        info = env.backend_info
        bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
        msg = s33.planning_message(s0, None, contracts())
        n0 = len(rows)
        src = s33.RobosuiteSource(d, chat_factory, bounds, clearance, contracts(), sha(msg.encode()))
        follower = pc.PlanFollower(source=src, max_replans=s33.MAX_REPLANS, tolerances=PHYSICAL_TOLERANCES)
        loop = AgentLoop(env, follower, trace_dir=d, **h.BUDGETS)
        r, err = None, None
        try:
            r = loop.run(t, seed=sc["seed"])
        except Exception as e:
            err = repr(e)
        m = metrics(loop.tracer.events, env, t, sc) if r else {"success": False, "termination": "harness_error"}
    atts = [a for cy in src.cycles for a in cy["attempts"]]
    return {"arm": "V", "scenario": sc["id"], "error": err, **m, **llm_stats(rows[n0:]),
            "initial_plan_valid": bool(atts and atts[0]["valid"]),
            "revisions_per_cycle": [len(cy["attempts"]) - 1 for cy in src.cycles],
            "verified_per_cycle": [cy["verified"] for cy in src.cycles], "replans": follower.replans,
            "divergences": [x for x in follower.log if x["event"] == "unexpected"], "follower_stopped": follower.stopped,
            "source_stop": src.stop, "initial_planning_message_sha256": sha(msg.encode()),
            "cycles": [{"cycle": cy["cycle"], "reason": cy["reason"], "from_step": cy["from_step"],
                        "planning_user_sha256": cy["planning_user_sha256"],
                        "attempts": [{k: a[k] for k in ("attempt", "content", "valid", "physical_actions", "failure",
                                                        "prompt_tokens", "completion_tokens", "request_s")} for a in cy["attempts"]]}
                       for cy in src.cycles],
            "episode_wall_s": round(time.time() - t0, 2), "trace": str(r.trace_path) if r else None}


def taxonomy(x):
    if x["success"]:
        return None
    if x.get("error") or x["termination"] in ("llm_error", "harness_error") or "length" in x.get("finish_reasons", []):
        return "infrastructure"
    if x["arm"] == "V":
        st = x.get("source_stop") or {}
        if st.get("why") == "INCONSISTENT_GRASP_STATE":
            return "physical control"
        fs = x.get("follower_stopped") or {}
        if fs.get("why") == "VERIFICATION_FAILED":
            return "recovery" if len(x["verified_per_cycle"]) > 1 else "verification"
        if fs.get("why") == "REPLAN_BUDGET_EXHAUSTED":
            return "recovery"
        if x["model_caused_rejections"]["physical_failed"]:
            return "physical control"
        return "monitoring"
    if x["disturbance"]["fired"]:
        return "recovery"
    if any(r["code"] in ("GRASP_SLIP", "POSTCONDITION_FAILED") for r in x["model_caused_rejections"]["physical_failed"]):
        return "physical control"
    return "planning"


# ------------------------------------------------------------------ preflight (scripted, no model)

class _ScriptedSource:
    def __init__(self, sc, bounds, clearance):
        self.sc, self.bounds, self.clearance, self.log = sc, bounds, clearance, []

    def __call__(self, state, reason):
        plan = self.sc["solution"] if reason is None else self.sc["recovery"]
        c = pc.check_plan(pc.parse_plan(json.dumps({"plan": plan}))[0], task_of(self.sc), state,
                          bounds=self.bounds, clearance=self.clearance)
        self.log.append({"reason": reason, "valid": c["valid"], "failure": c["failure"]})
        return {"ops": plan, "check": c} if c["valid"] else None


def shifted_turns(sc):
    """A reactive-style scripted sequence with one extra refused execute call (place outside reach) before the
    first goal place, so execute indices differ from the verified arm's; disturbance semantics must still match."""
    L = sc["layout"]
    blue, red, park, tgt = L["cube_blue"][1:], L["cube_red"][1:], L["parking"][1:], L["target"][1:]
    T = [[call("observe")], [call("pick", object_id="cube_blue", x=blue[0], y=blue[1])],
         [call("place", x=0.2, y=0.0)],  # refused by the worker (OUT_OF_WORKSPACE): an executed, failed call
         [call("place", x=park[0], y=park[1])]]
    if sc["disturbance"]["kind"] == "pre_pick":
        T += [[call("pick", object_id="cube_red", x=red[0], y=red[1])],  # disturbed: fails
              [call("pick", object_id="cube_red", x=MOVED[0], y=MOVED[1])], [call("place", x=tgt[0], y=tgt[1])]]
    else:
        T += [[call("pick", object_id="cube_red", x=red[0], y=red[1])],  # blue displaced at its start
              [call("place", x=tgt[0], y=tgt[1])], [call("pick", object_id="cube_blue", x=MOVED[0], y=MOVED[1])],
              [call("place", x=park[0], y=park[1])]]
    return T + [[call("finish", summary="done")]]


def preflight(out: Path):
    if out.exists():
        sys.exit(f"{out} exists")
    out.mkdir(parents=True)
    Env = _make_env_class()
    res = {}
    for sc in SCENARIOS:
        t = task_of(sc)
        with Env(spec=sc["disturbance"]) as env:
            s0 = env.reset(t, seed=sc["seed"])
            info = env.backend_info
            bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
            pre = pc.check_plan(pc.parse_plan(json.dumps({"plan": sc["solution"]}))[0], t, s0, bounds=bounds, clearance=clearance)
            src = _ScriptedSource(sc, bounds, clearance)
            fol = pc.PlanFollower(source=src, max_replans=1, tolerances=PHYSICAL_TOLERANCES)
            loop = AgentLoop(env, fol, trace_dir=out / "preflight" / sc["id"] / "V", **h.BUDGETS)
            r = loop.run(t, seed=sc["seed"])
            mv = metrics(loop.tracer.events, env, t, sc)
            row = {"solution_check_valid": pre["valid"], "solution_failure": pre["failure"], "success": mv["success"],
                   "physical_attempts": mv["physical_attempts"], "min_physical": sc["min_physical"],
                   "model_caused_rejections": mv["model_caused_rejections"]["count"],
                   "disturbance": mv["disturbance"], "divergences": [x for x in fol.log if x["event"] == "unexpected"],
                   "plan_checks": src.log}
            if sc["disturbance"]:
                r2 = AgentLoop(env, ScriptedLLM(shifted_turns(sc)), trace_dir=out / "preflight" / sc["id"] / "R_shifted", **h.BUDGETS)
                rr = r2.run(t, seed=sc["seed"])
                ms = metrics(r2.tracer.events, env, t, sc)
                fv, fs = mv["disturbance"]["fired"], ms["disturbance"]["fired"]
                row["shifted"] = {"success": ms["success"], "disturbance": ms["disturbance"], "actions": ms["actions"]}
                row["alignment"] = {"fired_once_both": len(fv) == 1 and len(fs) == 1,
                                    "same_semantic_call": bool(fv and fs) and (fv[0]["call"], fv[0]["args"].get("object_id")) ==
                                    (fs[0]["call"], fs[0]["args"].get("object_id")),
                                    "execute_index_verified": fv and fv[0]["execute_index"], "execute_index_shifted": fs and fs[0]["execute_index"],
                                    "same_move_applied": bool(fv and fs) and fv[0]["applied"]["to"] == fs[0]["applied"]["to"]}
        row["passed"] = bool(row["solution_check_valid"] and row["success"] and row["physical_attempts"] == sc["min_physical"]
                             and row["model_caused_rejections"] == 0
                             and (not sc["disturbance"] or (row["shifted"]["success"] and all(row["alignment"].values()))))
        res[sc["id"]] = row
        print(sc["id"], json.dumps({k: row[k] for k in ("passed", "success", "physical_attempts", "min_physical")}),
              json.dumps(row.get("alignment")))
    matrix = {"scenarios": SCENARIOS, "min_rationale": MIN_RATIONALE, "instruction": INSTRUCTION,
              "reactive_instruction": f"{INSTRUCTION}\n\n{contracts()}", "contracts": contracts(),
              "contracts_sha256": sha(contracts().encode()), "model": MODEL, "request": {"temperature": 0.0, "reasoning_effort": "none"},
              "budgets": {"agentloop": h.BUDGETS, "max_revisions": s33.MAX_REVISIONS, "max_replans": s33.MAX_REPLANS},
              "clearance": 0.09 + PLACE_TOL, "reach": REACH, "tolerances": PHYSICAL_TOLERANCES.__dict__,
              "run_order": [(sc["id"], arm) for sc in SCENARIOS for arm in ("R", "V")],
              "disturbance_alignment": "semantic (SemanticDisturbanceEnv); see module docstring",
              "system_prompt_sha256": sha(SYSTEM_PROMPT.encode()), "source_sha256": {p: sha((ROOT / p).read_bytes()) for p in SRC},
              "script_sha256": sha(Path(__file__).read_bytes()), "preflight": res}
    assert all(v["passed"] for v in res.values()), {k: v["passed"] for k, v in res.items()}
    raw = json.dumps(matrix, indent=1, default=str).encode()
    (out / "matrix.json").write_bytes(raw)
    (out / "matrix.sha256").write_text(hashlib.sha256(raw).hexdigest())
    os.chmod(out / "matrix.json", 0o444)
    print("frozen", hashlib.sha256(raw).hexdigest())


def run(out: Path):
    raw = (out / "matrix.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (out / "matrix.sha256").read_text().strip(), "matrix changed"
    m = json.loads(raw)
    assert m["script_sha256"] == sha(Path(__file__).read_bytes()) and m["source_sha256"] == {p: sha((ROOT / p).read_bytes()) for p in SRC}
    if (out / "results.json").exists():
        sys.exit("results.json exists (each episode runs once)")
    ident = c16.identity()
    assert ident["only_difference"] and ident["same_template"] and ident["same_model_info"]
    srv, pre_journal = load_only_context_check()
    assert srv["all_cmd_ctx"] == [c16.NUM_CTX] and srv["all_n_ctx"] == [c16.NUM_CTX], srv
    (out / "preload_journal.log").write_text(pre_journal)
    h.MODEL = MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f036:start")
    results, all_rows, abort = [], [], None
    for sc in SCENARIOS:
        for arm in ("R", "V"):
            d = out / "run" / sc["id"] / arm
            if arm == "R":
                x, rows = reactive(sc, d, c16.GuardedPCall)
            else:
                rows = []
                x = verified(sc, d, guarded_chat(rows), rows)
            all_rows += rows
            x["failure_category"] = taxonomy(x)
            results.append(x)
            (out / "partial.json").write_text(json.dumps(results, indent=1, default=str))
            print(sc["id"], arm, json.dumps({k: x.get(k) for k in ("success", "termination", "physical_attempts", "min_physical",
                                                                    "llm_calls", "model_latency_s", "episode_wall_s", "failure_category")}),
                  "rej:", x.get("model_caused_rejections", {}).get("count"), "dist:", [f["execute_index"] for f in x.get("disturbance", {}).get("fired", [])],
                  x.get("disturbance", {}).get("skipped"), flush=True)
            if x.get("failure_category") == "infrastructure":
                abort = f"{sc['id']}/{arm}: infrastructure ({x.get('error') or x['termination']})"
            if sc["disturbance"] and not x.get("disturbance", {}).get("fired") and x.get("physical_attempts", 0) > 0 \
                    and x.get("disturbance", {}).get("skipped"):
                abort = f"{sc['id']}/{arm}: disturbance alignment failed ({x['disturbance']['skipped']})"
            if abort:
                break
        if abort:
            break
    unload_all()
    end = h.provenance("f036:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc, srv_run = h.journal_counts(journal), c16.server_starts(journal)
    checks = {"journal_chat_requests_match": jc["chat"] == len(all_rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0,
              "thinking_off_verified": all(len(r.get("reasoning") or "") == 0 for r in all_rows),
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest") == ident["derived_digest"],
              "isolation_violations": h.check_pcall_rows(all_rows),
              "every_model_start_ctx_16384": all(c == c16.NUM_CTX for c in srv_run["all_cmd_ctx"]) and set(srv_run["all_n_ctx"]) <= {c16.NUM_CTX},
              "server_starts": srv_run["llama_server_starts"], "no_length_finish": all(r["finish_reason"] != "length" for r in all_rows),
              "max_context": max(((r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0) for r in all_rows), default=0),
              "source_unchanged": {p: sha((ROOT / p).read_bytes()) for p in SRC} == m["source_sha256"], "abort": abort}
    (out / "calls.jsonl").write_text("".join(json.dumps(x, default=str) + "\n" for x in all_rows))
    (out / "results.json").write_text(json.dumps({"checks": checks, "episodes": results,
                                                  "provenance": {"start": start, "end": end}}, indent=1, default=str))
    print(json.dumps(checks, default=str))


if __name__ == "__main__":
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    assert os.environ.get("ROBOT_AGENT_ROBOSUITE_PYTHON"), "set ROBOT_AGENT_ROBOSUITE_PYTHON"
    if mode == "preflight":
        preflight(out)
    elif mode == "run" and os.environ.get("F036_ALLOW") == "1":
        run(out)
    else:
        sys.exit("preflight <out> | F036_ALLOW=1 run <out>")
