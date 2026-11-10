#!/usr/bin/env python3
"""F035: post-success state divergence in Robosuite (evaluation only; uncommitted).

  python f035_eval.py preflight traces/f035_preflight_v1            scripted plans, one episode (no model)
  F033_ALLOW=1 python f035_eval.py swift traces/f035_swift_v1       one Swift episode (only if the preflight passed)

Scenario: F015 CLEAR, seed 0. Registered disturbance (existing test-only hook, no code change):
RobosuiteEnv.test_perturb_at = {2: ("cube_blue", -0.05, -0.08)}. After the place of blue into parking has succeeded
(execute call 1, verified), the worker moves the resting blue cube out of parking at the start of execute call 2 (the
planned pick of red, which does not involve blue). The pick of red is expected to succeed; its successful result carries
a state in which blue differs from the fault-free shadow prediction by ~0.30 m, i.e. the follower's STATE_DEVIATION
trigger (PHYSICAL_TOLERANCES). Limitation of the hook: a move can only be applied at the start of an execute call, so the
divergence is revealed by the next (successful) action's result, not by an observation between calls.
(-0.05, -0.08) is the F017 "valid, free, reachable" point (tests/test_robosuite_multi.MOVED).
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f033_eval as f33
from robot_agent import plan_check as pc
from robot_agent.executor import PHYSICAL_TOLERANCES
from robot_agent.loop import AgentLoop
from robot_agent.skills import PLACE_TOL

ROOT = h.ROOT
sha = h.sha
TASK = f33.TASK
DISTURBANCE = {2: ("cube_blue", -0.05, -0.08)}
PK, PR = f33.PK, f33.PR
INITIAL = f33.PLAN
RECOVERY = [PR("cube_red", "target"), PK("cube_blue"), PR("cube_blue", "parking"), {"op": "finish"}]  # preflight only


def divergence_report(ev, follower_log):
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    outs = [e for e in ev if e["event"] == "env_outcome"]
    res = {e["call_id"]: e for e in ev if e["event"] == "tool_result"}
    applied = [(o, o["outcome"]["info"]["test_perturbation"]) for o in outs if o["outcome"]["info"].get("test_perturbation")]
    rep = {"applied_count": len(applied), "execute_calls_total": len(outs)}
    if not applied:
        return rep
    o, tp = applied[0]
    r = res[o["call_id"]]
    ver = next((v for v in ev if v["event"] == "verify" and v["call_id"] == o["call_id"]), None)
    p = r["world_state"]["objects"][tp["object_id"]]["pose"]
    prev_place = [x for x in ev if x["event"] == "tool_result" and x["seq"] < r["seq"]
                  and calls[x["call_id"]]["name"] == "place" and x["ok"]]
    dev = next((x for x in follower_log if x["event"] == "unexpected"), None)
    rep |= {"trigger": tp, "affected_call": {"name": calls[o["call_id"]]["name"], "args": calls[o["call_id"]]["args"]},
            "displaced_cube_was_held": r["world_state"]["gripper"]["holding"] == tp["object_id"],
            "preceding_successful_place": prev_place and {"args": calls[prev_place[-1]["call_id"]]["args"],
                                                          "pose_before_move": prev_place[-1]["world_state"]["objects"][tp["object_id"]]["pose"]},
            "skill_result_ok": r["ok"], "env_reported_ok": o["outcome"]["ok"], "verify_ok": ver and ver["ok"],
            "termination": o["outcome"]["info"].get("termination"),
            "observed_pose_after": p, "observed_error_vs_target_m": round(math.hypot(p["x"] - tp["to"][0], p["y"] - tp["to"][1]), 5),
            "detection": dev, "detected_on_affected_call": bool(dev) and dev.get("step") == 2,
            "later_execute_calls_without_perturbation": all(not x["outcome"]["info"].get("test_perturbation")
                                                            for x in outs if x["seq"] > o["seq"])}
    return rep


def preflight(out: Path):
    from robot_agent.robosuite_env import RobosuiteEnv
    if out.exists():
        sys.exit(f"{out} exists (exactly one preflight)")
    out.mkdir(parents=True)
    rec = []
    t0 = time.time()
    with RobosuiteEnv(scene="two_cube") as env:
        env.test_perturb_at = dict(DISTURBANCE)
        s_reset = env.reset(TASK, seed=0)
        info = env.backend_info
        bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
        (out / "manifest.json").write_text(json.dumps({
            "task": TASK.model_dump(mode="json"), "seed": 0, "disturbance": DISTURBANCE, "initial_plan": INITIAL,
            "recovery_plan": RECOVERY, "bounds": bounds, "clearance": clearance, "tolerances": PHYSICAL_TOLERANCES.__dict__,
            "max_replans": 1, "backend_info": info, "script_sha256": sha(Path(__file__).read_bytes()),
            "source_sha256": {p: sha((ROOT / p).read_bytes()) for p in f33.SRC}}, indent=1, default=str))

        def source(state, reason):
            plan = INITIAL if reason is None else RECOVERY
            c = pc.check_plan(pc.parse_plan(json.dumps({"plan": plan}))[0], TASK, state, bounds=bounds, clearance=clearance)
            rec.append({"reason": reason, "state": state.model_dump(mode="json"), "plan": plan, "valid": c["valid"],
                        "failure": c["failure"], "predicted_states": c["predicted_states"]})
            return {"ops": plan, "check": c} if c["valid"] else None

        follower = pc.PlanFollower(source=source, max_replans=1, tolerances=PHYSICAL_TOLERANCES)
        loop = AgentLoop(env, follower, trace_dir=out / "episode", **h.BUDGETS)
        r = loop.run(TASK, seed=0)
        final = env.observe().model_dump(mode="json")
        env.test_perturb_at = {}
    ev = loop.tracer.events
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    rep = divergence_report(ev, follower.log)
    obs = [e for e in ev if e["event"] == "tool_result" and calls[e["call_id"]]["name"] == "observe"]
    phys = [(calls[e["call_id"]]["name"], e["ok"], e["error"] and e["error"]["code"]) for e in ev
            if e["event"] == "tool_result" and calls[e["call_id"]]["name"] in ("pick", "place")]
    replan = rec[1] if len(rec) > 1 else None
    summary = {"success": r.success, "termination": r.reason, "physical": phys, "physical_actions": len(phys),
               "divergence": rep, "follower_log": follower.log, "replans": follower.replans,
               "replan_state_equals_fresh_observation": bool(replan and len(obs) > 1 and replan["state"] == obs[-1]["world_state"]),
               "replan_state_holding": replan and replan["state"]["gripper"]["holding"],
               "replan_state_blue": replan and replan["state"]["objects"]["cube_blue"]["pose"],
               "recovery_plan_valid": replan and replan["valid"],
               "goal_check": [{"passed": g["passed"], "unmet": g["unmet"]} for g in ev if g["event"] == "goal_check"],
               "wall_s": round(time.time() - t0, 2)}
    summary["preflight_passed"] = bool(
        summary["success"] and rep["applied_count"] == 1 and not rep["displaced_cube_was_held"] and rep["skill_result_ok"]
        and rep["verify_ok"] and rep["observed_error_vs_target_m"] < 0.005 and rep["detected_on_affected_call"]
        and rep["detection"]["trigger"] == "STATE_DEVIATION" and rep["later_execute_calls_without_perturbation"]
        and summary["replans"] == 1 and summary["replan_state_equals_fresh_observation"] and summary["recovery_plan_valid"]
        and not [p for p in phys if not p[1]])
    (out / "results.json").write_text(json.dumps({"summary": summary, "plan_checks": rec, "final_state": final},
                                                 indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


def swift(out: Path):
    pre = json.loads((ROOT / "traces" / "f035_preflight_v1" / "results.json").read_text())["summary"]
    assert pre["preflight_passed"], "preflight did not pass"
    import f033_swift as s
    import robot_agent.robosuite_env as rse

    class DisturbedRobosuiteEnv(rse.RobosuiteEnv):  # attaches the registered disturbance; nothing else differs
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.test_perturb_at = dict(DISTURBANCE)

    rse.RobosuiteEnv = DisturbedRobosuiteEnv  # this process only; f033_swift.main imports it at call time
    (out.parent / (out.name + "_wrapper.json")).write_text(json.dumps({
        "wrapper": "f035_eval.py", "wrapper_sha256": sha(Path(__file__).read_bytes()),
        "f033_swift_sha256": sha((ROOT / "f033_swift.py").read_bytes()),
        "substitution": "robot_agent.robosuite_env.RobosuiteEnv -> subclass with test_perturb_at preset",
        "disturbance": DISTURBANCE, "task": TASK.model_dump(mode="json"),
        "preflight_results_sha256": sha((ROOT / "traces" / "f035_preflight_v1" / "results.json").read_bytes())}, indent=1))
    sys.argv = ["f033_swift.py", "run", str(out)]
    s.main()
    [trace] = sorted((out / "episode").glob("*.jsonl"))
    ev = [json.loads(l) for l in trace.read_text().splitlines()]
    res = json.loads((out / "results.json").read_text())
    log = [x for x in res["summary"]["replanning_events"]]
    rep = {"divergence": divergence_report(ev, log),
           "replan_cycles": [{"cycle": c["cycle"], "reason": c["reason"], "from_step": c["from_step"],
                              "holding": c["state"]["gripper"]["holding"],
                              "cube_poses": {k: c["state"]["objects"][k]["pose"] for k in ("cube_red", "cube_blue")},
                              "planning_user": c["planning_user"],
                              "attempts": [{"attempt": a["attempt"], "valid": a["valid"], "content": a["content"],
                                            "failure": a["failure"], "tokens": [a["prompt_tokens"], a["completion_tokens"]],
                                            "request_s": a["request_s"]} for a in c["attempts"]]} for c in res["cycles"]]}
    outs = {e["call_id"]: e for e in ev if e["event"] == "env_outcome"}
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    rep["failed_physical_attribution"] = [
        {"call": calls[e["call_id"]]["name"], "code": e["error"]["code"],
         "attribution": "disturbance_induced" if (outs.get(e["call_id"]) or {}).get("outcome", {}).get("info", {}).get("test_perturbation") else "model_caused"}
        for e in ev if e["event"] == "tool_result" and calls[e["call_id"]]["name"] in ("pick", "place") and not e["ok"]]
    (out / "f035_analysis.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep["divergence"].items()}, default=str))
    print(json.dumps(rep["failed_physical_attribution"]))


if __name__ == "__main__":
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    assert os.environ.get("ROBOT_AGENT_ROBOSUITE_PYTHON"), "set ROBOT_AGENT_ROBOSUITE_PYTHON"
    {"preflight": preflight, "swift": swift}[mode](out)
