#!/usr/bin/env python3
"""F034: Robosuite disturbance recovery with verified planning (evaluation only; uncommitted).

  python f034_eval.py preflight traces/f034_preflight_v1            scripted plans, one episode (no model)
  F033_ALLOW=1 python f034_eval.py swift traces/f034_swift_v1       one Swift episode (only if the preflight passed)

Scenario: F015 CLEAR (tests/test_robosuite_multi.TASK), seed 0, with the registered F017 C1 test-only disturbance:
RobosuiteEnv.test_perturb_at = {2: ("cube_red", -0.05, -0.08)}. The worker moves the resting red cube at the start of
execute call 2 (the planned pick of red), after client validation and F010 grounding; the shadow checker stays
fault-free. Detection = the follower's existing triggers (failed result -> EXECUTION_FAILURE; ok result whose state
differs from the prediction -> STATE_DEVIATION, PHYSICAL_TOLERANCES). Recovery = one replanning cycle from the fresh
observation (max_replans=1), same verification. Unchanged: worker, controller, RobosuiteEnv, skills, AgentLoop,
planner, plan_check, PlanFollower, f033_swift.py.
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
from robot_agent.world import WorldState

ROOT = h.ROOT
sha = h.sha
TASK = f33.TASK
DISTURBANCE = {2: ("cube_red", -0.05, -0.08)}  # F017 C1 (traces/f017_robustness_v1/matrix.json)
PK, PR = f33.PK, f33.PR
INITIAL = f33.PLAN
RECOVERY = [PK("cube_red"), PR("cube_red", "target"), {"op": "finish"}]  # hand-written, preflight only
MIN_PHYSICAL_AFTER_DISTURBANCE = 2  # red must still be picked and placed


def disturbance_report(ev):
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    outs = [e for e in ev if e["event"] == "env_outcome"]
    applied = [(o, o["outcome"]["info"]["test_perturbation"]) for o in outs if o["outcome"]["info"].get("test_perturbation")]
    res = {e["call_id"]: e for e in ev if e["event"] == "tool_result"}
    rep = {"applied_count": len(applied), "execute_calls_total": len(outs)}
    if applied:
        o, tp = applied[0]
        r = res[o["call_id"]]
        p = r["world_state"]["objects"][tp["object_id"]]["pose"]
        gc = next((g for g in ev if g["event"] == "grounding_check" and g["call_id"] == o["call_id"]), None)
        later = [x for x in ev if x["event"] == "tool_result" and x["seq"] > r["seq"]]
        rep |= {"trigger": tp, "call": {"name": calls[o["call_id"]]["name"], "args": calls[o["call_id"]]["args"]},
                "grounding_passed_before_move": gc and gc["ok"], "result_ok": r["ok"], "error": r["error"],
                "termination": o["outcome"]["info"].get("termination"), "control_steps": o["outcome"]["info"].get("control_steps"),
                "observed_pose_after": p, "observed_error_vs_target_m": round(math.hypot(p["x"] - tp["to"][0], p["y"] - tp["to"][1]), 5),
                "detection_latency_actions": 0 if not r["ok"] else None,
                "detection_latency_s": round(r["ts"] - next(x["ts"] for x in ev if x["event"] == "tool_call" and x["call_id"] == o["call_id"]), 3),
                "later_execute_calls_without_perturbation": all(not x["outcome"]["info"].get("test_perturbation")
                                                                for x in outs if x["seq"] > o["seq"]),
                "results_after_detection": len(later)}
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
        live_after = env.observe().model_dump(mode="json")
        env.test_perturb_at = {}
    ev = loop.tracer.events
    dist = disturbance_report(ev)
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    phys = [(calls[e["call_id"]]["name"], e["ok"], e["error"] and e["error"]["code"]) for e in ev
            if e["event"] == "tool_result" and calls[e["call_id"]]["name"] in ("pick", "place")]
    replan = rec[1] if len(rec) > 1 else None
    obs_after = next((e["world_state"] for e in ev if e["event"] == "tool_result" and calls[e["call_id"]]["name"] == "observe"
                      and e["seq"] > ev.index(next(x for x in ev if x["event"] == "env_outcome" and x["outcome"]["info"].get("test_perturbation")))), None)
    summary = {"success": r.success, "termination": r.reason, "physical": phys, "physical_actions": len(phys),
               "disturbance": dist, "follower_log": follower.log, "replans": follower.replans,
               "replan_trigger": replan and replan["reason"], "replan_state_red": replan and replan["state"]["objects"]["cube_red"]["pose"],
               "replan_state_equals_fresh_observation": bool(replan and obs_after and replan["state"] == obs_after),
               "recovery_plan_valid": replan and replan["valid"],
               "goal_check": [{"passed": g["passed"], "unmet": g["unmet"]} for g in ev if g["event"] == "goal_check"],
               "wall_s": round(time.time() - t0, 2)}
    summary["preflight_passed"] = bool(
        summary["success"] and dist["applied_count"] == 1 and dist.get("grounding_passed_before_move")
        and dist.get("result_ok") is False and dist.get("observed_error_vs_target_m", 1) < 0.005
        and dist.get("later_execute_calls_without_perturbation") and summary["replans"] == 1
        and summary["replan_state_equals_fresh_observation"] and summary["recovery_plan_valid"])
    (out / "results.json").write_text(json.dumps({"summary": summary, "plan_checks": rec, "final_state": live_after},
                                                 indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


def swift(out: Path):
    pre = json.loads((ROOT / "traces" / "f034_preflight_v1" / "results.json").read_text())["summary"]
    assert pre["preflight_passed"], "preflight did not pass"
    import f033_swift as s
    import robot_agent.robosuite_env as rse

    class DisturbedRobosuiteEnv(rse.RobosuiteEnv):  # attaches the registered disturbance; nothing else differs
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.test_perturb_at = dict(DISTURBANCE)

    rse.RobosuiteEnv = DisturbedRobosuiteEnv  # this process only; f033_swift.main imports it at call time
    (out.parent / (out.name + "_wrapper.json")).write_text(json.dumps({
        "wrapper": "f034_eval.py", "wrapper_sha256": sha(Path(__file__).read_bytes()),
        "f033_swift_sha256": sha((ROOT / "f033_swift.py").read_bytes()),
        "substitution": "robot_agent.robosuite_env.RobosuiteEnv -> subclass with test_perturb_at preset",
        "disturbance": DISTURBANCE, "task": TASK.model_dump(mode="json"),
        "preflight_results_sha256": sha((ROOT / "traces" / "f034_preflight_v1" / "results.json").read_bytes())}, indent=1))
    sys.argv = ["f033_swift.py", "run", str(out)]
    s.main()
    [trace] = sorted((out / "episode").glob("*.jsonl"))
    ev = [json.loads(l) for l in trace.read_text().splitlines()]
    res = json.loads((out / "results.json").read_text())
    rep = {"disturbance": disturbance_report(ev),
           "replan_cycles": [{"cycle": c["cycle"], "reason": c["reason"], "from_step": c["from_step"],
                              "red_pose": c["state"]["objects"]["cube_red"]["pose"], "holding": c["state"]["gripper"]["holding"],
                              "attempts": [{"attempt": a["attempt"], "valid": a["valid"], "content": a["content"],
                                            "failure": a["failure"], "tokens": [a["prompt_tokens"], a["completion_tokens"]],
                                            "request_s": a["request_s"]} for a in c["attempts"]]} for c in res["cycles"]]}
    (out / "f034_analysis.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep["disturbance"], default=str))


if __name__ == "__main__":
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    assert os.environ.get("ROBOT_AGENT_ROBOSUITE_PYTHON"), "set ROBOT_AGENT_ROBOSUITE_PYTHON"
    {"preflight": preflight, "swift": swift}[mode](out)
