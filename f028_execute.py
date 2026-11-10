#!/usr/bin/env python3
"""F028: replay the preserved, checker-valid Swift v2 plan through the unchanged AgentLoop (mock; no model calls).

  python f028_execute.py traces/f028_v1      writes traces/f028_v1/execute/ only

The plan is read from the preserved v2 raw response, re-checked by plan_check in a fresh shadow env, then issued one
op per turn by the parity-tested scripted Follower (tests/test_plan_check.py): pick xy from the latest delivered
state, place xy from the plan or the region centre. It never repairs or reorders; at the first failed result it stops
(two text-only turns -> llm_stopped). Every call passes the normal validate_call, F010 grounding, env.execute, verify
and goal_check. Scored with the frozen F025 scorer.
"""
import json
import sys
import time
from pathlib import Path

import f011c_eval as h
import f025_eval as f25
import f028_eval as e
from robot_agent import plan_check as pc
from robot_agent.loop import AgentLoop

sys.path.insert(0, str(e.ROOT / "tests"))
from test_plan_check import Follower  # noqa: E402  (the scripted client the parity tests validated)


def main():
    out = e.ROOT / "traces" / Path(sys.argv[1]).name
    d = out / "execute"
    if d.exists():
        sys.exit("execute/ exists (exactly one episode)")
    man = json.loads((out / "manifest.json").read_text())
    raw25, task, _, state, user = e.setup()
    assert man["planning_user_sha256"] == e.sha(user), "F025 nominal task / planning message changed"
    assert man["source_sha256"] == {p: e.sha((e.ROOT / p).read_bytes()) for p in e.SRC}, "checker or rules changed"
    r2 = json.loads((out / "repair2" / "results.json").read_text())
    raw = json.loads((out / "repair2" / "responses" / "t00.json").read_bytes())["choices"][0]["message"]["content"]
    assert raw == r2["attempt"]["content"], "v2 plan differs from the raw response"
    ops, err = pc.parse_plan(raw)
    assert err is None
    pre = pc.check_plan(ops, task, state)  # independent re-validation before execution
    assert pre["valid"] and pre == r2["attempt"]["check"], "v2 no longer valid / not reproduced"
    plan = [o.model_dump() for o in ops]

    nominal = next(x for x in f25.EPISODES if x["id"] == "N1")
    env = f25.env_of(nominal)  # the F025 nominal env (no faults)
    follower = Follower(plan)
    loop = AgentLoop(env, follower, trace_dir=d, **h.BUDGETS)
    t0 = time.perf_counter()
    r = loop.run(task, seed=0)
    exec_wall = time.perf_counter() - t0
    ev = loop.tracer.events

    calls = {x["call_id"]: x for x in ev if x["event"] == "tool_call"}
    outcomes = {x["call_id"]: x for x in ev if x["event"] == "env_outcome"}
    steps = []
    for res in (x for x in ev if x["event"] == "tool_result"):
        c = calls[res["call_id"]]
        ws = res["world_state"]
        steps.append({"plan_step": follower.issued.get(res["call_id"]), "call": c["name"], "args": c["args"],
                      "ok": res["ok"], "error": res["error"], "executed": res["call_id"] in outcomes,
                      "holding_after": ws["gripper"]["holding"],
                      "poses_after": {k: [o["pose"]["x"], o["pose"]["y"], o["pose"]["z"]] for k, o in ws["objects"].items()
                                      if o["kind"] == "cube"}, "box_open": ws["objects"]["box"].get("open")})
    failed = [s for s in steps if not s["ok"]]
    goal = [x for x in ev if x["event"] == "goal_check"]
    final = env.observe().model_dump(mode="json")
    predicted = pre["final_state"]
    score = f25.score(ev, env)
    f25_n1 = next(x for x in json.loads((e.ROOT / "docs/f025/reactive/results_rescored.json").read_text())["rows"]
                  if x["episode"] == "N1")
    planning = [json.loads((out / "results.json").read_text())["summary"], r2["attempt"]]
    plan_calls, plan_lat = 3, round(sum(a["request_s"] for a in json.loads((out / "results.json").read_text())["attempts"])
                                    + r2["attempt"]["request_s"], 2)
    summary = {"success": r.success, "termination": r.reason, "scored": {k: score.get(k) for k in
               ("success", "dependency_order_violations", "invalid_actions", "physical_calls", "first_physical_action")},
               "unexpected_failures": failed, "goal_check": goal, "agentloop_llm_turns": r.llm_turns,
               "scripted_turns_are_not_model_calls": True, "env_execute_calls": env.execute_calls,
               "final_matches_checker_prediction": (final["objects"], final["gripper"]) ==
                                                   (predicted["objects"], predicted["gripper"]),
               "execution_wall_s": round(exec_wall, 3), "loop_wall_s": r.wall_time_s,
               "planning_llm_calls": plan_calls, "planning_model_latency_s": plan_lat,
               "end_to_end_s": round(plan_lat + exec_wall, 2), "trace": str(r.trace_path)}
    comparison = {"F025_reactive_N1": {"success": f25_n1["success"], "invalid_actions": len(f25_n1["invalid_actions"])
                                       if isinstance(f25_n1["invalid_actions"], list) else f25_n1["invalid_actions"],
                                       "physical_calls": f25_n1["physical_calls"], "llm_calls": f25_n1["llm_calls"],
                                       "model_latency_s": f25_n1["model_latency_s"], "episode_wall_s": f25_n1["episode_wall_s"]}}
    (d / "results.json").write_text(json.dumps({"plan": plan, "precheck": pre, "steps": steps, "summary": summary,
                                                "comparison": comparison, "planning_record": planning,
                                                "final_state": final}, indent=1, default=str))
    for s in steps:
        print(s["plan_step"], s["call"], json.dumps(s["args"]), "ok" if s["ok"] else s["error"], s["holding_after"],
              s["poses_after"], "box_open" if s["box_open"] else "")
    print(json.dumps(summary, default=str))
    print(json.dumps(comparison))


if __name__ == "__main__":
    main()
