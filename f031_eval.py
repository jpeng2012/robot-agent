#!/usr/bin/env python3
"""F031: cyclic dependency (two-cube swap), paired reactive vs verified-plan Swift (evaluation only; uncommitted).

  python f031_eval.py freeze traces/f031_v1   support checks + hand-written 6-action solution + manifest (no model calls)
  python f031_eval.py run    traces/f031_v1   F031_ALLOW=1; arm R (reactive) then arm V (verified plan), once each

Task: the committed SWAP layout (tests/test_policies.py): blue rests in `target`, red rests in `parking`; goals
in_region(cube_red, target) and in_region(cube_blue, parking), each cube occupying the other's target region. The
instruction is the frozen F011c unhinted sentence (no order, blocker, or staging hint). Same initial state for both arms.

Arm R: the unchanged production AgentLoop + SYSTEM_PROMPT + tools, Swift choosing every action (as F025 reactive).
Arm V: the F029 verified-plan protocol (f029_eval SwiftSource + plan_check.PlanFollower, 2 revisions per cycle, 1
replan) with the F030 planning message (F030 action contracts, imported unchanged). Both: Swift 27B, temperature 0,
thinking off, P-call isolation, AgentLoop budgets 20/8/2, execution validation, F010 grounding, verify, goal_check.
Note the arms differ by design in more than verification: arm V also gets the plan format and the action contracts.
"""
import json
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f029_eval as f29
import f030_eval as f30  # noqa: F401  (importing it installs the F030 contract planning message into f029_eval)
from f024_harness import unload_all
from robot_agent import plan_check as pc
from robot_agent.env import MockTabletopEnv
from robot_agent.goals import TaskSpec, check_goal
from robot_agent.llm import ScriptedLLM, call
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop
from robot_agent.skills import tool_schemas

sys.path.insert(0, str(h.ROOT / "tests"))
from test_policies import PARKING, SWAP, TARGET  # noqa: E402  (committed layout and goals)

ROOT = h.ROOT
sha = f29.sha
MODEL = f29.MODEL
INSTRUCTION = h.UNHINTED_RED_FIRST
MIN_PHYSICAL = 6
MIN_RATIONALE = ("each cube must be picked and placed at least once (4 actions); the first place of either cube "
                 "cannot be its goal region, which the other cube occupies, so one cube must be staged and re-picked "
                 "(+2): 6")
SRC = f29.SRC + ["f029_eval.py", "f030_eval.py", "tests/test_policies.py"]


def task() -> TaskSpec:
    return TaskSpec(name="f031_swap", instruction=INSTRUCTION, layout=dict(SWAP.layout), goal=list(SWAP.goal))


STAGE = (-0.25, 0.05)  # hand-written solution only; never shown to the model
SOLUTION = [{"op": "pick", "object_id": "cube_red"},
            {"op": "place", "object_id": "cube_red", "destination": {"x": STAGE[0], "y": STAGE[1]}},
            {"op": "pick", "object_id": "cube_blue"},
            {"op": "place", "object_id": "cube_blue", "destination": {"region": "parking"}},
            {"op": "pick", "object_id": "cube_red"},
            {"op": "place", "object_id": "cube_red", "destination": {"region": "target"}}, {"op": "finish"}]
NAIVE = [{"op": "pick", "object_id": "cube_red"},
         {"op": "place", "object_id": "cube_red", "destination": {"region": "target"}}, {"op": "finish"}]


def tool_metrics(ev):
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    res = [(calls[e["call_id"]], e) for e in ev if e["event"] == "tool_result"]
    phys = [(c, r) for c, r in res if c["name"] in ("open", "pick", "place")]
    return {"physical_calls": len(phys),
            "invalid_physical_actions": [{"call": c["name"], "args": c["args"], "code": r["error"]["code"]}
                                         for c, r in phys if not r["ok"]],
            "failed_tool_results": [{"call": c["name"], "code": r["error"]["code"]} for c, r in res if not r["ok"]],
            "actions": [{"call": c["name"], "args": c["args"], "ok": r["ok"],
                         "code": None if r["ok"] else r["error"]["code"]} for c, r in res]}


def outcome(r, env, ev, t):
    final = env.observe()
    m = tool_metrics(ev)
    ok = bool(r and r.success) and not check_goal(t, final) and final.gripper.holding is None
    return {"success": ok, "termination": r and r.reason, "unmet_at_end": check_goal(t, final), **m,
            "min_physical": MIN_PHYSICAL, "excess_physical": m["physical_calls"] - MIN_PHYSICAL if ok else None,
            "trace": str(r.trace_path) if r else None, "env_execute_calls": env.execute_calls}


def arm_reactive(out, client_factory):
    t, d = task(), out / "R"
    client = client_factory(d)
    env = MockTabletopEnv()
    loop = AgentLoop(env, client, trace_dir=d, **h.BUDGETS)
    t0, r, error = time.time(), None, None
    try:
        r = loop.run(t, seed=0)
    except Exception as e:  # harness error
        error = repr(e)
    wall = time.time() - t0
    rows = getattr(client, "rows", [])
    return {"arm": "R_reactive", "error": error, **outcome(r, env, loop.tracer.events, t),
            "initial_plan_valid": None, "revisions": None, "llm_calls": len(rows),
            "prompt_tokens": sum(x["prompt_tokens"] or 0 for x in rows),
            "completion_tokens": sum(x["completion_tokens"] or 0 for x in rows),
            "reasoning_chars": sum(len(x.get("reasoning") or "") for x in rows),
            "model_latency_s": round(sum(x["request_s"] for x in rows), 2), "episode_wall_s": round(wall, 2),
            "assistant_texts": [e.get("text") for e in loop.tracer.events if e["event"] == "llm_turn" and (e.get("text") or "").strip()]}, rows


def arm_verified(out, chat_factory):
    t, d = task(), out / "V"
    env = MockTabletopEnv()
    src = f29.SwiftSource(t, d, chat_factory)
    follower = pc.PlanFollower(source=src, max_replans=f29.MAX_REPLANS)
    loop = AgentLoop(env, follower, trace_dir=d, **h.BUDGETS)
    t0, r, error = time.time(), None, None
    try:
        r = loop.run(t, seed=0)
    except Exception as e:
        error = repr(e)
    wall = time.time() - t0
    atts = [a for c in src.cycles for a in c["attempts"]]
    for a in atts:
        a["diagnostics"] = {"pick_while_holding": None}
        ops, err = pc.parse_plan(a["content"])
        if not err:
            held, n = None, 0
            for o in ops:
                if o.op == "pick":
                    n += held is not None
                    held = o.object_id
                elif o.op == "place":
                    held = None
            first_place = next((o for o in ops if o.op == "place"), None)
            a["diagnostics"] = {"pick_while_holding": n,  # both goal regions start occupied by the other cube
                                "first_place_into_a_goal_region": first_place is not None
                                and getattr(first_place.destination, "region", None) in ("target", "parking")}
    return {"arm": "V_verified_plan", "error": error, **outcome(r, env, loop.tracer.events, t),
            "initial_plan_valid": bool(atts and atts[0]["valid"]),
            "revisions_per_cycle": [len(c["attempts"]) - 1 for c in src.cycles],
            "verified_per_cycle": [c["verified"] for c in src.cycles], "replans": follower.replans,
            "stopped": follower.stopped, "follower_log": follower.log, "llm_calls": len(atts),
            "prompt_tokens": sum(a["prompt_tokens"] or 0 for a in atts),
            "completion_tokens": sum(a["completion_tokens"] or 0 for a in atts),
            "reasoning_chars": sum(a["reasoning_chars"] for a in atts),
            "model_latency_s": round(sum(a["request_s"] for a in atts), 2), "episode_wall_s": round(wall, 2),
            "cycles": src.cycles}


def support_checks(out):
    """No source changes needed: two simultaneous goals, the checker and execution, on the committed SWAP layout."""
    t = task()
    s0 = MockTabletopEnv().reset(t, seed=0)
    c = {"two_goals": len(t.goal) == 2 and check_goal(t, s0) == [str(g) for g in t.goal],
         "each_cube_occupies_the_others_goal": (s0.objects["cube_blue"].pose.x, s0.objects["cube_blue"].pose.y) == TARGET
         and (s0.objects["cube_red"].pose.x, s0.objects["cube_red"].pose.y) == PARKING,
         "tools_without_containers": [x["name"] for x in tool_schemas(t)] == ["observe", "pick", "place", "finish"]}
    sol = pc.check_plan(pc.parse_plan(json.dumps({"plan": SOLUTION}))[0], t, s0)
    c["solution_checker_valid_6"] = sol["valid"] and sol["physical_actions"] == MIN_PHYSICAL
    naive = pc.check_plan(pc.parse_plan(json.dumps({"plan": NAIVE}))[0], t, s0)
    c["naive_rejected_with_blocker"] = (naive["failure"]["code"], naive["failure"]["blockers"]) == ("DESTINATION_OCCUPIED", ["cube_blue"])
    # the hand-written solution executed through the real AgentLoop (static PlanFollower)
    env = MockTabletopEnv()
    loop = AgentLoop(env, pc.PlanFollower(SOLUTION), trace_dir=out / "dry_run" / "solution", **h.BUDGETS)
    r = loop.run(t, seed=0)
    final = env.observe()
    c["solution_executes_6_goal_met"] = r.success and env.execute_calls == 6 and not check_goal(t, final)
    c["solution_final_matches_checker"] = ({k: final.model_dump(mode="json")[k] for k in ("objects", "gripper")}
                                           == {k: sol["final_state"][k] for k in ("objects", "gripper")})
    # arm V machinery with scripted replies (naive, then the solution): one revision, success, 6 actions
    scripted = f29.scripted_chat([NAIVE, SOLUTION])
    dv = arm_verified(out / "dry_run", scripted)
    c["arm_v_scripted"] = dv["success"] and dv["revisions_per_cycle"] == [1] and dv["physical_calls"] == 6
    c["arm_v_message_has_contracts"] = f30.CONTRACTS in dv["cycles"][0]["planning_user"]
    # arm R machinery with a scripted tool-calling client
    turns = [[call("observe")], [call("pick", object_id="cube_red", x=PARKING[0], y=PARKING[1])],
             [call("place", x=STAGE[0], y=STAGE[1])], [call("pick", object_id="cube_blue", x=TARGET[0], y=TARGET[1])],
             [call("place", x=PARKING[0], y=PARKING[1])], [call("pick", object_id="cube_red", x=STAGE[0], y=STAGE[1])],
             [call("place", x=TARGET[0], y=TARGET[1])], [call("finish", summary="done")]]
    dr, _ = arm_reactive(out / "dry_run", lambda d: ScriptedLLM(turns))
    c["arm_r_scripted"] = dr["success"] and dr["physical_calls"] == 6 and not dr["invalid_physical_actions"]
    assert all(c.values()), {k: v for k, v in c.items() if not v}
    return c, sol, naive


def main():
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    t = task()
    s0 = MockTabletopEnv().reset(t, seed=0)
    v_msg = f29.planning_message(t, s0, None)  # the F030 contract planning message
    hashes = {p: sha((ROOT / p).read_bytes()) for p in SRC}
    if mode == "freeze":
        out.mkdir(parents=True, exist_ok=False)
        checks, sol, naive = support_checks(out)
        m30 = json.loads((ROOT / "docs" / "f030" / "manifest.json").read_text())
        assert sha(f30.CONTRACTS) == m30["contracts_sha256"]
        man = {"task": t.model_dump(mode="json"), "instruction": INSTRUCTION, "min_physical": MIN_PHYSICAL,
               "min_rationale": MIN_RATIONALE, "hand_written_solution": SOLUTION, "support_checks": checks,
               "naive_check": naive["failure"] and {k: naive["failure"][k] for k in ("failed_step", "code", "blockers")},
               "arms": {"R": "production AgentLoop, SYSTEM_PROMPT, tool schemas; Swift chooses every action",
                        "V": "F029 verified-plan protocol with the F030 contract planning message"},
               "run_order": ["R", "V"], "arm_v_planning_message": v_msg, "arm_v_planning_message_sha256": sha(v_msg),
               "contracts_sha256": sha(f30.CONTRACTS), "reactive_first_user_message": f"Task: {t.instruction}",
               "reactive_tools_sha256": sha(json.dumps(tool_schemas(t), sort_keys=True)),
               "system_prompt_sha256": sha(SYSTEM_PROMPT), "model": MODEL, "request": f29.REQUEST,
               "max_revisions_per_cycle": f29.MAX_REVISIONS, "max_replans": f29.MAX_REPLANS, "agentloop_budgets": h.BUDGETS,
               "source_sha256": hashes, "script_sha256": sha(Path(__file__).read_bytes())}
        (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
        os.chmod(out / "manifest.json", 0o444)
        print(json.dumps(checks, indent=1))
        print(v_msg)
        return
    if mode != "run" or os.environ.get("F031_ALLOW") != "1":
        sys.exit("run requires F031_ALLOW=1")
    man = json.loads((out / "manifest.json").read_text())
    assert man["source_sha256"] == hashes and man["script_sha256"] == sha(Path(__file__).read_bytes()), "frozen code changed"
    assert man["arm_v_planning_message_sha256"] == sha(v_msg) and man["system_prompt_sha256"] == sha(SYSTEM_PROMPT)
    if (out / "results.json").exists():
        sys.exit("results.json exists (each arm runs exactly once)")
    h.MODEL = MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f031:start")
    rr, r_rows = arm_reactive(out / "run", h.PCallOllama)
    v_rows = []
    vv = arm_verified(out / "run", f29.swift_chat(v_rows))
    unload_all()
    end = h.provenance("f031:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc = h.journal_counts(journal)
    rows = r_rows + v_rows
    atts = [a for c in vv["cycles"] for a in c["attempts"]]
    checks = {"journal_chat_requests_match": jc["chat"] == len(rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0,
              "thinking_off_verified": rr["reasoning_chars"] == 0 and vv["reasoning_chars"] == 0,
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest"),
              "isolation_violations": h.check_pcall_rows(rows),
              "arm_v_no_tool_calls_returned": all(not a["tool_calls"] for a in atts),
              "finish_reason_stop": all(x["finish_reason"] == "stop" for x in v_rows)
              and all(x["finish_reason"] in ("stop", "tool_calls") for x in r_rows),
              "source_unchanged": {p: sha((ROOT / p).read_bytes()) for p in SRC} == hashes,
              "no_harness_errors": rr["error"] is None and vv["error"] is None}
    (out / "run" / "R" / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r_rows))
    (out / "calls_V.jsonl").write_text("".join(json.dumps(x) + "\n" for x in v_rows))
    (out / "results.json").write_text(json.dumps({"checks": checks, "R": rr, "V": vv,
                                                  "provenance": {"start": start, "end": end}}, indent=1, default=str))
    keys = ("arm", "success", "termination", "unmet_at_end", "initial_plan_valid", "revisions_per_cycle", "replans",
            "invalid_physical_actions", "failed_tool_results", "physical_calls", "excess_physical", "llm_calls",
            "prompt_tokens", "completion_tokens", "model_latency_s", "episode_wall_s", "stopped")
    for x in (rr, vv):
        print(json.dumps({k: x.get(k) for k in keys}, default=str))
    print("R actions:", json.dumps([(a["call"], a["args"], a["ok"] or a["code"]) for a in rr["actions"]]))
    print("R texts:", json.dumps(rr["assistant_texts"])[:1500])
    for c in vv["cycles"]:
        for a in c["attempts"]:
            print(f"  V cycle {c['cycle']} attempt {a['attempt']} valid={a['valid']} {a['content']}")
            if a["failure"]:
                print("    ->", json.dumps({k: a["failure"][k] for k in ("failed_step", "code", "detail", "blockers")}))
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
