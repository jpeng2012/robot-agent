#!/usr/bin/env python3
"""F032: reactive vs plan-only vs verified-plan on a three-cube dependency chain (evaluation only; uncommitted).

  python f032_eval.py freeze traces/f032_v1   hand-written validation, model identity, load-only context check, manifest
  F032_ALLOW=1 python f032_eval.py run traces/f032_v1   A, then B, then C; one episode each

Task (registered): target holds blue, parking holds green, storage is free, red rests outside every region. Goals:
red->target, blue->parking, green->storage. A transitive (depth-2) chain: of the six direct orderings only
green, blue, red is valid; no staging is needed; minimum 6 physical actions. The instruction mentions the goals in
the reverse of the dependency order (as F011c's unhinted red-first sentence), with no hint.

A reactive:  production AgentLoop + SYSTEM_PROMPT + tools; the F030 action contracts appended to the task instruction
             (the system prompt is not modified); Swift selects every tool call.
B plan-only: one F030 planning call (contracts + plan format); the plan is executed as written by the static
             plan_check.PlanFollower through AgentLoop (normal validation); stop at the first failure; no fallback.
C verified:  B's initial plan (reused, not regenerated) checked by plan_check; first failure fed back; at most two
             revisions in the same conversation; only a verified plan is executed (closed-loop follower, F029 budgets).
All: swift15-27b:iq3xxs-ctx16k (base weights + num_ctx 16384, verified), temperature 0, thinking off, P-call
isolation, AgentLoop budgets 20/8/2; any finish_reason "length" aborts the episode.
"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import f011c_eval as h
import f029_eval as f29
import f030_eval as f30  # importing installs the F030 contract planning message into f029_eval
import f031_ctx16k as c16
from f024_harness import unload_all
from f031_eval import tool_metrics
from robot_agent import plan_check as pc
from robot_agent.env import MockTabletopEnv
from robot_agent.goals import InRegion, TaskSpec, check_goal
from robot_agent.llm import ScriptedLLM, call
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop
from robot_agent.skills import tool_schemas
from robot_agent.world import REGION_HALF

ROOT = h.ROOT
sha = f29.sha
MODEL = c16.MODEL
TARGET, PARKING, STORAGE, RED0 = (0.05, 0.30), (-0.25, 0.30), (0.30, -0.30), (0.10, -0.20)
INSTRUCTION = "Put the red cube in the target region, the blue cube in the parking region and the green cube in the storage region."
MIN_PHYSICAL = 6
MIN_RATIONALE = "each of the three cubes must be picked and placed at least once; green, blue, red achieves 6 without staging"
SRC = f29.SRC + ["f029_eval.py", "f030_eval.py", "f031_eval.py", "f031_ctx16k.py"]


def goal(o, r):
    return InRegion(obj=o, region=r, half_x=REGION_HALF, half_y=REGION_HALF)


def task(instruction=INSTRUCTION) -> TaskSpec:
    return TaskSpec(name="f032_chain", instruction=instruction,
                    layout={"target": ("target_region", *TARGET), "parking": ("target_region", *PARKING),
                            "storage": ("target_region", *STORAGE), "cube_red": ("cube", *RED0),
                            "cube_blue": ("cube", *TARGET), "cube_green": ("cube", *PARKING)},
                    goal=[goal("cube_red", "target"), goal("cube_blue", "parking"), goal("cube_green", "storage")])


REACTIVE_INSTRUCTION = f"{INSTRUCTION}\n\n{f30.CONTRACTS}"
PK = lambda o: {"op": "pick", "object_id": o}  # noqa: E731
PR = lambda o, r: {"op": "place", "object_id": o, "destination": {"region": r}}  # noqa: E731
FIN = {"op": "finish"}
SOLUTION = [PK("cube_green"), PR("cube_green", "storage"), PK("cube_blue"), PR("cube_blue", "parking"),
            PK("cube_red"), PR("cube_red", "target"), FIN]  # hand-written validation only; never shown to the model
MOVES = {"cube_red": "target", "cube_blue": "parking", "cube_green": "storage"}


def check(plan, t, s):
    return pc.check_plan(pc.parse_plan(json.dumps({"plan": plan}))[0], t, s)


def outcome(r, env, ev, t):
    final = env.observe()
    m = tool_metrics(ev)
    ok = bool(r and r.success) and not check_goal(t, final) and final.gripper.holding is None
    return {"success": ok, "termination": r and r.reason, "unmet_at_end": check_goal(t, final), **m,
            "min_physical": MIN_PHYSICAL, "excess_physical": m["physical_calls"] - MIN_PHYSICAL if ok else None,
            "env_execute_calls": env.execute_calls, "trace": str(r.trace_path) if r else None}


def order_diagnostics(content):
    ops, err = pc.parse_plan(content)
    if err:
        return {"parse": err["status"]}
    goal_places = [o.object_id for o in ops if o.op == "place" and getattr(o.destination, "region", None) == MOVES.get(o.object_id)]
    staging = sum(1 for o in ops if o.op == "place" and getattr(o.destination, "region", None) is None)
    return {"goal_place_order": goal_places, "dependency_order": goal_places == ["cube_green", "cube_blue", "cube_red"],
            "staging_places": staging}


# ------------------------------------------------------------------ clients

def guarded_chat(rows):
    """f029_eval.swift_chat with the finish_reason=length guard (c16.GuardedPCall)."""
    def make(d):
        client = c16.GuardedPCall(d)

        def chat(messages):
            resp = client._post("/chat/completions", {"model": MODEL, "messages": messages, **f29.REQUEST})
            msg, row = resp["choices"][0]["message"], client.rows[-1]
            rows.append({**row, "dir": str(d)})
            return msg.get("content") or "", {"tool_calls": msg.get("tool_calls"), "prompt_tokens": row["prompt_tokens"],
                                              "completion_tokens": row["completion_tokens"], "request_s": row["request_s"],
                                              "finish_reason": row["finish_reason"], "reasoning_chars": len(row.get("reasoning") or "")}
        return chat
    return make


def reuse_first(first: dict, inner_factory):
    """C: the first planning reply is B's recorded reply (no model call); the request must be byte-identical to B's."""
    def make(d):
        inner = inner_factory(d)
        state = {"used": False}

        def chat(messages):
            if not state["used"]:
                state["used"] = True
                assert messages == first["messages"], "C's initial planning request differs from B's"
                return first["content"], {**first["meta"], "reused_from_B": True, "request_s": 0.0}
            return inner(messages)
        return chat
    return make


# ------------------------------------------------------------------ arms

def arm_a(out, client_factory):
    t, d = task(REACTIVE_INSTRUCTION), out / "A"
    client = client_factory(d)
    env = MockTabletopEnv()
    loop = AgentLoop(env, client, trace_dir=d, **h.BUDGETS)
    t0, r, err = time.time(), None, None
    try:
        r = loop.run(t, seed=0)
    except Exception as e:
        err = repr(e)
    wall = time.time() - t0
    rows = getattr(client, "rows", [])
    return {"arm": "A_reactive", "error": err, **outcome(r, env, loop.tracer.events, task()),
            "llm_calls": len(rows), "prompt_tokens": sum(x["prompt_tokens"] or 0 for x in rows),
            "completion_tokens": sum(x["completion_tokens"] or 0 for x in rows),
            "reasoning_chars": sum(len(x.get("reasoning") or "") for x in rows),
            "model_latency_s": round(sum(x["request_s"] for x in rows), 2), "episode_wall_s": round(wall, 2),
            "per_call": [{"k": x["k"], "prompt_tokens": x["prompt_tokens"], "completion_tokens": x["completion_tokens"],
                          "finish_reason": x["finish_reason"]} for x in rows]}, rows


def arm_b(out, chat_factory):
    """One planning call; the plan is executed as written; stops at the first failure (static follower)."""
    t, d = task(), out / "B"
    s0 = MockTabletopEnv().reset(t, seed=0)
    user = f29.planning_message(t, s0, None)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    t0 = time.time()
    content, meta = chat_factory(d / "plan")(messages)
    ops, perr = pc.parse_plan(content)
    pred = pc.check_plan(ops, t, s0) if perr is None else None  # recorded for analysis only; never shown or used
    env = MockTabletopEnv()
    r, ev, err = None, [], None
    if perr is None:
        follower = pc.PlanFollower([o.model_dump() for o in ops])
        loop = AgentLoop(env, follower, trace_dir=d, **h.BUDGETS)
        try:
            r = loop.run(t, seed=0)
        except Exception as e:
            err = repr(e)
        ev = loop.tracer.events
    wall = time.time() - t0
    res = {"arm": "B_plan_only", "error": err, "plan": content, "parse": perr or {"status": "ok"},
           "initial_plan_valid": bool(pred and pred["valid"]),
           "checker_prediction_not_used": pred and {"valid": pred["valid"], "failure": pred["failure"] and {
               k: pred["failure"][k] for k in ("failed_step", "code", "blockers")}},
           "diagnostics": order_diagnostics(content), "llm_calls": 1, "prompt_tokens": meta["prompt_tokens"],
           "completion_tokens": meta["completion_tokens"], "reasoning_chars": meta["reasoning_chars"],
           "model_latency_s": round(meta["request_s"], 2), "episode_wall_s": round(wall, 2), "finish_reason": meta["finish_reason"]}
    if perr is None:
        res |= outcome(r, env, ev, t)
    else:
        res |= {"success": False, "termination": "plan_unparseable", "physical_calls": 0, "invalid_physical_actions": []}
    return res, {"messages": messages, "content": content, "meta": meta}


def arm_c(out, chat_factory):
    t, d = task(), out / "C"
    env = MockTabletopEnv()
    src = f29.SwiftSource(t, d, chat_factory)
    follower = pc.PlanFollower(source=src, max_replans=f29.MAX_REPLANS)
    loop = AgentLoop(env, follower, trace_dir=d, **h.BUDGETS)
    t0, r, err = time.time(), None, None
    try:
        r = loop.run(t, seed=0)
    except Exception as e:
        err = repr(e)
    wall = time.time() - t0
    atts = [a for c in src.cycles for a in c["attempts"]]
    for a in atts:
        a["diagnostics"] = order_diagnostics(a["content"])
    new = [a for a in atts if not a.get("reused_from_B")]
    return {"arm": "C_verified_plan", "error": err, **outcome(r, env, loop.tracer.events, t),
            "initial_plan_valid": bool(atts and atts[0]["valid"]), "initial_plan_reused_from_B": bool(atts and atts[0].get("reused_from_B")),
            "revisions_per_cycle": [len(c["attempts"]) - 1 for c in src.cycles], "verified_per_cycle": [c["verified"] for c in src.cycles],
            "repair_valid": bool(atts) and not atts[0]["valid"] and any(a["valid"] for a in atts[1:]),
            "replans": follower.replans, "stopped": follower.stopped, "follower_log": follower.log,
            "llm_calls_new": len(new), "llm_calls_including_reused": len(atts),
            "prompt_tokens": sum(a["prompt_tokens"] or 0 for a in new), "completion_tokens": sum(a["completion_tokens"] or 0 for a in new),
            "reasoning_chars": sum(a["reasoning_chars"] for a in new),
            "model_latency_s": round(sum(a["request_s"] for a in new), 2), "episode_wall_s": round(wall, 2), "cycles": src.cycles}


# ------------------------------------------------------------------ freeze-time validation (no inference)

def validation(out):
    t = task()
    s0 = MockTabletopEnv().reset(t, seed=0)
    v = {"solution_valid_6": (lambda c: c["valid"] and c["physical_actions"] == 6)(check(SOLUTION, t, s0)),
         "solution_uses_no_staging": order_diagnostics(json.dumps({"plan": SOLUTION}))["staging_places"] == 0}
    import itertools
    v["direct_orderings_valid"] = {"-".join(p): check([x for o in p for x in (PK(o), PR(o, MOVES[o]))] + [FIN], t, s0)["valid"]
                                   for p in itertools.permutations(MOVES)}
    assert [k for k, ok in v["direct_orderings_valid"].items() if ok] == ["cube_green-cube_blue-cube_red"]
    env = MockTabletopEnv()
    loop = AgentLoop(env, pc.PlanFollower(SOLUTION), trace_dir=out / "dry_run" / "solution", **h.BUDGETS)
    r = loop.run(t, seed=0)
    v["solution_through_agentloop"] = r.success and env.execute_calls == 6 and not check_goal(t, env.observe())
    naive = [PK("cube_red"), PR("cube_red", "target"), PK("cube_blue"), PR("cube_blue", "parking"),
             PK("cube_green"), PR("cube_green", "storage"), FIN]
    # scripted dry runs of each arm (no model)
    turns = [[call("observe")]]
    for o, reg in (("cube_green", STORAGE), ("cube_blue", PARKING), ("cube_red", TARGET)):
        p = s0.objects[o].pose
        turns += [[call("pick", object_id=o, x=p.x, y=p.y)], [call("place", x=reg[0], y=reg[1])]]
    turns += [[call("finish", summary="done")]]
    a, _ = arm_a(out / "dry_run", lambda d: ScriptedLLM(turns))
    v["arm_a_scripted"] = a["success"] and a["physical_calls"] == 6
    b, first = arm_b(out / "dry_run", f29.scripted_chat([naive]))
    v["arm_b_scripted_stops_at_first_failure"] = (not b["success"] and b["physical_calls"] == 2
                                                  and b["invalid_physical_actions"][0]["code"] == "DESTINATION_OCCUPIED")
    c = arm_c(out / "dry_run", reuse_first(first, f29.scripted_chat([SOLUTION])))
    v["arm_c_scripted_reuses_b_and_repairs"] = (c["success"] and c["initial_plan_reused_from_B"] and c["revisions_per_cycle"] == [1]
                                                and c["physical_calls"] == 6 and c["llm_calls_new"] == 1)
    v["planning_message_has_contracts"] = f30.CONTRACTS in first["messages"][1]["content"]
    v["reactive_instruction_has_contracts"] = REACTIVE_INSTRUCTION.endswith(f30.CONTRACTS)
    assert all(x for k, x in v.items() if k != "direct_orderings_valid"), v
    return v, first["messages"][1]["content"]


def load_only_context_check():
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    unload_all()
    req = urllib.request.Request(f"{h.BASE}/api/generate", json.dumps({"model": MODEL, "keep_alive": "1m"}).encode())
    resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
    assert resp.get("done_reason") == "load", resp
    time.sleep(1)
    unload_all()
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    return c16.server_starts(journal), journal


def main():
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    hashes = {p: sha((ROOT / p).read_bytes()) for p in SRC}
    ident = c16.identity()
    assert ident["only_difference"] and ident["same_template"] and ident["same_model_info"], ident
    t = task()
    s0 = MockTabletopEnv().reset(t, seed=0)
    plan_msg = f29.planning_message(t, s0, None)
    if mode == "freeze":
        out.mkdir(parents=True, exist_ok=False)
        v, msg = validation(out)
        assert msg == plan_msg
        srv, journal = load_only_context_check()
        assert srv["all_cmd_ctx"] == [c16.NUM_CTX] and srv["all_n_ctx"] == [c16.NUM_CTX], srv
        (out / "preload_journal.log").write_text(journal)
        man = {"task": t.model_dump(mode="json"), "dependency_structure": "transitive chain: red->target needs blue out; "
               "blue->parking needs green out; green->storage free; no staging needed",
               "instruction": INSTRUCTION, "reactive_instruction": REACTIVE_INSTRUCTION, "planning_message": plan_msg,
               "planning_message_sha256": sha(plan_msg), "contracts_sha256": sha(f30.CONTRACTS),
               "min_physical": MIN_PHYSICAL, "min_rationale": MIN_RATIONALE, "hand_written_solution": SOLUTION,
               "validation": v, "arms": ["A_reactive", "B_plan_only", "C_verified_plan"], "run_order": ["A", "B", "C"],
               "c_reuses_b_initial_plan": True, "max_revisions": f29.MAX_REVISIONS, "max_replans_c": f29.MAX_REPLANS,
               "model": MODEL, "model_identity": ident, "preload_context_check": srv, "request": f29.REQUEST,
               "system_prompt_sha256": sha(SYSTEM_PROMPT), "tools_sha256": sha(json.dumps(tool_schemas(t), sort_keys=True)),
               "agentloop_budgets": h.BUDGETS, "stop_rule": "finish_reason length aborts the episode",
               "source_sha256": hashes, "script_sha256": sha(Path(__file__).read_bytes())}
        (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
        os.chmod(out / "manifest.json", 0o444)
        print(json.dumps(v, indent=1))
        print(json.dumps(srv))
        return
    if mode != "run" or os.environ.get("F032_ALLOW") != "1":
        sys.exit("run requires F032_ALLOW=1")
    man = json.loads((out / "manifest.json").read_text())
    assert man["source_sha256"] == hashes and man["script_sha256"] == sha(Path(__file__).read_bytes()), "frozen code changed"
    assert man["planning_message_sha256"] == sha(plan_msg) and man["model_identity"]["derived_digest"] == ident["derived_digest"]
    if (out / "results.json").exists():
        sys.exit("results.json exists (one episode per condition)")
    h.MODEL = MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f032:start")
    a, a_rows = arm_a(out / "run", c16.GuardedPCall)
    rows_bc = []
    b, first = arm_b(out / "run", guarded_chat(rows_bc))
    c = arm_c(out / "run", reuse_first(first, guarded_chat(rows_bc)))
    unload_all()
    end = h.provenance("f032:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc = h.journal_counts(journal)
    srv = c16.server_starts(journal)
    rows = a_rows + rows_bc
    checks = {"journal_chat_requests_match": jc["chat"] == len(rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0,
              "thinking_off_verified": all(len(x.get("reasoning") or "") == 0 for x in rows),
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest") == ident["derived_digest"],
              "isolation_violations": h.check_pcall_rows(rows),
              "every_server_start_ctx_16384": srv["all_cmd_ctx"] == [c16.NUM_CTX] and srv["all_n_ctx"] == [c16.NUM_CTX],
              "server_starts": srv["llama_server_starts"], "no_length_finish": all(x["finish_reason"] != "length" for x in rows),
              "max_context_used": max((x["prompt_tokens"] or 0) + (x["completion_tokens"] or 0) for x in rows),
              "b_c_share_initial_plan": c["initial_plan_reused_from_B"] and c["cycles"][0]["attempts"][0]["content"] == b["plan"],
              "source_unchanged": {p: sha((ROOT / p).read_bytes()) for p in SRC} == hashes,
              "no_harness_errors": all(x["error"] is None for x in (a, b, c))}
    (out / "calls.jsonl").write_text("".join(json.dumps(x, default=str) + "\n" for x in rows))
    (out / "results.json").write_text(json.dumps({"checks": checks, "A": a, "B": b, "C": c, "server": srv,
                                                  "provenance": {"start": start, "end": end}}, indent=1, default=str))
    for x in (a, b, c):
        print(json.dumps({k: x.get(k) for k in ("arm", "success", "termination", "unmet_at_end", "initial_plan_valid",
                                                 "repair_valid", "revisions_per_cycle", "invalid_physical_actions", "physical_calls",
                                                 "excess_physical", "llm_calls", "llm_calls_new", "prompt_tokens",
                                                 "completion_tokens", "model_latency_s", "episode_wall_s", "diagnostics")}, default=str))
    print("A actions:", json.dumps([(z["call"], z["args"], z["ok"] or z["code"]) for z in a["actions"]]))
    print("B plan:", b["plan"])
    for cy in c["cycles"]:
        for at in cy["attempts"]:
            print(f"  C attempt {at['attempt']} valid={at['valid']} reused={at.get('reused_from_B', False)} {at['diagnostics']} {at['content']}")
            if at["failure"]:
                print("    ->", json.dumps({k: at["failure"][k] for k in ("failed_step", "code", "detail", "blockers")}))
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
