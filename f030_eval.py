#!/usr/bin/env python3
"""F030: action-contract-aware planning on the four frozen F029 episodes (evaluation only; uncommitted).

  python f030_eval.py freeze traces/f030_v1   contract validation against the code + manifest + scripted dry run
  python f030_eval.py run    traces/f030_v1   F030_ALLOW=1; N1, N2, N3, D1 once each, in order

Identical to F029 (f029_eval.py: episodes, tasks, disturbance, model, request options, checker, feedback, 2 revisions
per cycle, 1 replan, AgentLoop budgets, PlanFollower) except one block of general action contracts inserted into every
planning message (initial and replan) right after the tool list. f029_eval.py itself is not modified: its module-level
planning_message is replaced in this process only, and the replacement is checked to differ from the F029 message by
exactly the inserted block.
"""
import json
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f025_eval as f25
import f029_eval as f29
from f024_harness import unload_all
from robot_agent import plan_check as pc
from robot_agent.env import MockTabletopEnv
from robot_agent.skills import PickArgs, PlaceArgs, tool_schemas, validate_call
from robot_agent.world import CUBE_HALF, REGION_HALF, WORKSPACE, with_structure

ROOT = h.ROOT
sha = f29.sha

# Frozen before inference. Derived from skills._open_pre/_pick_pre/_place_pre, world.placement_conflict, validate_call
# and MockTabletopEnv._open/_pick/_place; every clause is checked by validate_contracts().
CONTRACTS = f"""\
Action contracts (general rules the robot enforces for every task):

open(container_id):
  requires: container_id is a container; the gripper is empty; the container is closed
  effects: the container is open; objects inside it can now be picked (they stay inside until picked)

pick(object_id):
  requires: the gripper is empty; the object is a cube; if the object is inside a container, that container is open
  effects: the object is held (lifted off the table) and the gripper is occupied; the object is no longer inside any
    container and no longer occupies its previous position or region

place(object_id, destination):
  requires: the object is the one currently held; the destination is in the workspace (x and y in [{WORKSPACE[0]}, {WORKSPACE[1]}]);
    if the destination lies in a target region, no other cube is in that region; the placed cube does not overlap
    another cube resting on the table
  effects: the object rests at the destination and the gripper is empty; if the destination is in a target region,
    the object is in that region

Resources:
  - gripper: holds at most one object
  - target region: contains at most one cube; a cube is in a region when its centre is within {REGION_HALF} m of the
    region centre in both x and y
  - cubes are {2 * CUBE_HALF} m wide; two cubes overlap when their centres are less than {2 * CUBE_HALF} m apart in both x and y
  - containers and target regions are not obstacles; placing does not put an object into a container"""


def planning_message(task, state, reason):
    base = F29_PLANNING_MESSAGE(task, state, reason)
    tools = "\n".join(f"- {t['name']}: {t['description']}" for t in tool_schemas(task))
    anchor = f"Available actions:\n{tools}\n\n"
    assert base.count(anchor) == 1
    msg = base.replace(anchor, f"{anchor}{CONTRACTS}\n\n")
    assert msg.replace(f"{CONTRACTS}\n\n", "", 1) == base  # differs from F029 by exactly the contract block
    return msg


F29_PLANNING_MESSAGE = f29.planning_message
f29.planning_message = planning_message  # this process only; f029_eval.py on disk is unchanged


# ------------------------------------------------------------------ contract accuracy against the code

def validate_contracts() -> dict:
    """Each contract clause, exercised against validate_call (skill preconditions) and the mock env (effects)."""
    task = f25.task()
    res = {}

    def env_at(*steps):
        env = MockTabletopEnv()
        s = env.reset(task, seed=0)
        for name, args in steps:
            a = validate_call(name, args, s)
            assert not hasattr(a, "code"), (name, args, a)
            assert env.execute(name, a).ok
            s = env.observe()
        return env, s

    def code(name, args, s):
        r = validate_call(name, args, s)
        return getattr(r, "code", None)

    OPEN = ("open", {"container_id": "box"})
    BLUE = ("pick", {"object_id": "cube_blue", "x": -0.2, "y": 0.2})
    _, s0 = env_at()
    res["open requires container"] = code("open", {"container_id": "cube_blue"}, s0) == "UNKNOWN_OBJECT"
    _, s = env_at(BLUE)
    res["open requires empty gripper"] = code("open", {"container_id": "box"}, s) == "ALREADY_HOLDING"
    env, s = env_at(OPEN)
    res["open requires closed"] = code("open", {"container_id": "box"}, s) == "ALREADY_OPEN"
    res["open effect: open, contents stay inside"] = s.objects["box"].open is True and s.objects["cube_red"].inside == "box"
    res["pick requires container open"] = code("pick", {"object_id": "cube_red", "x": 0.1, "y": -0.2}, s0) == "CONTAINER_CLOSED"
    _, s = env_at(BLUE)
    res["pick requires empty gripper"] = code("pick", {"object_id": "cube_red", "x": 0.1, "y": -0.2}, s) == "ALREADY_HOLDING"
    env = MockTabletopEnv()
    env.reset(task, seed=0)
    res["pick requires a cube"] = not env.execute("pick", PickArgs(object_id="box", x=0.1, y=-0.2)).ok
    env, s = env_at(OPEN, ("pick", {"object_id": "cube_red", "x": 0.1, "y": -0.2}))
    res["pick effect: held, lifted, out of container"] = (s.gripper.holding == "cube_red" and s.objects["cube_red"].pose.z > 0
                                                          and s.objects["cube_red"].inside is None)
    _, s = env_at(BLUE)
    res["pick effect: frees its region"] = (with_structure(s0).regions["delivery"].occupants == ["cube_blue"]
                                            and with_structure(s).regions["delivery"].occupants == []
                                            and s.objects["cube_blue"].pose.z > 0)
    res["place requires holding"] = code("place", {"x": 0.3, "y": 0.3}, s0) == "NOT_HOLDING"
    _, s = env_at(BLUE)
    res["place requires workspace"] = (code("place", {"x": WORKSPACE[1] + 0.01, "y": 0.0}, s) == "OUT_OF_WORKSPACE"
                                       and code("place", {"x": WORKSPACE[1], "y": WORKSPACE[2]}, s) is None)
    _, s = env_at(OPEN, ("pick", {"object_id": "cube_red", "x": 0.1, "y": -0.2}))
    d = (-0.2, 0.2)
    res["place requires free region (capacity 1, strict box test)"] = (
        code("place", {"x": d[0], "y": d[1]}, s) == "DESTINATION_OCCUPIED"
        and code("place", {"x": d[0] + REGION_HALF - 0.001, "y": d[1]}, s) == "DESTINATION_OCCUPIED"  # just inside
        and code("place", {"x": d[0] + REGION_HALF + 0.001, "y": d[1]}, s) is None)  # just outside, no overlap
    env2, s2 = env_at(BLUE, ("place", {"x": 0.3, "y": 0.3}), OPEN, ("pick", {"object_id": "cube_red", "x": 0.1, "y": -0.2}))
    res["overlap rejected"] = (code("place", {"x": 0.3 + 2 * CUBE_HALF - 0.001, "y": 0.3 + 2 * CUBE_HALF - 0.001}, s2) == "DESTINATION_OCCUPIED"
                               and code("place", {"x": 0.3 + 2 * CUBE_HALF + 0.001, "y": 0.3}, s2) is None)
    env2.execute("place", PlaceArgs(x=d[0], y=d[1]))
    s3 = env2.observe()
    p = s3.objects["cube_red"].pose
    res["place effect: rests at destination, gripper empty, in region"] = (
        s3.gripper.holding is None and (p.x, p.y, p.z) == (d[0], d[1], 0.0) and task.goal[0].holds(s3))
    res["region membership is the strict box test"] = [g.holds(s3) for g in task.goal] == [True]
    env3, s = env_at(OPEN, ("pick", {"object_id": "cube_red", "x": 0.1, "y": -0.2}))
    res["containers are not obstacles; place does not contain"] = (code("place", {"x": 0.1, "y": -0.2}, s) is None
                                                                  and (env3.execute("place", PlaceArgs(x=0.1, y=-0.2)).ok
                                                                       and env3.observe().objects["cube_red"].inside is None))
    res["gripper holds at most one (no second pick)"] = res["pick requires empty gripper"]
    assert all(res.values()), {k: v for k, v in res.items() if not v}
    return res


# ------------------------------------------------------------------ plan diagnostics (descriptive)

def plan_diagnostics(content: str) -> dict:
    """From the plan text as written: does it pick while (as written) already holding, and does it move the occupant
    of delivery (blue, in every registered episode) out before placing red there?"""
    ops, err = pc.parse_plan(content)
    if err:
        return {"parse": err["status"]}
    held, pick_while_holding, blue_out, deliver_before_clear = None, 0, False, False
    for o in ops:
        if o.op == "pick":
            if held is not None:
                pick_while_holding += 1
            held = o.object_id
        elif o.op == "place":
            to_delivery = getattr(o.destination, "region", None) == "delivery" or (
                hasattr(o.destination, "x") and f25.in_delivery({"x": o.destination.x, "y": o.destination.y}))
            if o.object_id == "cube_blue" and not to_delivery:
                blue_out = True
            if o.object_id == "cube_red" and to_delivery and not blue_out:
                deliver_before_clear = True
            held = None
    return {"pick_while_holding": pick_while_holding, "clears_occupant_before_delivery": blue_out and not deliver_before_clear}


def main():
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    raw25 = (ROOT / "traces" / "f025_v1" / "matrix.json").read_bytes()
    assert sha(raw25) == (ROOT / "traces" / "f025_v1" / "matrix.sha256").read_text().strip(), "F025 matrix changed"
    m29 = json.loads((ROOT / "docs" / "f029" / "manifest.json").read_text())
    hashes = {p: sha((ROOT / p).read_bytes()) for p in f29.SRC}
    assert hashes == m29["source_sha256"], "checker/env/skills/loop differ from F029"
    assert sha((ROOT / "f029_eval.py").read_bytes()) == m29["script_sha256"], "f029_eval.py differs from F029"
    f29_initial = {ep["id"]: F29_PLANNING_MESSAGE(f29.task_of(ep), f29.env_of(ep).reset(f29.task_of(ep), seed=0), None)
                   for ep in f29.EPISODES}
    assert {k: sha(v) for k, v in f29_initial.items()} == m29["initial_planning_messages_sha256"]
    initial = {ep["id"]: planning_message(f29.task_of(ep), f29.env_of(ep).reset(f29.task_of(ep), seed=0), None)
               for ep in f29.EPISODES}
    if mode == "freeze":
        out.mkdir(parents=True, exist_ok=False)
        contracts_ok = validate_contracts()
        dry = f29.dry_run(out)  # same scripted dry run as F029, now through the contract planning message
        man = {"intervention": "general action contracts inserted after the tool list in every planning message",
               "contracts": CONTRACTS, "contracts_sha256": sha(CONTRACTS), "contract_validation": contracts_ok,
               "initial_planning_messages_sha256": {k: sha(v) for k, v in initial.items()},
               "f029_manifest_sha256": sha((ROOT / "docs" / "f029" / "manifest.json").read_bytes()),
               "f029_script_sha256": m29["script_sha256"], "unchanged_from_f029": {
                   k: m29[k] for k in ("episodes", "tasks", "minimum_rationale", "run_order", "replan_line_templates",
                                       "plan_request", "feedback_templates", "system_prompt_sha256", "model", "request",
                                       "max_revisions_per_cycle", "max_replans", "agentloop_budgets")},
               "source_sha256": hashes, "script_sha256": sha(Path(__file__).read_bytes()), "dry_run": dry}
        (out / "initial_planning_messages.json").write_text(json.dumps(initial, indent=1))
        (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
        os.chmod(out / "manifest.json", 0o444)
        print(CONTRACTS)
        print(json.dumps(contracts_ok, indent=1))
        print(json.dumps({k: {x: dry[k][x] for x in ("success", "physical_calls", "replans")} for k in ("N1", "N2", "N3", "D1")}))
        return
    if mode != "run" or os.environ.get("F030_ALLOW") != "1":
        sys.exit("run requires F030_ALLOW=1")
    man = json.loads((out / "manifest.json").read_text())
    assert man["script_sha256"] == sha(Path(__file__).read_bytes()) and man["contracts_sha256"] == sha(CONTRACTS)
    assert man["initial_planning_messages_sha256"] == {k: sha(v) for k, v in initial.items()}
    if (out / "results.json").exists():
        sys.exit("results.json exists (the four episodes run exactly once)")
    h.MODEL = f29.MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f030:start")
    rows, results = [], []
    for ep in f29.EPISODES:
        r = f29.episode(ep, out / "run", f29.swift_chat(rows))
        for c in r["cycles"]:
            for a in c["attempts"]:
                a["diagnostics"] = plan_diagnostics(a["content"])
        results.append(r)
        (out / "partial.json").write_text(json.dumps(results, indent=1, default=str))
    unload_all()
    end = h.provenance("f030:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc = h.journal_counts(journal)
    atts = [a for r in results for c in r["cycles"] for a in c["attempts"]]
    checks = {"journal_chat_requests_match": jc["chat"] == len(rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0,
              "thinking_off_verified": all(a["reasoning_chars"] == 0 for a in atts),
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest"),
              "isolation_violations": h.check_pcall_rows(rows), "no_tool_calls_returned": all(not a["tool_calls"] for a in atts),
              "finish_reason_stop": all(a["finish_reason"] == "stop" for a in atts),
              "source_unchanged": {p: sha((ROOT / p).read_bytes()) for p in f29.SRC} == hashes,
              "contracts_in_every_request": all(CONTRACTS in a for a in
                                                [c["planning_user"] for r in results for c in r["cycles"]]),
              "no_harness_errors": all(r["error"] is None for r in results)}
    (out / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (out / "results.json").write_text(json.dumps({"checks": checks, "episodes": results,
                                                  "provenance": {"start": start, "end": end}}, indent=1, default=str))
    keys = ("episode", "success", "termination", "initial_plan_valid", "revisions_per_cycle", "verified_per_cycle", "replans",
            "disturbance_recovered", "failed_physical_results", "physical_calls", "min_physical", "excess_physical",
            "llm_calls", "prompt_tokens", "completion_tokens", "model_latency_s", "episode_wall_s", "stopped")
    for r in results:
        print(json.dumps({k: r[k] for k in keys}, default=str))
        for c in r["cycles"]:
            for a in c["attempts"]:
                print(f"  cycle {c['cycle']} attempt {a['attempt']} valid={a['valid']} {a['diagnostics']} {a['content']}")
                if a["failure"]:
                    print("    ->", json.dumps({k: a["failure"][k] for k in ("failed_step", "code", "detail", "blockers")}))
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
