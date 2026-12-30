#!/usr/bin/env python3
"""AG008-O / AG008-Q: a Qwen loop with a BOUNDED CAPABILITY EXECUTOR and a dry-run REPAIR REQUEST (evaluation only).

ag006_agent.py is not modified; its loop (one Qwen turn to ask a capability for a proposal, one to execute it) stays
the reference. Here Qwen authorizes a capability for the task once, and the executor repeats
    program decision -> shape check -> proposal issued -> proposal taken (hash and scene bound) -> skill -> observation
until the goal is verified, the program stops, the budget is used, or progress stops. Every physical action still goes
through the AG002/AG004 proposal store: there is no execution path without an issued and taken proposal.

request_capability_repair lets Qwen ask for a better version of a registered capability and cite what it saw. It is a
dry run: the harness checks its own evidence and records the request; deficiency validation over recorded episodes,
alternative providers, paid synthesis, budget, evaluation, promotion and rollback stay with the harness
(ag007r_lifecycle.py).

  uv run python ag008o_agent.py run <out_dir> <ranges> tasks=clutter:7:8000,... registry=<dir> [max_turns=40] [max_skills=40] [no_progress=8] [repair_min_skills=4] [repair_min_runs=1]"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_blackbox as B  # noqa: E402
import ag004_agent as G4  # noqa: E402
import ag006_agent as G6  # noqa: E402
from robot_agent.llm import OllamaLLMClient  # noqa: E402
from robot_agent.termination import StopGate  # noqa: E402

MAX_SKILLS_PER_CALL, NO_PROGRESS_LIMIT, INVALID_LIMIT, MIN_EXECUTIONS_FOR_REPAIR, MIN_UNFINISHED_RUNS = 40, 8, 3, 4, 1        # version 1 of the study; `run` can set version 2
SYSTEM = """\
You control a small mobile robot in a 2D room by calling tools. Each task says what has to be achieved and shows the scene.
- run_planner asks the built-in planner to plan and execute from the current scene; it may answer no_plan_found.
- Capabilities are program tools kept in a registry; each says what it is for. list_capabilities shows them.
  run_capability(artifact_id) lets one capability work on the task: it decides and executes skill after skill, each
  one checked, until the task is achieved, it gives up, or its budget is used. It returns what happened.
- Use a capability only for the kind of task it was made for.
- If no registered capability fits this kind of task and the planner fails, request_capability asks for a new one.
- If a capability made for this kind of task was used and did not complete the task, request_capability_repair asks
  for a better version of it. Say what you observed. It is accepted only with evidence from this task.
- A failed tool call is not a reason to give up. stop_task is accepted only with evidence that the task cannot be done.
- Call finish only when the task is achieved; it is checked independently."""


def tools_for(reg):
    obj = lambda props, req: {"type": "object", "properties": props, "required": req, "additionalProperties": False}  # noqa: E731
    listing = "; ".join(f"{a['artifact_id']}: {a['description']} (for: {a['applicability']})" for a in reg.values() if a["status"] == "validated") or "none yet"
    s = {"type": "string"}
    return [{"name": "observe_scene", "description": "Return the current scene.", "input_schema": obj({}, [])},
            {"name": "run_planner", "description": "Ask the built-in planner to plan from the current scene and execute its plan. Returns plan_executed, no_plan_found or plan_failed, and the new scene. May take up to a minute.", "input_schema": obj({}, [])},
            {"name": "list_capabilities", "description": "List the program tools in the capability registry, with what each is for.", "input_schema": obj({}, [])},
            {"name": "run_capability", "description": "Let a registered program tool work on the current task until it is done, the tool gives up or its budget is used. Registered now: " + listing, "input_schema": obj({"artifact_id": s}, ["artifact_id"])},
            {"name": "request_capability", "description": "Ask for a new program tool when no registered capability fits this kind of task and the existing tools fall short.", "input_schema": obj({"task": s, "evidence": s, "desired_capability": s}, ["task", "evidence", "desired_capability"])},
            {"name": "request_capability_repair", "description": "Ask for a better version of a registered capability that was made for this kind of task and did not complete it. Report what you observed.",
             "input_schema": obj({"artifact_id": s, "observed_failure": s, "evidence": s}, ["artifact_id", "observed_failure", "evidence"])},
            {"name": "stop_task", "description": "End the episode without success because the task cannot be done. Accepted only with evidence.", "input_schema": obj({"reason": s}, ["reason"])},
            {"name": "finish", "description": "End the episode. Success is checked independently.", "input_schema": obj({"summary": s}, ["summary"])}]


def execute_capability(server, store, gate, ep, reg_dir, reg, artifact, actions, state, max_skills=MAX_SKILLS_PER_CALL):
    """The bounded executor. `state` carries obs_version, the program session and last result across calls in an episode.
    Returns (summary for Qwen, list of per-action records). Each action: issue -> take -> execute -> consumed."""
    f = Path(reg_dir) / f"{artifact}.py"
    code = f.read_text()
    if G6.sha(code) != reg[artifact]["content_sha256"]:
        return {"status": "failed", "error": "the registered file does not match its recorded hash"}, []
    if artifact not in state["sessions"]:
        try:
            s = G4.SkillSession(sim=None)
            err = s.load(code) or s.reset(server.call("observe"))
        except B.SandboxError as e:
            return {"status": "failed", "error": f"sandbox: {e}"}, []
        state["sessions"][artifact] = s
        if err:
            return {"status": "failed", "error": "the program could not start: " + err[-160:]}, []
    sess, log, invalid, idle, end = state["sessions"][artifact], [], 0, 0, None
    start = G6.remaining(server.call("observe"))
    while end is None:
        o = server.call("observe")
        if o["done"]:
            end = "goal verified" if o["goal_met"] else "step budget used"
            break
        if len([x for x in log if x.get("executed")]) >= max_skills:
            end = "executor budget used"
            break
        try:
            a, err = sess.act(o, state["last"])
        except B.SandboxError as e:
            a, err = None, f"sandbox: {e}"
        if err:
            end = "program error: " + err[-160:]
            break
        if a.get("stop"):
            gate.program_said_stop()
            end = "the program stopped: " + str(a.get("reason"))[:120]
            break
        bad = G6.check_skill_action(a, o, actions)
        if bad:
            invalid += 1
            state["last"] = {"status": "invalid", "reason": bad, "steps": 0, "action": a}
            log.append({"proposed_action": a, "invalid": bad})
            if invalid >= INVALID_LIMIT:
                end = "the program kept proposing skill calls that are not valid in this task"
            continue
        pub = store.issue(ep, state["obs_version"], o, artifact, reg[artifact]["content_sha256"], a, G6.G4_ACTIONS(actions))            # every action is a proposal
        action, perr = store.take(pub["proposal_id"], ep, state["obs_version"], server.call("observe"), G6.sha(f.read_text()) if f.exists() else None)
        if perr:
            end = f"proposal refused: {perr['code']}"
            log.append({"proposal_id": pub["proposal_id"], "refused": perr["code"]})
            break
        before = G6.remaining(o)
        r = server.call("execute_action", action=action)
        store.consumed(pub["proposal_id"], r["status"])
        state["obs_version"] += 1
        state["last"] = {"status": r["status"], "steps": r["steps"], "action": action}
        progress = G6.remaining(r["observation"]) < before
        idle = 0 if progress else idle + 1
        gate.execution(action["skill"] + ":" + ",".join(action["objects"]), r["status"], progress)
        gate.budget(r["observation"]["steps_left"] <= 0)
        log.append({"proposal_id": pub["proposal_id"], "executed": True, "executed_action": action, "artifact_id": artifact, "status": r["status"], "progress": progress})
        if idle >= NO_PROGRESS_LIMIT:
            end = f"{idle} skills in a row made no progress"
    final = server.call("observe")
    n = sum(1 for x in log if x.get("executed"))
    return {"status": "ok", "result": {"ended_because": end, "skills_executed": n, "newly_done": start - G6.remaining(final), "task_achieved": bool(final["goal_met"]), **G6.brief(final)}}, log


def episode(server, llm, reg_dir, family, size, seed, max_turns=40, max_skills=MAX_SKILLS_PER_CALL):
    obs = server.call("reset", family=family, size=size, seed=seed)
    rec = {"family": family, "size": size, "seed": seed, "orchestration": "bounded executor", "steps": [], "valid": "error" not in obs}
    if not rec["valid"]:
        return {**rec, "error": obs.get("error")}
    actions, fam = server.call("available_actions")["actions"], G6.FAMILY[family]
    store, gate, ep = G4.SkillProposalStore(), StopGate(), f"{family}{size}s{seed}#{time.time_ns()}"
    state = {"obs_version": 0, "sessions": {}, "last": None}
    messages = [{"role": "user", "content": f"Task: {fam['task'](size)}. {fam['about']} Scene: {json.dumps(G6.brief(obs))}"}]
    c = {"planner_failed": 0, "wrong_family": 0, "requests": [], "repairs": [], "executed": {}, "unfinished_runs": {}, "stop_rejected": 0}
    llm_s, end, end_class, idle, turn, t0, actions_log = 0.0, None, None, False, -1, time.time(), []
    try:
        for turn in range(int(max_turns)):
            reg = G6.load_registry(reg_dir)
            tools = tools_for(reg)
            t = time.time()
            a = llm.step(SYSTEM, messages, tools)
            dt = time.time() - t
            llm_s += dt
            messages.append({"role": "assistant", "text": a.text, "tool_calls": a.tool_calls})
            if not a.tool_calls:
                if idle:
                    end, end_class = "model stopped", "limit"
                    break
                idle = True
                messages.append({"role": "user", "content": "No tool was called. Continue by calling a tool."})
                continue
            idle = False
            for tc in a.tool_calls:
                tt, args, extra = time.time(), tc.args if isinstance(tc.args, dict) else {}, {}
                if tc.name == "observe_scene":
                    content = {"status": "ok", "result": G6.brief(server.call("observe"))}
                elif tc.name == "run_planner":
                    r = server.call("run_planner")
                    state["obs_version"] += 1
                    c["planner_failed"] += r["status"] != "plan_executed"
                    gate.tool_result("run_planner", r["status"] == "plan_executed")
                    content = {"status": r["status"], "error": r.get("reason"), "result": G6.brief(r["observation"])}
                elif tc.name == "list_capabilities":
                    content = {"status": "ok", "result": [{k: x[k] for k in ("artifact_id", "description", "applicability", "validation")} for x in reg.values() if x["status"] == "validated"]}
                elif tc.name == "run_capability":
                    artifact = args.get("artifact_id")
                    extra["artifact_id"] = artifact
                    if artifact not in reg:
                        content = {"status": "invalid", "error": f"unknown artifact; registered: {list(reg)}"}
                    else:
                        if reg[artifact].get("family") != family:
                            c["wrong_family"] += 1
                            extra["wrong_family"] = True
                        content, log = execute_capability(server, store, gate, ep, reg_dir, reg, artifact, actions, state, int(max_skills))
                        n = sum(1 for x in log if x.get("executed"))
                        c["executed"][artifact] = c["executed"].get(artifact, 0) + n
                        gate.tool_result("run_capability", content["status"] == "ok" and n > 0)
                        if content["status"] == "ok" and not content["result"]["task_achieved"]:
                            c["unfinished_runs"][artifact] = c["unfinished_runs"].get(artifact, 0) + 1
                        actions_log += log
                        extra["executor"] = {"skills_executed": n, "invalid": sum(1 for x in log if x.get("invalid")), "ended_because": (content.get("result") or {}).get("ended_because") or content.get("error")}
                elif tc.name == "request_capability":
                    have = [x["artifact_id"] for x in reg.values() if x["status"] == "validated" and x.get("family") == family]
                    entry = {"turn": turn + 1, "request": {k: str(args.get(k, ""))[:800] for k in ("task", "evidence", "desired_capability")}, "capabilities_for_this_family": have, "planner_calls_failed": c["planner_failed"]}
                    if have:
                        entry["decision"] = "rejected: a capability for this kind of task is registered"
                        content = {"status": "rejected", "error": f"CAPABILITY_EXISTS: {have} is registered for this kind of task; use run_capability, or request_capability_repair if it was used and fell short"}
                    elif not c["planner_failed"]:
                        entry["decision"] = "rejected: no evidence yet"
                        content = {"status": "rejected", "error": "REQUEST_NOT_JUSTIFIED: nothing in this episode shows that the existing tools fall short; try run_planner first"}
                    else:
                        entry["decision"] = "accepted (dry run)"
                        end, end_class, content = "capability requested (dry run)", "request_recorded", {"status": "ok", "result": "request recorded; no coding agent is attached in this run"}
                    c["requests"].append(entry)
                    extra["capability_request"] = entry
                elif tc.name == "request_capability_repair":
                    artifact = args.get("artifact_id")
                    used, unfinished = c["executed"].get(artifact, 0), c["unfinished_runs"].get(artifact, 0)
                    entry = {"turn": turn + 1, "artifact_id": artifact, "request": {k: str(args.get(k, ""))[:800] for k in ("observed_failure", "evidence")},
                             "harness_evidence": {"skills_executed_by_this_capability": used, "runs_that_ended_without_completing": unfinished, "task_achieved": bool(server.call("observe")["goal_met"])}}
                    if artifact not in reg or reg[artifact].get("family") != family:
                        entry["decision"] = "rejected: not a registered capability for this kind of task"
                        content = {"status": "rejected", "error": "NOT_APPLICABLE: name a registered capability that was made for this kind of task"}
                    elif used < MIN_EXECUTIONS_FOR_REPAIR or unfinished < MIN_UNFINISHED_RUNS:
                        entry["decision"] = "rejected: the capability has not been shown to fall short in this task"
                        content = {"status": "rejected", "error": f"REPAIR_NOT_JUSTIFIED: the capability must first be used on this task and fail to complete it (skills executed by it so far: {used}; runs that ended unfinished: {unfinished}). Call run_capability again: it continues from the current scene"}
                    else:
                        entry["decision"] = "recorded (dry run): the harness will weigh it with its own records before any repair"
                        end, end_class, content = "capability repair requested (dry run)", "repair_request_recorded", {"status": "ok", "result": "repair request recorded with the harness's evidence; the harness decides whether and how the capability is improved"}
                    c["repairs"].append(entry)
                    extra["repair_request"] = entry
                elif tc.name == "stop_task":
                    d = gate.request()
                    extra["stop_decision"] = d
                    if d["accepted"]:
                        end, end_class, content = "stopped by the agent: " + str(args.get("reason"))[:160], d["class"], {"status": "ok", "evidence": d["evidence"]}
                    else:
                        c["stop_rejected"] += 1
                        content = {"status": "rejected", "error": d["missing"]}
                elif tc.name == "finish":
                    o = server.call("observe")
                    if o["goal_met"]:
                        end, end_class, content = "finished by the agent", "goal_verified", {"status": "ok"}
                    else:
                        content = {"status": "rejected", "error": f"GOAL_NOT_MET: {G6.remaining(o)} of {size} are not done", "result": G6.brief(o)}
                else:
                    content = {"status": "invalid", "error": f"unknown tool {tc.name}"}
                messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": content})
                rec["steps"].append({"turn": turn + 1, "selected_tool": tc.name, "tool_arguments": args, "tool_result": {"status": content["status"], "error": content.get("error")}, **extra, "tool_latency_ms": round((time.time() - tt) * 1000, 1), "llm_latency_s": round(dt, 2)})
                dt = 0.0
                if end or server.call("observe")["done"]:
                    break
            if end or server.call("observe")["done"]:
                break
        else:
            end, end_class = "turn limit", "limit"
    finally:
        for s in state["sessions"].values():
            s.close()
    final = server.call("observe")
    if final["goal_met"]:
        end_class = "goal_verified"
    elif end_class is None:
        end_class = "limit"
    ex = [x for x in actions_log if x.get("executed")]
    plog = store.log(ep)
    rec.update({"success": bool(final["goal_met"]), "end": end or ("goal" if final["goal_met"] else "step budget"), "end_class": end_class, "done_items": size - G6.remaining(final), "turns": turn + 1, "llm_latency_s": round(llm_s, 1), "wall_s": round(time.time() - t0, 1),
                "simulator_steps": final["steps_used"], "skill_executions": len(ex), "executed_by_proposal": sum("proposal_id" in x for x in ex), "executed_directly": 0, "invalid_program_actions": sum(1 for x in actions_log if x.get("invalid")),
                "run_capability_calls": sum(x["selected_tool"] == "run_capability" for x in rec["steps"]), "wrong_family_invocations": c["wrong_family"], "artifacts_used": sorted({x["artifact_id"] for x in ex}), "planner_calls": sum(x["selected_tool"] == "run_planner" for x in rec["steps"]),
                "capability_requests": c["requests"], "repair_requests": c["repairs"], "repair_request_recorded": any(r["decision"].startswith("recorded") for r in c["repairs"]), "stop_rejected": c["stop_rejected"], "executed_actions": ex, "proposal_log": plog,
                "proposals_issued": len(plog), "proposals_consumed": sum(1 for p in plog if str(p.get("state", "")).startswith("consumed"))})
    return rec


def run(out_dir, ranges, tasks, registry, max_turns=40, max_skills=MAX_SKILLS_PER_CALL, model="qwen3:8b", no_progress=None, repair_min_skills=None, repair_min_runs=None):
    global NO_PROGRESS_LIMIT, MIN_EXECUTIONS_FOR_REPAIR, MIN_UNFINISHED_RUNS
    NO_PROGRESS_LIMIT, MIN_EXECUTIONS_FOR_REPAIR, MIN_UNFINISHED_RUNS = int(no_progress or NO_PROGRESS_LIMIT), int(repair_min_skills or MIN_EXECUTIONS_FOR_REPAIR), int(repair_min_runs or MIN_UNFINISHED_RUNS)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    done = {(json.loads(x)["family"], json.loads(x)["size"], json.loads(x)["seed"]) for x in res.read_text().splitlines()} if res.exists() else set()
    server = G6.Server(str(out / "server.jsonl"), ranges)
    try:
        for k, (fam, n, s) in enumerate(G6.parse_tasks(tasks)):
            if (fam, n, s) in done:
                continue
            r = episode(server, OllamaLLMClient(model=model), registry, fam, n, s, int(max_turns), int(max_skills))
            r.update(model=model, stream_index=k)
            with open(res, "a") as f:
                f.write(json.dumps(r, default=str) + "\n")
            print(k, fam, n, s, r.get("success"), r.get("end_class"), "turns", r.get("turns"), "skills", r.get("skill_executions"), "calls", r.get("run_capability_calls"), "repair", [x["decision"][:8] for x in r.get("repair_requests", [])],
                  "wrong", r.get("wrong_family_invocations"), "used", r.get("artifacts_used"), f"{r.get('wall_s')}s", flush=True)
    finally:
        server.close()


if __name__ == "__main__":
    a = [x for x in sys.argv[2:] if "=" not in x]
    kw = dict(x.split("=", 1) for x in sys.argv[2:] if "=" in x)
    if len(sys.argv) > 1 and sys.argv[1] == "run" and len(a) == 2 and {"tasks", "registry"} <= set(kw):
        run(a[0], a[1], **kw)
    else:
        sys.exit(__doc__)
