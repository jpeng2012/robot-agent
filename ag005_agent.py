#!/usr/bin/env python3
"""AG005: the Qwen agent on StickButton2D with its ordinary tools, a capability registry and a coding-agent request
interface (evaluation only). An extension of AG004's adapter: its skill proposals, sandboxed program session, static
check and stop gate are imported unchanged.

Tools given to Qwen:
  observe_scene                      run_planner (the benchmark's own planner)          execute_skill (one shipped skill)
  list_capabilities                  invoke_registered_tool / execute_proposal / decline_proposal (state-bound proposals)
  request_capability                 ask a coding agent for a new program tool           stop_task, finish
`request_capability` is general: its description names no method. It is accepted only when the episode holds evidence
that the existing tools fall short (the planner found no plan, or executions made no progress) and no validated
capability is registered; otherwise it is rejected with the reason. The harness never calls it by itself.

  uv run python ag005_agent.py program <program.py> <out.jsonl> <ranges> buttons=3 seeds=4000-4099       a frozen program alone, in the sandbox
  uv run python ag005_agent.py run <out_dir> <ranges> tasks=b1:2100,b5:2101 [registry=<dir>] [coding=none|dry] [model=qwen3:8b] [max_turns=30]"""
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_blackbox as B  # noqa: E402
import ag004_agent as G4  # noqa: E402
from robot_agent.llm import OllamaLLMClient  # noqa: E402
from robot_agent.termination import TOOL_FAILURES, StopGate  # noqa: E402

NO_PROGRESS_FOR_REQUEST = 4          # executions without a newly pressed button that count as evidence of a limitation
MAX_DECISIONS_FACTOR = 12
SYSTEM = """\
You control a small mobile robot in a 2D room by calling tools. The task: press every button.
- The lower half of the room is floor; the upper half is a table the robot's base cannot drive onto.
- A button is pressed when the robot or a stick the robot holds touches it. A long stick lies in the room.
- Acting with the existing tools: run_planner asks the built-in planner to plan and execute from the current scene; it
  may answer no_plan_found. execute_skill runs one skill to its end; a skill reports "completed" even when it pressed
  nothing, so read the returned scene.
- Capabilities are program tools kept in a registry. list_capabilities shows them. invoke_registered_tool returns a
  proposal_id and a summary of the next skill; execute_proposal(proposal_id) runs exactly that skill. A proposal is
  valid once and only for the scene it was made for: get a new one after any result. You cannot change a proposal;
  decline_proposal first if you want to act yourself.
- If the existing tools and the registered capabilities cannot complete the task, request_capability asks a coding
  agent to write a new program tool. It is accepted only when you have evidence that the existing tools fall short and
  no registered capability fits. Say what the task is, what you tried and how it failed, what the new tool should
  compute, and its inputs and outputs.
- A failed tool call is not a reason to give up. stop_task is accepted only with evidence that the task cannot be done.
- Call finish only when every button is pressed; it is checked independently."""


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Server:
    """Client of ag005_server.py. `call` is the whole interface."""

    def __init__(self, log, ranges):
        import os
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}      # the simulator never needs a credential
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        self.err = open(str(log) + ".stderr", "a")
        self.proc = subprocess.Popen([G4.KINDER_PY, str(ROOT / "ag005_server.py"), "serve", str(log), ranges], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env, cwd=str(ROOT))
        self.ready, self.calls, self.skill_executions = json.loads(self.proc.stdout.readline()), 0, 0

    def call(self, cmd, **kw):
        self.calls += 1
        self.proc.stdin.write(json.dumps({"cmd": cmd, **kw}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("the skill server exited")
        r = json.loads(line)
        if cmd == "execute_action" and r.get("status") in ("completed", "step_limit") or cmd == "run_planner":
            self.skill_executions += 1
        return r

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()
        self.err.close()


# ---------------------------------------------------------------- a frozen program alone (no model)

def run_program_episode(server, code, buttons, seed):
    """One scored episode of a FROZEN skill program: it runs in the sandbox with no simulator and acts only through what
    act() returns; every action is shape-checked against the declared skill signatures and executed by the server."""
    t0 = time.time()
    obs = server.call("reset", buttons=buttons, seed=seed)
    rec = {"buttons": buttons, "seed": seed, "success": False, "valid": "error" not in obs, "decisions": [], "program_error": None}
    if not rec["valid"]:
        return {**rec, "end": "reset failed: " + str(obs.get("error"))}
    actions, sess, last, end = server.call("available_actions")["actions"], G4.SkillSession(sim=None), None, None
    try:
        err = sess.load(code) or sess.reset(obs)
        while err is None and not obs["done"] and len(rec["decisions"]) < MAX_DECISIONS_FACTOR * (buttons + 2):
            ta = time.time()
            a, err = sess.act(obs, last)
            if err is not None:
                break
            dt = time.time() - ta
            if a.get("stop"):
                end = "program stopped: " + str(a.get("reason"))[:100]
                break
            bad = G4.check_skill_action(a, obs, actions)
            if bad:
                last = {"status": "invalid", "reason": bad, "steps": 0, "action": a}
                rec["decisions"].append({"action": a, "status": "invalid", "steps": 0, "act_s": round(dt, 4)})
                continue
            before = sum(1 for n, x in obs["objects"].items() if n.startswith("button") and x["pressed"])
            r = server.call("execute_action", action={"skill": a["skill"], "objects": a["objects"], "params": a["params"]})
            if "error" in r:
                err = "server: " + r["error"]
                break
            obs, last = r["observation"], {"status": r["status"], "steps": r["steps"], "action": a}
            now = sum(1 for n, x in obs["objects"].items() if n.startswith("button") and x["pressed"])
            rec["decisions"].append({"action": a, "status": r["status"], "steps": r["steps"], "newly_pressed": now - before, "act_s": round(dt, 4)})
        rec["program_error"] = err and err[-400:]
    except B.SandboxError as e:
        rec["program_error"] = f"sandbox: {e}"
    finally:
        sess.close()
    final, d = server.call("observe"), rec["decisions"]
    rec.update({"success": bool(final["goal_met"]), "end": "goal" if final["goal_met"] else end or ("program error" if rec["program_error"] else "step budget" if final["steps_left"] <= 0 else "decision limit"),
                "pressed": sum(1 for n, x in final["objects"].items() if n.startswith("button") and x["pressed"]), "skills": sum(x["status"] != "invalid" for x in d), "invalid_actions": sum(x["status"] == "invalid" for x in d),
                "picks": sum(x["action"].get("skill") == "pick_stick" for x in d if x["status"] != "invalid"), "simulator_steps": final["steps_used"], "act_s_total": round(sum(x["act_s"] for x in d), 3), "wall_s": round(time.time() - t0, 2)})
    return rec


def parse_seeds(spec):
    out = []
    for part in str(spec).split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def evaluate_program(program, out, ranges, buttons, seeds):
    code = Path(program).read_text()
    bad = G4.static_check(code)
    if bad:
        sys.exit("static check: " + "; ".join(bad))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(json.loads(x)["buttons"], json.loads(x)["seed"]) for x in out.read_text().splitlines()} if out.exists() else set()
    server = Server(str(out) + ".server.jsonl", ranges)
    try:
        with open(out, "a") as f:
            for b in [int(x) for x in str(buttons).split(",")]:
                rows = []
                for s in parse_seeds(seeds):
                    if (b, s) in done:
                        continue
                    r = run_program_episode(server, code, b, s)
                    rows.append(r)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                if rows:
                    print(Path(program).name, f"b{b}", "success", sum(r["success"] for r in rows), "of", len(rows), "invalid", sum(r.get("invalid_actions", 0) for r in rows), "errors", sum(bool(r.get("program_error")) for r in rows), flush=True)
    finally:
        server.close()


# ---------------------------------------------------------------- the registry

def load_registry(reg_dir):
    f = Path(reg_dir) / "index.json"
    return json.loads(f.read_text()) if f.exists() else {}


def register(reg_dir, code, description, origin, validation, known_failures=(), applicability="StickButton2D at skill level; any number of buttons", request=None, cost_usd=None):
    """Add a validated program to the registry. The caller has already run the sandbox, schema and range checks."""
    reg_dir = Path(reg_dir)
    bad = G4.static_check(code)
    if bad:
        raise ValueError("static check: " + "; ".join(bad))
    aid, idx = "cap_" + sha(code)[:12], load_registry(reg_dir)
    reg_dir.mkdir(parents=True, exist_ok=True)
    (reg_dir / f"{aid}.py").write_text(code)
    idx[aid] = {"artifact_id": aid, "content_sha256": sha(code), "capability": "skill selection for pressing buttons", "description": description, "applicability": applicability, "origin": origin, "validation": validation,
                "known_failure_modes": list(known_failures), "requested_as": request, "generation_cost_usd": cost_usd, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "uses": 0, "status": "validated"}
    (reg_dir / "index.json").write_text(json.dumps(idx, indent=1) + "\n")
    return idx[aid]


# ---------------------------------------------------------------- the agent

def tools_for(reg, actions, coding):
    obj = lambda props, req: {"type": "object", "properties": props, "required": req, "additionalProperties": False}  # noqa: E731
    ex = {"crv_robot": "robot", "rectangle": "stick", "circle": "button0"}
    skills = "; ".join(f"skill={a['skill']!r} objects={[ex.get(t, t) for t in a['object_types']]} params={len(a['params']['low'])} number(s) within {a['params']['low']}..{a['params']['high']}" for a in actions)
    listing = "; ".join(f"{a['artifact_id']}: {a['description']}" for a in reg.values() if a["status"] == "validated") or "none yet"
    t = [{"name": "observe_scene", "description": "Return the current scene: robot, stick, buttons and which are pressed.", "input_schema": obj({}, [])},
         {"name": "run_planner", "description": "Ask the built-in planner to plan from the current scene and execute its plan. Returns plan_executed, no_plan_found or plan_failed, and the new scene. May take up to a minute.", "input_schema": obj({}, [])},
         {"name": "execute_skill", "description": "Run one skill yourself. `objects` are object names from the scene (robot, stick, button0, button1, ...). Skills, with example arguments: " + skills + ". Rejected while a proposal is open.",
          "input_schema": obj({"skill": {"type": "string"}, "objects": {"type": "array", "items": {"type": "string"}}, "params": {"type": "array", "items": {"type": "number"}}}, ["skill", "objects", "params"])},
         {"name": "list_capabilities", "description": "List the program tools in the capability registry, with what each is for.", "input_schema": obj({}, [])},
         {"name": "invoke_registered_tool", "description": "Ask a registered program tool for the next skill in the current scene. Returns a proposal_id and a summary, or says stop. Registered now: " + listing, "input_schema": obj({"artifact_id": {"type": "string"}}, ["artifact_id"])},
         {"name": "execute_proposal", "description": "Run exactly the skill of a proposal. The proposal is used up by this call whatever the result.", "input_schema": obj({"proposal_id": {"type": "string"}}, ["proposal_id"])},
         {"name": "decline_proposal", "description": "Discard a proposal you do not want to execute.", "input_schema": obj({"proposal_id": {"type": "string"}, "reason": {"type": "string"}}, ["proposal_id", "reason"])},
         {"name": "stop_task", "description": "End the episode without success because the task cannot be done. Accepted only with evidence; one failed tool call is not evidence.", "input_schema": obj({"reason": {"type": "string"}}, ["reason"])},
         {"name": "finish", "description": "End the episode. Success is checked independently.", "input_schema": obj({"summary": {"type": "string"}}, ["summary"])}]
    if coding is not None:
        t.insert(7, {"name": "request_capability", "description": "Ask a coding agent to write a new program tool when the existing tools and registered capabilities are not enough for the task. Accepted only with evidence that they fall short.",
                     "input_schema": obj({"task": {"type": "string", "description": "what has to be achieved"}, "evidence": {"type": "string", "description": "what you tried and how it failed"},
                                          "desired_capability": {"type": "string", "description": "what the new tool should compute or decide"}, "inputs": {"type": "string"}, "outputs": {"type": "string"}}, ["task", "evidence", "desired_capability", "inputs", "outputs"])})
    return t


def episode(server, llm, reg_dir, buttons, seed, coding=None, max_turns=30, store=None):
    """coding: None (no coding agent), "dry" (requests are recorded and answered with a placeholder), or a callable
    (request dict, context dict) -> {"status": "registered" | "failed", "artifact_id"?, "detail", "cost_usd"}."""
    obs = server.call("reset", buttons=buttons, seed=seed)
    rec = {"buttons": buttons, "seed": seed, "coding": "live" if callable(coding) else coding, "steps": [], "valid": "error" not in obs}
    if not rec["valid"]:
        return {**rec, "error": obs.get("error")}
    actions = server.call("available_actions")["actions"]
    store, gate, ep = store or G4.SkillProposalStore(), StopGate(), f"b{buttons}s{seed}#{time.time_ns()}"
    reg0 = sorted(load_registry(reg_dir)) if reg_dir else []
    sessions, last, t0 = {}, None, time.time()
    messages = [{"role": "user", "content": f"Task: press all {buttons} buttons. Scene: {json.dumps(G4.brief(obs))}"}]
    c = {"obs_version": 0, "stop_rejected": 0, "no_progress": 0, "planner_failed": 0, "requests": [], "acquired": None, "api_cost_usd": 0.0}
    llm_s, end, end_class, idle, turn = 0.0, None, None, False, -1
    unpressed = lambda o: sum(1 for n, x in o["objects"].items() if n.startswith("button") and not x["pressed"])  # noqa: E731

    def program_action(reg, artifact):
        if artifact not in sessions:
            code = (Path(reg_dir) / f"{artifact}.py").read_text()
            if sha(code) != reg[artifact]["content_sha256"]:
                return None, "the registered file does not match its recorded hash", server.call("observe")
            try:
                s = G4.SkillSession(sim=None)
                sessions[artifact] = (s, s.load(code) or s.reset(server.call("observe")))
            except B.SandboxError as e:
                return None, f"sandbox: {e}", server.call("observe")
        s, err = sessions[artifact]
        o = server.call("observe")
        if err:
            return None, err, o
        try:
            a, err = s.act(o, last)
        except B.SandboxError as e:
            a, err = None, f"sandbox: {e}"
        return a, err, o

    def after(before, key, status):
        progress = unpressed(obs) < before
        c["no_progress"] = 0 if progress else c["no_progress"] + 1
        gate.execution(key, status, progress)
        gate.budget(obs["steps_left"] <= 0)
        return before - unpressed(obs)

    try:
        for turn in range(int(max_turns)):
            reg = load_registry(reg_dir) if reg_dir else {}
            tools = tools_for(reg, actions, coding)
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
                    obs = server.call("observe")
                    content = {"status": "ok", "result": G4.brief(obs)}
                elif tc.name == "run_planner":
                    if store.open_in(ep) is not None:
                        content = {"status": "rejected", "error": "PROPOSAL_PENDING: a proposal is open; execute or decline it first"}
                    else:
                        before = unpressed(obs)
                        r = server.call("run_planner")
                        obs = r["observation"]
                        c["obs_version"] += 1
                        c["planner_failed"] += r["status"] != "plan_executed"
                        new = after(before, "run_planner", "completed" if r["status"] == "plan_executed" else "failed")
                        gate.tool_result("run_planner", r["status"] == "plan_executed")
                        content = {"status": r["status"], "error": r.get("reason"), "planning_s": r.get("planning_s"), "newly_pressed": new, "result": G4.brief(obs)}
                        extra["planner"] = {k: r.get(k) for k in ("status", "planning_s", "steps")}
                elif tc.name == "list_capabilities":
                    content = {"status": "ok", "result": [{k: a_[k] for k in ("artifact_id", "description", "applicability", "validation")} for a_ in reg.values() if a_["status"] == "validated"]}
                elif tc.name == "request_capability" and coding is not None:
                    req = {k: str(args.get(k, ""))[:1500] for k in ("task", "evidence", "desired_capability", "inputs", "outputs")}
                    evidence = "the planner found no plan" if c["planner_failed"] else f"{c['no_progress']} executions made no progress" if c["no_progress"] >= NO_PROGRESS_FOR_REQUEST else None
                    have = [a_["artifact_id"] for a_ in reg.values() if a_["status"] == "validated"]
                    entry = {"turn": turn + 1, "request": req, "harness_evidence": evidence, "registered_capabilities": have, "planner_calls_failed": c["planner_failed"], "executions_without_progress": c["no_progress"]}
                    if have:
                        entry["decision"] = "rejected: a capability is registered"
                        content = {"status": "rejected", "error": f"CAPABILITY_EXISTS: a validated capability is already registered ({have}); use invoke_registered_tool"}
                    elif evidence is None:
                        entry["decision"] = "rejected: no evidence yet"
                        content = {"status": "rejected", "error": "REQUEST_NOT_JUSTIFIED: nothing in this episode shows that the existing tools fall short; try them first (run_planner, execute_skill)"}
                    elif coding == "dry":
                        entry["decision"] = "accepted (dry run)"
                        end, end_class, content = "capability requested (dry run)", "request_recorded", {"status": "ok", "result": "request recorded; no coding agent is attached in this run"}
                    else:
                        entry["decision"] = "accepted"
                        res = coding(req, {"buttons": buttons, "seed": seed, "evidence": evidence})
                        c["api_cost_usd"] += float(res.get("cost_usd") or 0.0)
                        entry["result"] = {k: res.get(k) for k in ("status", "artifact_id", "detail", "cost_usd", "wall_s")}
                        if res.get("status") == "registered":
                            c["acquired"] = res["artifact_id"]
                            content = {"status": "ok", "result": {"registered": res["artifact_id"], "detail": res.get("detail"), "next": "use invoke_registered_tool with this artifact_id"}}
                        else:
                            gate.tool_result("request_capability", False)
                            content = {"status": "failed", "error": "no capability could be produced: " + str(res.get("detail"))[:200]}
                    c["requests"].append(entry)
                    extra["capability_request"] = entry
                elif tc.name == "invoke_registered_tool":
                    artifact, still = args.get("artifact_id"), store.open_in(ep)
                    extra["artifact_id"] = artifact
                    if artifact not in reg:
                        content = {"status": "invalid", "error": f"unknown artifact; registered: {list(reg)}"}
                    elif still is not None and still["artifact_id"] == artifact and store.take(still["proposal_id"], ep, c["obs_version"], server.call("observe"), still["program_sha256"])[1] is None:
                        content = {"status": "ok", "result": {**store.public(still["proposal_id"]), "note": "this proposal is still open"}}
                    else:
                        action, err, o = program_action(reg, artifact)
                        if err:
                            gate.tool_result("invoke_registered_tool", False)
                            k = gate.tool_failures["invoke_registered_tool"]
                            content = {"status": "failed", "error": "the program could not run: " + err[-200:] + ". This is a tool failure, not a property of the task.", "tool_failures_in_a_row": k,
                                       "next": "ask again" if k < TOOL_FAILURES else "the tool has failed repeatedly: act yourself, or call stop_task (it will be accepted now)"}
                        elif action.get("stop"):
                            gate.tool_result("invoke_registered_tool", True)
                            gate.program_said_stop()
                            content = {"status": "ok", "result": {"proposal": "stop", "reason": action.get("reason")}}
                        else:
                            try:
                                store.invalidate_open(ep, "superseded")
                                pub = store.issue(ep, c["obs_version"], o, artifact, reg[artifact]["content_sha256"], action, actions)
                                gate.tool_result("invoke_registered_tool", True)
                                content, extra["proposal_id"], extra["proposed_action"] = {"status": "ok", "result": pub}, pub["proposal_id"], action
                            except (ValueError, AttributeError, TypeError) as e:
                                gate.tool_result("invoke_registered_tool", False)
                                last = {"status": "invalid", "reason": str(e), "steps": 0, "action": action}
                                content = {"status": "failed", "error": f"the program proposed an invalid skill call ({e}); ask again for another proposal"}
                elif tc.name == "execute_proposal":
                    pid, o = args.get("proposal_id"), server.call("observe")
                    p = store.record(pid) if isinstance(pid, str) else None
                    f = None if p is None else Path(reg_dir) / f"{p['artifact_id']}.py"
                    action, err = store.take(pid, ep, c["obs_version"], o, sha(f.read_text()) if f is not None and f.exists() else None)
                    extra["proposal_id"] = pid
                    if err:
                        obs, content = o, {"status": "rejected", "error": f"{err['code']}: {err['detail']}", "result": G4.brief(o)}
                    else:
                        before = unpressed(obs)
                        r = server.call("execute_action", action=action)
                        obs, last = r["observation"], {"status": r["status"], "steps": r["steps"], "action": action}
                        c["obs_version"] += 1
                        new = after(before, action["skill"] + ":" + ",".join(action["objects"]), r["status"])
                        store.consumed(pid, r["status"])
                        content = {"status": r["status"], "error": r.get("reason"), "newly_pressed": new, "result": G4.brief(obs), "next": "this proposal is used up; get a new proposal for the next skill"}
                        extra.update(executed_action=action, artifact_id=p["artifact_id"])
                elif tc.name == "decline_proposal":
                    err = store.decline(args.get("proposal_id"), ep, args.get("reason", ""))
                    content = {"status": "rejected", "error": f"{err['code']}: {err['detail']}"} if err else {"status": "ok"}
                elif tc.name == "execute_skill":
                    action = {"skill": args.get("skill"), "objects": args.get("objects"), "params": args.get("params")}
                    still, bad = store.open_in(ep), G4.check_skill_action(action, obs, actions)
                    if still is not None:
                        content = {"status": "rejected", "error": f"PROPOSAL_PENDING: proposal {still['proposal_id']} is open; call execute_proposal or decline_proposal first"}
                    elif bad:
                        content = {"status": "invalid", "error": bad}
                    else:
                        before = unpressed(obs)
                        r = server.call("execute_action", action=action)
                        obs, last = r["observation"], {"status": r["status"], "steps": r["steps"], "action": action}
                        c["obs_version"] += 1
                        new = after(before, action["skill"] + ":" + ",".join(action["objects"]), r["status"])
                        content = {"status": r["status"], "error": r.get("reason"), "newly_pressed": new, "result": G4.brief(obs)}
                        extra.update(executed_action=action, direct=True)
                elif tc.name == "stop_task":
                    d = gate.request()
                    extra["stop_decision"] = d
                    if d["accepted"]:
                        end, end_class, content = "stopped by the agent: " + str(args.get("reason"))[:160], d["class"], {"status": "ok", "evidence": d["evidence"]}
                    else:
                        c["stop_rejected"] += 1
                        content = {"status": "rejected", "error": d["missing"]}
                elif tc.name == "finish":
                    obs = server.call("observe")
                    if obs["goal_met"]:
                        end, end_class, content = "finished by the agent", "goal_verified", {"status": "ok"}
                    else:
                        content = {"status": "rejected", "error": f"GOAL_NOT_MET: {G4.brief(obs)['unpressed']} buttons are not pressed", "result": G4.brief(obs)}
                else:
                    content = {"status": "invalid", "error": f"unknown tool {tc.name}"}
                messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": content})
                rec["steps"].append({"task_id": f"b{buttons}/{seed}", "turn": turn + 1, "agent_observation": G4.brief(obs), "available_tools": [x["name"] for x in tools], "selected_tool": tc.name, "tool_arguments": args,
                                     "tool_result": {"status": content["status"], "error": content.get("error"), **({"proposal": content["result"]} if tc.name == "invoke_registered_tool" and "result" in content else {})},
                                     **extra, "tool_latency_ms": round((time.time() - tt) * 1000, 1), "llm_latency_s": round(dt, 2), "api_cost_usd": 0.0, "reward": 0.0, "done": False})
                dt = 0.0
                if end or obs["done"]:
                    break
            if end or obs["done"]:
                break
        else:
            end, end_class = "turn limit", "limit"
    finally:
        for s, _ in sessions.values():
            s.close()
    final, st = server.call("observe"), rec["steps"]
    if st:
        st[-1]["done"], st[-1]["reward"] = True, 1.0 if final["goal_met"] else 0.0
    if final["goal_met"]:
        end_class = "goal_verified"
    elif end_class is None:
        end_class = "limit"
    ex = [x for x in st if "executed_action" in x]
    used = [x["selected_tool"] for x in st]
    code = lambda x: (x["tool_result"]["error"] or "").split(":")[0]  # noqa: E731
    first = lambda name: next((x["turn"] for x in st if x["selected_tool"] == name), None)  # noqa: E731
    rec.update({"success": bool(final["goal_met"]), "end": end or ("goal" if final["goal_met"] else "step budget"), "end_class": end_class, "pressed": buttons - unpressed(final), "turns": turn + 1, "llm_latency_s": round(llm_s, 1),
                "wall_s": round(time.time() - t0, 1), "simulator_steps": final["steps_used"], "registry_at_start": reg0, "registry_at_end": sorted(load_registry(reg_dir)) if reg_dir else [],
                "planner_calls": used.count("run_planner"), "planner_failed": c["planner_failed"], "list_capabilities_calls": used.count("list_capabilities"), "skill_executions": len(ex),
                "executed_by_proposal": sum("proposal_id" in x for x in ex), "executed_directly": sum(bool(x.get("direct")) for x in ex), "invocations": used.count("invoke_registered_tool"),
                "capability_requests": c["requests"], "request_attempts": len(c["requests"]), "request_accepted": sum(r["decision"].startswith("accepted") for r in c["requests"]), "first_request_turn": first("request_capability"),
                "first_invocation_turn": first("invoke_registered_tool"), "acquired": c["acquired"], "api_cost_usd": round(c["api_cost_usd"], 4), "executions_before_first_request": sum(1 for x in st if ("executed_action" in x or x["selected_tool"] == "run_planner") and x["turn"] < (first("request_capability") or 10 ** 9)) if first("request_capability") else None,
                "stop_requests": used.count("stop_task"), "stop_rejected": c["stop_rejected"], "invalid_calls": sum(x["tool_result"]["status"] == "invalid" for x in st), "stale_attempts": sum(code(x) == "STALE_PROPOSAL" for x in st),
                "consumed_attempts": sum(code(x) == "PROPOSAL_CONSUMED" for x in st), "pending_rejections": sum(code(x) == "PROPOSAL_PENDING" for x in st),
                "finish_rejected": sum(x["selected_tool"] == "finish" and x["tool_result"]["status"] == "rejected" for x in st), "proposal_log": store.log(ep)})
    return rec


def run(out_dir, ranges, tasks, registry=None, coding="none", model="qwen3:8b", max_turns=30):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    done = {(json.loads(x)["buttons"], json.loads(x)["seed"]) for x in res.read_text().splitlines()} if res.exists() else set()
    server = Server(str(out / "server.jsonl"), ranges)
    try:
        for task in str(tasks).split(","):
            b, s = int(task.split(":")[0].lstrip("b")), int(task.split(":")[1])
            if (b, s) in done:
                continue
            r = episode(server, OllamaLLMClient(model=model), registry, b, s, None if coding == "none" else coding, max_turns)
            r["model"] = model
            with open(res, "a") as f:
                f.write(json.dumps(r, default=str) + "\n")
            print(f"b{b}", s, r.get("success"), r.get("end_class"), (r.get("end") or "")[:40], "pressed", r.get("pressed"), "turns", r.get("turns"), "planner", r.get("planner_calls"), "req", r.get("request_attempts"), r.get("request_accepted"),
                  "invoke", r.get("invocations"), f"{r.get('wall_s')}s", flush=True)
    finally:
        server.close()


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "program":
        evaluate_program(a[0], a[1], a[2], **kw)
    elif cmd == "run":
        run(a[0], a[1], **kw)
    else:
        sys.exit(__doc__)
