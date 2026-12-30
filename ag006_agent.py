#!/usr/bin/env python3
"""AG006: the Qwen agent over TWO task families with one capability registry (evaluation only). An extension of AG005's
agent: skill proposals, sandboxed program sessions, the stop gate and the request gate are the existing ones; what is
new is that the task family comes with the task, capabilities carry the family they were validated for, and a
capability request is judged against capabilities OF THAT FAMILY.

  uv run python ag006_agent.py program <program.py> <out.jsonl> <ranges> family=clutter sizes=1,3,7 seeds=4000-4099
  uv run python ag006_agent.py run <out_dir> <ranges> tasks=clutter:3:6100,stickbutton:5:6100 [registry=<dir>] [coding=none|dry] [request=v1|v2] [max_turns=40]

Nothing in the prompt or the tools says which capability fits which task: Qwen sees the task, the scene, and each
capability's own description."""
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

NO_PROGRESS_FOR_REQUEST, MAX_DECISIONS_FACTOR = 4, 12
SYSTEM = """\
You control a small mobile robot in a 2D room by calling tools. Each task says what has to be achieved and shows the scene.
- Acting with the existing tools: run_planner asks the built-in planner to plan and execute from the current scene; it
  may answer no_plan_found. execute_skill runs one skill to its end; a skill can report "completed" without having
  achieved anything, so read the returned scene.
- Capabilities are program tools kept in a registry; each says what it is for. list_capabilities shows them.
  invoke_registered_tool returns a proposal_id and a summary of the next skill; execute_proposal(proposal_id) runs
  exactly that skill. A proposal is valid once and only for the scene it was made for: get a new one after any
  result. You cannot change a proposal; decline_proposal first if you want to act yourself.
- Use a capability only for the kind of task it was made for.
- If the existing tools and the registered capabilities cannot complete the task, request_capability asks a coding
  agent to write a new program tool. It is accepted only when you have evidence that the existing tools fall short
  and no registered capability fits this kind of task.
- A failed tool call is not a reason to give up. stop_task is accepted only with evidence that the task cannot be done.
- Call finish only when the task is achieved; it is checked independently."""
FAMILY = {
    "stickbutton": {"sizes": (1, 3, 5, 10), "task": lambda n: f"press all {n} buttons",
                    "about": "The lower half of the room is floor; the upper half is a table the robot's base cannot drive onto. A button is pressed when the robot or a stick the robot holds touches it. A long stick lies in the room.",
                    "items": lambda o: [n for n in o["objects"] if n.startswith("button")], "done": lambda x: bool(x["pressed"])},
    "clutter": {"sizes": (1, 3, 7), "task": lambda n: f"store all {n} blocks inside the shelf",
                "about": "A shelf is at the top of the room. Blocks lie on the floor and some lie inside the shelf. A block counts as stored only when it is completely inside the shelf.",
                "items": lambda o: [n for n in o["objects"] if n.startswith("block")], "done": lambda x: bool(x["in_shelf"])}}
REQUEST_FIELDS = {"v1": ("task", "evidence", "desired_capability", "inputs", "outputs"),
                  "v2": ("desired_outcome", "observed_failure", "existing_capabilities_tried", "constraints_seen", "evidence_for_escalation", "candidate_missing_capability", "uncertainty", "inputs", "outputs")}
REQUEST_HELP = {"task": "what has to be achieved", "evidence": "what you tried and how it failed", "desired_capability": "what the new tool should compute or decide", "desired_outcome": "what has to be true at the end",
                "observed_failure": "exactly what happened when the existing tools were used (which tool, what it returned, what did not change)", "existing_capabilities_tried": "which tools and registered capabilities you used or ruled out, and why",
                "constraints_seen": "what in the scene seems to make the task hard (say only what you observed)", "evidence_for_escalation": "why this needs a new tool rather than another try",
                "candidate_missing_capability": "your best guess of what is missing; say if you do not know", "uncertainty": "what you are unsure about"}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def remaining(obs):
    f = FAMILY[obs["family"]]
    return sum(1 for n in f["items"](obs) if not f["done"](obs["objects"][n]))


def brief(obs):
    f, o = FAMILY[obs["family"]], obs["objects"]
    keep = ("x", "y", "theta", "width", "height", "pressed", "in_shelf", "x1", "y1", "width1", "height1")
    return {"objects": {n: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items() if k in keep} for n, x in sorted(o.items())}, "not_yet_done": remaining(obs), "of": len(f["items"](obs)), "steps_left": obs["steps_left"]}


def check_skill_action(action, obs, actions):
    """Why a program's or the agent's action is not a well-formed skill call for this observation, or None (shape only)."""
    if not isinstance(action, dict):
        return "the action is not a dict"
    sig = next((a for a in actions if a["skill"] == action.get("skill")), None)
    if sig is None:
        return f"unknown skill {action.get('skill')!r}; this task has: {[a['skill'] for a in actions]}"
    objs = action.get("objects")
    if not isinstance(objs, list) or len(objs) != len(sig["object_types"]) or not all(isinstance(o, str) and o in obs["objects"] for o in objs):
        return f"objects must be {len(sig['object_types'])} object names from the scene, of types {sig['object_types']}"
    if not all(obs["objects"][o]["type"] == t for o, t in zip(objs, sig["object_types"])):
        return f"objects are of the wrong kind for the skill; it needs types {sig['object_types']}"
    ps, lo, hi = action.get("params"), sig["params"]["low"], sig["params"]["high"]
    if not isinstance(ps, list) or len(ps) != len(lo) or not all(isinstance(p, (int, float)) and not isinstance(p, bool) and a - 1e-9 <= p <= b + 1e-9 for p, a, b in zip(ps, lo, hi)):
        return f"params must be {len(lo)} numbers within {lo} .. {hi}"
    return None


class Server:
    """Client of ag006_server.py."""

    def __init__(self, log, ranges):
        import os
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        self.err = open(str(log) + ".stderr", "a")
        self.proc = subprocess.Popen([G4.KINDER_PY, str(ROOT / "ag006_server.py"), "serve", str(log), ranges], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env, cwd=str(ROOT))
        self.ready, self.calls, self.skill_executions = json.loads(self.proc.stdout.readline()), 0, 0

    def call(self, cmd, **kw):
        self.calls += 1
        self.proc.stdin.write(json.dumps({"cmd": cmd, **kw}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("the skill server exited")
        r = json.loads(line)
        self.skill_executions += cmd in ("execute_action", "run_planner") and "error" not in r
        return r

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()
        self.err.close()


def run_program_episode(server, code, family, size, seed):
    """One scored episode of a FROZEN skill program in the sandbox, no simulator attached; every action is shape-checked
    against the family's declared skill signatures and executed by the server."""
    t0 = time.time()
    obs = server.call("reset", family=family, size=size, seed=seed)
    rec = {"family": family, "size": size, "seed": seed, "success": False, "valid": "error" not in obs, "decisions": [], "program_error": None}
    if not rec["valid"]:
        return {**rec, "end": "reset failed: " + str(obs.get("error"))}
    actions, sess, last, end, n0 = server.call("available_actions")["actions"], G4.SkillSession(sim=None), None, None, remaining(obs)
    try:
        err = sess.load(code) or sess.reset(obs)
        while err is None and not obs["done"] and len(rec["decisions"]) < MAX_DECISIONS_FACTOR * (size + 2):
            ta = time.time()
            a, err = sess.act(obs, last)
            if err is not None:
                break
            dt = time.time() - ta
            if a.get("stop"):
                end = "program stopped: " + str(a.get("reason"))[:100]
                break
            bad = check_skill_action(a, obs, actions)
            if bad:
                last = {"status": "invalid", "reason": bad, "steps": 0, "action": a}
                rec["decisions"].append({"action": a, "status": "invalid", "steps": 0, "act_s": round(dt, 4)})
                continue
            before = remaining(obs)
            r = server.call("execute_action", action={"skill": a["skill"], "objects": a["objects"], "params": a["params"]})
            if "error" in r:
                err = "server: " + r["error"]
                break
            obs, last = r["observation"], {"status": r["status"], "steps": r["steps"], "action": a}
            rec["decisions"].append({"action": a, "status": r["status"], "steps": r["steps"], "progress": before - remaining(obs), "act_s": round(dt, 4)})
        rec["program_error"] = err and err[-400:]
    except B.SandboxError as e:
        rec["program_error"] = f"sandbox: {e}"
    finally:
        sess.close()
    final, d = server.call("observe"), rec["decisions"]
    rec.update({"success": bool(final["goal_met"]), "end": "goal" if final["goal_met"] else end or ("program error" if rec["program_error"] else "step budget" if final["steps_left"] <= 0 else "decision limit"),
                "done_items": size - remaining(final), "done_at_start": size - n0, "skills": sum(x["status"] != "invalid" for x in d), "invalid_actions": sum(x["status"] == "invalid" for x in d), "failed_skills": sum(x["status"] == "failed" for x in d),
                "by_skill": {k: sum(x["action"].get("skill") == k for x in d if x["status"] != "invalid") for k in sorted({x["action"].get("skill") for x in d if isinstance(x["action"], dict)}, key=str)},
                "simulator_steps": final["steps_used"], "act_s_total": round(sum(x["act_s"] for x in d), 3), "wall_s": round(time.time() - t0, 2)})
    return rec


def parse_seeds(spec):
    out = []
    for part in str(spec).split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def evaluate_program(program, out, ranges, family, sizes, seeds):
    code = Path(program).read_text()
    bad = G4.static_check(code)
    if bad:
        sys.exit("static check: " + "; ".join(bad))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(json.loads(x)["size"], json.loads(x)["seed"]) for x in out.read_text().splitlines()} if out.exists() else set()
    server = Server(str(out) + ".server.jsonl", ranges)
    try:
        with open(out, "a") as f:
            for n in [int(x) for x in str(sizes).split(",")]:
                rows = []
                for s in parse_seeds(seeds):
                    if (n, s) in done:
                        continue
                    r = run_program_episode(server, code, family, n, s)
                    rows.append(r)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                if rows:
                    print(Path(program).name, family, n, "success", sum(r["success"] for r in rows), "of", len(rows), "invalid", sum(r.get("invalid_actions", 0) for r in rows), "errors", sum(bool(r.get("program_error")) for r in rows),
                          "skills", round(sum(r.get("skills", 0) for r in rows) / len(rows), 1), flush=True)
    finally:
        server.close()


# ---------------------------------------------------------------- the registry (AG005's entry format plus the family)

def load_registry(reg_dir):
    f = Path(reg_dir) / "index.json" if reg_dir else None
    return json.loads(f.read_text()) if f is not None and f.exists() else {}


def register(reg_dir, code, family, description, origin, validation, known_failures=(), request=None, cost_usd=None, lineage=None):
    reg_dir = Path(reg_dir)
    bad = G4.static_check(code)
    if bad:
        raise ValueError("static check: " + "; ".join(bad))
    aid, idx = "cap_" + sha(code)[:12], load_registry(reg_dir)
    reg_dir.mkdir(parents=True, exist_ok=True)
    (reg_dir / f"{aid}.py").write_text(code)
    idx[aid] = {"artifact_id": aid, "content_sha256": sha(code), "family": family, "description": description, "applicability": f"{FAMILY[family]['task'](0).replace(' 0 ', ' ')}: tasks of the kind `{family}`, any size", "origin": origin,
                "validation": validation, "known_failure_modes": list(known_failures), "requested_as": request, "generation_cost_usd": cost_usd, "lineage": lineage, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "status": "validated"}
    (reg_dir / "index.json").write_text(json.dumps(idx, indent=1) + "\n")
    return idx[aid]


def tools_for(reg, actions, coding, request="v1"):
    obj = lambda props, req: {"type": "object", "properties": props, "required": req, "additionalProperties": False}  # noqa: E731
    skills = "; ".join(f"skill={a['skill']!r} objects of types {a['object_types']} params={len(a['params']['low'])} number(s) within {a['params']['low']}..{a['params']['high']}" for a in actions)
    listing = "; ".join(f"{a['artifact_id']}: {a['description']} (for: {a['applicability']})" for a in reg.values() if a["status"] == "validated") or "none yet"
    t = [{"name": "observe_scene", "description": "Return the current scene.", "input_schema": obj({}, [])},
         {"name": "run_planner", "description": "Ask the built-in planner to plan from the current scene and execute its plan. Returns plan_executed, no_plan_found or plan_failed, and the new scene. May take up to a minute.", "input_schema": obj({}, [])},
         {"name": "execute_skill", "description": "Run one skill yourself. `objects` are object names from the scene. Skills available in this task: " + skills + ". Rejected while a proposal is open.",
          "input_schema": obj({"skill": {"type": "string"}, "objects": {"type": "array", "items": {"type": "string"}}, "params": {"type": "array", "items": {"type": "number"}}}, ["skill", "objects", "params"])},
         {"name": "list_capabilities", "description": "List the program tools in the capability registry, with what each is for.", "input_schema": obj({}, [])},
         {"name": "invoke_registered_tool", "description": "Ask a registered program tool for the next skill in the current scene. Returns a proposal_id and a summary, or says stop. Registered now: " + listing, "input_schema": obj({"artifact_id": {"type": "string"}}, ["artifact_id"])},
         {"name": "execute_proposal", "description": "Run exactly the skill of a proposal. The proposal is used up by this call whatever the result.", "input_schema": obj({"proposal_id": {"type": "string"}}, ["proposal_id"])},
         {"name": "decline_proposal", "description": "Discard a proposal you do not want to execute.", "input_schema": obj({"proposal_id": {"type": "string"}, "reason": {"type": "string"}}, ["proposal_id", "reason"])},
         {"name": "stop_task", "description": "End the episode without success because the task cannot be done. Accepted only with evidence; one failed tool call is not evidence.", "input_schema": obj({"reason": {"type": "string"}}, ["reason"])},
         {"name": "finish", "description": "End the episode. Success is checked independently.", "input_schema": obj({"summary": {"type": "string"}}, ["summary"])}]
    if coding is not None:
        fields = REQUEST_FIELDS[request]
        t.insert(7, {"name": "request_capability", "description": "Ask a coding agent to write a new program tool when the existing tools and registered capabilities are not enough for this kind of task. Accepted only with evidence that they fall short. Report what you observed; say so where you do not know.",
                     "input_schema": obj({k: {"type": "string", **({"description": REQUEST_HELP[k]} if k in REQUEST_HELP else {})} for k in fields}, list(fields))})
    return t


def episode(server, llm, reg_dir, family, size, seed, coding=None, max_turns=40, store=None, request="v1"):
    obs = server.call("reset", family=family, size=size, seed=seed)
    rec = {"family": family, "size": size, "seed": seed, "coding": "live" if callable(coding) else coding, "request_interface": request, "steps": [], "valid": "error" not in obs}
    if not rec["valid"]:
        return {**rec, "error": obs.get("error")}
    actions, fam = server.call("available_actions")["actions"], FAMILY[family]
    store, gate, ep = store or G4.SkillProposalStore(), StopGate(), f"{family}{size}s{seed}#{time.time_ns()}"
    reg0 = sorted(load_registry(reg_dir))
    sessions, last, t0 = {}, None, time.time()
    messages = [{"role": "user", "content": f"Task: {fam['task'](size)}. {fam['about']} Scene: {json.dumps(brief(obs))}"}]
    c = {"obs_version": 0, "stop_rejected": 0, "no_progress": 0, "planner_failed": 0, "requests": [], "acquired": None, "api_cost_usd": 0.0, "wrong_family": 0}
    llm_s, end, end_class, idle, turn = 0.0, None, None, False, -1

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
        progress = remaining(obs) < before
        c["no_progress"] = 0 if progress else c["no_progress"] + 1
        gate.execution(key, status, progress)
        gate.budget(obs["steps_left"] <= 0)
        return before - remaining(obs)

    try:
        for turn in range(int(max_turns)):
            reg = load_registry(reg_dir)
            tools = tools_for(reg, actions, coding, request)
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
                    content = {"status": "ok", "result": brief(obs)}
                elif tc.name == "run_planner":
                    if store.open_in(ep) is not None:
                        content = {"status": "rejected", "error": "PROPOSAL_PENDING: a proposal is open; execute or decline it first"}
                    else:
                        before = remaining(obs)
                        r = server.call("run_planner")
                        obs = r["observation"]
                        c["obs_version"] += 1
                        c["planner_failed"] += r["status"] != "plan_executed"
                        new = after(before, "run_planner", "completed" if r["status"] == "plan_executed" else "failed")
                        gate.tool_result("run_planner", r["status"] == "plan_executed")
                        content = {"status": r["status"], "error": r.get("reason"), "planning_s": r.get("planning_s"), "newly_done": new, "result": brief(obs)}
                        extra["planner"] = {k: r.get(k) for k in ("status", "planning_s", "steps")}
                elif tc.name == "list_capabilities":
                    content = {"status": "ok", "result": [{k: a_[k] for k in ("artifact_id", "description", "applicability", "validation")} for a_ in reg.values() if a_["status"] == "validated"]}
                elif tc.name == "request_capability" and coding is not None:
                    req = {k: str(args.get(k, ""))[:1500] for k in REQUEST_FIELDS[request]}
                    evidence = "the planner found no plan" if c["planner_failed"] else f"{c['no_progress']} executions made no progress" if c["no_progress"] >= NO_PROGRESS_FOR_REQUEST else None
                    have = [a_["artifact_id"] for a_ in reg.values() if a_["status"] == "validated" and a_.get("family") == family]
                    entry = {"turn": turn + 1, "request": req, "harness_evidence": evidence, "capabilities_for_this_family": have, "registered_total": len(reg), "planner_calls_failed": c["planner_failed"], "executions_without_progress": c["no_progress"]}
                    if have:
                        entry["decision"] = "rejected: a capability for this kind of task is registered"
                        content = {"status": "rejected", "error": f"CAPABILITY_EXISTS: a validated capability for this kind of task is registered ({have}); use invoke_registered_tool"}
                    elif evidence is None:
                        entry["decision"] = "rejected: no evidence yet"
                        content = {"status": "rejected", "error": "REQUEST_NOT_JUSTIFIED: nothing in this episode shows that the existing tools fall short; try them first (run_planner, execute_skill)"}
                    elif coding == "dry":
                        entry["decision"] = "accepted (dry run)"
                        end, end_class, content = "capability requested (dry run)", "request_recorded", {"status": "ok", "result": "request recorded; no coding agent is attached in this run"}
                    else:
                        entry["decision"] = "accepted"
                        res = coding(req, {"family": family, "size": size, "seed": seed, "evidence": evidence})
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
                    if artifact in reg and reg[artifact].get("family") != family:
                        c["wrong_family"] += 1
                        extra["wrong_family"] = True
                    if artifact not in reg:
                        content = {"status": "invalid", "error": f"unknown artifact; registered: {list(reg)}"}
                    elif still is not None and still["artifact_id"] == artifact and store.take(still["proposal_id"], ep, c["obs_version"], server.call("observe"), still["program_sha256"])[1] is None:
                        content = {"status": "ok", "result": {**store.public(still["proposal_id"]), "note": "this proposal is still open"}}
                    else:
                        action, err, o = program_action(reg, artifact)
                        bad = None if err or action.get("stop") else check_skill_action(action, o, actions)
                        if err or bad:
                            gate.tool_result("invoke_registered_tool", False)
                            k = gate.tool_failures["invoke_registered_tool"]
                            if bad:
                                last = {"status": "invalid", "reason": bad, "steps": 0, "action": action}
                            content = {"status": "failed", "error": ("the program could not run in this task: " + err[-160:]) if err else f"the program proposed a skill call that is not valid in this task ({bad})", "tool_failures_in_a_row": k,
                                       "next": "ask again, or consider whether this capability was made for this kind of task" if k < TOOL_FAILURES else "this tool keeps failing here: act yourself, request a capability if none fits, or call stop_task"}
                        elif action.get("stop"):
                            gate.tool_result("invoke_registered_tool", True)
                            gate.program_said_stop()
                            content = {"status": "ok", "result": {"proposal": "stop", "reason": action.get("reason")}}
                        else:
                            store.invalidate_open(ep, "superseded")
                            pub = store.issue(ep, c["obs_version"], o, artifact, reg[artifact]["content_sha256"], action, G4_ACTIONS(actions))
                            gate.tool_result("invoke_registered_tool", True)
                            content, extra["proposal_id"], extra["proposed_action"] = {"status": "ok", "result": {**pub, "summary": f"{action['skill']}({', '.join(action['objects'])}) params {action['params']}"}}, pub["proposal_id"], action
                elif tc.name == "execute_proposal":
                    pid, o = args.get("proposal_id"), server.call("observe")
                    p = store.record(pid) if isinstance(pid, str) else None
                    f = None if p is None else Path(reg_dir) / f"{p['artifact_id']}.py"
                    action, err = store.take(pid, ep, c["obs_version"], o, sha(f.read_text()) if f is not None and f.exists() else None)
                    extra["proposal_id"] = pid
                    if err:
                        obs, content = o, {"status": "rejected", "error": f"{err['code']}: {err['detail']}", "result": brief(o)}
                    else:
                        before = remaining(obs)
                        r = server.call("execute_action", action=action)
                        obs, last = r["observation"], {"status": r["status"], "steps": r["steps"], "action": action}
                        c["obs_version"] += 1
                        new = after(before, action["skill"] + ":" + ",".join(action["objects"]), r["status"])
                        store.consumed(pid, r["status"])
                        content = {"status": r["status"], "error": r.get("reason"), "newly_done": new, "result": brief(obs), "next": "this proposal is used up; get a new proposal for the next skill"}
                        extra.update(executed_action=action, artifact_id=p["artifact_id"])
                elif tc.name == "decline_proposal":
                    err = store.decline(args.get("proposal_id"), ep, args.get("reason", ""))
                    content = {"status": "rejected", "error": f"{err['code']}: {err['detail']}"} if err else {"status": "ok"}
                elif tc.name == "execute_skill":
                    action = {"skill": args.get("skill"), "objects": args.get("objects"), "params": args.get("params")}
                    still, bad = store.open_in(ep), check_skill_action(action, obs, actions)
                    if still is not None:
                        content = {"status": "rejected", "error": f"PROPOSAL_PENDING: proposal {still['proposal_id']} is open; call execute_proposal or decline_proposal first"}
                    elif bad:
                        content = {"status": "invalid", "error": bad}
                    else:
                        before = remaining(obs)
                        r = server.call("execute_action", action=action)
                        obs, last = r["observation"], {"status": r["status"], "steps": r["steps"], "action": action}
                        c["obs_version"] += 1
                        new = after(before, action["skill"] + ":" + ",".join(action["objects"]), r["status"])
                        content = {"status": r["status"], "error": r.get("reason"), "newly_done": new, "result": brief(obs)}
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
                        content = {"status": "rejected", "error": f"GOAL_NOT_MET: {remaining(obs)} of {size} are not done", "result": brief(obs)}
                else:
                    content = {"status": "invalid", "error": f"unknown tool {tc.name}"}
                messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": content})
                rec["steps"].append({"task_id": f"{family}:{size}:{seed}", "turn": turn + 1, "available_tools": [x["name"] for x in tools], "selected_tool": tc.name, "tool_arguments": args,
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
    ex, used = [x for x in st if "executed_action" in x], [x["selected_tool"] for x in st]
    code = lambda x: (x["tool_result"]["error"] or "").split(":")[0]  # noqa: E731
    first = lambda name: next((x["turn"] for x in st if x["selected_tool"] == name), None)  # noqa: E731
    reg = load_registry(reg_dir)
    rec.update({"success": bool(final["goal_met"]), "end": end or ("goal" if final["goal_met"] else "step budget"), "end_class": end_class, "done_items": size - remaining(final), "turns": turn + 1, "llm_latency_s": round(llm_s, 1),
                "wall_s": round(time.time() - t0, 1), "simulator_steps": final["steps_used"], "registry_at_start": reg0, "registry_at_end": sorted(reg), "capabilities_for_this_family_at_start": [a for a in reg0 if reg.get(a, {}).get("family") == family],
                "planner_calls": used.count("run_planner"), "planner_failed": c["planner_failed"], "list_capabilities_calls": used.count("list_capabilities"), "skill_executions": len(ex),
                "executed_by_proposal": sum("proposal_id" in x for x in ex), "executed_directly": sum(bool(x.get("direct")) for x in ex), "invocations": used.count("invoke_registered_tool"), "wrong_family_invocations": c["wrong_family"],
                "artifacts_used": sorted({x["artifact_id"] for x in ex if x.get("artifact_id")}), "capability_requests": c["requests"], "request_attempts": len(c["requests"]), "request_accepted": sum(r["decision"].startswith("accepted") for r in c["requests"]),
                "first_request_turn": first("request_capability"), "acquired": c["acquired"], "api_cost_usd": round(c["api_cost_usd"], 4), "stop_requests": used.count("stop_task"), "stop_rejected": c["stop_rejected"],
                "invalid_calls": sum(x["tool_result"]["status"] == "invalid" for x in st), "tool_failures": sum(x["selected_tool"] == "invoke_registered_tool" and x["tool_result"]["status"] == "failed" for x in st),
                "stale_attempts": sum(code(x) == "STALE_PROPOSAL" for x in st), "consumed_attempts": sum(code(x) == "PROPOSAL_CONSUMED" for x in st), "pending_rejections": sum(code(x) == "PROPOSAL_PENDING" for x in st),
                "finish_rejected": sum(x["selected_tool"] == "finish" and x["tool_result"]["status"] == "rejected" for x in st), "proposal_log": store.log(ep)})
    return rec


def G4_ACTIONS(actions):
    """AG004's store validates object kinds by StickButton names; the generic shape check above has already passed, so the
    store is given signatures whose type names it does not restrict."""
    return [{**a, "object_types": ["any"] * len(a["object_types"])} for a in actions]


def parse_tasks(spec):
    return [(f, int(n), int(s)) for f, n, s in (t.split(":") for t in str(spec).split(","))]


def run(out_dir, ranges, tasks, registry=None, coding="none", model="qwen3:8b", max_turns=40, request="v1"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    done = {(json.loads(x)["family"], json.loads(x)["size"], json.loads(x)["seed"]) for x in res.read_text().splitlines()} if res.exists() else set()
    server = Server(str(out / "server.jsonl"), ranges)
    try:
        for k, (fam, n, s) in enumerate(parse_tasks(tasks)):
            if (fam, n, s) in done:
                continue
            r = episode(server, OllamaLLMClient(model=model), registry, fam, n, s, None if coding == "none" else coding, int(max_turns), request=request)
            r.update(model=model, stream_index=k)
            with open(res, "a") as f:
                f.write(json.dumps(r, default=str) + "\n")
            print(k, fam, n, s, r.get("success"), r.get("end_class"), "turns", r.get("turns"), "planner", r.get("planner_calls"), "req", r.get("request_attempts"), r.get("request_accepted"), "invoke", r.get("invocations"),
                  "wrong", r.get("wrong_family_invocations"), "used", r.get("artifacts_used"), f"{r.get('wall_s')}s", flush=True)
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
