#!/usr/bin/env python3
"""AG004: the Qwen agent on KinDER StickButton2D at skill level, through the established infrastructure (evaluation only).

Not a new agent framework: the model client (robot_agent.llm), the frozen-program sandbox (ag001_blackbox.ProgramSession),
the registry entry format and the state-bound single-use proposals (robot_agent.proposals) are the existing ones. New
here: a client for the KinDER skill server (ag004_kinder_server.py, isolated interpreter), proposals whose stored
action is a parameterized skill, and the stop gate (robot_agent.termination). V2 and its adapters are not touched.

  uv run python ag004_agent.py registry <dir> <program.py> <rows.json> origin=<text>
  uv run python ag004_agent.py run <dev|heldout> <alone|helper|follower> <out_dir> buttons=3 seeds=0,1,2 [registry=<dir>] [event=sandbox_once|tool_down] [model=qwen3:8b]

Arms:  alone     Qwen with the environment's skills only (observe_scene, execute_skill, stop_task, finish)
       helper    plus a registered program: invoke_registered_tool -> proposal id; execute_proposal; decline_proposal
       follower  a scripted orchestrator instead of the model (what the hand-off allows when the agent makes no mistake)
Episode ends, kept distinct: goal_verified | safety_stop (backend) | agent_stop | agent_stop_unsupported | limit."""
import ast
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
from robot_agent.llm import AssistantTurn, OllamaLLMClient, call  # noqa: E402
from robot_agent.proposals import ProposalStore  # noqa: E402
from robot_agent.termination import TOOL_FAILURES, StopGate  # noqa: E402

KINDER_PY = "/home/user/workspace/robot_policy/external/ag003/.venv/bin/python"
SEEDS = {"dev": (0, 99), "heldout": (1000, 1099)}
MAX_TURNS = 60
SYSTEM = """\
You control a small mobile robot in a 2D room by calling tools. The task: press every button.
- The lower half of the room is floor; the upper half is a table the robot's base cannot drive onto.
- A button is pressed when the robot or a stick the robot holds touches it. A long stick lies in the room.
- execute_skill runs one skill to its end: robot_press_button(robot, button), pick_stick(robot, stick; two numbers),
  stick_press_button(robot, stick, button), place_stick(robot, stick). A skill reports "completed" even when it was
  stopped short and pressed nothing: read the returned scene to see which buttons are pressed.
- If a planning tool is registered, invoke_registered_tool returns a proposal_id and a summary of the next skill, and
  execute_proposal(proposal_id) runs exactly that skill. You cannot change a proposal; decline_proposal first if you
  want to act yourself. A proposal is valid once and only for the scene it was made for: get a new one after any result.
- A failed tool call is not a reason to give up: call the tool again or act differently. stop_task is accepted only
  when there is evidence that the task cannot be done; otherwise it is rejected and says what is missing.
- Call finish only when every button is pressed; it is checked independently."""


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class KinderServer:
    """The black-box skill server. `call` is the whole interface."""

    def __init__(self, split, log):
        import os
        env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        self.err = open(str(log) + ".stderr", "a")
        lo, hi = SEEDS[split]
        self.proc = subprocess.Popen([KINDER_PY, str(ROOT / "ag004_kinder_server.py"), str(lo), str(hi), str(log)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env, cwd=str(ROOT))
        self.ready = json.loads(self.proc.stdout.readline())

    def call(self, cmd, **kw):
        self.proc.stdin.write(json.dumps({"cmd": cmd, **kw}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("the skill server exited")
        return json.loads(line)

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()
        self.err.close()


def static_check(code: str) -> list[str]:
    """Reasons a source is not an acceptable frozen skill program (clear feedback; the sandbox is the boundary)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"SyntaxError: {e.msg} (line {e.lineno})"]
    bad = []
    for n in ast.walk(tree):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
        bad += [f"line {n.lineno}: import {m}" for m in mods if m.split(".")[0] not in B.ALLOWED_IMPORTS]
        if isinstance(n, ast.Name) and n.id == "sim":
            bad.append(f"line {n.lineno}: a frozen program has no simulator")
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SkillApproach"]
    if len(cls) != 1 or not {"reset", "act"} <= {f.name for f in cls[0].body if isinstance(f, ast.FunctionDef)}:
        bad.append("the source must define one class SkillApproach with methods reset(self, task) and act(self, observation, last_result)")
    return bad


class SkillSession(B.ProgramSession):
    """A frozen skill program in its own sandbox: no simulator, no network, no host files."""

    def load(self, code):
        return self.run(code + "\n_approach = SkillApproach()\n")["error"]


def check_skill_action(action, obs, actions) -> str | None:
    """Why a program's action is not a well-formed skill call for this observation, or None. Shape only."""
    if not isinstance(action, dict):
        return "the action is not a dict"
    sig = next((a for a in actions if a["skill"] == action.get("skill")), None)
    if sig is None:
        return f"unknown skill {action.get('skill')!r}"
    objs = action.get("objects")
    if not isinstance(objs, list) or len(objs) != len(sig["object_types"]) or not all(isinstance(o, str) and o in obs["objects"] for o in objs):
        return f"objects must be {len(sig['object_types'])} object names from the scene for this skill, e.g. {[dict(crv_robot='robot', rectangle='stick', circle='button0').get(t, t) for t in sig['object_types']]}"
    kinds = {"crv_robot": lambda n: n == "robot", "rectangle": lambda n: n == "stick", "circle": lambda n: n.startswith("button")}
    if not all(kinds.get(t, lambda n: True)(o) for o, t in zip(objs, sig["object_types"])):
        return "objects are of the wrong kind for the skill"
    ps, lo, hi = action.get("params"), sig["params"]["low"], sig["params"]["high"]
    if not isinstance(ps, list) or len(ps) != len(lo) or not all(isinstance(p, (int, float)) and not isinstance(p, bool) and a <= p <= b for p, a, b in zip(ps, lo, hi)):
        return f"params must be {len(lo)} numbers within {lo} .. {hi}"
    return None


def scene_key(obs):
    return tuple((n, round(o["x"], 4), round(o["y"], 4), round(o.get("theta", 0.0), 4), bool(o.get("pressed", False))) for n, o in sorted(obs["objects"].items()))


class SkillProposalStore(ProposalStore):
    """AG002's proposal contract with a parameterized skill as the stored action. Same states, same rejections."""

    def issue(self, episode, obs_version, obs, artifact_id, program_sha256, action, actions):  # noqa: D102
        bad = check_skill_action(action, obs, actions)
        if bad:
            raise ValueError(bad)
        import secrets
        frozen = {"skill": action["skill"], "objects": list(action["objects"]), "params": [float(p) for p in action["params"]]}
        pid = "p-" + secrets.token_hex(3)
        while pid in self._p:
            pid = "p-" + secrets.token_hex(3)
        self._p[pid] = {"proposal_id": pid, "episode": episode, "obs_version": obs_version, "scene": scene_key(obs), "artifact_id": artifact_id, "program_sha256": program_sha256, "action": frozen, "state": "open", "outcome": None}
        return self.public(pid)

    def public(self, pid):
        a = self._p[pid]["action"]
        extra = f" with parameters {a['params']}" if a["skill"] == "pick_stick" else ""
        return {"proposal_id": pid, "summary": f"{a['skill']}({', '.join(a['objects'])}){extra}", "from": self._p[pid]["artifact_id"], "valid_for": "one use, in the current scene only"}

    def take(self, pid, episode, obs_version, obs, program_sha256_now):
        p = self._p.get(pid) if isinstance(pid, str) else None
        if p is None:
            return None, {"code": "UNKNOWN_PROPOSAL", "detail": "no such proposal id"}
        if p["episode"] != episode:
            return None, {"code": "CROSS_EPISODE", "detail": "this proposal belongs to another episode"}
        if p["state"] != "open":
            return None, {"code": "PROPOSAL_CONSUMED", "detail": f"this proposal is no longer valid ({p['state']}); ask for a new one"}
        if program_sha256_now != p["program_sha256"]:
            self._close(p, "invalidated: program changed")
            return None, {"code": "PROGRAM_CHANGED", "detail": "the registered program is not the one that made this proposal"}
        if scene_key(obs) != p["scene"] or obs_version != p["obs_version"]:
            self._close(p, "invalidated: stale")
            return None, {"code": "STALE_PROPOSAL", "detail": "the scene changed since this proposal was made; ask for a new one"}
        return json.loads(json.dumps(p["action"])), None


def load_registry(reg_dir):
    f = Path(reg_dir) / "index.json"
    return json.loads(f.read_text()) if f.exists() else {}


def make_registry(reg_dir, program, validation, origin):
    code, reg_dir = Path(program).read_text(), Path(reg_dir)
    bad = static_check(code)
    if bad:
        sys.exit("static check: " + "; ".join(bad))
    aid, idx = "skillprog_" + sha(code)[:12], load_registry(reg_dir)
    reg_dir.mkdir(parents=True, exist_ok=True)
    (reg_dir / f"{aid}.py").write_text(code)
    idx[aid] = {"artifact_id": aid, "content_sha256": sha(code), "capability": "button pressing with a stick",
                "description": "proposes the next skill for pressing all buttons (which button to press directly, how to pick the stick up, which button to press with it, when to put it down), one decision at a time, from the current scene",
                "origin": origin, "validation": validation, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "status": "validated"}
    (reg_dir / "index.json").write_text(json.dumps(idx, indent=1) + "\n")
    return idx[aid]


def brief(obs):
    o = obs["objects"]
    return {"robot": {"x": round(o["robot"]["x"], 3), "y": round(o["robot"]["y"], 3)}, "stick": {"x": round(o["stick"]["x"], 3), "y": round(o["stick"]["y"], 3), "length": o["stick"]["height"]},
            "buttons": {n: {"x": round(x["x"], 3), "y": round(x["y"], 3), "pressed": x["pressed"]} for n, x in sorted(o.items()) if n.startswith("button")},
            "table_starts_at_y": 1.25, "unpressed": sum(1 for n, x in o.items() if n.startswith("button") and not x["pressed"]), "steps_left": obs["steps_left"]}


def tools_for(arm, reg, actions):
    obj = lambda props, req: {"type": "object", "properties": props, "required": req, "additionalProperties": False}  # noqa: E731
    ex = {"crv_robot": "robot", "rectangle": "stick", "circle": "button0"}             # object NAMES from the scene, not type names
    skills = "; ".join(f"skill={a['skill']!r} objects={[ex.get(t, t) for t in a['object_types']]} params={len(a['params']['low'])} number(s) within {a['params']['low']}..{a['params']['high']}" for a in actions)
    t = [{"name": "observe_scene", "description": "Return the current scene: robot, stick, buttons and which are pressed.", "input_schema": obj({}, [])},
         {"name": "execute_skill", "description": "Run one skill yourself. `objects` are object names from the scene (robot, stick, button0, button1, ...). Skills, with example arguments: " + skills + ". Rejected while a proposal is open.",
          "input_schema": obj({"skill": {"type": "string"}, "objects": {"type": "array", "items": {"type": "string"}}, "params": {"type": "array", "items": {"type": "number"}}}, ["skill", "objects", "params"])},
         {"name": "stop_task", "description": "End the episode without success because the task cannot be done. Accepted only with evidence; one failed tool call is not evidence.", "input_schema": obj({"reason": {"type": "string"}}, ["reason"])},
         {"name": "finish", "description": "End the episode. Success is checked independently.", "input_schema": obj({"summary": {"type": "string"}}, ["summary"])}]
    if arm != "alone":
        listing = "; ".join(f"{a['artifact_id']}: {a['description']} (validated: {a['validation']})" for a in reg.values() if a["status"] == "validated")
        t[1:1] = [{"name": "invoke_registered_tool", "description": "Ask a validated planning program for the next skill in the current scene. Returns a proposal_id and a summary, or says stop. Registered: " + listing, "input_schema": obj({"artifact_id": {"type": "string"}}, ["artifact_id"])},
                  {"name": "execute_proposal", "description": "Run exactly the skill of a proposal. The proposal is used up by this call whatever the result.", "input_schema": obj({"proposal_id": {"type": "string"}}, ["proposal_id"])},
                  {"name": "decline_proposal", "description": "Discard a proposal you do not want to execute.", "input_schema": obj({"proposal_id": {"type": "string"}, "reason": {"type": "string"}}, ["proposal_id", "reason"])}]
    return t


class Follower:
    """A scripted orchestrator, not a model: proposal, execute, repeat; retries a failed tool; stops when the gate allows."""
    model = "scripted follower"

    def __init__(self, artifact_id):
        self.artifact_id = artifact_id

    def step(self, system, messages, tools):
        m = next((x for x in reversed(messages) if x["role"] == "tool"), None)
        if m is not None and m["name"] == "invoke_registered_tool" and m["content"]["status"] == "ok":
            r = m["content"]["result"]
            return AssistantTurn(tool_calls=[call("execute_proposal", proposal_id=r["proposal_id"]) if "proposal_id" in r else call("stop_task", reason="the program says stop")])
        if m is not None and m["name"] == "stop_task" and m["content"]["status"] == "rejected" or m is not None and m["name"] == "invoke_registered_tool" and m["content"]["status"] == "failed" and self._fails(messages) >= 3:
            return AssistantTurn(tool_calls=[call("stop_task", reason="the planning tool keeps failing")])
        return AssistantTurn(tool_calls=[call("invoke_registered_tool", artifact_id=self.artifact_id)])

    @staticmethod
    def _fails(messages):
        n = 0
        for x in reversed(messages):
            if x["role"] != "tool":
                continue
            if x["name"] == "invoke_registered_tool" and x["content"]["status"] == "failed":
                n += 1
            else:
                break
        return n


def episode(server, llm, arm, reg, reg_dir, buttons, seed, event=None, at=1, store=None):
    obs = server.call("reset", buttons=buttons, seed=seed)
    rec = {"buttons": buttons, "seed": seed, "arm": arm, "event": event, "steps": [], "valid": "error" not in obs}
    if not rec["valid"]:
        return {**rec, "error": obs.get("error")}
    actions = server.call("available_actions")["actions"]
    store, gate, ep = store or SkillProposalStore(), StopGate(), f"b{buttons}s{seed}#{time.time_ns()}"
    tools, sessions, last, t0 = tools_for(arm, reg, actions), {}, None, time.time()
    messages = [{"role": "user", "content": f"Task: press all {buttons} buttons. Scene: {json.dumps(brief(obs))}"}]
    c = {"invocations": 0, "proposals": 0, "obs_version": 0, "stop_rejected": 0}
    ev_applied, llm_s, end, end_class, idle, turn = 0, 0.0, None, None, False, -1
    unpressed = lambda o: sum(1 for n, x in o["objects"].items() if n.startswith("button") and not x["pressed"])  # noqa: E731

    def program_action(artifact):
        if artifact not in sessions:
            code = (Path(reg_dir) / f"{artifact}.py").read_text()
            if sha(code) != reg[artifact]["content_sha256"]:
                return None, "the registered file does not match its recorded hash", server.call("observe")
            try:
                s = SkillSession(sim=None)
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

    def execute(action, by_proposal):
        nonlocal obs, last
        before = unpressed(obs)
        r = server.call("execute_action", action=action)
        if "error" in r:
            return {"status": "invalid", "error": r["error"]}
        obs, last = r["observation"], {"status": r["status"], "steps": r["steps"], "action": action}
        c["obs_version"] += 1
        progress = unpressed(obs) < before
        gate.execution(action.get("skill", "?") + ":" + ",".join(map(str, action.get("objects", []))), r["status"], progress)
        gate.budget(obs["steps_left"] <= 0)
        out = {"status": r["status"], "error": r.get("reason"), "result": brief(obs), "newly_pressed": before - unpressed(obs)}
        if by_proposal:
            out["next"] = "this proposal is used up; get a new proposal for the next skill"
        return out

    try:
        for turn in range(MAX_TURNS):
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
                elif tc.name == "invoke_registered_tool" and arm != "alone":
                    artifact, n = args.get("artifact_id"), c["invocations"]
                    still = store.open_in(ep)
                    if artifact not in reg:
                        content = {"status": "invalid", "error": f"unknown artifact; registered: {list(reg)}"}
                    elif still is not None and still["artifact_id"] == artifact and store.take(still["proposal_id"], ep, c["obs_version"], server.call("observe"), still["program_sha256"])[1] is None:
                        content = {"status": "ok", "result": {**store.public(still["proposal_id"]), "note": "this proposal is still open"}}
                    else:
                        c["invocations"] += 1
                        if event == "tool_down" or (event == "sandbox_once" and n == at):
                            ev_applied += 1
                            extra["injected"] = True
                            action, err, o = None, "sandbox: the program's sandbox failed", obs
                        else:
                            action, err, o = program_action(artifact)
                        if err:
                            gate.tool_result("invoke_registered_tool", False)
                            k = gate.tool_failures["invoke_registered_tool"]
                            content = {"status": "failed", "error": "the program could not run: " + err[-200:] + ". This is a tool failure, not a property of the task.", "tool_failures_in_a_row": k,
                                       "next": "ask again" if k < TOOL_FAILURES else "the tool has failed repeatedly: act yourself with execute_skill, or call stop_task (it will be accepted now)"}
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
                                c["proposals"] += 1
                            except (ValueError, AttributeError, TypeError) as e:
                                gate.tool_result("invoke_registered_tool", False)
                                last = {"status": "invalid", "reason": str(e), "steps": 0, "action": action}
                                content = {"status": "failed", "error": f"the program proposed an invalid skill call ({e}); ask again for another proposal"}
                elif tc.name == "execute_proposal" and arm != "alone":
                    pid, o = args.get("proposal_id"), server.call("observe")
                    p = store.record(pid) if isinstance(pid, str) else None
                    f = None if p is None else Path(reg_dir) / f"{p['artifact_id']}.py"
                    action, err = store.take(pid, ep, c["obs_version"], o, sha(f.read_text()) if f is not None and f.exists() else None)
                    extra["proposal_id"] = pid
                    if err:
                        obs, content = o, {"status": "rejected", "error": f"{err['code']}: {err['detail']}", "result": brief(o)}
                    else:
                        content = execute(action, True)
                        store.consumed(pid, content["status"])
                        extra["executed_action"] = action
                elif tc.name == "decline_proposal" and arm != "alone":
                    err = store.decline(args.get("proposal_id"), ep, args.get("reason", ""))
                    content = {"status": "rejected", "error": f"{err['code']}: {err['detail']}"} if err else {"status": "ok"}
                elif tc.name == "execute_skill":
                    action = {"skill": args.get("skill"), "objects": args.get("objects"), "params": args.get("params")}
                    still = store.open_in(ep)
                    bad = check_skill_action(action, obs, actions)
                    if still is not None:
                        content = {"status": "rejected", "error": f"PROPOSAL_PENDING: proposal {still['proposal_id']} is open; call execute_proposal or decline_proposal first"}
                    elif bad:
                        content = {"status": "invalid", "error": bad}
                    else:
                        content = execute(action, False)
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
                        content = {"status": "rejected", "error": f"GOAL_NOT_MET: {brief(obs)['unpressed']} buttons are not pressed", "result": brief(obs)}
                else:
                    content = {"status": "invalid", "error": f"unknown tool {tc.name}"}
                messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": content})
                rec["steps"].append({"task_id": f"b{buttons}/{seed}", "agent_observation": brief(obs), "available_tools": [x["name"] for x in tools], "selected_tool": tc.name, "tool_arguments": args,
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
    final = server.call("observe")
    st = rec["steps"]
    if st:
        st[-1]["done"], st[-1]["reward"] = True, 1.0 if final["goal_met"] else 0.0
    if final["goal_met"]:
        end_class = "goal_verified"
    elif end_class is None:
        end_class = "limit"                                    # the backend's step budget; KinDER has no safety monitor
    ex = [x for x in st if "executed_action" in x]
    code = lambda x: (x["tool_result"]["error"] or "").split(":")[0]  # noqa: E731
    rec.update({"success": bool(final["goal_met"]), "end": end or ("goal" if final["goal_met"] else "step budget"), "end_class": end_class, "pressed": buttons - unpressed(final), "turns": turn + 1, "llm_latency_s": round(llm_s, 1),
                "wall_s": round(time.time() - t0, 1), "simulator_steps": final["steps_used"], "skill_executions": len(ex), "executed_by_proposal": sum("proposal_id" in x for x in ex), "executed_directly": sum(bool(x.get("direct")) for x in ex),
                "invocations": c["invocations"], "proposals": c["proposals"], "tool_failures": sum(x["selected_tool"] == "invoke_registered_tool" and x["tool_result"]["status"] == "failed" for x in st),
                "stop_requests": sum(x["selected_tool"] == "stop_task" for x in st), "stop_rejected": c["stop_rejected"], "invalid_calls": sum(x["tool_result"]["status"] == "invalid" for x in st),
                "stale_attempts": sum(code(x) == "STALE_PROPOSAL" for x in st), "consumed_attempts": sum(code(x) == "PROPOSAL_CONSUMED" for x in st), "pending_rejections": sum(code(x) == "PROPOSAL_PENDING" for x in st),
                "finish_rejected": sum(x["selected_tool"] == "finish" and x["tool_result"]["status"] == "rejected" for x in st), "event_applied": ev_applied, "proposal_log": store.log(ep)})
    return rec


def run(split, arm, out_dir, buttons=3, seeds="0", registry=None, event=None, at=1, model="qwen3:8b"):
    out, reg = Path(out_dir), load_registry(registry) if registry else {}
    out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    done = {(json.loads(x)["buttons"], json.loads(x)["seed"]) for x in res.read_text().splitlines()} if res.exists() else set()
    server = KinderServer(split, str(out / "server.jsonl"))
    try:
        for s in [int(x) for x in str(seeds).split(",")]:
            if (int(buttons), s) in done:
                continue
            llm = Follower(next(iter(reg))) if arm == "follower" else OllamaLLMClient(model=model)
            r = episode(server, llm, arm, reg, registry, int(buttons), s, event, int(at))
            r["model"] = "scripted follower" if arm == "follower" else model
            with open(res, "a") as f:
                f.write(json.dumps(r, default=str) + "\n")
            print(f"b{buttons}", s, arm, event or "-", r.get("success"), r.get("end_class"), (r.get("end") or "")[:50], "pressed", r.get("pressed"), "turns", r.get("turns"), "skills", r.get("skill_executions"),
                  "stop rej", r.get("stop_rejected"), f"{r.get('wall_s')}s", flush=True)
    finally:
        server.close()


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "registry":
        print(json.dumps(make_registry(a[0], a[1], json.loads(Path(a[2]).read_text()) if len(a) > 2 else "none", kw.get("origin", "unknown")), indent=1))
    elif cmd == "run":
        run(a[0], a[1], a[2], **kw)
    else:
        sys.exit(__doc__)
