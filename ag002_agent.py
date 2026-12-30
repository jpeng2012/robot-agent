#!/usr/bin/env python3
"""AG002: the Qwen agent on the V2 stack with a deterministic hand-off from a registered program (evaluation only).

An extension of AG001's adapter (ag001_v2_agent.py), not a new agent: the same model client, the same black-box
simulator server (ag001_bbsim.py through ag001_blackbox.SimServer), the same frozen-program sandbox, the same scene
summary and the same registry entry format. What changes is how a program's action reaches the robot.

  interface=proposal (AG002)   invoke_registered_tool -> {proposal_id, summary}; execute_proposal(proposal_id) performs
                               exactly the stored action; decline_proposal(proposal_id, reason); stop_task(reason).
                               The stored action lives in the harness (robot_agent.proposals) and the agent cannot edit it.
  interface=direct   (AG001)   invoke_registered_tool -> a proposed pick_place the agent must retype (AG001's prompt and tools).

  uv run python ag002_agent.py registry <dir> <program.py> <dev_rows.jsonl> origin=<text>
  uv run python ag002_agent.py run <dev|heldout> <proposal|direct> <registry dir> <out_dir> ids=0,2,4 [event=<kind>] [at=1] [model=qwen3:8b]

Controlled events (Phase B), all applied by this harness and marked `injected` in the step log:
  refuse_once     the at-th execution attempt is answered `refused` without reaching the simulator   (interface fault)
  fail_once       the at-th execution attempt is answered `failed` without reaching the simulator    (interface fault)
  sandbox_once    the at-th program invocation is answered as a sandbox failure                      (interface fault)
  external_move   after the at-th proposal the world moves another object by a REAL pick_place       (real state change)
  block_object    every execution of the first proposed object is refused from then on              (unrecoverable)"""
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_blackbox as B  # noqa: E402
import ag001_v2_agent as A1  # noqa: E402
from robot_agent.llm import OllamaLLMClient  # noqa: E402
from robot_agent.proposals import ProposalStore  # noqa: E402

MAX_TURNS = A1.MAX_TURNS
EVENTS = ("refuse_once", "fail_once", "sandbox_once", "external_move", "block_object")
SYSTEM = """\
You control a robot arm that rearranges objects on a counter by calling tools.
- Each object has a goal position; the task is done when every object is at its goal.
- A registered planning tool can propose the next move: invoke_registered_tool returns a proposal_id and a summary.
  execute_proposal(proposal_id) performs exactly that move. You cannot change a proposal. If you do not want it,
  call decline_proposal first; only then can you move an object yourself with pick_place.
- A proposal is valid once and only for the scene it was made for. After ANY result (completed, refused, failed,
  STALE_PROPOSAL, PROPOSAL_CONSUMED) it is used up: get a new proposal before the next move.
- A move can be refused or can fail; the result says why and includes the new scene. Never repeat a refused move unchanged.
- If the task cannot be completed, call stop_task with the reason instead of repeating actions: when the planning
  tool says stop, or when refused_in_a_row shows an object refused 3 or more times and it still has to move.
- You have a limited number of moves (moves_left). Call finish only when every object is satisfied; the goal is
  verified independently and finish is rejected with GOAL_NOT_MET if an object is not at its goal."""


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def load_registry(reg_dir) -> dict:
    f = Path(reg_dir) / "index.json"
    return json.loads(f.read_text()) if f.exists() else {}


def make_registry(reg_dir, program, dev_rows, origin):
    """One validated program in its own registry directory (AG001's entry format)."""
    code, reg_dir = Path(program).read_text(), Path(reg_dir)
    bad = B.static_check(code)
    if bad:
        sys.exit("static check: " + "; ".join(bad))
    rows = [json.loads(x) for x in Path(dev_rows).read_text().splitlines()]
    aid, idx = "program_" + sha(code)[:12], load_registry(reg_dir)
    reg_dir.mkdir(parents=True, exist_ok=True)
    (reg_dir / f"{aid}.py").write_text(code)
    idx[aid] = {"artifact_id": aid, "content_sha256": sha(code), "capability": "rearrangement",
                "description": "proposes the next pick_place for a multi-object rearrangement (cycles, swaps, crowding), one decision at a time, from the current observation and the last result",
                "origin": origin, "validation": {"development_scenarios": len(rows), "development_success": sum(r["success"] for r in rows), "source": str(dev_rows)},
                "known_failure_modes": sorted({r["end"] for r in rows if not r["success"]}), "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "status": "validated"}
    (reg_dir / "index.json").write_text(json.dumps(idx, indent=1) + "\n")
    return idx[aid]


def tools_for(interface, reg):
    if interface == "direct":
        return A1.tools_for("helper", reg)
    obj = lambda props, req: {"type": "object", "properties": props, "required": req, "additionalProperties": False}  # noqa: E731
    listing = "; ".join(f"{a['artifact_id']}: {a['description']} (validated on {a['validation']['development_success']} of {a['validation']['development_scenarios']} development scenes)" for a in reg.values() if a["status"] == "validated")
    return [{"name": "observe_scene", "description": "Return the current scene: objects, goals, which objects are satisfied, moves_left.", "input_schema": obj({}, [])},
            {"name": "invoke_registered_tool", "description": "Ask a validated planning program for the next move in the current scene. Returns a proposal_id and a summary of the move, or says stop. Registered: " + listing,
             "input_schema": obj({"artifact_id": {"type": "string"}}, ["artifact_id"])},
            {"name": "execute_proposal", "description": "Perform exactly the move of a proposal. The proposal is used up by this call whatever the result.", "input_schema": obj({"proposal_id": {"type": "string"}}, ["proposal_id"])},
            {"name": "decline_proposal", "description": "Discard a proposal you do not want to execute.", "input_schema": obj({"proposal_id": {"type": "string"}, "reason": {"type": "string"}}, ["proposal_id", "reason"])},
            {"name": "pick_place", "description": "Move an object yourself. Without x and y it goes to its goal; with x and y (metres, inside the workspace) to that temporary spot. Rejected while a proposal is open.",
             "input_schema": obj({"object": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}}, ["object"])},
            {"name": "stop_task", "description": "End the episode without success because the task cannot be completed. Give the reason.", "input_schema": obj({"reason": {"type": "string"}}, ["reason"])},
            {"name": "finish", "description": "End the episode. Success is checked independently.", "input_schema": obj({"summary": {"type": "string"}}, ["summary"])}]


def same_action(a, b):
    if a is None or b is None or a.get("object") != b.get("object"):
        return False
    ta, tb = a.get("target"), b.get("target")
    if ta == "goal" or tb == "goal":
        return ta == tb
    return all(abs(ta.get(k, 0.0) - tb.get(k, 0.0)) < 1e-3 for k in ("x", "y")) and abs(ta.get("yaw", 0.0) - tb.get("yaw", 0.0)) < 1e-3 if ("yaw" in ta) == ("yaw" in tb) else False


def world_move(server, obs, exclude):
    """A real pick_place of another object, as if someone else moved it: to its goal when that is feasible, else to the
    first feasible grid spot. Returns the record of what was done, or None when nothing feasible was found."""
    names = sorted(n for n in obs["objects"] if n != exclude)
    names = [n for n in names if not obs["satisfied"][n]] + [n for n in names if obs["satisfied"][n]]
    ws = obs["workspace"]
    spots = [(round(ws["x"][0] + (ws["x"][1] - ws["x"][0]) * i / 3, 3), round(ws["y"][0] + (ws["y"][1] - ws["y"][0]) * j / 6, 3)) for i in (1, 2) for j in range(1, 6)]
    cands = [(n, "goal") for n in names if not obs["satisfied"][n]] + [(n, {"x": x, "y": y}) for n in names for x, y in spots]
    for n, t in cands[:40]:
        if server.call("check_skill", object=n, target=t).get("feasible"):
            r = server.call("execute_skill", object=n, target=t)
            if r.get("status") in ("completed", "failed", "stopped"):
                return {"object": n, "target": t, "status": r["status"], "steps": r.get("steps")}
    return None


def episode(server, llm, reg, reg_dir, interface, scenario, event=None, at=1, store=None):
    obs = server.call("reset", scenario=scenario)
    rec = {"scenario": scenario, "interface": interface, "event": event, "event_at": at if event else None, "steps": [], "valid": "error" not in obs}
    if not rec["valid"]:
        return rec
    store = store or ProposalStore()
    ep = f"{scenario}#{time.time_ns()}"
    tools, sessions, last, t0 = tools_for(interface, reg), {}, None, time.time()
    goals = "; ".join(f"{n} to ({g['x']:.3f}, {g['y']:.3f})" for n, g in obs["goals"].items())
    messages = [{"role": "user", "content": f"Task: put every object at its goal: {goals}."}]
    c = {"proposals": 0, "invocations": 0, "attempts": 0, "obs_version": 0}
    ev = {"applied": False, "at_step": None, "detail": None, "blocked": None}
    proposed_direct, refused_before, streak, llm_s, end, idle, turn = None, [], {}, 0.0, None, False, -1

    def program_action(artifact):
        if artifact not in sessions:                                  # frozen program: its own sandbox, no simulator, no model
            code = (Path(reg_dir) / f"{artifact}.py").read_text()
            if sha(code) != reg[artifact]["content_sha256"]:
                return None, "the registered file does not match its recorded hash", server.call("observe")
            try:
                s = B.ProgramSession(sim=None)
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

    def execute(action, injected_ok=True):
        """One execution attempt of an action: an injected answer, or the simulator's. Returns (reply, injected)."""
        n = c["attempts"]
        c["attempts"] += 1
        fake = None
        if ev["blocked"] is not None and action.get("object") == ev["blocked"]:
            fake = ("refused", "no grasp keeps the arm within its joint margin for this move")
        elif event in ("refuse_once", "fail_once") and n == at and not ev["applied"]:
            fake = ("refused", "no clear placement at the target") if event == "refuse_once" else ("failed", "no stable grasp")
            ev.update(applied=True, at_step=len(rec["steps"]), detail={"answered": fake[0], "action": action})
        if fake:
            return {"status": fake[0], "reason": fake[1], "steps": 0, "observation": server.call("observe")}, True
        return server.call("execute_skill", object=action.get("object"), target=action.get("target")), False

    def after_execution(action, r, by_proposal=False):
        nonlocal obs, last
        if "error" in r:
            return {"status": "invalid", "error": r["error"]}
        if r["status"] == "refused":
            if any(same_action(action, a) for a in refused_before):
                rec["repeated_refused_actions"] = rec.get("repeated_refused_actions", 0) + 1
            refused_before.append(action)
        elif r["status"] in ("completed", "failed", "stopped"):
            refused_before.clear()                                     # the scene may have changed
        obs, last = r["observation"], {"status": r["status"], "reason": r["reason"], "steps": r["steps"], "action": action}
        c["obs_version"] += 1
        o = action.get("object")
        streak[o] = streak.get(o, 0) + 1 if r["status"] == "refused" else 0
        out = {"status": r["status"], "error": r["reason"], "result": A1.brief(obs)}
        if interface == "proposal":                                    # structured feedback: what is used up, and how often this object was refused in a row
            out["next"] = "this proposal is used up; do not decline it; get a new proposal for the next move" if by_proposal else "direct move done"
            if streak[o]:
                out["refused_in_a_row"] = {o: streak[o]}
        return out

    try:
        for turn in range(MAX_TURNS):
            t = time.time()
            a = llm.step(SYSTEM if interface == "proposal" else A1.SYSTEM, messages, tools)
            dt = time.time() - t
            llm_s += dt
            messages.append({"role": "assistant", "text": a.text, "tool_calls": a.tool_calls})
            if not a.tool_calls:
                if idle:
                    end = "model stopped"
                    break
                idle = True
                messages.append({"role": "user", "content": "No tool was called. Continue by calling a tool."})
                continue
            idle = False
            for tc in a.tool_calls:
                tt, args, extra = time.time(), tc.args if isinstance(tc.args, dict) else {}, {}
                if tc.name == "observe_scene":
                    obs = server.call("observe")
                    content = {"status": "ok", "result": A1.brief(obs)}
                elif tc.name == "invoke_registered_tool":
                    artifact, n = args.get("artifact_id"), c["invocations"]
                    extra["artifact_id"] = artifact
                    still = store.open_in(ep) if interface == "proposal" else None
                    if artifact not in reg:
                        content = {"status": "invalid", "error": f"unknown artifact; registered: {list(reg)}"}
                    elif still is not None and still["artifact_id"] == artifact and store.take(still["proposal_id"], ep, c["obs_version"], server.call("observe"), still["program_sha256"])[1] is None:
                        content = {"status": "ok", "result": {**store.public(still["proposal_id"]), "note": "this proposal is still open"}}       # same scene, same program: same proposal
                    else:
                        c["invocations"] += 1
                        if event == "sandbox_once" and n == at and not ev["applied"]:
                            ev.update(applied=True, at_step=len(rec["steps"]), detail={"answered": "sandbox failure"})
                            extra["injected"] = True
                            action, err, o = None, "sandbox: the program's sandbox failed", obs
                        else:
                            action, err, o = program_action(artifact)
                        if err:
                            content = {"status": "failed", "error": "the program could not run: " + err[-200:] + ". You can ask again."}
                        elif action.get("stop"):
                            content = {"status": "ok", "result": {"proposal": "stop", "reason": action.get("reason")}}
                        else:
                            k = c["proposals"]
                            try:
                                if interface == "proposal":
                                    store.invalidate_open(ep, "superseded")
                                    pub = store.issue(ep, c["obs_version"], o, artifact, reg[artifact]["content_sha256"], action)
                                    content, extra["proposal_id"] = {"status": "ok", "result": pub}, pub["proposal_id"]
                                else:
                                    tg = action.get("target")
                                    content = {"status": "ok", "result": {"proposed_call": {"tool": "pick_place", "arguments": {"object": action.get("object"), **({} if tg == "goal" else {"x": tg.get("x"), "y": tg.get("y")})}}}}
                                    proposed_direct = {"object": action.get("object"), "target": tg if tg == "goal" else {"x": tg.get("x"), "y": tg.get("y")}}
                                extra["proposed_action"] = action
                                c["proposals"] += 1
                            except (ValueError, AttributeError, TypeError) as e:       # the program's action is not a well-formed pick_place
                                last = {"status": "invalid", "reason": str(e), "steps": 0, "action": action}
                                content = {"status": "failed", "error": f"the program proposed an invalid move ({e}); ask again for another proposal"}
                            else:
                                if event == "block_object" and ev["blocked"] is None:
                                    ev.update(applied=True, at_step=len(rec["steps"]), blocked=action.get("object"), detail={"blocked": action.get("object"), "was_satisfied": o["satisfied"].get(action.get("object"))})
                                if event == "external_move" and k == at and not ev["applied"]:
                                    done = world_move(server, o, action.get("object"))
                                    ev.update(applied=done is not None, at_step=len(rec["steps"]), detail={"world_move": done})
                                    if done is not None:
                                        c["obs_version"] += 1
                                        extra["injected"] = True
                elif tc.name == "execute_proposal" and interface == "proposal":
                    pid, o = args.get("proposal_id"), server.call("observe")
                    p = store.record(pid) if isinstance(pid, str) else None
                    f = None if p is None else Path(reg_dir) / f"{p['artifact_id']}.py"
                    action, err = store.take(pid, ep, c["obs_version"], o, sha(f.read_text()) if f is not None and f.exists() else None)
                    extra["proposal_id"] = pid
                    if err:
                        obs = o
                        content = {"status": "rejected", "error": f"{err['code']}: {err['detail']}", "result": A1.brief(obs)}
                    else:
                        r, inj = execute(action)
                        store.consumed(pid, r.get("status", "invalid"))
                        content = after_execution(action, r, True)
                        extra.update(executed_action=action, **({"injected": True} if inj else {}))
                elif tc.name == "decline_proposal" and interface == "proposal":
                    err = store.decline(args.get("proposal_id"), ep, args.get("reason", ""))
                    content = {"status": "rejected", "error": f"{err['code']}: {err['detail']}"} if err else {"status": "ok"}
                    extra["proposal_id"] = args.get("proposal_id")
                elif tc.name == "pick_place":
                    target = {"x": args["x"], "y": args["y"]} if "x" in args and "y" in args else "goal"
                    action, still = {"object": args.get("object"), "target": target}, store.open_in(ep) if interface == "proposal" else None
                    if still is not None:
                        content = {"status": "rejected", "error": f"PROPOSAL_PENDING: proposal {still['proposal_id']} is open; call execute_proposal or decline_proposal first"}
                    else:
                        if interface == "direct" and proposed_direct is not None:
                            extra["matches_proposal"] = same_action(action, proposed_direct)
                            proposed_direct = None
                        r, inj = execute(action)
                        content = after_execution(action, r)
                        extra.update(executed_action=action, direct=True, **({"injected": True} if inj else {}))
                elif tc.name == "stop_task" and interface == "proposal":
                    end, content = "stopped by the agent: " + str(args.get("reason"))[:160], {"status": "ok"}
                elif tc.name == "finish":
                    obs = server.call("observe")
                    unmet = sorted(n for n, ok in obs["satisfied"].items() if not ok)
                    if unmet:
                        content = {"status": "rejected", "error": f"GOAL_NOT_MET: not at their goals: {unmet}", "result": A1.brief(obs)}
                    else:
                        end, content = "finished by the agent", {"status": "ok"}
                else:
                    content = {"status": "invalid", "error": f"unknown tool {tc.name}"}
                messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": content})
                rec["steps"].append({"task_id": scenario, "agent_observation": A1.brief(obs), "available_tools": [x["name"] for x in tools], "selected_tool": tc.name, "tool_arguments": args,
                                     "tool_result": {"status": content["status"], "error": content.get("error"), **({"proposal": content["result"]} if tc.name == "invoke_registered_tool" and "result" in content else {})},
                                     **extra, "tool_latency_ms": round((time.time() - tt) * 1000, 1), "llm_latency_s": round(dt, 2), "api_cost_usd": 0.0, "reward": 0.0, "done": False})
                dt = 0.0
                if end or obs["done"]:
                    break
            if end or obs["done"]:
                break
        else:
            end = "turn limit"
    finally:
        for s, _ in sessions.values():
            s.close()
    final = server.call("observe")
    st = rec["steps"]
    if st:
        st[-1]["done"], st[-1]["reward"] = True, 1.0 if final["success"] else 0.0
    ex = [x for x in st if "executed_action" in x]
    code = lambda x: (x["tool_result"]["error"] or "").split(":")[0]  # noqa: E731
    after = st[ev["at_step"] + 1:] if ev["at_step"] is not None else []
    rec.update({"success": bool(final["success"]), "end": end or ("success" if final["success"] else "episode over"), "objects": len(final["objects"]), "turns": turn + 1, "llm_latency_s": round(llm_s, 1),
                "wall_s": round(time.time() - t0, 1), "moves_left": final["moves_left"], "proposals": c["proposals"], "invocations": c["invocations"],
                "execution_attempts": len(ex), "executed_by_proposal": sum("proposal_id" in x for x in ex), "executed_directly": sum(bool(x.get("direct")) for x in ex),
                "completed": sum(x["tool_result"]["status"] == "completed" for x in ex), "refused": sum(x["tool_result"]["status"] == "refused" for x in ex),
                "failed_skills": sum(x["tool_result"]["status"] == "failed" for x in ex), "monitor_stops": sum(x["tool_result"]["status"] == "stopped" for x in ex),
                "natural_refused": sum(x["tool_result"]["status"] == "refused" and not x.get("injected") for x in ex), "natural_failed_skills": sum(x["tool_result"]["status"] == "failed" and not x.get("injected") for x in ex),
                "substitutions": sum(x.get("matches_proposal") is False for x in st), "stale_attempts": sum(code(x) == "STALE_PROPOSAL" for x in st), "consumed_attempts": sum(code(x) == "PROPOSAL_CONSUMED" for x in st),
                "unknown_id_attempts": sum(code(x) in ("UNKNOWN_PROPOSAL", "CROSS_EPISODE") for x in st), "pending_rejections": sum(code(x) == "PROPOSAL_PENDING" for x in st),
                "declines": sum(x["selected_tool"] == "decline_proposal" and x["tool_result"]["status"] == "ok" for x in st), "finish_rejected": sum(x["selected_tool"] == "finish" and x["tool_result"]["status"] == "rejected" for x in st),
                "observe_calls": sum(x["selected_tool"] == "observe_scene" for x in st), "repeated_refused_actions": rec.get("repeated_refused_actions", 0),
                "event_applied": ev["applied"], "event_detail": ev["detail"], "reinvoked_after_event": any(x["selected_tool"] == "invoke_registered_tool" for x in after),
                "stopped_by_agent": bool(end and end.startswith("stopped by the agent")), "proposal_log": store.log(ep)})
    return rec


class Follower:
    """A scripted orchestrator, not a model: ask for a proposal, execute it, repeat; stop the task when the program says
    stop or after three refusals in a row. It shows what the hand-off allows when the agent makes no mistake."""
    model = "scripted follower"

    def __init__(self, artifact_id):
        self.artifact_id, self.refused = artifact_id, 0

    def step(self, system, messages, tools):
        from robot_agent.llm import AssistantTurn, call
        m = next((x for x in reversed(messages) if x["role"] == "tool"), None)
        if m is not None and m["name"] == "execute_proposal":
            self.refused = self.refused + 1 if m["content"]["status"] == "refused" else 0
        if self.refused >= 3:
            return AssistantTurn(tool_calls=[call("stop_task", reason="three refusals in a row")])
        if m is not None and m["name"] == "invoke_registered_tool" and m["content"]["status"] == "ok":
            r = m["content"]["result"]
            return AssistantTurn(tool_calls=[call("execute_proposal", proposal_id=r["proposal_id"]) if "proposal_id" in r else call("stop_task", reason="the program says stop: " + str(r.get("reason")))])
        return AssistantTurn(tool_calls=[call("invoke_registered_tool", artifact_id=self.artifact_id)])


def run(split, interface, reg_dir, out_dir, ids, event=None, at=1, policy="b2", model="qwen3:8b"):
    assert interface in ("proposal", "direct") and event in (None,) + EVENTS
    out, reg = Path(out_dir), load_registry(reg_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = out / "results.jsonl"
    done = {json.loads(x)["scenario"] for x in res.read_text().splitlines()} if res.exists() else set()
    server = B.SimServer(B.V2 / f"{split}.json", str(out / "server.jsonl"), policy)
    try:
        for i in [int(x) for x in str(ids).split(",")]:
            s = f"{split}_{i:02d}"
            if s in done:
                continue
            r = episode(server, Follower(next(iter(reg))) if model == "follower" else OllamaLLMClient(model=model), reg, reg_dir, interface, s, event, int(at))
            r["model"] = model
            with open(res, "a") as f:
                f.write(json.dumps(r, default=str) + "\n")
            print(s, interface, event or "-", r.get("success"), r.get("end"), "turns", r.get("turns"), "exec", r.get("execution_attempts"), "refused", r.get("refused"), "stale", r.get("stale_attempts"),
                  "subst", r.get("substitutions"), "event", r.get("event_applied"), f"{r.get('wall_s')}s", flush=True)
    finally:
        server.close()


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "registry":
        print(json.dumps(make_registry(a[0], a[1], a[2], kw.get("origin", "unknown")), indent=1))
    elif cmd == "run":
        run(a[0], a[1], a[2], a[3], **kw)
    else:
        sys.exit(__doc__)
