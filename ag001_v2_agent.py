#!/usr/bin/env python3
"""AG001 thin adapter: the Qwen agent on the V2 execution stack, with registered programs as tools (evaluation only).

The Qwen harness (src/robot_agent: AgentLoop, skills, mock and Robosuite backends) and the V2 stack (v2_* scripts: F063,
B2, monitors) are separate implementations. This adapter does not merge them: it reuses the Qwen side's model client
(robot_agent.llm.OllamaLLMClient), tool-call types and tool envelope (robot_agent.agent_tools), and talks to V2 only
through the black-box simulator server (ag001_bbsim.py), exactly as a generated program does.

  uv run python ag001_v2_agent.py register <program.py> <dev_results.jsonl> origin=<text>      add a frozen program to the registry
  uv run python ag001_v2_agent.py run <heldout|dev> <plain|helper> <out_dir> [n=8] [stride=2] [policy=b2] [model=qwen3:8b]

Tools offered to Qwen:
  observe_scene()                              the current observation
  pick_place(object, x?, y?)                   the one robot skill; without x and y the target is the object's goal
  invoke_registered_tool(artifact_id)          (arm `helper`) ask a registered program for its next action in the current scene
  finish(summary)                              end the episode
A registered program only PROPOSES an action; Qwen decides whether to make it, and pick_place is checked and executed by
the server like any other. The program runs frozen, in its own sandbox, with no simulator and no model call."""
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag001_blackbox as B  # noqa: E402
from robot_agent.llm import OllamaLLMClient  # noqa: E402

REGISTRY = B.V2 / "registry"
MAX_TURNS = 30
SYSTEM = """\
You control a robot arm that rearranges objects on a counter by calling tools.
- Each object has a goal position; the task is done when every object is at its goal.
- pick_place moves ONE object, to its goal (give only the object) or to a temporary spot (give x and y).
  A goal occupied by another object must be cleared first by moving that object to a temporary spot.
- A pick_place can be refused or can fail; the result says why and includes the new scene. Decide again from the new scene.
- You have a limited number of moves (moves_left). Call finish only when every object is satisfied; the goal is verified
  independently and finish is rejected with GOAL_NOT_MET if an object is not at its goal."""


def registry():
    f = REGISTRY / "index.json"
    return json.loads(f.read_text()) if f.exists() else {}


def register(program, dev_results, origin):
    code = Path(program).read_text()
    bad = B.static_check(code)
    if bad:
        sys.exit("static check: " + "; ".join(bad))
    rows = [json.loads(x) for x in Path(dev_results).read_text().splitlines()]
    sha = hashlib.sha256(code.encode()).hexdigest()
    aid, idx = "program_" + sha[:12], registry()
    REGISTRY.mkdir(parents=True, exist_ok=True)
    (REGISTRY / f"{aid}.py").write_text(code)
    idx[aid] = {"artifact_id": aid, "content_sha256": sha, "version": 1 + sum(a["capability"] == "rearrangement" for a in idx.values()), "capability": "rearrangement",
                "description": "proposes the next pick_place for a multi-object rearrangement (cycles, swaps, crowding), one decision at a time, from the current observation and the last result",
                "input_schema": "observation dict and last_result (ag001_bbsim.py)", "output_schema": '{"object", "target"} or {"stop": true, "reason"}',
                "applicable": {"skills": ["pick_place"], "observation": "fully observed object poses (Phase A)", "objects": sorted({r["objects"] for r in rows if r.get("valid")})},
                "origin": origin, "validation": {"development_scenarios": len(rows), "development_success": sum(r["success"] for r in rows), "source": str(dev_results)},
                "known_failure_modes": sorted({r["end"] for r in rows if not r["success"]}), "generation_cost_usd": 0.0 if "hand-written" in origin else None,
                "act_latency_s_mean": round(sum(r.get("act_s_total", 0) for r in rows) / max(1, sum(len(r["decisions"]) for r in rows)), 5),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reuse_count": 0, "status": "validated"}
    (REGISTRY / "index.json").write_text(json.dumps(idx, indent=1) + "\n")
    print(json.dumps({k: idx[aid][k] for k in ("artifact_id", "version", "validation", "known_failure_modes", "act_latency_s_mean")}, indent=1))


def tools_for(arm, reg):
    t = [{"name": "observe_scene", "description": "Return the current scene: objects, goals, which objects are satisfied, moves_left.", "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
         {"name": "pick_place", "description": "Pick an object and place it. Without x and y it goes to its goal; with x and y (metres, inside the workspace) to that temporary spot.",
          "input_schema": {"type": "object", "properties": {"object": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}}, "required": ["object"], "additionalProperties": False}},
         {"name": "finish", "description": "End the episode. Success is checked independently.", "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"], "additionalProperties": False}}]
    if arm == "helper":
        listing = "; ".join(f"{a['artifact_id']}: {a['description']} (validated on {a['validation']['development_success']} of {a['validation']['development_scenarios']} development scenes)" for a in reg.values() if a["status"] == "validated")
        t.insert(2, {"name": "invoke_registered_tool", "description": "Ask a validated planning program for the next action in the current scene. It returns a proposed pick_place; make that call yourself. Call it again after every result. Registered: " + listing,
                     "input_schema": {"type": "object", "properties": {"artifact_id": {"type": "string"}}, "required": ["artifact_id"], "additionalProperties": False}})
    return t


def brief(obs):
    return {"objects": {n: {"x": round(o["x"], 3), "y": round(o["y"], 3), "radius": round(o["radius"], 3)} for n, o in obs["objects"].items()},
            "goals": {n: {"x": round(g["x"], 3), "y": round(g["y"], 3)} for n, g in obs["goals"].items()}, "satisfied": obs["satisfied"],
            "workspace": {"x": obs["workspace"]["x"], "y": obs["workspace"]["y"]}, "moves_left": obs["moves_left"], "done": obs["done"]}


def episode(server, llm, arm, reg, scenario):
    obs = server.call("reset", scenario=scenario)
    rec = {"scenario": scenario, "arm": arm, "steps": [], "valid": "error" not in obs}
    if not rec["valid"]:
        return rec
    tools, sessions, last, t0 = tools_for(arm, reg), {}, None, time.time()
    goals = "; ".join(f"{n} to ({g['x']:.3f}, {g['y']:.3f})" for n, g in obs["goals"].items())
    messages = [{"role": "user", "content": f"Task: put every object at its goal: {goals}."}]
    llm_s, end, idle = 0.0, None, False
    try:
        for turn in range(MAX_TURNS):
            t = time.time()
            a = llm.step(SYSTEM, messages, tools)
            dt = time.time() - t
            llm_s += dt
            messages.append({"role": "assistant", "text": a.text, "tool_calls": a.tool_calls})
            if not a.tool_calls:
                if idle:
                    end = "model stopped"
                    break
                idle = True
                messages.append({"role": "user", "content": "No tool was called. Continue by calling a tool; call finish only when done or stuck."})
                continue
            idle = False
            for tc in a.tool_calls:
                tt, args, artifact, cost = time.time(), tc.args if isinstance(tc.args, dict) else {}, None, 0.0
                if tc.name == "observe_scene":
                    obs = server.call("observe")
                    content = {"status": "ok", "result": brief(obs)}
                elif tc.name == "pick_place":
                    target = {"x": args["x"], "y": args["y"]} if "x" in args and "y" in args else "goal"
                    r = server.call("execute_skill", object=args.get("object"), target=target)
                    if "error" in r:
                        content = {"status": "invalid", "error": r["error"]}
                    else:
                        obs, last = r["observation"], {"status": r["status"], "reason": r["reason"], "steps": r["steps"], "action": {"object": args.get("object"), "target": target}}
                        content = {"status": r["status"], "error": r["reason"], "result": brief(obs)}
                elif tc.name == "invoke_registered_tool" and arm == "helper":
                    artifact = args.get("artifact_id")
                    if artifact not in reg:
                        content = {"status": "invalid", "error": f"unknown artifact; registered: {list(reg)}"}
                    else:
                        if artifact not in sessions:                      # frozen program, its own sandbox, no simulator, no model
                            s = B.ProgramSession(sim=None)
                            code = (REGISTRY / f"{artifact}.py").read_text()
                            assert hashlib.sha256(code.encode()).hexdigest() == reg[artifact]["content_sha256"]
                            err = s.load(code) or s.reset(server.call("observe"))
                            sessions[artifact] = (s, err)
                        s, err = sessions[artifact]
                        obs = server.call("observe")
                        action, err = (None, err) if err else s.act(obs, last)
                        if err:
                            content = {"status": "failed", "error": "the program raised: " + err[-200:]}
                        elif action.get("stop"):
                            content = {"status": "ok", "result": {"proposal": "stop", "reason": action.get("reason")}}
                        else:
                            tg = action.get("target")
                            content = {"status": "ok", "result": {"proposed_call": {"tool": "pick_place", "arguments": {"object": action.get("object"), **({} if tg == "goal" else {"x": tg.get("x"), "y": tg.get("y")})}}}}
                elif tc.name == "finish":                                 # goal-gated, as in robot_agent.loop: finish is rejected while a goal is unmet
                    obs = server.call("observe")
                    unmet = sorted(n for n, ok in obs["satisfied"].items() if not ok)
                    if unmet:
                        content = {"status": "rejected", "error": f"GOAL_NOT_MET: not at their goals: {unmet}", "result": brief(obs)}
                    else:
                        end = "finished by the agent"
                        content = {"status": "ok"}
                else:
                    content = {"status": "invalid", "error": f"unknown tool {tc.name}"}
                ms = round((time.time() - tt) * 1000, 1)
                messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": content})
                rec["steps"].append({"task_id": scenario, "agent_observation": brief(obs), "available_tools": [x["name"] for x in tools], "selected_tool": tc.name, "tool_arguments": args,
                                     "tool_result": {"status": content["status"], "error": content.get("error"), **({"proposal": content["result"]} if tc.name == "invoke_registered_tool" and "result" in content else {})}, "artifact_id": artifact, "tool_latency_ms": ms, "llm_latency_s": round(dt, 2),
                                     "api_cost_usd": cost, "reward": 0.0, "done": False})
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
    used = [x["selected_tool"] for x in st]
    rec.update({"success": bool(final["success"]), "end": end or ("success" if final["success"] else "episode over"), "objects": len(final["objects"]), "turns": turn + 1, "llm_latency_s": round(llm_s, 1),
                "wall_s": round(time.time() - t0, 1), "pick_place_calls": used.count("pick_place"), "helper_calls": used.count("invoke_registered_tool"), "observe_calls": used.count("observe_scene"),
                "completed": sum(x["selected_tool"] == "pick_place" and x["tool_result"]["status"] == "completed" for x in st), "refused": sum(x["tool_result"]["status"] == "refused" for x in st),
                "failed_skills": sum(x["tool_result"]["status"] == "failed" for x in st), "monitor_stops": sum(x["tool_result"]["status"] == "stopped" for x in st),
                "followed_proposals": sum(1 for a, b in zip(st, st[1:]) if a["selected_tool"] == "invoke_registered_tool" and b["selected_tool"] == "pick_place"), "moves_left": final["moves_left"]})
    return rec


def run(split, arm, out_dir, n=8, stride=2, policy="b2", model="qwen3:8b"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reg = registry() if arm == "helper" else {}
    res = out / "results.jsonl"
    done = {json.loads(x)["scenario"] for x in res.read_text().splitlines()} if res.exists() else set()
    server = B.SimServer(B.V2 / f"{split}.json", str(out / "server.jsonl"), policy)
    try:
        ids = server.call("scenarios")["scenarios"][::int(stride)][:int(n)]
        for s in ids:
            if s in done:
                continue
            r = episode(server, OllamaLLMClient(model=model), arm, reg, s)
            with open(res, "a") as f:
                f.write(json.dumps(r, default=str) + "\n")
            print(s, arm, r.get("success"), r.get("end"), "turns", r.get("turns"), "moves", r.get("pick_place_calls"), "helper", r.get("helper_calls"), "refused", r.get("refused"), f"{r.get('wall_s')}s", flush=True)
    finally:
        server.close()
    if arm == "helper" and reg:
        idx = registry()
        for a in idx.values():
            a["reuse_count"] = sum(json.loads(x).get("helper_calls", 0) > 0 for x in res.read_text().splitlines())
        (REGISTRY / "index.json").write_text(json.dumps(idx, indent=1) + "\n")


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "register":
        register(a[0], a[1], kw.get("origin", "unknown"))
    elif cmd == "run":
        run(a[0], a[1], a[2], **kw)
    else:
        sys.exit(__doc__)
