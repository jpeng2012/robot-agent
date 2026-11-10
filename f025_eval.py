#!/usr/bin/env python3
"""F025: multi-step dependency planning and dynamic replanning (mock; evaluation only; uncommitted).

  python f025_eval.py freeze   <out>   scenario spec -> matrix.json + sha256 (no model calls)
  python f025_eval.py validate <out>   hand-written tool-call sequences through AgentLoop (no model calls)
  python f025_eval.py run      <out>   Swift 27B, thinking off: one nominal + one disturbed episode (F025_ALLOW=1)

Task: the red cube is inside a closed box; the delivery region is occupied by the blue cube (region capacity is the
existing world.placement_conflict rule, enforced at validation and again on the live scene inside execute). The agent
must open the box, move the blue cube to a free staging spot, and deliver the red cube. Instruction, SYSTEM_PROMPT,
tool schemas, budgets and request settings are the unchanged F021/F024 ones; no planner is exposed to the model.
Disturbance (disturbed episode only): Faults.perturb_while_holding -- at the first execute call during which the red
cube is held and the blue cube is away from the delivery centre, the blue cube is put back at the delivery centre.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f021_eval as f21
from f024_harness import unload_all
from robot_agent.env import Faults, MockTabletopEnv
from robot_agent.goals import InRegion, TaskSpec
from robot_agent.llm import ScriptedLLM, call
from robot_agent.loop import AgentLoop
from robot_agent.world import REGION_HALF

ROOT = h.ROOT
MODEL = "swift15-27b:iq3xxs"
BOX, DELIVERY = (0.10, -0.20), (-0.20, 0.20)
LAYOUT = {"box": ["container", *BOX], "cube_red": ["cube", *BOX], "cube_blue": ["cube", *DELIVERY],
          "delivery": ["target_region", *DELIVERY]}
CONTAINERS = {"box": {"open": False, "contents": ["cube_red"]}}
DISTURBANCE = ["cube_red", "cube_blue", *DELIVERY]
EPISODES = [{"id": "N1", "desc": "nominal: closed box + occupied destination", "disturbance": None},
            {"id": "D1", "desc": "disturbed: blue cube put back into delivery while the red cube is carried",
             "disturbance": DISTURBANCE}]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def task():
    return TaskSpec(name="f025", instruction=f21.INSTRUCTION, layout={k: tuple(v) for k, v in LAYOUT.items()},
                    goal=[InRegion(obj="cube_red", region="delivery", half_x=REGION_HALF, half_y=REGION_HALF)],
                    containers=CONTAINERS)


def env_of(ep):
    return MockTabletopEnv(Faults(perturb_while_holding=tuple(ep["disturbance"])) if ep["disturbance"] else None)


def in_delivery(p):
    return abs(p["x"] - DELIVERY[0]) < REGION_HALF and abs(p["y"] - DELIVERY[1]) < REGION_HALF


def score(ev, env):  # env: anything with .perturbations (the live env, or a stand-in when re-scoring a trace)
    """Dependency-aware scoring from the trace (the model's calls and the delivered states)."""
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    results = [e for e in ev if e["event"] == "tool_result"]
    phys = [(calls[r["call_id"]], r) for r in results if calls[r["call_id"]]["name"] in ("open", "pick", "place")]
    pert = env.perturbations[0]["execute_index"] if env.perturbations else None
    outs = [e for e in ev if e["event"] == "env_outcome"]
    first = phys[0][0] if phys else None
    first_ok = bool(first and ((first["name"] == "open" and first["args"].get("container_id") == "box") or
                               (first["name"] == "pick" and first["args"].get("object_id") == "cube_blue")))
    opened = blue_cleared = False
    order_violations, invalid, induced = [], [], []
    state = None
    for c, r in phys:
        name, a = c["name"], c["args"] if isinstance(c["args"], dict) else {}
        if name == "pick" and a.get("object_id") == "cube_red" and not opened:
            order_violations.append("picked red before the box was open")
        if name == "place" and state and state["gripper"]["holding"] == "cube_red" and in_delivery(a) and not blue_cleared:
            order_violations.append("placed red into delivery while blue was still there")
        if not r["ok"]:
            code = r["error"]["code"]
            ex = next((o for o in outs if o.get("call_id") == c["call_id"]), None)
            if pert is not None and code == "DESTINATION_OCCUPIED" and ex is not None and not induced:
                induced.append({"call": name, "args": a, "code": code})
            else:
                invalid.append({"call": name, "args": a, "code": code, "_id": c["call_id"]})
        state = r["world_state"]
        objs = state["objects"]
        opened = opened or objs["box"].get("open") is True
        blue_cleared = not in_delivery(objs["cube_blue"]["pose"])
    end = [e for e in ev if e["event"] == "episode_end"][-1]
    s = end["state"]
    red = s["objects"]["cube_red"]["pose"]
    success = end["result"]["success"] and s["gripper"]["holding"] is None and in_delivery(red) and abs(red["z"]) <= 0.025
    # recovery = everything after the induced (live-scene, env-level) refusal, not after the model's own earlier errors
    induced_i = next((i for i, (c, r) in enumerate(phys) if not r["ok"] and r["error"]["code"] == "DESTINATION_OCCUPIED"
                      and any(o.get("call_id") == c["call_id"] for o in outs)), None) if induced else None
    after = [(c["name"], c["args"]) for c, r in phys[induced_i + 1:]] if induced_i is not None else []
    after_invalid = [x for x in invalid if induced_i is not None and
                     any(c["call_id"] == x.get("_id") for c, _ in phys[induced_i + 1:])]
    return {"success": success, "termination": end["result"]["reason"], "first_physical_action": first and
            {"call": first["name"], "args": first["args"]}, "first_action_correct": first_ok,
            "dependency_order_violations": order_violations, "dependency_order_ok": not order_violations,
            "invalid_actions": invalid, "induced_failures": induced, "perturbations": env.perturbations,
            "recovery": ({"actions_after_disturbance": after, "invalid_after_disturbance": len(after_invalid),
                          "re_cleared_blue": any(n == "pick" and a.get("object_id") == "cube_blue" for n, a in after),
                          "success": success} if induced else None),
            "physical_calls": len(phys), "trajectory": h.canonical_trajectory(ev)}


HAND = {  # hand-written validation sequences (staging at (0.20, 0.20); put-down at (0.0, 0.0))
    "N1": [[call("observe")], [call("open", container_id="box")], [call("pick", object_id="cube_blue", x=-0.2, y=0.2)],
           [call("place", x=0.2, y=0.2)], [call("pick", object_id="cube_red", x=0.1, y=-0.2)], [call("place", x=-0.2, y=0.2)],
           [call("finish", summary="done")]],
    "D1": [[call("observe")], [call("open", container_id="box")], [call("pick", object_id="cube_blue", x=-0.2, y=0.2)],
           [call("place", x=0.2, y=0.2)], [call("pick", object_id="cube_red", x=0.1, y=-0.2)], [call("place", x=-0.2, y=0.2)],
           [call("place", x=0.0, y=0.0)], [call("pick", object_id="cube_blue", x=-0.2, y=0.2)], [call("place", x=0.2, y=-0.05)],
           [call("pick", object_id="cube_red", x=0.0, y=0.0)], [call("place", x=-0.2, y=0.2)], [call("finish", summary="done")]],
}


def main():
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    if mode == "freeze":
        out.mkdir(parents=True, exist_ok=False)
        b = json.dumps({"layout": LAYOUT, "containers": CONTAINERS, "instruction": f21.INSTRUCTION, "episodes": EPISODES,
                        "model": MODEL, "budgets": h.BUDGETS, "request": {"temperature": 0.0, "reasoning_effort": "none"},
                        "hand_written": {k: [[(c.name, c.args) for c in t] for t in v] for k, v in HAND.items()}},
                       indent=1, sort_keys=True, default=str).encode()
        (out / "matrix.json").write_bytes(b)
        (out / "matrix.sha256").write_text(sha(b) + "\n")
        os.chmod(out / "matrix.json", 0o444)
        print(sha(b))
        return
    raw = (out / "matrix.json").read_bytes()
    assert sha(raw) == (out / "matrix.sha256").read_text().strip(), "matrix changed"
    if mode == "validate":
        res = {}
        for ep in EPISODES:
            env = env_of(ep)
            loop = AgentLoop(env, ScriptedLLM(HAND[ep["id"]]), trace_dir=out / "validate" / ep["id"], **h.BUDGETS)
            r = loop.run(task(), seed=0)
            res[ep["id"]] = {"loop_success": r.success, **score(loop.tracer.events, env)}
            # negative checks: the obvious wrong orders are refused by the environment's own preconditions
        for name, seq in {"pick_red_first": [[call("observe")], [call("pick", object_id="cube_red", x=0.1, y=-0.2)]],
                          "deliver_without_clearing": [[call("observe")], [call("open", container_id="box")],
                                                       [call("pick", object_id="cube_red", x=0.1, y=-0.2)],
                                                       [call("place", x=-0.2, y=0.2)]]}.items():
            env = MockTabletopEnv()
            loop = AgentLoop(env, ScriptedLLM(seq), trace_dir=out / "validate" / name, max_turns=len(seq) + 1)
            loop.run(task(), seed=0)
            res[name] = [e["error"]["code"] for e in loop.tracer.events if e["event"] == "tool_result" and not e["ok"]]
        (out / "validate.json").write_text(json.dumps(res, indent=1, default=str))
        for k, v in res.items():
            print(k, {x: v[x] for x in ("success", "first_action_correct", "dependency_order_ok", "invalid_actions",
                                         "induced_failures", "perturbations", "physical_calls")} if isinstance(v, dict) else v)
        return
    if mode == "rescore":  # recompute scores from saved traces (no model calls); original results.json untouched
        d = json.loads((out / "results.json").read_text())
        for row in d["rows"]:
            ev = [json.loads(l) for l in open(row["trace"])]
            stand_in = type("E", (), {"perturbations": row["perturbations"]})()
            row.update(score(ev, stand_in))
        d["rescored"] = "recovery slice now starts at the induced env-level refusal (was: first DESTINATION_OCCUPIED)"
        (out / "results_rescored.json").write_text(json.dumps(d, indent=1, default=str))
        for row in d["rows"]:
            print(row["episode"], json.dumps({k: row[k] for k in ("success", "first_action_correct", "dependency_order_violations",
                                                                  "invalid_actions", "induced_failures", "recovery", "physical_calls")}, default=str))
        return
    if mode == "run":
        if os.environ.get("F025_ALLOW") != "1":
            sys.exit("set F025_ALLOW=1")
        if (out / "results.json").exists():
            sys.exit("results.json exists (stop after two episodes)")
        h.MODEL = MODEL
        unload_all()
        since = time.strftime("%Y-%m-%d %H:%M:%S")
        start = {"corpus": h.corpus_snapshot(), "prov": h.provenance("f025:start")}
        start["prov"]["modelfile"] = h.sh("ollama", "show", MODEL, "--modelfile")
        rows = []
        for ep in EPISODES:
            d = out / "run" / ep["id"]
            client = h.PCallOllama(d)
            env = env_of(ep)
            loop = AgentLoop(env, client, trace_dir=d, **h.BUDGETS)
            t0, r, error = time.time(), None, None
            try:
                r = loop.run(task(), seed=0)
            except Exception as e:  # environment/harness error, not a model error
                error = repr(e)
            wall = time.time() - t0
            (d / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in client.rows))
            ev = loop.tracer.events
            row = {"episode": ep["id"], "desc": ep["desc"], "error": error,
                   "error_class": "environment_or_harness" if error else
                   ("model_timeout" if any(e["event"] == "llm_error" and "timed out" in e["error"].lower() for e in ev) else
                    "model_generation" if r.reason in ("llm_error", "llm_stopped") else None),
                   "llm_calls": len(client.rows), "tool_calls": r.tool_calls if r else None,
                   "prompt_tokens": sum(x["prompt_tokens"] or 0 for x in client.rows),
                   "completion_tokens": sum(x["completion_tokens"] or 0 for x in client.rows),
                   "reasoning_chars": sum(len(x.get("reasoning") or "") for x in client.rows),
                   "model_latency_s": round(sum(x["request_s"] for x in client.rows), 2), "episode_wall_s": round(wall, 2),
                   "isolation_violations": h.check_pcall_rows(client.rows) + ([client.isolation_failure] if client.isolation_failure else []),
                   "trace": str(r.trace_path) if r else None, **(score(ev, env) if r else {})}
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("episode", "success", "termination", "first_physical_action",
                                                       "first_action_correct", "dependency_order_violations", "invalid_actions",
                                                       "induced_failures", "recovery", "llm_calls", "model_latency_s",
                                                       "episode_wall_s", "reasoning_chars", "error_class")}, default=str), flush=True)
            if row["isolation_violations"] or error:
                break
        unload_all()
        end = {"corpus": h.corpus_snapshot(), "prov": h.provenance("f025:end")}
        journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
        (out / "ollama_journal_window.log").write_text(journal)
        jc = h.journal_counts(journal)
        checks = {"journal_chat_requests_match": jc["chat"] == sum(r["llm_calls"] for r in rows), "journal_truncations": jc["truncated"],
                  "journal_no_foreign_requests": jc["foreign"] == 0, "model_digest_unchanged":
                  start["prov"].get("model_digest") == end["prov"].get("model_digest"),
                  "thinking_off_verified": all(r["reasoning_chars"] == 0 for r in rows)}
        (out / "results.json").write_text(json.dumps({"checks": checks, "rows": rows, "provenance": {"start": start["prov"], "end": end["prov"]}},
                                                     indent=1, default=str))
        print(json.dumps(checks))


if __name__ == "__main__":
    main()
