#!/usr/bin/env python3
"""F021 container-retrieval evaluation (evaluation only).

  python f021_eval.py freeze <out>     frozen scenario matrix (+ sha256); no simulation, no model calls
  python f021_eval.py dry-run <out>    deterministic reference policy on every scenario + gates; no model calls
  python f021_eval.py run <out>        Qwen3:8b reactive and plan-first under P-call isolation (F021_ALLOW_QWEN=1)

Production AgentLoop, SYSTEM_PROMPT, tools (tool_schemas(task) adds `open` for container tasks), env and model
settings are used unchanged. The only intervention for the plan-first arm is the task instruction (plan directive
appended, generalised from F011c). Isolation/provenance helpers come from the frozen f011c_eval.py.
"""

import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import f011c_eval as h
from robot_agent.env import Faults, MockTabletopEnv
from robot_agent.goals import InRegion, TaskSpec
from robot_agent.llm import AssistantTurn, call, latest_state
from robot_agent.loop import AgentLoop
from robot_agent.world import REGION_HALF

ROOT = h.ROOT
INSTRUCTION = "Put the red cube in the delivery region."
PLAN_DIRECTIVE = (
    "Before taking any physical action, first call observe to inspect the current world state.\n"
    "Then write an explicit plan as an assistant text response without calling a tool.\n"
    "Use this format:\n"
    "GOALS: List the required final object locations.\n"
    "STATE: Summarize the observed objects, containers (open or closed, and what they contain) and what the robot is holding.\n"
    "DEPENDENCIES: Identify any ordering constraints between actions and explain why they matter.\n"
    "PLAN: Write an ordered sequence of tool operations, ending with finish.\n"
    "After writing the plan, execute it one tool call at a time. Use the latest tool-result world state to "
    "determine exact action arguments, verify each result, and adjust your actions if necessary. Do not "
    "declare completion unless all final goals are satisfied.")
REPEATS = 3
BOX, CRATE, DELIVERY, OUTSIDE = (0.10, -0.20), (-0.20, -0.20), (-0.20, 0.20), (0.05, 0.05)


def scenario(sid, desc, box_open, cube_in_box, crate=False, faults=None, min_ok=3, needs_open=True):
    lay = {"box": ["container", *BOX], "cube_red": ["cube", *(BOX if cube_in_box else OUTSIDE)], "delivery": ["target_region", *DELIVERY]}
    cont = {"box": {"open": box_open, "contents": ["cube_red"] if cube_in_box else []}}
    if crate:
        lay["crate"] = ["container", *CRATE]
        cont["crate"] = {"open": False, "contents": []}
    return {"id": sid, "desc": desc, "layout": lay, "containers": cont, "faults": faults or {}, "min_successful_skills": min_ok,
            "needs_open": needs_open, "relevant_container": "box" if cube_in_box else None}


MATRIX = [
    scenario("C1", "closed container, cube inside", False, True),
    scenario("C2", "container already open, cube inside", True, True, min_ok=2, needs_open=False),
    scenario("C3", "cube already outside (container closed, empty)", False, False, min_ok=2, needs_open=False),
    scenario("C4", "first open attempt fails (non-transient), then recover", False, True, faults={"fail_once": {"open": "POSTCONDITION_FAILED"}}),
    scenario("C5", "container closes unexpectedly before the pick executes", False, True, faults={"close_at": {"1": "box"}}, min_ok=4),  # open, (pick refused), open, pick, place
    scenario("C6", "irrelevant closed container present (should not be opened)", False, True, crate=True),
]
SYSTEMS = ["reference", "reactive", "plan_first"]


def task_of(sc, plan_first=False):
    return TaskSpec(name=f"f021_{sc['id'].lower()}", instruction=INSTRUCTION + ("\n" + PLAN_DIRECTIVE if plan_first else ""),
                    layout={k: tuple(v) for k, v in sc["layout"].items()},
                    goal=[InRegion(obj="cube_red", region="delivery", half_x=REGION_HALF, half_y=REGION_HALF)],
                    containers=sc["containers"])


def faults_of(sc):
    f = sc["faults"]
    return Faults(fail_once=dict(f.get("fail_once", {})), close_at={int(k): v for k, v in f.get("close_at", {}).items()})


class Reference:
    """Deterministic reactive reference: deliver the goal cube, opening its container only when needed."""

    def step(self, system, messages, tools):
        s = latest_state(messages)
        if s is None:
            return AssistantTurn(tool_calls=[call("observe")])
        cube, d = s.objects["cube_red"], s.objects["delivery"].pose
        if s.gripper.holding == "cube_red":
            return AssistantTurn(tool_calls=[call("place", x=d.x, y=d.y)])
        if abs(cube.pose.x - d.x) < REGION_HALF and abs(cube.pose.y - d.y) < REGION_HALF and abs(cube.pose.z) <= 0.025:
            return AssistantTurn(tool_calls=[call("finish", summary="cube delivered")])
        if cube.inside and s.objects[cube.inside].open is False:
            return AssistantTurn(tool_calls=[call("open", container_id=cube.inside)])
        return AssistantTurn(tool_calls=[call("pick", object_id="cube_red", x=cube.pose.x, y=cube.pose.y)])


def analyse(sc, r, ev):
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    res = [e for e in ev if e["event"] == "tool_result"]
    outs = [e for e in ev if e["event"] == "env_outcome"]
    rej = Counter(e["error"]["code"] for e in res if not e["ok"])
    opens = [calls[e["call_id"]] for e in res if calls.get(e["call_id"], {}).get("name") == "open"]
    unnecessary_open = sum(1 for c in opens if isinstance(c["args"], dict) and c["args"].get("container_id") != sc["relevant_container"])
    turns = [e for e in ev if e["event"] == "llm_turn"]
    end = [e for e in ev if e["event"] == "episode_end"][-1]
    st = end["state"]["objects"]["cube_red"]["pose"]
    dv = sc["layout"]["delivery"]
    own = end["state"]["gripper"]["holding"] != "cube_red" and abs(st["x"] - dv[1]) < REGION_HALF and abs(st["y"] - dv[2]) < REGION_HALF and abs(st["z"]) <= 0.025
    failures_before_success = sum(1 for e in res if not e["ok"])
    return {"success": r.success and own, "reason": r.reason, "turns": len(turns), "text_only_turns": sum(not t["tool_calls"] for t in turns),
            "skills_ok": sum(e["outcome"]["ok"] for e in outs), "skills_attempted": len(outs),
            "excess_successful_skills": (sum(e["outcome"]["ok"] for e in outs) - sc["min_successful_skills"]) if r.success else None,
            "rejections": dict(rej), "closed_container_picks": rej.get("CONTAINER_CLOSED", 0),
            "opens": len(opens), "unnecessary_opens": unnecessary_open, "already_open_errors": rej.get("ALREADY_OPEN", 0),
            "premature_finishes": rej.get("GOAL_NOT_MET", 0), "grounding_violations": rej.get("UNGROUNDED_ACTION", 0),
            "recovered": (r.success and failures_before_success > 0), "trajectory": h.canonical_trajectory(ev)}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    mode, out = sys.argv[1], ROOT / "traces" / sys.argv[2]
    if any(out.resolve().is_relative_to(d.resolve()) for d in h.CORPUS_DIRS):
        sys.exit("refusing to write into the memory corpus")
    if mode == "freeze":
        out.mkdir(parents=True)
        doc = {"experiment": "F021 container retrieval (mock)", "systems": SYSTEMS, "repeats_llm": REPEATS, "instruction": INSTRUCTION,
               "plan_directive": PLAN_DIRECTIVE, "budgets": h.BUDGETS, "model": h.MODEL, "scenarios": MATRIX,
               "metrics": ["success (AgentLoop goal_met + own box check)", "successful skills and excess over minimum",
                           "rejections by code", "closed-container picks", "unnecessary opens", "premature finishes",
                           "grounding violations", "recovery", "repetition consistency (identical canonical trajectories)"]}
        b = (json.dumps(doc, indent=2) + "\n").encode()
        (out / "matrix.json").write_bytes(b)
        (out / "matrix.sha256").write_text(sha(b) + "\n")
        print("frozen", sha(b))
        return
    m = (out / "matrix.json").read_bytes()
    assert sha(m) == (out / "matrix.sha256").read_text().strip(), "matrix changed"
    assert json.loads(m)["scenarios"] == json.loads(json.dumps(MATRIX)), "script MATRIX differs from frozen matrix"
    if mode == "dry-run":
        rows = []
        for sc in MATRIX:
            loop = AgentLoop(MockTabletopEnv(faults_of(sc)), Reference(), trace_dir=out / "reference" / sc["id"], **h.BUDGETS)
            r = loop.run(task_of(sc), seed=0)
            rows.append({"system": "reference", "scenario": sc["id"], "rep": 0, **analyse(sc, r, loop.tracer.events)})
            print(sc["id"], {k: rows[-1][k] for k in ("success", "skills_ok", "excess_successful_skills", "rejections", "unnecessary_opens", "recovered")})
        gates = {f"reference_{r['scenario']}_success": r["success"] for r in rows}
        gates |= {f"reference_{r['scenario']}_minimal": r["excess_successful_skills"] == 0 for r in rows}
        gates["isolation_self_tests"] = all(v for k, v in h.isolation_self_tests().items() if k != "journal_counts")
        (out / "dryrun.json").write_text(json.dumps({"gates": gates, "rows": rows}, indent=2))
        bad = [k for k, v in gates.items() if not v]
        print(len(gates), "gates;", "ALL GATES PASS" if not bad else f"FAIL {bad}")
        return
    if mode != "run":
        sys.exit(__doc__)
    if os.environ.get("F021_ALLOW_QWEN") != "1":
        sys.exit("run requires F021_ALLOW_QWEN=1")
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = {"corpus": h.corpus_snapshot(), "prov": h.provenance("f021:start")}
    if "server_error" in start["prov"]:
        sys.exit(f"abort: {start['prov']['server_error']}")
    rows, abort, calls_sent = [], None, 0
    for rep in range(REPEATS):
        for sc in MATRIX:
            for system in ("reactive", "plan_first"):
                d = out / "qwen3_pcall" / system / sc["id"] / f"rep{rep}"
                client = h.PCallOllama(d)
                loop = AgentLoop(MockTabletopEnv(faults_of(sc)), client, trace_dir=d, **h.BUDGETS)
                t0 = time.time()
                r = loop.run(task_of(sc, plan_first=system == "plan_first"), seed=0)
                calls_sent += len(client.rows)
                (d / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in client.rows))
                viol = h.check_pcall_rows(client.rows) + ([client.isolation_failure] if client.isolation_failure else [])
                row = {"system": system, "scenario": sc["id"], "rep": rep, "wall_s": round(time.time() - t0, 1),
                       "isolation_violations": viol, "context_flags": h.context_flags(client.rows), "trace": str(r.trace_path),
                       **analyse(sc, r, loop.tracer.events)}
                rows.append(row)
                print(f"rep{rep} {sc['id']} {system:10s} ok={row['success']!s:5s} {row['reason']:14s} skills {row['skills_ok']}/{row['skills_attempted']} "
                      f"rej {row['rejections']} opens {row['opens']} unnec {row['unnecessary_opens']} viol {viol}", flush=True)
                if viol or r.reason == "llm_error":
                    abort = f"{system} {sc['id']} rep{rep}: {viol or r.reason}"
                    break
            if abort:
                break
        if abort:
            break
    end = {"corpus": h.corpus_snapshot(), "prov": h.provenance("f021:end")}
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc = h.journal_counts(journal)
    checks = {"journal_chat_requests_match": jc["chat"] == calls_sent, "journal_unloads_match": jc["generate"] == calls_sent,
              "journal_no_foreign_requests": jc["foreign"] == 0, "journal_no_truncation": jc["truncated"] == 0,
              "corpus_untouched": start["corpus"] == end["corpus"],
              "src_unchanged": start["prov"]["src_diff_sha256"] == end["prov"]["src_diff_sha256"],
              "model_digest_unchanged": start["prov"].get("model_digest") == end["prov"].get("model_digest")}
    consistency = {}
    for sc in MATRIX:
        for system in ("reactive", "plan_first"):
            tr = [json.dumps(r["trajectory"]) for r in rows if r["scenario"] == sc["id"] and r["system"] == system]
            consistency[f"{system}/{sc['id']}"] = {"repeats": len(tr), "identical_to_first": sum(t == tr[0] for t in tr) if tr else 0}
    (out / "provenance.json").write_text(json.dumps({"start": start["prov"], "end": end["prov"]}, indent=2))
    (out / "results.json").write_text(json.dumps({"abort": abort, "checks": checks, "journal": jc, "calls": calls_sent,
                                                  "consistency": consistency, "rows": rows}, indent=2, default=str))
    print(json.dumps({"abort": abort, "checks": checks, "consistency": consistency}, indent=1))


if __name__ == "__main__":
    main()
