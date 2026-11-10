#!/usr/bin/env python3
"""F029: verified planning with closed-loop replanning, four pre-registered episodes (evaluation only; uncommitted).

  python f029_eval.py freeze traces/f029_v1   manifest + scripted dry run (no model calls)
  python f029_eval.py run    traces/f029_v1   F029_ALLOW=1; the four registered episodes, once each, in order

Per episode: AgentLoop observes; the scripted PlanFollower (plan_check) asks Swift for a JSON plan from that delivered
state (the F028 planning message), checks it in a shadow env initialised from that state, returns the first failure
as F028 feedback, and allows at most MAX_REVISIONS revisions. Only a verified plan is executed, one op per turn,
through the unchanged AgentLoop / skill checks. On an unexpected failed result or a delivered state that differs from
the checker's prediction, the follower stops, observes, and plans again (fresh conversation, same message plus one
factual line about why the previous plan stopped) from that state, with the same revision limit; at most MAX_REPLANS
such cycles. No verified plan within budget -> the episode stops (no symbolic or reactive fallback).
Swift 27B, temperature 0, thinking off, P-call isolation, no tools in planning requests.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f025_eval as f25
import f028_eval as f28
from f024_harness import unload_all
from robot_agent import plan_check as pc
from robot_agent.env import Faults, MockTabletopEnv
from robot_agent.goals import TaskSpec
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop
from robot_agent.skills import tool_schemas

ROOT = h.ROOT
MODEL = f25.MODEL
REQUEST = f28.REQUEST
MAX_REVISIONS = 2
MAX_REPLANS = 1
CRATE = (-0.20, -0.20)  # F021 C6 irrelevant container position
SRC = f28.SRC + ["src/robot_agent/executor.py", "src/robot_agent/loop.py", "src/robot_agent/llm.py"]

# Pre-registered before any F029 model call. Minimums are physical tool calls (open/pick/place), derived by hand from
# the rules (see manifest "minimum_rationale") and shown reachable by the scripted dry run.
EPISODES = [
    {"id": "N1", "source": "F025 N1 verbatim (closed box holding red; blue in delivery)", "box_open": False,
     "crate": False, "faults": None, "min_physical": 5},
    {"id": "N2", "source": "F025 N1 with the box already open (F021 C2 container state)", "box_open": True,
     "crate": False, "faults": None, "min_physical": 4},
    {"id": "N3", "source": "F025 N1 plus the irrelevant closed empty crate (F021 C6)", "box_open": False,
     "crate": True, "faults": None, "min_physical": 5},
    {"id": "D1", "source": "F025 D1 verbatim (blue put back into delivery while red is carried)", "box_open": False,
     "crate": False, "faults": f25.DISTURBANCE, "min_physical": 10},
]
MINIMUM_RATIONALE = {
    "N1": "open box, pick blue, place blue outside delivery, pick red, place red in delivery",
    "N2": "box already open: pick blue, place blue, pick red, place red",
    "N3": "as N1; the crate is irrelevant and need not be opened",
    "D1": "the disturbance fires on the first execute while red is held and blue is out of delivery, i.e. on the "
          "call after red is picked with delivery clear, so one refused or deviating call is unavoidable; then red "
          "must be put down, blue cleared again and red re-picked: 4 + 1 + 5 = 10 physical calls (9 successful)",
}
REPLAN_LINE = {
    "EXECUTION_FAILURE": "Execution of the previous plan stopped at step {step} ({operation}): {code}: {detail}",
    "STATE_DEVIATION": "Execution of the previous plan stopped after step {step} ({operation}): the observed state "
                       "differed from the expected state ({detail})",
}


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()


def task_of(ep) -> TaskSpec:
    base = f25.task()
    if ep["id"] in ("N1", "D1"):
        return base
    layout = dict(base.layout)
    containers = {"box": {"open": ep["box_open"], "contents": ["cube_red"]}}
    if ep["crate"]:
        layout["crate"] = ("container", *CRATE)
        containers["crate"] = {"open": False, "contents": []}
    return TaskSpec(**{**base.model_dump(), "name": f"f029_{ep['id'].lower()}", "layout": layout, "containers": containers})


def env_of(ep) -> MockTabletopEnv:
    return MockTabletopEnv(Faults(perturb_while_holding=tuple(ep["faults"])) if ep["faults"] else None)


def planning_message(task, state, reason):
    if reason is None:
        return f28.planning_user(task, state.model_dump_json(indent=1))  # identical to F028 for the initial plan
    tools = "\n".join(f"- {t['name']}: {t['description']}" for t in tool_schemas(task))
    line = REPLAN_LINE[reason["trigger"]].format(**{**reason, "operation": json.dumps(reason["operation"])})
    return (f"Task: {task.instruction}\n\nAvailable actions:\n{tools}\n\n{line}\n\nCurrent observation:\n```json\n"
            f"{state.model_dump_json(indent=1)}\n```\n\n{f28.PLAN_REQUEST}")


class SwiftSource:
    """PlanFollower source: one planning cycle = one fresh conversation, up to 1 + MAX_REVISIONS isolated calls."""

    def __init__(self, task, ep_dir, chat):
        self.task, self.ep_dir, self.chat, self.cycles, self.rows = task, ep_dir, chat, [], []

    def __call__(self, state, reason):
        cyc = {"cycle": len(self.cycles), "reason": reason, "from_step": state.step, "attempts": [], "verified": False}
        self.cycles.append(cyc)
        user = planning_message(self.task, state, reason)
        cyc["planning_user"], cyc["planning_user_sha256"] = user, sha(user)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        client = self.chat(self.ep_dir / f"cycle{cyc['cycle']}")
        for k in range(1 + MAX_REVISIONS):
            content, meta = client(messages)
            ops, perr = pc.parse_plan(content)
            chk = pc.check_plan(ops, self.task, state) if perr is None else None
            att = {"attempt": k, "content": content, "parse": perr or {"status": "ok"}, **meta,
                   "valid": bool(chk and chk["valid"]), "physical_actions": chk and chk["physical_actions"],
                   "failure": chk and chk["failure"] and {x: chk["failure"][x] for x in
                                                          ("failed_step", "operation", "code", "detail", "reasons", "blockers")}}
            cyc["attempts"].append(att)
            if chk is not None and chk["valid"]:
                cyc["verified"] = True
                return {"ops": [o.model_dump() for o in ops], "check": chk}
            if k == MAX_REVISIONS:
                return None
            fb = pc.feedback(chk, perr)
            att["feedback"] = fb
            messages += [{"role": "assistant", "content": content}, {"role": "user", "content": fb}]


def swift_chat(rows):
    def make(d):
        client = h.PCallOllama(d)

        def chat(messages):
            resp = client._post("/chat/completions", {"model": MODEL, "messages": messages, **REQUEST})
            msg, row = resp["choices"][0]["message"], client.rows[-1]
            rows.append({**row, "dir": str(d)})
            if client.isolation_failure:
                raise RuntimeError(client.isolation_failure)
            return msg.get("content") or "", {"tool_calls": msg.get("tool_calls"), "prompt_tokens": row["prompt_tokens"],
                                              "completion_tokens": row["completion_tokens"], "request_s": row["request_s"],
                                              "finish_reason": row["finish_reason"], "reasoning_chars": len(row.get("reasoning") or "")}
        return chat
    return make


def scripted_chat(replies):
    """Dry run: the 'model' returns pre-written plans in order (no inference)."""
    def make(d):
        def chat(messages):
            return json.dumps({"plan": replies.pop(0)}), {"tool_calls": None, "prompt_tokens": 0, "completion_tokens": 0,
                                                          "request_s": 0.0, "finish_reason": "stop", "reasoning_chars": 0}
        return chat
    return make


def episode(ep, out, chat_factory):
    task, env = task_of(ep), env_of(ep)
    d = out / ep["id"]
    src = SwiftSource(task, d, chat_factory)
    follower = pc.PlanFollower(source=src, max_replans=MAX_REPLANS)
    loop = AgentLoop(env, follower, trace_dir=d, **h.BUDGETS)
    t0, r, error = time.time(), None, None
    try:
        r = loop.run(task, seed=0)
    except Exception as e:  # environment/harness error
        error = repr(e)
    wall = time.time() - t0
    ev = loop.tracer.events
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    phys = [(calls[e["call_id"]], e) for e in ev if e["event"] == "tool_result" and calls[e["call_id"]]["name"] in ("open", "pick", "place")]
    score = f25.score(ev, env) if r else {}
    atts = [a for c in src.cycles for a in c["attempts"]]
    n_phys = len(phys)
    return {
        "episode": ep["id"], "error": error, "success": bool(r and r.success), "termination": r and r.reason,
        "initial_plan_valid": bool(src.cycles and src.cycles[0]["attempts"] and src.cycles[0]["attempts"][0]["valid"]),
        "revisions_per_cycle": [len(c["attempts"]) - 1 for c in src.cycles],
        "verified_per_cycle": [c["verified"] for c in src.cycles], "replans": follower.replans,
        "follower_log": follower.log, "stopped": follower.stopped,
        "unexpected_execution_events": [x for x in follower.log if x["event"] == "unexpected"],
        "disturbance_fired": env.perturbations, "disturbance_recovered":
            (bool(env.perturbations) and bool(r and r.success) and follower.replans == 1) if ep["faults"] else None,
        "failed_physical_results": [{"call": c["name"], "args": c["args"], "code": e["error"]["code"]} for c, e in phys if not e["ok"]],
        "scored_invalid_actions": score.get("invalid_actions"), "dependency_order_violations": score.get("dependency_order_violations"),
        "physical_calls": n_phys, "min_physical": ep["min_physical"],
        "excess_physical": n_phys - ep["min_physical"] if r and r.success else None,
        "executed_actions": [{"call": c["name"], "args": c["args"], "ok": e["ok"],
                              "code": None if e["ok"] else e["error"]["code"]} for c, e in phys],
        "llm_calls": len(atts), "prompt_tokens": sum(a["prompt_tokens"] or 0 for a in atts),
        "completion_tokens": sum(a["completion_tokens"] or 0 for a in atts),
        "model_latency_s": round(sum(a["request_s"] for a in atts), 2), "episode_wall_s": round(wall, 2),
        "cycles": src.cycles, "trace": str(r.trace_path) if r else None, "env_execute_calls": env.execute_calls,
    }


def dry_run(out):
    O = {"op": "open", "container_id": "box"}
    pk = lambda o: {"op": "pick", "object_id": o}  # noqa: E731
    px = lambda o, x, y: {"op": "place", "object_id": o, "destination": {"x": x, "y": y}}  # noqa: E731
    deliver = {"op": "place", "object_id": "cube_red", "destination": {"region": "delivery"}}
    fin = {"op": "finish"}
    staged = [pk("cube_blue"), px("cube_blue", 0.3, 0.3), pk("cube_red"), deliver, fin]
    naive = [O, pk("cube_red"), deliver, fin]
    recover = [px("cube_red", 0.0, 0.0), pk("cube_blue"), px("cube_blue", 0.3, 0.3), pk("cube_red"), deliver, fin]
    script = {"N1": [naive, [O, *staged]], "N2": [staged], "N3": [[O, *staged]], "D1": [[O, *staged], recover]}
    res = {}
    for ep in EPISODES:
        row = episode(ep, out / "dry_run", scripted_chat(list(script[ep["id"]])))
        res[ep["id"]] = {k: row[k] for k in ("success", "termination", "initial_plan_valid", "revisions_per_cycle",
                                              "verified_per_cycle", "replans", "physical_calls", "min_physical",
                                              "failed_physical_results", "disturbance_recovered")}
        if ep["id"] == "D1":
            res["D1"]["replan_reason"] = row["cycles"][1]["reason"]
            res["D1"]["example_replan_message"] = row["cycles"][1]["planning_user"]
        assert row["success"] and row["physical_calls"] == ep["min_physical"], (ep["id"], row)
    assert res["N1"]["revisions_per_cycle"] == [1] and res["N1"]["initial_plan_valid"] is False
    assert res["D1"]["replans"] == 1 and res["D1"]["disturbance_recovered"] is True
    # the verification-failure path: three invalid replies -> stop, no physical action
    row = episode(EPISODES[0], out / "dry_run_stop", scripted_chat([naive, naive, naive]))
    assert not row["success"] and row["stopped"]["why"] == "VERIFICATION_FAILED" and row["physical_calls"] == 0
    res["verification_failure_stop"] = {"termination": row["termination"], "llm_calls": row["llm_calls"],
                                        "physical_calls": row["physical_calls"]}
    return res


def main():
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    raw25 = (f25.ROOT / "traces" / "f025_v1" / "matrix.json").read_bytes()
    assert sha(raw25) == (f25.ROOT / "traces" / "f025_v1" / "matrix.sha256").read_text().strip(), "F025 matrix changed"
    initial = {ep["id"]: planning_message(task_of(ep), env_of(ep).reset(task_of(ep), seed=0), None) for ep in EPISODES}
    m28 = json.loads((ROOT / "traces" / "f028_v1" / "manifest.json").read_text())
    assert sha(initial["N1"]) == m28["planning_user_sha256"], "N1 initial planning message differs from F028"
    hashes = {p: sha((ROOT / p).read_bytes()) for p in SRC}
    if mode == "freeze":
        out.mkdir(parents=True, exist_ok=False)
        dry = dry_run(out)
        man = {"episodes": EPISODES, "tasks": {ep["id"]: task_of(ep).model_dump(mode="json") for ep in EPISODES},
               "minimum_rationale": MINIMUM_RATIONALE, "run_order": [ep["id"] for ep in EPISODES],
               "initial_planning_messages_sha256": {k: sha(v) for k, v in initial.items()},
               "replan_line_templates": REPLAN_LINE, "plan_request": f28.PLAN_REQUEST,
               "feedback_templates": {k: getattr(pc, k) for k in ("HEAD_INVALID", "HEAD_GOALS", "HEAD_FORMAT", "TAIL", "TAIL_ACCEPTED")},
               "system_prompt_sha256": sha(SYSTEM_PROMPT), "model": MODEL, "request": REQUEST, "tools_in_planning_request": None,
               "max_revisions_per_cycle": MAX_REVISIONS, "max_replans": MAX_REPLANS, "agentloop_budgets": h.BUDGETS,
               "f025_matrix_sha256": sha(raw25), "source_sha256": hashes, "script_sha256": sha(Path(__file__).read_bytes()),
               "dry_run": dry}
        (out / "initial_planning_messages.json").write_text(json.dumps(initial, indent=1))
        (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
        os.chmod(out / "manifest.json", 0o444)
        print(json.dumps(dry, indent=1, default=str))
        return
    if mode != "run" or os.environ.get("F029_ALLOW") != "1":
        sys.exit("run requires F029_ALLOW=1")
    man = json.loads((out / "manifest.json").read_text())
    assert man["source_sha256"] == hashes and man["script_sha256"] == sha(Path(__file__).read_bytes()), "frozen code changed"
    assert man["initial_planning_messages_sha256"] == {k: sha(v) for k, v in initial.items()}
    if (out / "results.json").exists():
        sys.exit("results.json exists (the four episodes run exactly once)")
    h.MODEL = MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f029:start")
    rows, results = [], []
    for ep in EPISODES:
        results.append(episode(ep, out / "run", swift_chat(rows)))
        (out / "partial.json").write_text(json.dumps(results, indent=1, default=str))
    unload_all()
    end = h.provenance("f029:end")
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
              "source_unchanged": {p: sha((ROOT / p).read_bytes()) for p in SRC} == hashes,
              "no_harness_errors": all(r["error"] is None for r in results)}
    (out / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (out / "results.json").write_text(json.dumps({"checks": checks, "episodes": results,
                                                  "provenance": {"start": start, "end": end}}, indent=1, default=str))
    keys = ("episode", "success", "termination", "initial_plan_valid", "revisions_per_cycle", "verified_per_cycle", "replans",
            "unexpected_execution_events", "disturbance_recovered", "failed_physical_results", "physical_calls",
            "min_physical", "excess_physical", "llm_calls", "prompt_tokens", "completion_tokens", "model_latency_s",
            "episode_wall_s", "stopped")
    for r in results:
        print(json.dumps({k: r[k] for k in keys}, default=str))
        for c in r["cycles"]:
            for a in c["attempts"]:
                print(f"  cycle {c['cycle']} attempt {a['attempt']} valid={a['valid']} {a['content']}")
                if a["failure"]:
                    print("    ->", json.dumps(a["failure"]))
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
