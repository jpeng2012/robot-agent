#!/usr/bin/env python3
"""F039 phase 2: the eight frozen RoboCasa Swift episodes, O vs G (evaluation only; uncommitted).

  F039P2_ALLOW=1 python f039_run.py traces/f039_phase2_v1

Frozen protocol: traces/f039_phase1_v2b/inputs.json (sha256 FROZEN_SHA), produced by f039_scene_graph.py, which is
imported unchanged (its sha256 must equal the one recorded in the inputs). Nothing model-visible is generated here:
each episode rebuilds its planning message from the live reset state only to confirm it equals the frozen message
(sha256), then sends the frozen text. Per episode (one per condition/variant, run order as frozen):
  reset -> observe -> one fresh Swift conversation [system, frozen message] -> at most 1 + 2 attempts:
    strict parse (plan_check.parse_plan) -> checker on the PROJECTED state (planning bounds, clearance 0.11; the only
    feedback source; production plan_check.feedback unchanged) -> if accepted, authoritative checker on the
    FULL-PRECISION state (same bounds); execute only if both accept; projected-accept / full-reject ends the episode.
  -> PlanFollower (max_replans 0, PHYSICAL_TOLERANCES) executes; every action passes AgentLoop validation, the worker's
     safety checks and verify; any unexpected result ends the episode with no model call.
  -> outcome(): privileged final cube-to-slot check, never shown to the model. A feasible wrong-direction plan is
     executed and scored as a failure.
Pre-registered metrics (beyond f039_scene_graph.score_first / score_ops):
  goal_correct          all four final destinations in the required slots (score_ops.assignment_correct)
  dependency_correct    the plan is accepted by the checker (no capacity / clearance / reach / finish violation)
  staging_used          at least one temporary (non-slot) place
  failure_category      success | format (no parseable plan within the budget) | planning_infeasible (parseable but
                        rejected within the budget) | wrong_goal (executed, privileged outcome not met, plan assignment
                        wrong) | physical (rejection, verification failure or deviation during execution) |
                        projection_disagreement | infrastructure
"""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f031_ctx16k as c16
import f039_scene_graph as g
from f024_harness import unload_all
from f032_eval import guarded_chat, load_only_context_check
from f038_phase3_projection import project
from robot_agent import plan_check as pc
from robot_agent.executor import PHYSICAL_TOLERANCES
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop
from robot_agent.world import WorldState

ROOT = h.ROOT
sha = h.sha
FROZEN_DIR = ROOT / "traces" / "f039_phase1_v2b"
FROZEN_SHA = "56a6cdc1d1dd41e674f916bec2b0a499628dc210997da596ae7abc4655f22bbc"
MODEL = c16.MODEL
MAX_REVISIONS = 2
PRESERVED = {"traces/f039_phase1_v1/preflight.json": "ff9b3f964b1b46c9", "traces/f039_phase1_v2/preflight.json": "d310311c26c97b4a",
             "traces/f039_phase1_v2b/preflight.json": "1611e163ef17ce95"}
SRC = g.SRC + ["f039_scene_graph.py", "f032_eval.py", "f031_ctx16k.py"]


def load_frozen():
    raw = (FROZEN_DIR / "inputs.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FROZEN_SHA == (FROZEN_DIR / "inputs.sha256").read_text().strip(), "frozen inputs changed"
    fz = json.loads(raw)
    assert all(sha(m.encode()) == fz["messages_sha256"][k] for k, m in fz["messages"].items()), "frozen message hash mismatch"
    assert fz["script_sha256"] == sha((ROOT / "f039_scene_graph.py").read_bytes()), "f039_scene_graph.py changed since freeze"
    assert fz["source_sha256"] == {p: sha((ROOT / p).read_bytes()) for p in g.SRC}, "sources changed since freeze"
    return raw, fz


class Source:
    """PlanFollower source: one Swift planning cycle on the frozen message."""

    def __init__(self, cond, v, fz, chat, ep_dir):
        self.cond, self.v, self.fz, self.chat, self.ep_dir = cond, v, fz, chat, ep_dir
        self.key = f"{cond}/{v}"
        self.attempts, self.captured, self.verified, self.disagreement, self.calls = [], None, False, None, 0
        self.bounds, self.clearance = tuple(fz["planning_bounds"]), fz["clearance"]

    def __call__(self, state: WorldState, reason):
        assert reason is None and self.captured is None, "one planning cycle only (no execution-triggered replans)"
        ps = project(state)
        live = g.planning_message(ps, self.cond, self.fz["contracts"], self.fz["instructions"][g.VARIANTS[self.v][1]])
        frozen = self.fz["messages"][self.key]
        self.captured = {"state_raw": state.model_dump(mode="json"), "state_projected": ps.model_dump(mode="json"),
                         "live_message_sha256": sha(live.encode()), "frozen_message_sha256": self.fz["messages_sha256"][self.key]}
        assert live == frozen, f"{self.key}: live reset state does not reproduce the frozen planning input"
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": frozen}]
        assert sha(SYSTEM_PROMPT.encode()) == self.fz["system_prompt_sha256"]
        client = self.chat(self.ep_dir / "cycle1")
        for k in range(1 + MAX_REVISIONS):
            _, fz = load_frozen()  # recheck before every model call
            assert messages[1]["content"] == fz["messages"][self.key]
            content, meta = client(messages)
            self.calls += 1
            ops, perr = pc.parse_plan(content)
            cp = pc.check_plan(ops, g.CHECK_TASK, ps, bounds=self.bounds, clearance=self.clearance) if perr is None else None
            cr = pc.check_plan(ops, g.CHECK_TASK, state, bounds=self.bounds, clearance=self.clearance) if cp and cp["valid"] else None
            sc = g.score_ops(ops, self.v, ps, self.bounds, self.clearance) if perr is None else None
            att = {"attempt": k, "content": content, "parse": perr or {"status": "ok"}, **meta,
                   "valid_projected": bool(cp and cp["valid"]), "valid_authoritative": cr and cr["valid"], "scored": sc,
                   "goal_correct": sc and sc["assignment_correct"], "dependency_correct": bool(cp and cp["valid"]),
                   "staging_used": bool(sc and sc["temporary_places"] >= 1),
                   "failure": cp and cp["failure"] and {x: cp["failure"][x] for x in ("failed_step", "operation", "code", "detail")},
                   "request_messages_sha256": sha(json.dumps(messages, sort_keys=True).encode())}
            self.attempts.append(att)
            if cp is not None and cp["valid"]:
                if cr["valid"]:
                    self.verified = True
                    self.executed = {"ops": [o.model_dump() for o in ops], "predicted": cr["predicted_states"]}
                    return {"ops": [o.model_dump() for o in ops], "check": cr}
                self.disagreement = {"attempt": k, "authoritative_failure": cr["failure"] and cr["failure"]["code"]}
                return None
            if k == MAX_REVISIONS:
                return None
            fb = pc.feedback(cp, perr)
            att["feedback"] = fb
            messages += [{"role": "assistant", "content": content}, {"role": "user", "content": fb}]


def episode(cond, v, d: Path, fz, chat):
    t = g.task_of(v)
    t0 = time.time()
    src = Source(cond, v, fz, chat, d)
    with g.F039Env() as env:
        env.reset(t, seed=0)
        info = env.backend_info
        assert info["reach"] == g.EXPECTED_REACH and info["place_clearance"] == 0.09, "worker reach / clearance changed"
        fol = pc.PlanFollower(source=src, max_replans=0, tolerances=PHYSICAL_TOLERANCES)
        loop = AgentLoop(env, fol, trace_dir=d, **h.BUDGETS)
        r, err = None, None
        try:
            r = loop.run(t, seed=0)
        except Exception as e:
            err = repr(e)
        final = env.observe()
    ev = loop.tracer.events
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    res = [e for e in ev if e["event"] == "tool_result" and calls[e["call_id"]]["name"] in ("pick", "place")]
    phys = [{"call": calls[e["call_id"]]["name"], "args": calls[e["call_id"]]["args"], "ok": e["ok"],
             "code": None if e["ok"] else e["error"]["code"], "detail": None if e["ok"] else e["error"]["detail"],
             "verify_ok": next((x["ok"] for x in ev if x["event"] == "verify" and x["call_id"] == e["call_id"]), None),
             "state": e["world_state"]} for e in res]
    pred = getattr(src, "executed", {}).get("predicted") or []
    dev = []
    for i, p in enumerate(phys):
        if i < len(pred) and pred[i] is not None:
            e_ = WorldState.model_validate(pred[i])
            s_ = WorldState.model_validate(p["state"])
            dev.append(max(abs(getattr(e_.objects[k].pose, c) - getattr(s_.objects[k].pose, c)) for k in e_.objects for c in "xy"))
    out = g.outcome(v, final)
    first = src.attempts[0]["content"] if src.attempts else None
    ps = src.captured and WorldState.model_validate(src.captured["state_projected"])
    fr = first is not None and g.score_first(first, v, ps, tuple(fz["planning_bounds"]), fz["clearance"])
    last = src.attempts[-1] if src.attempts else None
    physical_fail = any(not p["ok"] or p["verify_ok"] is False for p in phys) or (src.verified and fol.stopped is not None)
    if err:
        cat = "infrastructure"
    elif src.disagreement:
        cat = "projection_disagreement"
    elif not src.verified:
        cat = "format" if last and last["parse"]["status"] != "ok" else "planning_infeasible"
    elif physical_fail:
        cat = "physical"
    elif out["met"]:
        cat = "success"
    else:
        cat = "wrong_goal"
    return {"condition": cond, "variant": v, "error": err, "termination": r and r.reason, "loop_success_goal_empty": bool(r and r.success),
            "captured": src.captured, "attempts": src.attempts, "verified": src.verified, "disagreement": src.disagreement,
            "revisions": max(len(src.attempts) - 1, 0), "first_response": fr,
            "final_plan_goal_correct": src.verified and last["goal_correct"], "executed_plan": getattr(src, "executed", {}).get("ops"),
            "follower_stopped": fol.stopped, "follower_log": fol.log,
            "physical": [{k: x for k, x in p.items() if k != "state"} for p in phys], "physical_attempts": len(phys),
            "physical_rejections": sum(not p["ok"] for p in phys), "verify_failures": sum(p["verify_ok"] is False for p in phys),
            "predicted_vs_observed_max_m": max(dev) if dev else None, "predicted_vs_observed_per_action_m": dev,
            "validation_errors": [e["failure"] for e in ev if e["event"] == "validation_error"],
            "outcome_privileged": out, "failure_category": cat, "final_state": final.model_dump(mode="json"),
            "backend_info_versions": info.get("versions"), "wall_s": round(time.time() - t0, 2), "trace": str(r.trace_path) if r else None}


def run(out: Path):
    raw, fz = load_frozen()
    pres = {p: sha((ROOT / p).read_bytes()).startswith(v) for p, v in PRESERVED.items()}
    assert all(pres.values()), pres
    pf = json.loads((FROZEN_DIR / "preflight.json").read_bytes())
    assert all(pf["gates"].values()) and sha((FROZEN_DIR / "preflight.json").read_bytes()) == fz["preflight_sha256"]
    if out.exists():
        sys.exit(f"{out} exists (each registered episode runs once)")
    out.mkdir(parents=True)
    src_hashes = {p: sha((ROOT / p).read_bytes()) for p in SRC}
    (out / "run_manifest.json").write_text(json.dumps({"frozen_inputs": str(FROZEN_DIR / "inputs.json"), "frozen_sha256": FROZEN_SHA,
                                                       "run_order": fz["run_order"], "model": MODEL, "request": fz["request"],
                                                       "max_revisions": MAX_REVISIONS, "preserved_records": pres,
                                                       "source_sha256": src_hashes, "script_sha256": sha(Path(__file__).read_bytes())}, indent=1))
    ident = c16.identity()
    assert ident["only_difference"] and ident["same_template"] and ident["same_model_info"], ident
    srv, pre_journal = load_only_context_check()
    assert srv["all_cmd_ctx"] == [c16.NUM_CTX] and srv["all_n_ctx"] == [c16.NUM_CTX], srv
    (out / "preload_journal.log").write_text(pre_journal)
    h.MODEL = MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f039p2:start")
    results, all_rows, abort = [], [], None
    for cond, v in fz["run_order"]:
        rows = []
        x = episode(cond, v, out / "run" / cond / v, fz, guarded_chat(rows))
        all_rows += rows
        fbs = [a.get("feedback") or "" for a in x["attempts"]]
        x["leaks"] = [f"feedback: {t!r}" for f in fbs for t in g.TOKENS if t in f] + [f"feedback: {m}" for f in fbs for m in g.mapping_disclosed(f)]
        x["llm"] = {"calls": len(rows), "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rows),
                    "completion_tokens": sum(r["completion_tokens"] or 0 for r in rows), "latency_s": round(sum(r["request_s"] for r in rows), 2),
                    "finish_reasons": [r["finish_reason"] for r in rows], "reasoning_chars": sum(len(r.get("reasoning") or "") for r in rows)}
        results.append(x)
        (out / "partial.json").write_text(json.dumps(results, indent=1, default=str))
        fr = x["first_response"] or {}
        s1 = fr.get("scored") or (fr.get("extraction_diagnostic") or {}).get("scored") or {}
        print(cond, v, json.dumps({"err": x["error"], "cat": x["failure_category"], "strict": fr.get("strict_parse"),
                                   "first_goal": s1 and s1["assignment_correct"], "first_n_correct": s1 and s1["n_correct"],
                                   "first_feasible": s1 and s1["feasible"], "first_fail": s1 and s1["failure"] and s1["failure"]["code"],
                                   "first_staging": s1 and s1["temporary_places"], "revisions": x["revisions"],
                                   "final_goal": x["final_plan_goal_correct"], "outcome": x["outcome_privileged"]["met"],
                                   "phys": x["physical_attempts"], "rej": x["physical_rejections"], "llm": x["llm"]}, default=str), flush=True)
        if x["error"] and ("frozen" in x["error"] or "reproduce" in x["error"]):
            abort = f"{cond}/{v}: changed experimental input ({x['error']})"
        elif x["error"] or "length" in x["llm"]["finish_reasons"]:
            abort = f"{cond}/{v}: infrastructure ({x['error']})"
        elif x["leaks"]:
            abort = f"{cond}/{v}: information leak {x['leaks']}"
        if abort:
            print("ABORT:", abort)
            break
    unload_all()
    end = h.provenance("f039p2:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc, srv_run = h.journal_counts(journal), c16.server_starts(journal)
    checks = {"journal_chat_requests_match": jc["chat"] == len(all_rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0,
              "thinking_off_verified": all(len(r.get("reasoning") or "") == 0 for r in all_rows),
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest") == ident["derived_digest"],
              "isolation_violations": h.check_pcall_rows(all_rows),
              "every_model_start_ctx_16384": all(v_ == c16.NUM_CTX for v_ in srv_run["all_cmd_ctx"]) and set(srv_run["all_n_ctx"]) <= {c16.NUM_CTX},
              "server_starts": srv_run["llama_server_starts"], "no_length_finish": all(r["finish_reason"] != "length" for r in all_rows),
              "max_context": max(((r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0) for r in all_rows), default=0),
              "no_tool_calls_returned": all(not a["tool_calls"] for x in results for a in x["attempts"]),
              "no_projection_disagreements": all(x["disagreement"] is None for x in results),
              "frozen_inputs_unchanged": hashlib.sha256((FROZEN_DIR / "inputs.json").read_bytes()).hexdigest() == FROZEN_SHA,
              "source_unchanged": {p: sha((ROOT / p).read_bytes()) for p in SRC} == src_hashes,
              "episodes_run": len(results), "abort": abort}
    (out / "calls.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in all_rows))
    (out / "results.json").write_text(json.dumps({"checks": checks, "episodes": results, "frozen_sha256": FROZEN_SHA,
                                                  "provenance": {"start": start, "end": end}}, indent=1, default=str))
    print(json.dumps(checks, default=str))


if __name__ == "__main__":
    if os.environ.get("F039P2_ALLOW") != "1" or len(sys.argv) != 2:
        sys.exit("F039P2_ALLOW=1 python f039_run.py <out>")
    run(ROOT / "traces" / Path(sys.argv[1]).name)
