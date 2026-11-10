#!/usr/bin/env python3
"""F033 phase 2: Swift verified planning on Robosuite F015 CLEAR, one registered episode (evaluation only; uncommitted).

  F033_ALLOW=1 python f033_swift.py run traces/f033_swift_v1

Protocol (fixed before inference; the manifest is written before the first model call):
1. Robosuite two_cube reset (seed 0) gives backend_info and the actual initial observation; AgentLoop.run then resets
   again with the same seed and observes (checked identical).
2. Swift (swift15-27b:iq3xxs-ctx16k, 16K context verified by a load-only check; temperature 0; thinking off; P-call
   isolation; finish_reason length aborts) writes a JSON plan from that observation. The planning message is the
   F029 message (F028 plan format) with the validated Robosuite action contracts (f033_eval.contracts) inserted
   after the tool list, exactly as F030 inserted the mock contracts.
3. plan_check with bounds = backend reach and clearance = place_clearance + PLACE_TOL (0.11); first failure fed back
   (F028 feedback); at most 2 revisions. No verified plan -> stop, nothing executed.
4. Only a verified plan is executed by PlanFollower (PHYSICAL_TOLERANCES) through the unchanged AgentLoop/Robosuite.
5. Unexpected failure or divergence -> stop following, observe, one replanning cycle from that state (same budget).
   A failed place motion that leaves a cube held (worker grasp context cleared) -> stop, no recovery attempt.
No hand-written solution, order or staging hint is given to the model.
"""
import json
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f029_eval as f29
import f030_eval as f30  # F29_PLANNING_MESSAGE: the original F029 message (no mock contracts)
import f031_ctx16k as c16
import f033_eval as f33
from f024_harness import unload_all
from f032_eval import guarded_chat, load_only_context_check
from robot_agent import plan_check as pc
from robot_agent.executor import MOCK_TOLERANCES, PHYSICAL_TOLERANCES
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop
from robot_agent.skills import PLACE_TOL, tool_schemas
from robot_agent.world import WorldState

ROOT = h.ROOT
sha = h.sha
TASK = f33.TASK
MODEL = c16.MODEL
MAX_REVISIONS, MAX_REPLANS = 2, 1
MOTION_FAILURE_CODES = ("POSTCONDITION_FAILED", "GRASP_SLIP")
SRC = f33.SRC + ["f029_eval.py", "f030_eval.py", "f031_ctx16k.py", "f032_eval.py", "f033_eval.py"]


def planning_message(state, reason, contracts):
    base = f30.F29_PLANNING_MESSAGE(TASK, state, reason)
    tools = "\n".join(f"- {t['name']}: {t['description']}" for t in tool_schemas(TASK))
    anchor = f"Available actions:\n{tools}\n\n"
    assert base.count(anchor) == 1 and f30.CONTRACTS not in base
    msg = base.replace(anchor, f"{anchor}{contracts}\n\n")
    assert msg.replace(f"{contracts}\n\n", "", 1) == base
    return msg


class RobosuiteSource:
    """f029_eval.SwiftSource with the F033 physical checker (bounds, clearance) and the grasp-state stop."""

    def __init__(self, ep_dir, chat, bounds, clearance, contracts, frozen_initial_sha):
        self.ep_dir, self.chat, self.bounds, self.clearance, self.contracts = ep_dir, chat, bounds, clearance, contracts
        self.frozen_initial_sha, self.cycles, self.verified, self.stop = frozen_initial_sha, [], [], None

    def __call__(self, state, reason):
        if reason is not None and reason.get("trigger") == "EXECUTION_FAILURE" and reason["operation"]["op"] == "place" \
                and reason.get("code") in MOTION_FAILURE_CODES and state.gripper.holding is not None:
            self.stop = {"why": "INCONSISTENT_GRASP_STATE", "reason": reason, "state": state.model_dump(mode="json")}
            return None  # no model call, no recovery
        cyc = {"cycle": len(self.cycles), "reason": reason, "from_step": state.step, "attempts": [], "verified": False,
               "state": state.model_dump(mode="json")}
        self.cycles.append(cyc)
        user = planning_message(state, reason, self.contracts)
        cyc["planning_user"], cyc["planning_user_sha256"] = user, sha(user.encode())
        if reason is None:
            assert cyc["planning_user_sha256"] == self.frozen_initial_sha, "initial planning message differs from the frozen one"
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        client = self.chat(self.ep_dir / f"cycle{cyc['cycle']}")
        for k in range(1 + MAX_REVISIONS):
            content, meta = client(messages)
            ops, perr = pc.parse_plan(content)
            chk = pc.check_plan(ops, TASK, state, bounds=self.bounds, clearance=self.clearance) if perr is None else None
            att = {"attempt": k, "content": content, "parse": perr or {"status": "ok"}, **meta,
                   "valid": bool(chk and chk["valid"]), "physical_actions": chk and chk["physical_actions"],
                   "failure": chk and chk["failure"] and {x: chk["failure"][x] for x in
                                                          ("failed_step", "operation", "code", "detail", "reasons", "blockers")}}
            cyc["attempts"].append(att)
            if chk is not None and chk["valid"]:
                cyc["verified"] = True
                self.verified.append(chk)
                return {"ops": [o.model_dump() for o in ops], "check": chk}
            if k == MAX_REVISIONS:
                return None
            fb = pc.feedback(chk, perr)
            att["feedback"] = fb
            messages += [{"role": "assistant", "content": content}, {"role": "user", "content": fb}]


def main():
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    if mode != "run" or os.environ.get("F033_ALLOW") != "1" or not os.environ.get("ROBOT_AGENT_ROBOSUITE_PYTHON"):
        sys.exit("run requires F033_ALLOW=1 and ROBOT_AGENT_ROBOSUITE_PYTHON")
    if out.exists():
        sys.exit(f"{out} exists (exactly one registered episode)")
    out.mkdir(parents=True)
    from robot_agent.robosuite_env import RobosuiteEnv
    cv = f33.validate_contracts()
    ident = c16.identity()
    assert ident["only_difference"] and ident["same_template"] and ident["same_model_info"], ident
    hashes = {p: sha((ROOT / p).read_bytes()) for p in SRC}
    srv, pre_journal = load_only_context_check()  # no inference
    assert srv["all_cmd_ctx"] == [c16.NUM_CTX] and srv["all_n_ctx"] == [c16.NUM_CTX], srv
    (out / "preload_journal.log").write_text(pre_journal)
    h.MODEL = MODEL
    rows, t_all = [], time.time()
    with RobosuiteEnv(scene="two_cube") as env:
        s_reset = env.reset(TASK, seed=0)
        info = env.backend_info
        bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
        assert bounds == f33.worker_constants()["REACH"] and info["place_clearance"] == f33.worker_constants()["PLACE_CLEARANCE"]
        contracts = f33.contracts(bounds, info["place_clearance"])
        initial_msg = planning_message(s_reset, None, contracts)
        man = {"task": TASK.model_dump(mode="json"), "seed": 0, "model": MODEL, "model_identity": ident,
               "preload_context_check": srv, "request": f29.REQUEST, "system_prompt_sha256": sha(SYSTEM_PROMPT.encode()),
               "contracts": contracts, "contracts_sha256": sha(contracts.encode()), "contract_validation": cv,
               "initial_planning_message": initial_msg, "initial_planning_message_sha256": sha(initial_msg.encode()),
               "bounds": bounds, "clearance": clearance, "tolerances": PHYSICAL_TOLERANCES.__dict__,
               "max_revisions": MAX_REVISIONS, "max_replans": MAX_REPLANS, "agentloop_budgets": h.BUDGETS,
               "min_physical": f33.MIN_PHYSICAL, "backend_info": info, "source_sha256": hashes,
               "script_sha256": sha(Path(__file__).read_bytes())}
        (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))  # frozen before any model call
        os.chmod(out / "manifest.json", 0o444)
        unload_all()
        since = time.strftime("%Y-%m-%d %H:%M:%S")
        start = h.provenance("f033swift:start")
        src = RobosuiteSource(out / "episode", guarded_chat(rows), bounds, clearance, contracts, man["initial_planning_message_sha256"])
        follower = pc.PlanFollower(source=src, max_replans=MAX_REPLANS, tolerances=PHYSICAL_TOLERANCES)
        loop = AgentLoop(env, follower, trace_dir=out / "episode", **h.BUDGETS)
        t0, r, err = time.time(), None, None
        try:
            r = loop.run(TASK, seed=0)
        except Exception as e:
            err = repr(e)
        ep_wall = time.time() - t0
        final = env.observe().model_dump(mode="json")
    unload_all()
    end = h.provenance("f033swift:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc, srv_run = h.journal_counts(journal), c16.server_starts(journal)
    ev = loop.tracer.events
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    outcomes = {e["call_id"]: e for e in ev if e["event"] == "env_outcome"}
    steps = []
    for e in ev:
        if e["event"] != "tool_result":
            continue
        c = calls[e["call_id"]]
        o = outcomes.get(e["call_id"])
        row = {"call": c["name"], "args": c["args"], "ok": e["ok"], "error": e["error"],
               "plan_no": follower._issued_plan.get(e["call_id"]), "step": follower.issued.get(e["call_id"]),
               "skill_outcome": o and {"ok": o["outcome"]["ok"], "failure": o["outcome"]["failure"],
                                       **{x: o["outcome"]["info"].get(x) for x in ("termination", "control_steps", "grasped",
                                          "transit_converged", "uninvolved_displacement", "in_region")}},
               "actual": e["world_state"]}
        pn, k = row["plan_no"], row["step"]
        if pn and k is not None and src.verified[pn - 1]["predicted_states"][k] is not None:
            p = src.verified[pn - 1]["predicted_states"][k]
            a = WorldState.model_validate(e["world_state"])
            row |= {"predicted": p, "diffs": f33.cube_diffs(p, e["world_state"]),
                    "mismatch_physical": pc.mismatch(p, a, PHYSICAL_TOLERANCES), "mismatch_mock": pc.mismatch(p, a, MOCK_TOLERANCES)}
        steps.append(row)
    phys = [s for s in steps if s["call"] in ("pick", "place")]
    atts = [a for cy in src.cycles for a in cy["attempts"]]
    summary = {"success": bool(r and r.success), "termination": r and r.reason, "error": err,
               "initial_plan_valid": bool(atts and atts[0]["valid"]),
               "revisions_per_cycle": [len(cy["attempts"]) - 1 for cy in src.cycles],
               "verified_per_cycle": [cy["verified"] for cy in src.cycles], "replans": follower.replans,
               "final_verified_plan": src.verified[-1]["plan_length"] if src.verified else None,
               "verified_physical_actions": [v["physical_actions"] for v in src.verified],
               "physical_actions": len(phys), "min_physical": f33.MIN_PHYSICAL,
               "model_caused_physical_rejections": [{"call": s["call"], "args": s["args"], "code": s["error"]["code"]}
                                                    for s in phys if not s["ok"]],
               "replanning_events": [x for x in follower.log if x["event"] in ("unexpected", "plan")],
               "follower_stopped": follower.stopped, "source_stop": src.stop,
               "goal_check": [{"passed": g["passed"], "unmet": g["unmet"]} for g in ev if g["event"] == "goal_check"],
               "divergence_physical": [(s["plan_no"], s["step"], s["mismatch_physical"]) for s in steps if s.get("mismatch_physical")],
               "divergence_under_mock_tolerances": [(s["plan_no"], s["step"], s["mismatch_mock"]) for s in steps if s.get("mismatch_mock")],
               "llm_calls": len(atts), "prompt_tokens": sum(a["prompt_tokens"] or 0 for a in atts),
               "completion_tokens": sum(a["completion_tokens"] or 0 for a in atts),
               "inference_latency_s": round(sum(a["request_s"] for a in atts), 2),
               "episode_wall_s": round(ep_wall, 2), "total_wall_s": round(time.time() - t_all, 2)}
    checks = {"journal_chat_requests_match": jc["chat"] == len(rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0,
              "thinking_off_verified": all(a["reasoning_chars"] == 0 for a in atts),
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest") == ident["derived_digest"],
              "isolation_violations": h.check_pcall_rows(rows),
              "every_model_start_ctx_16384": srv_run["all_n_ctx"] in ([], [c16.NUM_CTX]) and all(
                  c == c16.NUM_CTX for c in srv_run["all_cmd_ctx"]),
              "server_starts": srv_run["llama_server_starts"], "no_length_finish": all(a["finish_reason"] != "length" for a in atts),
              "max_context_used": max(((a["prompt_tokens"] or 0) + (a["completion_tokens"] or 0) for a in atts), default=None),
              "no_tool_calls_returned": all(not a["tool_calls"] for a in atts),
              "initial_state_equals_reset": bool(src.cycles) and src.cycles[0]["state"] == s_reset.model_dump(mode="json"),
              "source_unchanged": {p: sha((ROOT / p).read_bytes()) for p in SRC} == hashes}
    (out / "calls.jsonl").write_text("".join(json.dumps(x, default=str) + "\n" for x in rows))
    (out / "results.json").write_text(json.dumps({"summary": summary, "checks": checks, "cycles": src.cycles, "steps": steps,
                                                  "final_state": final, "provenance": {"start": start, "end": end}},
                                                 indent=1, default=str))
    for cy in src.cycles:
        for a in cy["attempts"]:
            print(f"cycle {cy['cycle']} attempt {a['attempt']} valid={a['valid']} tokens={a['prompt_tokens']}/{a['completion_tokens']} "
                  f"{a['request_s']}s\n  {a['content']}")
            if a["failure"]:
                print("  ->", json.dumps({k: a["failure"][k] for k in ("failed_step", "code", "detail", "reasons", "blockers")}))
    for s in steps:
        print(s["plan_no"], s["step"], s["call"], json.dumps(s["args"]), "ok" if s["ok"] else s["error"], json.dumps(s.get("diffs")),
              "phys:", s.get("mismatch_physical"), json.dumps(s["skill_outcome"] and {k: s["skill_outcome"][k] for k in
                                                                                         ("termination", "control_steps")}))
    print(json.dumps({k: v for k, v in summary.items() if k != "replanning_events"}, default=str))
    print(json.dumps(checks, default=str))


if __name__ == "__main__":
    main()
