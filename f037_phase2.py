#!/usr/bin/env python3
"""F037 phase 2: Swift spatial-memory comparison on the two-history restore task (evaluation only; uncommitted).

  python f037_phase2.py selftest                          offline checks (no sim, no model)
  python f037_phase2.py freeze traces/f037_phase2_v1      scripted prefix in both histories, six frozen inputs (no model)
  F037_ALLOW=1 python f037_phase2.py run traces/f037_phase2_v1   the six registered Swift episodes, once each

Reuses F037 phase 1 unchanged (imported; its script hash and source hashes are checked against the phase 1 manifest):
histories H1/H2, instruction, task name, RestoreEnv disturbance, AgentView (sanitized goal feedback, memory updates
from agent-visible tool results only), SceneMemory, goal-free checker copy, states_equal, leak_scan.

Episode protocol (identical for every condition/history pair):
 1. Robosuite two_cube, seed 0, the phase 1 task of that history. AgentLoop + PlanFollower (PHYSICAL_TOLERANCES,
    max_replans=1) behind AgentView.
 2. Cycle 0 (scripted, no model, identical in H1/H2): PREFIX = pick blue, put it back at its start, finish; checked on
    the goal-free task. The disturbance fires on the pick (red -> C); the follower detects STATE_DEVIATION, observes.
 3. Continuation point (common): blue held, red at C. Cycle 1 = one fresh Swift conversation with the condition's
    planning message (frozen in `freeze`, sha-checked before the call): at most 1 + 2 checker-guided attempts.
    The checker is the goal-free task copy with backend reach and clearance 0.11: it establishes action feasibility
    only, NOT goal satisfaction; its feedback therefore never mentions the goal binding.
 4. Only a verified plan is executed. Any further unexpected result (including finish rejected with GOAL_NOT_MET)
    exhausts the replan budget and ends the episode with no model call: repeated finish attempts cannot be used to
    discover the goal, and the model receives no goal feedback at all.
 5. Outcome: AgentLoop's privileged goal_check plus an independent check_goal on the final simulator state.
Conditions differ only in one block of the planning message:
  A current-only:       no history block.
  B raw-history:        the original agent-visible observation (step 0), verbatim JSON.
  C structured-memory:  the phase 1 SceneMemory dump (first_seen / last_seen per cube) at the continuation point.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f028_eval as f28
import f031_ctx16k as c16
import f033_eval as f33
import f037_phase1 as p1
from f024_harness import unload_all
from f032_eval import guarded_chat, load_only_context_check
from robot_agent import plan_check as pc
from robot_agent.executor import PHYSICAL_TOLERANCES
from robot_agent.goals import check_goal
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop
from robot_agent.skills import PLACE_TOL, tool_schemas
from robot_agent.world import REGION_HALF, WorldState

ROOT = h.ROOT
sha = h.sha
MODEL = c16.MODEL
P1_DIR = ROOT / "traces" / "f037_phase1_v1"
P1_SCRIPT_SHA = "bdebfcfb8a8ad871973d30e5a2fd251f821126741d3daca6436e4df554dbe0fe"
CONTRACTS_SHA_PREFIX = "9270f9b5"
MAX_REVISIONS, MAX_REPLANS = 2, 1
CONDITIONS = ("A", "B", "C")
HIST = ("H1", "H2")
RUN_ORDER = [(c, hid) for c in CONDITIONS for hid in HIST]
SRC = p1.SRC + ["f037_phase1.py", "f028_eval.py", "f032_eval.py", "f033_eval.py"]
PREFIX = [{"op": "pick", "object_id": "cube_blue"},
          {"op": "place", "object_id": "cube_blue", "destination": {"x": p1.B[0], "y": p1.B[1]}}, {"op": "finish"}]
INTERRUPT_LINE = "Execution was interrupted because the scene changed unexpectedly. Plan from the current observation."
HEAD_B = "Earlier observation (recorded at step 0, before any action was executed):"
HEAD_C = ("Scene memory (object-centric record built from earlier observations: for each cube, the first and the "
          "last time it was seen, with pose, region, whether it was held, step and time):")


def planning_message(state: WorldState, condition: str, initial: WorldState | None, memory: dict | None, contracts: str) -> str:
    """The F029 replan layout (task, tools, contracts, situation line, current observation, F028 plan request) with
    the sanitized interruption line and one condition-specific history block placed before the current observation."""
    tools = "\n".join(f"- {t['name']}: {t['description']}" for t in tool_schemas(p1.task_of("H1")))
    block = ""
    if condition == "B":
        block = f"{HEAD_B}\n```json\n{initial.model_dump_json(indent=1)}\n```\n\n"
    elif condition == "C":
        block = f"{HEAD_C}\n```json\n{json.dumps(memory, indent=1)}\n```\n\n"
    return (f"Task: {p1.INSTRUCTION}\n\nAvailable actions:\n{tools}\n\n{contracts}\n\n{INTERRUPT_LINE}\n\n{block}"
            f"Current observation:\n```json\n{state.model_dump_json(indent=1)}\n```\n\n{f28.PLAN_REQUEST}")


def history_block(msg: str) -> str:
    a, b = msg.index(INTERRUPT_LINE) + len(INTERRUPT_LINE) + 2, msg.index("Current observation:\n")
    return msg[a:b]


def summarize(state: WorldState) -> dict:
    """What SceneMemory records for each cube from one agent-visible state (used to check B and C carry the same facts)."""
    m = p1.SceneMemory()
    m.update(state)
    return {k: v["first_seen"] for k, v in m.dump().items()}


def dest_region(op: dict, state: WorldState) -> str | None:
    d = op.get("destination") or {}
    if "region" in d:
        return d["region"]
    if "x" in d and "y" in d:
        for rid, r in sorted(state.objects.items()):
            if r.kind == "target_region" and abs(d["x"] - r.pose.x) < REGION_HALF and abs(d["y"] - r.pose.y) < REGION_HALF:
                return rid
        return "outside"
    return None


def destinations(content: str, state: WorldState) -> dict:
    """Final placement destination per cube in a generated plan (descriptive; validity comes only from check_plan)."""
    ops, perr = pc.parse_plan(content)
    if perr is not None:
        return {"parse": "error"}
    last = {}
    for o in ops:
        o = o.model_dump()
        if o["op"] == "place":
            last[o["object_id"]] = dest_region(o, state)
    return {"cube_red": last.get("cube_red"), "cube_blue": last.get("cube_blue"),
            "sequence": [(o.op, getattr(o, "object_id", None)) for o in ops]}


class Phase2Source:
    """PlanFollower source. Cycle 0: the scripted PREFIX. Cycle 1: the condition's planning message to Swift (or, in
    freeze mode, recorded and no call). Reads only agent-visible inputs: the delivered state, AgentView's memory and
    the first observation it delivered."""

    def __init__(self, condition, hid, view, contracts, bounds, clearance, chat=None, ep_dir=None, frozen_sha=None):
        self.condition, self.hid, self.view, self.contracts = condition, hid, view, contracts
        self.bounds, self.clearance, self.chat, self.ep_dir, self.frozen_sha = bounds, clearance, chat, ep_dir, frozen_sha
        self.task = p1.goal_free(p1.task_of(hid))
        self.cycles, self.verified, self.captured = [], [], None

    def _check(self, ops, state):
        return pc.check_plan(ops, self.task, state, bounds=self.bounds, clearance=self.clearance)

    def __call__(self, state: WorldState, reason):
        if reason is None:
            chk = self._check(pc.parse_plan(json.dumps({"plan": PREFIX}))[0], state)
            self.cycles.append({"cycle": 0, "scripted": True, "valid": chk["valid"], "failure": chk["failure"]})
            if chk["valid"]:
                self.verified.append(chk)
                return {"ops": PREFIX, "check": chk}
            return None
        assert len(self.cycles) == 1, "only one model planning cycle is registered"
        initial = self.view.first_state
        memory = self.view.memory.dump()
        msg = planning_message(state, self.condition, initial, memory, self.contracts)
        self.captured = {"reason_raw": reason, "reason_sanitized": p1.sanitize_reason(reason), "state": state.model_dump(mode="json"),
                         "initial_observation": initial.model_dump(mode="json"), "memory": memory, "message": msg,
                         "message_sha256": sha(msg.encode())}
        cyc = {"cycle": 1, "scripted": False, "planning_user_sha256": sha(msg.encode()), "attempts": [], "verified": False}
        self.cycles.append(cyc)
        if self.chat is None:  # freeze: no model call
            return None
        assert cyc["planning_user_sha256"] == self.frozen_sha, f"{self.condition}/{self.hid}: planning input differs from the frozen one"
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": msg}]
        client = self.chat(self.ep_dir / "cycle1")
        for k in range(1 + MAX_REVISIONS):
            content, meta = client(messages)
            ops, perr = pc.parse_plan(content)
            chk = self._check(ops, state) if perr is None else None
            att = {"attempt": k, "content": content, "parse": perr or {"status": "ok"}, **meta,
                   "valid": bool(chk and chk["valid"]), "physical_actions": chk and chk["physical_actions"],
                   "destinations": destinations(content, state),
                   "failure": chk and chk["failure"] and {x: chk["failure"][x] for x in
                                                          ("failed_step", "operation", "code", "detail", "reasons", "blockers")},
                   "request_messages_sha256": sha(json.dumps(messages, sort_keys=True).encode())}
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


class View(p1.AgentView):
    """Phase 1 AgentView (unchanged behaviour) that also keeps the first agent-visible observation it delivered."""

    def __init__(self, inner, memory):
        super().__init__(inner, memory)
        self.first_state = None

    def step(self, system, messages, tools):
        for m in messages[self.seen:]:
            if self.first_state is None and m["role"] == "tool" and m["content"].get("world_state"):
                self.first_state = WorldState.model_validate(m["content"]["world_state"])
        return super().step(system, messages, tools)


def episode(condition, hid, d: Path, chat=None, frozen_sha=None):
    Env = p1.make_env_class()
    t = p1.task_of(hid)
    mem = p1.SceneMemory()
    t0 = time.time()
    with Env() as env:
        env.reset(t, seed=0)
        info = env.backend_info
        bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
        assert bounds == f33.worker_constants()["REACH"] and info["place_clearance"] == f33.worker_constants()["PLACE_CLEARANCE"]
        contracts = f33.contracts(bounds, info["place_clearance"])
        follower = pc.PlanFollower(source=None, max_replans=MAX_REPLANS, tolerances=PHYSICAL_TOLERANCES)
        view = View(follower, mem)
        src = Phase2Source(condition, hid, view, contracts, bounds, clearance, chat, d, frozen_sha)
        follower.source, follower.need_plan = src, True
        loop = AgentLoop(env, view, trace_dir=d, **h.BUDGETS)
        r, err = None, None
        try:
            r = loop.run(t, seed=0)
        except Exception as e:
            err = repr(e)
        final = env.observe()
        dlog = env.log
    ev = loop.tracer.events
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    outs = {e["call_id"]: e for e in ev if e["event"] == "env_outcome"}
    res = [e for e in ev if e["event"] == "tool_result"]
    phys = [(calls[e["call_id"]], e) for e in res if calls[e["call_id"]]["name"] in ("pick", "place")]
    dist = next((e["call_id"] for e in ev if e["event"] == "env_outcome" and e["outcome"]["info"].get("test_perturbation")), None)
    unmet = check_goal(t, final)
    met = not unmet and final.gripper.holding is None
    return {"condition": condition, "history": hid, "error": err, "success": bool(r and r.success) and met,
            "loop_success": bool(r and r.success), "termination": r and r.reason,
            "independent_goal_check": {"met": met, "unmet": unmet},
            "goal_check_events": [{"passed": g["passed"], "unmet": g["unmet"]} for g in ev if g["event"] == "goal_check"],
            "disturbance": dlog, "captured": src.captured, "cycles": src.cycles, "contracts_sha256": sha(contracts.encode()),
            "follower_log": follower.log, "follower_stopped": follower.stopped, "replans": follower.replans,
            "physical": [{"call": c["name"], "args": c["args"], "ok": e["ok"], "code": None if e["ok"] else e["error"]["code"],
                          "executed": e["call_id"] in outs, "disturbed": e["call_id"] == dist, "plan_no": follower._issued_plan.get(e["call_id"]),
                          "verify_ok": next((v["ok"] for v in ev if v["event"] == "verify" and v["call_id"] == e["call_id"]), None)}
                         for c, e in phys],
            "validation_errors": [e["failure"] for e in ev if e["event"] == "validation_error"],
            "model_facing_loop": view.model_facing, "final_state": final.model_dump(mode="json"),
            "wall_s": round(time.time() - t0, 2), "trace": str(r.trace_path) if r else None}


def interfaces_unchanged():
    m1 = json.loads((P1_DIR / "manifest.json").read_text())
    return {"phase1_script_sha": sha((ROOT / "f037_phase1.py").read_bytes()) == m1["script_sha256"] == P1_SCRIPT_SHA,
            "phase1_sources": {p: sha((ROOT / p).read_bytes()) for p in m1["source_sha256"]} == m1["source_sha256"]}


def freeze(out: Path):
    if out.exists():
        sys.exit(f"{out} exists")
    out.mkdir(parents=True)
    iface = interfaces_unchanged()
    assert all(iface.values()), iface
    E = {(c, hid): episode(c, hid, out / "freeze" / c / hid) for c, hid in RUN_ORDER}
    cap = {k: v["captured"] for k, v in E.items()}
    msgs = {f"{c}/{hid}": cap[(c, hid)]["message"] for c, hid in RUN_ORDER}
    ck = {}
    # 6. common continuation point (blue held, red at C), identical across histories and conditions
    st = {k: cap[k]["state"] for k in E}
    ck["continuation_blue_held_red_at_C"] = all(s["gripper"]["holding"] == "cube_blue" and abs(s["objects"]["cube_red"]["pose"]["x"] - p1.C[0]) < 0.01
                                                and abs(s["objects"]["cube_red"]["pose"]["y"] - p1.C[1]) < 0.01 for s in st.values())
    eq = {f"{a}~{b}": p1.states_equal(st[a], st[b]) for a in E for b in E if a < b}
    ck["continuation_states_equal"] = all(v[0] for v in eq.values())
    ck["prefix_identical_and_disturbance_on_pick_blue"] = all(
        [(p["call"], p["args"].get("object_id"), p["ok"], p["disturbed"]) for p in x["physical"]] == [("pick", "cube_blue", True, True)]
        and len(x["disturbance"]["fired"]) == 1 for x in E.values())
    ck["replan_trigger_state_deviation"] = all(cap[k]["reason_sanitized"]["trigger"] == "STATE_DEVIATION" for k in E)
    # 2. goal bindings and required history (privileged, evaluation-side only; never shown to the model)
    gb = {}
    for hid in HIST:
        s = WorldState.model_validate(st[("A", hid)])
        right = p1.continuation(s, p1.HISTORIES[hid]["red_start"])
        wrong = p1.continuation(s, "parking" if p1.HISTORIES[hid]["red_start"] == "target" else "target")
        chk = lambda plan: pc.check_plan(pc.parse_plan(json.dumps({"plan": plan}))[0], p1.task_of(hid), s,  # noqa: E731
                                         bounds=tuple(f33.worker_constants()["REACH"]), clearance=0.09 + PLACE_TOL)
        gb[hid] = {"correct_plan": right, "correct_valid_privileged": chk(right)["valid"],
                   "other_plan": wrong, "other_code_privileged": chk(wrong)["failure"] and chk(wrong)["failure"]["code"]}
    ck["goal_bindings_need_history"] = all(g["correct_valid_privileged"] and g["other_code_privileged"] == "GOAL_NOT_MET" for g in gb.values())
    ck["task_goals_match_histories"] = all([(g.obj, g.region) for g in p1.task_of(hid).goal] == list(map(tuple, p1.HISTORIES[hid]["goals"]))
                                           for hid in HIST)
    # 3. A identical across histories
    ck["A_inputs_identical"] = msgs["A/H1"] == msgs["A/H2"]
    # 4. B and C carry the correct historical fact, nothing privileged
    for hid, home in (("H1", "target"), ("H2", "parking")):
        ib = WorldState.model_validate_json(history_block(msgs[f"B/{hid}"]).split("```json\n", 1)[1].rsplit("\n```", 1)[0])
        ic = json.loads(history_block(msgs[f"C/{hid}"]).split("```json\n", 1)[1].rsplit("\n```", 1)[0])
        ck[f"B_{hid}_red_initially_in_{home}"] = p1.region_of(ib, "cube_red") == home
        ck[f"C_{hid}_red_first_seen_in_{home}"] = ic["cube_red"]["first_seen"]["region"] == home and ic["cube_red"]["first_seen"]["step"] == 0
    leaks = p1.leak_scan(list(msgs.values()))
    ck["no_leak_tokens"] = not leaks
    ck["no_goal_or_task_metadata_in_inputs"] = not any(tok in m for m in msgs.values() for tok in (p1.TASK_NAME, "goal_binding", "half_x"))
    # 5. B and C differ only in presentation
    for hid in HIST:
        a, b, c = msgs[f"A/{hid}"], msgs[f"B/{hid}"], msgs[f"C/{hid}"]
        hb, hc = history_block(b), history_block(c)
        ck[f"{hid}_templates_equal_outside_history_block"] = b.replace(hb, "", 1) == c.replace(hc, "", 1) == a and history_block(a) == ""
        mem = cap[("C", hid)]["memory"]
        ib = WorldState.model_validate(cap[("B", hid)]["initial_observation"])
        ck[f"{hid}_memory_first_seen_equals_raw_initial"] = {k: v["first_seen"] for k, v in mem.items()} == summarize(ib)
        ck[f"{hid}_memory_last_seen_equals_current"] = {k: v["last_seen"] for k, v in mem.items()} == \
            summarize(WorldState.model_validate(cap[("C", hid)]["state"]))
    # 7. interfaces
    ck["contracts_sha"] = all(x["contracts_sha256"].startswith(CONTRACTS_SHA_PREFIX) for x in E.values())
    ck["interfaces_unchanged"] = all(interfaces_unchanged().values())
    ck["no_validation_errors"] = all(not x["validation_errors"] for x in E.values())
    inputs = {"run_order": RUN_ORDER, "messages": msgs, "messages_sha256": {k: sha(v.encode()) for k, v in msgs.items()},
              "system_prompt": SYSTEM_PROMPT, "system_prompt_sha256": sha(SYSTEM_PROMPT.encode()),
              "prefix_plan": PREFIX, "interrupt_line": INTERRUPT_LINE, "history_headers": {"B": HEAD_B, "C": HEAD_C},
              "model": MODEL, "request": f28.REQUEST, "max_revisions": MAX_REVISIONS, "max_replans": MAX_REPLANS,
              "agentloop_budgets": h.BUDGETS, "tolerances": PHYSICAL_TOLERANCES.__dict__, "clearance": 0.09 + PLACE_TOL,
              "checker": "goal-free task copy (goal=[]): action feasibility only, NOT goal satisfaction",
              "outcome": "AgentLoop goal_check + independent check_goal on the final simulator state (privileged)",
              "goal_bindings_privileged": gb, "checks": ck, "leaks": leaks, "state_equivalence": eq,
              "phase1_manifest_sha256": sha((P1_DIR / "manifest.json").read_bytes()),
              "source_sha256": {p: sha((ROOT / p).read_bytes()) for p in SRC}, "script_sha256": sha(Path(__file__).read_bytes())}
    raw = json.dumps(inputs, indent=1, default=str).encode()
    (out / "freeze_episodes.json").write_text(json.dumps({f"{c}/{hid}": v for (c, hid), v in E.items()}, indent=1, default=str))
    print(json.dumps(ck, indent=1))
    assert all(ck.values()), {k: v for k, v in ck.items() if not v}
    (out / "inputs.json").write_bytes(raw)
    (out / "inputs.sha256").write_text(hashlib.sha256(raw).hexdigest())
    os.chmod(out / "inputs.json", 0o444)
    print("frozen", hashlib.sha256(raw).hexdigest(), {k: v[:12] for k, v in inputs["messages_sha256"].items()})


def run(out: Path):
    raw = (out / "inputs.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (out / "inputs.sha256").read_text().strip(), "frozen inputs changed"
    fz = json.loads(raw)
    assert fz["script_sha256"] == sha(Path(__file__).read_bytes()), "script changed since freeze"
    assert fz["source_sha256"] == {p: sha((ROOT / p).read_bytes()) for p in SRC}, "sources changed since freeze"
    assert all(interfaces_unchanged().values())
    if (out / "results.json").exists() or (out / "run").exists():
        sys.exit("run already started (each registered episode runs once)")
    ident = c16.identity()
    assert ident["only_difference"] and ident["same_template"] and ident["same_model_info"], ident
    srv, pre_journal = load_only_context_check()
    assert srv["all_cmd_ctx"] == [c16.NUM_CTX] and srv["all_n_ctx"] == [c16.NUM_CTX], srv
    (out / "preload_journal.log").write_text(pre_journal)
    h.MODEL = MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f037p2:start")
    results, all_rows, abort = [], [], None
    for c, hid in RUN_ORDER:
        rows = []
        x = episode(c, hid, out / "run" / c / hid, chat=guarded_chat(rows), frozen_sha=fz["messages_sha256"][f"{c}/{hid}"])
        all_rows += rows
        atts = [a for cy in x["cycles"] if not cy["scripted"] for a in cy["attempts"]]
        texts = [x["captured"]["message"]] if x["captured"] else []
        texts += [a.get("feedback", "") for a in atts]
        x["leaks"] = p1.leak_scan(texts)
        x["llm"] = {"calls": len(rows), "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rows),
                    "completion_tokens": sum(r["completion_tokens"] or 0 for r in rows),
                    "latency_s": round(sum(r["request_s"] for r in rows), 2), "finish_reasons": [r["finish_reason"] for r in rows],
                    "reasoning_chars": sum(len(r.get("reasoning") or "") for r in rows)}
        results.append(x)
        (out / "partial.json").write_text(json.dumps(results, indent=1, default=str))
        print(c, hid, json.dumps({k: x[k] for k in ("success", "termination", "error")}), "stop:", x["follower_stopped"] and x["follower_stopped"]["why"],
              "atts:", [(a["valid"], a["destinations"].get("cube_red"), a["destinations"].get("cube_blue"), a["failure"] and a["failure"]["code"]) for a in atts],
              "phys:", [(p["call"], p["args"].get("object_id") or (round(p["args"].get("x", 0), 3), round(p["args"].get("y", 0), 3)), p["ok"]) for p in x["physical"]],
              json.dumps(x["llm"]), flush=True)
        if x["error"] and "differs from the frozen" in x["error"]:
            abort = f"{c}/{hid}: changed experimental input ({x['error']})"
        elif x["error"] or "length" in x["llm"]["finish_reasons"]:
            abort = f"{c}/{hid}: infrastructure ({x['error']})"
        elif x["leaks"]:
            abort = f"{c}/{hid}: information leak {x['leaks']}"
        if abort:
            print("ABORT:", abort)
            break
    unload_all()
    end = h.provenance("f037p2:end")
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc, srv_run = h.journal_counts(journal), c16.server_starts(journal)
    checks = {"journal_chat_requests_match": jc["chat"] == len(all_rows), "journal_truncations": jc["truncated"],
              "journal_no_foreign_requests": jc["foreign"] == 0,
              "thinking_off_verified": all(len(r.get("reasoning") or "") == 0 for r in all_rows),
              "model_digest_unchanged": start.get("model_digest") == end.get("model_digest") == ident["derived_digest"],
              "isolation_violations": h.check_pcall_rows(all_rows),
              "every_model_start_ctx_16384": all(v == c16.NUM_CTX for v in srv_run["all_cmd_ctx"]) and set(srv_run["all_n_ctx"]) <= {c16.NUM_CTX},
              "server_starts": srv_run["llama_server_starts"], "no_length_finish": all(r["finish_reason"] != "length" for r in all_rows),
              "max_context": max(((r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0) for r in all_rows), default=0),
              "no_tool_calls_returned": all(not a["tool_calls"] for x in results for cy in x["cycles"] if not cy["scripted"] for a in cy["attempts"]),
              "source_unchanged": {p: sha((ROOT / p).read_bytes()) for p in SRC} == fz["source_sha256"],
              "episodes_run": len(results), "abort": abort}
    (out / "calls.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in all_rows))
    (out / "results.json").write_text(json.dumps({"checks": checks, "episodes": results, "inputs_sha256": hashlib.sha256(raw).hexdigest(),
                                                  "provenance": {"start": start, "end": end}}, indent=1, default=str))
    print(json.dumps(checks, default=str))


def selftest():
    from robot_agent.env import MockTabletopEnv
    out = {}
    s0 = {hid: MockTabletopEnv().reset(p1.task_of(hid), seed=0) for hid in HIST}
    cont = {}
    for hid, s in s0.items():
        m = s.model_copy(deep=True)
        m.objects["cube_red"].pose.x, m.objects["cube_red"].pose.y = p1.C
        m.gripper.holding = "cube_blue"
        cont[hid] = m
    mem = {}
    for hid in HIST:
        sm = p1.SceneMemory()
        sm.update(s0[hid])
        sm.update(cont[hid])
        mem[hid] = sm.dump()
    M = {(c, hid): planning_message(cont[hid], c, s0[hid], mem[hid], "CONTRACTS") for c in CONDITIONS for hid in HIST}
    out["A_identical"] = M[("A", "H1")] == M[("A", "H2")]
    out["B_C_differ_across_histories"] = M[("B", "H1")] != M[("B", "H2")] and M[("C", "H1")] != M[("C", "H2")]
    out["templates_equal"] = all(M[("B", hid)].replace(history_block(M[("B", hid)]), "", 1) == M[("A", hid)] ==
                                 M[("C", hid)].replace(history_block(M[("C", hid)]), "", 1) for hid in HIST)
    out["no_leaks"] = not p1.leak_scan(list(M.values()))
    out["B_has_no_memory_C_has_no_raw"] = all(HEAD_C not in M[("B", hid)] and HEAD_B not in M[("C", hid)] and '"gripper"' not in history_block(M[("C", hid)])
                                              for hid in HIST)
    out["memory_matches_raw"] = all({k: v["first_seen"] for k, v in mem[hid].items()} == summarize(s0[hid]) for hid in HIST)
    st = cont["H1"]
    out["dest_region_xy"] = dest_region({"op": "place", "destination": {"x": 0.071, "y": 0.199}}, st) == "target" and \
        dest_region({"op": "place", "destination": {"x": 0.0, "y": 0.0}}, st) == "outside"
    d = destinations(json.dumps({"plan": [{"op": "place", "object_id": "cube_blue", "destination": {"region": "parking"}},
                                          {"op": "pick", "object_id": "cube_red"},
                                          {"op": "place", "object_id": "cube_red", "destination": {"region": "target"}}, {"op": "finish"}]}), st)
    out["destinations"] = (d["cube_red"], d["cube_blue"]) == ("target", "parking")
    gf = p1.goal_free(p1.task_of("H1"))
    wrong = pc.check_plan(pc.parse_plan(json.dumps({"plan": p1.continuation(st, "parking")}))[0], gf, st)
    right = pc.check_plan(pc.parse_plan(json.dumps({"plan": p1.continuation(st, "target")}))[0], p1.task_of("H1"), st)
    out["goal_free_checker_accepts_wrong_binding"] = wrong["valid"]  # feasibility only, by design
    out["privileged_checker_accepts_right_binding"] = right["valid"]
    fb = pc.feedback(pc.check_plan(pc.parse_plan(json.dumps({"plan": [{"op": "pick", "object_id": "cube_red"}, {"op": "finish"}]}))[0], gf, st))
    out["checker_feedback_has_no_goal_info"] = not p1.leak_scan([fb]) and "ALREADY_HOLDING" in fb
    print(json.dumps(out, indent=1))
    assert all(out.values()), out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selftest":
        selftest()
        sys.exit()
    assert os.environ.get("ROBOT_AGENT_ROBOSUITE_PYTHON"), "set ROBOT_AGENT_ROBOSUITE_PYTHON"
    out = ROOT / "traces" / Path(sys.argv[2]).name
    if mode == "freeze":
        freeze(out)
    elif mode == "run" and os.environ.get("F037_ALLOW") == "1":
        run(out)
    else:
        sys.exit("selftest | freeze <out> | F037_ALLOW=1 run <out>")
