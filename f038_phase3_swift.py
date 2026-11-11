#!/usr/bin/env python3
"""F038 phase 3: RoboCasa Swift A/B/C evaluation under observation projection proj1 (evaluation only; uncommitted).

  python f038_phase3_swift.py freeze traces/f038_phase3_swift_v1       six frozen inputs from the stored gate3 states
                                                                     (projected; offline; no sim, no model)
  python f038_phase3_swift.py preflight traces/f038_phase3_swift_v1    one scripted RoboCasa run per history (no model)
  F038P3_ALLOW=1 python f038_phase3_swift.py run traces/f038_phase3_swift_v1   the six registered Swift episodes, once each

Backend and protocol: f038_phase3.RoboCasaUndoEnv (RoboCasa worker, scripted controller, F038 disturbance rule),
f038_phase1.HistoryClient (unchanged history, continuation observe, PlanFollower max_replans=0), F038 phase 2 planning
message / scoring / revision feedback (unchanged functions), proj1 (f038_phase3_projection.project: every agent-visible
pose coordinate rounded to 3 decimals, -0.0 -> 0.0; applied to all eight agent-visible states before the A/B/C input
and the timeline are built).
Per candidate plan (registered before inference):
  1. checker on the PROJECTED current state (feasibility only; CHECK_TASK, goal empty): the only source of revision
     feedback;
  2. if (1) accepts, the authoritative checker on the FULL-PRECISION current state; the plan executes only if both
     accept, and the follower tracks the full-precision predictions; execution, grounding, verify and the worker's
     safety checks are unchanged;
  3. if (1) accepts and (2) rejects: the episode ends with no feedback and no execution (recorded as a projection
     disagreement), so no full-precision value can reach the model.
Outcome: f038_phase1.outcome() on the final simulator state (privileged; red within 0.03 m of A_h, blue of S); never
shown to the model. Scoring of the first reply: f038_phase2.score_first on the projected current state (strict parse,
destinations, feasibility, error classes; malformed replies: the registered offline extraction diagnostic, never
executed or fed back).
"""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import f011c_eval as h
import f028_eval as f28
import f031_ctx16k as c16
import f033_eval as f33
import f037_phase1 as p1
import f038_phase1 as q1
import f038_phase2 as q2
import f038_phase3 as r3
from f024_harness import unload_all
from f032_eval import guarded_chat, load_only_context_check
from f038_phase3_projection import PHYS_TOL, project
from robot_agent import plan_check as pc
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop
from robot_agent.skills import PLACE_TOL, tool_schemas
from robot_agent.world import WorldState

ROOT = h.ROOT
sha = h.sha
MODEL = c16.MODEL
GATE3 = ROOT / "traces" / "f038_phase3_v1"
PROJ1 = ROOT / "traces" / "f038_phase3_v1_proj1"
GATE3_RESULTS_SHA = "5de35fadd2f0fc69"
PROJ1_RESULTS_SHA = "8386131fe6351971"
MAX_REVISIONS = q2.MAX_REVISIONS
HIST = q1.HIST
RUN_ORDER = q2.RUN_ORDER
SRC = r3.SRC + ["f038_phase3.py", "f038_phase3_projection.py", "f032_eval.py", "f031_ctx16k.py"]
EXTRA_TOKENS = ["sugar", "ice", "Sugar", "Ice", "robocasa", "kitchen"]


def gate3_states():
    R = json.loads((GATE3 / "results.json").read_bytes())["episodes"]
    return R, {hid: q2.agent_states(R[f"{hid}/timeline"]["model_facing"])[:q2.N_STATES] for hid in HIST}


def tokens_in(text):
    return [t for t in q2.TOKENS + EXTRA_TOKENS if t in text]


def P(ops):
    return pc.parse_plan(json.dumps({"plan": ops}))[0]


# ------------------------------------------------------------------ freeze (offline)

def freeze(out: Path):
    if out.exists():
        sys.exit(f"{out} exists")
    g3 = (GATE3 / "results.json").read_bytes()
    pr = (PROJ1 / "results.json").read_bytes()
    assert sha(g3).startswith(GATE3_RESULTS_SHA) and sha(pr).startswith(PROJ1_RESULTS_SHA), "gate3 / proj1 results changed"
    assert all(json.loads(pr)["checks"].values()), "proj1 offline checks did not all pass"
    R, raw8 = gate3_states()
    prj8 = {hid: [project(s) for s in raw8[hid]] for hid in HIST}
    info = R["H1/timeline"]["backend_info"]
    bounds, pcl = tuple(info["reach"]), info["place_clearance"]
    clearance = pcl + PLACE_TOL
    contracts = f33.contracts(bounds, pcl)
    msgs = {f"{c}/{hid}": q2.planning_message(prj8[hid], c, contracts) for c, hid in RUN_ORDER}
    ck = {}
    ck["messages_equal_proj1_offline"] = {k: sha(v.encode()) for k, v in msgs.items()} == json.loads(pr)["messages_sha256"]
    ck["A_inputs_identical"] = msgs["A/H1"] == msgs["A/H2"]
    ck["A_has_no_answer_coordinates"] = not q2.text_coords_near(prj8["H1"][-1], [q1.A["H1"], q1.A["H2"], q1.S])
    ck["B_C_differ_across_histories"] = msgs["B/H1"] != msgs["B/H2"] and msgs["C/H1"] != msgs["C/H2"]
    for hid in HIST:
        a, b, c = msgs[f"A/{hid}"], msgs[f"B/{hid}"], msgs[f"C/{hid}"]
        ck[f"{hid}_templates_equal_outside_history_block"] = q2.history_block(a) == "" and \
            b.replace(q2.history_block(b), "", 1) == c.replace(q2.history_block(c), "", 1) == a
        b_states = [WorldState.model_validate(x) for x in q2.block_json(b)]
        c_tl = q2.block_json(c)
        ck[f"B_{hid}_is_the_8_projected_states"] = [s.model_dump(mode="json") for s in b_states] == [s.model_dump(mode="json") for s in prj8[hid]]
        ck[f"C_{hid}_equals_timeline_of_projected_states"] = c_tl == json.loads(json.dumps(q1.timeline(prj8[hid])))
        db, dc = q1.retrieve(q1.timeline(b_states)), q1.retrieve(c_tl)
        ck[f"{hid}_both_facts_in_B_and_C"] = db == dc and math.dist(dc["red_start"], q1.A[hid]) <= q1.CHANGE_EPS and \
            math.dist(dc["red_before_first_pick"], q1.S) <= q1.CHANGE_EPS
    leaks = [f"{k}: {t!r}" for k, m in msgs.items() for t in tokens_in(m)]
    ck["no_leak_tokens"] = not leaks
    ck["clarified_instruction_once_each"] = all(m.count(q2.CLARIFIED) == 1 for m in msgs.values())
    ck["instruction_tools_as_phase2"] = all(m.startswith(f"Task: {q1.INSTRUCTION}\n\nAvailable actions:\n") for m in msgs.values()) and \
        tool_schemas(q1.CHECK_TASK) == tool_schemas(q1.task_of("H1"))
    ck["contracts_report_backend_reach"] = list(bounds) == r3.EXPECTED_REACH and f"y in [{bounds[2]}, {bounds[3]}]" in contracts
    # checker / feedback on the projected state: correct plan valid, unsafe rejected, feedback identical and clean
    sc, fb = {}, {}
    for hid in HIST:
        s = prj8[hid][-1]
        right = R[f"{hid}/timeline"]["decision"]["plan"]
        sc[hid] = {"answer_valid_projected": pc.check_plan(P(right), q1.CHECK_TASK, s, bounds=bounds, clearance=clearance)["valid"],
                   "answer_valid_raw": pc.check_plan(P(right), q1.CHECK_TASK, raw8[hid][-1], bounds=bounds, clearance=clearance)["valid"],
                   "scorer": q2.score_ops(P(right), hid, s, bounds, clearance)}
    ck["answer_plans_valid_projected_and_raw"] = all(v["answer_valid_projected"] and v["answer_valid_raw"] for v in sc.values())
    ck["scorer_marks_answers_correct"] = all(v["scorer"]["per_object"][o]["correct"] for v in sc.values() for o in ("cube_red", "cube_blue"))
    probes = {"both_in_target": [q1.PK("cube_red"), q1.PR("cube_red", "target"), q1.PK("cube_blue"), q1.PX("cube_blue", 0.07, 0.20), {"op": "finish"}],
              "out_of_reach": [q1.PK("cube_red"), q1.PX("cube_red", 0.0, 0.33), {"op": "finish"}],
              "clearance": [q1.PK("cube_red"), q1.PX("cube_red", q1.F[0] + 0.05, q1.F[1]), {"op": "finish"}],
              "answer_then_unsafe": R["H1/timeline"]["decision"]["plan"][:2] + [q1.PK("cube_blue"), q1.PX("cube_blue", 0.30, 0.0), {"op": "finish"}]}
    for name, ops in probes.items():
        f = {hid: q2.revision_feedback(pc.check_plan(P(ops), q1.CHECK_TASK, prj8[hid][-1], bounds=bounds, clearance=clearance), None) for hid in HIST}
        own = [d for d in (q2.score_ops(P(ops), "H1", prj8["H1"][-1], bounds, clearance)["per_object"][o]["destination"]
                           for o in ("cube_red", "cube_blue")) if d]
        fb[name] = {"identical": f["H1"] == f["H2"], "tokens": tokens_in(f["H1"]),
                    "leaks": q2.feedback_leaks([{"attempt": 0, "feedback": f["H1"], "scored": {"per_object": {f"own{i}": {"destination": d} for i, d in enumerate(own)}}}])}
    ck["feedback_identical_and_clean"] = all(v["identical"] and not v["tokens"] and not v["leaks"] for v in fb.values())
    bad = {"attempt": 0, "feedback": q2.revision_feedback(pc.check_plan(P(probes["answer_then_unsafe"]), q1.CHECK_TASK, prj8["H1"][-1],
                                                                        bounds=bounds, clearance=clearance), None),
           "scored": {"per_object": {"cube_red": {"destination": [0.3, 0.3]}}}}
    ck["feedback_leak_positive_control"] = bool(q2.feedback_leaks([bad]))
    ck["token_scan_positive_control"] = len(tokens_in(msgs["A/H1"] + " unmet in_region( f038_undo layout")) >= 3
    est = {k: round((len(m) + len(SYSTEM_PROMPT)) * 0.40) for k, m in msgs.items()}
    ck["estimated_prompt_tokens_below_10k"] = max(est.values()) < 10000
    inputs = {"backend": r3.SCENE, "asset_mapping": r3.ASSET_MAPPING, "projection": "proj1 (f038_phase3_projection.project): pose "
              "coordinates rounded to 3 decimals, -0.0 -> 0.0; all eight agent-visible states; timeline from projected states",
              "run_order": RUN_ORDER, "messages": msgs, "messages_sha256": {k: sha(v.encode()) for k, v in msgs.items()},
              "system_prompt": SYSTEM_PROMPT, "system_prompt_sha256": sha(SYSTEM_PROMPT.encode()),
              "clarified_instruction": q2.CLARIFIED, "revision_tail": {"production": pc.TAIL, "replaced_by": q2.TAIL_CLARIFIED},
              "history_headers": {"B": q2.HEAD_B, "C": q2.HEAD_C}, "model": MODEL, "request": f28.REQUEST,
              "max_revisions": MAX_REVISIONS, "continuation_max_replans": 0, "agentloop_budgets": h.BUDGETS,
              "reach": bounds, "clearance": clearance, "contracts": contracts,
              "plan_checks": "projected-state check (feedback source) then full-precision authoritative check; execute only if both "
                             "accept; projected-accept / full-reject ends the episode with no feedback",
              "outcome": "f038_phase1.outcome on the final simulator state (privileged, 0.03 m)", "answers_privileged": q2.ANSWER,
              "scoring": "f038_phase2.score_first on the projected current state (unchanged functions)",
              "physical_equivalence_tol_m": PHYS_TOL, "checks": ck, "safety_checks": sc, "feedback_probes": fb,
              "estimated_prompt_tokens": est, "leaks": leaks, "gate3_results_sha256": sha(g3), "proj1_results_sha256": sha(pr),
              "proj1_manifest_sha256": sha((PROJ1 / "manifest.json").read_bytes()),
              "source_sha256": {p: sha((ROOT / p).read_bytes()) for p in SRC}, "script_sha256": sha(Path(__file__).read_bytes())}
    print(json.dumps(ck, indent=1))
    print("estimated prompt tokens", est)
    assert all(ck.values()), {k: v for k, v in ck.items() if not v}
    out.mkdir(parents=True)
    raw = json.dumps(inputs, indent=1, default=str).encode()
    (out / "inputs.json").write_bytes(raw)
    (out / "inputs.sha256").write_text(hashlib.sha256(raw).hexdigest())
    os.chmod(out / "inputs.json", 0o444)
    print("frozen", hashlib.sha256(raw).hexdigest(), {k: v[:12] for k, v in inputs["messages_sha256"].items()})


def load_frozen(out: Path):
    raw = (out / "inputs.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (out / "inputs.sha256").read_text().strip(), "frozen inputs changed"
    fz = json.loads(raw)
    assert fz["script_sha256"] == sha(Path(__file__).read_bytes()), "script changed since freeze"
    assert fz["source_sha256"] == {p: sha((ROOT / p).read_bytes()) for p in SRC}, "sources changed since freeze"
    return raw, fz


# ------------------------------------------------------------------ preflight (scripted, one run per history)

def preflight(out: Path):
    raw, fz = load_frozen(out)
    if (out / "preflight.json").exists():
        sys.exit("preflight already done")
    R, ref8 = gate3_states()
    orig = q1.make_env_class
    q1.make_env_class = lambda: r3.RoboCasaUndoEnv  # noqa: E731  (restored below)
    E = {}
    try:
        for hid in HIST:
            E[hid] = q1.episode(hid, "timeline", out / "preflight")
    finally:
        q1.make_env_class = orig
    ck, ev = {}, {}
    st = {hid: q2.agent_states(E[hid]["model_facing"])[:q2.N_STATES] for hid in HIST}
    ck["history_executes"] = all(not x["history_stopped"] and not x["validation_errors"] and
                                 [p["ok"] and p["verify_ok"] for p in x["physical"] if p["phase"] == "history"] == [True] * 6 for x in E.values())
    ck["disturbance_once_on_pick_blue"] = all(len(x["disturbance"]["fired"]) == 1 and x["disturbance"]["fired"][0]["execute_index"] == 0 for x in E.values())
    eq = {"continuation": p1.states_equal(E["H1"]["continuation_observation"], E["H2"]["continuation_observation"], tol=PHYS_TOL),
          "last_history_result": p1.states_equal(E["H1"]["last_history_result_state"], E["H2"]["last_history_result_state"], tol=PHYS_TOL)}
    ev["physical_equivalence_1mm"] = {k: list(v) for k, v in eq.items()}
    ck["physical_states_within_1mm"] = all(v[0] for v in eq.values())
    ck["projected_current_byte_identical"] = project(st["H1"][-1]).model_dump_json() == project(st["H2"][-1]).model_dump_json()
    rep = {hid: [list(p1.states_equal(a.model_dump(mode="json"), b.model_dump(mode="json"))) for a, b in zip(st[hid], ref8[hid])] for hid in HIST}
    ev["reproduces_gate3_exact"] = rep
    info = E["H1"]["backend_info"]
    contracts = f33.contracts(tuple(info["reach"]), info["place_clearance"])
    msgs = {f"{c}/{hid}": q2.planning_message([project(s) for s in st[hid]], c, contracts) for c, hid in RUN_ORDER}
    ck["preflight_inputs_equal_frozen"] = {k: sha(v.encode()) for k, v in msgs.items()} == fz["messages_sha256"]
    bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
    ck["correct_continuation_feasible_projected_and_raw"] = all(
        pc.check_plan(P(E[hid]["decision"]["plan"]), q1.CHECK_TASK, s, bounds=bounds, clearance=clearance)["valid"]
        for hid in HIST for s in (st[hid][-1], project(st[hid][-1])))
    ck["correct_continuation_executes_and_meets_outcome"] = all(
        x["outcome_privileged"]["met"] and all(p["ok"] and p["verify_ok"] for p in x["physical"]) for x in E.values())
    ck["timeline_policy_recovers_facts"] = all(math.dist(E[hid]["decision"]["determination"]["red_start"], q1.A[hid]) <= q1.CHANGE_EPS and
                                               math.dist(E[hid]["decision"]["determination"]["red_before_first_pick"], q1.S) <= q1.CHANGE_EPS for hid in HIST)
    ck["execution_checks_unchanged"] = list(bounds) == r3.EXPECTED_REACH and info["place_clearance"] == 0.09 and \
        fz["source_sha256"] == {p: sha((ROOT / p).read_bytes()) for p in SRC} and \
        info["versions"]["worker_sha256"] == fz["source_sha256"]["f038_robocasa_worker.py"]
    ev["outcome"] = {hid: {k: round(v["dist"], 5) for k, v in E[hid]["outcome_privileged"]["per_object"].items()} for hid in HIST}
    ev["wall_s"] = {hid: E[hid]["wall_s"] for hid in HIST}
    (out / "preflight.json").write_text(json.dumps({"checks": ck, "evidence": ev, "inputs_sha256": hashlib.sha256(raw).hexdigest(),
                                                    "episodes": E}, indent=1, default=str))
    print(json.dumps(ck, indent=1))
    print(json.dumps(ev["physical_equivalence_1mm"]), json.dumps(ev["outcome"]))


# ------------------------------------------------------------------ run (six registered Swift episodes)

class SwiftP3Client(q1.HistoryClient):
    """Phase 1 HistoryClient (history, observe, PlanFollower max_replans=0); plan source = Swift on the projected input."""

    def __init__(self, view, condition, hid, bounds, clearance, contracts, ref_raw, chat, ep_dir, out):
        super().__init__(view, None, bounds, clearance)
        self.condition, self.hid, self.contracts, self.ref_raw = condition, hid, contracts, ref_raw
        self.chat, self.ep_dir, self.out = chat, ep_dir, out
        self.captured, self.attempts, self.verified, self.disagreement = None, [], False, None

    def _recheck(self, msg):
        raw, fz = load_frozen(self.out)
        key = f"{self.condition}/{self.hid}"
        assert fz["messages"][key] == msg and fz["messages_sha256"][key] == sha(msg.encode()), f"{key}: planning input differs from the frozen one"

    def _source(self, state: WorldState, reason):
        assert reason is None and self.captured is None, "one planning cycle only"
        states = q2.agent_states(self.view.model_facing)
        assert len(states) == q2.N_STATES and states[-1] == state, "decision state must be the 8th agent-visible state"
        phys = [list(p1.states_equal(a.model_dump(mode="json"), b.model_dump(mode="json"), tol=PHYS_TOL)) for a, b in zip(states, self.ref_raw)]
        proj = [project(s) for s in states]
        pstate = proj[-1]
        msg = q2.planning_message(proj, self.condition, self.contracts)
        self.captured = {"physical_vs_gate3": phys, "message": msg, "message_sha256": sha(msg.encode()),
                         "state_raw": state.model_dump(mode="json"), "state_projected": pstate.model_dump(mode="json")}
        assert all(e[0] for e in phys), "agent-visible history differs from gate3 beyond 1 mm"
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": msg}]
        client = self.chat(self.ep_dir / "cycle1")
        for k in range(1 + MAX_REVISIONS):
            self._recheck(msg)
            content, meta = client(messages)
            ops, perr = pc.parse_plan(content)
            chk_p = pc.check_plan(ops, q1.CHECK_TASK, pstate, bounds=self.bounds, clearance=self.clearance) if perr is None else None
            chk_r = pc.check_plan(ops, q1.CHECK_TASK, state, bounds=self.bounds, clearance=self.clearance) if chk_p and chk_p["valid"] else None
            att = {"attempt": k, "content": content, "parse": perr or {"status": "ok"}, **meta,
                   "valid_projected": bool(chk_p and chk_p["valid"]), "valid_authoritative": chk_r and chk_r["valid"],
                   "physical_actions": chk_p and chk_p["physical_actions"],
                   "scored": q2.score_ops(ops, self.hid, pstate, self.bounds, self.clearance) if perr is None else None,
                   "failure": chk_p and chk_p["failure"] and {x: chk_p["failure"][x] for x in
                                                              ("failed_step", "operation", "code", "detail", "reasons", "blockers")},
                   "request_messages_sha256": sha(json.dumps(messages, sort_keys=True).encode())}
            self.attempts.append(att)
            if chk_p is not None and chk_p["valid"]:
                if chk_r["valid"]:
                    self.verified = True
                    return {"ops": [o.model_dump() for o in ops], "check": chk_r}
                self.disagreement = {"attempt": k, "authoritative_failure": chk_r["failure"] and chk_r["failure"]["code"]}
                return None
            if k == MAX_REVISIONS:
                return None
            fb = q2.revision_feedback(chk_p, perr)
            att["feedback"] = fb
            messages += [{"role": "assistant", "content": content}, {"role": "user", "content": fb}]


def episode(condition, hid, d: Path, ref_raw, chat, out):
    t = q1.task_of(hid)
    t0 = time.time()
    with r3.RoboCasaUndoEnv() as env:
        env.reset(t, seed=0)
        info = env.backend_info
        bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
        assert list(bounds) == r3.EXPECTED_REACH and info["place_clearance"] == 0.09
        contracts = f33.contracts(bounds, info["place_clearance"])
        view = p1.AgentView(None, None)
        client = SwiftP3Client(view, condition, hid, bounds, clearance, contracts, ref_raw, chat, d, out)
        view.inner = client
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
    hist_ids = set(client.issued)
    phys = [(calls[e["call_id"]], e) for e in res if calls[e["call_id"]]["name"] in ("pick", "place")]
    first = client.attempts[0]["content"] if client.attempts else None
    ps = client.captured and WorldState.model_validate(client.captured["state_projected"])
    return {"condition": condition, "history": hid, "error": err, "termination": r and r.reason,
            "loop_success_goal_empty": bool(r and r.success), "history_stopped": client.stopped, "disturbance": dlog,
            "captured": client.captured, "attempts": client.attempts, "verified": client.verified, "disagreement": client.disagreement,
            "revisions": max(len(client.attempts) - 1, 0),
            "first_response": first is not None and q2.score_first(first, hid, ps, bounds, clearance),
            "follower_stopped": client.follower and client.follower.stopped, "contracts_sha256": sha(contracts.encode()),
            "physical": [{"call": c["name"], "args": c["args"], "ok": e["ok"], "code": None if e["ok"] else e["error"]["code"],
                          "executed": e["call_id"] in outs, "phase": "history" if e["call_id"] in hist_ids else "continuation",
                          "verify_ok": next((v["ok"] for v in ev if v["event"] == "verify" and v["call_id"] == e["call_id"]), None)}
                         for c, e in phys],
            "validation_errors": [e["failure"] for e in ev if e["event"] == "validation_error"],
            "outcome_privileged": q1.outcome(hid, final), "final_clearance": q1.clearance_report(final),
            "final_state": final.model_dump(mode="json"), "backend_info": info, "model_facing_loop": view.model_facing,
            "wall_s": round(time.time() - t0, 2), "trace": str(r.trace_path) if r else None}


def run(out: Path):
    raw, fz = load_frozen(out)
    pf = json.loads((out / "preflight.json").read_text())
    assert pf["inputs_sha256"] == hashlib.sha256(raw).hexdigest() and all(pf["checks"].values()), "preflight missing or failed"
    if (out / "results.json").exists() or (out / "run").exists():
        sys.exit("run already started (each registered episode runs once)")
    _, ref8 = gate3_states()
    ident = c16.identity()
    assert ident["only_difference"] and ident["same_template"] and ident["same_model_info"], ident
    srv, pre_journal = load_only_context_check()
    assert srv["all_cmd_ctx"] == [c16.NUM_CTX] and srv["all_n_ctx"] == [c16.NUM_CTX], srv
    (out / "preload_journal.log").write_text(pre_journal)
    h.MODEL = MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f038p3:start")
    results, all_rows, abort = [], [], None
    for c, hid in RUN_ORDER:
        rows = []
        x = episode(c, hid, out / "run" / c / hid, ref8[hid], guarded_chat(rows), out)
        all_rows += rows
        x["leaks"] = q2.feedback_leaks(x["attempts"]) + [f"feedback: {t!r}" for a in x["attempts"] for t in tokens_in(a.get("feedback") or "")] + \
            ([f"message: {t!r}" for t in tokens_in(x["captured"]["message"])] if x["captured"] else [])
        x["llm"] = {"calls": len(rows), "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rows),
                    "completion_tokens": sum(r["completion_tokens"] or 0 for r in rows),
                    "latency_s": round(sum(r["request_s"] for r in rows), 2), "finish_reasons": [r["finish_reason"] for r in rows],
                    "reasoning_chars": sum(len(r.get("reasoning") or "") for r in rows)}
        results.append(x)
        (out / "partial.json").write_text(json.dumps(results, indent=1, default=str))
        fr = x["first_response"] or {}
        sc = fr.get("scored") or (fr.get("extraction_diagnostic") or {}).get("scored") or {}
        print(c, hid, json.dumps({"err": x["error"], "term": x["termination"], "strict": fr.get("strict_parse"),
                                  "first": sc and {o: (v["class"], v["destination"]) for o, v in sc["per_object"].items()},
                                  "first_feasible": sc and sc["feasible"], "revisions": x["revisions"], "verified": x["verified"],
                                  "disagreement": x["disagreement"], "outcome": x["outcome_privileged"]["met"],
                                  "stop": x["follower_stopped"] and x["follower_stopped"].get("why"), "llm": x["llm"]}, default=str),
              [(p["call"], p["args"].get("object_id") or (round(p["args"].get("x", 0), 3), round(p["args"].get("y", 0), 3)), p["ok"])
               for p in x["physical"] if p["phase"] == "continuation"], flush=True)
        if x["error"] and ("differs from the frozen" in x["error"] or "differs from gate3" in x["error"]):
            abort = f"{c}/{hid}: changed experimental input ({x['error']})"
        elif x["error"] or x["history_stopped"] or "length" in x["llm"]["finish_reasons"]:
            abort = f"{c}/{hid}: infrastructure ({x['error'] or x['history_stopped']})"
        elif x["leaks"]:
            abort = f"{c}/{hid}: information leak {x['leaks']}"
        if abort:
            print("ABORT:", abort)
            break
    unload_all()
    end = h.provenance("f038p3:end")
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
              "no_tool_calls_returned": all(not a["tool_calls"] for x in results for a in x["attempts"]),
              "no_projection_disagreements": all(x["disagreement"] is None for x in results),
              "all_disturbances_once_on_pick_blue": all(len(x["disturbance"]["fired"]) == 1 and x["disturbance"]["fired"][0]["execute_index"] == 0
                                                        for x in results),
              "physical_history_within_1mm_of_gate3": all(x["captured"] and all(e[0] for e in x["captured"]["physical_vs_gate3"]) for x in results),
              "source_unchanged": {p: sha((ROOT / p).read_bytes()) for p in SRC} == fz["source_sha256"],
              "episodes_run": len(results), "abort": abort}
    (out / "calls.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in all_rows))
    (out / "results.json").write_text(json.dumps({"checks": checks, "episodes": results, "inputs_sha256": hashlib.sha256(raw).hexdigest(),
                                                  "provenance": {"start": start, "end": end}}, indent=1, default=str))
    print(json.dumps(checks, default=str))


if __name__ == "__main__":
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    if mode == "freeze":
        freeze(out)
    elif mode == "preflight":
        preflight(out)
    elif mode == "run" and os.environ.get("F038P3_ALLOW") == "1":
        run(out)
    else:
        sys.exit("freeze <out> | preflight <out> | F038P3_ALLOW=1 run <out>")
