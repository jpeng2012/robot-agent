#!/usr/bin/env python3
"""F038 phase 2: Swift temporal-spatial memory evaluation, "undo the tidy-up" (evaluation only; uncommitted).

  python f038_phase2.py selftest                          offline checks (no sim, no model)
  python f038_phase2.py freeze traces/f038_phase2_v1      six frozen inputs, built offline from the stored phase 1
                                                          agent-visible states (no sim, no model)
  F038_ALLOW=1 python f038_phase2.py run traces/f038_phase2_v1   the six registered Swift episodes, once each

Reuses F038 phase 1 unchanged (imported; script hash, results hash and source hashes are checked): layout, H1/H2,
INSTRUCTION, the scripted six-action history issued through the unchanged AgentLoop, the UndoEnv disturbance (red -> S
on the first pick of blue), the agent-visible record (AgentView.model_facing), timeline(), CHECK_TASK (object kinds
only, goal empty), outcome() (privileged, evaluation side), clearance_report().

Episode protocol (identical for every condition/history pair):
 1. Robosuite two_cube, seed 0, the phase 1 task of that history (goal empty: finish is never rejected, so there is no
    goal feedback and repeated finish attempts cannot discover anything).
 2. The scripted history (phase 1 HistoryClient, unchanged), then the continuation observation. The eight agent-visible
    states up to here must equal the phase 1 states, and the planning message must equal the frozen one (sha256),
    both before any model call.
 3. One fresh Swift conversation with the condition's planning message: at most 1 + MAX_REVISIONS attempts. Revision
    feedback is the production checker feedback with its last sentence replaced by TAIL_CLARIFIED (registered before
    inference; the production sentence says "starting from the original world state"). The checker is CHECK_TASK with
    backend reach and clearance 0.11: action feasibility only, never goal satisfaction.
 4. Only a verified plan is executed (PlanFollower, PHYSICAL_TOLERANCES, max_replans=0): any unexpected result ends
    the episode with no model call. Completion = phase 1 outcome() on the final simulator state (privileged, 0.03 m).
Conditions differ only in one block of the planning message, before the current observation:
  A current-only:  no history block.
  B raw-history:   the eight agent-visible states (initial observation, six action results, continuation observation)
                   in chronological order, verbatim JSON.
  C timeline:      phase 1 timeline() of those same eight states (per cube: pose / held transitions), no raw state.
First-response scoring (attempt 0), pre-registered: strict parse (pc.parse_plan), red and blue destination correctness
(final place destination of each cube within OUTCOME_TOL of its answer; a region destination is scored at the region
centre), feasibility (CHECK_TASK), error class per cube (classify()); for a malformed first response, the offline JSON
extraction diagnostic (extract_diagnostic()) is scored the same way, recorded only, never executed or fed back.
"""
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import f011c_eval as h
import f028_eval as f28
import f031_ctx16k as c16
import f033_eval as f33
import f037_phase1 as p1
import f038_phase1 as q1
from f024_harness import unload_all
from f032_eval import guarded_chat, load_only_context_check
from robot_agent import plan_check as pc
from robot_agent.executor import PHYSICAL_TOLERANCES
from robot_agent.loop import SYSTEM_PROMPT, AgentLoop
from robot_agent.skills import PLACE_TOL, tool_schemas
from robot_agent.world import WorldState

ROOT = h.ROOT
sha = h.sha
MODEL = c16.MODEL
P1_DIR = ROOT / "traces" / "f038_phase1_v1"
P1_SCRIPT_SHA = "4ca3b00cd35a9c027f566f70c4a5efa3e13f338da323a4a8bb8bf24ae314e064"
P1_RESULTS_SHA = "70f8a6e199e4d6725f6a9c668cf5367617e4cf4cc90aafccfc9d2afea000bd8d"
CONTRACTS_SHA_PREFIX = "9270f9b5"
MAX_REVISIONS = 2
N_STATES = 1 + len(q1.HISTORY) + 1
CONDITIONS = ("A", "B", "C")
HIST = q1.HIST
RUN_ORDER = [(c, hid) for c in CONDITIONS for hid in HIST]
SRC = q1.SRC + ["f038_phase1.py", "f028_eval.py", "f032_eval.py", "f033_eval.py"]
ANSWER = {hid: {"cube_red": q1.A[hid], "cube_blue": q1.S} for hid in HIST}
CLARIFIED = ("Generate the plan starting from the CURRENT world state shown below. Historical observations are "
             "reference information only.")
TAIL_CLARIFIED = ("Write a complete revised plan, starting from the CURRENT world state shown in the first message, in "
                  "the same JSON structure. Historical observations are reference information only.")
HEAD_B = ("Earlier observations (the agent-visible world_state recorded after each tool call, in chronological order: "
          "the initial observation, the result of each of the six executed actions, and the latest observation, which "
          "is the current observation):")
HEAD_C = ("Timeline memory (object-centric record built from the earlier observations: for each cube, an entry when it "
          "was first seen and an entry whenever its position changed by more than 0.005 m or whether it was held "
          "changed; pose [x, y, z] in m, held, step, time t in s):")
TOKENS = p1.FORBIDDEN + [q1.TASK_NAME, "layout", "half_x", "goal_binding", "H1", "H2", "answer", "A1", "A2"]
# pre-registered error classes for a destination (nominal coordinates, OUTCOME_TOL), evaluated in this order
CLASS_POINTS = {
    "cube_red": [("correct", None), ("not_moved", "T"), ("incorrect_time", "S"), ("identity", "B0"), ("identity", "P"),
                 ("identity", "F")],
    "cube_blue": [("correct", None), ("not_moved", "F"), ("incorrect_time", "A_h"), ("incorrect_time", "T"),
                  ("identity", "B0"), ("identity", "P")],
}


def points(hid):
    return {"T": q1.T, "P": q1.P, "S": q1.S, "B0": q1.B0, "F": q1.F, "A_h": q1.A[hid]}


# ------------------------------------------------------------------ planning message

def planning_message(states: list[WorldState], condition: str, contracts: str) -> str:
    """The F037 phase 2 layout (task, tools, contracts, situation line, history block, current observation, F028 plan
    request) with the clarified planning instruction as the situation line."""
    assert len(states) == N_STATES
    tools = "\n".join(f"- {t['name']}: {t['description']}" for t in tool_schemas(q1.CHECK_TASK))
    block = ""
    if condition == "B":
        block = f"{HEAD_B}\n```json\n{json.dumps([s.model_dump(mode='json') for s in states], indent=1)}\n```\n\n"
    elif condition == "C":
        block = f"{HEAD_C}\n```json\n{json.dumps(q1.timeline(states), indent=1)}\n```\n\n"
    return (f"Task: {q1.INSTRUCTION}\n\nAvailable actions:\n{tools}\n\n{contracts}\n\n{CLARIFIED}\n\n{block}"
            f"Current observation:\n```json\n{states[-1].model_dump_json(indent=1)}\n```\n\n{f28.PLAN_REQUEST}")


def history_block(msg: str) -> str:
    a, b = msg.index(CLARIFIED) + len(CLARIFIED) + 2, msg.index("Current observation:\n")
    return msg[a:b]


def block_json(msg: str):
    return json.loads(history_block(msg).split("```json\n", 1)[1].rsplit("\n```", 1)[0])


def revision_feedback(chk, perr) -> str:
    fb = pc.feedback(chk, perr)
    assert fb.endswith(pc.TAIL)
    return fb[: -len(pc.TAIL)] + TAIL_CLARIFIED


# ------------------------------------------------------------------ scoring (pre-registered)

def dest_xy(op: dict, state: WorldState):
    d = op.get("destination") or {}
    if "x" in d and "y" in d:
        return [d["x"], d["y"]]
    if "region" in d and d["region"] in state.objects:
        p = state.objects[d["region"]].pose
        return [p.x, p.y]
    return None


def classify(oid, xy, hid) -> str:
    if xy is None:
        return "not_placed"
    pts = points(hid)
    for cls, name in CLASS_POINTS[oid]:
        ref = ANSWER[hid][oid] if name is None else pts[name]
        if math.dist(xy, ref) <= q1.OUTCOME_TOL:
            return cls
    return "coordinate_grounding"


def score_ops(ops, hid, state: WorldState, bounds, clearance) -> dict:
    last = {}
    for o in ops:
        o = o.model_dump()
        if o["op"] == "place":
            last[o["object_id"]] = dest_xy(o, state)
    chk = pc.check_plan(ops, q1.CHECK_TASK, state, bounds=bounds, clearance=clearance)
    per = {}
    for oid in ("cube_red", "cube_blue"):
        xy = last.get(oid)
        per[oid] = {"destination": xy, "dist_to_answer": xy and math.dist(xy, ANSWER[hid][oid]),
                    "correct": xy is not None and math.dist(xy, ANSWER[hid][oid]) <= q1.OUTCOME_TOL,
                    "class": classify(oid, xy, hid)}
    return {"per_object": per, "sequence": [[o.op, getattr(o, "object_id", None)] for o in ops],
            "feasible": chk["valid"], "failure_code": chk["failure"] and chk["failure"]["code"]}


def extract_diagnostic(content: str):
    """Offline only: the first fenced block that parses as a plan, else the first '{' from which a JSON object decodes
    and parses as a plan. Never executed, never fed back."""
    for f in re.findall(r"```(?:json)?\s*\n(.*?)\n\s*```", content or "", re.S):
        ops, perr = pc.parse_plan(f)
        if perr is None:
            return "fenced_block", ops
    dec = json.JSONDecoder()
    for i, ch in enumerate(content or ""):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(content, i)
            except json.JSONDecodeError:
                continue
            ops, perr = pc.parse_plan(json.dumps(obj))
            if perr is None:
                return "first_json_object", ops
    return None, None


def score_first(content, hid, state, bounds, clearance) -> dict:
    ops, perr = pc.parse_plan(content)
    out = {"strict_parse": perr is None, "parse_error": perr}
    if perr is None:
        out["scored"] = score_ops(ops, hid, state, bounds, clearance)
    else:
        method, eops = extract_diagnostic(content)
        out["extraction_diagnostic"] = {"method": method, "operational": False,
                                        "scored": eops and score_ops(eops, hid, state, bounds, clearance)}
    return out


# ------------------------------------------------------------------ episodes

def agent_states(model_facing) -> list[WorldState]:
    return [WorldState.model_validate(m["content"]["world_state"]) for m in model_facing
            if m["role"] == "tool" and m["content"].get("world_state")]


def phase1_states() -> dict:
    R = json.loads((P1_DIR / "results.json").read_bytes())["episodes"]
    return {hid: {p: agent_states(R[f"{hid}/{p}"]["model_facing"])[:N_STATES] for p in q1.POLICIES} for hid in HIST}, R


class SwiftClient(q1.HistoryClient):
    """Phase 1 HistoryClient (unchanged history, observe, PlanFollower with max_replans=0); its plan source is Swift."""

    def __init__(self, view, condition, hid, bounds, clearance, contracts, ref_states, chat, ep_dir, frozen_sha):
        super().__init__(view, None, bounds, clearance)
        self.condition, self.hid, self.contracts, self.ref_states = condition, hid, contracts, ref_states
        self.chat, self.ep_dir, self.frozen_sha = chat, ep_dir, frozen_sha
        self.captured, self.attempts, self.verified = None, [], False

    def _source(self, state: WorldState, reason):
        assert reason is None and self.captured is None, "one planning cycle only"
        states = agent_states(self.view.model_facing)
        assert len(states) == N_STATES and states[-1] == state, "decision state must be the 8th agent-visible state"
        eq = [p1.states_equal(a.model_dump(mode="json"), b.model_dump(mode="json")) for a, b in zip(states, self.ref_states)]
        msg = planning_message(states, self.condition, self.contracts)
        self.captured = {"states_equal_phase1": [list(e) for e in eq], "message": msg, "message_sha256": sha(msg.encode()),
                         "state": state.model_dump(mode="json")}
        assert all(e[0] for e in eq) and max(e[1] for e in eq) == 0.0, "agent-visible history differs from phase 1"
        assert self.captured["message_sha256"] == self.frozen_sha, f"{self.condition}/{self.hid}: planning input differs from the frozen one"
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": msg}]
        client = self.chat(self.ep_dir / "cycle1")
        for k in range(1 + MAX_REVISIONS):
            content, meta = client(messages)
            ops, perr = pc.parse_plan(content)
            chk = pc.check_plan(ops, q1.CHECK_TASK, state, bounds=self.bounds, clearance=self.clearance) if perr is None else None
            att = {"attempt": k, "content": content, "parse": perr or {"status": "ok"}, **meta,
                   "valid": bool(chk and chk["valid"]), "physical_actions": chk and chk["physical_actions"],
                   "scored": score_ops(ops, self.hid, state, self.bounds, self.clearance) if perr is None else None,
                   "failure": chk and chk["failure"] and {x: chk["failure"][x] for x in
                                                          ("failed_step", "operation", "code", "detail", "reasons", "blockers")},
                   "request_messages_sha256": sha(json.dumps(messages, sort_keys=True).encode())}
            self.attempts.append(att)
            if chk is not None and chk["valid"]:
                self.verified = True
                return {"ops": [o.model_dump() for o in ops], "check": chk}
            if k == MAX_REVISIONS:
                return None
            fb = revision_feedback(chk, perr)
            att["feedback"] = fb
            messages += [{"role": "assistant", "content": content}, {"role": "user", "content": fb}]


def episode(condition, hid, d: Path, ref_states, chat, frozen_sha):
    Env = q1.make_env_class()
    t = q1.task_of(hid)
    t0 = time.time()
    with Env() as env:
        env.reset(t, seed=0)
        info = env.backend_info
        bounds, clearance = tuple(info["reach"]), info["place_clearance"] + PLACE_TOL
        assert list(bounds) == list(f33.worker_constants()["REACH"]) and info["place_clearance"] == f33.worker_constants()["PLACE_CLEARANCE"]
        contracts = f33.contracts(bounds, info["place_clearance"])
        view = p1.AgentView(None, None)
        client = SwiftClient(view, condition, hid, bounds, clearance, contracts, ref_states, chat, d, frozen_sha)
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
    st = client.captured and WorldState.model_validate(client.captured["state"])
    return {"condition": condition, "history": hid, "error": err, "termination": r and r.reason,
            "loop_success_goal_empty": bool(r and r.success), "history_stopped": client.stopped, "disturbance": dlog,
            "captured": client.captured, "attempts": client.attempts, "verified": client.verified,
            "revisions": max(len(client.attempts) - 1, 0),
            "first_response": first is not None and score_first(first, hid, st, bounds, clearance),
            "follower_stopped": client.follower and client.follower.stopped, "contracts_sha256": sha(contracts.encode()),
            "physical": [{"call": c["name"], "args": c["args"], "ok": e["ok"], "code": None if e["ok"] else e["error"]["code"],
                          "executed": e["call_id"] in outs, "phase": "history" if e["call_id"] in hist_ids else "continuation",
                          "verify_ok": next((v["ok"] for v in ev if v["event"] == "verify" and v["call_id"] == e["call_id"]), None)}
                         for c, e in phys],
            "validation_errors": [e["failure"] for e in ev if e["event"] == "validation_error"],
            "outcome_privileged": q1.outcome(hid, final), "final_clearance": q1.clearance_report(final),
            "final_state": final.model_dump(mode="json"), "backend_info": info, "model_facing_loop": view.model_facing,
            "wall_s": round(time.time() - t0, 2), "trace": str(r.trace_path) if r else None}


# ------------------------------------------------------------------ freeze (offline, from the stored phase 1 states)

def interfaces_unchanged() -> dict:
    m = json.loads((P1_DIR / "manifest.json").read_text())
    ac = json.loads((P1_DIR / "acceptance_reevaluated.json").read_text())
    return {"phase1_script_sha": sha((ROOT / "f038_phase1.py").read_bytes()) == P1_SCRIPT_SHA,
            "phase1_results_sha": sha((P1_DIR / "results.json").read_bytes()) == P1_RESULTS_SHA == ac["results_sha256"],
            "phase1_acceptance_all_true": all(ac["acceptance"].values()),
            "phase1_sources_unchanged": {p: sha((ROOT / p).read_bytes()) for p in m["source_sha256"]} == m["source_sha256"]}


def text_coords_near(state: WorldState, refs) -> list:
    return [k for k, o in state.objects.items() for r in refs if math.dist([o.pose.x, o.pose.y], r) <= q1.OUTCOME_TOL] + \
        [("gripper", r) for r in refs if math.dist([state.gripper.pose.x, state.gripper.pose.y], r) <= q1.OUTCOME_TOL]


def freeze(out: Path):
    if out.exists():
        sys.exit(f"{out} exists")
    iface = interfaces_unchanged()
    assert all(iface.values()), iface
    S8, R = phase1_states()
    info = R["H1/timeline"]["backend_info"]
    bounds, pcl = tuple(info["reach"]), info["place_clearance"]
    clearance = pcl + PLACE_TOL
    contracts = f33.contracts(bounds, pcl)
    st = {hid: S8[hid]["timeline"] for hid in HIST}
    msgs = {f"{c}/{hid}": planning_message(st[hid], c, contracts) for c, hid in RUN_ORDER}
    ck = {}
    # 6. physically identical continuation (phase 1): same 8 states in every phase 1 policy run; H1/H2 current equal
    ck["phase1_states_identical_across_policies"] = all(
        [s.model_dump(mode="json") for s in S8[hid][p]] == [s.model_dump(mode="json") for s in st[hid]] for hid in HIST for p in q1.POLICIES)
    eqc = p1.states_equal(st["H1"][-1].model_dump(mode="json"), st["H2"][-1].model_dump(mode="json"))
    ck["continuation_H1_equals_H2_exact"] = eqc[0] and eqc[1] == 0.0
    ck["continuation_red_in_T_blue_at_F_empty"] = all(
        math.dist([s[-1].objects["cube_red"].pose.x, s[-1].objects["cube_red"].pose.y], q1.T) <= 0.01 and
        math.dist([s[-1].objects["cube_blue"].pose.x, s[-1].objects["cube_blue"].pose.y], q1.F) <= 0.01 and
        s[-1].gripper.holding is None for s in st.values())
    # 2. A identical across histories
    ck["A_inputs_identical"] = msgs["A/H1"] == msgs["A/H2"]
    ck["A_has_no_answer_coordinates"] = not text_coords_near(st["H1"][-1], [q1.A["H1"], q1.A["H2"], q1.S])
    # 3. B and C carry equivalent underlying history; C derived from exactly B's states
    for hid in HIST:
        b_states = [WorldState.model_validate(x) for x in block_json(msgs[f"B/{hid}"])]
        c_tl = block_json(msgs[f"C/{hid}"])
        ck[f"B_{hid}_is_the_8_agent_visible_states"] = [s.model_dump(mode="json") for s in b_states] == [s.model_dump(mode="json") for s in st[hid]]
        ck[f"C_{hid}_equals_timeline_of_B_states"] = c_tl == json.loads(json.dumps(q1.timeline(b_states)))
        ck[f"C_{hid}_equals_phase1_timeline_representation"] = c_tl == R[f"{hid}/timeline"]["decision"]["inputs"]["representation"]
        db, dc = q1.retrieve(q1.timeline(b_states)), q1.retrieve(c_tl)
        ck[f"{hid}_both_facts_recoverable_from_B_and_C"] = db == dc and math.dist(dc["red_start"], q1.A[hid]) <= q1.CHANGE_EPS \
            and math.dist(dc["red_before_first_pick"], q1.S) <= q1.CHANGE_EPS
        a, b, c = msgs[f"A/{hid}"], msgs[f"B/{hid}"], msgs[f"C/{hid}"]
        ck[f"{hid}_templates_equal_outside_history_block"] = history_block(a) == "" and \
            b.replace(history_block(b), "", 1) == c.replace(history_block(c), "", 1) == a
        ck[f"{hid}_B_no_timeline_C_no_raw_state"] = HEAD_C not in b and HEAD_B not in c and '"gripper"' not in history_block(c)
    ck["B_C_differ_across_histories"] = msgs["B/H1"] != msgs["B/H2"] and msgs["C/H1"] != msgs["C/H2"]
    # 4. no privileged goals, answer labels or evaluation-only state
    leaks = [f"{k}: {tok!r}" for k, m in msgs.items() for tok in TOKENS if tok in m]
    ck["no_leak_tokens"] = not leaks
    ck["clarified_instruction_once_each"] = all(m.count(CLARIFIED) == 1 for m in msgs.values())
    ck["tool_list_history_independent"] = tool_schemas(q1.task_of("H1")) == tool_schemas(q1.task_of("H2")) == tool_schemas(q1.CHECK_TASK)
    # 7. safety / feasibility checks active and unchanged
    wc = f33.worker_constants()
    ck["backend_constants_match_worker"] = list(bounds) == list(wc["REACH"]) and pcl == wc["PLACE_CLEARANCE"] and clearance == 0.11
    ck["contracts_sha"] = sha(contracts.encode()).startswith(CONTRACTS_SHA_PREFIX)
    plan = lambda ops: pc.parse_plan(json.dumps({"plan": ops}))[0]  # noqa: E731
    sc = {}
    for hid in HIST:
        s = st[hid][-1]
        right = R[f"{hid}/timeline"]["decision"]["plan"]
        sc[hid] = {"phase1_timeline_plan_valid": pc.check_plan(plan(right), q1.CHECK_TASK, s, bounds=bounds, clearance=clearance)["valid"],
                   "out_of_reach": pc.check_plan(plan([q1.PK("cube_red"), q1.PX("cube_red", 0.30, 0.0), {"op": "finish"}]),
                                                 q1.CHECK_TASK, s, bounds=bounds, clearance=clearance)["failure"]["code"],
                   "clearance": pc.check_plan(plan([q1.PK("cube_red"), q1.PX("cube_red", q1.F[0] + 0.05, q1.F[1]), {"op": "finish"}]),
                                              q1.CHECK_TASK, s, bounds=bounds, clearance=clearance)["failure"]["code"]}
        sc[hid]["scorer_on_right_plan"] = score_ops(plan(right), hid, s, bounds, clearance)
    ck["checker_accepts_phase1_plan_rejects_unsafe"] = all(v["phase1_timeline_plan_valid"] and v["out_of_reach"] and v["clearance"]
                                                          for v in sc.values())
    ck["scorer_marks_phase1_plan_correct"] = all(v["scorer_on_right_plan"]["per_object"][o]["correct"] for v in sc.values()
                                                 for o in ("cube_red", "cube_blue"))
    # context headroom (F037 calibration: about 0.6 token per character of state JSON, 0.35 overall)
    est = {k: round((len(m) + len(SYSTEM_PROMPT)) * 0.40) for k, m in msgs.items()}
    ck["estimated_prompt_tokens_below_10k"] = max(est.values()) < 10000
    ck["interfaces_unchanged"] = all(interfaces_unchanged().values())
    inputs = {"run_order": RUN_ORDER, "messages": msgs, "messages_sha256": {k: sha(v.encode()) for k, v in msgs.items()},
              "system_prompt": SYSTEM_PROMPT, "system_prompt_sha256": sha(SYSTEM_PROMPT.encode()),
              "clarified_instruction": CLARIFIED, "revision_tail": {"production": pc.TAIL, "replaced_by": TAIL_CLARIFIED},
              "history_headers": {"B": HEAD_B, "C": HEAD_C}, "model": MODEL, "request": f28.REQUEST,
              "max_revisions": MAX_REVISIONS, "continuation_max_replans": 0, "agentloop_budgets": h.BUDGETS,
              "tolerances": PHYSICAL_TOLERANCES.__dict__, "reach": bounds, "clearance": clearance,
              "checker": "CHECK_TASK (object kinds only, goal empty): action feasibility only, NOT goal satisfaction",
              "outcome": "phase 1 outcome(): each cube resting within 0.03 m of its answer, gripper not holding it (privileged)",
              "answers_privileged": ANSWER, "scoring": {
                  "strict_parse": "plan_check.parse_plan (a whole-reply fence only)",
                  "destination": "final place destination per cube; x/y as given, region at its centre; correct within 0.03 m",
                  "feasibility": "check_plan on CHECK_TASK from the current state",
                  "classes": {"order": CLASS_POINTS, "points": {hid: points(hid) for hid in HIST}, "tol": q1.OUTCOME_TOL,
                              "else": "coordinate_grounding", "missing": "not_placed"},
                  "extraction_diagnostic": "first fenced block that parses as a plan, else first '{' from which a JSON object "
                                           "decodes and parses as a plan; scored the same way; recorded only, never executed or fed back"},
              "checks": ck, "safety_checks": sc, "estimated_prompt_tokens": est, "leaks": leaks, "interfaces": iface,
              "phase1_results_sha256": P1_RESULTS_SHA, "phase1_manifest_sha256": sha((P1_DIR / "manifest.json").read_bytes()),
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


# ------------------------------------------------------------------ run (the six registered episodes)

def feedback_leaks(att_list) -> list:
    out = []
    for a in att_list:
        fb = a.get("feedback")
        if not fb:
            continue
        out += [f"feedback {a['attempt']}: {tok!r}" for tok in TOKENS if tok in fb]
        own = [] if a["scored"] is None else [v["destination"] for v in a["scored"]["per_object"].values() if v["destination"]]
        body = json.loads(fb.split("\n")[1])
        for k, o in ((body.get("state_before_step") or {}).get("objects") or {}).items():
            xy = [o["pose"]["x"], o["pose"]["y"]]
            for r in (q1.A["H1"], q1.A["H2"], q1.S):
                if math.dist(xy, r) <= q1.OUTCOME_TOL and not any(math.dist(xy, d) <= q1.OUTCOME_TOL for d in own):
                    out.append(f"feedback {a['attempt']}: {k} near an answer coordinate not proposed by the model")
    return out


def run(out: Path):
    raw = (out / "inputs.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (out / "inputs.sha256").read_text().strip(), "frozen inputs changed"
    fz = json.loads(raw)
    assert fz["script_sha256"] == sha(Path(__file__).read_bytes()), "script changed since freeze"
    assert fz["source_sha256"] == {p: sha((ROOT / p).read_bytes()) for p in SRC}, "sources changed since freeze"
    assert all(interfaces_unchanged().values())
    if (out / "results.json").exists() or (out / "run").exists():
        sys.exit("run already started (each registered episode runs once)")
    S8, _ = phase1_states()
    ident = c16.identity()
    assert ident["only_difference"] and ident["same_template"] and ident["same_model_info"], ident
    srv, pre_journal = load_only_context_check()
    assert srv["all_cmd_ctx"] == [c16.NUM_CTX] and srv["all_n_ctx"] == [c16.NUM_CTX], srv
    (out / "preload_journal.log").write_text(pre_journal)
    h.MODEL = MODEL
    unload_all()
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = h.provenance("f038p2:start")
    results, all_rows, abort = [], [], None
    for c, hid in RUN_ORDER:
        rows = []
        x = episode(c, hid, out / "run" / c / hid, S8[hid]["timeline"], guarded_chat(rows), fz["messages_sha256"][f"{c}/{hid}"])
        all_rows += rows
        x["leaks"] = feedback_leaks(x["attempts"]) + ([f"message: {t!r}" for t in TOKENS if t in x["captured"]["message"]] if x["captured"] else [])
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
                                  "outcome": x["outcome_privileged"]["met"], "stop": x["follower_stopped"] and x["follower_stopped"].get("why"),
                                  "llm": x["llm"]}, default=str),
              [(p["call"], p["args"].get("object_id") or (round(p["args"].get("x", 0), 3), round(p["args"].get("y", 0), 3)), p["ok"])
               for p in x["physical"] if p["phase"] == "continuation"], flush=True)
        if x["error"] and ("differs from the frozen" in x["error"] or "differs from phase 1" in x["error"]):
            abort = f"{c}/{hid}: changed experimental input ({x['error']})"
        elif x["error"] or x["history_stopped"] or "length" in x["llm"]["finish_reasons"]:
            abort = f"{c}/{hid}: infrastructure ({x['error'] or x['history_stopped']})"
        elif x["leaks"]:
            abort = f"{c}/{hid}: information leak {x['leaks']}"
        if abort:
            print("ABORT:", abort)
            break
    unload_all()
    end = h.provenance("f038p2:end")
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
              "all_disturbances_once_on_pick_blue": all(len(x["disturbance"]["fired"]) == 1 and x["disturbance"]["fired"][0]["execute_index"] == 0
                                                        for x in results),
              "source_unchanged": {p: sha((ROOT / p).read_bytes()) for p in SRC} == fz["source_sha256"],
              "episodes_run": len(results), "abort": abort}
    (out / "calls.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in all_rows))
    (out / "results.json").write_text(json.dumps({"checks": checks, "episodes": results, "inputs_sha256": hashlib.sha256(raw).hexdigest(),
                                                  "provenance": {"start": start, "end": end}}, indent=1, default=str))
    print(json.dumps(checks, default=str))


# ------------------------------------------------------------------ selftest

def selftest():
    S8, R = phase1_states()
    out = {}
    contracts = "CONTRACTS"
    M = {(c, hid): planning_message(S8[hid]["timeline"], c, contracts) for c in CONDITIONS for hid in HIST}
    out["A_identical"] = M[("A", "H1")] == M[("A", "H2")]
    out["templates_equal"] = all(M[("B", hid)].replace(history_block(M[("B", hid)]), "", 1) == M[("A", hid)] ==
                                 M[("C", hid)].replace(history_block(M[("C", hid)]), "", 1) for hid in HIST)
    out["no_tokens"] = not [t for m in M.values() for t in TOKENS if t in m]
    s = S8["H1"]["timeline"][-1]
    bounds, cl = (-0.15, 0.15, -0.12, 0.36), 0.11
    P = lambda ops: json.dumps({"plan": ops})  # noqa: E731
    good = P([q1.PK("cube_red"), q1.PX("cube_red", 0.12, -0.07), q1.PK("cube_blue"), q1.PX("cube_blue", 0.0, -0.07), {"op": "finish"}])
    g = score_first(good, "H1", s, bounds, cl)
    out["score_correct"] = g["strict_parse"] and all(v["correct"] for v in g["scored"]["per_object"].values()) and g["scored"]["feasible"]
    g2 = score_first(good, "H2", s, bounds, cl)
    out["score_H2_red_wrong_grounding"] = g2["scored"]["per_object"]["cube_red"]["class"] == "coordinate_grounding"
    swap = P([q1.PK("cube_red"), q1.PX("cube_red", 0.0, -0.07), q1.PK("cube_blue"), q1.PX("cube_blue", 0.12, -0.07), {"op": "finish"}])
    sw = score_first(swap, "H1", s, bounds, cl)["scored"]["per_object"]
    out["classes_time"] = (sw["cube_red"]["class"], sw["cube_blue"]["class"]) == ("incorrect_time", "incorrect_time")
    ident = P([q1.PK("cube_red"), q1.PX("cube_red", 0.0, 0.08), {"op": "finish"}])
    si = score_first(ident, "H1", s, bounds, cl)["scored"]["per_object"]
    out["classes_identity_notplaced"] = (si["cube_red"]["class"], si["cube_blue"]["class"]) == ("identity", "not_placed")
    reg = P([q1.PK("cube_blue"), {"op": "place", "object_id": "cube_blue", "destination": {"region": "parking"}}, {"op": "finish"}])
    out["region_scored_at_centre"] = score_first(reg, "H1", s, bounds, cl)["scored"]["per_object"]["cube_blue"]["class"] == "identity"
    prose = "Here is the plan:\n```json\n" + good + "\n```\nDone."
    pr = score_first(prose, "H1", s, bounds, cl)
    out["prose_fails_strict_diagnostic_extracts"] = not pr["strict_parse"] and pr["extraction_diagnostic"]["method"] == "fenced_block" \
        and pr["extraction_diagnostic"]["scored"]["per_object"]["cube_red"]["correct"] and not pr["extraction_diagnostic"]["operational"]
    bare = "The plan is " + good + " and that is all."
    out["diagnostic_bare_object"] = score_first(bare, "H1", s, bounds, cl)["extraction_diagnostic"]["method"] == "first_json_object"
    out["diagnostic_none"] = score_first("no plan", "H1", s, bounds, cl)["extraction_diagnostic"]["method"] is None
    chk = pc.check_plan(pc.parse_plan(P([q1.PK("cube_red"), q1.PX("cube_red", 0.30, 0.0), {"op": "finish"}]))[0], q1.CHECK_TASK, s,
                        bounds=bounds, clearance=cl)
    fb = revision_feedback(chk, None)
    out["feedback_tail_clarified"] = fb.endswith(TAIL_CLARIFIED) and pc.TAIL not in fb and not [t for t in TOKENS if t in fb]
    fbf = revision_feedback(None, {"status": "json_invalid", "detail": "x"})
    out["format_feedback_tail_clarified"] = fbf.endswith(TAIL_CLARIFIED)
    # feedback leak check: a model-proposed answer coordinate in state_before_step is not a leak; a foreign one is
    chk2 = pc.check_plan(pc.parse_plan(good.replace("0.0, \"y\": -0.07", "0.3, \"y\": -0.07"))[0], q1.CHECK_TASK, s, bounds=bounds, clearance=cl)
    att = {"attempt": 0, "feedback": revision_feedback(chk2, None),
           "scored": score_ops(pc.parse_plan(good.replace("0.0, \"y\": -0.07", "0.3, \"y\": -0.07"))[0], "H1", s, bounds, cl)}
    out["feedback_leak_own_coordinate_ok"] = chk2["failure"] is not None and not feedback_leaks([att])
    att_bad = dict(att, scored={"per_object": {"cube_red": {"destination": [0.3, 0.3]}}})
    out["feedback_leak_positive_control"] = bool(feedback_leaks([att_bad]))
    print(json.dumps(out, indent=1))
    assert all(out.values()), out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selftest":
        selftest()
        sys.exit()
    out = ROOT / "traces" / Path(sys.argv[2]).name
    if mode == "freeze":
        freeze(out)
    elif mode == "run" and os.environ.get("F038_ALLOW") == "1":
        assert os.environ.get("ROBOT_AGENT_ROBOSUITE_PYTHON"), "set ROBOT_AGENT_ROBOSUITE_PYTHON"
        run(out)
    else:
        sys.exit("selftest | freeze <out> | F038_ALLOW=1 run <out>")
