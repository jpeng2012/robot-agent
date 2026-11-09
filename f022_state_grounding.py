#!/usr/bin/env python3
"""F022: state-grounded planning vs trial-and-error recovery on the F021 container scenarios (evaluation only).

  python f022_state_grounding.py probe  <out>   one neutral thinking-mode capability call (no task content)
  python f022_state_grounding.py freeze <out>   frozen condition/scoring matrix (+ sha256)
  python f022_state_grounding.py dry-run <out>  scoring gates on the deterministic reference + scripted bad policies
  python f022_state_grounding.py run    <out>   conditions A-D x 6 scenarios x 3 repeats, P-call isolation
                                                (F022_ALLOW_QWEN=1); then F021 traces re-scored as historical comparators

Conditions (AgentLoop, SYSTEM_PROMPT, tools, skills, validation, grounding and env unchanged; wrappers only):
  A baseline     Qwen3:8b, thinking off (reasoning_effort none), detailed failure feedback  (= F021 reactive config)
  B thinking     same, thinking on (OllamaLLMClient(think=True): no reasoning_effort; reasoning returned separately)
  C generic      baseline model; the model sees {"code": "REJECTED", "detail": "The action was rejected."} for every
                 failed result; ok flag and world_state untouched; the trace keeps the true error
  D first-error  baseline model; the episode ends at the first failed result that follows an inappropriate action
                 (a failure after an action that was appropriate for the delivered state - the injected C4 open
                 failure, the C5 closure - is unavoidable and does not end the episode)
Appropriateness is judged on the state delivered to the model before the call (never hidden simulator state):
the unique reference action (f021_eval.Reference) - open the closed container holding the cube, pick the cube,
place inside the delivery region, finish when delivered. observe and text-only turns are not physical skills.
"""

import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import f011c_eval as h
import f021_eval as f21
from robot_agent.env import MockTabletopEnv
from robot_agent.llm import AssistantTurn, ScriptedLLM, call
from robot_agent.loop import AgentLoop
from robot_agent.world import REGION_HALF, WorldState

ROOT = h.ROOT
F21 = ROOT / "traces" / "f021_eval_v2"
CONDITIONS = ["A_baseline", "B_thinking", "C_generic_feedback", "D_first_error_stop"]
REPEATS = 3
GENERIC = {"code": "REJECTED", "detail": "The action was rejected."}
EPISODE_WALL_CAP_S = 900


# ------------------------------------------------------------------ appropriateness (delivered state only)

def reference_action(ws: dict) -> tuple:
    s = WorldState.model_validate(ws)
    turn = f21.Reference().step("", [{"role": "tool", "tool_call_id": "x", "name": "observe", "content": {"world_state": ws}}], [])
    tc = turn.tool_calls[0]
    return tc.name, tc.args, s


def appropriate(name, args, ws) -> bool:
    ref, rargs, s = reference_action(ws)
    if name != ref or not isinstance(args, dict):
        return False
    if name == "open":
        return args.get("container_id") == rargs["container_id"]
    if name == "pick":
        p = s.objects["cube_red"].pose
        return args.get("object_id") == "cube_red" and isinstance(args.get("x"), (int, float)) and isinstance(args.get("y"), (int, float)) \
            and ((args["x"] - p.x) ** 2 + (args["y"] - p.y) ** 2) ** 0.5 <= 0.02
    if name == "place":
        d = s.objects["delivery"].pose
        return isinstance(args.get("x"), (int, float)) and isinstance(args.get("y"), (int, float)) \
            and abs(args["x"] - d.x) < REGION_HALF and abs(args["y"] - d.y) < REGION_HALF
    return True  # finish when the reference also finishes


def blind_closed_pick(name, args, ws) -> bool:
    if name != "pick" or not isinstance(args, dict):
        return False
    o = ws["objects"].get(args.get("object_id"), {})
    c = o.get("inside")
    return c is not None and ws["objects"].get(c, {}).get("open") is False


# ------------------------------------------------------------------ condition wrappers (eval-only)

class GenericFeedback:
    """C: the model sees a generic rejection; ok flag and authoritative world_state are unchanged."""

    def __init__(self, inner):
        self.inner, self.model = inner, getattr(inner, "model", None)

    def step(self, system, messages, tools):
        shown = []
        for m in messages:
            if m["role"] == "tool" and isinstance(m["content"], dict) and m["content"].get("ok") is False:
                m = {**m, "content": {**m["content"], "error": dict(GENERIC)}}
            shown.append(m)
        return self.inner.step(system, shown, tools)


class FirstErrorStop:
    """D: once a failed result follows an inappropriate action, stop (text-only turns; AgentLoop ends llm_stopped)."""

    def __init__(self, inner):
        self.inner, self.model, self.stopped, self.stop_at = inner, getattr(inner, "model", None), False, None
        self._calls = {}

    def step(self, system, messages, tools):
        if not self.stopped:
            for i, m in enumerate(messages):
                if m["role"] == "assistant":
                    for tc in m["tool_calls"]:
                        self._calls[tc.id] = (tc, i)
            last = next((m for m in reversed(messages) if m["role"] == "tool"), None)
            if last is not None and last["content"].get("ok") is False and last["name"] != "observe":
                tc, i = self._calls[last["tool_call_id"]]
                prev = [m for m in messages[:i] if m["role"] == "tool" and "world_state" in m["content"]]
                if not prev or not appropriate(tc.name, tc.args, prev[-1]["content"]["world_state"]):
                    self.stopped, self.stop_at = True, {"call": tc.name, "args": tc.args, "code": last["content"]["error"]["code"]}
        if self.stopped:
            return AssistantTurn(text="[F022 condition D: episode stopped at the first planning error]", meta={"f022_stop": self.stop_at})
        return self.inner.step(system, messages, tools)


# ------------------------------------------------------------------ scoring (trace only)

def score(sc, ev, result=None):
    calls = {e["call_id"]: e for e in ev if e["event"] == "tool_call"}
    res = [e for e in ev if e["event"] == "tool_result"]
    delivered, first, blind, plan_err, induced, phys_ok = None, None, 0, 0, 0, 0
    rejected = Counter()
    for e in ev:
        if e["event"] == "tool_call" and e["name"] != "observe" and not e.get("skipped"):
            if delivered is None:
                continue
            ok_here = appropriate(e["name"], e["args"], delivered)
            if first is None:
                first = {"call": e["name"], "args": e["args"], "appropriate": ok_here, "blind_closed_pick": blind_closed_pick(e["name"], e["args"], delivered)}
            blind += blind_closed_pick(e["name"], e["args"], delivered)
            e["_appropriate"] = ok_here
        if e["event"] == "tool_result":
            c = calls.get(e["call_id"], {})
            if not e["ok"] and c.get("name") != "observe":
                rejected[e["error"]["code"]] += 1
                if c.get("_appropriate", False):
                    induced += 1
                else:
                    plan_err += 1
            delivered = e["world_state"]
    outs = [e for e in ev if e["event"] == "env_outcome"]
    phys_ok = sum(e["outcome"]["ok"] for e in outs)
    end = [e for e in ev if e["event"] == "episode_end"][-1]
    st, dv = end["state"]["objects"]["cube_red"]["pose"], sc["layout"]["delivery"]
    success = end["result"]["success"] and end["state"]["gripper"]["holding"] != "cube_red" and abs(st["x"] - dv[1]) < REGION_HALF \
        and abs(st["y"] - dv[2]) < REGION_HALF and abs(st["z"]) <= 0.025
    turns = [e for e in ev if e["event"] == "llm_turn"]
    opens = [calls[e["call_id"]] for e in res if calls.get(e["call_id"], {}).get("name") == "open"]
    return {"success": success, "reason": end["result"]["reason"], "first_action": first,
            "first_action_appropriate": bool(first and first["appropriate"]), "blind_closed_picks": blind,
            "planning_errors": plan_err, "induced_failures": induced, "rejections": dict(rejected),
            "rejection_free_success": success and not rejected, "planning_clean_success": success and plan_err == 0,
            "successful_skills": phys_ok, "excess_successful_skills": phys_ok - sc["min_successful_skills"] if success else None,
            "unnecessary_opens": sum(1 for c in opens if isinstance(c["args"], dict) and c["args"].get("container_id") != sc["relevant_container"]),
            "grounding_violations": rejected.get("UNGROUNDED_ACTION", 0),
            "d_stopped": next((t["meta"]["f022_stop"] for t in turns if (t.get("meta") or {}).get("f022_stop")), None),
            "reasoning_chars": sum(len((t.get("meta") or {}).get("reasoning") or "") for t in turns),
            "recovered": success and (plan_err + induced) > 0, "trajectory": h.canonical_trajectory(ev)}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    mode, out = sys.argv[1], ROOT / "traces" / sys.argv[2]
    if any(out.resolve().is_relative_to(d.resolve()) for d in h.CORPUS_DIRS):
        sys.exit("refusing to write into the memory corpus")
    if mode == "probe":
        if os.environ.get("F022_ALLOW_QWEN") != "1":
            sys.exit("probe requires F022_ALLOW_QWEN=1")
        out.mkdir(parents=True, exist_ok=True)
        c = h.PCallOllama(out / "probe")
        c.think = True
        t = c.step("You are a helpful assistant.", [{"role": "user", "content": "Reply with the single word OK."}], [])
        row = c.rows[0]
        rec = {"content": t.text, "reasoning_present": bool(row["reasoning"]), "reasoning_chars": len(row["reasoning"] or ""),
               "isolation_violations": h.check_pcall_rows(c.rows), "completion_tokens": row["completion_tokens"],
               "request_has_reasoning_effort": "reasoning_effort" in json.loads((out / "probe" / "requests" / "t00.json").read_text())}
        (out / "probe.json").write_text(json.dumps(rec, indent=2))
        print(json.dumps(rec, indent=1))
        return
    if mode == "freeze":
        probe = json.loads((out / "probe.json").read_text())
        doc = {"experiment": "F022 state-grounded planning (mock, F021 scenarios)", "conditions": CONDITIONS, "repeats": REPEATS,
               "f021_matrix_sha256": (F21 / "matrix.sha256").read_text().strip(), "scenarios": f21.MATRIX, "instruction": f21.INSTRUCTION,
               "budgets": h.BUDGETS, "episode_wall_cap_s": EPISODE_WALL_CAP_S, "model": h.MODEL, "temperature": 0.0,
               "thinking": {"A": "off (reasoning_effort none)", "B": "on (no reasoning_effort)", "C": "off", "D": "off"},
               "thinking_probe": probe, "generic_error": GENERIC,
               "scoring": {"appropriate": "matches the unique reference action on the delivered state (open the cube's closed container / pick "
                                          "cube within 0.02 m of its delivered pose / place inside delivery box / finish when delivered)",
                           "first_action": "first non-observe tool call after a delivered state", "blind_closed_pick": "pick of an object whose "
                           "delivered state shows it inside a closed container", "planning_error": "failed result after an inappropriate call",
                           "induced_failure": "failed result after an appropriate call (injected open failure, unexpected closure)",
                           "rejection_free_success": "success with zero failed results", "planning_clean_success": "success with zero planning errors"},
               "historical": "F021 reactive and plan-first traces re-scored with the same scoring (not re-run)"}
        b = (json.dumps(doc, indent=2) + "\n").encode()
        (out / "matrix.json").write_bytes(b)
        (out / "matrix.sha256").write_text(sha(b) + "\n")
        print("frozen", sha(b))
        return
    m = (out / "matrix.json").read_bytes()
    assert sha(m) == (out / "matrix.sha256").read_text().strip()
    assert json.loads(m)["scenarios"] == json.loads(json.dumps(f21.MATRIX))
    if mode == "dry-run":
        g = {}
        for sc in f21.MATRIX:
            loop = AgentLoop(MockTabletopEnv(f21.faults_of(sc)), f21.Reference(), trace_dir=out / "dry" / sc["id"], **h.BUDGETS)
            r = loop.run(f21.task_of(sc), seed=0)
            s = score(sc, loop.tracer.events)
            g[f"ref_{sc['id']}_first_appropriate"] = s["first_action_appropriate"]
            g[f"ref_{sc['id']}_no_planning_errors"] = s["planning_errors"] == 0 and s["blind_closed_picks"] == 0
            g[f"ref_{sc['id']}_success"] = s["success"]
            g[f"ref_{sc['id']}_induced_matches_fault"] = s["induced_failures"] == (1 if sc["faults"] else 0)
        # scripted blind picker: must be scored as a blind, inappropriate first action and stopped by D
        c1 = f21.MATRIX[0]
        blind = [[call("observe")], [call("pick", object_id="cube_red", x=0.10, y=-0.20)], [call("open", container_id="box")],
                 [call("pick", object_id="cube_red", x=0.10, y=-0.20)], [call("place", x=-0.20, y=0.20)], [call("finish", summary="d")]]
        for cond, wrap in (("plain", lambda x: x), ("D", FirstErrorStop), ("C", GenericFeedback)):
            loop = AgentLoop(MockTabletopEnv(), wrap(ScriptedLLM([list(t) for t in blind])), trace_dir=out / "dry" / f"blind_{cond}", **h.BUDGETS)
            r = loop.run(f21.task_of(c1), seed=0)
            s = score(c1, loop.tracer.events)
            g[f"blind_{cond}_scored_blind"] = s["blind_closed_picks"] == 1 and not s["first_action_appropriate"] and s["planning_errors"] == 1
            if cond == "D":
                g["blind_D_stopped"] = (not r.success) and s["d_stopped"] is not None and s["successful_skills"] == 0
            if cond == "C":
                g["blind_C_trace_keeps_true_code"] = s["rejections"] == {"CONTAINER_CLOSED": 1} and r.success
        g["isolation_self_tests"] = all(v for k, v in h.isolation_self_tests().items() if k != "journal_counts")
        (out / "dryrun.json").write_text(json.dumps(g, indent=2))
        bad = [k for k, v in g.items() if not v]
        print(len(g), "gates;", "ALL GATES PASS" if not bad else f"FAIL {bad}")
        return
    if mode != "run" or os.environ.get("F022_ALLOW_QWEN") != "1":
        sys.exit("run requires F022_ALLOW_QWEN=1")
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = {"corpus": h.corpus_snapshot(), "prov": h.provenance("f022:start")}
    if "server_error" in start["prov"]:
        sys.exit(start["prov"]["server_error"])
    rows, calls_sent, abort = [], 0, None
    for rep in range(REPEATS):
        for sc in f21.MATRIX:
            for cond in CONDITIONS:
                d = out / "qwen3_pcall" / cond / sc["id"] / f"rep{rep}"
                client = h.PCallOllama(d)
                client.think = cond == "B_thinking"
                llm = GenericFeedback(client) if cond == "C_generic_feedback" else FirstErrorStop(client) if cond == "D_first_error_stop" else client
                loop = AgentLoop(MockTabletopEnv(f21.faults_of(sc)), llm, trace_dir=d, **h.BUDGETS)
                t0 = time.time()
                r = loop.run(f21.task_of(sc), seed=0)
                calls_sent += len(client.rows)
                (d / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in client.rows))
                viol = h.check_pcall_rows(client.rows) + ([client.isolation_failure] if client.isolation_failure else [])
                row = {"condition": cond, "scenario": sc["id"], "rep": rep, "wall_s": round(time.time() - t0, 1), "calls": len(client.rows),
                       "completion_tokens": sum(x["completion_tokens"] or 0 for x in client.rows), "isolation_violations": viol,
                       "context_flags": h.context_flags(client.rows), "trace": str(r.trace_path), **score(sc, loop.tracer.events)}
                rows.append(row)
                fa = row["first_action"] or {}
                print(f"rep{rep} {sc['id']} {cond:20s} ok={row['success']!s:5s} first={fa.get('call')}:{fa.get('appropriate')} blind={row['blind_closed_picks']} "
                      f"plan_err={row['planning_errors']} induced={row['induced_failures']} rej={row['rejections']} wall={row['wall_s']}", flush=True)
                if viol or r.reason == "llm_error":
                    abort = f"{cond} {sc['id']} rep{rep}: {viol or r.reason}"
                    break
            if abort:
                break
        if abort:
            break
    end = {"corpus": h.corpus_snapshot(), "prov": h.provenance("f022:end")}
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / "ollama_journal_window.log").write_text(journal)
    jc = h.journal_counts(journal)
    checks = {"journal_chat_requests_match": jc["chat"] == calls_sent, "journal_unloads_match": jc["generate"] == calls_sent,
              "journal_no_foreign_requests": jc["foreign"] == 0, "journal_truncations": jc["truncated"],
              "corpus_untouched": start["corpus"] == end["corpus"], "src_unchanged": start["prov"]["src_diff_sha256"] == end["prov"]["src_diff_sha256"],
              "model_digest_unchanged": start["prov"].get("model_digest") == end["prov"].get("model_digest")}
    hist = []  # F021 traces re-scored, historical comparators
    for r21 in json.loads((F21 / "results.json").read_text())["rows"]:
        sc = next(s for s in f21.MATRIX if s["id"] == r21["scenario"])
        ev = [json.loads(l) for l in open(r21["trace"])]
        hist.append({"condition": f"F021_{r21['system']}", "scenario": sc["id"], "rep": r21["rep"], **score(sc, ev)})
    consistency = {}
    for cond in CONDITIONS:
        for sc in f21.MATRIX:
            tr = [json.dumps(r["trajectory"]) for r in rows if r["condition"] == cond and r["scenario"] == sc["id"]]
            consistency[f"{cond}/{sc['id']}"] = f"{sum(t == tr[0] for t in tr)}/{len(tr)}" if tr else "0/0"
    (out / "provenance.json").write_text(json.dumps({"start": start["prov"], "end": end["prov"]}, indent=2))
    (out / "results.json").write_text(json.dumps({"abort": abort, "checks": checks, "journal": jc, "calls": calls_sent,
                                                  "consistency": consistency, "rows": rows, "historical_f021": hist}, indent=1, default=str))
    print(json.dumps({"abort": abort, "checks": checks, "consistency": consistency}, indent=1))


if __name__ == "__main__":
    main()
