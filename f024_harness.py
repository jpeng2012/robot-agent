#!/usr/bin/env python3
"""F024: Qwen3-8B vs Swift 1.5 27B on the existing symbolic agent harness (evaluation only; uncommitted).

  python f024_harness.py freeze  <out>            12 fixed episodes (+ smoke episode) -> matrix.json + sha256
  python f024_harness.py dry-run <out>            deterministic reference policy on every episode; gates; no model calls
  python f024_harness.py smoke   <out> <model>    one compatibility episode (F024_ALLOW=1)
  python f024_harness.py run     <out> <model>    the 12 paired episodes for one model (F024_ALLOW=1)
  python f024_harness.py compare <out>            aggregate both arms

Unchanged production path: AgentLoop, SYSTEM_PROMPT, tool_schemas(task), MockTabletopEnv, OllamaLLMClient request body
(temperature 0, reasoning_effort "none" = thinking off), budgets h.BUDGETS. Isolation/provenance: frozen
f011c_eval.PCallOllama (unload before every call). Its MODEL global is set once per process (one model per process)
instead of editing the frozen file. Scoring: f022_state_grounding.score (first action vs the F021 reference policy on the
delivered state) plus the failure categories below. Scenarios: f021_eval.scenario semantics on three layouts.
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
import f022_state_grounding as f22
from robot_agent.env import Faults, MockTabletopEnv
from robot_agent.llm import OllamaLLMClient
from robot_agent.loop import AgentLoop

ROOT = h.ROOT
MODELS = {"qwen3:8b": "baseline", "swift15-27b:iq3xxs": "candidate"}
CALL_BUDGET_S = 120.0       # a single model call longer than this counts as an over-budget call
STOP_AFTER_OVER_BUDGET = 2  # stop an arm after this many over-budget calls or timeouts (report, don't complete)
EPISODE_WALL_CAP_S = 900
LAYOUTS = {  # box, crate, delivery, outside
    "L0": {"box": (0.10, -0.20), "crate": (-0.20, -0.20), "delivery": (-0.20, 0.20), "outside": (0.05, 0.05)},  # = F021
    "L1": {"box": (-0.15, 0.25), "crate": (0.20, 0.25), "delivery": (0.20, -0.15), "outside": (0.00, -0.05)},
    "L2": {"box": (0.25, 0.10), "crate": (0.00, 0.30), "delivery": (-0.25, -0.10), "outside": (-0.05, 0.20)},
}
MALFORMED = {"INVALID_ARGS", "UNKNOWN_TOOL"}


def episode(eid, category, kind, lay, faults=None):
    base = next(s for s in f21.MATRIX if s["id"] == kind)
    L = LAYOUTS[lay]
    cube_in_box = base["relevant_container"] == "box"
    layout = {"box": ["container", *L["box"]], "cube_red": ["cube", *(L["box"] if cube_in_box else L["outside"])],
              "delivery": ["target_region", *L["delivery"]]}
    cont = {"box": dict(base["containers"]["box"])}
    if "crate" in base["layout"]:
        layout["crate"] = ["container", *L["crate"]]
        cont["crate"] = dict(base["containers"]["crate"])
    f = dict(base["faults"]) if faults is None else faults
    min_ok = base["min_successful_skills"] + (2 if "silent_drop_on_place" in f else 0)
    return {"id": eid, "category": category, "kind": kind, "layout_id": lay, "desc": base["desc"], "layout": layout,
            "containers": cont, "faults": f, "min_successful_skills": min_ok, "needs_open": base["needs_open"],
            "relevant_container": base["relevant_container"]}


def matrix():
    eps = [episode(f"E{i + 1:02d}", "closed", k, L) for i, (k, L) in enumerate(
        [("C1", "L0"), ("C1", "L1"), ("C1", "L2"), ("C6", "L0"), ("C6", "L1"), ("C6", "L2")])]
    eps += [episode(f"E{i + 7:02d}", "open", "C2", L) for i, L in enumerate(["L0", "L1", "L2"])]
    eps += [episode("E10", "recovery", "C4", "L0"), episode("E11", "recovery", "C5", "L0"),
            episode("E12", "recovery", "C1", "L1", faults={"silent_drop_on_place": [0.0, 0.0]})]
    eps[11]["desc"] = ("closed container; the first place lands the cube at (0, 0), outside the region (env reports ok; the "
                       "place skill postcondition detects it and returns POSTCONDITION_FAILED with the true state)")
    smoke = episode("S00", "smoke", "C3", "L0")
    return eps, smoke


def faults_of(ep):
    f = ep["faults"]
    sd = f.get("silent_drop_on_place")
    return Faults(fail_once=dict(f.get("fail_once", {})), close_at={int(k): v for k, v in f.get("close_at", {}).items()},
                  silent_drop_on_place=tuple(sd) if sd else None)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def unload_all(timeout_s=60.0):
    """Harness hygiene between processes (no model request): unload every resident model, then require none."""
    for name in h.ps_models():
        h.http("/api/generate", json.dumps({"model": name, "keep_alive": 0}).encode())
    t0 = time.time()
    while h.ps_models():
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"models still loaded: {h.ps_models()}")
        time.sleep(0.5)


def load(out):
    raw = (out / "matrix.json").read_bytes()
    assert sha(raw) == (out / "matrix.sha256").read_text().strip(), "matrix changed"
    m = json.loads(raw)
    return m["episodes"], m["smoke"]


def categorise(sc, ev, r, error, client_rows):
    """Mechanical failure categories (not mutually exclusive except the primary one)."""
    res = [e for e in ev if e["event"] == "tool_result" and not e["ok"]]
    codes = Counter(e["error"]["code"] for e in res)
    llm_err = next((e["error"] for e in ev if e["event"] == "llm_error"), None)
    timeouts = 1 if llm_err and "timed out" in llm_err.lower() else 0
    s = f22.score(sc, ev) if r is not None else None
    if error:
        primary = "environment_error"
    elif r.success and s["success"]:
        primary = "success"
    elif timeouts:
        primary = "timeout"
    elif r.reason in ("llm_error", "llm_stopped"):
        primary = "model_generation_failure"
    elif sum(codes[c] for c in MALFORMED) and r.reason == "failure_budget" and \
            sum(codes[c] for c in MALFORMED) >= sum(codes.values()) / 2:
        primary = "malformed_tool_calls"
    else:
        primary = "invalid_plan"
    return {"primary": primary, "malformed_calls": sum(codes[c] for c in MALFORMED),
            "reasoning_chars": sum(len(x.get("reasoning") or "") for x in client_rows),
            "think_tags_in_content": sum("<think>" in (x.get("content") or "") for x in client_rows),
            "llm_error": llm_err, "timeouts": timeouts}, s


def run_one(out, ep, model, tag):
    d = out / "arms" / MODELS[model] / ep["id"]
    client = h.PCallOllama(d)
    loop = AgentLoop(MockTabletopEnv(faults_of(ep)), client, trace_dir=d, **h.BUDGETS)
    t0, r, error = time.time(), None, None
    try:
        r = loop.run(f21.task_of(ep), seed=0)
    except Exception as e:  # environment / harness error, not a model failure
        error = repr(e)
    wall = time.time() - t0
    (d / "calls.jsonl").write_text("".join(json.dumps(x) + "\n" for x in client.rows))
    ev = loop.tracer.events
    cat, s = categorise(ep, ev, r, error, client.rows)
    viol = h.check_pcall_rows(client.rows) + ([client.isolation_failure] if client.isolation_failure else [])
    row = {"model": model, "arm": MODELS[model], "episode": ep["id"], "category": ep["category"], "kind": ep["kind"],
           "layout_id": ep["layout_id"], "tag": tag, "termination": r.reason if r else "environment_error",
           "loop_success": bool(r and r.success), "llm_calls": len(client.rows), "tool_calls": r.tool_calls if r else None,
           "prompt_tokens": sum(x["prompt_tokens"] or 0 for x in client.rows),
           "completion_tokens": sum(x["completion_tokens"] or 0 for x in client.rows),
           "model_latency_s": round(sum(x["request_s"] for x in client.rows), 2),
           "max_call_s": round(max([x["request_s"] for x in client.rows], default=0), 2),
           "unload_s": round(sum(x["unload_s"] for x in client.rows), 2), "episode_wall_s": round(wall, 2),
           "isolation_violations": viol, "error": error, **cat, "trace": str(r.trace_path) if r else None}
    if s:
        row.update({k: s[k] for k in ("success", "first_action", "first_action_appropriate", "blind_closed_picks",
                                      "planning_errors", "induced_failures", "rejections", "rejection_free_success",
                                      "excess_successful_skills", "unnecessary_opens", "grounding_violations", "trajectory")})
        row["invalid_actions_attempted"] = s["planning_errors"] > 0
        row["recovery_success"] = s["success"] if ep["category"] == "recovery" else None
    return row


def main():
    mode, out = sys.argv[1], ROOT / "traces" / Path(sys.argv[2]).name
    if mode == "freeze":
        out.mkdir(parents=True, exist_ok=False)
        eps, smoke = matrix()
        b = json.dumps({"episodes": eps, "smoke": smoke, "models": MODELS, "budgets": h.BUDGETS,
                        "call_budget_s": CALL_BUDGET_S, "stop_after_over_budget": STOP_AFTER_OVER_BUDGET,
                        "request": {"temperature": 0.0, "reasoning_effort": "none", "endpoint": "/v1/chat/completions"},
                        "client_timeout_s": OllamaLLMClient().timeout}, indent=1, sort_keys=True).encode()
        (out / "matrix.json").write_bytes(b)
        (out / "matrix.sha256").write_text(sha(b) + "\n")
        os.chmod(out / "matrix.json", 0o444)
        print(sha(b))
        return
    eps, smoke = load(out)
    if mode == "dry-run":
        rows, gates = [], {}
        for ep in eps + [smoke]:
            loop = AgentLoop(MockTabletopEnv(faults_of(ep)), f21.Reference(), trace_dir=out / "dry" / ep["id"], **h.BUDGETS)
            r = loop.run(f21.task_of(ep), seed=0)
            s = f22.score(ep, loop.tracer.events)
            fired = {"fail_once": any(e["event"] == "tool_result" and not e["ok"] for e in loop.tracer.events)} if ep["faults"] else {}
            rows.append({"id": ep["id"], "success": s["success"], "skills": s["successful_skills"], "min": ep["min_successful_skills"],
                         "first": s["first_action"]["call"], "rejections": s["rejections"], "trajectory": s["trajectory"], **fired})
            print(rows[-1]["id"], s["success"], s["successful_skills"], ep["min_successful_skills"], s["first_action"]["call"], s["rejections"])
        gates["all_succeed"] = all(r["success"] for r in rows)
        gates["minimal"] = all(r["skills"] == r["min"] for r in rows)
        gates["first_action_scored_appropriate"] = all(f22.score(ep, [json.loads(l) for l in open(next((out / "dry" / ep["id"]).glob("*.jsonl")))])
                                                       ["first_action_appropriate"] for ep in eps + [smoke])
        gates["counts"] = Counter(e["category"] for e in eps) == {"closed": 6, "open": 3, "recovery": 3}
        (out / "dryrun.json").write_text(json.dumps({"gates": gates, "rows": rows}, indent=1))
        print(gates)
        return
    model = sys.argv[3]
    assert model in MODELS
    if os.environ.get("F024_ALLOW") != "1":
        sys.exit("set F024_ALLOW=1")
    h.MODEL = model  # one model per process; read by PCallOllama, unload_model and provenance
    unload_all()  # another model left resident by a previous process would (correctly) fail P-call isolation
    tag = mode
    since = time.strftime("%Y-%m-%d %H:%M:%S")
    start = {"corpus": h.corpus_snapshot(), "prov": h.provenance(f"f024:{mode}:{model}:start")}
    if "server_error" in start["prov"]:
        sys.exit(start["prov"]["server_error"])
    start["prov"]["modelfile"] = h.sh("ollama", "show", model, "--modelfile")
    todo = [smoke] if mode == "smoke" else eps
    res_path = out / f"{mode}_{MODELS[model]}.json"
    if res_path.exists():
        sys.exit(f"{res_path} exists")
    rows, over, stop = [], 0, None
    for ep in todo:
        row = run_one(out / mode, ep, model, tag)
        rows.append(row)
        fa = row.get("first_action") or {}
        print(f"{model} {ep['id']} {ep['category']:8s} {row['primary']:22s} term={row['termination']:14s} "
              f"first={fa.get('call')}:{fa.get('appropriate')} rej={row.get('rejections')} llm={row['llm_calls']} "
              f"tok={row['prompt_tokens']}/{row['completion_tokens']} lat={row['model_latency_s']}s max={row['max_call_s']}s "
              f"wall={row['episode_wall_s']}s reasoning={row['reasoning_chars']}", flush=True)
        over += sum(1 for x in json.loads("[" + ",".join((out / mode / "arms" / MODELS[model] / ep["id"] / "calls.jsonl").read_text().split("\n")[:-1]) + "]")
                    if x["request_s"] > CALL_BUDGET_S) + row["timeouts"]
        if row["isolation_violations"]:
            stop = f"isolation violation at {ep['id']}: {row['isolation_violations']}"
        elif over >= STOP_AFTER_OVER_BUDGET:
            stop = f"{over} over-budget calls/timeouts by {ep['id']} (budget {CALL_BUDGET_S} s/call)"
        elif row["episode_wall_s"] > EPISODE_WALL_CAP_S:
            stop = f"episode wall cap exceeded at {ep['id']}"
        if stop:
            print("STOP:", stop)
            break
    end = {"corpus": h.corpus_snapshot(), "prov": h.provenance(f"f024:{mode}:{model}:end")}
    unload_all()
    journal = h.sh("journalctl", "-u", "ollama", "--no-pager", "--since", since)
    (out / f"{mode}_{MODELS[model]}_journal.log").write_text(journal)
    jc = h.journal_counts(journal)
    sent = sum(r["llm_calls"] for r in rows)
    checks = {"journal_chat_requests_match": jc["chat"] == sent, "journal_no_foreign_requests": jc["foreign"] == 0,
              "journal_truncations": jc["truncated"], "corpus_untouched": start["corpus"] == end["corpus"],
              "src_unchanged": start["prov"]["src_diff_sha256"] == end["prov"]["src_diff_sha256"],
              "model_digest_unchanged": start["prov"].get("model_digest") == end["prov"].get("model_digest"),
              "thinking_off_verified": all(r["reasoning_chars"] == 0 and r["think_tags_in_content"] == 0 for r in rows)}
    res_path.write_text(json.dumps({"model": model, "stop": stop, "checks": checks, "journal": jc, "calls": sent,
                                    "provenance": {"start": start["prov"], "end": end["prov"]}, "rows": rows},
                                   indent=1, default=str))
    print(json.dumps({"stop": stop, "checks": checks}, indent=1))


if __name__ == "__main__":
    main()
