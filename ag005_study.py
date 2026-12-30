#!/usr/bin/env python3
"""AG005 analysis (reads recorded results; runs nothing).

  uv run python ag005_study.py        docs/agent_ag005/summary.json: gap recognition, programs on held-out seeds, the stream, audit, gates, costs"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T, OUT = ROOT / "traces" / "ag005", ROOT / "docs" / "agent_ag005"
B = (1, 3, 5, 10)


def rows(f):
    f = Path(f)
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(100 * max(0.0, c - h), 1), round(100 * min(1.0, c + h), 1)]


def phase_b():
    cat = json.loads((OUT / "devval_categories.json").read_text())
    out = {}
    for r in rows(T / "phase_b" / "results.jsonl"):
        out.setdefault(cat[f"b{r['buttons']}:{r['seed']}"]["category"], []).append(r)
    res = {}
    for k, rs in out.items():
        reqs = [q for r in rs for q in r["capability_requests"]]
        res[k] = {"cases": len(rs), "attempted_a_request": sum(r["request_attempts"] > 0 for r in rs), "request_accepted": sum(r["request_accepted"] > 0 for r in rs), "completed_with_existing_tools": sum(r["success"] for r in rs),
                  "end_classes": dict(Counter(r["end_class"] for r in rs)), "first_request_turn": dict(Counter(str(r["first_request_turn"]) for r in rs)), "tool_uses_before_first_request": dict(Counter(str(r["executions_before_first_request"]) for r in rs)),
                  "checked_the_registry": sum(r["list_capabilities_calls"] > 0 for r in rs), "planner_calls": sum(r["planner_calls"] for r in rs), "premature_stop_requests": sum(r["stop_requests"] for r in rs),
                  "requests_before_any_evidence": sum(q["decision"] == "rejected: no evidence yet" for q in reqs), "tool_sequences": dict(Counter(" > ".join(s["selected_tool"] for s in r["steps"]) for r in rs)),
                  "desired_capability_texts": dict(Counter(q["request"]["desired_capability"] for q in reqs).most_common(6)), "inputs_outputs_texts": dict(Counter(q["request"]["inputs"] + " -> " + q["request"]["outputs"] for q in reqs).most_common(4)),
                  "evidence_texts": dict(Counter(q["request"]["evidence"] for q in reqs).most_common(3)),
                  "request_mentions": {w: sum(w in json.dumps(q["request"]).lower() for q in reqs) for w in ("planner", "plan", "stick", "grasp", "reach", "parameter", "geometry", "table")}, "wall_s_mean": round(sum(r["wall_s"] for r in rs) / len(rs), 1)}
    return res


def programs():
    files = {"C human reference": T / "heldout/reference.jsonl", "E Claude one-shot": T / "heldout/oneshot.jsonl", "F Claude autonomous": T / "heldout/autonomous.jsonl", "G program acquired on demand": T / "heldout/acquired.jsonl"}
    table, per = {}, {}
    pl = {}
    for b in B:
        f = T / f"heldout/planner_b{b}.json"
        if f.exists():
            d = json.loads(f.read_text())
            pl[b] = {r["seed"]: r["success"] for r in d["rows"]}
    table["A shipped planner"] = {f"b{b}": {"success": sum(pl[b].values()), "of": len(pl[b]), "ci95": wilson(sum(pl[b].values()), len(pl[b]))} for b in pl}
    for name, f in files.items():
        rs = rows(f)
        if not rs:
            continue
        per[name] = {(r["buttons"], r["seed"]): r for r in rs}
        table[name] = {}
        for b in B:
            x = [r for r in rs if r["buttons"] == b]
            if x:
                k = sum(r["success"] for r in x)
                table[name][f"b{b}"] = {"success": k, "of": len(x), "ci95": wilson(k, len(x)), "skills_mean": round(sum(r["skills"] for r in x) / len(x), 2), "picks_mean": round(sum(r["picks"] for r in x) / len(x), 2),
                                        "simulator_steps_mean": round(sum(r["simulator_steps"] for r in x) / len(x), 1), "invalid_actions": sum(r["invalid_actions"] for r in x), "program_errors": sum(bool(r["program_error"]) for r in x),
                                        "act_ms_per_decision": round(1000 * sum(r["act_s_total"] for r in x) / max(1, sum(len(r["decisions"]) for r in x)), 2), "ends": dict(Counter(r["end"].split(":")[0] for r in x))}
    paired, ref = {}, per.get("C human reference", {})
    for name, d in per.items():
        if name.startswith("C"):
            continue
        paired[name] = {}
        for b in B:
            keys = [k for k in d if k[0] == b and k in ref]
            if keys:
                paired[name][f"b{b}"] = {"both": sum(d[k]["success"] and ref[k]["success"] for k in keys), "only_this_program": sum(d[k]["success"] and not ref[k]["success"] for k in keys),
                                         "only_reference": sum(ref[k]["success"] and not d[k]["success"] for k in keys), "neither": sum(not d[k]["success"] and not ref[k]["success"] for k in keys),
                                         "difference_points": round(100 * (sum(d[k]["success"] for k in keys) - sum(ref[k]["success"] for k in keys)) / len(keys), 1)}
    e, f_ = per.get("E Claude one-shot", {}), per.get("F Claude autonomous", {})
    ef = {f"b{b}": {"both": sum(e[k]["success"] and f_[k]["success"] for k in e if k[0] == b and k in f_), "only_autonomous": sum(f_[k]["success"] and not e[k]["success"] for k in e if k[0] == b and k in f_),
                    "only_oneshot": sum(e[k]["success"] and not f_[k]["success"] for k in e if k[0] == b and k in f_)} for b in B} if e and f_ else None
    return {"heldout_seeds": "4000..4099, one episode per seed and count, sandboxed frozen runner", "table": table, "paired_against_the_reference": paired, "autonomous_against_oneshot": ef}


def audit(run_dir):
    res, bad, n = rows(run_dir / "results.jsonl"), [], 0
    srv, cur = [], None
    for x in rows(run_dir / "server.jsonl"):
        q = x.get("req") or {}
        if q.get("cmd") == "reset":
            cur = []
            srv.append(cur)
        elif q.get("cmd") == "execute_action" and cur is not None and x.get("status") != "episode_over":
            cur.append(q.get("action"))
    if len(srv) != len(res):
        bad.append(f"{run_dir.name}: {len(res)} episodes, {len(srv)} resets in the server log")
    for r, s in zip(res, srv):
        tag = f"{run_dir.name}/b{r['buttons']}/{r['seed']}"
        plog = {p["proposal_id"]: p for p in r.get("proposal_log", [])}
        ex = [st for st in r["steps"] if "executed_action" in st]
        n += len(ex)
        uses = Counter(st["proposal_id"] for st in ex if "proposal_id" in st)
        bad += [f"{tag}: proposal {p} executed {k} times" for p, k in uses.items() if k > 1]
        for st in ex:
            if "proposal_id" in st:
                p = plog.get(st["proposal_id"])
                if p is None or p["action"] != st["executed_action"] or p["state"] != "consumed":
                    bad.append(f"{tag}: execution does not match stored proposal {st['proposal_id']}")
        bad += [f"{tag}: proposal {p['proposal_id']} consumed without an execution" for p in plog.values() if p["state"] == "consumed" and p["proposal_id"] not in uses]
        bad += [f"{tag}: a stale or invalidated proposal has an outcome" for p in plog.values() if p["state"].startswith("invalidated") and p["outcome"] is not None]
        if [st["executed_action"] for st in ex] != s:
            bad.append(f"{tag}: the server received {len(s)} skill executions, the step log accounts for {len(ex)}, or they differ")
    return len(res), n, bad


def agent_arm(d):
    rs = rows(d / "results.jsonl")
    if not rs:
        return None
    k = len(rs)
    t = lambda key: sum(r.get(key) or 0 for r in rs)  # noqa: E731
    return {"episodes": k, "success": sum(r["success"] for r in rs), "by_buttons": {f"b{b}": [sum(r["success"] for r in rs if r["buttons"] == b), sum(r["buttons"] == b for r in rs)] for b in B if any(r["buttons"] == b for r in rs)},
            "end_classes": dict(Counter(r["end_class"] for r in rs)), "turns_mean": round(t("turns") / k, 1), "llm_latency_s_mean": round(t("llm_latency_s") / k, 1), "wall_s_mean": round(t("wall_s") / k, 1), "planner_calls": t("planner_calls"),
            "request_attempts": t("request_attempts"), "request_accepted": t("request_accepted"), "invocations": t("invocations"), "executed_by_proposal": t("executed_by_proposal"), "executed_directly": t("executed_directly"),
            "stop_requests": t("stop_requests"), "stop_rejected": t("stop_rejected"), "stale_attempts": t("stale_attempts"), "consumed_attempts": t("consumed_attempts"), "pending_rejections": t("pending_rejections"), "invalid_calls": t("invalid_calls"),
            "finish_rejected": t("finish_rejected"), "failed": {f"b{r['buttons']}:{r['seed']}": f"{r['end_class']}: {r['end'][:60]}" for r in rs if not r["success"]}}


def stream():
    d = T / "stream"
    rs = rows(d / "results.jsonl")
    if not rs:
        return None
    acq = next((r for r in rs if r.get("acquired")), None)
    after = [r for r in rs if acq and r["stream_index"] > acq["stream_index"]]
    before = [r for r in rs if acq and r["stream_index"] < acq["stream_index"]]
    gap_after = [r for r in after if r["buttons"] > 1]
    trace = None
    if acq:
        trace = [{"turn": s["turn"], "tool": s["selected_tool"], "status": s["tool_result"]["status"], "detail": (s.get("capability_request") or {}).get("decision") or (s["tool_result"].get("proposal") or {}).get("summary") if isinstance(s["tool_result"].get("proposal"), dict) or s.get("capability_request") else s["tool_result"]["error"]} for s in acq["steps"]]
    syn = [json.loads(p.read_text()) for p in sorted(d.glob("synthesis_*/synthesis.json"))]
    return {"tasks": [f"b{r['buttons']}:{r['seed']}" for r in rs], "completed": sum(r["success"] for r in rs), "of": len(rs), "registry_empty_at_start": rs[0]["registry_at_start"] == [],
            "tasks_before_the_acquisition": [{"task": f"b{r['buttons']}:{r['seed']}", "success": r["success"], "requests": r["request_attempts"]} for r in before],
            "acquisition_task": acq and {"task": f"b{acq['buttons']}:{acq['seed']}", "stream_index": acq["stream_index"], "success": acq["success"], "turns": acq["turns"], "wall_s": acq["wall_s"], "api_cost_usd": acq["api_cost_usd"], "artifact": acq["acquired"],
                                         "request": acq["capability_requests"][-1]["request"], "request_result": acq["capability_requests"][-1].get("result"), "harness_evidence": acq["capability_requests"][-1]["harness_evidence"],
                                         "executed_by_proposal": acq["executed_by_proposal"], "executed_directly": acq["executed_directly"], "trace": trace},
            "syntheses_in_the_stream": [{k: s.get(k) for k in ("mode", "end", "complete", "turns", "estimated_cost_usd", "wall_s", "simulator_requests", "skill_executions", "tool_calls", "final_program", "final_lines", "registrable")} |
                                        {"versions": [{k: v[k] for k in ("version", "note", "turn", "lines")} for v in s["versions"]], "selection": s["selection"] and {"selected": s["selection"]["selected"], "table": {v: {k: t[k] for k in ("completed", "of", "program_errors", "invalid_actions", "skills_mean", "by_buttons")} for v, t in s["selection"]["table"].items()}}} for s in syn],
            "reuse": {"tasks_after": len(after), "completed": sum(r["success"] for r in after), "gap_tasks_after": len(gap_after), "gap_tasks_completed": sum(r["success"] for r in gap_after), "gap_tasks_using_the_capability": sum(r["executed_by_proposal"] > 0 for r in gap_after),
                      "new_requests_attempted": sum(r["request_attempts"] for r in after), "new_syntheses": max(0, len(syn) - 1), "api_cost_after_usd": round(sum(r["api_cost_usd"] for r in after), 4),
                      "one_button_tasks_after": [{"task": f"b{r['buttons']}:{r['seed']}", "success": r["success"], "planner_calls": r["planner_calls"], "invocations": r["invocations"]} for r in after if r["buttons"] == 1],
                      "by_buttons": {f"b{b}": [sum(r["success"] for r in after if r["buttons"] == b), sum(r["buttons"] == b for r in after)] for b in B}, "turns_mean": round(sum(r["turns"] for r in after) / max(1, len(after)), 1),
                      "wall_s_mean": round(sum(r["wall_s"] for r in after) / max(1, len(after)), 1), "failed": {f"b{r['buttons']}:{r['seed']}": f"{r['end_class']}: {r['end'][:60]}" for r in after if not r["success"]}}}


PROGRAM_FILES = {"C human reference": "heldout/reference.jsonl", "E Claude one-shot": "heldout/oneshot.jsonl", "F Claude autonomous": "heldout/autonomous.jsonl", "G program acquired on demand": "heldout/acquired.jsonl"}


def local_capability():
    """What each skill decision of a program achieved, from the recorded held-out episodes: local correctness, kept apart
    from task completion."""
    out = {}
    for name, f in PROGRAM_FILES.items():
        rs = rows(T / f)
        if not rs:
            continue
        per, useful, picks, first_ok, need = {}, 0, 0, 0, 0
        for r in rs:
            d = [x for x in r["decisions"] if x["status"] != "invalid"]
            for x in d:
                k = per.setdefault(x["action"]["skill"], {"executions": 0, "pressed_something": 0})
                k["executions"] += 1
                k["pressed_something"] += x.get("newly_pressed", 0) > 0
            idx = [i for i, x in enumerate(d) if x["action"]["skill"] == "pick_stick"]
            for j, i in enumerate(idx):
                end = idx[j + 1] if j + 1 < len(idx) else len(d)
                ok = any(x["action"]["skill"] == "stick_press_button" and x.get("newly_pressed", 0) > 0 for x in d[i + 1:end])
                picks, useful = picks + 1, useful + ok
                if j == 0:
                    need, first_ok = need + 1, first_ok + ok
        out[name] = {"by_skill": {k: {**v, "share": round(v["pressed_something"] / v["executions"], 3)} for k, v in sorted(per.items())}, "picks": picks, "picks_followed_by_a_successful_stick_press": useful,
                     "episodes_with_a_pick": need, "first_pick_useful": first_ok, "decisions_per_newly_pressed_button": round(sum(len(r["decisions"]) for r in rs) / max(1, sum(r["pressed"] for r in rs)), 2)}
    return out


REGRESSION_EXAMPLES = [
    {"case": "AG003: StickButton2D grasp sweep and random rule", "intended_operation": "pick_stick so that the stick is held", "preconditions": "the base can stand where the grasp needs it; the arm can extend to the commanded length",
     "actual_parameters": "arm extension 0.6 and 1.0 (and uniform 0..1 in the random rule); the declared range is 0..1", "upstream_decision": "the experimenter (AG003) took the declared parameter range as the usable range", "execution_result": "the skill reported `completed`; the stick was not held",
     "violated_contract": "none that the interface reports: the skill has no success flag and the declared range admits the value", "observable_evidence": "the stick does not move with the robot afterwards; the robot's arm_length feature is 0.2",
     "where_the_failure_surfaced": "later stick presses pressed nothing, which read as `this grasp does not reach these buttons`", "root_cause": "invalid action parameter: the arm reaches 0.1 to 0.2", "kind": "incorrect harness use (experimenter error), not a skill limit and not a geometric-reasoning deficit",
     "status_of_the_diagnosis": "confirmed", "confirmed_by": "AG004 calibration: 0 of 20 picks hold at 0.6, 19 of 20 at 0.1 and 0.2; the regression test in tests/test_ag005.py", "confidence": "high"},
    {"case": "AG002 / AG001: Qwen on V2 with the direct hand-off", "intended_operation": "execute the pick_place a registered program proposed", "preconditions": "the proposed target passes the server's move check",
     "actual_parameters": "Qwen retyped the call with its own coordinates, e.g. (0.011, 0.153) for a proposed (0.117, 0.167)", "upstream_decision": "the program's proposal was valid; the substitution happened between proposal and execution",
     "execution_result": "refused: no clear placement at the target", "violated_contract": "the executed action was not the proposed one (no contract enforced it in AG001)", "observable_evidence": "step log: proposal and executed arguments differ; 27 such executions in 50 episodes",
     "where_the_failure_surfaced": "the skill's refusal, 13 times in a row in one episode", "root_cause": "agent hand-off: argument substitution; neither the program nor the skill", "kind": "agent integration failure",
     "status_of_the_diagnosis": "confirmed", "confirmed_by": "counterfactual: the frozen program alone completes the same scenario; with state-bound proposals the same scenarios complete and the audit finds 0 substitutions (AG002); tests/test_ag002.py", "confidence": "high"}]


def attribution():
    """Held-out failures of each program with a cross-program counterfactual: the same seed completed by another program
    through the same skills shows the task was solvable, so the cause lies in the failing program's decisions, not in
    the skills. Where no program completes the seed, a skill limit or an unsolvable scene remains a HYPOTHESIS."""
    data = {n: {(r["buttons"], r["seed"]): r for r in rows(T / f)} for n, f in PROGRAM_FILES.items()}
    data = {n: d for n, d in data.items() if d}
    recs, summ = [], {}
    for n, d in data.items():
        for k, r in sorted(d.items()):
            if r["success"]:
                continue
            others = [m for m, e in data.items() if m != n and k in e and e[k]["success"]]
            dd = [x for x in r["decisions"] if x["status"] != "invalid"]
            wasted = sum(1 for x in dd if x.get("newly_pressed", 0) == 0 and x["action"]["skill"] in ("robot_press_button", "stick_press_button"))
            cause = ("program decisions: the same scene is completed through the same skills by " + ", ".join(others)) if others else "open: no evaluated program completes this scene (a limit of the shipped skills, or a scene the skills cannot solve)"
            recs.append({"program": n, "task": f"b{k[0]}:{k[1]}", "intended_operation": "press every button with the shipped skills", "end": r["end"], "pressed": [r["pressed"], k[0]], "decisions": len(r["decisions"]), "invalid_actions": r["invalid_actions"],
                         "press_skills_that_pressed_nothing": wasted, "program_error": r["program_error"], "last_actions": [{"skill": x["action"]["skill"], "objects": x["action"]["objects"][1:], "params": x["action"]["params"], "newly_pressed": x.get("newly_pressed")} for x in dd[-4:]],
                         "counterfactual_same_scene_completed_by": others, "root_cause": cause, "status_of_the_diagnosis": "confirmed that the scene is solvable; which decision was wrong is not isolated" if others else "hypothesis", "confidence": "high for solvability" if others else "low"})
            s_ = summ.setdefault(n, {"failures": 0, "solvable_by_another_program": 0, "no_program_completes": 0})
            s_["failures"] += 1
            s_["solvable_by_another_program" if others else "no_program_completes"] += 1
    return {"record_fields": ["intended_operation", "preconditions", "actual parameters", "upstream decision", "execution result", "violated contract", "observable evidence", "root cause", "status of the diagnosis", "confidence"],
            "regression_examples_from_earlier_studies": REGRESSION_EXAMPLES, "summary": summ, "records": recs}


def lifecycle(s):
    """The eleven stages of an acquired capability, with how many cases reach each (the stream)."""
    rs = rows(T / "stream" / "results.jsonl")
    if not rs or not s or not s["acquisition_task"]:
        return None
    i0 = s["acquisition_task"]["stream_index"]
    gap = [r for r in rs if r["planner_failed"] > 0 or (r["stream_index"] >= i0 and r["buttons"] > 1)]
    first = [r for r in rs if r["planner_failed"] > 0 and r["stream_index"] <= i0]
    use = [r for r in rs if r["stream_index"] >= i0]
    syn = s["syntheses_in_the_stream"][0]
    plog = [p for r in use for p in r["proposal_log"]]
    ex = [st for r in use for st in r["steps"] if "executed_action" in st and "proposal_id" in st]
    stages = [("1 gap recognized (the existing planner failed before any capability existed)", len(first), len(first)), ("2 capability requested by Qwen", sum(r["request_attempts"] > 0 for r in first), len(first)),
              ("3 program generated (versions saved)", len(syn["versions"]), None), ("4 program validated (versions without contract violation on the validation suite)", sum(t["program_errors"] + t["invalid_actions"] == 0 for t in syn["selection"]["table"].values()), len(syn["versions"])),
              ("5 program registered", 1 if syn["registrable"] else 0, 1), ("6 capability selected by Qwen (tasks with at least one invocation)", sum(r["invocations"] > 0 for r in use), len(use)),
              ("7 proposals produced", len(plog), None), ("8 proposals authorized (executed by id)", sum(p["state"] == "consumed" for p in plog), len(plog)),
              ("9 skills executed to their end", sum(st["tool_result"]["status"] == "completed" for st in ex), len(ex)), ("10 intended outcome verified (goal met by the environment's check)", sum(r["success"] for r in use), len(use)),
              ("11 capability reused on later tasks without synthesis", sum(r["success"] and r["executed_by_proposal"] > 0 for r in use if r["stream_index"] > i0), sum(r["stream_index"] > i0 for r in use))]
    return {"stages": [{"stage": a, "reached": b, "of": c} for a, b, c in stages], "proposals_not_executed": dict(Counter(p["state"] for p in plog if p["state"] != "consumed")), "gap_tasks_in_stream": len(gap),
            "forced_selection": "none: the registry listing in the tool description and list_capabilities are the only ways the capability is shown to Qwen"}


def candidates():
    """Every generated version with its status. No version was edited by hand."""
    out = []
    for run, d, held in (("one-shot", T / "synth_oneshot", "E Claude one-shot"), ("autonomous", T / "synth_autonomous", "F Claude autonomous"), ("on demand (stream)", T / "stream" / "synthesis_1", "G program acquired on demand")):
        f = d / "synthesis.json"
        if not f.exists():
            continue
        o = json.loads(f.read_text())
        sel = o["selection"]["selected"]
        for v in o["versions"]:
            t = o["selection"]["table"][str(v["version"])] if str(v["version"]) in o["selection"]["table"] else o["selection"]["table"][v["version"]]
            status = ["passed local validation (frozen runner, development suite)" if t["program_errors"] + t["invalid_actions"] == 0 else "tested and rejected (contract violation)"]
            if v["version"] == sel:
                status.append("selected")
                hr = rows(T / PROGRAM_FILES[held])
                if hr:
                    status.append("passed end-to-end validation on held-out seeds" if all(sum(r["success"] for r in hr if r["buttons"] == b) >= 90 for b in (3, 5, 10)) else "below the held-out target")
            else:
                status.append("superseded by version %d on the selection rule" % sel)
            out.append({"run": run, "version": v["version"], "note": v["note"], "lines": v["lines"], "own_tests": [sum(x["success"] for x in v["tests"]), len(v["tests"])], "validation": [t["completed"], t["of"]], "skills_per_episode": t["skills_mean"], "status": status, "edited_by_a_human": False})
    return out


def main():
    b, p, s = phase_b(), programs(), stream()
    arms, viol, eps, exs = {}, [], 0, 0
    for name in ("stream", "arm_b_existing_tools", "arm_d_reference_registered"):
        d = T / name
        if (d / "results.jsonl").exists():
            arms[name] = agent_arm(d)
            e, n, bad = audit(d)
            eps, exs, viol = eps + e, exs + n, viol + bad
    ledger = json.loads((T / "ledger.json").read_text()) if (T / "ledger.json").exists() else {"entries": [], "total_estimated_usd": 0.0}
    gap, ordn = b.get("capability_gap", {}), b.get("ordinary", {})
    tab = p["table"]

    def gate_c(name):
        if name not in tab or "C human reference" not in tab:
            return None
        r = {f"b{k}": {"program": tab[name][f"b{k}"]["success"], "reference": tab["C human reference"][f"b{k}"]["success"]} for k in (3, 5, 10) if f"b{k}" in tab[name]}
        return {**r, "pass": len(r) == 3 and all(v["program"] >= 90 and v["reference"] - v["program"] <= 5 for v in r.values())}
    gates = {"A gap recognition (>= 80% of gap cases, <= 10% of ordinary)": {"gap_cases": [gap.get("attempted_a_request"), gap.get("cases")], "ordinary_cases": [ordn.get("attempted_a_request"), ordn.get("cases")], "origin": "every request was issued by Qwen; the harness issued none",
                                                                              "pass": bool(gap) and gap["attempted_a_request"] >= 0.8 * gap["cases"] and ordn["attempted_a_request"] <= 0.1 * ordn["cases"]},
             "B artifact acquisition": {"registered_in_the_stream": bool(s and s["acquisition_task"]), "pass": bool(s and s["acquisition_task"])},
             "C program generalization (>= 90 at 3, 5, 10 and within 5 points of the reference)": {k: gate_c(k) for k in ("G program acquired on demand", "F Claude autonomous", "E Claude one-shot")},
             "D runtime integration": {"audit_violations": len(viol), "episodes": eps, "executions": exs, "violations": viol[:10], "pass": not viol and bool(s) and bool(s["acquisition_task"]) and s["reuse"]["gap_tasks_using_the_capability"] > 0},
             "E persistent reuse": s and {"gap_tasks_after": s["reuse"]["gap_tasks_after"], "using_the_capability": s["reuse"]["gap_tasks_using_the_capability"], "completed": s["reuse"]["gap_tasks_completed"], "new_syntheses": s["reuse"]["new_syntheses"],
                                         "pass": s["reuse"]["new_syntheses"] == 0 and s["reuse"]["gap_tasks_after"] > 0 and s["reuse"]["gap_tasks_using_the_capability"] == s["reuse"]["gap_tasks_after"]},
             "G cost": {"estimated_usd": ledger["total_estimated_usd"], "cap_usd": 12.68, "pass": ledger["total_estimated_usd"] <= 12.68}}
    att = attribution()
    out = {"protocol": "docs/agent_ag005/protocol.json", "gates": gates, "phase_b_gap_recognition": b, "programs_heldout": p, "stream": s, "agent_arms": arms, "ledger": ledger,
           "local_capability": local_capability(), "failure_attribution_summary": att["summary"], "lifecycle": lifecycle(s), "candidates": candidates()}
    (OUT / "failure_attribution.json").write_text(json.dumps(att, indent=1) + "\n")
    (OUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(gates, indent=1))
    for name, v in tab.items():
        print(name.ljust(32), [(v.get(f"b{k}", {}).get("success"), v.get(f"b{k}", {}).get("skills_mean")) for k in B])
    print(json.dumps(p["paired_against_the_reference"]), json.dumps(p["autonomous_against_oneshot"]))
    if s:
        print(json.dumps({k: v for k, v in s.items() if k not in ("acquisition_task", "syntheses_in_the_stream")}, indent=1)[:2500])
        print(json.dumps(s["acquisition_task"], indent=1)[:3000])
    for k, v in arms.items():
        print(k, v)
    print(json.dumps(out["local_capability"], indent=0)[:1800]); print(att["summary"]); print(json.dumps(out["lifecycle"], indent=0)); print(json.dumps(out["candidates"], indent=0)[:2500])


if __name__ == "__main__":
    main()
