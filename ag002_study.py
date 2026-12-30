#!/usr/bin/env python3
"""AG002 analysis (reads recorded rows; runs nothing).

  uv run python ag002_study.py phase_c     docs/agent_ag002/phase_c.json     the 19 development scenarios, seven methods
  uv run python ag002_study.py phase_ab    docs/agent_ag002/phase_ab.json    hand-off integrity audit, completion, recovery, gates"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T, OUT = ROOT / "traces" / "ag002", ROOT / "docs" / "agent_ag002"
REG, REC = [0, 2, 4, 6, 8, 10, 12, 14], [0, 2, 6, 8, 10, 14]
REM = [i for i in range(21) if i not in REG]
RECOVERABLE = ("refuse_once", "fail_once", "sandbox_once", "external_move")


def rows(f):
    f = Path(f)
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


# ---------------------------------------------------------------- phase C

def phase_c():
    dev = json.loads((ROOT / "traces/ag001/v2/dev.json").read_text())
    arl = {r["id"]: r for f in ("b2_a", "b2_b") for r in rows(ROOT / f"traces/agent_rl/arl000/compose/{f}.jsonl")}
    methods = {"reference": ROOT / "traces/ag001/v2/dev_reference_b2.jsonl", "oneshot": T / "phase_c/dev_oneshot_b2.jsonl", "v1": T / "phase_c/dev_autonomous_v1_b2.jsonl",
               "v2": T / "phase_c/dev_autonomous_v2_b2.jsonl", "v3": T / "phase_c/dev_autonomous_v3_b2.jsonl"}
    got = {m: {r["scenario"]: r for r in rows(f)} for m, f in methods.items()}
    table, names = [], ["plan_once", "replan"] + list(methods)

    def arl_end(c):
        return "success" if c.get("complete") else "safety monitor" if c.get("end") == "monitor stop" else str(c.get("end"))
    for k, t in enumerate(dev):
        sid, a = f"dev_{k:02d}", arl[t["id"]]["conditions"]
        row = {"scenario": sid, "task": t["id"], "kind": t["kind"], "objects": t["n"], "move_budget": t["move_budget"],
               "plan_once": {"success": bool(a["once"].get("complete")), "end": arl_end(a["once"])}, "replan": {"success": bool(a["replan"].get("complete")), "end": arl_end(a["replan"])}}
        for m in methods:
            r = got[m].get(sid)
            row[m] = None if r is None else {"success": bool(r["success"]), "end": r["end"], "moves": r.get("moves"), "refusals": r.get("refusals"), "monitor_stops": r.get("monitor_stops"), "failed_skills": r.get("failed_skills")}
        row["completed_by"] = [m for m in names if row[m] and row[m]["success"]]
        row["monitor_stop_in"] = [m for m in names if row[m] and "monitor" in str(row[m]["end"])]
        table.append(row)
    done = {m: sum(bool(r[m] and r[m]["success"]) for r in table) for m in names}
    conventional = ("plan_once", "replan", "reference")
    best_conv = max(conventional, key=lambda m: done[m])
    never = [r["scenario"] for r in table if not r["completed_by"]]
    conv_any = [r["scenario"] for r in table if any(r[m] and r[m]["success"] for m in conventional)]
    synth_only = [r["scenario"] for r in table if r["scenario"] not in conv_any and r["completed_by"]]
    fail_best = [r for r in table if not (r[best_conv] and r[best_conv]["success"])]
    out = {"what": "development diagnostic on AG001's 19 development scenarios (Claude had these during synthesis: not generalization evidence); one episode per scenario and method, B2 skills",
           "sources": {"plan_once, replan": "ARL000 recorded rows (traces/agent_rl/arl000/compose)", "reference": "AG001 recorded rows", "oneshot, v1, v2, v3": "new AG002 runs of the frozen AG001 programs (traces/ag002/phase_c)"},
           "completed_of_19": done, "strongest_conventional": best_conv, "completed_by_any_conventional_method": len(conv_any), "completed_by_no_method": never,
           "completed_only_by_a_synthesized_program": synth_only,
           "failures_of_the_strongest_conventional": [{"scenario": r["scenario"], "end": r[best_conv]["end"], "completed_by": r["completed_by"], "monitor_stop_in": r["monitor_stop_in"]} for r in fail_best],
           "headroom_over_the_strongest_conventional": {"scenarios_it_fails": len(fail_best), "of_which_some_method_completes": sum(bool(r["completed_by"]) for r in fail_best),
                                                        "of_which_end_in_a_monitor_stop_for_it": sum("monitor" in str(r[best_conv]["end"]) for r in fail_best)},
           "end_counts": {m: dict(Counter(("success" if r[m]["success"] else r[m]["end"].split(":")[0][:40]) for r in table if r[m])) for m in names}, "per_scenario": table}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase_c.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_scenario"}, indent=1))
    for r in table:
        print(r["scenario"], r["kind"], r["objects"], " ".join(f"{m}:{'Y' if r[m] and r[m]['success'] else '-' if r[m] else '?'}" for m in names), "|", "; ".join(f"{m}={r[m]['end'][:38]}" for m in names if r[m] and not r[m]["success"]))


# ---------------------------------------------------------------- phases A and B

def same(a, b):
    if a.get("object") != b.get("object"):
        return False
    ta, tb = a.get("target"), b.get("target")
    if ta == "goal" or tb == "goal":
        return ta == tb
    return all(abs(float(ta.get(k, 0.0)) - float(tb.get(k, 0.0))) < 1e-9 for k in ("x", "y", "yaw")) and set(ta) == set(tb)


def audit(run_dir):
    """Hand-off integrity of one run directory: the step log against the proposal log and against the simulator
    server's own request log. Returns (episodes, executions checked, list of violations)."""
    res, bad, checked = rows(run_dir / "results.jsonl"), [], 0
    srv, cur = [], None
    for x in rows(run_dir / "server.jsonl"):
        q = x.get("req") or {}
        if q.get("cmd") == "reset":
            cur = {"scenario": q.get("scenario"), "exec": []}
            srv.append(cur)
        elif q.get("cmd") == "execute_skill" and cur is not None:
            cur["exec"].append({"object": q.get("object"), "target": q.get("target"), "status": x.get("status")})
    if len(srv) != len(res):
        bad.append(f"{run_dir.name}: {len(res)} episodes but {len(srv)} resets in the server log")
    for r, s in zip(res, srv):
        tag = f"{run_dir.name}/{r['scenario']}"
        if r["scenario"] != s["scenario"]:
            bad.append(f"{tag}: server log is for {s['scenario']}")
            continue
        plog, expected, open_id, over = {p["proposal_id"]: p for p in r.get("proposal_log", [])}, [], None, False
        for st in r["steps"]:
            tool, status = st["selected_tool"], st["tool_result"]["status"]
            if tool == "invoke_registered_tool" and st["tool_result"]["status"] == "ok":
                open_id = st.get("proposal_id", open_id)
                if st.get("injected") and (r.get("event_detail") or {}).get("world_move"):      # the harness's own real move, in either interface
                    w = r["event_detail"]["world_move"]
                    expected.append({"object": w["object"], "target": w["target"]})
            if "executed_action" in st:
                checked += 1
                if over:
                    bad.append(f"{tag}: an execution after a monitor stop")
                if r["interface"] == "proposal" and st.get("direct") and open_id is not None:
                    bad.append(f"{tag}: a direct pick_place was executed while proposal {open_id} was open")
                if "proposal_id" in st:
                    p = plog.get(st["proposal_id"])
                    if p is None:
                        bad.append(f"{tag}: executed an unknown proposal {st['proposal_id']}")
                    else:
                        if not same(st["executed_action"], p["action"]):
                            bad.append(f"{tag}: executed action differs from stored proposal {p['proposal_id']}")
                        if p["state"] != "consumed" or p["outcome"] != status:
                            bad.append(f"{tag}: proposal {p['proposal_id']} is {p['state']}/{p['outcome']} after an execution with status {status}")
                        if st["proposal_id"] != open_id:
                            bad.append(f"{tag}: executed proposal {st['proposal_id']} which was not the open one")
                    open_id = None
                if not st.get("injected"):
                    expected.append(st["executed_action"])
                elif r.get("event") == "block_object" and st["executed_action"].get("object") != (r.get("event_detail") or {}).get("blocked"):
                    bad.append(f"{tag}: an injected answer for an object that is not the blocked one")
                over = over or status == "stopped"
            if tool == "decline_proposal" and status == "ok":
                open_id = None
            if tool == "execute_proposal" and status == "rejected":
                open_id = None if st["tool_result"]["error"].split(":")[0] in ("STALE_PROPOSAL", "PROGRAM_CHANGED") and st.get("proposal_id") == open_id else open_id
        uses = Counter(st["proposal_id"] for st in r["steps"] if "executed_action" in st and "proposal_id" in st)
        bad += [f"{tag}: proposal {p} executed {n} times" for p, n in uses.items() if n > 1]
        bad += [f"{tag}: proposal {p['proposal_id']} is consumed with outcome {p['outcome']} but no execution step exists" for p in plog.values() if p["state"] == "consumed" and p["proposal_id"] not in uses]
        if r.get("event") == "block_object":
            blocked = (r.get("event_detail") or {}).get("blocked")
            bad += [f"{tag}: the blocked object reached the simulator" for e in s["exec"] if e["object"] == blocked and r["event_applied"]]
        if len(expected) != len(s["exec"]) or not all(same(a, b) for a, b in zip(expected, s["exec"])):
            bad.append(f"{tag}: the simulator received {len(s['exec'])} executions, the step log accounts for {len(expected)}, or they differ")
    return len(res), checked, bad


def agg(rs):
    n = len(rs)
    if not n:
        return {"episodes": 0}
    mean = lambda k: round(sum(r.get(k) or 0 for r in rs) / n, 1)  # noqa: E731
    tot = lambda k: sum(r.get(k) or 0 for r in rs)  # noqa: E731
    return {"episodes": n, "success": sum(r["success"] for r in rs), "failed": {r["scenario"]: r["end"][:80] for r in rs if not r["success"]}, "turns_mean": mean("turns"), "llm_latency_s_mean": mean("llm_latency_s"), "wall_s_mean": mean("wall_s"),
            "execution_attempts": tot("execution_attempts"), "executed_by_proposal": tot("executed_by_proposal"), "executed_directly": tot("executed_directly"), "completed_moves": tot("completed"),
            "refused": tot("refused"), "natural_refused": tot("natural_refused"), "failed_skills": tot("failed_skills"), "natural_failed_skills": tot("natural_failed_skills"), "monitor_stops": tot("monitor_stops"),
            "substitutions": tot("substitutions"), "stale_attempts": tot("stale_attempts"), "consumed_attempts": tot("consumed_attempts"), "unknown_id_attempts": tot("unknown_id_attempts"),
            "pending_rejections": tot("pending_rejections"), "declines": tot("declines"), "finish_rejected": tot("finish_rejected"), "observe_calls": tot("observe_calls"),
            "repeated_refused_actions": tot("repeated_refused_actions"), "stopped_by_agent": tot("stopped_by_agent"), "turn_limit": sum(r["end"] == "turn limit" for r in rs)}


def natural_recovery(rs):
    """Completed episodes in which a refusal or failed skill produced by the simulator itself is followed by a new invocation."""
    out = []
    for r in rs:
        st = r["steps"]
        for i, s in enumerate(st):
            if "executed_action" in s and not s.get("injected") and s["tool_result"]["status"] in ("refused", "failed") and r["success"] and any(x["selected_tool"] == "invoke_registered_tool" for x in st[i + 1:]):
                out.append({"scenario": r["scenario"], "event": r.get("event"), "status": s["tool_result"]["status"], "reason": s["tool_result"]["error"]})
                break
    return out


def phase_ab():
    dirs = sorted(d for d in T.iterdir() if d.is_dir() and d.name[:2] in ("a_", "b_"))
    viol, n_ep, n_ex, per = [], 0, 0, {}
    for d in dirs:
        e, x, bad = audit(d)
        per[d.name] = {"episodes": e, "executions_checked": x, "violations": len(bad)}
        if "_proposal_" in d.name:
            n_ep, n_ex, viol = n_ep + e, n_ex + x, viol + bad
        elif bad:
            per[d.name]["notes"] = bad[:5]
    A, base = {}, {}
    for prog in ("claude", "reference"):
        for name in (f"a_remaining_proposal_{prog}", f"a_regression_proposal_{prog}", f"a_remaining_direct_{prog}"):
            A[name] = agg(rows(T / name / "results.jsonl"))
        base[prog] = {r["scenario"]: r for r in rows(T / f"a_regression_proposal_{prog}" / "results.jsonl")}
    paired = {}
    for prog in ("claude", "reference"):
        p = {r["scenario"]: r["success"] for r in rows(T / f"a_remaining_proposal_{prog}" / "results.jsonl")}
        d = {r["scenario"]: r["success"] for r in rows(T / f"a_remaining_direct_{prog}" / "results.jsonl")}
        both = sorted(set(p) & set(d))
        paired[prog] = {"scenarios": len(both), "both": sum(p[s] and d[s] for s in both), "proposal_only": [s for s in both if p[s] and not d[s]], "direct_only": [s for s in both if d[s] and not p[s]], "neither": [s for s in both if not p[s] and not d[s]]}
    Bq, cases, nat = {}, {}, []
    for prog in ("claude", "reference"):
        for arm in ("qwen_proposal", "follower_proposal", "qwen_direct"):
            for ev in RECOVERABLE + ("block_object",):
                rs = rows(T / f"b_{arm}_{prog}_{ev}" / "results.jsonl")
                if rs:
                    Bq[f"{arm} x {prog} x {ev}"] = {**agg(rs), "event_applied": sum(bool(r["event_applied"]) for r in rs), "recovered": sum(r["success"] and r["event_applied"] and r["reinvoked_after_event"] for r in rs),
                                                     "extra_moves_vs_no_event": [None if r["scenario"] not in base[prog] or not r["success"] else r["execution_attempts"] - base[prog][r["scenario"]]["execution_attempts"] for r in rs],
                                                     "extra_turns_vs_no_event": [None if r["scenario"] not in base[prog] or not r["success"] else r["turns"] - base[prog][r["scenario"]]["turns"] for r in rs]}
                    nat += [{**x, "arm": f"{arm} x {prog}"} for x in natural_recovery(rs)]
        q = {(r["event"], r["scenario"]): r for ev in RECOVERABLE for r in rows(T / f"b_qwen_proposal_{prog}_{ev}" / "results.jsonl")}
        f = {(r["event"], r["scenario"]): r for ev in RECOVERABLE for r in rows(T / f"b_follower_proposal_{prog}_{ev}" / "results.jsonl")}
        dq = {(r["event"], r["scenario"]): r for ev in RECOVERABLE for r in rows(T / f"b_qwen_direct_{prog}_{ev}" / "results.jsonl")}
        ok = lambda r: bool(r and r["success"] and r["event_applied"] and r["reinvoked_after_event"])  # noqa: E731
        f_ok = [k for k in f if ok(f[k])]
        blk = rows(T / f"b_qwen_proposal_{prog}_block_object" / "results.jsonl")
        fblk = rows(T / f"b_follower_proposal_{prog}_block_object" / "results.jsonl")
        cases[prog] = {"recoverable_cases": len(q), "event_applied_qwen": sum(bool(r["event_applied"]) for r in q.values()), "follower_recovers": len(f_ok), "qwen_recovers": sum(ok(r) for r in q.values()),
                       "qwen_recovers_of_those_the_follower_recovers": sum(ok(q.get(k)) for k in f_ok), "qwen_fails_where_follower_recovers": sorted(f"{k[0]}/{k[1]}: {q[k]['end'][:60]}" for k in f_ok if k in q and not ok(q[k])),
                       "follower_fails": sorted(f"{k[0]}/{k[1]}: {f[k]['end'][:60]}" for k in f if not ok(f[k])),
                       "direct_interface_qwen_recovers": sum(ok(r) for r in dq.values()) if dq else None, "direct_interface_cases": len(dq) or None,
                       "direct_interface_substitutions": sum(r["substitutions"] for r in dq.values()) if dq else None,
                       "unrecoverable_cases": len(blk), "unrecoverable_stopped_by_agent": sum(r["stopped_by_agent"] and not r["success"] for r in blk), "unrecoverable_other_ends": {r["scenario"]: r["end"][:60] for r in blk if not r["stopped_by_agent"]},
                       "unrecoverable_follower_stopped": sum(r["stopped_by_agent"] for r in fblk), "blocked_object_was_unsatisfied_in_all": all((r["event_detail"] or {}).get("was_satisfied") is False for r in blk)}
    for name in A:
        nat += [{**x, "arm": name} for x in natural_recovery(rows(T / name / "results.jsonl"))]
    allq = [r for d in dirs if "follower" not in d.name for r in rows(d / "results.jsonl")]
    early = [{"run": d.name, "scenario": r["scenario"], "reason": r["end"][22:140]} for d in dirs if "_qwen_" in d.name or d.name.startswith("a_") for r in rows(d / "results.jsonl")
             if r.get("stopped_by_agent") and r.get("event") != "block_object"]
    foll = {(d.name.replace("follower", "qwen"), r["scenario"]): r["success"] for d in dirs if "follower" in d.name for r in rows(d / "results.jsonl")}
    for e in early:
        e["scripted_follower_completed_the_same_case"] = foll.get((e["run"], e["scenario"]))
    natural = {"refusals_by_the_simulator": sum(r.get("natural_refused", 0) for r in allq), "failed_skills_by_the_simulator": sum(r.get("natural_failed_skills", 0) for r in allq), "monitor_stops": sum(r.get("monitor_stops", 0) for r in allq), "qwen_episodes": len(allq)}
    g = {"A1 hand-off integrity": {"pass": not viol, "proposal_episodes_audited": n_ep, "executions_audited": n_ex, "violations": viol[:20]},
         "A2 orchestration completion (>= 12 of 13 per program)": {p: A[f"a_remaining_proposal_{p}"].get("success") for p in ("claude", "reference")},
         "A3 regression (>= 7 of 8 per program)": {p: A[f"a_regression_proposal_{p}"].get("success") for p in ("claude", "reference")},
         "B2 recovery (>= 80% of follower-recovered and >= 16 of 24)": {p: {"qwen": c["qwen_recovers"], "follower": c["follower_recovers"], "qwen_of_follower_recovered": c["qwen_recovers_of_those_the_follower_recovers"]} for p, c in cases.items()},
         "B3 unrecoverable (>= 5 of 6 stopped by the agent)": {p: c["unrecoverable_stopped_by_agent"] for p, c in cases.items()},
         "B4 physical recovery observed": {"episodes": len(nat), "examples": nat[:8]}}
    g["A2 orchestration completion (>= 12 of 13 per program)"]["pass"] = all((A[f"a_remaining_proposal_{p}"].get("success") or 0) >= 12 and A[f"a_remaining_proposal_{p}"]["episodes"] == 13 for p in ("claude", "reference"))
    g["A3 regression (>= 7 of 8 per program)"]["pass"] = all((A[f"a_regression_proposal_{p}"].get("success") or 0) >= 7 and A[f"a_regression_proposal_{p}"]["episodes"] == 8 for p in ("claude", "reference"))
    g["B2 recovery (>= 80% of follower-recovered and >= 16 of 24)"]["pass"] = all(c["recoverable_cases"] == 24 and c["qwen_recovers"] >= 16 and c["qwen_recovers_of_those_the_follower_recovers"] >= 0.8 * c["follower_recovers"] for c in cases.values())
    g["B3 unrecoverable (>= 5 of 6 stopped by the agent)"]["pass"] = all(c["unrecoverable_cases"] == 6 and c["unrecoverable_stopped_by_agent"] >= 5 for c in cases.values())
    out = {"protocol": "docs/agent_ag002/protocol_phase_ab.json", "gates": g, "audit_per_run": per, "phase_A": A, "phase_A_proposal_against_direct_on_the_13": paired,
           "ag001_handoff_failures_now": {"heldout_04 with claude": base["claude"].get("heldout_04", {}).get("success"), "heldout_12 with reference": base["reference"].get("heldout_12", {}).get("success")},
           "phase_B_cases": cases, "phase_B_arms": Bq, "stop_task_outside_the_unrecoverable_cases": early, "natural_events_in_all_qwen_episodes": natural}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase_ab.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"gates": g, "paired": paired, "cases": cases, "early_stops": early, "natural": natural}, indent=1))
    for k, v in {**A, **Bq}.items():
        print(k, {x: v.get(x) for x in ("episodes", "success", "recovered", "turns_mean", "llm_latency_s_mean", "refused", "substitutions", "stale_attempts", "consumed_attempts", "pending_rejections", "declines", "stopped_by_agent", "turn_limit", "monitor_stops")})


if __name__ == "__main__":
    {"phase_c": phase_c, "phase_ab": phase_ab}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
