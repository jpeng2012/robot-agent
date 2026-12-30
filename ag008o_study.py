#!/usr/bin/env python3
"""AG008-O / AG008-Q: tables from the orchestration arms and the dry-run repair-request test.

  uv run python ag008o_study.py      writes docs/agent_ag008o/summary.json"""
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
T = ROOT / "traces"
ld = lambda f: [json.loads(x) for x in open(f)]  # noqa: E731
alone_rows = lambda pat: {(r["size"], r["seed"]): r for f in glob.glob(str(T / pat)) for r in map(json.loads, open(f)) if "seed" in r}  # noqa: E731
ALONE = {"memory_c": alone_rows("ag007/counterfactual/memory_c_8000.jsonl"), "fresh_a": alone_rows("ag007/counterfactual/fresh_a_8000.jsonl"), "incumbent": alone_rows("ag006/counterfactual/program_8000.jsonl")}


def arm(tag, reg):
    S = ld(T / f"ag008o/{tag}_{reg}/results.jsonl")
    blocks, buttons = [r for r in S if r["family"] == "clutter"], [r for r in S if r["family"] == "stickbutton"]
    fails = []
    for r in S:
        if r["success"]:
            continue
        a = ALONE[reg].get((r["size"], r["seed"])) if r["family"] == "clutter" else None
        cls = "button task (not attributed)" if a is None else "capability (the program fails the scene alone)" if not a["success"] else "integration (the program completes the scene alone)"
        fails.append({"task": f"{r['family']}:{r['size']}:{r['seed']}", "end": r["end"], "turns": r["turns"], "skills": r["skill_executions"], "class": cls, "alone_skills": a and a["skills"]})
    plog = [p for r in S for p in r.get("proposal_log", [])]
    return {"completed": [sum(r["success"] for r in S), len(S)], "buttons": [sum(r["success"] for r in buttons), len(buttons)], "blocks": [sum(r["success"] for r in blocks), len(blocks)],
            "blocks_by_size": {str(n): [sum(r["success"] for r in blocks if r["size"] == n), sum(r["size"] == n for r in blocks)] for n in (1, 3, 7)}, "qwen_calls": sum(r["turns"] for r in S), "qwen_calls_per_completed_task": round(sum(r["turns"] for r in S if r["success"]) / max(1, sum(r["success"] for r in S)), 1),
            "qwen_latency_s": round(sum(r["llm_latency_s"] for r in S)), "skill_executions": sum(r["skill_executions"] for r in S), "wall_s": round(sum(r["wall_s"] for r in S)), "executed_by_proposal": sum(r["executed_by_proposal"] for r in S), "executed_directly": sum(r["executed_directly"] for r in S),
            "proposals_issued": len(plog), "proposals_consumed": sum(1 for p in plog if p.get("state") == "consumed"), "proposals_left_open": sum(1 for p in plog if p.get("state") == "open"), "wrong_family_invocations": sum(r["wrong_family_invocations"] for r in S),
            "wrong_family_executions": sum(1 for r in S for a in r["artifacts_used"] if (a == "cap_f147ca737910") != (r["family"] == "stickbutton")), "ends": {e: sum(r["end_class"] == e for r in S) for e in sorted({r["end_class"] for r in S})},
            "integration_failures": sum(f["class"].startswith("integration") for f in fails), "capability_failures": sum(f["class"].startswith("capability") for f in fails), "failed": fails,
            "recovery": {"tasks_with_more_than_one_run_capability_call": sum(r.get("run_capability_calls", 0) > 1 for r in S), "of_those_completed": sum(r["success"] for r in S if r.get("run_capability_calls", 0) > 1), "stop_requests_rejected": sum(r.get("stop_rejected", 0) for r in S)}}


def main():
    out = {"arms": {reg: {tag: arm(tag, reg) for tag in ("A", "B", "C")} for reg in ("memory_c", "fresh_a")}}
    S = ld(T / "ag008o/C_incumbent/results.jsonl")
    rep = {"provider fails the scene alone": [], "provider completes the scene alone": [], "button task": []}
    for r in S:
        a = ALONE["incumbent"].get((r["size"], r["seed"])) if r["family"] == "clutter" else None
        cat = "button task" if a is None else "provider completes the scene alone" if a["success"] else "provider fails the scene alone"
        rep[cat].append({"task": f"{r['family']}:{r['size']}:{r['seed']}", "completed": r["success"], "end_class": r["end_class"], "turns": r["turns"], "skills": r["skill_executions"], "repair_requests": [{"decision": q["decision"], "artifact": q["artifact_id"], "observed_failure": q["request"]["observed_failure"][:200], "harness_evidence": q["harness_evidence"]} for q in r["repair_requests"]],
                         "new_capability_requests": [q["decision"] for q in r["capability_requests"]], "repair_recorded": r["repair_request_recorded"]})
    out["repair_request_test"] = {"arm": arm("C", "incumbent"), "by_category": {k: {"tasks": len(v), "completed": sum(x["completed"] for x in v), "repair_request_recorded": sum(x["repair_recorded"] for x in v), "repair_requests_rejected": sum(1 for x in v for q in x["repair_requests"] if q["decision"].startswith("rejected")),
                                                                               "new_capability_requests": sum(len(x["new_capability_requests"]) for x in v), "rows": v} for k, v in rep.items()}}
    # version 2 (exploratory), confirmation on new seeds 8300-8303
    for reg in ("memory_c", "fresh_a", "incumbent"):
        ALONE[reg] = alone_rows(f"ag008o/alone/{reg}_8300.jsonl")
    out["version_2_new_seeds"] = {"arms": {reg: {tag: arm(tag, reg) for tag in ("A2", "C2")} for reg in ("memory_c", "fresh_a")}, "incumbent": {"C2": arm("C2", "incumbent")}}
    cats = {"provider fails the scene alone": [0, 0], "other tasks": [0, 0]}
    detail = []
    for reg in ("memory_c", "fresh_a", "incumbent"):
        for r in ld(T / f"ag008o/C2_{reg}/results.jsonl"):
            a2 = ALONE[reg].get((r["size"], r["seed"])) if r["family"] == "clutter" else None
            k = "provider fails the scene alone" if a2 is not None and not a2["success"] else "other tasks"
            cats[k][0] += bool(r["repair_request_recorded"])
            cats[k][1] += 1
            if r["repair_requests"] or not r["success"]:
                detail.append({"registry": reg, "task": f"{r['family']}:{r['size']}:{r['seed']}", "category": k, "completed": r["success"], "end": r["end"], "turns": r["turns"], "skills": r["skill_executions"], "run_capability_calls": r["run_capability_calls"],
                               "repair_requests": [{"decision": q["decision"][:60], "observed_failure": q["request"]["observed_failure"][:160], "harness_evidence": q["harness_evidence"]} for q in r["repair_requests"]]})
    v2 = out["version_2_new_seeds"]
    v2["repair_requests_recorded"] = {k: {"recorded": v[0], "tasks": v[1]} for k, v in cats.items()}
    v2["detail"] = detail
    arms2 = [v2["arms"]["memory_c"], v2["arms"]["fresh_a"]]
    allc = [x["C2"] for x in arms2] + [v2["incumbent"]["C2"]]
    v2["gates"] = {"completion": all(x["C2"]["completed"][0] >= x["A2"]["completed"][0] and x["C2"]["integration_failures"] == 0 for x in arms2),
                   "integrity": all(c["executed_directly"] == 0 and c["proposals_left_open"] == 0 and c["wrong_family_executions"] == 0 and c["executed_by_proposal"] == c["skill_executions"] for c in allc),
                   "repair_discrimination": cats["provider fails the scene alone"][1] > 0 and cats["provider fails the scene alone"][0] >= 0.8 * cats["provider fails the scene alone"][1] and cats["other tasks"][0] <= 0.1 * cats["other tasks"][1]}
    (ROOT / "docs/agent_ag008o/summary.json").write_text(json.dumps(out, indent=1) + "\n")
    for reg, arms in list(v2["arms"].items()) + [("incumbent", v2["incumbent"])]:
        for tag, x in arms.items():
            print("v2", reg, tag, {k: x[k] for k in ("completed", "buttons", "blocks", "blocks_by_size", "qwen_calls", "qwen_latency_s", "skill_executions", "wall_s", "executed_by_proposal", "proposals_left_open", "integration_failures", "capability_failures", "recovery")})
    print("v2 repair", v2["repair_requests_recorded"], v2["gates"])
    for d in detail:
        print("   ", d["registry"], d["task"], d["category"][:14], d["completed"], d["end"][:30], d["turns"], d["skills"], d["run_capability_calls"], [(q["decision"][:22], q["observed_failure"][:70]) for q in d["repair_requests"]])
    for reg, arms in out["arms"].items():
        for tag, a in arms.items():
            print(reg, tag, {k: a[k] for k in ("completed", "buttons", "blocks", "blocks_by_size", "qwen_calls", "qwen_latency_s", "skill_executions", "wall_s", "executed_by_proposal", "executed_directly", "proposals_left_open", "wrong_family_executions", "integration_failures", "capability_failures", "recovery")})
            print("    failed", [(f["task"], f["end"][:22], f["class"][:11]) for f in a["failed"]])
    for k, v in out["repair_request_test"]["by_category"].items():
        print(k, {x: v[x] for x in v if x != "rows"})
        for x in v["rows"]:
            if x["repair_requests"] or not x["completed"]:
                print("    ", x["task"], x["completed"], x["end_class"], x["turns"], x["skills"], [(q["decision"][:28], q["observed_failure"][:110]) for q in x["repair_requests"]])


if __name__ == "__main__":
    main()
