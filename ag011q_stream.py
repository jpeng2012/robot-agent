#!/usr/bin/env python3
"""AG011-Q: the complete Qwen-initiated capability-improvement loop on an isolated copy of a deficient registry.

  Qwen (bounded executor, version 2) works through a stream of tasks. When a registered capability was used and did not
  complete a task, Qwen may call request_capability_repair. Qwen cannot spend, select or promote. The harness:
    1 accepts the request only on its own per-task evidence (ag008o_agent.py);
    2 validates a deficiency over the recorded episodes (ag007r_lifecycle.deficiency_evidence) and requires that Qwen's
      requests are among them;
    3 looks for a validated alternative provider (none in the isolated registry);
    4 checks the lineage and registry repair limits and the campaign budget guard;
    5 runs one synthesis from the incumbent and its recorded development failures (the AG007-R context);
    6 applies the promotion gates on development evidence and, if one passes, promotes on this registry, preserving
      the incumbent for rollback;
    7 continues the stream, and afterwards retries the tasks whose repair was requested.

  uv run --extra claude python ag011q_stream.py <out_dir> ranges=8400-8403 tasks=... start_registry=<dir> [max_cost_usd=4.5]"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import ag006_agent as G6  # noqa: E402
import ag006_budget  # noqa: E402
import ag006_coder as C6  # noqa: E402
import ag007r_coder as R  # noqa: E402
import ag007r_lifecycle as L  # noqa: E402
import ag008o_agent as O  # noqa: E402
from robot_agent.llm import OllamaLLMClient  # noqa: E402

EXPERIMENT, MIN_QWEN_REQUESTS = "AG011Q", 2
INCUMBENT_DEV = ROOT / "traces/ag007r/diag/on_demand_v1_dev.jsonl"          # the incumbent on development seeds 6000-6039 (AG007-R)
rows = lambda f: [r for r in map(json.loads, open(f)) if "seed" in r]  # noqa: E731


def harness_decision(reg, records, request, run_dir, ledger, max_cost_usd, synthesize=None):
    """Everything after Qwen's request. Returns a record of each step; may promote a new provider on `reg`."""
    aid, fam = request["artifact_id"], request["family"]
    d = {"provider": aid, "requested_by": "qwen", "steps": []}
    seen = [{**r, "end_class": "agent_stop" if r["end_class"] == "repair_request_recorded" else r["end_class"]} for r in records]      # a recorded repair request ends the task after the agent's recovery was exhausted
    ev = L.deficiency_evidence(seen, aid, fam)
    asked = sum(1 for r in records if r["family"] == fam and r.get("repair_request_recorded") and aid in (r.get("artifacts_used") or []))
    d["steps"].append({"step": "deficiency validation", "evidence": ev, "qwen_repair_requests_on_record": asked})
    if ev is None or asked < MIN_QWEN_REQUESTS:
        d["outcome"] = "recorded; deficiency not validated yet"
        return d
    L.record_deficiency(reg, aid, {**ev, "qwen_repair_requests": asked})
    lc = json.loads((Path(reg) / "lifecycle.json").read_text())
    alts = [a for a, p in lc["providers"].items() if p["family"] == fam and p["state"] == "alternative"]
    d["steps"].append({"step": "alternative providers", "found": alts})
    ok, why = L.repair_allowed(reg, aid)
    d["steps"].append({"step": "repair limits", "allowed": ok, "reason": why})
    if not ok:
        d["outcome"] = "no repair: " + str(why)
        return d
    try:
        ag006_budget.authorize(EXPERIMENT, float(max_cost_usd), ledger)
        d["steps"].append({"step": "budget", "authorized_usd": float(max_cost_usd)})
    except SystemExit as e:
        d["steps"].append({"step": "budget", "refused": str(e)})
        d["outcome"] = "no repair: budget"
        return d
    L.repair_started(reg, aid)
    out = (synthesize or synthesis)(run_dir, request, float(max_cost_usd), ledger)
    sel = out["selection"]["selected"] if out.get("selection") else None
    d["steps"].append({"step": "synthesis", "end": out.get("end"), "turns": out.get("turns"), "estimated_cost_usd": out.get("estimated_cost_usd"), "versions": len(out.get("versions", [])), "selected": sel})
    if sel in (None, 1, "1"):
        d["outcome"] = "no candidate better than the incumbent on the selection rule; incumbent kept"
        return d
    code = (Path(run_dir) / "programs" / f"v{sel}.py").read_text()
    g1 = L.promotion_decision(rows(Path(run_dir) / "validation_v1.jsonl"), rows(Path(run_dir) / f"validation_v{sel}.jsonl"))
    d["steps"].append({"step": "promotion gate 1 (44 development validation episodes)", **{k: (len(v) if isinstance(v, list) else v) for k, v in g1.items()}})
    decision = g1
    if not g1["promote"] and g1["challenger_clean"] and g1["challenger_completed"] - g1["incumbent_completed"] >= L.MIN_GAIN and out.get("confirm"):
        g2 = L.confirmation_decision(rows(INCUMBENT_DEV), out["confirm"](code))
        d["steps"].append({"step": "promotion gate 2 (80 further development episodes; exploratory)", **g2})
        decision = g2
    if not decision["promote"]:
        d["outcome"] = "candidate not promoted: " + str(decision.get("reason"))
        L.add_provider(reg, code, fam, "candidate", f"development validation: {g1['challenger_completed']} of {g1['episodes']}", f"Qwen-initiated repair synthesis, {run_dir}, version {sel}", parent=aid)
        return d
    cand = L.add_provider(reg, code, fam, "candidate", f"development validation: {g1['challenger_completed']} of {g1['episodes']} episodes", f"Qwen-initiated repair synthesis ({out.get('model')}), {run_dir}, version {sel}", parent=aid)
    e = L.promote(reg, cand, decision)
    d["steps"].append({"step": "promotion", "active": cand, "supersedes": e["supersedes"], "incumbent_preserved": (Path(reg) / "providers" / f"{aid}.py").exists()})
    d["outcome"], d["promoted"] = "promoted", cand
    return d


def synthesis(run_dir, request, max_cost_usd, ledger):
    """One synthesis from the incumbent and its recorded development failures (the AG007-R context) plus Qwen's own words."""
    text, given, code = R.context()
    text += "\n\nThe robot agent that uses the program asked for it to be improved, in these words (its own observations; they may be imprecise):\n" + json.dumps(request["qwen_requests"], indent=1)
    srv = G6.Server(str(Path(run_dir) / "server.jsonl"), C6.DEV_RANGE)
    try:
        syn = C6.Synthesis(run_dir, srv, condition="fresh", max_cost_usd=max_cost_usd)
        syn.extra, syn.given, syn.condition = text, {**given, "condition": "qwen-initiated repair", "qwen_requests": len(request["qwen_requests"])}, "qwen-initiated repair"
        (syn.dir / "programs").mkdir(parents=True, exist_ok=True)
        (syn.dir / "programs" / "v1.py").write_text(code)
        syn.versions.append({"version": 1, "parent": None, "hypothesis": "the registered program (incumbent), unchanged", "sha256": hashlib.sha256(code.encode()).hexdigest(), "note": "incumbent", "at_s": 0.0, "turn": 0, "lines": code.count("\n") + 1,
                             "simulator_requests_at_save": 0, "cost_usd_at_save": 0.0, "tests": []})
        out = syn.autonomous()
    finally:
        srv.close()
    C6.C5.record_cost(ledger, f"{EXPERIMENT} Qwen-initiated repair synthesis", float(out.get("estimated_cost_usd") or 0.0), run_dir, out)

    def confirm(candidate):
        s2 = G6.Server(str(Path(run_dir) / "confirm_server.jsonl"), "6000-6039")
        try:
            got = C6.score(s2, candidate, [(n, s) for n in (3, 7) for s in range(6000, 6040)])
        finally:
            s2.close()
        (Path(run_dir) / "confirmation_dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in got))
        return got
    out["confirm"] = confirm
    return out


def main(out_dir, ranges, tasks, start_registry, max_cost_usd=4.5, max_turns=40, model="qwen3:8b", ledger=str(ROOT / "traces/campaign/ledger.json")):
    out = Path(out_dir)
    reg, res = out / "registry", out / "results.jsonl"
    if reg.exists():
        sys.exit("the stream's registry must not exist at the start")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(start_registry, reg)
    O.NO_PROGRESS_LIMIT, O.MIN_EXECUTIONS_FOR_REPAIR, O.MIN_UNFINISHED_RUNS = 40, 40, 2                 # executor version 2 (docs/agent_ag008o)
    records, decisions, deferred, promoted = [], [], [], None
    server = G6.Server(str(out / "server.jsonl"), ranges)

    def one(fam, size, seed, k, phase):
        r = O.episode(server, OllamaLLMClient(model=model), reg, fam, size, seed, int(max_turns), 40)
        r.update(model=model, stream_index=k, phase=phase, active_providers=sorted(G6.load_registry(reg)))
        with open(res, "a") as f:
            f.write(json.dumps(r, default=str) + "\n")
        print(k, phase, fam, size, seed, r["success"], r["end_class"], "turns", r["turns"], "skills", r["skill_executions"], "repair", [q["decision"][:10] for q in r["repair_requests"]], "used", r["artifacts_used"], f"{r['wall_s']}s", flush=True)
        return r
    try:
        for k, (fam, size, seed) in enumerate(G6.parse_tasks(tasks)):
            r = one(fam, size, seed, k, "stream")
            records.append(r)
            if r["repair_request_recorded"]:
                if promoted is None:
                    deferred.append((fam, size, seed))                      # retried once if a better provider is promoted
                    q = next(x for x in r["repair_requests"] if x["decision"].startswith("recorded"))
                    words = [{"task": f"{x['family']}:{x['size']}:{x['seed']}", **y["request"]} for x in records for y in x["repair_requests"] if y["decision"].startswith("recorded")]
                    t0 = time.time()
                    d = harness_decision(reg, records, {"artifact_id": q["artifact_id"], "family": fam, "qwen_requests": words}, out / "repair", ledger, max_cost_usd)
                    d.update(after_stream_index=k, wall_s=round(time.time() - t0, 1))
                    decisions.append(d)
                    (out / "harness_decisions.json").write_text(json.dumps(decisions, indent=1, default=str) + "\n")
                    print("  harness:", d["outcome"], [s["step"] for s in d["steps"]], flush=True)
                    promoted = d.get("promoted")
        if promoted:
            for j, (fam, size, seed) in enumerate(deferred):
                one(fam, size, seed, j, "retry after promotion")
    finally:
        server.close()


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[2:] if "=" in x)
    if len(sys.argv) < 2 or not {"ranges", "tasks", "start_registry"} <= set(kw):
        sys.exit(__doc__)
    main(sys.argv[1], **kw)
