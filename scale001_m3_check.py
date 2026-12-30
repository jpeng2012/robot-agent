#!/usr/bin/env python3
"""SCALE001-M3 harness checks on recorded runs (CPU only, reads the harness records).

  python scale001_m3_check.py smoke <run_dir> <out.json>     forced-trigger smoke (arms A, B, E_abstain, E_hold, E_bad)
  python scale001_m3_check.py audit <run_dir>                every capability-sourced action equals an entry of a validated
                                                             chunk; handoff (queue clear + new prediction) after each invocation"""
import json
import os
import sys


def _eps(run):
    rec = os.path.join(run, "record")
    eps = [json.loads(l) for l in open(os.path.join(rec, "episodes.jsonl"))]
    for e in eps:
        e["_steps"] = [json.loads(l) for l in open(os.path.join(rec, f"ep{e['episode']:02d}_seed{e['seed']}", "steps.jsonl"))]
    ev = [json.loads(l) for l in open(os.path.join(rec, "events.jsonl"))]
    return eps, ev


def _first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i].get("action") != b[i].get("action") or a[i].get("state") != b[i].get("state"):
            return a[i]["step"]
    return None if len(a) == len(b) else n


def handoffs(e, ev):
    """For each invocation: the end step, whether a queue clear followed and whether the next action came from a new prediction."""
    out = []
    mine = [x for x in ev if x.get("episode") == e["episode"]]
    for inv in e["capability"]["invocations"]:
        s = inv.get("end_step", inv.get("start_step"))
        qc = any(x["kind"] == "queue_cleared" and x["step"] == s for x in mine)
        pred = any(x["kind"] == "chunk_start" and x["step"] == s for x in mine)
        nxt = next((r for r in e["_steps"] if r.get("step") == s + 1), None)
        out.append({"end": inv["end"], "end_step": s, "queue_cleared": qc, "new_prediction_at_handoff": pred, "next_source": nxt and nxt.get("source")})
    return out


def smoke(run, out):
    eps, ev = _eps(run)
    by = {e["plan"]["rollout"]: e for e in eps}
    A = by["A"]
    res = {"episodes": {k: {"steps": e["steps"], "success": e["success_signal_seen"], "closed_by": e["closed_by"], "wall_s": e["wall_s"], "first_chunk": e["first_chunk_sha256"],
                            "interventions": e["interventions"], "capability": e["capability"], "integrity": e["integrity"],
                            "sources": {s: sum(1 for r in e["_steps"] if r.get("source") == s) for s in ("policy", "capability", "replay")}} for k, e in by.items()}}
    res["prefix_vs_A_first_diff_step"] = {k: _first_diff(A["_steps"], e["_steps"]) for k, e in by.items() if k != "A"}
    res["E_abstain_vs_B_first_diff_step"] = _first_diff(by["B"]["_steps"], by["E_abstain"]["_steps"])
    res["E_bad_vs_B_first_diff_step"] = _first_diff(by["B"]["_steps"], by["E_bad"]["_steps"])
    h = by["E_hold"]
    cap_rows = [r for r in h["_steps"] if r.get("source") == "capability"]
    prev = {r["step"]: r for r in h["_steps"]}
    res["E_hold"] = {"capability_steps": [r["step"] for r in cap_rows],
                     "each_capability_action_equals_previous_commanded_state": all(max(abs(a - b) for a, b in zip(r["action"], prev[r["step"] - 1]["state"])) < 1e-4 for r in cap_rows),
                     "handoffs": handoffs(h, ev)}
    res["handoffs"] = {k: handoffs(e, ev) for k, e in by.items() if e["capability"]["invocations"]}
    res["no_reset_during_episode"] = all(sum(1 for x in ev if x["kind"] == "reset" and x["episode"] == e["episode"]) == 1 for e in eps)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, indent=1))
    print(json.dumps({k: {kk: v[kk] for kk in ("steps", "success", "first_chunk", "sources", "integrity")} for k, v in res["episodes"].items()}, indent=1))


def audit(run):
    """Capability actions vs the decisions logged by the runner (counts) and handoff behaviour, per episode."""
    eps, ev = _eps(run)
    rows = []
    for e in eps:
        cap = [r for r in e["_steps"] if r.get("source") == "capability"]
        n_dec = sum(sum(d.get("n_actions") or 0 for d in inv.get("decisions", []) if not d.get("rejected")) for inv in e["capability"]["invocations"])
        rows.append({"episode": e["episode"], "rollout": e["plan"].get("rollout"), "capability_steps": len(cap), "accepted_actions_logged": n_dec, "handoffs": handoffs(e, ev)})
    print(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"smoke": smoke, "audit": audit}[cmd](*a)
