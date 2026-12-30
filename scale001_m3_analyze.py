#!/usr/bin/env python3
"""SCALE001-M3-C/D analysis of a partition (frozen gate: docs/scale001/m3/m3_protocol.json).

  python3 scale001_m3_analyze.py <validation|confirmation> <out.json>

Per (scene, seed): A, B, E outcomes (derived episodes take the matched A outcome), matched-prefix validity (first-chunk
hash equal across arms; for non-derived arms the step records identical to A up to the arm's first intervention),
E invocation outcomes. Gate via ag007r_lifecycle.promotion_decision (net gain >= 3, at most 1 lost; 'clean' = no
engineering fault in E) plus the absolute-improvement and insufficient-evidence rules."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ag007r_lifecycle as LC  # noqa: E402

OUT = "/home/user/workspace/robot_policy/external/scale001/out/m3"
R = os.path.dirname(os.path.abspath(__file__))
FAULTS = ("load_error", "reset_error", "sandbox_error", "timeout_or_sandbox_error", "step_error", "invalid_status", "rejected_action", "compute_budget")


def _steps(label, e):
    return [json.loads(l) for l in open(f"{OUT}/{label}/record/ep{e['episode']:02d}_seed{e['seed']}/steps.jsonl")]


def analyze(part, out):
    P = json.load(open(f"{R}/docs/scale001/m3/partitions.json"))
    st = json.load(open(f"{OUT}/driver_state.json"))
    rows, pairs = [], []
    for s in P[part]:
        label = f"c_{part[:3]}_hanging_mug_{s}"
        if f"{label}_rerun" in st["reruns"] and st["reruns"][f"{label}_rerun"]["completed"] >= 9:
            label = f"{label}_rerun"
        f = f"{OUT}/{label}/record/episodes.jsonl"
        eps = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
        by = {(e["plan"]["seed_index"], e["plan"]["arm"]): e for e in eps}
        for j in (1, 2, 3):
            A, B, E = by.get((j, "A")), by.get((j, "B")), by.get((j, "E"))
            if not (A and B and E):
                pairs.append({"scene": s, "seed_index": j, "status": "incomplete"})
                continue
            succ = lambda e: bool(e["derived_from_A"]["success_signal_seen"]) if e.get("derived_from_A") else bool(e["success_signal_seen"])  # noqa: E731
            valid, notes = True, []
            sa = _steps(label, A)
            for name, x in (("B", B), ("E", E)):
                if x.get("derived_from_A"):
                    continue
                if x["first_chunk_sha256"] != A["first_chunk_sha256"]:
                    valid = False
                    notes.append(f"{name}: first chunk differs")
                first = min([i["step"] for i in x["interventions"]] or [x["steps"]])
                sx = _steps(label, x)
                if any(a.get("action") != b.get("action") or a.get("state") != b.get("state") for a, b in zip(sa[:first + 1], sx[:first + 1])):
                    valid = False
                    notes.append(f"{name}: prefix differs before its first intervention")
            inv = E["capability"]["invocations"]
            faults = [i["end"] for i in inv if i["end"] in FAULTS]
            pr = {"scene": s, "seed_index": j, "policy_seed": A["plan"]["policy_seed"], "A": succ(A), "B": succ(B), "E": succ(E), "valid": valid, "notes": notes,
                  "A_violated_trigger": any(c["oracle"]["status"] == "violated" for c in A["trigger_candidates"]), "E_derived": bool(E.get("derived_from_A")),
                  "E_invocations": [{k: i.get(k) for k in ("trigger_step", "end", "steps", "calls", "compute_s", "detail")} for i in inv], "E_faults": faults,
                  "E_capability_steps": E["capability"]["steps_under_capability"]}
            pairs.append(pr)
    ok = [p for p in pairs if p.get("valid")]
    rowsA = [{"size": p["scene"], "seed": p["seed_index"], "success": p["A"]} for p in ok]
    rowsE = [{"size": p["scene"], "seed": p["seed_index"], "success": p["E"], "program_error": bool(p["E_faults"])} for p in ok]
    rowsB = [{"size": p["scene"], "seed": p["seed_index"], "success": p["B"]} for p in ok]
    dE, dB = LC.promotion_decision(rowsA, rowsE), LC.promotion_decision(rowsA, rowsB)
    n = len(ok)
    eligible = sum(p["A_violated_trigger"] for p in ok)
    gain_pp = (sum(p["E"] for p in ok) - sum(p["A"] for p in ok)) / n if n else 0.0
    gate = {"pairs_valid": n, "pairs_declared": 15, "eligible_pairs": eligible, "net": len(dE["gained"]) - len(dE["lost"]), "lost": len(dE["lost"]), "gain_pp": round(100 * gain_pp, 1),
            "engineering_clean": dE["challenger_clean"], "lifecycle_decision": {k: v for k, v in dE.items()}}
    if n < 15 or any(p.get("status") == "incomplete" for p in pairs):
        gate["result"] = "incomplete"
    elif eligible < 5:
        gate["result"] = "insufficient evidence"
    else:
        gate["result"] = "pass" if (dE["promote"] and gain_pp >= 0.15) else "fail"
    res = {"partition": part, "pairs": pairs, "totals": {a: sum(p[a] for p in ok) for a in "ABE"}, "gate": gate, "B_vs_A": {k: dB[k] for k in ("gained", "lost", "incumbent_completed", "challenger_completed")},
           "E_vs_B": {"E_only": sum(p["E"] and not p["B"] for p in ok), "B_only": sum(p["B"] and not p["E"] for p in ok)},
           "invocation_ends": {k: sum(1 for p in ok for i in p["E_invocations"] if i["end"] == k) for k in sorted({i["end"] for p in ok for i in p["E_invocations"]})}}
    json.dump(res, open(out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "pairs"}, indent=1, default=str))
    return res


if __name__ == "__main__":
    analyze(*sys.argv[1:3])
