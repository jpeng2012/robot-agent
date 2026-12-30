#!/usr/bin/env python3
"""ATT3-P0 offline analysis (CPU only, archive only; no simulator, no GPU, no model calls).

  CUDA_VISIBLE_DEVICES= PYTHONPATH=. <robocasa python> docs/scale001/m10/ddce/att3/p0_analysis.py

Reads:
  out/att2p2_dev/development/w*_T.jsonl   P2 development refusal captures (runtime e0 decision view; privileged reference)
  docs/scale001/m10/ddce/att2/p2b/d1_inventory.json   the 64 eligible refusals (47 terminal) and the 13-refusal panel
  out/att2p2b_d2/pilot/w*_D2.jsonl        D2 pilot branch runs
  docs/v2_f060/summary.json               F060 completeness study (true-scene planner variants with scripted execution)
Writes docs/scale001/m10/ddce/att3/p0_analysis.json.

Part 1, move-bound decomposition: for each refusal, the planner's search-depth bound (moves left in the horizon at
180 predicted steps per move) against the number of objects still away from their goals, the slack this leaves for
temporary placements (the F047 search admits a temporary placement of a pending object only when moves_left >=
n_unsat + 1), the deployed replan and the same replan on the true scene (B2), the refused move's first failing check
per grasp candidate, and the P2 reference label. Ground truth is read here for analysis only.
Part 2, grasp consistency: planned against dispatched grasp candidate in deployed episodes and in D2 branches.
Goal positions come from v2_f047_worker.task (pure numpy); satisfaction is by position only (Skill B's 2 cm radius),
because the task file's yaw convention differs from the deployed targets'."""
import collections
import glob
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
import v2_f047_worker as F  # noqa: E402

OUT = Path(__file__).with_name("p0_analysis.json")
P2_DEV = ROOT / "out/att2p2_dev/development"
D2 = ROOT / "out/att2p2b_d2/pilot"
INV = ROOT / "docs/scale001/m10/ddce/att2/p2b/d1_inventory.json"
F060 = ROOT / "docs/v2_f060/summary.json"
RADIUS = F.SATISFIED_M


def goals(task_key):
    _, kind, seed = task_key.split("_")
    t = F.task(int(seed), kind)
    return [d["xy"] for d in t["dest"]]


def unsat(xy, g):
    return [j for j in range(len(g)) if math.hypot(xy[j][0] - g[j][0], xy[j][1] - g[j][1]) > RADIUS]


def first_fail(c):
    """First failing check of one candidate in m.option's order: grasp clearance, placement clearance, joint margin."""
    if c["grasp_m"] < 0:
        return "grasp_clearance:" + str(c["grasp_by"][0])
    if c["place_m"] < 0:
        return "place_clearance:" + str(c["place_by"][0])
    if c.get("joint_rad", 0) < 0:
        return "joint_margin"
    return "passes"


def blocker_class(name, objects):
    if name in objects:
        return "task_object"
    return name if name in ("hand", "extra") else "other"


def captures():
    out = {}
    for f in sorted(glob.glob(str(P2_DEV / "w*_T.jsonl"))):
        for line in open(f):
            d = json.loads(line)
            for t in d.get("traces") or []:
                out[t["key"]] = (d, t)
    return out


def part1():
    inv = json.load(open(INV))
    panel = {p["key"] for p in inv["panel"]}
    caps = captures()
    rows = []
    for r in inv["refusals"]:
        d, t = caps[r["key"]]
        e0, ref = t["runtime"]["e0"], t["privileged"]["reference"]
        g = goals(r["task"])
        objs = list(t["privileged"]["truth_at_S"].keys())[:3]
        truth = [t["privileged"]["truth_at_S"][o][:2] for o in objs]
        est = [s[:2] for s in e0["st"]]
        n_t, n_e = len(unsat(truth, g)), len(unsat(est, g))
        ml = int(e0["moves_left"])
        cands = (e0.get("slack") or {}).get("candidates") or []
        ff = collections.Counter(first_fail(c) for c in cands)
        rp = ref.get("replan_oracle") or {}
        rows.append({
            "key": r["key"], "terminal": r["terminal"], "panel": r["key"] in panel, "level": r["level"], "kind": r["task"].split("_")[1],
            "moves_left": ml, "steps_spent": int(e0["steps_spent"]), "steps_left": 750 - int(e0["steps_spent"]),
            "n_unsat_truth": n_t, "n_unsat_est": n_e, "slack_moves": ml - n_t,
            "buffers_admissible": ml >= n_t + 1,
            "deployed_replan": (e0.get("deployed_replan") or {}).get("action"), "deployed_reason": (e0.get("deployed_replan") or {}).get("reason"),
            "A": {k: (rp.get("A") or {}).get(k) for k in ("action", "reason", "nodes")},
            "B2": {k: (rp.get("B2") or {}).get(k) for k in ("action", "reason", "nodes")},
            "refused_move_first_fail": dict(ff), "carry_m": (e0.get("slack") or {}).get("carry_m"),
            "label": ref.get("core"), "truth_accepts_move": ref.get("truth_accepts"), "reference_executes_move": ref.get("reference_executes"),
            "p_relax_plan": ((t["runtime"].get("p_relax") or {}).get("plan") or {}).get("action"),
            "blockers": dict(collections.Counter(blocker_class(k.split(":")[1], objs) for k in ff.elements() if ":" in k)),
        })
    term = [x for x in rows if x["terminal"]]
    mb = [x for x in term if x["A"]["reason"] == "no feasible sequence within the move bound"]
    S = collections.Counter
    summary = {
        "refusals": len(rows), "terminal": len(term),
        "terminal_replan_reason_on_estimate": dict(S(str(x["A"]["reason"]) for x in term)),
        "move_bound_refusals": len(mb),
        "move_bound": {
            "moves_left": dict(S(x["moves_left"] for x in mb)),
            "n_unsat_truth": dict(S(x["n_unsat_truth"] for x in mb)),
            "slack_moves": dict(S(x["slack_moves"] for x in mb)),
            "buffers_admissible": dict(S(x["buffers_admissible"] for x in mb)),
            "steps_left_quartiles": _q([x["steps_left"] for x in mb]),
            "same_bound_on_true_scene_B2": dict(S(str(x["B2"]["action"]) + " / " + str(x["B2"]["reason"]) for x in mb)),
            "nodes_on_estimate": _q([x["A"]["nodes"] for x in mb if x["A"]["nodes"] is not None]),
            "refused_move_label": dict(S(str(x["label"]) for x in mb)),
            "refused_move_truth_accepts": dict(S(str(x["truth_accepts_move"]) for x in mb)),
            "refused_move_first_fail_over_candidates": dict(sum((S(x["refused_move_first_fail"]) for x in mb), S())),
            "refused_move_blocker_class": dict(sum((S(x["blockers"]) for x in mb), S())),
            "eligible_relaxed_replan_plans": dict(S(str(x["p_relax_plan"]) for x in mb)),
            "by_level": dict(S(x["level"] for x in mb)), "by_kind": dict(S(x["kind"] for x in mb)),
        },
        "panel_move_bound": [x["key"] for x in mb if x["panel"]],
    }
    return rows, summary


def _q(v):
    v = sorted(v)
    if not v:
        return None
    return {"n": len(v), "min": v[0], "median": v[len(v) // 2], "max": v[-1]}


def plan_vs_moves(ep):
    """Index-aligned planned against executed candidates, per plan (initial plan and replans)."""
    moves, out = ep.get("moves") or [], []
    for p in ep.get("plans") or []:
        if p.get("action") != "SELECT" or not p.get("steps"):
            continue
        start = (p.get("replan") or {}).get("after_moves", 0)
        for k, s in enumerate(p["steps"]):
            j = start + k
            if j >= len(moves) or moves[j].get("object") != s["object"]:
                break
            mv = moves[j]
            out.append({"plan": "replan" if p.get("replan") else "initial", "position": "first" if k == 0 else "later",
                        "same": s["candidate"] == mv.get("candidate"), "complete": bool(mv.get("complete")), "stop": bool(mv.get("stop"))})
    return out


def part2():
    dep = collections.Counter()
    for f in sorted(glob.glob(str(P2_DEV / "w*_T.jsonl"))):
        for line in open(f):
            for x in plan_vs_moves(json.loads(line).get("episode") or {}):
                k = (x["plan"], x["position"], "same" if x["same"] else "differs")
                dep[" ".join(k)] += 1
                dep[" ".join(k) + " complete"] += x["complete"]
                dep[" ".join(k) + " stop"] += x["stop"]
    br, rej = collections.Counter(), []
    for f in sorted(glob.glob(str(D2 / "w*_D2.jsonl"))):
        for line in open(f):
            d = json.loads(line)
        for b, R in d["branches"]["refusal"]["runs"].items():
            for r, v in R.items():
                steps = ((v.get("decision") or {}).get("plan") or {}).get("steps") or []
                for s, mv in zip(steps, v.get("moves") or []):
                    br[b + (" same" if s["candidate"] == mv.get("candidate") else " differs")] += 1
                sr = (v.get("safety") or {}).get("safety_rejection")
                if sr:
                    k = int(sr["move"])
                    planned = steps[k]["candidate"] if k < len(steps) else None
                    dispatched = sr["why"].split("candidate ")[1].split(" ")[0]
                    rej.append({"refusal": d["key"] if "key" in d else f, "branch": b, "repeat": r, "move": k,
                                "planned": planned, "dispatched": dispatched, "same": planned == dispatched})
    return {"deployed_p2_dev_episodes": dict(dep), "d2_branch_executed_moves": dict(br),
            "d2_c3_rejections": {"n": len(rej), "dispatched_equals_planned": sum(x["same"] for x in rej), "rows": rej}}


def main():
    rows, summary = part1()
    f060 = json.load(open(F060))["completeness"]
    res = {"schema": "att3.p0.analysis.v1", "exploratory": True, "part1_summary": summary, "part1_rows": rows,
           "f060_completeness": {lvl: {"terminal_planning_failures": v["terminal_planning_failures"], "mechanism": v["mechanism"],
                                       "variants_finding_a_sequence": v["variants_finding_a_sequence"]} for lvl, v in f060.items()},
           "part2_grasp_consistency": part2()}
    OUT.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"part1": summary, "part2": {k: v for k, v in res["part2_grasp_consistency"].items() if k != "d2_c3_rejections"},
                      "c3_rejections": {k: v for k, v in res["part2_grasp_consistency"]["d2_c3_rejections"].items() if k != "rows"}}, indent=1))


if __name__ == "__main__":
    main()
