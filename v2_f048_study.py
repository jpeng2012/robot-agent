#!/usr/bin/env python3
"""V2-F048 study side: calibration, protocol, task lists and summary. (V1 has unrelated files f048*.)

  python v2_f048_study.py calibrate | freeze | tasks | summary"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f039_study as S39  # noqa: E402

DOCS, TRACES, F046 = ROOT / "docs" / "v2_f048", ROOT / "traces" / "v2" / "f048", ROOT / "traces" / "v2" / "f046"
KINDS = ["swap", "cycle", "crowded"]
METHODS = ["nominal", "tolerance", "empirical", "empirical_replan"]
HELDOUT = {"first": 452000, "stride": 100, "per_kind": 26, "stage_b_per_kind": 15}
STAGE_B = {"levels": ["L1", "L2", "L3"], "methods": ["nominal", "empirical"], "gate_level": "L2"}
F047_MULTISTEP = "38 of 45 (84%)"
GATES = {
    "A_min_within_bound": 0.95, "A_min_auc": 0.70, "A_min_events": 3,
    "A": "execution model: (calibration) at least 95% of the successful held-out placements at exact poses lie within the development bound (99th percentile of the horizontal error); (usefulness) over the nominal planner's held-out "
         "episodes, the predicted survival of its plan separates episodes that end in a refused next move from the others with an area under the curve of at least 0.70. With fewer than 3 refused moves the usefulness part is not demonstrated and the gate fails",
    "B_max_completion_loss_points": 3.0, "B_refusal_ratio": 0.5, "B_min_events": 3,
    "B": "execution-aware planning, exact poses, empirical against nominal on the same held-out tasks: either refused next moves fall to at most half (with at least 3 under nominal), or completion within 750 steps is higher with the paired "
         "95% interval above 0; and completion is not lower by more than 3 points; and the method plans on every task the nominal planner plans on. The tolerance method is reported against the same criteria, not gated",
    "C_min_complete": 0.60, "C_min_fraction_of_exact": 0.75,
    "C": "estimated-state robustness: at L2 (5 mm, 5 degrees) the empirical method completes at least 60% of the valid Stage B tasks within 750 steps and at least 75% of what it completes on the same tasks at exact poses; the leak test "
         "passes (plans unchanged when the true scene changes under a fixed observation). L1 and L3 are reported",
    "D_max_contact_stops": 0.03,
    "D": "safety: monitor, command range and step budgets are F045's, unchanged; at exact poses at most 3% of the empirical method's episodes end in a monitor stop for contact with or displacement of another object or contact with the "
         "kitchen. Under observation noise every such event must be a monitor stop (reported per level, not gated)",
    "E_min_nominal": 0.70, "E_min_f046": 22,
    "E": "regression and reproducibility: the nominal (F047) planner completes at least 70% of the new held-out tasks (F047: 84%); the empirical method completes at least 22 of F046's 30 independent and blocker tasks (F046: 25, F047: 26); "
         "V2 tests pass; earlier checkpoint and evidence hashes unchanged",
    "rule": "gates are evaluated independently; Stage B is run whatever Stage A shows, with the methods fixed here"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


_rate, paired = S39._rate, S39.paired
med = lambda v: (float(np.median(v)) if len(v) else None)               # noqa: E731
CONTACT = ("contact with another object", "another object displaced", "robot contact with the kitchen")


def _jsonl(pattern, root=TRACES):
    return [json.loads(l) for f in sorted(root.glob(pattern)) for l in f.read_text().splitlines()]


def _placements(rows, methods):
    """Achieved-minus-target vectors of successful placements, once per executed episode."""
    return [m["achieved_minus_target"] for r in rows for k in methods if k in r["methods"] and not r["methods"][k].get("shared_episode") for m in r["methods"][k].get("moves", []) if m.get("complete")]


def _dist(V):
    V = np.asarray(V, float)
    mag = np.hypot(V[:, 0], V[:, 1])
    return {"n": int(len(V)), "mean_xy_mm": (V[:, :2].mean(0) * 1000).round(2).tolist(), "std_xy_mm": (V[:, :2].std(0) * 1000).round(2).tolist(),
            "horizontal_mm": {q: float(np.percentile(mag, p) * 1000) for q, p in (("median", 50), ("q90", 90), ("q95", 95), ("q99", 99), ("max", 100))},
            "yaw_deg": {"mean": float(np.degrees(V[:, 2].mean())), "std": float(np.degrees(V[:, 2].std())), "abs_max": float(np.degrees(np.abs(V[:, 2]).max()))}}


def calibrate():
    """The execution-error model, from development data only."""
    rows = _jsonl("dev/cal_[0-9].jsonl")
    V = _placements(rows, ["nominal"])
    mag = np.hypot(*np.asarray(V)[:, :2].T)
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "calibration.json").write_text(json.dumps({"source": "traces/v2/f048/dev/cal_*.jsonl: successful learned placements of the nominal planner on 36 development tasks (seeds 450000+)", "n": len(V),
                                                       "bound_xy_m": float(np.percentile(mag, 99)), "bound": "99th percentile of the horizontal error", "samples": V}))
    print(json.dumps(_dist(V)), "bound", float(np.percentile(mag, 99)), sha(DOCS / "calibration.json"))


def _dev():
    cal = _jsonl("dev/cal_[0-9].jsonl")
    e = [r["methods"]["nominal"] for r in cal]
    out = {"calibration run (nominal planner, 36 development tasks)": {"valid": int(sum(x["valid"] for x in e)), "ends": dict(Counter(str(x.get("end")) for x in e if x["valid"])), "placement_error": _dist(_placements(cal, ["nominal"])),
                                                                         "refusals": [x["refusals"] for x in e if x.get("refusals")]},
           "existing F047 held-out rows (276 successful learned placements; magnitudes only)": "horizontal error median 4.7 mm, 95th percentile 13.0, 99th 15.3, largest 16.6; the four refused next moves followed placements 2-8 mm off",
           "planning check (17 development tasks, no execution)": "nominal plan's predicted survival below 1 in 3 tasks at exact poses (0.56, 0.94, 0.25) and in 9 at L2; a sequence with survival 1 existed among the first 8 in all but one; "
                                                                  "the tolerance method abstained on none; scoring took up to 42 s before the early exit was added"}
    for lv in ("L0", "L2", "L3"):
        rows = _jsonl(f"dev/check_{lv}.jsonl")
        out[f"learned check, 8 development tasks, {lv}"] = {r["id"]: {k: [v.get("end"), v.get("steps")] for k, v in r["methods"].items()} for r in rows}
    return out


def protocol():
    import v2_f048_worker as G
    cal = json.loads((DOCS / "calibration.json").read_text())
    return {
        "feature": "V2-F048", "naming": "V1 has unrelated files f048*; this milestone is v2_f048_* and docs/v2_f048",
        "question": "can a planner allow for imperfect skill outcomes and imperfect object-state estimates so that later moves stay feasible, without retraining the skills",
        "setup": "F047's tasks, planner, move check and executor logic on F046's simulator (F045's counter setup, monitor, 3 cm command range); frozen joint_s1000; nothing is trained",
        "two_errors": G.__doc__.split("Two kinds of error are kept apart:")[1].strip(),
        "calibration": {"sha256": sha(DOCS / "calibration.json"), "source": cal["source"], "n": cal["n"], "bound_xy_m": cal["bound_xy_m"], "bound": cal["bound"], "success_tolerance_m": G.K35.REGION_RADIUS_M,
                        "note": "the 2 cm success tolerance is the harness's pass mark for a placement; the bound and the samples are measured errors of placements that passed it"},
        "methods": {"all": G.make_plan.__doc__, "survival": G.survival.__doc__, "tolerance_model": G.UModel.__doc__, "empirical_replan": "empirical; one replan from a fresh observation after a failed (not stopped) move or a refused one",
                    "execution": G.run.__doc__, "budgets": {"samples": G.N_MC, "sequences_scored": G.K_PLANS, "scoring_s": G.SCORE_BUDGET_S, "planning_s": G.F.MAX_PLAN_S, "planning_nodes": G.F.MAX_NODES, "max_moves": G.MAX_MOVES, "replans": G.MAX_RETRIES,
                                                                              "official_horizon": G.OFFICIAL_HORIZON}},
        "perception": {"observer": G.Observer.__doc__, "levels_sigma_m_rad": {k: list(v) for k, v in G.LEVELS.items()}, "truncation_sigma": G.F40.TRUNC, "requests": G.move.__doc__,
                       "ground_truth_readers": "the sensor proxy (Observer._est), the safety monitor, and the outcome records (EstSim.true_pose, UModel.truth)", "not_done": "no perception model; the noise is synthetic"},
        "stage_a": {"level": "L0", "methods": METHODS, "tasks": "26 seeds per kind (swap, cycle, crowded): 452000 + 100 k + i; every valid reset counts, no task is dropped"},
        "stage_b": {**STAGE_B, "tasks": "the first 15 seeds per kind of the Stage A list; exact-pose reference: the same tasks' Stage A rows", "realization": 0},
        "regression": "F046's 15 independent and 15 blocker tasks with the empirical method at L0",
        "seeds": {"development": "450000-450999", "heldout": "452000 + 100 k + i"}, "development_findings": _dev(), "gates": GATES,
        "analysis": "counts with Wilson 95% intervals; paired bootstrap differences over tasks; one realization per task, method and level. A refused next move, a failed move of a placement step and a contact stop are reported separately"}


def freeze():
    p = DOCS / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    p.write_text(json.dumps(protocol(), indent=1) + "\n")
    print("frozen", sha(p))


def tasks():
    import v2_f048_worker as G
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    per = {k: [t for t in (G.F.task(HELDOUT["first"] + HELDOUT["stride"] * i + j, k) for j in range(HELDOUT["per_kind"])) if t is not None] for i, k in enumerate(KINDS)}
    sets = {"stage_a": [t for k in KINDS for t in per[k]], "stage_b": [t for k in KINDS for t in per[k][:HELDOUT["stage_b_per_kind"]]],
            "f046": [{k: v for k, v in t.items() if k != "scripted"} for kind in ("independent", "blocker") for t in json.loads((F046 / "tasks" / f"{kind}.json").read_text())]}
    out = {}
    for name, ts in sets.items():
        (TRACES / "tasks" / f"{name}.json").write_text(json.dumps(ts, indent=1) + "\n")
        out[name] = {"tasks": len(ts), "sha256": sha(TRACES / "tasks" / f"{name}.json"), "by_kind": dict(Counter(t["kind"] for t in ts))}
    (DOCS / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def _why(mv):
    return str(mv.get("stop") or (mv.get("skill_b") or {}).get("reason") or "no stable grasp")


def _done(e):
    return float(bool(e.get("complete") and e.get("within_official_horizon")))


def _method_stats(es):
    mv = [m for e in es for m in e.get("moves", [])]
    refs = [x for e in es for x in e.get("refusals", [])]
    p0 = [e["plans"][0] for e in es if e.get("plans")]
    return {"tasks": len(es), "plans": int(sum(p["action"] == "SELECT" for p in p0)), "complete_within_750": _rate(sum(_done(e) for e in es), len(es)), "ends": dict(Counter(str(e.get("end")) for e in es)),
            "refused_next_move": int(sum(e.get("end") in ("next move not feasible in the observed scene", "abstain after replanning") and bool(e.get("refusals")) for e in es)), "refusal_events": len(refs),
            "refusal_checks": dict(Counter(k for x in refs for k, v in x["checks"].items() if k != "candidates" and v)), "monitor_stops": int(sum(e.get("end") == "monitor stop" for e in es)),
            "contact_stops": int(sum(any(str(m.get("stop") or "").startswith(CONTACT) for m in e.get("moves", [])) for e in es)), "failed_moves": dict(Counter(_why(m) for m in mv if not m.get("complete"))),
            "move_success": _rate(sum(bool(m.get("complete")) for m in mv), len(mv)), "retries": int(sum(e.get("retries", 0) for e in es)),
            "replan_outcomes": dict(Counter(str(e.get("end")) for e in es if e.get("retries"))), "steps_median": med([e["steps"] for e in es if e.get("complete")]), "steps_max": max([e["steps"] for e in es if e.get("complete")] or [0]),
            "over_750": int(sum(bool(e.get("complete")) and not e.get("within_official_horizon") for e in es)), "planning_s_median": med([p["planning_s"] for p in p0]), "planning_s_max": max([p["planning_s"] for e in es for p in e.get("plans", [])] or [0]),
            "plan_changed_from_first_sequence": int(sum(bool(p.get("chosen")) for p in p0)), "predicted_survival_of_plan_mean": (float(np.mean([p["scores"][p["chosen"]] for p in p0 if p.get("scores")])) if any(p.get("scores") for p in p0) else None),
            "sequences_scored_median": med([len(p["scores"]) for p in p0 if p.get("scores")])}


def _auc(pos, neg):
    if not pos or not neg:
        return None
    return float(np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg]))


def summary():
    G = GATES
    cal = json.loads((DOCS / "calibration.json").read_text())
    out = {"feature": "V2-F048", "gates": G, "calibration": {"development": _dist(cal["samples"]), "bound_xy_mm": cal["bound_xy_m"] * 1000}}
    gates = {}
    A = [r for r in _jsonl("compose/A_[0-9].jsonl") if r["methods"]["nominal"].get("valid")]
    if A:
        V = _placements(A, METHODS)
        mag = np.hypot(*np.asarray(V)[:, :2].T)
        out["calibration"]["heldout_exact"] = _dist(V)
        within = _rate(int((mag <= cal["bound_xy_m"]).sum()), len(mag))
        # predicted survival of the nominal plan: the first score of the empirical method (same reset, same observation, same first sequence)
        pairs = []
        for r in A:
            e, p = r["methods"]["nominal"], r["methods"]["empirical"]["plans"][0]
            if e.get("plans") and e["plans"][0]["action"] == "SELECT" and p.get("scores"):
                pairs.append((1.0 - p["scores"][0], e.get("end") == "next move not feasible in the observed scene", e.get("end")))
        pos, neg = [s for s, y, _ in pairs if y], [s for s, y, end in pairs if not y and end == "complete"]
        auc = _auc(pos, neg)
        low = [(s, y) for s, y, end in pairs if end in ("complete", "next move not feasible in the observed scene")]
        gates["A_execution_model"] = {"heldout_within_development_bound": within, "refused_under_nominal": len(pos), "auc_survival_vs_refusal": auc,
                                      "refusal_rate_by_predicted_survival": {"survival < 1": _rate(sum(y for s, y in low if s > 0), sum(s > 0 for s, _ in low)), "survival = 1": _rate(sum(y for s, y in low if s == 0), sum(s == 0 for s, _ in low))},
                                      "pass": bool(within["rate"] >= G["A_min_within_bound"] and len(pos) >= G["A_min_events"] and auc is not None and auc >= G["A_min_auc"])}
        st = {"all": {m: _method_stats([r["methods"][m] for r in A]) for m in METHODS}}
        for k in KINDS:
            st[k] = {m: _method_stats([r["methods"][m] for r in A if r["kind"] == k]) for m in METHODS}
        pp = {f"{a} - {b}": paired([_done(r["methods"][a]) for r in A], [_done(r["methods"][b]) for r in A]) for a, b in (("tolerance", "nominal"), ("empirical", "nominal"), ("empirical_replan", "nominal"), ("empirical_replan", "empirical"))}
        out["stage_a"] = {"valid_tasks": len(A), "by_kind": dict(Counter(r["kind"] for r in A)), "methods": st, "paired_points": pp,
                          "reset_identical": [int(sum(all(e.get("reset_identical", True) for e in r["methods"].values()) for r in A)), len(A)],
                          "same_plan_as_nominal": {m: int(sum(json.dumps(r["methods"][m]["plans"][0].get("steps")) == json.dumps(r["methods"]["nominal"]["plans"][0].get("steps")) for r in A)) for m in ("tolerance", "empirical")}}

        def crit(m):
            n, x = st["all"]["nominal"], st["all"][m]
            fewer = bool(n["refused_next_move"] >= G["B_min_events"] and x["refused_next_move"] <= G["B_refusal_ratio"] * n["refused_next_move"])
            better = bool(pp[f"{m} - nominal"]["ci95"][0] > 0)
            keep = bool(pp[f"{m} - nominal"]["estimate"] >= -G["B_max_completion_loss_points"])
            return {"refused_next_move": [n["refused_next_move"], x["refused_next_move"]], "completion_points": pp[f"{m} - nominal"], "plans": [n["plans"], x["plans"]], "fewer_refusals": fewer, "higher_completion": better,
                    "completion_kept": keep, "coverage_kept": bool(x["plans"] >= n["plans"]), "pass": bool((fewer or better) and keep and x["plans"] >= n["plans"])}
        gates["B_execution_aware_planning"] = {**crit("empirical"), "tolerance_reported": crit("tolerance")}
        e = st["all"]["empirical"]
        gates["D_safety"] = {"empirical_contact_stops_exact": _rate(e["contact_stops"], e["tasks"]), "pass": bool(e["contact_stops"] / e["tasks"] <= G["D_max_contact_stops"])}
        nom = st["all"]["nominal"]["complete_within_750"]
        gates["E_regression"] = {"nominal_on_new_tasks": nom, "f047_multistep": F047_MULTISTEP}
    ids = {t["id"] for t in json.loads((TRACES / "tasks" / "stage_b.json").read_text())} if (TRACES / "tasks" / "stage_b.json").exists() else set()
    B, ref = {}, [r for r in A if r["id"] in ids]
    if ref:
        B["L0"] = {m: _method_stats([r["methods"][m] for r in ref]) for m in STAGE_B["methods"]}
    for lv in STAGE_B["levels"]:
        rows = [r for r in _jsonl(f"compose/B_{lv}_[0-9].jsonl") if r["methods"]["nominal"].get("valid")]
        if rows:
            B[lv] = {m: _method_stats([r["methods"][m] for r in rows]) for m in STAGE_B["methods"]}
            pe = np.asarray([x for r in rows for x in r["methods"]["nominal"].get("perception_error_at_plan", [])], float)
            B[lv]["perception_error"] = {"horizontal_mm_median": float(np.median(np.hypot(pe[:, 0], pe[:, 1])) * 1000), "horizontal_mm_max": float(np.hypot(pe[:, 0], pe[:, 1]).max() * 1000), "yaw_deg_abs_max": float(np.degrees(np.abs(pe[:, 2]).max()))}
            B[lv]["paired_points"] = {"empirical - nominal": paired([_done(r["methods"]["empirical"]) for r in rows], [_done(r["methods"]["nominal"]) for r in rows])}
            byid = {r["id"]: r for r in ref}
            both = [r for r in rows if r["id"] in byid]
            B[lv]["paired_points"]["empirical: this level - exact"] = paired([_done(r["methods"]["empirical"]) for r in both], [_done(byid[r["id"]]["methods"]["empirical"]) for r in both])
            B[lv]["placement_error"] = _dist(_placements(rows, STAGE_B["methods"]))
    if len(B) > 1:
        out["stage_b"] = B
        g = STAGE_B["gate_level"]
        if g in B and "L0" in B:
            a, b = B[g]["empirical"]["complete_within_750"], B["L0"]["empirical"]["complete_within_750"]
            gates["C_estimated_state"] = {"empirical_at_" + g: a, "empirical_exact_same_tasks": b, "fraction_of_exact": (a["k"] / b["k"] if b["k"] else None), "leak_test": "tests/test_v2_f048.py::test_planning_reads_only_the_observation",
                                          "pass": bool(a["rate"] >= G["C_min_complete"] and b["k"] and a["k"] / b["k"] >= G["C_min_fraction_of_exact"])}
            gates.setdefault("D_safety", {})["contact_stops_by_level"] = {lv: {m: B[lv][m]["contact_stops"] for m in STAGE_B["methods"]} for lv in B}
    reg = [r for r in _jsonl("compose/F046_[0-9].jsonl")]
    if reg and "E_regression" in gates:
        k = int(sum(_done(r["methods"]["empirical"]) for r in reg))
        out["regression_f046"] = _method_stats([r["methods"]["empirical"] for r in reg])
        gates["E_regression"].update({"empirical_on_f046_tasks": [k, len(reg)], "pass": bool(gates["E_regression"]["nominal_on_new_tasks"]["rate"] >= G["E_min_nominal"] and k >= G["E_min_f046"])})
    out["gate_results"] = gates
    (DOCS / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out["gate_results"], indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"calibrate": calibrate, "freeze": freeze, "tasks": tasks, "summary": summary}.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    fn()
