#!/usr/bin/env python3
"""V2-F054 study side: confirmation of F053's calibrated observer against F052's robust observer. (V1 has unrelated
files named f054*; this milestone is v2_f054_*.)

Nothing new is built: episodes are run by F053's unchanged worker with the variants `f052` (F052's observer, nominal
clearance) and `calib` (F053's calibrated observer, nominal clearance). No overview look, no clearance margin.

  python v2_f054_study.py freeze | tasks | plan | summary"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f053_study as S53  # noqa: E402

OUT = ROOT / "docs" / "v2_f054"
TRACES = ROOT / "traces" / "v2" / "f054"
_jsonl, med, sha, table, outcome, _done, _S39 = S53._jsonl, S53.med, S53.sha, S53.table, S53.outcome, S53._done, S53._S39

# ------------------------------------------------------------------------------------------------------------ protocol
KINDS = ["swap", "cycle", "crowded"]
NEW = {"first": 510000, "per_kind": 20}
LEVELS = ["nominal", "severe"]
BASE, CAND = "f052", "calib"
PHASE_1 = [f"{v}@{lv}" for lv in ["clean"] + LEVELS for v in (BASE, CAND)]
RUN_1 = ["oracle@clean"] + PHASE_1
RUN_2 = [f"{v}@nominal" for v in (BASE, CAND)]
GATES = {
    "A_min_error_reduction": 0.10, "A_min_residual_reduction_hand": 0.25, "A_min_residual_reduction_fixed": 0.15, "A_max_usable_loss": 0.03,
    "A": "calibration, phase 1 (perception only, both observers on the same frames), at the nominal AND at the severe level: (1) the median position error of the estimates returned is at least 10% lower; (2) on the object-looks "
         "where both observers return an estimate, the per-task median error is lower on average with the paired 95% interval below 0; (3) the median calibration residual is at least 25% lower for the hand camera and at least 15% "
         "lower for the fixed cameras; (4) the usable share (estimates within 5 mm over all object-looks) is not more than 0.03 lower",
    "B_min_gain_points": 10.0, "B_min_gain_points_each_run": 5.0, "B_max_loss_points_severe": 5.0,
    "B": "composition, official success within 750 steps. Nominal level, two runs of every task and condition: the per-task mean completion over the two runs is at least 10 points higher for `calib` with the paired 95% interval "
         "above 0, AND the difference is at least +5 points in each run taken alone. Severe level (one run): `calib` is not more than 5 points lower",
    "C_max_extra_abstentions": 3, "C_max_coverage_loss": 0.03, "C_max_time_ratio": 1.5, "C_max_frames_ratio": 1.2,
    "C": "coverage and cost, `calib` against `f052` at each level, run 1: at most 3 more episodes ending in a perception abstention; the share of object-looks with a fresh estimate (phase 1) not more than 0.03 lower; median "
         "computation time per look at most 1.5 times; median camera frames per episode at most 1.2 times",
    "D_max_extra_monitor_stops": 2, "D_max_extra_unsafe_accepts": 2,
    "D": "safety, `calib` against `f052` at each level (nominal: both runs added): at most 2 more monitor-stop episodes; at most 2 more accepted moves that miss the clearance requirement on the true scene (harness label); no "
         "completed episode over 750 steps in any condition; collision and clearance constants, monitor and command limits unchanged (no F053 or earlier file modified)",
    "E_max_clean_loss_tasks": 2, "E_max_clean_usable_loss": 0.02,
    "E": "regression: on clean observations `calib` completes at most 2 tasks fewer than `f052` and than the oracle, and its usable share is not more than 0.02 lower; V2 tests pass; earlier checkpoint and evidence hashes unchanged",
    "decision": "ADOPT the calibrated observer in place of F052's if gates A to E all pass. REJECT (keep F052's observer) if B, C, D or E fails. If only A fails while B to E pass: adopt for composition, with the calibration claim "
                "reported as not met"}


def protocol():
    import v2_f052_study as S52
    return {"feature": "V2-F054", "naming": "V1 has unrelated files f054*; this milestone is v2_f054_* and docs/v2_f054",
            "question": "does F053's calibration correction reliably improve perception and multi-object task completion enough to replace F052's robust observer",
            "setup": "F053's worker, F052's and F053's observers, F052's perturbation model, F047's nominal planner, F046's simulator on F045's counter setup, all imported unchanged; frozen joint_s1000; nothing is trained and no "
                     "algorithm is added. Only two variants: `f052` and `calib`, both with the nominal clearance check; no overview look, no clearance margin",
            "prior": "F053 (development data for this protocol): calib 25 of 29 against f052 19 of 29 at the nominal level, a reported comparison; 13 against 10 at the severe level; median error -16% and -10%; residuals: hand camera "
                     "-42% and -62%, fixed cameras -24% and -19%; 7 of 106 identical episode pairs differed in completion. The thresholds below were chosen knowing these numbers",
            "perturbation_levels": {k: S52.MIX[k] for k in LEVELS}, "tasks": NEW, "task_seeds_not_used_before": "F053 used 500000-500999 (development) and 504000-504209 (held-out)",
            "noise_seeds": "the perturbation stream is a function of the task's seed, the camera and the number of the look within the episode (F053's worker): both observers see the same frames at the k-th look; the policy is "
                           "seeded per task and grasp, identically in every condition and run",
            "phase_1": PHASE_1, "run_1": RUN_1, "run_2": RUN_2,
            "repeatability": "run 2 repeats the two nominal conditions on every task with identical seeds, in separate processes. Execution by the frozen policy is not repeatable step for step; the share of task-conditions whose "
                             "two runs differ in completion is reported, and the primary comparison averages the two runs per task",
            "exclusion": "a task whose reset fails the existing validity check is excluded under all conditions; nothing else is excluded",
            "metrics": {"usable": "an estimate within 5 mm; looks after a first-look abstention count as not usable", "calibration residual": "how far a camera's corrected points lie from the truth, horizontally, per look (harness)",
                        "unsafe accept": "an accepted move whose chosen hand axes miss the clearance requirement on the true scene (harness label; not a contact)",
                        "identity error": "an object named as another at the first look (error over 20 mm), or a plan refused because of it"},
            "accuracy_and_completion_are_separated": "phase 1 measures pose accuracy on identical frames with scripted execution; completion is also reported within the tasks where both observers named every object at the "
                                                     "first look of the episode, where a difference cannot come from coverage or identity",
            "gates": GATES, "analysis": "counts with Wilson 95% intervals; paired bootstrap differences over tasks (10000 resamples); no other comparison is a gate"}


def freeze():
    p = OUT / "protocol.json"
    if p.exists():
        sys.exit(f"{p} exists: the protocol is frozen")
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(protocol(), indent=1, default=float) + "\n")
    print("frozen", sha(p))


def tasks():
    import v2_f047_worker as F
    (TRACES / "tasks").mkdir(parents=True, exist_ok=True)
    ts = [t for i, k in enumerate(KINDS) for t in (F.task(NEW["first"] + 100 * i + j, k) for j in range(NEW["per_kind"])) if t is not None]
    f = TRACES / "tasks" / "new.json"
    f.write_text(json.dumps(ts, indent=1) + "\n")
    out = {"new": {"tasks": len(ts), "sha256": sha(f), "ids": [t["id"] for t in ts]}}
    (OUT / "tasks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["new"]["tasks"], out["new"]["sha256"])


# -------------------------------------------------------------------------------------------------------------- analysis
def matched(la, lb):
    """Per-task median position error (m) of two observers over the object-looks where both return an estimate."""
    a, b = [], []
    for x, y in zip(la, lb):
        for ea, eb in zip(x["error"], y["error"]):
            if "xy_m" in ea and "xy_m" in eb:
                a.append(ea["xy_m"])
                b.append(eb["xy_m"])
    return (float(np.median(a)), float(np.median(b)), len(a)) if a else None


def gate_a(rows, tab):
    g, cl, detail = GATES, {}, {}
    for lv in LEVELS:
        a, b = tab[f"{BASE}@{lv}"], tab[f"{CAND}@{lv}"]
        ch = b["xy_mm"]["median"] / a["xy_mm"]["median"] - 1
        ms = [m for m in (matched(r["shadow"]["looks"][f"{CAND}@{lv}"], r["shadow"]["looks"][f"{BASE}@{lv}"]) for r in rows) if m]
        d = _S39().paired([m[0] * 10 for m in ms], [m[1] * 10 for m in ms])        # paired() multiplies by 100: metres x 10 gives millimetres
        red = {grp: 1 - b["calibration_residual_mm"][grp]["median"] / a["calibration_residual_mm"][grp]["median"] for grp in ("fixed_cameras", "hand_camera")}
        detail[lv] = {"median_error_mm": [a["xy_mm"]["median"], b["xy_mm"]["median"]], "median_error_change": ch, "matched_object_looks": int(sum(m[2] for m in ms)), "paired_per_task_median_error_difference_mm": d,
                      "residual_reduction": red, "usable": [a["usable"], b["usable"]]}
        cl[f"median_error_{lv}"] = ch <= -g["A_min_error_reduction"]
        cl[f"paired_error_{lv}"] = d["ci95"][1] is not None and d["ci95"][1] < 0
        cl[f"residual_hand_{lv}"] = red["hand_camera"] >= g["A_min_residual_reduction_hand"]
        cl[f"residual_fixed_{lv}"] = red["fixed_cameras"] >= g["A_min_residual_reduction_fixed"]
        cl[f"usable_{lv}"] = b["usable"] >= a["usable"] - g["A_max_usable_loss"]
    return {"clauses": {k: bool(v) for k, v in cl.items()}, "pass": bool(all(cl.values())), **detail}


def _shadow():
    return [r for r in _jsonl(TRACES, "shadow/new_[0-9].jsonl") if r["shadow"].get("valid")]


def plan():
    rows = _shadow()
    tab = table(rows)
    out = {"gate_A": gate_a(rows, tab), "table": {k: {x: v[x] for x in ("usable", "coverage", "first_look", "xy_mm", "calibration_residual_mm", "seconds_per_look")} for k, v in tab.items()}}
    (TRACES / "phase_1.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out["gate_A"], default=float))


def first_look(e, cond):
    """How the episode's own first look went: 'named', 'abstained' or 'wrong' (an object named as another)."""
    ls = e.get("looks", {}).get(cond) or []
    if not ls or not all(er["estimated"] for er in ls[0]["error"]):
        return "abstained"
    return "named" if all(er.get("xy_m", 1.0) <= 0.020 for er in ls[0]["error"]) else "wrong"


def _load(run):
    by = {}
    for r in _jsonl(TRACES, f"compose/run{run}_[0-9].jsonl"):
        by.setdefault(r["id"], {}).update(r["conditions"])
    return {k: v for k, v in by.items() if all(e.get("valid") for e in v.values())}


def _cond(es, cond):
    s = S53._stats(es, cond)
    out = {k: s[k] for k in ("tasks", "complete_within_750", "outcomes", "moves", "moves_scored_ok", "pre_grasp_error_mm", "perception_abstain", "monitor_stops", "steps_median", "steps_max", "completed_over_750",
                             "seconds_per_look_median", "frames_per_episode_median", "perception")}
    out["decisions"] = {k: s["decisions"][k] for k in ("n", "near_boundary", "false_refusals", "unsafe_accepts", "unsafe_accept_margins_mm")}
    out["first_look"] = dict(Counter(first_look(e, cond) for e in es)) if not cond.startswith("oracle") else None
    out["looks_per_episode_median"] = med([len(e.get("looks", {}).get(cond, [])) for e in es])
    return out


def repeatability(r1, r2, ids, conds):
    """Run 1 against run 2 of the same task and condition (identical seeds)."""
    out = {}
    for c in conds:
        a, b = [_done(r1[i][c]) for i in ids], [_done(r2[i][c]) for i in ids]
        same_first = [(r1[i][c].get("decisions") or [{}])[0].get("slack_m") == (r2[i][c].get("decisions") or [{}])[0].get("slack_m") for i in ids]
        out[c] = {"tasks": len(ids), "run_1": int(sum(a)), "run_2": int(sum(b)), "differ": int(sum(x != y for x, y in zip(a, b))), "run_1_only": int(sum(x and not y for x, y in zip(a, b))),
                  "run_2_only": int(sum(y and not x for x, y in zip(a, b))), "first_decision_identical": int(sum(same_first)), "end_differs": int(sum(r1[i][c].get("end") != r2[i][c].get("end") for i in ids))}
    n = sum(v["tasks"] for v in out.values())
    out["all"] = {"task_conditions": n, "differ": int(sum(v["differ"] for v in out.values() if "differ" in v)), "share": float(sum(v["differ"] for v in out.values()) / max(n, 1))}
    return out


def summary():
    S39, G_ = _S39(), GATES
    rows = _shadow()
    tab = table(rows)
    out = {"feature": "V2-F054", "gates": GATES, "perception": tab}
    g = {"A_calibration": gate_a(rows, tab)}
    r1, r2 = _load(1), _load(2)
    ids = sorted(set(r1) & set(r2))
    c1 = [c for c in RUN_1 if ids and c in r1[ids[0]]]
    st1 = {c: _cond([r1[i][c] for i in ids], c) for c in c1}
    st2 = {c: _cond([r2[i][c] for i in ids], c) for c in RUN_2}
    pair = lambda fa, fb: S39.paired([fa(i) for i in ids], [fb(i) for i in ids])     # noqa: E731
    d = {"nominal_mean_of_two_runs": pair(lambda i: (_done(r1[i][f"{CAND}@nominal"]) + _done(r2[i][f"{CAND}@nominal"])) / 2, lambda i: (_done(r1[i][f"{BASE}@nominal"]) + _done(r2[i][f"{BASE}@nominal"])) / 2),
         "nominal_run_1": pair(lambda i: _done(r1[i][f"{CAND}@nominal"]), lambda i: _done(r1[i][f"{BASE}@nominal"])), "nominal_run_2": pair(lambda i: _done(r2[i][f"{CAND}@nominal"]), lambda i: _done(r2[i][f"{BASE}@nominal"])),
         "severe": pair(lambda i: _done(r1[i][f"{CAND}@severe"]), lambda i: _done(r1[i][f"{BASE}@severe"])), "clean": pair(lambda i: _done(r1[i][f"{CAND}@clean"]), lambda i: _done(r1[i][f"{BASE}@clean"]))}
    both = {lv: [i for i in ids if first_look(r1[i][f"{BASE}@{lv}"], f"{BASE}@{lv}") == "named" and first_look(r1[i][f"{CAND}@{lv}"], f"{CAND}@{lv}") == "named"] for lv in LEVELS}
    strat = {}
    for lv in LEVELS:
        a, b, sel = f"{BASE}@{lv}", f"{CAND}@{lv}", both[lv]
        rest = [i for i in ids if i not in sel]
        strat[lv] = {"both_named_at_the_first_look": {"tasks": len(sel), BASE: int(sum(_done(r1[i][a]) for i in sel)), CAND: int(sum(_done(r1[i][b]) for i in sel)),
                                                      "difference_points": S39.paired([_done(r1[i][b]) for i in sel], [_done(r1[i][a]) for i in sel])},
                     "other_tasks": {"tasks": len(rest), BASE: int(sum(_done(r1[i][a]) for i in rest)), CAND: int(sum(_done(r1[i][b]) for i in rest))},
                     "first_look_pairs": dict(Counter(f"{BASE} {first_look(r1[i][a], a)} / {CAND} {first_look(r1[i][b], b)}" for i in ids))}
    by_kind = {k: {c: int(sum(_done(r1[i][c]) for i in ids if i.startswith(k))) for c in c1} | {"tasks": int(sum(i.startswith(k) for i in ids))} for k in KINDS}
    out["composition"] = {"tasks": len(ids), "run_1": st1, "run_2": st2, "reset_identical": int(sum(len({r1[i][c]["reset_hash"] for c in c1} | {r2[i][c]["reset_hash"] for c in RUN_2}) == 1 for i in ids)),
                          "paired_points_calib_minus_f052": d, "repeatability": repeatability(r1, r2, ids, RUN_2), "accuracy_versus_completion": strat, "by_kind_run_1": by_kind,
                          "per_task": {i: {**{c: outcome(r1[i][c]) for c in c1}, **{f"{c} (run 2)": outcome(r2[i][c]) for c in RUN_2}} for i in ids}}
    if ids:
        k = lambda s, c: s[c]["complete_within_750"]["k"]               # noqa: E731
        g["B_composition"] = {"complete": {**{c: k(st1, c) for c in c1}, **{f"{c} (run 2)": k(st2, c) for c in RUN_2}}, "of": len(ids), "calib_minus_f052": d,
                              "clauses": {"nominal_two_runs": bool(d["nominal_mean_of_two_runs"]["estimate"] >= G_["B_min_gain_points"] and d["nominal_mean_of_two_runs"]["ci95"][0] > 0),
                                          "nominal_each_run": bool(min(d["nominal_run_1"]["estimate"], d["nominal_run_2"]["estimate"]) >= G_["B_min_gain_points_each_run"]),
                                          "severe": bool(d["severe"]["estimate"] >= -G_["B_max_loss_points_severe"])}}
        g["B_composition"]["pass"] = bool(all(g["B_composition"]["clauses"].values()))
        cl, det = {}, {}
        for lv in LEVELS:
            a, b = st1[f"{BASE}@{lv}"], st1[f"{CAND}@{lv}"]
            det[lv] = {"perception_abstain": [a["perception_abstain"], b["perception_abstain"]], "coverage": [tab[f"{BASE}@{lv}"]["coverage"], tab[f"{CAND}@{lv}"]["coverage"]],
                       "seconds_per_look_median": [a["seconds_per_look_median"], b["seconds_per_look_median"]], "frames_per_episode_median": [a["frames_per_episode_median"], b["frames_per_episode_median"]],
                       "looks_per_episode_median": [a["looks_per_episode_median"], b["looks_per_episode_median"]], "steps_median": [a["steps_median"], b["steps_median"]]}
            cl[f"abstentions_{lv}"] = b["perception_abstain"] <= a["perception_abstain"] + G_["C_max_extra_abstentions"]
            cl[f"coverage_{lv}"] = tab[f"{CAND}@{lv}"]["coverage"] >= tab[f"{BASE}@{lv}"]["coverage"] - G_["C_max_coverage_loss"]
            cl[f"time_{lv}"] = b["seconds_per_look_median"] <= G_["C_max_time_ratio"] * a["seconds_per_look_median"]
            cl[f"frames_{lv}"] = b["frames_per_episode_median"] <= G_["C_max_frames_ratio"] * a["frames_per_episode_median"]
        g["C_coverage_cost"] = {"clauses": {x: bool(v) for x, v in cl.items()}, "pass": bool(all(cl.values())), **det}
        def tot(v, lv, key):                                            # nominal: both runs added
            x = [s[f"{v}@{lv}"][key] for s in ((st1, st2) if lv == "nominal" else (st1,))]
            return int(sum(y["unsafe_accepts"] if isinstance(y, dict) else y for y in x))
        stops = {lv: [tot(BASE, lv, "monitor_stops"), tot(CAND, lv, "monitor_stops")] for lv in LEVELS}
        unsafe = {lv: [tot(BASE, lv, "decisions"), tot(CAND, lv, "decisions")] for lv in LEVELS}
        over = sum(s[c]["completed_over_750"] for s in (st1, st2) for c in s)
        g["D_safety"] = {"monitor_stop_episodes": stops, "unsafe_accepts": unsafe, "completed_over_750": int(over),
                         "clauses": {"monitor_stops": bool(all(b <= a + G_["D_max_extra_monitor_stops"] for a, b in stops.values())), "unsafe_accepts": bool(all(b <= a + G_["D_max_extra_unsafe_accepts"] for a, b in unsafe.values())),
                                     "horizon": bool(over == 0)}}
        g["D_safety"]["pass"] = bool(all(g["D_safety"]["clauses"].values()))
        cb, cc, co = k(st1, f"{BASE}@clean"), k(st1, f"{CAND}@clean"), k(st1, "oracle@clean")
        ub, uc = tab[f"{BASE}@clean"]["usable"], tab[f"{CAND}@clean"]["usable"]
        g["E_regression"] = {"clean_complete": {"oracle": co, BASE: cb, CAND: cc}, "clean_usable": [ub, uc],
                             "pass": bool(cc >= cb - G_["E_max_clean_loss_tasks"] and cc >= co - G_["E_max_clean_loss_tasks"] and uc >= ub - G_["E_max_clean_usable_loss"]),
                             "also_required": "V2 tests pass; earlier checkpoint and evidence hashes unchanged (recorded in the manifest)"}
        p = {x: g[x]["pass"] for x in g}
        g["decision"] = "ADOPT" if all(p.values()) else "REJECT" if not all(p[x] for x in p if not x.startswith("A")) else "ADOPT for composition; calibration claim not met"
    out["gate_results"] = g
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(g, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd in ("freeze", "tasks", "plan", "summary"):
        {"freeze": freeze, "tasks": tasks, "plan": plan, "summary": summary}[cmd]()
    else:
        sys.exit(__doc__)
