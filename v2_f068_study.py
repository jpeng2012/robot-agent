#!/usr/bin/env python3
"""V2-F068: where the remaining end-to-end failures of the adopted system come from, and what the recurring safety
stops of the fine-tuned policy are. DIAGNOSTIC ONLY: no controller, planner, observer, monitor, policy or evaluator
is changed, and nothing here is a candidate for adoption. System studied: F063 controller, F067 B2 policy, v2-sym.

  python v2_f068_study.py freeze     docs/v2_f068/protocol.json and traces/v2/f068/freeze_hashes.txt (refuses to overwrite)
  python v2_f068_study.py summary    docs/v2_f068/{taxonomy,counterfactuals,safety,summary}.json

Evidence, never mixed in one count:
  RECORDED     F067's B2 end-to-end rows at nominal noise (traces/v2/f067/e2e/B2, 122 valid episodes, 35 failures)
               and the six other policies' rows on the same tasks (F066 and F067). Nothing is rerun for these.
  DIAGNOSTIC   one NEW episode of the unchanged system for each of the 33 failures that end without reaching the goal
               (v2_f068_worker.diagnose), with F060's read-only taps and counterfactuals. A diagnostic episode is
               another draw of the same task, repetition and policy seeds, not the recorded episode; its
               counterfactuals are used for a recorded failure only when it ends the same way (MATCH).
  SAFETY       F066's single-object episode on the seven held-out scenes where a fine-tuned run stopped on kitchen
               contact or joint margin: B2 and F038 with five policy draws each (draws 0 and 1 are F067's trials),
               and the scripted experts once, with a read-only tap on the monitor (v2_f068_worker.safety)."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT, TRACES = ROOT / "docs" / "v2_f068", ROOT / "traces" / "v2" / "f068"
COND, HORIZON = "contained_sym@nominal", 750
POLICIES = {"A": ROOT / "traces/v2/f066/e2e/A", "B1": ROOT / "traces/v2/f066/e2e/B", "C1": ROOT / "traces/v2/f066/e2e/C",
            "B2": ROOT / "traces/v2/f067/e2e/B2", "C2": ROOT / "traces/v2/f067/e2e/C2", "B3": ROOT / "traces/v2/f067/e2e/B3", "C3": ROOT / "traces/v2/f067/e2e/C3"}
AIM_M = 0.010                       # F062: a grasp aimed further than this from the object's true position is a wrong action target (state, not execution)

CATEGORIES = {
    1: "missing object observation",
    2: "identity ambiguity requiring correct abstention",
    3: "object pose or geometry estimation failure",
    4: "planner search incompleteness or missing recovery",
    5: "incorrect or overly conservative feasibility check",
    6: "no feasible sequence under current constraints",
    7: "manipulation-policy execution failure",
    8: "post-action state mismatch",
    9: "harness-event or budget limitation",
    10: "other or insufficient evidence",
}
RULES = [
    "the primary category is the earliest causal failure; the rules are applied in this order and the first that applies decides",
    "9: the goals are met but after the 750-step budget",
    "an accepted move that did not complete, before the episode's end: 3 if the grasp was aimed more than AIM_M from the object's true position (or at a wrong object), otherwise 7",
    "perception abstain: 2 if the harness displaced both look-alikes (identity unobservable; a correct safety abstention, not a defect), otherwise 1",
    "abstain before any move (no initial plan), from the MATCHED diagnostic plan decision: 4 if the stronger search on the ESTIMATED state (C) finds a sequence; else 3 if the unchanged planner finds one on true poses (B1), true sizes (B3) or the true scene (B2); else, on the true scene with one search setting changed (completeness): 4 if found with the finer grid, 9 if found only with four moves beyond the moves left, 5 if found only with a relaxed body gap, joint margin or carry and the scripted reference executes it, 6 otherwise",
    "refusal of the next move: 3 if the RECORDED planner test of the refused move on the true scene accepts it (harness_move_check_on_truth); otherwise from the MATCHED diagnostic refusal: 4 if a sequence exists on the system's own estimated state for the moves left (replan A; F063 does not replan); 8 if the refused move passes as planned and on the true initial scene with the planned placements but fails with the actual placements; 3 if a sequence exists on the true scene for the moves left (replan B2); then the completeness rules of the initial abstention; 5 also if the scripted reference executes the refused move itself",
    "10 when the rule needs a diagnostic decision and the diagnostic episode does not MATCH",
]
MATCH = "the diagnostic episode ends with the same end as the recorded one; for a refusal, the same refused object after the same number of moves"
BOUNDS = {
    "theoretical": "every failure resolved except correct safety abstentions (category 2)",
    "reference_planning": "a counterfactual plan exists for the failure (C, B1, B2, B3, a completeness setting, or the end-point plan on the true scene), from the matched diagnostic episode or the recorded truth test",
    "scripted_execution": "the scripted experts complete that plan from the copied simulator state within the steps left in the 750-step budget",
    "learned_execution_of_counterfactual_plan": "the B2 policy completes that plan from the copied simulator state within the steps left; a diagnostic counterfactual, NOT a measured improvement of the system",
}
SAFETY = {"scenes": [["cinnamon", 670406], ["honey_3", 670704], ["turmeric_6", 671319], ["mustard_10", 671109], ["mustard_10", 671114], ["cinnamon_2", 670922], ["turmeric_4", 671416]],
          "arms": {"expert": [0], "B2": [0, 1, 2, 3, 4], "A": [0, 1, 2, 3, 4]},
          "measures": ["stop kind and the monitor's own trigger", "minimum true distance between the arm and gripper collision geometry and the kitchen's collision geometry (MuJoCo mj_geomDistance, 10 cm cutoff)",
                       "the touching pair when the monitor reports kitchen contact", "minimum joint margin and its joint against the monitor limit", "end-effector path, and its largest distance from the scripted expert's path on the same scene"],
          "cause_rule": "a stop kind that the scripted experts also produce on the scene with the same selected grasp candidate is a property of the scene and the candidate's required motion, not of the learned policy's action distribution; one that B2 produces and the experts do not is attributed to the policy"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rows(d):
    out = {}
    for f in sorted(Path(d).glob("rep*_*.jsonl")):
        rep = int(f.name.split("_")[0][3:])
        for x in f.read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                out[(r["id"], rep)] = r
    return out


def done(e):
    return bool(e.get("valid") and e.get("complete") and e["steps"] <= HORIZON)


def failures(pol="B2"):
    return {k: r["conditions"][COND] for k, r in _rows(POLICIES[pol]).items() if r["conditions"][COND].get("valid") and not done(r["conditions"][COND])}


# ------------------------------------------------------------------------------------------------- classification
def _match(e, d):
    if d is None:
        return False
    x = d["episode"]
    if x.get("end") != e.get("end"):
        return False
    if e.get("end") == "next move not feasible in the observed scene":
        r0, r1 = (e.get("refusals") or [{}])[-1], (x.get("refusals") or [{}])[-1]
        return r0.get("object") == r1.get("object") and r0.get("after_moves") == r1.get("after_moves")
    return True


def _terminal(d):
    return next((p for p in d["points"] if p.get("terminal") and p.get("kind") in ("plan", "refusal")), None) if d else None


def _completeness(p):
    """Category from the true-scene completeness search of a terminal point (no sequence for the moves left)."""
    c = {k: v["action"] == "SELECT" for k, v in (p.get("completeness") or {}).items()}
    seq = {s["found_with"]: s for s in (p.get("reference") or {}).get("sequences", [])}
    if c.get("fine_grid"):
        return 4, "found on the true scene with the finer placement grid"
    if c.get("moves_4"):
        return 9, "found on the true scene only with four moves beyond the moves left"
    relaxed = [k for k in ("body_gap_0", "joint_margin_0", "min_carry_2cm", "all") if c.get(k)]
    if relaxed and any((seq.get(k) or {}).get("complete") for k in relaxed):
        return 5, f"found only with {relaxed} and the scripted reference executes it"
    if ((p.get("reference") or {}).get("move") or {}).get("ok"):
        return 5, "the scripted reference executes the refused move itself"
    return 6, "no sequence on the true scene under any completeness setting that the reference executes"


def classify(e, d):
    """(category, reason, evidence) of one recorded failure; d: its diagnostic row or None."""
    if e.get("complete"):
        return 9, f"goals met after {e['steps']} steps (budget {HORIZON})", "recorded"
    for m in e.get("moves", []):
        if not m.get("complete") or m.get("stop"):
            if m.get("wrong_object") or (m.get("harness_aim_error_m") or 0) > AIM_M:
                return 3, f"accepted move of {m.get('name')} aimed {m.get('harness_aim_error_m')} m from the object", "recorded"
            return 7, f"accepted move of {m.get('name')} failed in execution: {_why(m)}", "recorded"
    end = e.get("end")
    if end == "perception abstain":
        if (e.get("event") or {}).get("look_alikes_both_displaced"):
            return 2, "both look-alikes displaced by the harness: identity unobservable", "recorded"
        return 1, f"after a {(e.get('event') or {}).get('kind')} event: {_last_why(e)}", "recorded"
    if end == "next move not feasible in the observed scene" and (e.get("refusals") or [{}])[-1].get("harness_move_check_on_truth"):
        return 3, "the planner accepts the refused move on the true scene (recorded test)", "recorded"
    if not _match(e, d):
        return 10, "the decision needs the diagnostic episode, which did not end the same way", "diagnostic, unmatched"
    p = _terminal(d)
    if p is None:
        return 10, "no terminal decision tapped", "diagnostic"
    if end == "abstain":
        if any(v["action"] == "SELECT" for v in (p.get("C") or {}).values()):
            return 4, "a stronger search on the estimated state finds a sequence", "diagnostic"
        half = [k for k in ("B1", "B3") if p[k]["action"] == "SELECT"]
        if half or p["B2"]["action"] == "SELECT":
            return 3, "the unchanged planner finds a sequence with " + (" or ".join({"B1": "true poses", "B3": "true sizes"}[k] for k in half) if half else "the true scene only (poses and sizes)"), "diagnostic"
        c, why = _completeness(p)
        return c, why, "diagnostic"
    rp, ch = p.get("replan") or {}, p.get("chain") or {}
    if (rp.get("A") or {}).get("action") == "SELECT":
        return 4, "a sequence exists on the estimated state for the moves left; F063 does not replan", "diagnostic"
    if ch.get("as_planned") and ch.get("true_initial_with_planned_placements") and ch.get("true_initial_with_actual_placements") is False:
        return 8, "the refused move fails only with the earlier moves' actual placements", "diagnostic"
    if (rp.get("B2") or {}).get("action") == "SELECT":
        return 3, "a sequence exists on the true scene for the moves left", "diagnostic"
    c, why = _completeness(p)
    return c, why, "diagnostic"


def _why(m):
    a, b = m.get("skill_a") or {}, m.get("skill_b") or {}
    return a.get("stop") or ("no stable grasp" if a and not a.get("stable_grasp") else None) or b.get("reason") or b.get("stop") or "placement verdict failed"


def _last_why(e):
    L = list(e.get("looks", {}).values())
    return (L[0][-1].get("why_abstain") if L and L[0] else None) or "no reason recorded"


def _plans(e, d, cat):
    """The counterfactual plan of a failure (for the bounds) and its scripted and learned executions, steps left."""
    left = HORIZON - int(e.get("steps") or 0)
    if not _match(e, d):
        return None
    p = _terminal(d) or next((q for q in d["points"] if q.get("kind") == "end"), None)
    if p is None:
        return None
    if p.get("kind") == "end":
        found = p["B2"]["action"] == "SELECT" or any(v["action"] == "SELECT" for v in (p.get("completeness") or {}).values())
        ref, lrn, left = p.get("reference"), p.get("L"), HORIZON - int(p.get("steps_spent") or 0)
    else:
        base = (p.get("replan") or {}).get("B2") if p["kind"] == "refusal" else p.get("B2")
        found = any(v.get("action") == "SELECT" for v in [base or {}, p.get("B1") or {}, p.get("B3") or {}, *(p.get("C") or {}).values(), *(p.get("completeness") or {}).values()])
        seqs = (p.get("reference") or {}).get("sequences") or []
        ref, lrn = (seqs[0] if seqs else None), p.get("L")
        left = HORIZON - int(d["episode"].get("steps") or 0)
    ok = lambda x: bool(x and x.get("complete") and int(x.get("steps") or 0) <= left)     # noqa: E731
    return {"plan_found": bool(found), "scripted_completes": ok(ref), "learned_completes": ok(lrn), "steps_left": left,
            "scripted": None if not ref else {k: ref.get(k) for k in ("end", "steps", "complete", "found_with")}, "learned": None if not lrn else {k: lrn.get(k) for k in ("end", "steps", "complete", "found_with")}}


def taxonomy():
    rec = failures("B2")
    diag = {}
    for f in sorted((TRACES / "diag").glob("*.jsonl")):
        for x in f.read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                diag[(r["id"], int(r["rep"]))] = r
    other = {p: _rows(d) for p, d in POLICIES.items()}
    items = []
    for k, e in sorted(rec.items()):
        d = diag.get(k)
        cat, why, ev = classify(e, d)
        x = d["episode"] if d else None
        tp = _terminal(d)
        items.append({"task": k[0], "rep": k[1], "family": k[0].split("_")[0] + "_" + k[0].split("_")[1], "category": cat, "category_name": CATEGORIES[cat], "reason": why, "evidence": ev,
                      "recorded": {"end": e.get("end"), "steps": e["steps"], "moves": len(e["moves"]), "moves_completed": sum(bool(m.get("complete")) for m in e["moves"]), "event": (e.get("event") or {}).get("kind"),
                                   "task_object_displaced": (e.get("event") or {}).get("task_object_displaced"), "both_look_alikes_displaced": bool((e.get("event") or {}).get("look_alikes_both_displaced")),
                                   "plans": [p.get("action") for p in e.get("plans", [])], "refusal": (e.get("refusals") or [None])[-1], "last_look": _last_why(e) if e.get("end") == "perception abstain" else None,
                                   "harness_plan_on_truth": e.get("harness_plan_on_truth"), "goals_met": e.get("goals_met"), "steps_left": HORIZON - int(e["steps"])},
                      "diagnostic": None if d is None else {"end": x.get("end"), "steps": x.get("steps"), "match": _match(e, d), "consistent": [p.get("consistent") for p in d["points"] if "consistent" in p],
                                                            "terminal": None if tp is None else {kk: (tp.get(kk) or {}).get("action") if isinstance(tp.get(kk), dict) and "action" in (tp.get(kk) or {}) else None for kk in ("A", "B1", "B2", "B3")},
                                                            "C": None if tp is None else {kk: v["action"] for kk, v in (tp.get("C") or {}).items()},
                                                            "completeness": None if tp is None else {kk: v["action"] for kk, v in (tp.get("completeness") or {}).items()},
                                                            "replan": None if tp is None or "replan" not in tp else {kk: v["action"] for kk, v in tp["replan"].items()},
                                                            "chain": None if tp is None else tp.get("chain"), "radius": None if tp is None else tp.get("radius"), "pose_error": None if tp is None else tp.get("pose_error")},
                      "counterfactual": _plans(e, d, cat),
                      "other_policies_fail": {p: (not done(other[p][k]["conditions"][COND])) if k in other[p] and other[p][k]["conditions"][COND].get("valid") else None for p in POLICIES}})
    return items


# ------------------------------------------------------------------------------------------------------------ safety
def _path_gap(a, b):
    """Largest distance from a point of path a to the nearest point of path b (m)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return None
    return float(max(np.min(np.linalg.norm(b - p, axis=1)) for p in a))


def safety():
    rows = [json.loads(x) for f in sorted((TRACES / "safety").glob("*.jsonl")) for x in f.read_text().splitlines() if x.strip()]
    by = defaultdict(list)
    for r in rows:
        by[(r["object"], r["seed"])].append(r)
    out = {}
    for (o, s), rs in by.items():
        ex = next((r for r in rs if r["arm"] == "expert"), None)
        expath = [t["eef"] for t in ex["trace"]] if ex else []
        sc = {"candidate": sorted({r["candidate"] for r in rs if r["candidate"]}), "arms": {}}
        for arm in ("expert", "B2", "A"):
            a = [r for r in rs if r["arm"] == arm]
            sc["arms"][arm] = [{"draw": r["draw"], "complete": r["outcome"].get("complete"), "stop": r["outcome"].get("stop"), "stage": "place" if (r["outcome"].get("skill_b") is not None) else "grasp",
                                "skill_b_reason": (r["outcome"].get("skill_b") or {}).get("reason"), "min_kitchen_m": r["min_kitchen_m"], "min_margin_rad": r["min_margin_rad"],
                                "min_margin_joint": (int(np.argmin(np.min(np.array([t["margin"] for t in r["trace"]]), axis=0))) + 1) if r["trace"] else None,
                                "contact_pairs": sorted({tuple(c[:2]) for t in r["trace"] for c in (t.get("kitchen_contacts") or [])}),
                                "path_gap_to_expert_m": _path_gap([t["eef"] for t in r["trace"]], expath) if arm != "expert" else None, "monitor_calls": r["monitor_calls"]} for r in sorted(a, key=lambda r: r["draw"])]
        kinds = {arm: Counter(x["stop"] for x in v) for arm, v in sc["arms"].items()}
        exs = (sc["arms"]["expert"] or [{}])[0].get("stop")
        b2s = [x["stop"] for x in sc["arms"]["B2"] if x["stop"]]
        sc["summary"] = {"stops": {arm: dict(k) for arm, k in kinds.items()},
                         "expert_stops_the_same_way": bool(exs and b2s and all(x == exs for x in b2s)),
                         "attributed_to": ("scene and grasp-candidate motion (the scripted experts stop the same way)" if exs and b2s and any(x == exs for x in b2s) else "the learned policy" if b2s else "no B2 stop in these draws")}
        out[f"{o}:{s}"] = sc
    return out


# ------------------------------------------------------------------------------------------------------------- main
def freeze():
    f = OUT / "protocol.json"
    if f.exists():
        sys.exit(f"{f} exists")
    OUT.mkdir(parents=True, exist_ok=True)
    p = {"feature": "V2-F068", "kind": "diagnostic only; nothing adopted", "frozen_before": "any diagnostic episode of the full runs (one pilot diagnostic episode and three pilot safety episodes were run to develop the taps; they are not used)",
         "system": {"controller": "F063 (1f97ff8), condition contained", "policy": "F067 B2 (docs/v2_baseline_policy.json)", "evaluator": "v2-sym"},
         "recorded_failures": {"source": "traces/v2/f067/e2e/B2, condition contained_sym@nominal", "count": len(failures("B2"))},
         "categories": CATEGORIES, "rules": RULES, "aim_m": AIM_M, "match": MATCH, "bounds": BOUNDS, "safety": SAFETY,
         "counterfactuals": {"A": "recorded state, unchanged planner (must reproduce the decision)", "B1": "true poses, estimated sizes and obstacle", "B3": "true sizes and obstacle, estimated poses", "B2": "true scene (poses and sizes)",
                             "C": "estimated state with a stronger search: each completeness setting on the episode's own model", "D": "true scene with the completeness settings (oracle state plus reference planning)",
                             "reference": "scripted experts execute a found sequence from the copied simulator state", "L": "the B2 policy executes the same sequence from the same state (diagnostic only)"},
         "not_changed": "controller, planner, observer, monitor, thresholds, policy, evaluator, tasks; ground truth is read for records only",
         "inputs_sha256": {"traces/v2/f068/episodes.json": sha(TRACES / "episodes.json"), "traces/v2/f068/scenes.json": sha(TRACES / "scenes.json")},
         "code_sha256": {f: sha(ROOT / f) for f in ("v2_f068_worker.py", "v2_f068_study.py", "v2_f060_worker.py", "v2_baseline_policy.py")}}
    f.write_text(json.dumps(p, indent=1) + "\n")
    files = ["v2_f068_worker.py", "v2_f068_study.py", "traces/v2/f068/episodes.json", "traces/v2/f068/scenes.json", "traces/v2/f068/run.sh", "docs/v2_f068/protocol.json"]
    (TRACES / "freeze_hashes.txt").write_text("".join(f"{sha(ROOT / x)}  {x}\n" for x in files))
    print(sha(f))


def summary():
    items = taxonomy()
    cats = Counter(i["category"] for i in items)
    n = len(items)
    tab = {}
    for c in sorted(cats):
        its = [i for i in items if i["category"] == c]
        cf = [i["counterfactual"] for i in its if i["counterfactual"]]
        tab[c] = {"name": CATEGORIES[c], "failures": len(its), "fraction": len(its) / n, "tasks": sorted({i["task"] for i in its}),
                  "with_counterfactual": len(cf), "plan_found": sum(x["plan_found"] for x in cf), "scripted_completes": sum(x["scripted_completes"] for x in cf), "learned_completes": sum(x["learned_completes"] for x in cf),
                  "correct_safety_abstention": c == 2, "all_seven_policies_fail": sum(all(v for v in i["other_policies_fail"].values() if v is not None) for i in its)}
    recorded_truth_accepts = [i for i in items if i["evidence"] == "recorded" and i["category"] == 3]
    bound = {"episodes": 122, "completed": 122 - n - 0, "failures": n,
             "theoretical": n - cats.get(2, 0),
             "reference_planning": sum(bool(i["counterfactual"] and i["counterfactual"]["plan_found"]) for i in items) + sum(1 for i in recorded_truth_accepts if not i["counterfactual"]),
             "scripted_execution": sum(bool(i["counterfactual"] and i["counterfactual"]["scripted_completes"]) for i in items),
             "learned_execution_of_counterfactual_plan": sum(bool(i["counterfactual"] and i["counterfactual"]["learned_completes"]) for i in items),
             "definitions": BOUNDS, "note": "counts of failed episodes (of 122) that each bound could recover; diagnostic only, no measured improvement"}
    saf = safety()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "taxonomy.json").write_text(json.dumps(items, indent=1, default=float) + "\n")
    (OUT / "safety.json").write_text(json.dumps(saf, indent=1, default=float) + "\n")
    s = {"feature": "V2-F068", "protocol_sha256": sha(OUT / "protocol.json"), "failures": n, "categories": tab, "bounds": bound,
         "diagnostic_match": {"diagnosed": sum(i["diagnostic"] is not None for i in items), "matched": sum(bool(i["diagnostic"] and i["diagnostic"]["match"]) for i in items),
                              "decisions_reproduced": sum(all(i["diagnostic"]["consistent"]) for i in items if i["diagnostic"] and i["diagnostic"]["consistent"]),
                              "with_decisions": sum(bool(i["diagnostic"] and i["diagnostic"]["consistent"]) for i in items)},
         "safety_scenes": {k: v["summary"] for k, v in saf.items()}}
    (OUT / "summary.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    print(json.dumps({k: s[k] for k in ("failures", "bounds", "diagnostic_match", "safety_scenes")}, indent=1, default=float))
    print(json.dumps({c: {k: v[k] for k in ("name", "failures", "plan_found", "scripted_completes", "learned_completes", "all_seven_policies_fail")} for c, v in tab.items()}, indent=1))


if __name__ == "__main__":
    {"freeze": freeze, "summary": summary}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
