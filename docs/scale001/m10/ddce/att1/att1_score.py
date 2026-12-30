#!/usr/bin/env python3
"""ATT1 Phase A scorer (PROTOCOL.md §7, §8). TRUSTED SIDE. CPU, no network.

  python3 att1_score.py calibration     development results on the calibration families (rule development, not gate evidence)
  python3 att1_score.py evaluation      the one gated pass; refuses unless frozen.sha256 verifies and GO.json exists
                                        (GO.json is written only on the user's instruction, after the Neon audit of labels and split)"""
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import att1_cases  # noqa: E402
import att1_triage as T  # noqa: E402
from att1_nextaction import actionability, actionable, correct, grounded, reasons  # noqa: E402
from att1_schema import CATEGORIES, appropriate, wrong_direction  # noqa: E402

ARMS = ("B0", "B1", "B2", "T1")
BASELINES = ("B0", "B1", "B2")
MIN_GROUPS = 5      # Appendix B3: a gate whose deciding denominator spans fewer independent groups lacks evaluation support (G0's minimum)
# Appendix C4: reference labels whose "established" status Neon disputed (R140-NB1, NB2); labels stay frozen, a sensitivity analysis excludes them
DISPUTED_ESTABLISHED = ("v2/twin_swap_572013@clean", "v2/twin_swap_572013@nominal", "v2/distinct_cycle_560102@clean",
                        "infrastructure/f062/policy_rep0/1", "infrastructure/f062/policy_rep0/2", "infrastructure/f062/policy_rep0/3",
                        "infrastructure/f062/policy_rep2/1")
ACTIONABILITY = ("direct", "explicit_test", "narrowed_pair", "broad", "none")


def run_arms(cases, majority):
    T.MAJORITY = majority
    return {a: {c["id"]: T.ARMS[a](c) for c in cases} for a in ARMS}


def metrics(cases, out):
    lab = [c for c in cases if c["reference"]["categories"]]
    ans = [c for c in lab if out[c["id"]]["primary"]]
    ok = [c for c in ans if out[c["id"]]["primary"] in c["reference"]["categories"]]
    per = {}
    for k in CATEGORIES:
        sup = sum(k in c["reference"]["categories"] for c in lab)
        tp = sum(out[c["id"]]["primary"] == k and k in c["reference"]["categories"] for c in ans)
        fp = sum(out[c["id"]]["primary"] == k and k not in c["reference"]["categories"] for c in ans)
        if sup or tp or fp:
            p, r = (tp / (tp + fp) if tp + fp else None), (tp / sup if sup else None)
            per[k] = {"support": sup, "support_groups": len({c["group"] for c in lab if k in c["reference"]["categories"]}), "tp": tp, "fp": fp, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p and r else (0.0 if sup else None)}
    f1s = [v["f1"] for v in per.values() if v["support"]]
    wd = [c for c in cases if wrong_direction(c["reference"], out[c["id"]]["action"])]
    wd_ans = [c for c in wd if c in ans]
    defect_cases = [c for c in cases if {"infrastructure", "verification"} & set(c["reference"]["categories"])]
    est = [c for c in cases if out[c["id"]]["status"] == "established"]
    unsup = [c for c in est if out[c["id"]]["primary"] not in c["reference"]["categories"]
             or not any(len(x["changed"]) == 1 and x["changed"][0] == out[c["id"]]["primary"] and x["success"] for x in c["visible"].get("comparisons", []))]
    na = [c for c in cases if appropriate(c["reference"], out[c["id"]]["action"])]
    right_action_wrong_cause = [c for c in na if c in lab and (not out[c["id"]]["primary"] or out[c["id"]]["primary"] not in c["reference"]["categories"])]
    na2 = [c for c in cases if actionable(c, out[c["id"]])]
    ra2 = [c for c in na2 if c in lab and (not out[c["id"]]["primary"] or out[c["id"]]["primary"] not in c["reference"]["categories"])]
    why = collections.Counter(r for c in cases for r in reasons(c, out[c["id"]]))
    cor = [c for c in cases if correct(c, out[c["id"]])]
    gnd = [c for c in cases if grounded(c, out[c["id"]])]
    cls = {c["id"]: actionability(out[c["id"]]["action"]) for c in cases}
    ra3 = [c for c in cor if c in lab and (not out[c["id"]]["primary"] or out[c["id"]]["primary"] not in c["reference"]["categories"])]
    abst = collections.Counter((o["action"]["kind"] + f"({len(o['action']['candidates'])})") if o["action"]["kind"] == "DIAGNOSE" else o["action"]["kind"]
                               for o in (out[c["id"]] for c in cases) if not o["primary"])
    return {"cases": len(cases), "labelled": len(lab), "answered": len(ans), "correct": len(ok),
            "coverage": len(ans) / len(lab) if lab else None, "answered_accuracy": len(ok) / len(ans) if ans else None,
            "overall_accuracy": len(ok) / len(lab) if lab else None, "macro_f1": sum(f1s) / len(f1s) if f1s else None, "per_category": per,
            "next_action_accuracy": len(na) / len(cases) if cases else None, "next_action_correct": len(na),
            "next_action_amended_accuracy": len(na2) / len(cases) if cases else None, "next_action_amended_correct": len(na2),
            "next_action_amended_failed_conditions": dict(why), "right_action_wrong_or_open_cause_amended": len(ra2),
            "action_correct_accuracy": len(cor) / len(cases) if cases else None, "action_correct": len(cor),
            "right_action_wrong_or_open_cause_correctness": len(ra3),
            "actionability": {k: {"n": sum(cls[c["id"]] == k for c in cases), "correct": sum(cls[c["id"]] == k for c in cor)} for k in ACTIONABILITY},
            "correct_direct_or_explicit_test": sum(cls[c["id"]] in ("direct", "explicit_test") for c in cor),
            "evidence_grounded": len(gnd), "evidence_grounded_rate": len(gnd) / len(cases) if cases else None,
            "correct_and_grounded": sum(c in gnd for c in cor),
            "wrong_direction": {"count": len(wd), "of_answered_labelled": len(wd_ans), "rate_over_answered_labelled": len(wd_ans) / len(ans) if ans else None,
                                "rate_over_defect_cases": len(wd) / len(defect_cases) if defect_cases else None, "defect_cases": len(defect_cases), "ids": [c["id"] for c in wd]},
            "established_claims": len(est), "unsupported_established": len(unsup), "unsupported_ids": [c["id"] for c in unsup],
            "right_action_wrong_or_open_cause": len(right_action_wrong_cause), "abstentions": dict(abst),
            "statuses": dict(collections.Counter(out[c["id"]]["status"] for c in cases))}


def matched(cases, outs):
    lab = [c for c in cases if c["reference"]["categories"]]
    res = {}
    for a in BASELINES:
        on_t1 = [c for c in lab if outs["T1"][c["id"]]["primary"]]
        on_b = [c for c in lab if outs[a][c["id"]]["primary"]]
        n_ov = lambda arm, xs: sum(bool(outs[arm][c["id"]]["primary"]) for c in xs)
        acc = lambda arm, xs: (sum(outs[arm][c["id"]]["primary"] in c["reference"]["categories"] for c in xs if outs[arm][c["id"]]["primary"]) / n_ov(arm, xs)) if n_ov(arm, xs) else None
        res[a] = {f"{a}_on_T1_answered": acc(a, on_t1), "T1_on_T1_answered": acc("T1", on_t1), f"T1_on_{a}_answered": acc("T1", on_b), f"{a}_on_own_answered": acc(a, on_b),
                  "n_T1_answered": len(on_t1), f"n_{a}_answered": len(on_b), "n_overlap": n_ov(a, on_t1)}
    return res


def gates(m, cases=None, outs=None):
    """G4 is decided by action correctness (Appendix C); the Appendix B joint metric and the original §3.6 rule are reported, not gated.
    With cases and outs, each gate also gets its support (Appendix B3), and all_pass requires every gate to pass with support."""
    t = m["T1"]
    sb_acc = max((m[b]["answered_accuracy"] or 0.0) for b in BASELINES)
    sb_na = max(m[b]["action_correct_accuracy"] for b in BASELINES)
    sb_nj = max(m[b]["next_action_amended_accuracy"] for b in BASELINES)
    sb_na0 = max(m[b]["next_action_accuracy"] for b in BASELINES)
    g = {"G1": {"coverage": t["coverage"], "answered_accuracy": t["answered_accuracy"], "strongest_baseline_answered_accuracy": sb_acc,
                "pass": (t["coverage"] or 0) >= 0.50 and (t["answered_accuracy"] or 0) >= 0.70 and (t["answered_accuracy"] or 0) >= sb_acc + 0.15},
         "G2": {"count": t["wrong_direction"]["of_answered_labelled"], "count_all_cases": t["wrong_direction"]["count"], "answered_labelled": t["answered"],
                "pass": t["wrong_direction"]["of_answered_labelled"] <= 0.05 * t["answered"]},
         "G3": {"unsupported_established": t["unsupported_established"], "pass": t["unsupported_established"] == 0},
         "G4": {"action_correct_accuracy": t["action_correct_accuracy"], "strongest_baseline": sb_na,
                "pass": t["action_correct_accuracy"] >= sb_na + 0.15}}
    g["all_raw_pass"] = all(g[k]["pass"] for k in ("G1", "G2", "G3", "G4"))
    g["G4_previous_joint_not_gated"] = {"next_action_amended_accuracy": t["next_action_amended_accuracy"], "strongest_baseline": sb_nj,
                                        "pass": t["next_action_amended_accuracy"] >= sb_nj + 0.15}
    g["G4_original_not_gated"] = {"next_action_accuracy": t["next_action_accuracy"], "strongest_baseline": sb_na0, "pass": t["next_action_accuracy"] >= sb_na0 + 0.15}
    if cases is not None:
        _support(g, m, cases, outs)
        g["all_pass"] = all(g[k]["pass"] and g[k]["support"]["supported"] for k in ("G1", "G2", "G3", "G4"))
    else:
        g["all_pass"] = None        # support not computed: no overall verdict
    return g


def _support(g, m, cases, outs):
    lab = [c for c in cases if c["reference"]["categories"]]
    grp = lambda xs: len({c["group"] for c in xs})
    ans = [c for c in lab if outs["T1"][c["id"]]["primary"]]
    infra = [c for c in cases if "infrastructure" in c["reference"]["categories"]]
    verif = [c for c in cases if "verification" in c["reference"]["categories"]]
    est = [c for c in cases if outs["T1"][c["id"]]["status"] == "established"]
    sb = max(BASELINES, key=lambda b: m[b]["action_correct_accuracy"])
    dis = [c for c in cases if correct(c, outs["T1"][c["id"]]) != correct(c, outs[sb][c["id"]])]
    g["G1"]["support"] = {"T1_answered_groups": grp(ans), "supported": grp(ans) >= MIN_GROUPS}
    g["G2"]["support"] = {"infrastructure_groups": grp(infra), "verification_groups": grp(verif),
                          "supported": grp(infra) >= MIN_GROUPS, "verification_direction_evaluated": grp(verif) >= MIN_GROUPS}
    g["G3"]["support"] = {"T1_established_claims": len(est), "groups": grp(est), "supported": grp(est) >= MIN_GROUPS}
    g["G4"]["support"] = {"strongest_baseline": sb, "disagreeing_cases": len(dis), "disagreeing_groups": grp(dis),
                          "disagreeing_by_family": dict(collections.Counter(c["family"] for c in dis)), "supported": grp(dis) >= MIN_GROUPS}
    for k in ("G1", "G2", "G3", "G4"):
        g[k]["verdict"] = ("pass" if g[k]["pass"] else "fail") + ("" if g[k]["support"]["supported"] else ", insufficient evaluation support")
    if not g["G2"]["support"]["verification_direction_evaluated"]:
        g["G2"]["verdict"] += ", verification not evaluated"
    g["G2"]["rate_over_defect_cases"] = m["T1"]["wrong_direction"]["rate_over_defect_cases"]


def bootstrap(cases, outs, n=2000, seed=139):
    groups = sorted({c["group"] for c in cases})
    by = collections.defaultdict(list)
    for c in cases:
        by[c["group"]].append(c)
    rng, keys = random.Random(seed), ("coverage", "answered_accuracy", "action_correct_accuracy", "next_action_accuracy", "next_action_amended_accuracy")
    draws = {a: {k: [] for k in keys} for a in ARMS}
    diff = {k: [] for k in ("answered_accuracy", "action_correct_accuracy", "next_action_accuracy", "next_action_amended_accuracy")}
    excluded = {k: 0 for k in diff}
    for _ in range(n):
        s = [c for g in (rng.choice(groups) for _ in groups) for c in by[g]]
        m = {a: metrics(s, outs[a]) for a in ARMS}
        for a in ARMS:
            for k in keys:
                if m[a][k] is not None:
                    draws[a][k].append(m[a][k])
        for k in diff:
            base = [m[b][k] for b in BASELINES if m[b][k] is not None]
            if m["T1"][k] is None or not base:
                excluded[k] += 1            # undefined comparison: excluded, not scored as zero (R140-B2)
                continue
            diff[k].append(m["T1"][k] - max(base))
    ci = lambda xs: [sorted(xs)[int(0.025 * len(xs))], sorted(xs)[int(0.975 * len(xs)) - 1]] if xs else None
    return {"groups": len(groups), "resamples": n, "seed": seed, "arms": {a: {k: ci(v) for k, v in d.items()} for a, d in draws.items()},
            "T1_minus_strongest_baseline": {k: ci(v) for k, v in diff.items()},
            "T1_minus_strongest_baseline_draws": {k: {"valid": len(diff[k]), "excluded": excluded[k]} for k in diff}}


def report(cases, outs):
    m = {a: metrics(cases, outs[a]) for a in ARMS}
    fams = sorted({c["family"] for c in cases})
    return {"all": m, "matched_coverage": matched(cases, outs),
            "per_family": {f: {a: metrics([c for c in cases if c["family"] == f], outs[a]) for a in ARMS} for f in fams},
            "per_group": {g: {a: {"cases": n, "answered_correct": sum(1 for c in cs if outs[a][c["id"]]["primary"] in c["reference"]["categories"]),
                                  "next_action_correct": sum(appropriate(c["reference"], outs[a][c["id"]]["action"]) for c in cs),
                                  "next_action_amended_correct": sum(actionable(c, outs[a][c["id"]]) for c in cs),
                                  "action_correct": sum(correct(c, outs[a][c["id"]]) for c in cs)} for a in ARMS}
                          for g, cs in sorted(_group(cases).items()) for n in [len(cs)]}}


def infra_split(cases):
    """R140-NB3: token-budget stops (model stopped at max_tokens) apart from process and harness crashes."""
    inf = [c for c in cases if c["family"] == "infrastructure"]
    tok = [c for c in inf if any(h["kind"] == "max_tokens" for h in c["visible"]["harness"])]
    return {"token_budget_stop": tok, "process_or_harness_crash": [c for c in inf if c not in tok]} if inf else {}


def _group(cases):
    d = collections.defaultdict(list)
    for c in cases:
        d[c["group"]].append(c)
    return d


def verify_frozen():
    lines = (HERE / "frozen.sha256").read_text().split("\n")
    for ln in filter(None, lines):
        h, name = ln.split()
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == h, f"frozen file changed: {name}"
    return len([x for x in lines if x])


def main(split):
    calib = att1_cases.load("calibration")
    majority = T.majority_from(calib)
    if split == "evaluation":
        n = verify_frozen()
        assert (HERE / "GO.json").exists(), "the evaluation split is scored only after the Neon audits and the user's go-ahead (GO.json)"
        go = json.loads((HERE / "GO.json").read_text())
        audits = [HERE.parents[1] / "audits" / a for a in go.get("audits", [])]
        assert {"R139", "R140", "R141"} <= set(go.get("reviews", [])) and len(audits) >= 3 and all(a.exists() for a in audits), \
            "GO.json must cite the R139 and R140 audits and the focused R141 re-audit"
        print("frozen files verified:", n)
    cases = att1_cases.load(split)
    outs = run_arms(cases, majority)
    res = {"split": split, "majority_category_B0": majority, **report(cases, outs)}
    if split == "evaluation":
        res["gates"] = gates(res["all"], cases, outs)
        nonh = [c for c in cases if c["family"] != "infrastructure"]
        res["sensitivity_without_infrastructure"] = {"all": (mm := {a: metrics(nonh, outs[a]) for a in ARMS}), "gates": gates(mm, nonh, outs)}
        nod = [c for c in cases if c["id"] not in DISPUTED_ESTABLISHED]
        res["sensitivity_without_disputed_established"] = {"excluded": list(DISPUTED_ESTABLISHED), "all": (md := {a: metrics(nod, outs[a]) for a in ARMS}),
                                                           "gates": gates(md, nod, outs)}
        res["infrastructure_split"] = {k: {a: metrics(cs, outs[a]) for a in ARMS} for k, cs in infra_split(cases).items()}
        res["bootstrap"] = bootstrap(cases, outs)
    (HERE / f"results_{split}.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (HERE / f"triage_{split}.jsonl").write_text("".join(json.dumps(outs[a][c["id"]], sort_keys=True) + "\n" for a in ARMS for c in cases))
    for a in ARMS:
        x = res["all"][a]
        print(a, {k: (round(x[k], 3) if isinstance(x[k], float) else x[k]) for k in ("labelled", "answered", "coverage", "answered_accuracy", "overall_accuracy", "macro_f1",
                                                                                   "action_correct_accuracy", "evidence_grounded_rate", "correct_direct_or_explicit_test",
                                                                                   "next_action_accuracy", "next_action_amended_accuracy", "established_claims", "unsupported_established", "right_action_wrong_or_open_cause")},
              "wrong_dir", x["wrong_direction"]["count"], x["abstentions"])
    if "gates" in res:
        print(json.dumps(res["gates"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
