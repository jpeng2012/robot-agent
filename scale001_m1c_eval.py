#!/usr/bin/env python3
"""SCALE001-M1-C evaluation (protocol docs/scale001/m1c/protocol.json). Fits ONLY on the fit/calibration partition
(seeds 3110-3113), scores ONLY the internal evaluation partition (seeds 3114-3119); leave-one-task-out refits without
the held-out task. Pair-level bootstrap.

  python scale001_m1c_eval.py <queries.json> <features.json> <clip.json> <smol_static.json> <smol_temporal.json> <out.json>"""
import json
import sys
from collections import defaultdict

import numpy as np

FAMILY = {"object_acquired": "acquired", "object_transferred": "transferred", "relation": "relation", "articulation_changed": "articulation"}
SCORE_METHODS = ("M0_motion", "M1_image_change", "M2_clip_static", "M3_clip_temporal", "M4b_smol_static_score", "M5b_smol_temporal_score")
ANSWER_METHODS = ("M4a_smol_static_answer", "M5a_smol_temporal_answer")
LR_METHODS = {"M0_motion", "M1_image_change", "M3_clip_temporal"}
PREC_TARGET, MIN_ALERTS, BOOT = 0.8, 5, 1000
GATE = {"precision": 0.8, "recall": 0.5, "false_alert_episode_fraction_max": 0.10, "median_delay_boundaries_max": 2, "coverage_min": 0.5}


def lr_fit(X, y, lam=1.0, it=50):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + lam * np.r_[0, w[1:]]
        H = Z.T @ (Z * (p * (1 - p))[:, None]) + lam * np.diag(np.r_[0, np.ones(len(w) - 1)])
        w -= np.linalg.solve(H, g)
    return lambda X2: np.c_[np.ones(len(X2)), (X2 - mu) / sd] @ w


def thresholds(s, y):
    """y=1 satisfied. violated := s < tv ; satisfied := s > ts. Declared rule (protocol)."""
    cand = np.unique(s)
    best_v, flag = None, None
    for c in cand[::-1]:                                   # largest tv first -> most recall
        a = s < c
        if a.sum() >= MIN_ALERTS and (y[a] == 0).mean() >= PREC_TARGET:
            best_v = c
            break
    if best_v is None:                                     # precision target unreachable on fit: max F1
        flag = "violated precision target not reachable on fit partition; max-F1 threshold"
        f1 = []
        for c in cand:
            a = s < c
            tp = ((y == 0) & a).sum()
            f1.append(2 * tp / max(1, a.sum() + (y == 0).sum()))
        best_v = cand[int(np.argmax(f1))]
    best_s = None
    for c in cand:                                         # smallest ts first -> most coverage
        a = s > c
        if a.sum() >= MIN_ALERTS and (y[a] == 1).mean() >= PREC_TARGET:
            best_s = c
            break
    if best_s is None or best_s < best_v:
        best_s = best_v
    return float(best_v), float(best_s), flag


def apply(s, tv, ts):
    return np.where(s < tv, "violated", np.where(s > ts, "satisfied", "uncertain"))


def method_inputs(Q, F, C, SS, ST):
    X = {"M0_motion": lambda q: F[q["qid"]]["motion"], "M1_image_change": lambda q: F[q["qid"]]["imgdiff"], "M3_clip_temporal": lambda q: C[q["qid"]]["temporal"],
         "M2_clip_static": lambda q: [C[q["qid"]]["static"]], "M4b_smol_static_score": lambda q: [SS[q["qid"]]["score"]], "M5b_smol_temporal_score": lambda q: [ST[q["qid"]]["score"]]}
    return X


def run_scores(Q, fitQ, X, method):
    """status per qid for one score method; thresholds/LR fitted per family on fitQ; family with no usable fit data
    -> fitted on all other families pooled (unseen-predicate generalisation), flagged."""
    out, info = {}, {}
    for fam in sorted({FAMILY[q["predicate"]] for q in Q}):
        tq = [q for q in Q if FAMILY[q["predicate"]] == fam]
        fq = [q for q in fitQ if FAMILY[q["predicate"]] == fam]
        ys = np.array([q["gt"]["state"] == "satisfied" for q in fq], dtype=float)
        src = "same family"
        if len(fq) < 10 or ys.min() == ys.max():
            fq = [q for q in fitQ if FAMILY[q["predicate"]] != fam]
            ys = np.array([q["gt"]["state"] == "satisfied" for q in fq], dtype=float)
            src = "other families pooled (no usable same-family fit data)"
        Xf = np.array([X[method](q) for q in fq], dtype=float)
        Xt = np.array([X[method](q) for q in tq], dtype=float)
        if method in LR_METHODS:
            f = lr_fit(Xf, ys)
            sf, st = f(Xf), f(Xt)
        else:
            sf, st = Xf[:, 0], Xt[:, 0]
        tv, ts, flag = thresholds(sf, ys)
        for q, v in zip(tq, apply(st, tv, ts)):
            out[q["qid"]] = str(v)
        info[fam] = {"fit_source": src, "n_fit": len(fq), "theta_violated": tv, "theta_satisfied": ts, "flag": flag}
    return out, info


def metrics(Q, status, eps):
    """Q: scored eval queries. eps: eval episodes (for successful-episode denominators)."""
    alerts = [q for q in Q if status[q["qid"]] == "violated"]
    tp = sum(q["gt"]["state"] == "violated" for q in alerts)
    cov = [q for q in Q if status[q["qid"]] in ("satisfied", "violated")]
    bal = None
    if cov:
        pos = [q for q in cov if q["gt"]["state"] == "violated"]
        neg = [q for q in cov if q["gt"]["state"] == "satisfied"]
        if pos and neg:
            bal = 0.5 * (np.mean([status[q["qid"]] == "violated" for q in pos]) + np.mean([status[q["qid"]] == "satisfied" for q in neg]))
    units = defaultdict(list)
    for q in Q:
        units[(q["episode_id"], q["event_step"], q["event_arm"], q["predicate"], q["relation"])].append(q)
    fails, det, delays, delay_steps = 0, 0, [], []
    for k, qs in units.items():
        qs = sorted(qs, key=lambda x: x["boundaries_after_event"])
        if qs[0]["gt"]["state"] != "violated":
            continue
        fails += 1
        hit = next((q for q in qs if status[q["qid"]] == "violated" and q["gt"]["state"] == "violated"), None)
        if hit:
            det += 1
            delays.append(hit["boundaries_after_event"])
            delay_steps.append(hit["query_step"] - hit["event_step"])
    succ = [e for e in eps if e["success"]]
    fa = defaultdict(int)
    anyal = defaultdict(int)
    for q in alerts:
        anyal[q["episode_id"]] += 1
        if q["gt"]["state"] == "satisfied":
            fa[q["episode_id"]] += 1
    sids = {e["episode_id"] for e in succ}
    return {"n_queries": len(Q), "n_gt_violated": sum(q["gt"]["state"] == "violated" for q in Q), "n_alerts": len(alerts),
            "precision": tp / len(alerts) if alerts else None, "query_recall": tp / max(1, sum(q["gt"]["state"] == "violated" for q in Q)),
            "coverage": len(cov) / len(Q) if Q else None, "balanced_accuracy_covered": bal,
            "failed_subgoal_units": fails, "detected_within_2_boundaries": det, "recall": det / fails if fails else None,
            "median_delay_boundaries": float(np.median(delays)) if delays else None, "median_delay_steps": float(np.median(delay_steps)) if delay_steps else None,
            "successful_episodes": len(succ), "false_alerts_per_successful_episode": sum(fa[i] for i in sids) / len(succ) if succ else None,
            "successful_episode_fraction_with_false_alert": sum(fa[i] > 0 for i in sids) / len(succ) if succ else None,
            "successful_episode_fraction_with_any_alert": sum(anyal[i] > 0 for i in sids) / len(succ) if succ else None}


def boot(Q, status, eps, rng):
    pairs = sorted({q["pair"] for q in Q} | {e["pair"] for e in eps})
    byp_q, byp_e = defaultdict(list), defaultdict(list)
    for q in Q:
        byp_q[q["pair"]].append(q)
    for e in eps:
        byp_e[e["pair"]].append(e)
    keys = ("precision", "recall", "successful_episode_fraction_with_false_alert", "coverage")
    vals = {k: [] for k in keys}
    for _ in range(BOOT):
        pick = rng.choice(len(pairs), len(pairs))
        qq, ee = [], []
        for n, i in enumerate(pick):                       # duplicated pairs get distinct ids so units do not merge
            for q in byp_q[pairs[i]]:
                qq.append({**q, "episode_id": f"{q['episode_id']}#{n}", "qid": q["qid"]})
            for e in byp_e[pairs[i]]:
                ee.append({**e, "episode_id": f"{e['episode_id']}#{n}"})
        m = metrics(qq, status, ee)
        for k in keys:
            if m[k] is not None:
                vals[k].append(m[k])
    return {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] if v else None for k, v in vals.items()}


def gate(m):
    ok = {"precision": m["precision"] is not None and m["precision"] >= GATE["precision"], "recall": m["recall"] is not None and m["recall"] >= GATE["recall"],
          "false_alerts": m["successful_episode_fraction_with_false_alert"] is not None and m["successful_episode_fraction_with_false_alert"] <= GATE["false_alert_episode_fraction_max"],
          "delay": m["median_delay_boundaries"] is not None and m["median_delay_boundaries"] <= GATE["median_delay_boundaries_max"],
          "coverage": m["coverage"] is not None and m["coverage"] >= GATE["coverage_min"]}
    return {"criteria": ok, "pass": all(ok.values())}


def r3(d):
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}


def main(qp, fp, cp, ssp, stp, out):
    D = json.load(open(qp))
    F, C = json.load(open(fp))["features"], json.load(open(cp))["features"]
    SS, ST = json.load(open(ssp))["answers"], json.load(open(stp))["answers"]
    scored = [q for q in D["queries"] if q["gt"].get("available") and q["gt"].get("state") in ("satisfied", "violated")]
    excluded = [q for q in D["queries"] if q not in scored]
    fitQ = [q for q in scored if q["partition"] == "fit"]
    evQ = [q for q in scored if q["partition"] == "eval"]
    eps_ev = [e for e in D["episodes"] if e["partition"] == "eval"]
    X = method_inputs(D["queries"], F, C, SS, ST)
    rng = np.random.default_rng(20261202)
    R = {"partition_counts": {"fit_queries": len(fitQ), "eval_queries": len(evQ), "excluded_queries": len(excluded),
                              "excluded_reasons": dict(sorted(defaultdict(int, {}).items())), "eval_episodes": len(eps_ev), "eval_successful_episodes": sum(e["success"] for e in eps_ev)},
         "methods": {}}
    exr = defaultdict(int)
    for q in excluded:
        exr[q["gt"].get("why") or q["gt"].get("state")] += 1
    R["partition_counts"]["excluded_reasons"] = dict(exr)
    arms = {"runtime_event": lambda q: q["predicate"] != "articulation_changed",
            "oracle_event_conditioned": lambda q: q["predicate"] == "articulation_changed" or (q["predicate"] == "relation" and q["gt"].get("oracle_placement_attempt"))}
    allst = {}
    for m in SCORE_METHODS + ANSWER_METHODS + ("M6_privileged_oracle",):
        if m in SCORE_METHODS:
            st, info = run_scores(scored, fitQ, X, m)
        elif m in ANSWER_METHODS:
            A = SS if "static" in m else ST
            st, info = {q["qid"]: A[q["qid"]]["status"] if A[q["qid"]]["status"] != "invalid" else "uncertain" for q in scored}, {
                "invalid_outputs_eval": sum(A[q["qid"]]["status"] == "invalid" for q in evQ), "invalid_outputs_all": sum(A[q["qid"]]["status"] == "invalid" for q in scored)}
        else:
            st, info = {q["qid"]: q["gt"]["state"] for q in scored}, {"note": "privileged ground truth state at the query step: ceiling, evaluation-only"}
        allst[m] = st
        res = {"fit": info}
        for arm, sel in arms.items():
            Qa = [q for q in evQ if sel(q)]
            ma = metrics(Qa, st, eps_ev)
            res[arm] = {"overall": r3(ma), "ci95_pair_bootstrap": boot(Qa, st, eps_ev, rng) if arm == "runtime_event" else None, "gate": gate(ma) if arm == "runtime_event" else None,
                        "per_task": {t: r3(metrics([q for q in Qa if q["task"] == t], st, [e for e in eps_ev if e["task"] == t])) for t in sorted({q["task"] for q in Qa})},
                        "per_category": {c: r3(metrics([q for q in Qa if q["category"] == c], st, eps_ev)) for c in sorted({q["category"] for q in Qa})}}
        R["methods"][m] = res
    # leave-one-task-out: refit without the held-out task, score its eval queries
    loto = {}
    for t in sorted({q["task"] for q in evQ}):
        fam_t = {FAMILY[q["predicate"]] for q in evQ if q["task"] == t}
        fam_o = {FAMILY[q["predicate"]] for q in fitQ if q["task"] != t}
        Qt = [q for q in scored if q["task"] == t]
        Et = [q for q in evQ if q["task"] == t and q["predicate"] != "articulation_changed"] or [q for q in evQ if q["task"] == t]
        row = {"generalisation": {f: ("known predicate family, other tasks" if f in fam_o else "unseen predicate family") for f in sorted(fam_t)},
               "unseen_task_family": t == "turn_switch", "methods": {}}
        for m in SCORE_METHODS:
            st, info = run_scores(Qt, [q for q in fitQ if q["task"] != t], X, m)
            row["methods"][m] = {"metrics": r3(metrics(Et, st, [e for e in eps_ev if e["task"] == t])), "fit": info}
        loto[t] = row
    R["leave_one_task_out"] = loto
    # paired temporal vs static (pair-level bootstrap of differences, runtime-event arm)
    Qr = [q for q in evQ if arms["runtime_event"](q)]
    pairs = sorted({q["pair"] for q in Qr})
    byp = defaultdict(list)
    for q in Qr:
        byp[q["pair"]].append(q)
    comp = {}
    for a, b in (("M3_clip_temporal", "M2_clip_static"), ("M5a_smol_temporal_answer", "M4a_smol_static_answer"), ("M5b_smol_temporal_score", "M4b_smol_static_score"),
                 ("M3_clip_temporal", "M0_motion"), ("M5b_smol_temporal_score", "M0_motion")):
        d = defaultdict(list)
        for _ in range(BOOT):
            pick = rng.choice(len(pairs), len(pairs))
            qq = [{**q, "episode_id": f"{q['episode_id']}#{n}"} for n, i in enumerate(pick) for q in byp[pairs[i]]]
            ee = [{**e, "episode_id": f"{e['episode_id']}#{n}"} for n, i in enumerate(pick) for e in eps_ev if e["pair"] == pairs[i]]
            ma, mb = metrics(qq, allst[a], ee), metrics(qq, allst[b], ee)
            for k in ("recall", "balanced_accuracy_covered", "successful_episode_fraction_with_false_alert", "coverage"):
                if ma[k] is not None and mb[k] is not None:
                    d[k].append(ma[k] - mb[k])
        comp[f"{a} minus {b}"] = {k: {"mean": round(float(np.mean(v)), 3), "ci95": [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]} for k, v in d.items()}
    R["temporal_vs_static_paired"] = comp
    # recall split by episode-level recoverability inference and by B2a visibility annotation
    R["notes"] = {"scored": "queries with available ground truth and an unambiguous state; ambiguous and unavailable queries excluded (counts above)",
                  "statistical_unit": "task-seed pair for intervals; repeated rollouts of a pair stay in the same partition and bootstrap draw"}
    json.dump(R, open(out, "w"), indent=1)
    for m in R["methods"]:
        o = R["methods"][m]["runtime_event"]["overall"]
        print(f"{m:28s} prec {o['precision']} rec {o['recall']} ({o['detected_within_2_boundaries']}/{o['failed_subgoal_units']}) cov {o['coverage']} "
              f"FAep {o['successful_episode_fraction_with_false_alert']} bal {o['balanced_accuracy_covered']} gate {R['methods'][m]['runtime_event']['gate']['pass']}")


if __name__ == "__main__":
    if len(sys.argv) != 7:
        sys.exit(__doc__)
    main(*sys.argv[1:])
