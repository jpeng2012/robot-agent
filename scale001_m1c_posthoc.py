#!/usr/bin/env python3
"""SCALE001-M1-C POST-HOC confound analysis (declared after reading the frozen results; changes no method, prompt,
feature or threshold rule; reuses scale001_m1c_eval functions).

Confound found: success terminates an episode, so almost every 'satisfied' relation / articulation query is the
success-terminal frame (median lag 4 steps after the release; never a prediction boundary), while 'violated' ones are
boundary frames (median lag ~35). Methods can separate the classes by timing or frame composition instead of the
predicate. Variants:
  A  frozen analysis (as reported by scale001_m1c_eval.py)
  B  terminal short-lag queries removed from fitting AND scoring (same fitting procedure)
  C  as B, recall over the FIRST failed subgoal of each failed episode only (earliest actionable failure)
Each variant reported for all families and for object_acquired alone (unconfounded: both classes at boundaries).

  python scale001_m1c_posthoc.py <queries.json> <features.json> <clip.json> <smol_static.json> <smol_temporal.json> <out.json>"""
import json
import sys

import numpy as np

import scale001_m1c_eval as E


def first_unit_recall(Q, status):
    by_ep = {}
    for q in Q:
        if q["boundaries_after_event"] == 1 and q["gt"]["state"] == "violated":
            k = (q["event_step"], q["qid"])
            if q["episode_id"] not in by_ep or k < by_ep[q["episode_id"]][0]:
                by_ep[q["episode_id"]] = (k, q)
    det, delays = 0, []
    for ep, (_, q1) in by_ep.items():
        unit = [q for q in Q if q["episode_id"] == ep and q["event_step"] == q1["event_step"] and q["event_arm"] == q1["event_arm"] and q["predicate"] == q1["predicate"] and q["relation"] == q1["relation"]]
        hit = next((q for q in sorted(unit, key=lambda x: x["boundaries_after_event"]) if status[q["qid"]] == "violated" and q["gt"]["state"] == "violated"), None)
        if hit:
            det += 1
            delays.append(hit["boundaries_after_event"])
    return {"first_failure_units": len(by_ep), "detected": det, "recall": round(det / len(by_ep), 3) if by_ep else None, "median_delay_boundaries": float(np.median(delays)) if delays else None}


def main(qp, fp, cp, ssp, stp, out):
    D = json.load(open(qp))
    F, C = json.load(open(fp))["features"], json.load(open(cp))["features"]
    SS, ST = json.load(open(ssp))["answers"], json.load(open(stp))["answers"]
    X = E.method_inputs(D["queries"], F, C, SS, ST)
    scored = [q for q in D["queries"] if q["gt"].get("available") and q["gt"].get("state") in ("satisfied", "violated") and q["predicate"] != "articulation_changed"]
    eps_ev = [e for e in D["episodes"] if e["partition"] == "eval"]
    variants = {"A_frozen": scored, "B_no_terminal_short_lag": [q for q in scored if q["query_frame"] != "last_terminal_short_lag"]}
    R = {"note": "POST-HOC; not part of the frozen protocol; runtime-event arm only", "counts": {}, "variants": {}}
    for vn, S in variants.items():
        fitQ = [q for q in S if q["partition"] == "fit"]
        evQ = [q for q in S if q["partition"] == "eval"]
        R["counts"][vn] = {"fit": len(fitQ), "eval": len(evQ), "eval_satisfied_by_family": {f: sum(1 for q in evQ if E.FAMILY[q["predicate"]] == f and q["gt"]["state"] == "satisfied") for f in ("acquired", "transferred", "relation")},
                           "eval_violated_by_family": {f: sum(1 for q in evQ if E.FAMILY[q["predicate"]] == f and q["gt"]["state"] == "violated") for f in ("acquired", "transferred", "relation")}}
        R["variants"][vn] = {}
        for m in E.SCORE_METHODS + E.ANSWER_METHODS:
            if m in E.SCORE_METHODS:
                st, _ = E.run_scores(S, fitQ, X, m)
            else:
                A = SS if "static" in m else ST
                st = {q["qid"]: A[q["qid"]]["status"] if A[q["qid"]]["status"] != "invalid" else "uncertain" for q in S}
            allm = E.r3(E.metrics(evQ, st, eps_ev))
            acq = [q for q in evQ if q["predicate"] == "object_acquired"]
            row = {"all_families": {k: allm[k] for k in ("precision", "recall", "coverage", "successful_episode_fraction_with_false_alert", "balanced_accuracy_covered", "failed_subgoal_units")},
                   "first_failure_per_episode": first_unit_recall(evQ, st),
                   "object_acquired_only": {k: v for k, v in E.r3(E.metrics(acq, st, eps_ev)).items() if k in ("precision", "recall", "coverage", "successful_episode_fraction_with_false_alert", "balanced_accuracy_covered", "failed_subgoal_units", "n_queries")},
                   "relation_only": {k: v for k, v in E.r3(E.metrics([q for q in evQ if q["predicate"] == "relation"], st, eps_ev)).items() if k in ("precision", "recall", "coverage", "successful_episode_fraction_with_false_alert", "balanced_accuracy_covered", "n_queries")}}
            row["gate_all_families"] = E.gate({**allm})
            R["variants"][vn][m] = row
    json.dump(R, open(out, "w"), indent=1)
    print(json.dumps(R["counts"], indent=0))
    for vn in R["variants"]:
        print("==", vn)
        for m, r in R["variants"][vn].items():
            a, f, q, rel = r["all_families"], r["first_failure_per_episode"], r["object_acquired_only"], r["relation_only"]
            print(f"{m:26s} all P{a['precision']} R{a['recall']} FA{a['successful_episode_fraction_with_false_alert']} | first-fail R{f['recall']} ({f['detected']}/{f['first_failure_units']}) | "
                  f"acq P{q['precision']} R{q['recall']} cov{q['coverage']} FA{q['successful_episode_fraction_with_false_alert']} bal{q['balanced_accuracy_covered']} | rel P{rel['precision']} R{rel['recall']} bal{rel['balanced_accuracy_covered']}")


if __name__ == "__main__":
    if len(sys.argv) != 7:
        sys.exit(__doc__)
    main(*sys.argv[1:])
