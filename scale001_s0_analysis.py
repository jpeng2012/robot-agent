#!/usr/bin/env python3
"""SCALE001-M3-P2-S0 analysis of semantic crop scores under the FROZEN protocol (docs/scale001/s0/protocol_s0.json).

  python scale001_s0_analysis.py <model> [<model> ...]   -> docs/scale001/s0/results/analysis_<model>.json + summary

Trusted host-side evaluator: labels come from the proposal records (frozen P2 scorer); dev / confirmation figures are
diagnostic only (consumed partitions). Reference C is a conventional baseline, not a provider."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_p2_scorer as S  # noqa: E402

OUT = S.OUT / "s0"
RES = ROOT / "docs/scale001/s0/results"
PROT = json.loads((ROOT / "docs/scale001/s0/protocol_s0.json").read_text())
PARTS, CONDS, PADS, PPAD = ("acquisition", "dev", "confirmation"), ("rgbd", "depth_noise"), (1.0, 1.5, 2.0), 1.5


def rows():
    R = []
    for part in PARTS:
        for cond in CONDS:
            for ln in open(OUT / f"proposals_{part}_{cond}.jsonl"):
                r = json.loads(ln)
                t = r.get("truth") or {}
                for p in r.get("proposals", []):
                    if "label" not in p:
                        continue
                    o = p["label"]["outcome"]
                    R.append({"part": part, "cond": cond, "item": r["item"], "k": p["k"], "s": p["s"], "primary": p["s"] is not None and p["s"] > 0, "selected": p["k"] == r["selected"],
                              "pos": o in ("correct", "imprecise"), "outcome": o, "cat": p["label"].get("wrong_category"), "scene": t.get("scene"), "task": t.get("task"),
                              "vis": t.get("vis"), "stratum": t.get("stratum"), "tipped": bool(t.get("tipped")), "carried": t.get("phase") == "attached",
                              "a1": "challenge_tipped" in (t.get("collection") or ""), "bbox": p["bbox"], "mask_rle": p["mask_rle"]})
    return R


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    x = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort").astype(float) + 1
    for v in np.unique(x):                                   # average ranks for ties
        m = x == v
        r[m] = r[m].mean()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ap(pos, neg):
    if len(pos) == 0:
        return None
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    sc = np.r_[pos, neg]
    o = np.argsort(-sc, kind="mergesort")
    y = y[o]
    prec = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def boot_auc(rs, key, n=1000, seed=0):
    scenes = sorted({r["scene"] for r in rs})
    by = {s: [r for r in rs if r["scene"] == s] for s in scenes}
    g = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        smp = [r for s in g.choice(scenes, len(scenes)) for r in by[s]]
        a = auc(np.array([key(r) for r in smp if r["pos"]]), np.array([key(r) for r in smp if not r["pos"]]))
        if a is not None:
            v.append(a)
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if v else None


def disc(rs, key, ci=True):
    pos = np.array([key(r) for r in rs if r["pos"]])
    neg = np.array([key(r) for r in rs if not r["pos"]])
    out = {"n_pos": len(pos), "n_neg": len(neg), "scenes": len({r["scene"] for r in rs}), "auc": None if auc(pos, neg) is None else round(auc(pos, neg), 4),
           "ap": None if ap(pos, neg) is None else round(ap(pos, neg), 4)}
    if ci and len(pos) and len(neg):
        out["auc_ci95"] = boot_auc(rs, key)
    if len(pos) and len(neg):
        for ret in (0.95, 0.98, 0.99):
            th = np.quantile(pos, 1 - ret)
            out[f"neg_rejected_at_retention_{ret}"] = round(float((neg < th).mean()), 4)
        for rej in (0.5, 0.8, 0.9):
            th = np.quantile(neg, rej)
            out[f"pos_retained_at_rejection_{rej}"] = round(float((pos >= th).mean()), 4)
    return out


def rate(rs):
    return {"kept": sum(r["keep"] for r in rs), "n": len(rs), "frac": round(sum(r["keep"] for r in rs) / len(rs), 4) if rs else None, "scenes": len({r["scene"] for r in rs})}


RUNTIME = ("latency_p95_s", "runner_error_rate")


def reference_c(R, tau, T_cache):
    """Image-level re-scoring of the conventional reference C with the frozen P2 scorer (diagnostic)."""
    out = {}
    for part in PARTS:
        if part not in T_cache:
            T_cache[part] = S.truth(part)
        T = T_cache[part]
        for cond in CONDS:
            for variant in ("v4", "C"):
                est = {}
                by = {}
                for r in R:
                    if r["part"] == part and r["cond"] == cond and r["primary"]:
                        by.setdefault(r["item"], []).append(r)
                for iid in T:
                    cands = [r for r in by.get(iid, []) if variant == "v4" or r["sem"] >= tau]
                    if cands:
                        b = max(cands, key=lambda r: (r["s"], -r["k"]))
                        est[iid] = {"status": "detected", "bbox": b["bbox"], "mask_rle": b["mask_rle"]}
                    else:
                        est[iid] = {"status": "not_found"}
                m, _ = S.score(T, est, True)
                c = m["criteria"]
                g = S.gate(m, 0, True)["criteria"]
                acc = {k: v for k, v in g.items() if k not in RUNTIME}  # offline re-score: no runner, so latency / runner errors are None, not failures
                verdict = "PASS" if all(v["ok"] and v["adequate"] for v in acc.values()) else "FAIL" if any(v["adequate"] and not v["ok"] for v in acc.values()) else "NOT ESTABLISHED"
                out[f"{part}/{cond}/{variant}"] = {"accuracy_verdict_if_rgbd": verdict if cond == "rgbd" else None, "accuracy_criteria_not_met": sorted(k for k, v in acc.items() if v["adequate"] and not v["ok"]), **{k: c[k]["value"] for k in c if k not in ("latency_p95_s", "runner_error_rate")},
                                                   "absent_num_den": [c["absent_rejection"]["num"], c["absent_rejection"]["den"]], "recall_natural": m["reported"]["recall_natural"]["value"],
                                                   "recall_challenge": m["reported"]["recall_challenge"]["value"], "distractor": {k: m["reported"][k] for k in m["reported"] if k.startswith("false_detection")},
                                                   "D": S.selection_D(m)}
    return out


def analyse(model, R, T_cache):
    sc = {}
    for ln in open(OUT / f"scores_{model}.jsonl"):
        d = json.loads(ln)
        sc[(d["part"], d["cond"], d["item"], d["k"], d["pad"])] = d["score"]
    pads = sorted({k[4] for k in sc})
    res = {"model": model, "pads": pads, "discrimination": {}, "geometry_A": {}, "high_geometry": {}}
    for part in PARTS:
        for cond in CONDS:
            for setname in ("primary", "secondary"):
                rs = [r for r in R if r["part"] == part and r["cond"] == cond and (r["primary"] or setname == "secondary")]
                for pad in (pads if setname == "primary" else [PPAD]):
                    rr = [r for r in rs if (part, cond, r["item"], r["k"], pad) in sc]
                    if not rr:
                        continue
                    res["discrimination"][f"{part}/{cond}/{setname}/pad{pad}"] = disc(rr, lambda r, pad=pad: sc[(r["part"], r["cond"], r["item"], r["k"], pad)], ci=(pad == PPAD))
            prim = [r for r in R if r["part"] == part and r["cond"] == cond and r["primary"]]
            res["geometry_A"][f"{part}/{cond}"] = disc(prim, lambda r: r["s"])
            hi = [r for r in prim if r["s"] >= 0.9 and (part, cond, r["item"], r["k"], PPAD) in sc]
            res["high_geometry"][f"{part}/{cond}"] = disc(hi, lambda r: sc[(r["part"], r["cond"], r["item"], r["k"], PPAD)], ci=False)
    # threshold from acquisition rgbd primary positives (frozen rule), then subgroup retention / category rejection
    acq_pos = np.array([sc[("acquisition", "rgbd", r["item"], r["k"], PPAD)] for r in R if r["part"] == "acquisition" and r["cond"] == "rgbd" and r["primary"] and r["pos"]
                        and ("acquisition", "rgbd", r["item"], r["k"], PPAD) in sc])
    tau = float(np.quantile(acq_pos, 0.02))
    res["tau"] = tau
    for r in R:
        r["sem"] = sc.get((r["part"], r["cond"], r["item"], r["k"], PPAD), -1.0)
        r["keep"] = r["sem"] >= tau
    sub = {}
    for part in PARTS:
        for cond in CONDS:
            prim = [r for r in R if r["part"] == part and r["cond"] == cond and r["primary"]]
            P, N = [r for r in prim if r["pos"]], [r for r in prim if not r["pos"]]
            d = {"positives_retained": rate(P), "negatives_rejected": {"rejected": sum(not r["keep"] for r in N), "n": len(N)},
                 "pos_dark": rate([r for r in P if r["stratum"] == "dark"]), "pos_tipped": rate([r for r in P if r["tipped"]]), "pos_tipped_a1": rate([r for r in P if r["tipped"] and r["a1"]]),
                 "pos_tipped_not_a1": rate([r for r in P if r["tipped"] and not r["a1"]]), "pos_carried": rate([r for r in P if r["carried"]]), "pos_partial_vis": rate([r for r in P if r["vis"] == "partial"]),
                 "pos_visible": rate([r for r in P if r["vis"] == "visible"]), "pos_selected": rate([r for r in P if r["selected"]])}
            cats = {}
            for r in N:
                c = cats.setdefault(f"{r['cat']}@{r['task']}", {"rejected": 0, "n": 0, "max_s": 0})
                c["n"] += 1
                c["rejected"] += not r["keep"]
                c["max_s"] = max(c["max_s"], round(r["s"], 3))
            d["negatives_by_category_task"] = cats
            ps = {}
            for r in P:
                ps.setdefault(r["scene"], []).append(r["keep"])
            d["scenes_with_retention_below_0.8"] = sorted([s, round(float(np.mean(v)), 3), len(v)] for s, v in ps.items() if np.mean(v) < 0.8)
            sec = [r for r in R if r["part"] == part and r["cond"] == cond and not r["primary"] and not r["pos"]]
            scat = {}
            for r in sec:
                c = scat.setdefault(str(r["cat"]), {"rejected": 0, "n": 0})
                c["n"] += 1
                c["rejected"] += not r["keep"]
            d["secondary_negatives_by_category"] = scat
            sub[f"{part}/{cond}"] = d
    res["at_tau"] = sub
    res["reference_C"] = reference_c(R, tau, T_cache)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"analysis_{model}.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def summary(res):
    D, A = res["discrimination"], res["geometry_A"]
    print(f"== {res['model']}  tau={res['tau']:.4g}")
    for part in PARTS:
        for cond in CONDS:
            k = f"{part}/{cond}/primary/pad{PPAD}"
            d = D.get(k, {})
            ks = f"{part}/{cond}/secondary/pad{PPAD}"
            print(f"  {part:12s} {cond:11s} primary AUC {d.get('auc')} {d.get('auc_ci95')} (pos {d.get('n_pos')}, neg {d.get('n_neg')}) | geometry A {A[f'{part}/{cond}']['auc']} | "
                  f"secondary AUC {D.get(ks, {}).get('auc')} (neg {D.get(ks, {}).get('n_neg')}) | pads {[D.get(f'{part}/{cond}/primary/pad{p}', {}).get('auc') for p in PADS]}")
            t = res["at_tau"][f"{part}/{cond}"]
            print(f"      at tau: pos kept {t['positives_retained']['frac']} neg rejected {t['negatives_rejected']} dark {t['pos_dark']['frac']} tipped(A1 {t['pos_tipped_a1']['frac']}, other {t['pos_tipped_not_a1']['kept']}/{t['pos_tipped_not_a1']['n']}) carried {t['pos_carried']['frac']} partial {t['pos_partial_vis']['frac']}")
            for v in ("v4", "C"):
                c = res["reference_C"][f"{part}/{cond}/{v}"]
                print(f"      {v:2s}: recall {c['visible_recall']} absent {c['absent_num_den']} dark {c['dark_recall']} tipped {c['tipped_recall']} wrong {c['confident_wrong_rate']} D {c['D']} {c['accuracy_verdict_if_rgbd'] or ''} {','.join(c['accuracy_criteria_not_met'])}")


def table(models):
    """Markdown summary of the saved analyses (pad 1.5 primary; rgbd unless stated)."""
    L = ["| model | part / cond | semantic AUC [95% CI] | geometry A AUC | secondary AUC | pos kept at tau | neg rejected at tau | tipped kept (A1) | v4 -> C absent | v4 -> C recall | v4 -> C tipped | C accuracy verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        a = json.loads((RES / f"analysis_{m}.json").read_text())
        for pc in ("acquisition/rgbd", "acquisition/depth_noise", "dev/rgbd", "dev/depth_noise", "confirmation/rgbd", "confirmation/depth_noise"):
            d, sec, g, t = a["discrimination"][f"{pc}/primary/pad1.5"], a["discrimination"][f"{pc}/secondary/pad1.5"], a["geometry_A"][pc], a["at_tau"][pc]
            v, c = a["reference_C"][f"{pc}/v4"], a["reference_C"][f"{pc}/C"]
            ci = d.get("auc_ci95") or [None, None]
            L.append(f"| {m} | {pc} | {d['auc']} [{ci[0]}, {ci[1]}] | {g['auc']} | {sec['auc']} | {t['positives_retained']['kept']}/{t['positives_retained']['n']} | "
                     f"{t['negatives_rejected']['rejected']}/{t['negatives_rejected']['n']} | {t['pos_tipped_a1']['kept']}/{t['pos_tipped_a1']['n']} | "
                     f"{v['absent_num_den'][0]}->{c['absent_num_den'][0]}/{c['absent_num_den'][1]} | {v['visible_recall']}->{c['visible_recall']} | {v['tipped_recall']}->{c['tipped_recall']} | "
                     f"{c['accuracy_verdict_if_rgbd'] or '-'} {','.join(c['accuracy_criteria_not_met'])} |")
    (RES / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--table"]:
        table(sys.argv[2:])
        sys.exit(0)
    R = rows()
    T_cache = {}
    for m in sys.argv[1:]:
        summary(analyse(m, [dict(r) for r in R], T_cache))
