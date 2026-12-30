# OS1 analysis: reads results_raw.json only. Applies the frozen gates of protocol.json.
import json, sys, collections
import numpy as np
d = json.load(open(sys.argv[1])); C = d["cases"]; CL = ["closed", "partially_open", "open_enough"]
def bal(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    if truth.sum() == 0 or (~truth).sum() == 0: return None
    return round(float(((pred & truth).sum() / truth.sum() + (~pred & ~truth).sum() / (~truth).sum()) / 2), 3)
ans = [c for c in C if c["answer"]]; out = {}
out["n"] = len(C); out["answered"] = len(ans); out["by_reason"] = dict(collections.Counter(c["reason"] for c in C if not c["answer"]))
out["reliability"] = dict(collections.Counter(c["reliability"] for c in C))
out["confusion"] = {l: {a: sum(1 for c in C if c["label"] == l and (c["answer"] or "abstained") == a) for a in CL + ["abstained"]} for l in CL}
out["per_class"] = {l: dict(n=sum(c["label"] == l for c in C), answered=sum(c["label"] == l for c in ans), correct=sum(c["label"] == l and c["answer"] == l for c in ans)) for l in CL}
tb = [c["label"] == "open_enough" for c in ans]; pb = [c["answer"] == "open_enough" for c in ans]
cls_ok = lambda cs, v: sum((c["label"] == "open_enough") == v for c in cs) >= 3 and len({c["seed"] for c in cs if (c["label"] == "open_enough") == v}) >= 2
evaluable = cls_ok(ans, True) and cls_ok(ans, False)
out["binary"] = dict(answered_open=sum(tb), answered_not_open=len(tb) - sum(tb), tp=sum(a and b for a, b in zip(pb, tb)), fp=sum(a and not b for a, b in zip(pb, tb)),
                     fn=sum((not a) and b for a, b in zip(pb, tb)), tn=sum((not a) and (not b) for a, b in zip(pb, tb)), balanced_accuracy=bal(pb, tb), evaluable=evaluable)
bl_same = bal([c["baseline_open"] for c in ans], tb); bl_all = bal([c["baseline_open"] for c in C], [c["label"] == "open_enough" for c in C])
out["baseline"] = dict(on_answered=bl_same, on_all_24=bl_all, all_24=dict(tp=sum(c["baseline_open"] and c["label"] == "open_enough" for c in C), fp=sum(c["baseline_open"] and c["label"] != "open_enough" for c in C),
                       fn=sum((not c["baseline_open"]) and c["label"] == "open_enough" for c in C), tn=sum((not c["baseline_open"]) and c["label"] != "open_enough" for c in C)))
rc = [c for c in C if c["reclosure"]]
out["reclosure"] = [dict(seed=c["seed"], run=c["run"], angle=c["angle"], label=c["label"], answer=c["answer"], reason=c["reason"], visible=c["evidence"].get("visible_share"), dark=c["evidence"].get("dark"), baseline_open=c["baseline_open"]) for c in rc]
out["scenes"] = {str(s): dict(cases=sum(c["seed"] == s for c in C), answered=sum(c["seed"] == s for c in ans), correct=sum(c["seed"] == s and c["answer"] == c["label"] for c in ans),
                              labels=[c["label"][:4] for c in C if c["seed"] == s], answers=[(c["answer"] or c["reason"])[:4] for c in C if c["seed"] == s]) for s in sorted({c["seed"] for c in C})}
c5 = all((c["reason"] == "occluded" and c["evidence"]["visible_share"] < 0.5) or (c["reason"] == "uncertain" and c["evidence"]["visible_share"] >= 0.5) or (c["reason"] == "not_found" and not c["evidence"]) for c in C if not c["answer"])
rc_ans = [c for c in rc if c["answer"]]
G = {}
G["C1"] = dict(value=f"{len(ans)} of {len(C)}", verdict="pass" if len(ans) >= 12 else "fail")
G["C2"] = dict(value=out["binary"]["balanced_accuracy"], verdict=("not evaluable" if not evaluable else ("pass" if out["binary"]["balanced_accuracy"] >= 0.85 else "fail")))
G["C3"] = dict(value=f"false open {sum(c['answer'] == 'open_enough' for c in rc)}, answered {len(rc_ans)} of {len(rc)}, answered correctly {sum(c['answer'] == c['label'] for c in rc_ans)}",
               verdict=("not evaluable" if not rc_ans else ("pass" if not any(c["answer"] == "open_enough" for c in rc) else "fail")))
G["C4"] = dict(value=f"estimator {out['binary']['balanced_accuracy']} vs baseline {bl_same} on the same answered cases", verdict=("not evaluable" if not evaluable or bl_same is None else ("pass" if out["binary"]["balanced_accuracy"] > bl_same else "fail")))
G["C5"] = dict(value=out["by_reason"], verdict="pass" if c5 else "fail")
v = [g["verdict"] for g in G.values()]
G["overall"] = "supported" if all(x == "pass" for x in v) else ("not supported" if "fail" in v else "inconclusive")
out["gates"] = G
# supplementary: per episode trajectory of (step, angle, answer)
S = collections.defaultdict(list)
for c in d["supplementary"] + C: S[(c["seed"], c["run"])].append(c)
tr = {}
for k, v in sorted(S.items()):
    v.sort(key=lambda c: c["step"]); tr[f"{k[0]} {k[1]}"] = [[c["step"], round(c["angle"], 2), (c["answer"] or c["reason"])[:4], c["evidence"].get("visible_share"), c["evidence"].get("dark")] for c in v]
out["trajectories"] = tr
sup = d["supplementary"]; sa = [c for c in sup if c["answer"]]
out["supplementary"] = dict(frames=len(sup), answered=len(sa), confusion={l: {a: sum(1 for c in sup if c["label"] == l and (c["answer"] or "abstained") == a) for a in CL + ["abstained"]} for l in CL})
json.dump(out, open(sys.argv[2], "w"), indent=1)
for k in ("n", "answered", "by_reason", "reliability", "confusion", "per_class", "binary", "baseline", "gates", "supplementary"): print(k, json.dumps(out[k]), file=sys.stderr)
for r in out["reclosure"]: print("reclosure", r, file=sys.stderr)
for s, r in out["scenes"].items(): print("scene", s, r, file=sys.stderr)
