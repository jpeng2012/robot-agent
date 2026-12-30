#!/usr/bin/env python3
"""SCALE001-M3-P1-R1 tool host (policy-venv; started by scale001_r1_coder.py WITHOUT any ANTHROPIC* variable).
Extends the P1 tool host (scale001_p1_toolhost.py, unchanged) with failure-focused acquisition diagnostics:

  {"op": "run_python" | "items" | "check", ...}     as in P1 (/data = ACQUISITION agent views only)
  {"op": "score", "program", "condition", "show", "work"}
        -> P1 feedback (frozen scorer, unchanged) + "r1": scale001_r1_diag.feedback() on the same run + images
  {"op": "sequence", "episode", "show": [steps <= 4]}
        -> causally ordered per-keyframe record of one ACQUISITION episode from the LAST score run (candidate's own
           output, proprioception, phase, error bucket, flags) + head-camera images with the candidate's own estimate
  {"op": "catalogue"}  -> acquisition event catalogue (episode, step range, category), computed once from labels

Labels are read here (outside every sandbox) for the acquisition partition only; only aggregates, buckets, phases and
the candidate's own outputs leave this process."""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_p1_toolhost as TH  # noqa: E402  (redirects stdout to stderr; TH.OUT is the protocol stream)
import scale001_p1_runner as RN  # noqa: E402
import scale001_p1_scorer as SC  # noqa: E402
import scale001_r1_diag as DG  # noqa: E402

_state = {"last": None, "P": None, "ph": None}


def _proprio_phases():
    if _state["P"] is None:
        T = TH._acq_truth()
        _state["P"] = DG.proprio(TH.ACQ_VIEWS, list(T))
        _state["ph"] = DG.phases(T, _state["P"])
    return _state["P"], _state["ph"]


def score(program, condition, show, work):
    if condition not in TH.CONDITIONS:
        return {"result": {"error": f"unknown condition; one of {list(TH.CONDITIONS)}"}, "images": []}
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    est_f = work / f"estimates_{condition}.jsonl"
    summ = RN.run(program, est_f, condition, TH._views())
    est = {e["item"]: e for e in map(json.loads, open(est_f))}
    T = TH._acq_truth()
    m, per = SC.score(T, est, rho0=TH.FROZEN_RHO0(), cams=RN.CONDITIONS[condition][0])
    fb = SC.feedback(m, per)
    fb["runner"] = {"items": summ["items"], "wall_s": summ["wall_s"], "capabilities": summ["capabilities"], "condition": condition}
    fb["runner_error_examples"] = sorted({e["error"] for e in est.values() if e.get("error")})[:5]
    P, ph = _proprio_phases()
    d = DG.analyse(T, per, ph, P, est)
    fb["r1"] = DG.feedback(d)
    _state["last"] = {"T": T, "per": per, "est": est, "runs": d["_runs"], "condition": condition}
    json.dump({"metrics": m, "feedback": fb}, open(work / f"score_{condition}.json", "w"), default=str)
    imgs = [TH._overlay(i, est.get(i)) for i in (show or [])[:4] if i in T]
    return {"result": fb, "images": imgs}


def sequence(episode, show):
    L = _state["last"]
    if L is None:
        return {"result": {"error": "no score run yet in this session: call score_program first"}, "images": []}
    eps = {r["episode"] for r in L["per"].values()}
    if episode not in eps:
        return {"result": {"error": f"unknown episode; one of {sorted(eps)}"}, "images": []}
    P, ph = _proprio_phases()
    rows = DG.sequence(L["T"], L["per"], ph, P, L["est"], episode, L["runs"])
    items = {r["step"]: i for i, r in L["per"].items() if r["episode"] == episode}
    imgs = [TH._overlay(items[s], L["est"].get(items[s])) for s in (show or [])[:4] if s in items]
    return {"result": {"episode": episode, "condition": L["condition"], "keyframes": rows}, "images": imgs}


def catalogue():
    """Acquisition events (from labels, evaluation-side): category -> [(episode, first step, last step)]."""
    T = TH._acq_truth()
    P, ph = _proprio_phases()
    by_ep = {}
    for i, t in T.items():
        by_ep.setdefault(t["episode"], []).append((t["step"], i))
    cat = {"approach_then_carried": [], "release_event": [], "off_table": [], "mug_unobservable_while_present": [], "gripper_closes_without_lifting": []}
    rho0 = TH.FROZEN_RHO0()
    for ep, lst in sorted(by_ep.items()):
        lst.sort()
        seq = [(s, ph.get(i), SC.visibility(T[i], rho0), P[i]["gripper"]) for s, i in lst]
        if not T[lst[0][1]]["present"]:
            continue
        ap = [s for s, p, _, _ in seq if p in ("approach", "carried")]
        if ap:
            cat["approach_then_carried"].append([ep, ap[0], ap[-1]])
        for (s0, p0, _, _), (s1, p1, _, _) in zip(seq, seq[1:]):
            if p1 == "released" and p0 in ("carried", "contact"):
                cat["release_event"].append([ep, s1, s1])
        off = [s for s, p, _, _ in seq if p == "off_table"]
        if off:
            cat["off_table"].append([ep, off[0], off[-1]])
        un = [s for s, _, v, _ in seq if v == "unobservable"]
        if un:
            cat["mug_unobservable_while_present"].append([ep, un[0], un[-1]])
        if not any(p == "carried" and T[i]["centre"][2] - T[lst[0][1]]["centre"][2] > DG.LIFT_M for (s, i), (_, p, _, _) in zip(lst, seq)) and any(min(g) < 0.5 for *_, g in seq):
            cat["gripper_closes_without_lifting"].append([ep, lst[0][0], lst[-1][0]])
    return {"result": {"note": "episode, first step, last step; categories from evaluation-side labels (no coordinates)", **cat}}


OPS = {**TH.OPS, "score": lambda m: score(m["program"], m.get("condition", "rgbd"), m.get("show"), m["work"]),
       "sequence": lambda m: sequence(m["episode"], m.get("show")), "catalogue": lambda m: catalogue()}

if __name__ == "__main__":
    assert not any(k.startswith("ANTHROPIC") for k in os.environ), "the tool host must not hold API credentials"
    for line in sys.stdin:
        m = json.loads(line)
        t = time.time()
        try:
            r = OPS[m["op"]](m)
        except Exception as e:  # noqa: BLE001
            r = {"host_error": f"{type(e).__name__}: {e}"[-600:]}
        TH.OUT.write(json.dumps({**r, "host_s": round(time.time() - t, 2)}, default=str) + "\n")
