#!/usr/bin/env python3
"""V2-F063 simulator side. (V1 has unrelated files named f063*; this milestone is v2_f063_*.)

  python v2_f063_worker.py trace   <out.json> <tasks.json> ids=a,b,... [level=nominal] [observer=traced|traced_contained]
  python v2_f063_worker.py compose <out.jsonl> <tasks.json> <first> <n> conds=fixed@clean,contained@clean,... [scripted=1]

Conditions (`<observer>@<level>`, levels clean | nominal). The episode is v2_f057_worker.run in every one of them;
only the acting observer differs (make_observer is the one place v2_f057_worker builds it):
  fixed          F057: v2_f057_observer.Corrected (the official baseline), unchanged
  contained      F063: v2_f063_observer.Contained
  contained_off  the ablation: Contained with both rules off; must reproduce `fixed`
  probe          `fixed` (every decision is Corrected's) that also writes down, per look, whether rule A or rule B
                 of v2_f063_observer would have changed what was offered to the decision (`f063_probe`)
F061's read-only clearance measurements (v2_f061_worker.Measure) are taken in every condition.

`trace`: F057's episode (`fixed@<level>`, v2_f057_worker.run, unchanged) with the scripted experts, and the acting
observer replaced by `Traced`: v2_f057_observer.Corrected whose first-look assignment and later-look association
write down what they were given and what they computed. `Traced` decides exactly as `Corrected` (it calls the
unchanged methods and only reads their inputs and results). The harness adds, after each decision, which true object
stands under each cluster."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f057_observer as X57  # noqa: E402
import v2_f057_worker as W57  # noqa: E402
import v2_f063_observer as X63  # noqa: E402

W55, W56, H = W57.W55, W57.W56, W57.H
Q, F, W = X57.N.Q, X57.F, X57.W
KEEP = ("rect_centre", "rect_half", "height", "points", "per_camera", "cut_by_image", "appearance", "fill")


def _brief(d):
    return None if d is None else {k: d.get(k) for k in KEEP}


class Traced(X57.Corrected):
    """Corrected, unchanged in every decision; `self.trace` gets one entry per first-look assignment and per association."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.trace = []

    def _first(self, dets, rec):
        cand = [k for k, d in enumerate(dets) if self._inside(d) and d["points"] >= W.MIN_QUALITY_POINTS]
        ok = super()._first(dets, rec)
        idn = rec.get("identity") or {}
        self.trace.append({"kind": "first", "accepted": bool(ok), "designations": [x["relation"] for x in self.desc],
                           "clusters": [{**_brief(d), "inside_region": bool(self._inside(d)), "enough_points": bool(d["points"] >= W.MIN_QUALITY_POINTS), "candidate": k in cand, "view": Q.view(d),
                                         "colour_distance_to_each_object": [None if d.get("appearance") is None else round(F.distance(d["appearance"], F.CATALOGUE[x["name"]]), 4) for x in self.desc]} for k, d in enumerate(dets)],
                           "candidate_indices": cand, "identity": idn, "why_abstain": rec.get("why_abstain"),
                           "assigned_cluster": None if not ok else [dets.index(o["cluster"]) for o in rec["objects"]]})
        return ok

    def _associate(self):
        dets, task, obst, free, info = super()._associate()
        open_t = [i for i in range(self.n) if task[i][1] and self._is_open(*task[i])]
        kept = [i for i in range(self.n) if task[i][0] is not None and task[i][1] and i not in open_t]
        self.trace.append({"kind": "associate", "look": len(self.looks), "estimates": [[float(v) for v in e] for e in self.est], "moved": list(self.moved), "unverified": list(self.unverified),
                           "history": [list(h) for h in self.history], "clusters": [_brief(d) for d in dets], "free": list(free),
                           "task": [{"cluster_index": next((k for k, x in enumerate(dets) if x is d), None), "cluster": _brief(d), "why": list(why), "open": i in open_t, "kept": i in kept} for i, (d, why) in enumerate(task)],
                           "fit_of_each_free_cluster_to_each_open_object": {str(i): {str(k): {"fit": Q.fit(self.sig[i], dets[k]), "fits": bool(self._fits(self.sig[i], dets[k])),
                                                                                              "is_the_cluster_kept_for_object": [j for j in kept if task[j][0] is dets[k]],
                                                                                              "distance_to_each_estimate_m": [float(np.hypot(dets[k]["rect_centre"][0] - e[0], dets[k]["rect_centre"][1] - e[1])) for e in self.est]} for k in free} for i in open_t},
                           "signatures": [{"half": s["half"], "height": s["height"]} for s in self.sig], "obstacles": [[float(v) for v in o[:2]] for o in self.obstacles]})
        return dets, task, obst, free, info


class TracedContained(Traced, X63.Contained):
    """Contained with the same trace. The trace's `free` is what Contained offers to the decision."""


class Probe(X57.Corrected):
    """Corrected, unchanged in every decision; each look's record gets `f063_probe`."""

    def _first(self, dets, rec):
        ok = super()._first(dets, rec)
        un = X63.unchecked(self.desc, rec["identity"]) if ok else []
        rec["f063_probe"] = {"rule_a_would_abstain": bool(un), "designation_unchecked": un}
        return ok

    def _associate(self):
        dets, task, obst, free, info = super()._associate()
        kept = [k for k in free if any(d is dets[k] and why and not self._is_open(d, why) for d, why in task)]
        open_t = [i for i in range(self.n) if task[i][1] and self._is_open(*task[i])]
        open_o = [j for j in range(len(obst)) if obst[j] is None]
        self._probe = {"kept_clusters_offered": len(kept), "open_objects": open_t, "open_obstacles": len(open_o),
                       "kept_cluster_fits_open_object": {str(i): [k for k in kept if self._fits(self.sig[i], dets[k])] for i in open_t},
                       "other_fits_of_open_object": {str(i): len([k for k in free if k not in kept and self._fits(self.sig[i], dets[k])]) for i in open_t},
                       "kept_cluster_fits_open_obstacle": int(sum(any(self._fits(self.obst_sig[j], dets[k]) for k in kept) for j in open_o))}
        self._probe["rule_b_would_change_the_candidates"] = bool(any(self._probe["kept_cluster_fits_open_object"].values()) or self._probe["kept_cluster_fits_open_obstacle"])
        return dets, task, obst, free, info

    def look(self, need=()):
        self._probe = None
        r, rec = super().look(need)
        if self._probe is not None:
            rec["f063_probe"] = self._probe
        return r, rec


OBSERVERS = {"contained": X63.Contained, "contained_off": X63.ContainedOff, "probe": Probe, "traced": Traced, "traced_contained": TracedContained}


def run(sim, t, cond, ctl_a, ctl_b, switch=None, measure=True):
    """One episode of v2_f057_worker.run with the condition's observer; the record's keys are renamed to the condition."""
    import contextlib

    import v2_f061_worker as W61
    est, level = cond.split("@")
    make0 = W57.make_observer

    def make(spec, sim_, t_):
        if spec.split("@")[0] != "fixed" or est == "fixed":
            return make0(spec, sim_, t_)
        return OBSERVERS[est](W55.Camera(sim_, spec.split("@")[1], t_["seed"]), t_), None
    W57.make_observer = make
    try:
        with (W61.Measure(sim, t).installed() if measure else contextlib.nullcontext()):
            rec = W57.run(sim, t, f"fixed@{level}", ctl_a, ctl_b, switch)
    finally:
        W57.make_observer = make0
    if est != "fixed":
        rec["condition"] = cond
        for k in ("looks", "frames"):
            rec[k] = {cond: v for v in rec[k].values()}
    return rec


def compose(out, tasks, first, n, conds, scripted=False):
    import v2_f058_worker as W58
    W58.run_any = lambda sim, t, cond, a, b, switch=None: run(sim, t, cond, a, b, switch)     # v2_f058_worker.compose, unchanged: its loop, seeds and row format
    W58.compose(out, tasks, first, n, conds, scripted=scripted)


def trace(out, tasks, ids, level="nominal", cls=Traced):
    import v2_f058_worker as W58
    tasks = {t["id"]: t for t in json.loads(Path(tasks).read_text())}
    ctl_a, ctl_b, switch, _ = W58.H._controllers(out, True)
    make0, sims, res = W57.make_observer, {}, {}

    def make(spec, sim, t):
        if spec.split("@")[0] != "fixed":
            return make0(spec, sim, t)
        return cls(W55.Camera(sim, spec.split("@")[1], t["seed"]), t), None
    W57.make_observer = make
    try:
        for i in ids:
            t = tasks[i]
            sim = W55._sim_for(t, sims)
            keep = {}
            rec0 = W56.record

            def record(sim_, t_, vo, lr):                               # harness: the true object under every cluster of the trace entries written since the last look
                r = rec0(sim_, t_, vo, lr)
                true = {o: sim_.true_pose(o)[0][:2] for o in W55._everything(sim_, t_)}
                keep["vo"] = vo
                for e in vo.trace:
                    if "truth" in e:
                        continue
                    e["truth"] = {o: [float(p[0]), float(p[1])] for o, p in true.items()}
                    for c in e["clusters"]:
                        dist = {o: float(np.hypot(c["rect_centre"][0] - p[0], c["rect_centre"][1] - p[1])) for o, p in true.items()}
                        near = min(dist, key=dist.get)
                        c["true"], c["true_distance_m"] = (near if dist[near] <= W55.IDENT_M else None), dist[near]
                return r
            W56.record = record
            try:
                e = W57.run(sim, t, f"fixed@{level}", ctl_a, ctl_b, switch)
            finally:
                W56.record = rec0
            res[i] = {"episode": e, "trace": keep["vo"].trace if "vo" in keep else []}
            print(i, e.get("end"), len(e.get("moves", [])), flush=True)
    finally:
        W57.make_observer = make0
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, default=float) + "\n")


if __name__ == "__main__":
    import v2_f052_study  # noqa: F401  (registers the perturbation settings)
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    kw = dict(x.split("=", 1) for x in a if "=" in x)
    a = [x for x in a if "=" not in x]
    if cmd == "trace":
        trace(a[0], a[1], kw["ids"].split(","), kw.get("level", "nominal"), OBSERVERS[kw.get("observer", "traced")])
    elif cmd == "compose":
        compose(a[0], a[1], int(a[2]), int(a[3]), kw["conds"].split(","), scripted=bool(int(kw.get("scripted", 0))))
    else:
        sys.exit(__doc__)
