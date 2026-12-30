#!/usr/bin/env python3
"""SCALE001-M3-P1-D1 frozen-provider evaluation on D1 data with the declared diagnostic metrics
(docs/scale001/p1d1/frozen_d1.json "diagnostic_metrics"; written before any provider was run on D1 data).
Evaluation-only (labels are read here and never reach a provider); policy-venv; CPU.

  python scale001_d1_metrics.py evaluate <provider.py> <partition> <condition> <out_dir>
        runs the UNMODIFIED provider through the P1 sandbox runner on views/<partition> of D1, scores it with the
        unchanged P1 scorer, rho0 and gate (reported as a diagnostic, never as validation) and adds the D1 diagnostics
  python scale001_d1_metrics.py diagnose <estimates.jsonl> <partition> <condition> <out.json>   (diagnostics only)

Provider inputs are causal: the runner gives the keyframes of an episode in order after reset(); evaluation labels
(and future keyframes) are used only to define phases and errors."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_d1_stage  # noqa: E402,F401  (sets the D1 view root / declaration in the P1 runner)
import scale001_p1_runner as RN  # noqa: E402
import scale001_p1_scorer as SC  # noqa: E402
import scale001_d1_events as EV  # noqa: E402

FROZEN = json.loads((ROOT / "docs/scale001/p1/frozen_protocol.json").read_text())
D1 = scale001_d1_stage.D1
WRONG, REACQ, REACQ_KF, ATT_MOVE, MUG_STILL = 0.05, 0.025, 5, 0.03, 0.01


def _q(x):
    if not x:
        return {"n": 0}
    a = np.asarray(x, float)
    return {"n": len(a), "median": round(float(np.median(a)), 4), "p90": round(float(np.percentile(a, 90)), 4), "frac_gt_25mm": round(float((a > 0.025).mean()), 3),
            "frac_gt_50mm": round(float((a > 0.05).mean()), 3)}


def views_of(part):
    return sorted(p for p in (RN.VIEWS / part).iterdir() if p.is_dir())


def truth_of(views):
    """scale001_p1_scorer.truth, line for line, except that the camera calibration (K, E) is read from the STAGED
    provider-input file of the keyframe (identical arrays; D1's raw sensor copies were pruned for the disk ceiling)."""
    T = {}
    for v in views:
        lab_dir = D1 / v.name / "labels"
        for ep in sorted(p for p in v.iterdir() if p.is_dir()):
            lf = lab_dir / f"label_{ep.name}.jsonl"
            if not lf.exists():
                continue
            task, rest = ep.name.split("_seed")
            seed = int(rest.split("_ep")[0])
            for row in map(json.loads, open(lf)):
                sf = ep / f"s{row['step']:04d}.npz"
                if not sf.exists():
                    continue
                z = np.load(sf)
                t = {"collection": v.name, "episode": ep.name, "task": task, "scene": f"{task}|{seed}", "step": row["step"], "present": bool(row.get("mug_present", True)),
                     "E": {c: z[f"E_{c}"].tolist() for c in SC.CAMS}, "px": {c: row["cams"][c]["mug_px"] for c in SC.CAMS}}
                if t["present"]:
                    cen, axis, corners = SC.mug_geometry(row["mug_pose"], row["mug_model_id"])
                    t.update(centre=cen.tolist(), axis=axis.tolist(), handle=(row["mug_functional_points"][0] if row["mug_functional_points"] else None),
                             hull={c: SC.hull_area(z[f"K_{c}"], z[f"E_{c}"], corners) for c in SC.CAMS})
                T[f"{v.name}/{ep.name}/s{row['step']:04d}"] = t
    return T


def diagnose(T, est, per, part, cams):
    out = {"by_phase": {}, "stale": {}, "empty_grasp_false_attachment": {}, "reacquisition": {}, "loss_of_attachment": {}, "scene_balanced": {}}
    phase_items, intervals, fa, reacq, loss = {}, [], [], [], []
    for v in views_of(part):
        for ep in sorted(p for p in v.iterdir() if p.is_dir()):
            items = sorted(f"{v.name}/{ep.name}/{f.stem}" for f in ep.glob("s*.npz"))
            if not items:
                continue
            if not ep.name.startswith("hanging_mug"):
                for i in items:
                    phase_items.setdefault("absent", []).append(i)
                continue
            rows = EV.load_episode(ep, D1 / v.name / "labels" / f"label_{ep.name}.jsonl")
            vis = {int(i.split("/s")[-1]): per[i]["vis"] for i in items if i in per}
            evs, ph = EV.events(rows, vis)
            byk = {r["step"]: r for r in rows}
            steps = [int(i.split("/s")[-1]) for i in items]
            # phases (declared): static_before_grasp / attached / post_release_static / moving_unattached
            for k, (i, s) in enumerate(zip(items, steps)):
                r, prev = byk.get(s), byk.get(steps[k - 1]) if k else None
                mv = float(np.linalg.norm(r["c"] - prev["c"])) if (r is not None and prev is not None) else 0.0
                p = ph.get(s, "before_first_grasp")
                if p == "attached":
                    name = "attached"
                elif mv > EV.MOVE_M:
                    name = "moving_unattached"
                elif p == "post_release":
                    name = "post_release_static"
                else:
                    name = "static_before_grasp"
                phase_items.setdefault(name, []).append(i)
            # stale intervals: consecutive wrong reports
            cur = None
            seq = [(i, per.get(i, {})) for i in items]
            for k, (i, pr) in enumerate(seq):
                bad = pr.get("kind") == "report" and pr.get("err", 0) > WRONG
                if bad:
                    cur = cur or {"episode": f"{v.name}/{ep.name}", "start": steps[k], "kf": 0}
                    cur["kf"] += 1
                elif cur is not None:
                    cur["end_by"] = "reacquired" if pr.get("kind") == "report" and pr.get("err", 1) <= REACQ else ("abstained" if pr.get("kind") != "report" else "other report")
                    intervals.append(cur)
                    cur = None
            if cur is not None:
                cur["end_by"] = "episode end"
                intervals.append(cur)
            # empty / contact grasps: does the estimate move with the closing TCP while the mug stays?
            for e in evs:
                if e["type"] in ("grasp_empty", "grasp_contact"):
                    k0 = steps.index(e["step"]) if e["step"] in steps else None
                    if k0 is None:
                        continue
                    a = e["arm"]
                    win = [k for k in range(k0, min(k0 + 6, len(steps)))]
                    p0 = est.get(items[k0], {}).get("position")
                    moved_with = False
                    for k in win[1:]:
                        p1 = est.get(items[k], {}).get("position")
                        r0, r1 = byk.get(steps[k0]), byk.get(steps[k])
                        if p0 is None or p1 is None or r0 is None or r1 is None:
                            continue
                        if est[items[k]].get("status") not in SC.REPORT:
                            continue
                        tcp_mv = np.linalg.norm(r1["tcp"][a] - r0["tcp"][a])
                        if np.linalg.norm(np.subtract(p1, p0)) > ATT_MOVE and tcp_mv > ATT_MOVE and np.linalg.norm(r1["c"] - r0["c"]) < MUG_STILL:
                            moved_with = True
                    fa.append({"episode": f"{v.name}/{ep.name}", "step": e["step"], "type": e["type"], "estimate_followed_gripper": moved_with})
                if e["type"] in ("release_table", "release_elevated", "drop", "displaced_after_release", "slip", "reappear"):
                    if e["step"] not in steps:
                        continue
                    k0 = steps.index(e["step"])
                    delay, abst = None, 0
                    for j, k in enumerate(range(k0, len(steps))):
                        pr = per.get(items[k], {})
                        if pr.get("kind") == "report" and pr.get("err", 1) <= REACQ:
                            delay = j
                            break
                        if pr.get("kind") != "report":
                            abst += 1
                    reacq.append({"episode": f"{v.name}/{ep.name}", "event": e["type"], "step": e["step"], "delay_kf": delay, "abstentions_before": abst})
                    if e["type"] in ("release_table", "release_elevated", "drop", "slip"):
                        w = [per.get(items[k], {}) for k in range(k0, min(k0 + 5, len(steps)))]
                        reps = [x for x in w if x.get("kind") == "report"]
                        loss.append({"event": e["type"], "reports": len(reps), "wrong": sum(1 for x in reps if x.get("err", 0) > WRONG)})
    for name, its in phase_items.items():
        rows = [per[i] for i in its if i in per]
        obs = [r for r in rows if r["vis"] in ("visible", "partial")]
        visr = [r for r in rows if r["vis"] == "visible"]
        out["by_phase"][name] = {"keyframes": len(rows), "visible": len(visr), "coverage_visible": round(sum(r["kind"] == "report" for r in visr) / len(visr), 3) if visr else None,
                                 "abstention_visible_or_partial": round(sum(r["kind"] != "report" for r in obs) / len(obs), 3) if obs else None,
                                 "error_visible": _q([r["err"] for r in visr if "err" in r]), "error_all_reports": _q([r["err"] for r in rows if "err" in r]),
                                 "absent_abstention": round(sum(r["kind"] != "report" for r in rows) / len(rows), 3) if name == "absent" and rows else None}
    obs_n = sum(1 for r in per.values() if r["vis"] in ("visible", "partial"))
    L = [x["kf"] for x in intervals]
    out["stale"] = {"intervals": len(intervals), "episodes": len({x["episode"] for x in intervals}), "max_kf": max(L) if L else 0, "median_kf": float(np.median(L)) if L else 0,
                    "keyframes": sum(L), "frac_of_visible_or_partial": round(sum(L) / obs_n, 3) if obs_n else None,
                    "ended_by": {k: sum(1 for x in intervals if x["end_by"] == k) for k in ("reacquired", "abstained", "other report", "episode end")},
                    "coverage_jointly": round(sum(1 for r in per.values() if r["vis"] == "visible" and r["kind"] == "report") / max(1, sum(1 for r in per.values() if r["vis"] == "visible")), 3),
                    "list": intervals}
    out["empty_grasp_false_attachment"] = {"events": len(fa), "estimate_followed_gripper": sum(x["estimate_followed_gripper"] for x in fa), "list": fa}
    ok = [x for x in reacq if x["delay_kf"] is not None and x["delay_kf"] <= REACQ_KF]
    out["reacquisition"] = {"events": len(reacq), "within_5_kf": len(ok), "never": sum(1 for x in reacq if x["delay_kf"] is None),
                            "delay_kf_median": float(np.median([x["delay_kf"] for x in reacq if x["delay_kf"] is not None])) if any(x["delay_kf"] is not None for x in reacq) else None,
                            "by_event": {t: {"n": sum(1 for x in reacq if x["event"] == t), "within_5": sum(1 for x in ok if x["event"] == t)} for t in sorted({x["event"] for x in reacq})}}
    out["loss_of_attachment"] = {"events": len(loss), "reports": sum(x["reports"] for x in loss), "wrong_reports": sum(x["wrong"] for x in loss)}
    reps = [r for r in per.values() if r["kind"] == "report" and "err" in r]
    out["large_error_among_reports"] = {"reports": len(reps), "frac_gt_50mm": round(sum(r["err"] > WRONG for r in reps) / len(reps), 3) if reps else None}
    sc = {}
    for r in per.values():
        if r["vis"] == "visible" and "err" in r:
            sc.setdefault(r["scene"], []).append(r["err"])
    q = {s: _q(e) for s, e in sc.items()}
    out["scene_balanced"] = {"scenes": len(q), "mean_scene_median": round(float(np.mean([x["median"] for x in q.values()])), 4) if q else None,
                             "mean_scene_p90": round(float(np.mean([x["p90"] for x in q.values()])), 4) if q else None,
                             "worst_scene_p90": round(max(x["p90"] for x in q.values()), 4) if q else None, "per_scene": q}
    return out


def evaluate(provider, part, cond, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    views = views_of(part)
    summ = RN.run(provider, out / f"estimates_{part}_{cond}.jsonl", cond, views)
    est = {e["item"]: e for e in map(json.loads, open(out / f"estimates_{part}_{cond}.jsonl"))}
    T = truth_of(views)
    m, per = SC.score(T, est, rho0=FROZEN["visibility"]["rho0"], cams=RN.CONDITIONS[cond][0])
    m["privileged_violations"] = sum(len(RN.audit_view(v)["violations"]) for v in views)
    g = SC.gate(m, FROZEN["gate"])
    d = diagnose(T, est, per, part, RN.CONDITIONS[cond][0])
    res = {"provider": str(provider), "provider_sha256": hashlib.sha256(Path(provider).read_bytes()).hexdigest(), "partition": part, "condition": cond,
           "status": "D1 diagnostic (enriched challenge distribution); NOT validation", "gate_diagnostic": g, "metrics": m, "d1": d, "runner": summ}
    (out / f"d1_{part}_{cond}.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"partition": part, "condition": cond, "visible": {k: round(v, 4) for k, v in m["error_m"].get("visible", {}).items() if k in ("n", "median", "p90")},
                      "coverage_visible": round(m["coverage"].get("visible", 0), 3), "absent_abstention": m.get("absent_abstention"), "stale": {k: d["stale"][k] for k in ("intervals", "max_kf", "keyframes")},
                      "latency_p95": m["latency_s"].get("p95"), "privileged_violations": m["privileged_violations"]}))
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "evaluate" and len(a) == 5:
        evaluate(*a[1:5])
    else:
        sys.exit(__doc__)
