#!/usr/bin/env python3
"""PER003 protected static evaluation, scoring side (reads the truth). Criteria R1 to R5 with their denominators,
uncertainty intervals, and the prespecified bounded-selection comparison. Everything here is frozen with the protocol
(docs/per003_evaluation_protocol.md) before any protected set is rendered.

  <VABAR python> per003_eval_score.py <render_dir> <estimates.json> <summary.json>

Definitions
  distinct shank observation   a distinct (hook, camera, result); the hooks do not move, so identical results count once
  catastrophic / inaccurate    as in development: above 10 mm or 20 degrees / above 4 mm or 10 degrees (declared reference)
  unoccluded scene             a scene of class u (name starts with "u"): the tools lie on the table or at the benchmark's reset pose
  unit                         a (scene, wrench) pair with the hook the task assigns to that wrench (E1 only)
  shank target                 a (scene, hook) pair
  selection                    exhaustive (all ranked cameras) is the reference and the condition of every criterion;
                               budgets 1, 3, 5, 10 are prefixes of the same ranking and are secondary comparisons
  R1  among S1-valid distinct shank observations: no catastrophic one and at most 5% inaccurate           (E1, E2)
  R2  S2 pairs under exhaustive selection: ring-to-tip error median < 2 mm, 95th percentile < 4 mm, none > 10 mm   (E1)
  R3  every (unoccluded scene, hook) has a valid shank estimate from at least one camera                 (E1, E2)
  R4  S2 returns a pair in at least 60% of all units                                                     (E1)
  R5  S1 keeps at least 25% of S0's accurate distinct shank observations                                 (E1, E2)
A criterion with an empty denominator is reported as not evaluable, which counts as not met."""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

import per002_score as S
import per003_reliable as R
import per003_score as D

BUDGETS = (1, 3, 5, 10, None)                                              # None: every ranked camera (exhaustive, the reference)
BOOT_SEED, BOOT_N = 0, 2000


def cp(k, n, level=0.95):
    """Exact (Clopper-Pearson) interval for k of n."""
    if n == 0:
        return None
    a = (1 - level) / 2
    return [round(0.0 if k == 0 else float(stats.beta.ppf(a, k, n - k + 1)), 4), round(1.0 if k == n else float(stats.beta.ppf(1 - a, k + 1, n - k)), 4)]


def prop(k, n):
    return {"count": int(k), "of": int(n), "share": round(k / n, 4) if n else None, "interval_95": cp(k, n)}


def shank_error(e, sh):
    d = S.hook_score(e, sh["declared"])
    a0, a1, tip = np.array(sh["declared"]["axis"][0]), np.array(sh["declared"]["axis"][1]), np.array(e["tip"])
    return {"tip": d["tip_error_mm"], "pos": d["axis_position_error_mm"], "ang": d["axis_angle_error_deg"], "catastrophic": bool(d["tip_error_mm"] > 10 or d["axis_position_error_mm"] > 10 or d["axis_angle_error_deg"] > 20),
            "inaccurate": bool(d["tip_error_mm"] > 4 or d["axis_position_error_mm"] > 4 or d["axis_angle_error_deg"] > 10), "wrong_end": bool(np.linalg.norm(tip - a1) < np.linalg.norm(tip - a0))}


def select_shank(cams, hook, cond, budget):
    """The frozen ranking (per003_reliable.rank on cheap observables), tried in order; the first VALID estimate. A budget is a prefix."""
    order = R.rank({c: f["hooks"][hook]["cheap"] for c, f in cams.items()})
    tried = order if budget is None else order[:budget]
    out = {"ranked_cameras": len(order), "calls": 0, "latency_s": 0.0, "camera": None, "rank": None, "rejections": collections.Counter()}
    for i, c in enumerate(tried):
        e = cams[c]["hooks"][hook][cond]
        out["calls"] += 1
        out["latency_s"] += cams[c]["hooks"][hook]["seconds"][cond]
        if e.get("available") and e.get("valid"):
            out.update(camera=c, rank=i + 1)
            break
        for w in (e.get("invalid_because") or [e.get("rejected", "unavailable")]):
            out["rejections"][w.split(" below ")[0].split(" above ")[0].split(" outside ")[0]] += 1
    out["termination"] = ("valid estimate found" if out["camera"] else "no camera sees the hook" if not order else "budget exhausted, none valid" if budget is not None and len(order) > budget else "every ranked camera tried, none valid")
    return out


def select_ring(cams, wrench, cond):
    order = R.rank({c: f["rings"][wrench]["cheap"] for c, f in cams.items()}, require=lambda v: v["hole_px"] > R.RING_MIN_HOLE_PX)
    out = {"calls": 0, "latency_s": 0.0, "camera": None}
    for c in order:
        out["calls"] += 1
        out["latency_s"] += cams[c]["rings"][wrench]["seconds"][cond]
        if cams[c]["rings"][wrench][cond]["available"]:
            out["camera"] = c
            break
    return out


def boot(values_by_scene, fn):
    """Scene-cluster bootstrap interval: scenes are resampled, all their units together."""
    scenes = sorted(values_by_scene)
    if len(scenes) < 2:
        return None
    rng, xs = np.random.default_rng(BOOT_SEED), []
    for _ in range(BOOT_N):
        v = [x for s in rng.choice(scenes, len(scenes)) for x in values_by_scene[s]]
        if v:
            xs.append(fn(v))
    return [round(float(np.percentile(xs, 2.5)), 3), round(float(np.percentile(xs, 97.5)), 3)]


def budgets(est, truth, meta, cond):
    """Per budget: shank selection for every shank target, and the ring-to-tip pair for every unit."""
    out = {}
    hooks, pair = meta["hooks"], meta["pair"]
    for b in BUDGETS:
        targets, units = [], []
        for scene, cams in est.items():
            sel = {h: select_shank(cams, h, cond, b) for h in hooks}
            for h in hooks:
                s = sel[h]
                targets.append({"scene": scene, "hook": h, **{k: s[k] for k in ("camera", "rank", "calls", "latency_s", "termination", "ranked_cameras")}, "rejections": dict(s["rejections"]),
                                **({"error": shank_error(cams[s["camera"]]["hooks"][h][cond], truth["shanks"][h])} if s["camera"] else {})})
            for w, h in pair.items():
                rg, s = select_ring(cams, w, cond), sel[h]
                u = {"scene": scene, "wrench": w, "hook": h, "ring_camera": rg["camera"], "hook_camera": s["camera"], "ring_calls": rg["calls"], "ring_latency_s": rg["latency_s"]}
                if rg["camera"] and s["camera"]:
                    tr = {"ring": truth["scenes"][scene]["rings"][w]}
                    u.update({ref: S.relative_score(cams[rg["camera"]]["rings"][w][cond], cams[s["camera"]]["hooks"][h][cond], {**tr, "shank": {"axis": truth["shanks"][h][ref]["axis"]}})["ring_to_tip_error_mm"] for ref in ("declared", "visible")})
                units.append(u)
        got_t = [t for t in targets if t["camera"]]
        pairs = [u for u in units if "declared" in u]
        x = np.array([u["declared"] for u in pairs]) if pairs else np.zeros(0)
        by_scene = collections.defaultdict(list)
        for u in pairs:
            by_scene[u["scene"]].append(u["declared"])
        term, rej = collections.Counter(t["termination"] for t in targets), collections.Counter()
        for t in targets:
            rej.update(t["rejections"])
        out["all" if b is None else str(b)] = {
            "shank_targets": len(targets), "shank_selected": prop(len(got_t), len(targets)),
            "selected_shank_catastrophic": prop(sum(t["error"]["catastrophic"] for t in got_t), len(got_t)), "selected_shank_inaccurate": prop(sum(t["error"]["inaccurate"] for t in got_t), len(got_t)),
            "selected_shank_tip_error_mm": D.dist([t["error"]["tip"] for t in got_t]), "shank_calls": int(sum(t["calls"] for t in targets)), "shank_calls_per_target": D.dist([t["calls"] for t in targets]),
            "shank_fitting_latency_s_total": round(float(sum(t["latency_s"] for t in targets)), 3), "shank_fitting_latency_s_per_target": D.dist([t["latency_s"] for t in targets]),
            "termination": dict(term), "rejection_reasons_of_tried_cameras": dict(rej.most_common()), "selected_cameras": dict(collections.Counter(t["camera"] for t in got_t).most_common()),
            "selected_camera_resolution": dict(collections.Counter("x".join(map(str, meta["camera_resolution"][t["camera"]])) for t in got_t).most_common()),
            "units": len(units), "units_with_a_pair": prop(len(pairs), len(units)) if units else None,
            "relative_declared_mm": D.dist([u["declared"] for u in pairs]), "relative_visible_mm": D.dist([u["visible"] for u in pairs]),
            "relative_median_interval_95_scene_bootstrap": boot(by_scene, np.median), "relative_p95_interval_95_scene_bootstrap": boot(by_scene, lambda v: np.percentile(v, 95)),
            "pairs_above_4mm": int((x > 4).sum()), "pairs_above_10mm": int((x > 10).sum()), "units_within_2mm_of_all_units": prop(int((x <= 2).sum()), len(units)) if units else None,
            "ring_calls": int(sum(u["ring_calls"] for u in units)), "ring_fitting_latency_s_total": round(float(sum(u["ring_latency_s"] for u in units)), 3), "units_without_ring": sum(u["ring_camera"] is None for u in units),
            "scenes_contributing_pairs": len(by_scene), "_targets": targets, "_units": units}
    return out


def criteria(rows, bud, meta, est, cond):
    av = [r for r in rows if r["available"]]
    ok = [r for r in av if r["valid"]]
    acc = [r for r in av if not r["inaccurate"]]
    has_units = bool(meta["pair"])
    ref = bud["all"]
    n_cat, n_bad = sum(r["catastrophic"] for r in ok), sum(r["inaccurate"] for r in ok)
    c = {"R1": {"valid_distinct_observations": len(ok), "catastrophic": prop(n_cat, len(ok)), "inaccurate": prop(n_bad, len(ok)), "distinct_views_hook_camera": len({(r["hook"], r["camera"]) for r in ok}), "scenes_with_a_valid_observation": len({r["scene"] for r in ok}),
                "scenes_with_an_inaccurate_valid_observation": len({r["scene"] for r in ok if r["inaccurate"]}), "met": bool(len(ok) > 0 and n_cat == 0 and n_bad / len(ok) <= 0.05)}}
    u = [(s, h) for s in est if s.startswith("u") for h in meta["hooks"]]
    got = [(s, h) for s, h in u if any(f["hooks"][h][cond].get("valid") for f in est[s].values())]
    c["R3"] = {"unoccluded_scene_hook_targets": prop(len(got), len(u)), "without_a_valid_shank": [list(x) for x in u if x not in got], "met": bool(u and len(got) == len(u))}
    keep = sum(r["valid"] for r in acc)
    c["R5"] = {"accurate_S0_estimates_kept": prop(keep, len(acc)), "met": bool(acc and keep / len(acc) >= 0.25)}
    if has_units:
        d = ref["relative_declared_mm"]
        c["R2"] = {"pairs": d["n"] if d else 0, "median_mm": d["median"] if d else None, "p95_mm": d["p95"] if d else None, "max_mm": d["max"] if d else None, "median_interval_95_scene_bootstrap": ref["relative_median_interval_95_scene_bootstrap"],
                   "p95_interval_95_scene_bootstrap": ref["relative_p95_interval_95_scene_bootstrap"], "above_10mm": ref["pairs_above_10mm"], "scenes_contributing": ref["scenes_contributing_pairs"],
                   "met": bool(d and d["median"] < 2 and d["p95"] < 4 and ref["pairs_above_10mm"] == 0)}
        p = ref["units_with_a_pair"]
        c["R4"] = {"units_with_a_pair": p, "met": bool(p["of"] and p["share"] >= 0.60)}
    c["applicable"] = sorted(k for k in c if k.startswith("R"))
    c["failed"] = sorted(k for k in c["applicable"] if not c[k]["met"])
    return c


def strip(b):
    return {k: {a: v for a, v in x.items() if not a.startswith("_")} for k, x in b.items()}


def main(render_dir, est_path, out_path):
    d = Path(render_dir)
    meta, truth = json.loads((d / "meta.json").read_text()), json.loads((d / "truth.json").read_text())
    E = json.loads(Path(est_path).read_text())
    est = E["scenes"]
    frames = [f for cams in est.values() for f in cams.values()]
    out = {"set": meta["set"], "task": meta["task"], "thresholds": E["thresholds"], "scenes": len(est), "cameras": len(meta["cameras"]), "hooks": meta["hooks"], "wrenches": meta["wrenches"], "units": len(est) * len(meta["pair"]),
           "primary_condition": "unknown", "conditions": {}}
    for cond in ("unknown", "known"):
        rows = D.shank_rows(est, truth, cond)
        bud = budgets(est, truth, meta, cond)
        out["conditions"][cond] = {"criteria": criteria(rows, bud, meta, est, cond), "shank": D.shank_summary(rows, cond == "known"), "selection_budgets": strip(bud),
                                   "relative_same_camera_and_unchecked": {k: v for k, v in D.relative(est, truth, meta["pair"], cond).items() if k != "units"} if meta["pair"] else None,
                                   "units_exhaustive": bud["all"]["_units"], "shank_targets_exhaustive": bud["all"]["_targets"]}
    hk = [h for f in frames for h in f["hooks"].values() if h["cheap"]["px"] > 0]
    rg = [r for f in frames for r in f["rings"].values() if r["cheap"]["px"] > 0]
    out["ring"] = {"frames_with_a_wrench_in_view": len(rg), "hole_enclosed": sum(r["cheap"]["hole_px"] > 0 for r in rg), "M1_available_unknown": sum(r["unknown"]["available"] for r in rg)}
    out["cost"] = {"frames": len(frames), "pixels_rendered_per_scene": int(sum(w * h for w, h in meta["camera_resolution"].values())), "render_s_per_scene_all_cameras": D.dist(meta["render_s"]), "render_s_total": round(float(sum(meta["render_s"])), 3),
                   "gpu_mib_max": max([x for x in meta["gpu_mib"] if x is not None], default=None), "note": "every camera of a scene is rendered in one call; a selection budget changes fitting cost only, not rendering cost",
                   "cheap_view_s_total": round(float(sum(h["cheap_s"] for h in hk) + sum(r["cheap_s"] for f in frames for r in f["rings"].values())), 3),
                   "shank_fit_and_check_s_per_call": {c: D.dist([h["seconds"][c] for h in hk]) for c in ("unknown", "known")}, "ring_fit_s_per_call": {c: D.dist([r["seconds"][c] for r in rg]) for c in ("unknown", "known")},
                   "shank_fit_and_check_s_if_every_camera_is_estimated": {c: round(float(sum(h["seconds"][c] for h in hk)), 3) for c in ("unknown", "known")}, "shank_check_alone_s": D.dist([h["check_s"] for h in hk if "check_s" in h])}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    for cond in ("unknown", "known"):
        c = out["conditions"][cond]
        print("=====", meta["set"], cond, "FAILED:", c["criteria"]["failed"], "of", c["criteria"]["applicable"])
        print(json.dumps({k: v for k, v in c["criteria"].items() if k.startswith("R")}))
        for k, b in c["selection_budgets"].items():
            print("  budget", k, json.dumps({a: b[a] for a in ("shank_selected", "selected_shank_catastrophic", "selected_shank_inaccurate", "shank_calls", "shank_fitting_latency_s_total", "units_with_a_pair", "relative_declared_mm", "pairs_above_10mm", "termination")}))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
