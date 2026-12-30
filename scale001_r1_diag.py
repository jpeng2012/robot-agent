#!/usr/bin/env python3
"""SCALE001-M3-P1-R1 failure-focused diagnostics for `localize_object` providers (EVALUATION ONLY; outside every
sandbox). Adds manipulation-phase, tracking-reliability and tail diagnostics next to the frozen P1 scorer, which stays
unchanged and alone decides the gate.

  python scale001_r1_diag.py report <partition> <estimates.jsonl> <out.json>     full local report (any partition)

PHASE of a keyframe (from the evaluation-only labels: the mug's true geometric centre c_t, and the proprioceptive TCP
positions; thresholds frozen in docs/scale001/p1r1/frozen_protocol_r1.json):
  untouched   the mug has not moved since the episode start (|c_t - c_0| <= MOVE_M) and no TCP is within NEAR_M
  approach    the mug has not moved yet, a TCP is within NEAR_M (gripper next to the mug, before it moves)
  carried     the mug moved since the previous keyframe (> MOVE_M), or it is lifted (> LIFT_M above its start height)
              with a TCP within NEAR_M (grasped, lifted, transported, placed)
  contact     the mug moved earlier, is now static and not lifted, a TCP within NEAR_M (re-grasp, push, placing)
  released    the mug moved earlier, is now static, no TCP within NEAR_M (after release, on the table or the rack)
  off_table   the mug centre is more than OFF_M below its start height (it fell off the table)
A RELEASE EVENT is the first `released` keyframe after a `carried`/`contact` keyframe.

AGENT-VISIBLE OUTPUT (feedback()): counts, coverage, error quantiles rounded to the millimetre and bucket fractions per
phase / per episode / scene-balanced, stale-run counts and lengths, reacquisition after release, false-confidence
counts, uncertainty calibration fractions; sequence(): per keyframe of one ACQUISITION episode the candidate's OWN
output, the proprioception, the phase and an error bucket. Never true coordinates, offsets, directions or model ids."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_p1_scorer as SC  # noqa: E402

PROTO = json.loads((ROOT / "docs/scale001/p1r1/frozen_protocol_r1.json").read_text())
D = PROTO["diagnostics"]
NEAR_M, MOVE_M, LIFT_M, OFF_M = D["near_m"], D["move_m"], D["lift_m"], D["off_m"]
STALE_ERR_M, STALE_STILL_M, STALE_MIN_LEN = D["stale_err_m"], D["stale_still_m"], D["stale_min_keyframes"]
TAIL_M, WRONG_M, GRIP_CHANGE = D["tail_m"], D["confident_wrong_m"], D["gripper_change"]
PHASES = ("untouched", "approach", "carried", "contact", "released", "off_table")


def _r(x, nd=3):
    return None if x is None else round(float(x), nd)


def proprio(view_root, item_ids):
    """{item: {"gripper": [2], "tcp_left": xyz, "tcp_right": xyz}} from the agent views (proprioception only)."""
    out = {}
    for i in item_ids:
        coll, tag, step = i.split("/")
        z = np.load(Path(view_root) / coll / tag / f"{step}.npz")
        out[i] = {"gripper": z["gripper"].tolist(), "tcp_left": z["tcp_left"][:3].tolist(), "tcp_right": z["tcp_right"][:3].tolist()}
    return out


def phases(T, P):
    """{item: phase} for the mug-present items of T (truth) with proprioception P."""
    by_ep = {}
    for i, t in T.items():
        if t["present"]:
            by_ep.setdefault(t["episode"], []).append((t["step"], i))
    out = {}
    for ep, lst in by_ep.items():
        lst.sort()
        c0 = np.asarray(T[lst[0][1]]["centre"])
        moved, prev = False, c0
        for _, i in lst:
            c = np.asarray(T[i]["centre"])
            near = min(np.linalg.norm(np.asarray(P[i][k]) - c) for k in ("tcp_left", "tcp_right")) <= NEAR_M
            moving = np.linalg.norm(c - prev) > MOVE_M
            lifted = c[2] - c0[2] > LIFT_M
            moved = moved or np.linalg.norm(c - c0) > MOVE_M
            if c0[2] - c[2] > OFF_M:
                ph = "off_table"
            elif not moved:
                ph = "approach" if near else "untouched"
            elif moving or (lifted and near):
                ph = "carried"
            else:
                ph = "contact" if near else "released"
            out[i] = ph
            prev = c
    return out


def _q(errs):
    if not errs:
        return {"n": 0}
    e = np.asarray(errs)
    return {"n": len(e), "median": _r(np.median(e)), "p90": _r(np.quantile(e, 0.9)), "frac_gt_25mm": _r(np.mean(e > TAIL_M), 2), "frac_gt_50mm": _r(np.mean(e > WRONG_M), 2)}


def analyse(T, per, ph, P, est):
    """Evaluation-only diagnostics (full precision; feedback() reduces them to the agent-visible form)."""
    vis = {i: r for i, r in per.items() if r["vis"] == "visible"}
    m = {"by_phase": {}, "by_episode": {}, "scene_balanced": {}, "stale": {}, "after_release": {}, "gripper_change": {}, "confidence": {}, "uncertainty": {}}
    for p in PHASES:
        rows = [r for i, r in vis.items() if ph.get(i) == p]
        m["by_phase"][p] = {"visible_items": len(rows), "coverage": _r(np.mean([r["kind"] == "report" for r in rows]), 2) if rows else None, **_q([r["err"] for r in rows if "err" in r])}
    eps = {}
    for i, r in per.items():
        eps.setdefault(r["episode"], []).append((r["step"], i))
    scenes = {}
    for ep, lst in sorted(eps.items()):
        lst.sort()
        ev = [per[i]["err"] for _, i in lst if per[i]["vis"] == "visible" and "err" in per[i]]
        m["by_episode"][ep] = {"keyframes": len(lst), **_q(ev), "max": _r(max(ev)) if ev else None}
        if ev:
            scenes.setdefault(per[lst[0][1]]["scene"], []).extend(ev)
    sq = [_q(v) for v in scenes.values()]
    m["scene_balanced"] = {"scenes": len(sq), "mean_scene_median": _r(np.mean([s["median"] for s in sq])) if sq else None, "mean_scene_p90": _r(np.mean([s["p90"] for s in sq])) if sq else None,
                           "mean_scene_frac_gt_25mm": _r(np.mean([s["frac_gt_25mm"] for s in sq]), 2) if sq else None, "worst_scene_p90": _r(max(s["p90"] for s in sq)) if sq else None}
    runs, rel, grip = [], {"0-2": [], "3-9": [], "10+": []}, []
    reacq = []
    for ep, lst in eps.items():
        lst.sort()
        cur, since, prev_ph, prev_i, pending = [], None, None, None, None
        for _, i in lst:
            r, e = per[i], est.get(i) or {}
            pw = np.asarray(r["pos_w"]) if "pos_w" in r else None
            still = prev_i is not None and pw is not None and "pos_w" in per[prev_i] and np.linalg.norm(pw - np.asarray(per[prev_i]["pos_w"])) < STALE_STILL_M
            if "err" in r and r["err"] > STALE_ERR_M and (still or not cur):
                cur.append(i)
            else:
                if len(cur) >= STALE_MIN_LEN:
                    runs.append(cur)
                cur = [i] if ("err" in r and r["err"] > STALE_ERR_M) else []
            p = ph.get(i)
            if p == "released" and prev_ph in ("carried", "contact"):
                since, pending = 0, 0
            elif p == "released" and since is not None:
                since += 1
            elif p != "released":
                since = None
                if pending is not None:
                    reacq.append(None)
                pending = None
            if p == "released" and since is not None and r["vis"] == "visible":
                rel["0-2" if since <= 2 else "3-9" if since <= 9 else "10+"].append(r.get("err", np.nan))
                if pending is not None and "err" in r and r["err"] <= TAIL_M:
                    reacq.append(since)
                    pending = None
            if prev_i is not None and r["vis"] == "visible" and "err" in r:
                g0, g1 = np.asarray(P[prev_i]["gripper"]), np.asarray(P[i]["gripper"]) if i in P else None
                if g1 is not None and np.max(np.abs(g1 - g0)) > GRIP_CHANGE:
                    grip.append(r["err"])
            prev_ph, prev_i = p, i
        if len(cur) >= STALE_MIN_LEN:
            runs.append(cur)
        if pending is not None:
            reacq.append(None)
    m["stale"] = {"runs": len(runs), "items": sum(map(len, runs)), "max_len": max(map(len, runs)) if runs else 0, "episodes": sorted({per[r[0]]["episode"] for r in runs})}
    m["after_release"] = {k: _q([x for x in v if x == x]) | {"abstained": sum(x != x for x in v)} for k, v in rel.items()}
    m["reacquisition"] = {"release_events": len(reacq), "reacquired_at_release": sum(x == 0 for x in reacq), "reacquired_later": sum(x is not None and x > 0 for x in reacq), "never": sum(x is None for x in reacq)}
    m["gripper_change"] = _q(grip)
    reports = [r for r in per.values() if r["kind"] == "report" and r["vis"] in ("visible", "partial") and "err" in r]
    m["confidence"] = {"reports_visible_or_partial": len(reports), "confident_wrong_gt_50mm": sum(r["err"] > WRONG_M for r in reports),
                       "abstained_on_visible": sum(r["kind"] != "report" for r in vis.values()),
                       "abstained_on_unobservable": sum(r["kind"] != "report" for r in per.values() if r["vis"] == "unobservable"),
                       "unobservable": sum(r["vis"] == "unobservable" for r in per.values()),
                       "reported_on_absent": sum(r["kind"] == "report" for r in per.values() if r["vis"] == "absent")}
    unc = [(r["err"], (est.get(i) or {}).get("uncertainty_m")) for i, r in per.items() if "err" in r and r["vis"] in ("visible", "partial")]
    unc = [(e, u) for e, u in unc if isinstance(u, (int, float)) and u == u]
    m["uncertainty"] = {"reports_with_uncertainty": len(unc), "frac_err_within_uncertainty": _r(np.mean([e <= u for e, u in unc]), 2) if unc else None,
                        "overconfident_gt_50mm_with_u_lt_25mm": sum(e > WRONG_M and u < TAIL_M for e, u in unc)}
    m["_runs"] = runs
    return m


def feedback(m):
    """Agent-visible form: drops the internal run lists; everything else is already aggregate and rounded."""
    return {k: v for k, v in m.items() if not k.startswith("_")}


def bucket(x):
    return SC.bucket(x)


def sequence(T, per, ph, P, est, episode, runs=()):
    """Causally ordered per-keyframe record of ONE episode: the candidate's own output, proprioception, phase, error
    bucket and flags. No true coordinates."""
    stale = {i for r in runs for i in r}
    rows = []
    lst = sorted((r["step"], i) for i, r in per.items() if r["episode"] == episode)
    prev = None
    for s, i in lst:
        r, e, p = per[i], est.get(i) or {}, P.get(i, {})
        g = p.get("gripper")
        rows.append({"step": s, "gripper": [round(x, 2) for x in g] if g else None, "tcp_left": [round(x, 3) for x in p["tcp_left"]] if p else None,
                     "tcp_right": [round(x, 3) for x in p["tcp_right"]] if p else None, "status": e.get("status"),
                     "position": [round(float(x), 3) for x in e["position"]] if isinstance(e.get("position"), list) and len(e["position"]) == 3 else None,
                     "frame": e.get("frame"), "uncertainty_m": e.get("uncertainty_m"), "note": str(e.get("note") or "")[:80] or None, "error": (e.get("error") or None) and str(e["error"])[:120],
                     "visibility": r["vis"], "phase": ph.get(i, "no_mug"), "error_bucket": bucket(r["err"]) if "err" in r else None,
                     "flags": [f for f, on in (("stale_run", i in stale), ("gripper_change", prev is not None and g and P.get(prev) and max(abs(a - b) for a, b in zip(g, P[prev]["gripper"])) > GRIP_CHANGE)) if on]})
        prev = i
    return rows


def report(partition, est_file, out):
    import scale001_p1_runner as RN
    views = sorted(p for p in (RN.VIEWS / partition).iterdir() if p.is_dir())
    T = {}
    for v in views:
        T.update({i: t for i, t in SC.truth(RN.VIEWS.parent / v.name).items() if (RN.VIEWS / partition / i).with_suffix(".npz").exists()})
    est = {e["item"]: e for e in map(json.loads, open(est_file))}
    rho0 = json.loads((ROOT / "docs/scale001/p1/frozen_protocol.json").read_text())["visibility"]["rho0"]
    m, per = SC.score(T, est, rho0=rho0)
    P = proprio(RN.VIEWS / partition, list(T))
    ph = phases(T, P)
    d = analyse(T, per, ph, P, est)
    d["_runs"] = [[i for i in r] for r in d["_runs"]]
    res = {"partition": partition, "estimates": str(est_file), "frozen_gate": SC.gate(m, json.loads((ROOT / "docs/scale001/p1/frozen_protocol.json").read_text())["gate"]),
           "visible": m["error_m"].get("visible"), "coverage": m["coverage"], "absent_abstention": m.get("absent_abstention"), "diagnostics": d}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "report":
        r = report(sys.argv[2], sys.argv[3], sys.argv[4])
        print(json.dumps({k: r[k] for k in ("partition", "visible", "absent_abstention")} | {"by_phase": r["diagnostics"]["by_phase"], "stale": r["diagnostics"]["stale"],
                          "reacquisition": r["diagnostics"]["reacquisition"], "scene_balanced": r["diagnostics"]["scene_balanced"]}, indent=1, default=str))
    else:
        sys.exit(__doc__)
