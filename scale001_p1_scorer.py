#!/usr/bin/env python3
"""SCALE001-M3-P1 offline scorer for `localize_object` providers (EVALUATION ONLY; runs outside every sandbox).

  python scale001_p1_scorer.py selftest
  python scale001_p1_scorer.py truth <collection_dir> <out.json>          ground truth of every recorded keyframe
  python scale001_p1_scorer.py score <truth.json> <estimates.jsonl> <out.json> [partition-name]

ITEM. One recorded keyframe of one episode: "<collection>/<episode tag>/s<step>" with the RGB-D observation of the
three policy cameras (P1 sensor stream) and the query {"description": "mug"}. Labels come only from the separate
evaluation-only label stream (scale001_p1_rgbd_sidecar.py) and never leave this process.

TARGET. The mug's GEOMETRIC CENTRE: the centre of the asset's axis-aligned bounding box (model_data<id>.json `center`
times `scale`, object frame) carried to the world by the simulator pose of the mug of that keyframe. It is a point in
free space at about half the mug height, inside the body (not a visible surface point). The HANDLE keypoint (the
asset's functional point 0) and the mug AXIS (object +y, the rotational-symmetry axis) are scored separately and only
when a provider reports them; the mug is treated as symmetric about its axis, so the axis is the only orientation that
is scored (handle direction comes from the keypoint).

VISIBILITY (from the simulator's actor segmentation, independent of any candidate), per item over the cameras given:
  absent        the scene has no mug (a mug-free task)
  visible       some camera sees >= VIS_PX mug pixels AND at least VIS_FRAC of the area of the mug's projected
                bounding-box hull (rho = mug pixels / hull area, normalised by RHO0, the 0.9 quantile of rho over the
                acquisition items: an unoccluded mug in full view)
  partial       some camera sees >= PART_PX mug pixels, not `visible` (occluded by the gripper/rack or cut by the border)
  unobservable  the mug exists but no camera sees PART_PX pixels of it (out of view or fully occluded)

ESTIMATE (one JSON line per item, written by the provider runner, never by the provider about itself where noted):
  {"item": id, "status": "localized"|"partially_localized"|"occluded"|"not_found"|"uncertain",
   "position": [x, y, z] | null, "frame": "world" | "<camera name>" (OpenCV camera frame of that camera at this keyframe),
   "uncertainty_m": float | null, "keypoints": {"handle": [x, y, z]} | absent, "axis": [x, y, z] | absent,
   "latency_s": float (MEASURED BY THE RUNNER), "error": str | null (runner: exception / timeout / invalid output)}
A REPORT is a status localized/partially_localized with a finite 3-vector position in a known frame; everything else
(other statuses, missing or malformed position, unknown frame, runner error) is an ABSTENTION. Runner errors and
frame errors are also counted separately. Keypoints and axis follow the position's frame.

METRICS. Errors in metres on reports: median, mean, RMSE, p90, max, per visibility class; coverage (report rate) on
visible / partial / unobservable; abstention and false-localisation rate on absent; temporal consistency (change of
the world estimate between consecutive keyframes of an episode in which the mug moved < STATIC_M); handle and axis
errors; latency (median, p95, max); runner errors; frame errors. Scene-clustered bootstrap intervals for the visible
median and p90.

The GATE (frozen in docs/scale001/p1/frozen_protocol.json) is evaluated by gate(); agent-visible feedback is produced
by feedback() (aggregates and per-item buckets, never coordinates, offsets or directions)."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
GEOM = json.loads((ROOT / "docs/scale001/p1/mug_asset_geometry.json").read_text())
CAMS = ("head_camera", "left_camera", "right_camera")
VIS_PX, PART_PX, VIS_FRAC, STATIC_M = 150, 20, 0.6, 0.002
RHO0 = None                                       # set from the acquisition items (frozen protocol); None -> computed per call
STATUSES = ("localized", "partially_localized", "occluded", "not_found", "uncertain")
REPORT = ("localized", "partially_localized")
BUCKETS = (0.005, 0.010, 0.025, 0.050, 0.100)


# ------------------------------------------------------------------ geometry
def quat_wxyz_to_R(q):
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mug_geometry(pose, model_id):
    """(centre_w, axis_w, obb_corners_w (8, 3)) of the mug for a pose [x y z qw qx qy qz]."""
    g = GEOM[str(model_id)]
    s, c, ext = np.asarray(g["scale"], float), np.asarray(g["center"], float), np.asarray(g["extents"], float)
    Rm, p = quat_wxyz_to_R(pose[3:7]), np.asarray(pose[:3], float)
    cl, half = c * s, ext * s / 2
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half + cl
    return p + Rm @ cl, Rm[:, 1], corners @ Rm.T + p


def to_world(v, frame, E):
    """A point given in `frame` ('world' or a camera name: OpenCV camera frame, E = world->camera [R|t])."""
    v = np.asarray(v, float)
    if frame == "world":
        return v
    return E[:, :3].T @ (v - E[:, 3])


def dir_to_world(d, frame, E):
    d = np.asarray(d, float)
    return d if frame == "world" else E[:, :3].T @ d


def hull_area(K, E, pts_w):
    """Area (pixels, unclipped) of the convex hull of the projections of pts_w; None if any point is behind the camera."""
    pc = pts_w @ E[:, :3].T + E[:, 3]
    if (pc[:, 2] <= 1e-6).any():
        return None
    uv = (pc @ K.T)[:, :2] / pc[:, 2:3]
    pts = sorted(map(tuple, uv))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for P in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], P) <= 0:
            lo.pop()
        lo.append(P)
    for P in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], P) <= 0:
            hi.pop()
        hi.append(P)
    h = lo[:-1] + hi[:-1]
    return 0.5 * abs(sum(h[i][0] * h[(i + 1) % len(h)][1] - h[(i + 1) % len(h)][0] * h[i][1] for i in range(len(h))))


# ------------------------------------------------------------------ ground truth
def truth(coll_dir):
    """{item id: truth} for every keyframe that has both a sensor file and a label line."""
    coll_dir = Path(coll_dir)
    out = {}
    for lf in sorted((coll_dir / "labels").glob("label_*.jsonl")):
        tag = lf.stem[len("label_"):]
        task, rest = tag.split("_seed")
        seed = int(rest.split("_ep")[0])
        for row in map(json.loads, open(lf)):
            sf = coll_dir / "sensor" / f"sensor_{tag}" / f"s{row['step']:04d}.npz"
            if not sf.exists():
                continue
            z = np.load(sf)
            t = {"collection": coll_dir.name, "episode": tag, "task": task, "scene": f"{task}|{seed}", "step": row["step"], "present": bool(row.get("mug_present", True)),
                 "E": {c: z[f"E_{c}"].tolist() for c in CAMS}, "px": {c: row["cams"][c]["mug_px"] for c in CAMS}}
            if t["present"]:
                cen, axis, corners = mug_geometry(row["mug_pose"], row["mug_model_id"])
                t.update(centre=cen.tolist(), axis=axis.tolist(), handle=(row["mug_functional_points"][0] if row["mug_functional_points"] else None),
                         hull={c: hull_area(z[f"K_{c}"], z[f"E_{c}"], corners) for c in CAMS})
            out[f"{coll_dir.name}/{tag}/s{row['step']:04d}"] = t
    return out


def rho_values(T, cams=CAMS):
    return [T[i]["px"][c] / T[i]["hull"][c] for i in T if T[i]["present"] for c in cams if T[i]["hull"].get(c) and T[i]["px"][c] >= VIS_PX]


def visibility(t, rho0, cams=CAMS):
    if not t["present"]:
        return "absent"
    if any(t["px"][c] >= VIS_PX and t["hull"].get(c) and (t["px"][c] / t["hull"][c]) / rho0 >= VIS_FRAC for c in cams):
        return "visible"
    if max(t["px"][c] for c in cams) >= PART_PX:
        return "partial"
    return "unobservable"


# ------------------------------------------------------------------ scoring
def _parse(e, t):
    """(report: bool, pos_w, handle_w, axis_w, kind) for one estimate; kind in report|abstain|runner_error|frame_error|malformed."""
    if e is None:
        return False, None, None, None, "runner_error"
    if e.get("error"):
        return False, None, None, None, "runner_error"
    if e.get("status") not in STATUSES:
        return False, None, None, None, "malformed"
    if e["status"] not in REPORT:
        return False, None, None, None, "abstain"
    pos, fr = e.get("position"), e.get("frame")
    try:
        pos = np.asarray(pos, float)
        assert pos.shape == (3,) and np.isfinite(pos).all()
    except Exception:
        return False, None, None, None, "malformed"
    if fr != "world" and fr not in CAMS:
        return False, None, None, None, "frame_error"
    E = None if fr == "world" else np.asarray(t["E"][fr], float)
    h = a = None
    try:
        kh = (e.get("keypoints") or {}).get("handle")
        if kh is not None and np.isfinite(np.asarray(kh, float)).all() and np.asarray(kh).shape == (3,):
            h = to_world(kh, fr, E)
        if e.get("axis") is not None:
            av = dir_to_world(e["axis"], fr, E)
            a = av / np.linalg.norm(av) if np.isfinite(av).all() and np.linalg.norm(av) > 0 else None
    except Exception:
        h = a = None
    return True, to_world(pos, fr, E), h, a, "report"


def _stats(errs):
    if not errs:
        return {"n": 0}
    x = np.asarray(errs, float)
    return {"n": int(len(x)), "median": float(np.median(x)), "mean": float(x.mean()), "rmse": float(np.sqrt((x ** 2).mean())), "p90": float(np.quantile(x, 0.9)), "max": float(x.max())}


def _boot(rows, q, n=2000, seed=0):
    """Scene-clustered bootstrap 95% interval of quantile q of the errors in rows [(scene, err)]."""
    scenes = sorted({s for s, _ in rows})
    if len(scenes) < 2:
        return None
    by = {s: [e for t, e in rows if t == s] for s in scenes}
    rng, vals = np.random.default_rng(seed), []
    for _ in range(n):
        pick = rng.choice(len(scenes), len(scenes))
        x = np.concatenate([by[scenes[i]] for i in pick])
        vals.append(np.quantile(x, q))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def score(T, estimates, rho0=None, cams=CAMS):
    """Full evaluation-only metrics of `estimates` ({item: estimate}) on the items of T."""
    rho0 = rho0 or RHO0 or float(np.quantile(rho_values(T, cams), 0.9))
    per = {}
    for i, t in T.items():
        rep, pw, hw, aw, kind = _parse(estimates.get(i), t)
        vis = visibility(t, rho0, cams)
        r = {"vis": vis, "kind": kind, "scene": t["scene"], "episode": t["episode"], "step": t["step"]}
        if rep and t["present"]:
            r["err"] = float(np.linalg.norm(pw - np.asarray(t["centre"])))
            r["pos_w"] = pw.tolist()
            if hw is not None and t.get("handle") is not None:
                r["handle_err"] = float(np.linalg.norm(hw - np.asarray(t["handle"])))
            if aw is not None:
                r["axis_err_deg"] = float(np.degrees(np.arccos(np.clip(aw @ np.asarray(t["axis"]), -1, 1))))
        e = estimates.get(i) or {}
        if isinstance(e.get("latency_s"), (int, float)):
            r["latency_s"] = float(e["latency_s"])
        per[i] = r
    m = {"items": len(per), "rho0": rho0, "counts": {}, "coverage": {}, "error_m": {}, "kinds": {}}
    for v in ("visible", "partial", "unobservable", "absent"):
        rows = [r for r in per.values() if r["vis"] == v]
        m["counts"][v] = len(rows)
        if not rows:
            continue
        m["coverage"][v] = sum(r["kind"] == "report" for r in rows) / len(rows)
        if v != "absent":
            m["error_m"][v] = _stats([r["err"] for r in rows if "err" in r])
    obs = [r for r in per.values() if r["vis"] in ("visible", "partial")]
    m["error_m"]["observable"] = _stats([r["err"] for r in obs if "err" in r])
    if m["counts"].get("absent"):
        m["absent_abstention"] = 1.0 - m["coverage"]["absent"]
        m["false_localization_rate"] = m["coverage"]["absent"]
    for k in ("report", "abstain", "runner_error", "frame_error", "malformed"):
        m["kinds"][k] = sum(r["kind"] == k for r in per.values())
    vis_rows = [(r["scene"], r["err"]) for r in per.values() if r["vis"] == "visible" and "err" in r]
    m["visible_scenes"] = len({s for s, _ in vis_rows})
    m["absent_scenes"] = len({r["scene"] for r in per.values() if r["vis"] == "absent"})
    m["bootstrap95"] = {"visible_median": _boot(vis_rows, 0.5), "visible_p90": _boot(vis_rows, 0.9)}
    m["handle_error_m"] = _stats([r["handle_err"] for r in per.values() if "handle_err" in r and r["vis"] == "visible"])
    m["axis_error_deg"] = _stats([r["axis_err_deg"] for r in per.values() if "axis_err_deg" in r and r["vis"] == "visible"])
    # temporal consistency: consecutive keyframes of one episode, mug static (< STATIC_M), both reported
    jit = []
    by_ep = {}
    for i, r in per.items():
        by_ep.setdefault(r["episode"], []).append((r["step"], i))
    for ep, lst in by_ep.items():
        lst.sort()
        for (s0, a), (s1, b) in zip(lst, lst[1:]):
            ta, tb = T[a], T[b]
            if ta["present"] and "pos_w" in per[a] and "pos_w" in per[b] and np.linalg.norm(np.subtract(ta["centre"], tb["centre"])) < STATIC_M:
                jit.append(float(np.linalg.norm(np.subtract(per[a]["pos_w"], per[b]["pos_w"]))))
    m["static_consecutive_change_m"] = _stats(jit)
    lat = [r["latency_s"] for r in per.values() if "latency_s" in r]
    m["latency_s"] = {"n": len(lat), "median": float(np.median(lat)), "p95": float(np.quantile(lat, 0.95)), "max": float(max(lat))} if lat else {"n": 0}
    return m, per


def gate(m, G):
    """Frozen gate G (frozen_protocol.json["gate"]) -> {"pass": bool, "checks": {...}, "sample": "adequate"|"feasibility only"}."""
    ev = m["error_m"].get("visible", {"n": 0})
    ck = {
        "visible_median_m": (ev.get("median", math.inf), ev.get("median", math.inf) <= G["visible_median_m"]),
        "visible_p90_m": (ev.get("p90", math.inf), ev.get("p90", math.inf) <= G["visible_p90_m"]),
        "visible_coverage": (m["coverage"].get("visible", 0.0), m["coverage"].get("visible", 0.0) >= G["visible_coverage"]),
        "absent_abstention": (m.get("absent_abstention", 0.0), m.get("absent_abstention", 0.0) >= G["absent_abstention"]),
        "runner_error_rate": (m["kinds"]["runner_error"] / max(1, m["items"]), m["kinds"]["runner_error"] / max(1, m["items"]) <= G["max_runner_error_rate"]),
        "frame_errors": (m["kinds"]["frame_error"], m["kinds"]["frame_error"] == 0),
        "latency_p95_s": (m["latency_s"].get("p95", math.inf), m["latency_s"].get("p95", math.inf) <= G["latency_p95_s"]),
        "privileged_violations": (m.get("privileged_violations", None), m.get("privileged_violations", None) == 0),
    }
    S = G["sample"]
    adequate = (m["counts"].get("visible", 0) >= S["min_visible_items"] and m["visible_scenes"] >= S["min_visible_scenes"]
                and m["counts"].get("absent", 0) >= S["min_absent_items"] and m["absent_scenes"] >= S["min_absent_scenes"])
    return {"pass": all(ok for _, ok in ck.values()), "checks": {k: {"value": v, "ok": ok} for k, (v, ok) in ck.items()}, "sample": "adequate" if adequate else "feasibility only"}


def bucket(x):
    for b in BUCKETS:
        if x < b:
            return f"<{b * 1000:.0f}mm"
    return f">={BUCKETS[-1] * 1000:.0f}mm"


def feedback(m, per):
    """Agent-visible summary of an ACQUISITION-partition score: aggregates rounded to the millimetre, counts, and per item
    only (visibility class, outcome kind, error bucket). No coordinates, offsets, directions or per-item exact errors."""
    r3 = lambda d: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}  # noqa: E731
    out = {"items": m["items"], "counts": m["counts"], "coverage": r3(m["coverage"]), "error_m": {k: r3(v) for k, v in m["error_m"].items()},
           "absent_abstention": round(m.get("absent_abstention", float("nan")), 3) if "absent_abstention" in m else None, "outcomes": m["kinds"],
           "handle_error_m": r3(m["handle_error_m"]), "axis_error_deg": {k: (round(v, 1) if isinstance(v, float) else v) for k, v in m["axis_error_deg"].items()},
           "static_consecutive_change_m": r3(m["static_consecutive_change_m"]), "latency_s": r3(m["latency_s"])}
    out["per_item"] = {i: {"visibility": r["vis"], "outcome": r["kind"], **({"error_bucket": bucket(r["err"])} if "err" in r else {})} for i, r in sorted(per.items())}
    return out


# ------------------------------------------------------------------ self test (synthetic; no simulator data)
def selftest():
    rng = np.random.default_rng(1)
    K = np.array([[300.0, 0, 160], [0, 300, 120], [0, 0, 1]])
    T = {}
    for s in range(6):
        for k in range(12):
            pose = [0.1 * s - 0.2, 0.05 * k - 0.2, 0.75, 1, 0, 0, 0]
            cen, axis, corners = mug_geometry(pose, 0)
            Rz = np.diag([1.0, -1.0, -1.0])                                     # camera above, looking down
            E = np.hstack([Rz, (-Rz @ np.array([0, 0, 1.5]))[:, None]])
            hull = hull_area(K, E, corners)
            px = int(0.7 * hull) if k < 8 else (int(0.2 * hull) if k < 10 else 0)
            T[f"c/hanging_mug_seed{s}_ep00/s{k:04d}"] = {"collection": "c", "episode": f"hanging_mug_seed{s}_ep00", "task": "hanging_mug", "scene": f"hanging_mug|{s}", "step": k,
                                                       "present": True, "E": {c: E.tolist() for c in CAMS}, "px": {c: px for c in CAMS}, "centre": cen.tolist(),
                                                       "axis": axis.tolist(), "handle": (cen + np.array([0.05, 0, 0])).tolist(), "hull": {c: hull for c in CAMS}}
    for s in range(2):
        for k in range(20):
            T[f"c/stack_blocks_three_seed{s}_ep00/s{k:04d}"] = {"collection": "c", "episode": f"stack_blocks_three_seed{s}_ep00", "task": "stack_blocks_three",
                                                              "scene": f"stack_blocks_three|{s}", "step": k, "present": False, "E": {c: E.tolist() for c in CAMS}, "px": {c: 0 for c in CAMS}}
    rho0 = 0.7

    def est(noise, abstain_absent=True, frame="world", drop=0.0):
        out = {}
        for i, t in T.items():
            if not t["present"]:
                out[i] = {"item": i, "status": "not_found" if abstain_absent else "localized", "position": None if abstain_absent else [0, 0, 0.8], "frame": "world", "latency_s": 0.05}
                continue
            if rng.random() < drop:
                out[i] = {"item": i, "status": "uncertain", "position": None, "frame": "world", "latency_s": 0.05}
                continue
            p = np.asarray(t["centre"]) + rng.normal(0, noise, 3)
            if frame != "world":
                E = np.asarray(t["E"][frame])
                p = E[:, :3] @ p + E[:, 3]
            out[i] = {"item": i, "status": "localized", "position": p.tolist(), "frame": frame, "latency_s": 0.05, "axis": t["axis"]}
        return out
    G = json.loads((ROOT / "docs/scale001/p1/frozen_protocol.json").read_text())["gate"] if (ROOT / "docs/scale001/p1/frozen_protocol.json").exists() else {
        "visible_median_m": 0.010, "visible_p90_m": 0.025, "visible_coverage": 0.80, "absent_abstention": 0.90, "max_runner_error_rate": 0.02, "latency_p95_s": 2.0,
        "sample": {"min_visible_items": 40, "min_visible_scenes": 5, "min_absent_items": 30, "min_absent_scenes": 2}}
    res = {}
    for name, e in {"accurate": est(0.002), "accurate_camframe": est(0.002, frame="head_camera"), "inaccurate": est(0.03), "no_abstain": est(0.002, abstain_absent=False),
                    "gaming_abstainer": est(0.002, drop=0.6), "missing": {}, "bad_frame": {i: {**v, "frame": "camera"} for i, v in est(0.002).items()}}.items():
        m, per = score(T, e, rho0)
        m["privileged_violations"] = 0
        res[name] = (gate(m, G), m)
    g = {k: v[0]["pass"] for k, v in res.items()}
    acc = res["accurate"][1]
    assert acc["counts"] == {"visible": 48, "partial": 12, "unobservable": 12, "absent": 40}, acc["counts"]
    assert g == {"accurate": True, "accurate_camframe": True, "inaccurate": False, "no_abstain": False, "gaming_abstainer": False, "missing": False, "bad_frame": False}, g
    assert abs(res["accurate_camframe"][1]["error_m"]["visible"]["median"] - acc["error_m"]["visible"]["median"]) < 0.002
    assert res["missing"][1]["kinds"]["runner_error"] == len(T)
    assert res["bad_frame"][1]["kinds"]["frame_error"] == 72
    assert acc["axis_error_deg"]["median"] < 1e-6
    fb = feedback(acc, score(T, est(0.002), rho0)[1])
    s = json.dumps(fb)
    assert "centre" not in s and "pos_w" not in s and "handle\"" not in s
    G_unpriv = dict(res["accurate"][1]); G_unpriv["privileged_violations"] = None
    assert not gate(G_unpriv, G)["pass"]                         # unknown violation count never passes
    print(json.dumps({"selftest": "ok", "gate_outcomes": g, "accurate_visible": {k: round(v, 4) for k, v in acc["error_m"]["visible"].items() if k != "n"},
                      "inaccurate_visible_median": round(res["inaccurate"][1]["error_m"]["visible"]["median"], 4), "sample": res["accurate"][0]["sample"]}))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "selftest":
        selftest()
    elif cmd == "truth":
        json.dump(truth(sys.argv[2]), open(sys.argv[3], "w"))
    elif cmd == "score":
        T = json.load(open(sys.argv[2]))
        est = {e["item"]: e for e in map(json.loads, open(sys.argv[3]))}
        m, per = score(T, est)
        json.dump({"metrics": m, "per_item": per}, open(sys.argv[4], "w"), indent=1)
        print(json.dumps(m, indent=1))
    else:
        sys.exit(__doc__)
