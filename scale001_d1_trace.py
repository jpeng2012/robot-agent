#!/usr/bin/env python3
"""SCALE001-M3-P1-D1 POST-HOC DIAGNOSIS (evaluation-only; policy-venv; CPU; no simulator, no model call).

  python scale001_d1_trace.py timeline <provider.py> <view_episode_dir> <label_coll_dir> <out.json> [condition] [recorded.jsonl]
  python scale001_d1_trace.py batch <provider.py> <views/partition> <label_root> <out_dir> <name>

Replays an UNMODIFIED frozen provider on the staged provider inputs of one episode (the same keyframe files, in step
order, with reset() first, exactly the observation dict the P1 runner builds) in this process instead of the sandbox,
so that its internal tracking state can be read after every call (attributes are only read, never written). The
replayed outputs are compared with the provider's recorded sandbox outputs when given, to show that the in-process
replay is the same computation.

Each timeline row has three strictly separate parts:
  "runtime"   what the provider legitimately sees: commanded/measured gripper, TCP positions, step
  "provider"  its output (status, position, uncertainty, note) and its internal state (attachment arm, last position,
              miss count, detach latch, model flags, the code path)
  "truth"     EVALUATION ONLY (simulator labels; never shown to a provider or a coding agent): mug centre, visibility
              class, mug pixel counts, error of the output, distance of the true mug and of the estimate to each TCP
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_p1_runner as RN  # noqa: E402
import scale001_p1_scorer as SC  # noqa: E402

FROZEN = json.loads((ROOT / "docs/scale001/p1/frozen_protocol.json").read_text())


def load_provider(path):
    g = {"__name__": "__provider__"}
    exec(compile(Path(path).read_text(), "provider.py", "exec"), g)
    return g["ObjectLocalizer"]()


def obs_of(f, cams, mode, item):
    """The runner's observation dict (scale001_p1_runner.PRELUDE p1_item), built from the same file."""
    ns = {}
    exec(RN.PRELUDE, ns)
    z = np.load(f)
    obs = {"step": int(z["step"]), "frame": "world", "cameras": {},
           "proprio": {k: np.array(z[k]) for k in ("qpos", "gripper", "tcp_left", "tcp_right") if k in z.files}}
    for c in cams:
        d = None if mode == "none" else ns["_perturb"](np, np.array(z["depth_" + c]), mode, RN._seed(item, c))
        obs["cameras"][c] = {"rgb": np.array(z["rgb_" + c]), "depth": d, "K": np.array(z["K_" + c]), "E": np.array(z["E_" + c])}
    return obs


def _small(v):
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v if not (isinstance(v, float) and not math.isfinite(v)) else None
    if isinstance(v, np.ndarray) and v.size <= 7:
        return np.round(v.astype(float), 4).tolist()
    if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], str):          # (arm, offset)
        return [v[0], _small(v[1])]
    if isinstance(v, dict):
        return {k: _small(x) for k, x in v.items() if not isinstance(x, np.ndarray) or x.size <= 7}
    return None


def state_of(p):
    keep = {}
    for k, v in vars(p).items():
        if k in ("other_hist", "dbg"):
            continue
        s = _small(v)
        if s is not None or v is None:
            keep[k] = s
    return keep


def timeline(provider, ep_dir, label_coll, out, cond="rgbd", recorded=None, T=None):
    ep_dir, label_coll = Path(ep_dir), Path(label_coll)
    cams, mode = RN.CONDITIONS[cond]
    coll = ep_dir.parent.name
    if T is None:
        T = SC.truth(label_coll)
        if not T and (label_coll / "labels").exists():          # D1: raw sensor copies pruned -> truth from the staged views
            import scale001_d1_metrics as M
            T = M.truth_of([ep_dir.parent])
    vis_of = lambda t: SC.visibility(t, FROZEN["visibility"]["rho0"], cams)  # noqa: E731
    rec = {}
    if recorded:
        rec = {e["item"]: e for e in map(json.loads, open(recorded))}
    p = load_provider(provider)
    p.reset()
    rows, same, compared = [], 0, 0
    for f in sorted(ep_dir.glob("s*.npz")):
        item = f"{coll}/{ep_dir.name}/{f.stem}"
        obs = obs_of(f, cams, mode, item)
        o = p.localize(obs, {"description": "mug"})
        st = state_of(p)
        pr = obs["proprio"]
        row = {"item": item, "step": obs["step"],
               "runtime": {"gripper": np.round(pr["gripper"], 3).tolist(), "tcp_left": np.round(pr["tcp_left"][:3], 4).tolist(), "tcp_right": np.round(pr["tcp_right"][:3], 4).tolist()},
               "provider": {"status": o.get("status"), "position": None if o.get("position") is None else np.round(np.asarray(o["position"], float), 4).tolist(),
                            "uncertainty_m": o.get("uncertainty_m"), "note": str(o.get("note", ""))[:160], "state": st}}
        t = T.get(item)
        if t is not None:
            tr = {"present": t["present"], "visibility": vis_of(t), "mug_px": t["px"]}
            if t["present"]:
                c = np.asarray(t["centre"])
                tr["centre"] = np.round(c, 4).tolist()
                tr["d_true_tcp"] = {a: round(float(np.linalg.norm(c - np.asarray(row["runtime"]["tcp_" + a]))), 4) for a in ("left", "right")}
                if o.get("position") is not None and o.get("status") in SC.REPORT:
                    e = np.asarray(o["position"], float)
                    tr["err"] = round(float(np.linalg.norm(e - c)), 4)
                    tr["d_est_tcp"] = {a: round(float(np.linalg.norm(e - np.asarray(row["runtime"]["tcp_" + a]))), 4) for a in ("left", "right")}
            row["truth"] = tr
        if item in rec:
            compared += 1
            r = rec[item]
            same += int(r.get("status") == o.get("status") and (r.get("position") is None) == (o.get("position") is None) and
                        (r.get("position") is None or np.allclose(r["position"], o["position"], atol=1e-6)))
        rows.append(row)
    res = {"provider": str(provider), "episode": ep_dir.name, "condition": cond, "replay_matches_recorded": [same, compared], "rows": rows}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"episode": ep_dir.name, "rows": len(rows), "replay_matches_recorded": [same, compared]}))
    return res


STALE_M = 0.05          # declared before the batch analysis: a report with error > 50 mm is a wrong report


def _moved(a, b):
    return None if a is None or b is None else float(np.linalg.norm(np.subtract(a, b)))


def intervals(res, labels_by_step=None):
    """Maximal runs of consecutive keyframes on which the provider REPORTS (localized / partially_localized) with error
    > STALE_M, each with mechanism tags computed from the provider's own state and the evaluation-only truth."""
    rows, out, cur = res["rows"], [], None
    for i, r in enumerate(rows):
        t = r.get("truth", {})
        bad = t.get("err") is not None and t["err"] > STALE_M
        if bad:
            if cur is None:
                cur = {"start": r["step"], "rows": []}
            cur["rows"].append(i)
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    ivs = []
    for iv in out:
        idx = iv["rows"]
        tags = set()
        for k in idx:
            r, t = rows[k], rows[k]["truth"]
            prev = rows[k - 1]["truth"].get("centre") if k else None
            mv = _moved(t.get("centre"), prev)
            st, note = r["provider"]["state"], r["provider"]["note"]
            att = st.get("attach")
            arm = att[0] if isinstance(att, list) and att else None
            if "propagated" in note and "last observed" in note:
                tags.add("propagates_last_position")
            if arm and mv is not None and mv < 0.01 and t.get("d_est_tcp", {}).get(arm, 1) < 0.12:
                tags.add("follows_gripper_while_mug_static")
            if not arm and mv is not None and mv > 0.01:
                tags.add("not_following_moving_mug")
            if "observed" in note and not arm and t.get("d_true_tcp") and min(t["d_true_tcp"].values()) > 0.15 and (mv is None or mv < 0.01):
                tags.add("observed_fit_on_other_object")
            if labels_by_step and r["step"] in labels_by_step and labels_by_step[r["step"]].get("rack_pose") and r["provider"]["position"]:
                if np.linalg.norm(np.subtract(r["provider"]["position"], labels_by_step[r["step"]]["rack_pose"][:3])) < 0.08:
                    tags.add("estimate_at_rack")
            if t.get("tipped"):
                tags.add("mug_tipped")
        errs = [rows[k]["truth"]["err"] for k in idx]
        unc = [rows[k]["provider"]["uncertainty_m"] for k in idx if rows[k]["provider"]["uncertainty_m"] is not None]
        ivs.append({"start": iv["start"], "end": rows[idx[-1]]["step"], "keyframes": len(idx), "max_err": round(max(errs), 3), "median_err": round(float(np.median(errs)), 3),
                    "median_stated_uncertainty": None if not unc else round(float(np.median(unc)), 3), "tags": sorted(tags),
                    "ends": "episode end" if idx[-1] == len(rows) - 1 else rows[idx[-1] + 1]["provider"]["status"]})
    return ivs


def batch(provider, part_views, label_root, out_dir, name):
    """Timelines + intervals for every hanging_mug episode of a staged partition (views/<partition>/<collection>/...)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for coll in sorted(p for p in Path(part_views).iterdir() if p.is_dir()):
        for ep in sorted(p for p in coll.iterdir() if p.is_dir() and p.name.startswith("hanging_mug")):
            res = timeline(provider, ep, Path(label_root) / coll.name, out_dir / f"{name}_{ep.name}.json")
            lab = {json.loads(l)["step"]: json.loads(l) for l in open(Path(label_root) / coll.name / "labels" / f"label_{ep.name}.jsonl")}
            for r in res["rows"]:                                   # orientation (evaluation only)
                L = lab.get(r["step"])
                if L and L.get("mug_pose"):
                    _, ax, _ = SC.mug_geometry(L["mug_pose"], L["mug_model_id"])
                    r.setdefault("truth", {})["tipped"] = bool(abs(ax[2]) < 0.5)
            ivs = intervals(res, lab)
            summary[f"{coll.name}/{ep.name}"] = {"keyframes": len(res["rows"]), "replay_matches_recorded": res["replay_matches_recorded"],
                                                "reports": sum(1 for r in res["rows"] if r.get("truth", {}).get("err") is not None),
                                                "tipped_keyframes": sum(1 for r in res["rows"] if r.get("truth", {}).get("tipped")),
                                                "wrong_report_intervals": ivs}
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "batch" and len(a) == 6:
        batch(*a[1:6])
    elif a and a[0] == "timeline" and len(a) >= 5:
        timeline(a[1], a[2], a[3], a[4], a[5] if len(a) > 5 and not a[5].endswith(".jsonl") else "rgbd",
                 next((x for x in a[5:] if x.endswith(".jsonl")), None))
    else:
        sys.exit(__doc__)
