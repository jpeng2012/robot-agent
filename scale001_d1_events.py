#!/usr/bin/env python3
"""SCALE001-M3-P1-D1 EVENT LABELLING AND COVERAGE (evaluation-only; policy-venv; CPU). Rules declared in
docs/scale001/p1d1/frozen_d1.json ("event_rules") before they were applied to any new D1 data.

  python scale001_d1_events.py coverage <out.json> <coll_dir>:<views_part_coll_dir> [...]

Inputs per episode: the staged provider inputs (proprioception only: measured gripper opening, TCP positions) and the
evaluation-only labels (mug pose, model id, per-camera mug pixels). Output: per episode an event list
[{"type", "step", "arm", ...}] and per-keyframe phase/visibility, plus counts per category as EVENTS, EPISODES and
SCENES (adjacent keyframes of one event are one event). No provider is involved.

Event types (keyframe resolution; a = arm):
  grasp_success     a's gripper closes (measured opening crosses below CLOSE) and within the closure the mug is lifted
                    > LIFT above its resting height while within ATTACH_M of TCP a
  grasp_empty       a closes and the mug neither lifts nor is within ATTACH_M of TCP a during the closure (includes
                    closures on air after an earlier release)
  grasp_contact     a closes within ATTACH_M of the mug but the mug is not lifted (nudged / failed attachment)
  transport         >= 2 consecutive keyframes of a closure in which the mug moves > MOVE_M and stays within ATTACH_M of a
  slip              during a successful closure the mug-TCP distance grows by > SLIP_M while still closed
  release_table     a opens (crosses above OPEN) while the mug is attached; 2 keyframes later the mug rests on the table
  release_elevated  as above but the mug stays > LIFT above its resting height (e.g. on the rack, caught)
  drop              the mug falls > DROP_M between keyframes while no gripper is attached
  tip               the mug axis goes from upright (|axis_z| >= 0.5) to lying (< 0.5)
  displaced_after_release  after a release and 2 settle keyframes, the mug moves > DISPLACE_M with no attached gripper
  gripper_away      after a release, the releasing TCP moves > AWAY_M from the mug within 3 keyframes
  reappear          visibility (frozen P1 classes, all cameras) goes visible -> partial/unobservable -> visible
  off_table         the mug centre drops below the table surface - 0.05 m
  long_post_release a run of >= 10 keyframes after a release with the mug static and visible
Gripper opening (measured, 0 closed .. 1 open) on closures is reported per event (holding vs empty)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import scale001_p1_scorer as SC  # noqa: E402

FROZEN = json.loads((ROOT / "docs/scale001/p1/frozen_protocol.json").read_text())
CLOSE, OPEN, ATTACH_M, LIFT, MOVE_M, SLIP_M, DROP_M, DISPLACE_M, AWAY_M, TABLE_Z = 0.8, 0.8, 0.12, 0.02, 0.01, 0.03, 0.03, 0.02, 0.10, 0.7406
ARMS = ("left", "right")


def load_episode(view_ep, label_file):
    lab = {json.loads(l)["step"]: json.loads(l) for l in open(label_file)}
    rows = []
    for f in sorted(Path(view_ep).glob("s*.npz")):
        z = np.load(f)
        s = int(z["step"])
        L = lab.get(s)
        if L is None or "gripper" not in z.files:
            continue
        r = {"step": s, "g": np.asarray(z["gripper"], float), "tcp": {"left": np.asarray(z["tcp_left"][:3], float), "right": np.asarray(z["tcp_right"][:3], float)},
             "present": bool(L.get("mug_present", True))}
        if r["present"]:
            c, ax, _ = SC.mug_geometry(L["mug_pose"], L["mug_model_id"])
            r.update(c=c, upright=bool(abs(ax[2]) >= 0.5))
        rows.append(r)
    return rows


def visibility_of(coll_dir, tag, views=None):
    """Frozen P1 visibility per step. For a D1 collection whose raw sensor copies were pruned (sensor_pruned.json),
    SC.truth finds no raw K/E files and would return nothing; the staged-view equivalent (scale001_d1_metrics.truth_of)
    is used instead."""
    if views is not None and (Path(coll_dir) / "sensor_pruned.json").exists():
        import scale001_d1_metrics as M
        T = {k: v for k, v in M.truth_of([Path(views)]).items() if k.split("/")[1] == tag}
    else:
        T = {k: v for k, v in SC.truth(coll_dir).items() if k.split("/")[1] == tag}
    return {int(k.split("/s")[-1]): SC.visibility(t, FROZEN["visibility"]["rho0"]) for k, t in T.items()}


def events(rows, vis):
    if not rows or not rows[0]["present"]:
        return [], {}
    rest = rows[0]["c"][2]
    ev, attached, last_release = [], {a: False for a in ARMS}, None
    closed = {a: rows[0]["g"][i] < CLOSE for i, a in enumerate(ARMS)}
    clos = {a: None for a in ARMS}
    phase = {}
    for k, r in enumerate(rows):
        prev = rows[k - 1] if k else None
        mv = float(np.linalg.norm(r["c"] - prev["c"])) if prev else 0.0
        for i, a in enumerate(ARMS):
            g, d = r["g"][i], float(np.linalg.norm(r["c"] - r["tcp"][a]))
            if not closed[a] and g < CLOSE:
                closed[a] = True
                clos[a] = {"start": r["step"], "lifted": False, "near": d < ATTACH_M, "d0": d, "moving": 0, "maxrun": 0, "g": []}
            if closed[a] and clos[a] is not None:
                c = clos[a]
                c["g"].append(round(float(g), 3))
                if d < ATTACH_M:
                    c["near"] = True
                    if r["c"][2] > rest + LIFT:
                        c["lifted"] = True
                        attached[a] = True
                    if attached[a] and mv > MOVE_M:
                        c["moving"] += 1
                        c["maxrun"] = max(c["maxrun"], c["moving"])
                    else:
                        c["moving"] = 0
                if attached[a] and d > c["d0"] + SLIP_M and d > ATTACH_M and not c.get("slip"):
                    c["slip"] = True
                    ev.append({"type": "slip", "step": r["step"], "arm": a})
            if closed[a] and g > OPEN:
                closed[a] = False
                c = clos[a] or {}
                typ = "grasp_success" if c.get("lifted") else ("grasp_contact" if c.get("near") else "grasp_empty")
                ev.append({"type": typ, "step": c.get("start", r["step"]), "arm": a, "closed_opening": c.get("g", [])[1:-1] or c.get("g", [])})
                if c.get("maxrun", 0) >= 2:
                    ev.append({"type": "transport", "step": c["start"], "arm": a})
                if attached[a]:
                    nxt = rows[min(k + 2, len(rows) - 1)]
                    ev.append({"type": "release_table" if nxt["c"][2] < rest + LIFT else "release_elevated", "step": r["step"], "arm": a})
                    last_release = {"k": k, "arm": a}
                attached[a] = False
                clos[a] = None
        if prev is not None:
            if not any(attached.values()) and prev["c"][2] - r["c"][2] > DROP_M:
                ev.append({"type": "drop", "step": r["step"]})
            if prev["upright"] and not r["upright"]:
                ev.append({"type": "tip", "step": r["step"]})
            if r["c"][2] < TABLE_Z - 0.05 and prev["c"][2] >= TABLE_Z - 0.05:
                ev.append({"type": "off_table", "step": r["step"]})
        if last_release is not None:
            j = k - last_release["k"]
            if 1 <= j <= 3 and float(np.linalg.norm(r["c"] - r["tcp"][last_release["arm"]])) > AWAY_M and not last_release.get("away"):
                last_release["away"] = True
                ev.append({"type": "gripper_away", "step": r["step"], "arm": last_release["arm"]})
            if j > 2 and not any(attached.values()) and mv > DISPLACE_M and not last_release.get("disp"):
                last_release["disp"] = True
                ev.append({"type": "displaced_after_release", "step": r["step"]})
        phase[r["step"]] = "attached" if any(attached.values()) else ("post_release" if last_release is not None else "before_first_grasp")
    for i, a in enumerate(ARMS):                          # closures still active at the episode end
        c = clos[a]
        if closed[a] and c is not None:
            typ = "grasp_success" if c.get("lifted") else ("grasp_contact" if c.get("near") else "grasp_empty")
            ev.append({"type": typ, "step": c["start"], "arm": a, "closed_opening": c.get("g", [])[1:] or c.get("g", []), "open_at_end": True})
            if c.get("maxrun", 0) >= 2:
                ev.append({"type": "transport", "step": c["start"], "arm": a})
    # reappearance and long post-release static visible runs
    seq = [(r["step"], vis.get(r["step"])) for r in rows]
    seen_vis, hidden = False, False
    for s, v in seq:
        if v == "visible":
            if seen_vis and hidden:
                ev.append({"type": "reappear", "step": s})
            seen_vis, hidden = True, False
        elif v in ("partial", "unobservable") and seen_vis:
            hidden = True
    run = 0
    for k, r in enumerate(rows):
        mv = float(np.linalg.norm(r["c"] - rows[k - 1]["c"])) if k else 0.0
        if phase[r["step"]] == "post_release" and vis.get(r["step"]) == "visible" and mv < MOVE_M:
            run += 1
            if run == 10:
                ev.append({"type": "long_post_release", "step": r["step"]})
        else:
            run = 0
    return sorted(ev, key=lambda e: e["step"]), phase


TYPES = ("grasp_success", "grasp_empty", "grasp_contact", "transport", "slip", "release_table", "release_elevated", "drop", "tip",
         "displaced_after_release", "gripper_away", "reappear", "off_table", "long_post_release")


def coverage(out, specs):
    res = {"episodes": {}, "counts": {}}
    for spec in specs:
        coll_dir, views = (Path(x) for x in spec.split(":"))
        for ep in sorted(p for p in views.iterdir() if p.is_dir() and p.name.startswith("hanging_mug")):
            rows = load_episode(ep, coll_dir / "labels" / f"label_{ep.name}.jsonl")
            ev, phase = events(rows, visibility_of(coll_dir, ep.name, views))
            scene = ep.name.split("_ep")[0]
            res["episodes"][f"{views.name}/{ep.name}"] = {"scene": scene, "keyframes": len(rows), "events": ev,
                                                          "phase_keyframes": {p: list(phase.values()).count(p) for p in set(phase.values())}}
    for t in TYPES:
        eps = [k for k, v in res["episodes"].items() if any(e["type"] == t for e in v["events"])]
        res["counts"][t] = {"events": sum(1 for v in res["episodes"].values() for e in v["events"] if e["type"] == t), "episodes": len(eps),
                            "scenes": len({res["episodes"][k]["scene"] for k in eps})}
    res["totals"] = {"episodes": len(res["episodes"]), "scenes": len({v["scene"] for v in res["episodes"].values()}),
                     "keyframes": sum(v["keyframes"] for v in res["episodes"].values())}
    op = {"holding": [], "empty_or_contact": []}
    for v in res["episodes"].values():
        for e in v["events"]:
            if e.get("closed_opening"):
                op["holding" if e["type"] == "grasp_success" else "empty_or_contact"].append(float(np.median(e["closed_opening"])))
    res["closed_opening_median"] = {k: {"n": len(x), "min": round(min(x), 3) if x else None, "max": round(max(x), 3) if x else None} for k, x in op.items()}
    Path(out).write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(json.dumps({"totals": res["totals"], "counts": res["counts"], "closed_opening": res["closed_opening_median"]}))
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "coverage" and len(a) >= 3:
        coverage(a[1], a[2:])
    else:
        sys.exit(__doc__)
