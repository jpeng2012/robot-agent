#!/usr/bin/env python3
"""SCALE001-M1-B2a analysis (descriptive; no detector, no tuned threshold). Runs with the policy-venv python.

  <python> scale001_m1b2_analyze.py outcomes <out.json> [<eligibility_b2.json>]
  <python> scale001_m1b2_analyze.py labels   <labels_dir>
  <python> scale001_m1b2_analyze.py temporal <labels_dir> <out.json>

outcomes  M1-B1 (from docs/scale001/m1b1/analysis_b1.json), M1-B2a (from the M1-B2a records), and both combined:
          per-task and aggregate successes with Wilson 95% intervals, expert-eligibility cross-tabs, episode length and
          time-to-success distributions. Richer M1-B2a metrics are not computed for M1-B1.
labels    runs the frozen labeller (scale001_m1b2_labels.py) on every M1-B2a episode (retrospective, evaluation-only).
temporal  event-aligned runtime observability. Anchor = a RUNTIME event (a commanded-gripper transition to open, i.e. a
          commanded release, at step t). For each anchor, the retrospective label (evaluation-only) says whether the
          relevant subgoal held SUSTAIN steps after the release; runtime-accessible measurements use only observations
          up to t + d (d = 0, 5, 10): commanded joint speed over [t-50, t), mean predicted-chunk change of the last two
          predictions before t, and native head-camera change between t and t+d (frames at t, t+5, t+10). Anchors from
          successful and unsuccessful episodes are pooled; no episode length, remaining time or outcome is used as a
          runtime input."""
import glob
import json
import math
import os
import sys

import numpy as np

R = os.path.dirname(os.path.abspath(__file__))
S = "/home/user/workspace/robot_policy/external/scale001"
B2 = f"{S}/out/m1b2"
TASKS = ("hanging_mug", "handover_block", "turn_switch", "place_empty_cup", "stack_blocks_three", "stamp_seal")


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def b2_episodes():
    rows = []
    for t in TASKS:
        for s in range(3110, 3120):
            c = sorted(glob.glob(f"{B2}/b2_{t}_*/record/ep*_seed{s}"))
            done = [d for d in c if os.path.exists(f"{d}/summary.json")]
            d = (done or c or [None])[0]
            r = {"group": "M1-B2a", "task": t, "seed": s, "attempts": len(c), "dir": d}
            if d and os.path.exists(f"{d}/summary.json"):
                sm = json.load(open(f"{d}/summary.json"))
                r.update(executed=True, infrastructure="ok" if sm["closed_by"] in ("terminated", "truncated") else sm["closed_by"], success=sm["success_signal_seen"], steps=sm["steps"],
                         wall_s=sm["wall_s"], predictions=sm["predictions"], instruction=sm["instruction"], closed_by=sm["closed_by"])
                pv = glob.glob(f"{os.path.dirname(os.path.dirname(d))}/privileged/priv_{t}_seed{s}.jsonl")
                r["privileged"] = pv[0] if pv else None
            else:
                r.update(executed=False, infrastructure="not executed" if not d else "incomplete record", success=False)
            rows.append(r)
    return rows


def b1_rows():
    A = json.load(open(f"{R}/docs/scale001/m1b1/analysis_b1.json"))["rows"]
    return [{"group": "M1-B1", "task": r["task"], "seed": r["seed"], "executed": r["executed"], "success": r["success"], "steps": r.get("steps"), "wall_s": r.get("wall_s"),
             "predictions": r.get("predictions"), "expert": r.get("expert"), "infrastructure": r.get("infrastructure")} for r in A]


def dist(v):
    if not v:
        return None
    v = np.asarray(v, dtype=float)
    return {"n": len(v), "min": float(v.min()), "q25": float(np.percentile(v, 25)), "median": float(np.median(v)), "q75": float(np.percentile(v, 75)), "max": float(v.max())}


def outcomes(out, elig=None):
    E = json.load(open(elig))["pairs"] if elig and os.path.exists(elig) else {}
    b2 = b2_episodes()
    I = json.load(open(f"{R}/docs/scale001/m1b2a/instructions_b2.json"))["pairs"]
    for r in b2:
        r["expert"] = (E.get(f"{r['task']}|{r['seed']}") or {}).get("class", "not computed")
        r["instruction_matches"] = r.get("instruction") == I[f"{r['task']}|{r['seed']}"]["instruction"] if r["executed"] else None
    b1 = b1_rows()

    def agg(sel):
        ex = [r for r in sel if r["executed"]]
        k = sum(r["success"] for r in sel)
        return {"declared": len(sel), "executed": len(ex), "successes": k, "rate_declared": round(k / len(sel), 3) if sel else None, "wilson95": wilson(k, len(sel)),
                "steps_successes": dist([r["steps"] for r in ex if r["success"]]), "steps_all": dist([r["steps"] for r in ex]),
                "wall_s_successes": dist([r["wall_s"] for r in ex if r["success"]]), "truncated": sum(1 for r in ex if not r["success"] and r.get("steps") == 1200)}

    res = {}
    for name, sel in (("M1-B1", b1), ("M1-B2a", b2), ("combined_120", b1 + b2)):
        res[name] = {"per_task": {t: agg([r for r in sel if r["task"] == t]) for t in TASKS}, "all": agg(sel)}
        cls = sorted({r["expert"] for r in sel})
        res[name]["eligibility_crosstab"] = {t: {c: {"pairs": sum(1 for r in sel if r["task"] == t and r["expert"] == c), "successes": sum(r["success"] for r in sel if r["task"] == t and r["expert"] == c)} for c in cls} for t in TASKS}
        res[name]["eligibility_all"] = {c: {"pairs": sum(1 for r in sel if r["expert"] == c), "successes": sum(r["success"] for r in sel if r["expert"] == c)} for c in cls}
    res["rows_b2"] = [{k: v for k, v in r.items() if k not in ("dir",)} for r in b2]
    json.dump(res, open(out, "w"), indent=1)
    for name in ("M1-B1", "M1-B2a", "combined_120"):
        print(name, {t: f"{v['successes']}/{v['declared']}" for t, v in res[name]["per_task"].items()}, "all", res[name]["all"]["successes"], "/", res[name]["all"]["declared"], res[name]["all"]["wilson95"])


def labels(d):
    sys.path.insert(0, R)
    import scale001_m1b2_labels as LB
    os.makedirs(d, exist_ok=True)
    for r in b2_episodes():
        if r["executed"] and r.get("privileged"):
            json.dump(LB.label(r["privileged"], f"{r['dir']}/steps.jsonl"), open(f"{d}/{r['task']}_{r['seed']}.json", "w"), indent=1)
    print("labelled", len(glob.glob(f"{d}/*.json")))


def temporal(d, out):
    from PIL import Image
    REL = {"hanging_mug": ("right", "engaged"), "handover_block": ("right", "on_target"), "place_empty_cup": (None, "on_coaster"), "stamp_seal": (None, "aligned"),
           "stack_blocks_three": (None, None), "turn_switch": (None, None)}
    rows = []
    for r in b2_episodes():
        if not r["executed"]:
            continue
        lab = json.load(open(f"{d}/{r['task']}_{r['seed']}.json"))
        S_ = [json.loads(l) for l in open(f"{r['dir']}/steps.jsonl")]
        st = np.array([s["state"] for s in S_], dtype=float)
        arms = np.concatenate([st[:, 0:6], st[:, 7:13]], axis=1)
        sp = np.r_[0, np.linalg.norm(np.diff(arms, axis=0), axis=1)]
        z = np.load(f"{r['dir']}/predicted_chunks.npz")
        ch, ps = z["chunks"], z["prediction_step"]
        sm = json.load(open(f"{r['dir']}/summary.json"))
        # retrospective relation timeline (evaluation-only) for the anchor label
        P = [json.loads(l) for l in open(r["privileged"])]
        H, recs = P[0], [x for x in P[1:] if "step" in x]
        sys.path.insert(0, R)
        import scale001_m1b2_labels as LB
        rel = [LB.relations(r["task"], x, H) for x in recs]
        for ev in sm["grip_events"]:
            if ev["to"] != "open":
                continue
            t = ev["step"]
            arm_req, rname = REL[r["task"]]
            if arm_req and ev["arm"] != arm_req:
                continue
            row = {"task": r["task"], "seed": r["seed"], "episode_success": r["success"], "anchor_step": t, "arm": ev["arm"]}
            if r["task"] == "stack_blocks_three":
                a = [x.get("b2_on_b1", False) for x in rel]
                b = [x.get("b3_on_b2", False) for x in rel]
                k = min(len(rel) - 1, t + 5)
                row["label_after_release"] = "b3_on_b2" if b[k] else ("b2_on_b1" if a[k] else "neither")
            elif rname:
                k = min(len(rel) - 1, t + 5)
                row["label_after_release"] = bool(rel[k].get(rname, False))
            else:
                continue
            row["label_is_retrospective_evaluation_only"] = True
            row["cmd_joint_speed_mean_prev50"] = round(float(sp[max(1, t - 50):t].mean()), 5) if t > 1 else None
            prev = [k for k, s in enumerate(ps) if s < t][-2:]
            row["chunk_change_last_two_before"] = round(float(np.mean(np.abs(ch[prev[1]] - ch[prev[0]]))), 4) if len(prev) == 2 else None
            fd = {}
            f0 = f"{r['dir']}/frames_native/s{t:04d}_grip_head_camera.jpg"
            for dd in (5, 10):
                f1 = f"{r['dir']}/frames_native/s{t + dd:04d}_grip_head_camera.jpg"
                if os.path.exists(f0) and os.path.exists(f1):
                    a0 = np.asarray(Image.open(f0).convert("L"), dtype=float)
                    a1 = np.asarray(Image.open(f1).convert("L"), dtype=float)
                    fd[f"head_change_t_to_t+{dd}"] = round(float(np.mean(np.abs(a1 - a0))), 2)
            row.update(fd)
            rows.append(row)
    summ = {}
    for t in TASKS:
        sel = [x for x in rows if x["task"] == t]
        if not sel:
            continue
        groups = sorted({str(x["label_after_release"]) for x in sel})
        summ[t] = {g: {k: dist([x[k] for x in sel if str(x["label_after_release"]) == g and x.get(k) is not None]) for k in ("cmd_joint_speed_mean_prev50", "chunk_change_last_two_before", "head_change_t_to_t+5", "head_change_t_to_t+10")} | {"anchors": sum(1 for x in sel if str(x["label_after_release"]) == g), "from_successful_episodes": sum(1 for x in sel if str(x["label_after_release"]) == g and x["episode_success"])} for g in groups}
    json.dump({"note": "descriptive; anchors are runtime commanded releases; labels retrospective and evaluation-only; no thresholds", "rows": rows, "summary": summ}, open(out, "w"), indent=1)
    print(json.dumps(summ, indent=1)[:4000])


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "outcomes" and len(a) in (2, 3):
        outcomes(*a[1:])
    elif a and a[0] == "labels" and len(a) == 2:
        labels(a[1])
    elif a and a[0] == "temporal" and len(a) == 3:
        temporal(*a[1:])
    else:
        sys.exit(__doc__)
