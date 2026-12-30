#!/usr/bin/env python3
"""SCALE001-M1-B1 analysis (descriptive; no detector, no thresholds tuned). Runs with the policy-venv python.

  <python> scale001_m1b_analyze.py <out_root> <instructions.json> <eligibility.json|none> <out.json>

Per episode, from the passive recordings only (runtime-allowed inputs: executed actions, joint and gripper state,
predicted chunks, reduced head-camera frames; the evaluator's success signal is used ONLY as the outcome label):
  outcome, steps, wall time, predictions;
  gripper transitions per arm (measured state crossing 0.5);
  joint speed per step (rad per step, arms only), and its share of 'near-still' steps (< 1e-3 rad, a descriptive cut, fixed, not tuned);
  steps since the last substantial joint motion at the end of the episode (> 0.02 rad over 10 steps; fixed descriptive cut);
  consecutive predicted-chunk difference (mean absolute difference between chunk k and chunk k-1, normalized action space);
  head-camera change (mean absolute difference between consecutive sampled frames, 8-bit units);
  each signal summarized over the whole episode and over its last 400 steps."""
import glob
import json
import math
import os
import sys

import numpy as np
from PIL import Image

TASKS = ("hanging_mug", "handover_block", "turn_switch", "place_empty_cup", "stack_blocks_three", "stamp_seal")
SEEDS = range(3100, 3110)


def episode_dir(root, task, seed):
    c = sorted(glob.glob(f"{root}/b1_{task}_*/record/ep*_seed{seed}")) + sorted(glob.glob(f"{root}/b1_{task}_*_rerun/record/ep*_seed{seed}"))
    done = [d for d in c if os.path.exists(os.path.join(d, "summary.json"))]
    return (done or c or [None])[0], len(c)


def signals(d):
    S = [json.loads(l) for l in open(os.path.join(d, "steps.jsonl"))]
    st = np.array([s["state"] for s in S], dtype=float)
    arms = np.concatenate([st[:, 0:6], st[:, 7:13]], axis=1)
    sp = np.linalg.norm(np.diff(arms, axis=0), axis=1)
    out = {"steps": len(S) - 1}
    ev = {"left": [], "right": []}
    for arm, gi in (("left", 6), ("right", 13)):
        g = st[:, gi]
        for i in range(1, len(g)):
            if g[i - 1] >= 0.5 > g[i]:
                ev[arm].append(("close", i))
            elif g[i - 1] < 0.5 <= g[i]:
                ev[arm].append(("open", i))
    out["gripper_events"] = {k: [f"{e}@{i}" for e, i in v] for k, v in ev.items()}
    out["gripper_transitions"] = sum(len(v) for v in ev.values())
    win = np.array([np.linalg.norm(arms[i] - arms[max(0, i - 10)]) for i in range(len(arms))])
    moving = np.flatnonzero(win > 0.02)
    out["steps_since_substantial_motion_at_end"] = int(len(arms) - 1 - moving[-1]) if len(moving) else len(arms) - 1
    tail = slice(max(0, len(sp) - 400), len(sp))
    out["joint_speed"] = {"median": round(float(np.median(sp)), 5), "last400_median": round(float(np.median(sp[tail])), 5), "share_near_still": round(float(np.mean(sp < 1e-3)), 3), "last400_share_near_still": round(float(np.mean(sp[tail] < 1e-3)), 3)}
    cp = os.path.join(d, "predicted_chunks.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        ch, ps = z["chunks"], z["prediction_step"]
        dif = [float(np.mean(np.abs(ch[k] - ch[k - 1]))) for k in range(1, len(ch))]
        late = [x for x, s in zip(dif, ps[1:]) if s >= max(0, len(S) - 1 - 400)]
        out["chunk_change"] = {"n": len(ch), "median": round(float(np.median(dif)), 4) if dif else None, "last400_median": round(float(np.median(late)), 4) if late else None}
    fr = sorted(glob.glob(os.path.join(d, "frames", "s*_head_camera.jpg")))
    fr = [f for f in fr if "initial" not in f and "last" not in f]
    if len(fr) > 2:
        im = [np.asarray(Image.open(f).convert("L"), dtype=float) for f in fr]
        fd = [float(np.mean(np.abs(im[k] - im[k - 1]))) for k in range(1, len(im))]
        n_tail = min(len(fd), 40)
        out["head_frame_change"] = {"median": round(float(np.median(fd)), 2), "last400_median": round(float(np.median(fd[-n_tail:])), 2)}
    return out


def main(root, instr, elig, out_path):
    I = json.load(open(instr))["pairs"]
    E = json.load(open(elig))["pairs"] if elig != "none" and os.path.exists(elig) else {}
    rows = []
    for s in SEEDS:
        for t in TASKS:
            d, attempts = episode_dir(root, t, s)
            r = {"task": t, "seed": s, "instruction": I[f"{t}|{s}"]["instruction"], "expert": (E.get(f"{t}|{s}") or {}).get("class", "not computed"), "attempts": attempts}
            if d and os.path.exists(os.path.join(d, "summary.json")):
                sm = json.load(open(os.path.join(d, "summary.json")))
                r.update(executed=True, infrastructure="ok" if sm["closed_by"] in ("terminated", "truncated") else sm["closed_by"], success=sm["success_signal_seen"], wall_s=sm["wall_s"], predictions=sm.get("predictions"),
                         instruction_served=sm.get("instruction"), instruction_matches=sm.get("instruction") == r["instruction"], **signals(d))
                r["time_to_outcome_steps"] = r["steps"]
            else:
                r.update(executed=False, infrastructure="not executed" if not d else "incomplete record", success=False)
            rows.append(r)

    def agg(sel):
        ex = [r for r in sel if r["executed"]]
        return {"declared": len(sel), "executed": len(ex), "successes": sum(r["success"] for r in sel), "successes_of_executed": f"{sum(r['success'] for r in ex)}/{len(ex)}", "declared_set_rate": round(sum(r["success"] for r in sel) / len(sel), 3) if sel else None}
    res = {"rows": rows, "per_task": {t: agg([r for r in rows if r["task"] == t]) for t in TASKS}, "all": agg(rows)}
    if E:
        res["eligibility_crosstab"] = {t: {c: {"pairs": sum(1 for r in rows if r["task"] == t and r["expert"] == c), "successes": sum(r["success"] for r in rows if r["task"] == t and r["expert"] == c)} for c in sorted({r["expert"] for r in rows})} for t in TASKS}
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
