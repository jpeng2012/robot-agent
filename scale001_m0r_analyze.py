#!/usr/bin/env python3
"""SCALE001-M0-R analysis: per-seed table and OBSERVED facts per episode, from the passive recordings only.

  python scale001_m0r_analyze.py <out_root> <eligibility.jsonl> <out.json>

Observed facts (no cause is inferred here): steps executed; how the episode ended (task success signal, truncation at
the episode limit, or interruption); gripper events per arm from the measured state (crossing 0.5 downward = close,
upward = open); joint-space path length per arm; share of steps in which the measured joints barely moved; the
step of the last substantial motion; chunk-prediction timing; wall time and steps per second. Joint order: left 0-5,
left gripper 6, right 7-12, right gripper 13."""
import json
import math
import os
import sys

TASKS = ("hanging_mug", "handover_block", "turn_switch")
SEEDS = (3000, 3001, 3002, 3003, 3004)
STILL = 1e-3          # rad per step: "barely moved"


def episode(d):
    S = [json.loads(l) for l in open(os.path.join(d, "steps.jsonl"))]
    summ = json.load(open(os.path.join(d, "summary.json"))) if os.path.exists(os.path.join(d, "summary.json")) else None
    st = [s["state"] for s in S if s.get("state")]
    out = {"steps": len(S) - 1, "success_signal": any(bool(s.get("is_success")) for s in S), "closed_by": (summ or {}).get("closed_by", "interrupted (no summary)"), "wall_s": (summ or {}).get("wall_s")}
    ev = {"left": [], "right": []}
    for arm, gi in (("left", 6), ("right", 13)):
        for i in range(1, len(st)):
            a, b = st[i - 1][gi], st[i][gi]
            if a >= 0.5 > b:
                ev[arm].append(("close", i))
            elif a < 0.5 <= b:
                ev[arm].append(("open", i))
    out["gripper_events"] = {k: [f"{e}@{i}" for e, i in v] for k, v in ev.items()}
    path, still, last_motion = {"left": 0.0, "right": 0.0}, 0, 0
    for i in range(1, len(st)):
        dl = math.dist(st[i][0:6], st[i - 1][0:6])
        dr = math.dist(st[i][7:13], st[i - 1][7:13])
        path["left"] += dl
        path["right"] += dr
        if dl + dr < STILL:
            still += 1
        else:
            last_motion = i
    out["joint_path_rad"] = {k: round(v, 2) for k, v in path.items()}
    out["share_steps_still"] = round(still / max(1, len(st) - 1), 3)
    out["last_motion_step"] = last_motion
    ts = [s["t"] for s in S if "t" in s]
    if len(ts) > 10:
        dts = sorted(b - a for a, b in zip(ts, ts[1:]))
        out["step_s_median"] = round(dts[len(dts) // 2], 4)
        out["steps_per_s"] = round((len(ts) - 1) / (ts[-1] - ts[0]), 2)
    out["final_state"] = [round(x, 3) for x in st[-1]] if st else None
    return out


def main(root, elig, out_path):
    E = {(r["task"], r["seed"]): r["class"] for r in map(json.loads, open(elig))}
    rows, chunks = [], []
    for t in TASKS:
        rec = os.path.join(root, f"eval_{t}", "record")
        evs = [json.loads(l) for l in open(os.path.join(rec, "events.jsonl"))] if os.path.exists(os.path.join(rec, "events.jsonl")) else []
        chunks += [{"task": t, "episode": e["episode"], "step": e["step"], "chunk_s": e["chunk_s"]} for e in evs if e["kind"] == "chunk_end"]
        for s in SEEDS:
            ep = next((os.path.join(rec, n) for n in sorted(os.listdir(rec)) if n.endswith(f"_seed{s}")), None) if os.path.isdir(rec) else None
            row = {"task": t, "seed": s, "expert_test_mode": E.get((t, s), "not checked"), "executed": ep is not None}
            if ep:
                row.update(episode(ep))
                row["policy_success"] = row["success_signal"]
                row["outcome"] = "success" if row["success_signal"] else ("failure: episode limit reached" if row["closed_by"] == "truncated" else f"failure: {row['closed_by']}")
            else:
                row["outcome"] = "not executed"
            rows.append(row)

    def agg(sel):
        ex = [r for r in sel if r["executed"]]
        el = [r for r in sel if r["expert_test_mode"] == "eligible"]
        return {"declared": len(sel), "executed": len(ex), "success_of_executed": f"{sum(r.get('policy_success', False) for r in ex)}/{len(ex)}",
                "success_on_expert_eligible": f"{sum(r.get('policy_success', False) for r in el if r['executed'])}/{len(el)} (coverage: {sum(r['executed'] for r in el)} of {len(el)} eligible pairs executed)",
                "declared_set_yield": f"{sum(r.get('policy_success', False) for r in sel)}/{len(sel)}",
                "success_on_expert_ineligible": f"{sum(r.get('policy_success', False) for r in sel if r['expert_test_mode'] != 'eligible' and r['executed'])}/{sum(1 for r in sel if r['expert_test_mode'] != 'eligible' and r['executed'])}",
                "not_executed": [f"{r['task']}/{r['seed']}" for r in sel if not r["executed"]]}
    first = [c["chunk_s"] for c in chunks if c["step"] == 0 and c["episode"] == 0]
    later = sorted(c["chunk_s"] for c in chunks if not (c["step"] == 0 and c["episode"] == 0))
    res = {"rows": rows, "per_task": {t: agg([r for r in rows if r["task"] == t]) for t in TASKS}, "all": agg(rows),
           "chunk_timing_s": {"first_chunk_per_task_with_compilation": first, "later_median": later[len(later) // 2] if later else None, "later_max": later[-1] if later else None, "n_later": len(later)}}
    json.dump(res, open(out_path, "w"), indent=1)
    for r in rows:
        print(r["task"], r["seed"], r["expert_test_mode"], r["outcome"], r.get("steps"), r.get("gripper_events"), r.get("share_steps_still"), r.get("last_motion_step"), r.get("wall_s"), r.get("steps_per_s"))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
