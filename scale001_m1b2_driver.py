#!/usr/bin/env python3
"""SCALE001-M1-B2a driver (derived from scale001_m1b_driver.py, unchanged): the 60 remaining declared development
pairs, deadline-, disk- and memory-aware, balanced order, preserved across sessions.

  python3 scale001_m1b2_driver.py run          executes the declared batches in order, skipping completed ones
  python3 scale001_m1b2_driver.py status       coverage so far

Order (declared): round 1 = seeds 3110-3114, round 2 = seeds 3115-3119; within a round the six tasks in the order of
TASKS. One evaluator process per (round, task) batch of 5 episodes. Before each batch: the GPU-time ledger plus a
startup-and-one-episode allowance (600 s) must stay within 5 h and the disk increase since M0 below 39 GB. Before
EACH EPISODE the runtime recorder's guard checks the GPU-time deadline (remaining budget minus 330 s for the episode),
the disk floor (39 GB increase) and available host memory (4 GiB); a violation stops that batch before the episode's
reset and is recorded (guard_stop.json); the run then stops with partial coverage. Infrastructure rerun policy: a pair with no completed episode record
because of an infrastructure failure (process error, crash, missing record) is rerun ONCE in a fresh process after all
batches, if budget remains; the original attempt is kept and the rerun is labelled. Manipulation outcomes are never
re-run."""
import json
import os
import shutil
import subprocess
import sys
import time

S = "/home/user/workspace/robot_policy/external/scale001"
R = "/home/user/workspace/robot_policy/robot-agent"
OUT = f"{S}/out/m1b2"
MANIFEST = f"{R}/docs/scale001/m1b2a/instructions_b2.json"
TASKS = ("hanging_mug", "handover_block", "turn_switch", "place_empty_cup", "stack_blocks_three", "stamp_seal")
ROUNDS = ((3110, 5), (3115, 5))
BUDGET_S, BATCH_WORST_S, DISK_LIMIT_GB, DISK_BASE_FREE = 5 * 3600, 600, 39.0, 79162994688
EP_WORST_S, MEM_FLOOR_KB = 330, 4 * 1024 * 1024
LEDGER = f"{OUT}/ledger.json"


def ledger():
    return json.load(open(LEDGER)) if os.path.exists(LEDGER) else {"gpu_s_construction": 0.0, "batches": {}, "reruns": {}, "stopped": None}


def save(L):
    json.dump(L, open(LEDGER, "w"), indent=1)


def used_gpu(L):
    return L["gpu_s_construction"] + sum(b["wall_s"] for b in L["batches"].values()) + sum(b["wall_s"] for b in L["reruns"].values())


def disk_gb():
    return (DISK_BASE_FREE - shutil.disk_usage("/").free) / 1e9


def completed(label):
    f = f"{OUT}/{label}/record/episodes.jsonl"
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []


def run_batch(label, task, seed, n, L):
    t0 = time.time()
    guard = {"M1B2_DEADLINE": str(t0 + BUDGET_S - used_gpu(L) - EP_WORST_S), "M1B2_DISK_FLOOR_BYTES": str(DISK_BASE_FREE - DISK_LIMIT_GB * 1e9), "M1B2_MEM_FLOOR_KB": str(MEM_FLOOR_KB), "M1B2_INTEGRITY": "0"}
    p = subprocess.run([f"{S}/run_m1b2.sh", label, task, str(seed), str(n)], env={**os.environ, "MANIFEST": MANIFEST, **guard}, capture_output=True, text=True, timeout=4000)
    return time.time() - t0, p.returncode


def main(mode):
    L = ledger()
    if mode == "status":
        for (seed, n) in ROUNDS:
            for t in TASKS:
                print(t, seed, len(completed(f"b2_{t}_{seed}")), "of", n)
        print("gpu h", round(used_gpu(L) / 3600, 2), "disk GB", round(disk_gb(), 2), "stopped", L["stopped"])
        return
    for (seed, n) in ROUNDS:
        for t in TASKS:
            label = f"b2_{t}_{seed}"
            if label in L["batches"]:
                continue
            if used_gpu(L) + BATCH_WORST_S > BUDGET_S or disk_gb() > DISK_LIMIT_GB:
                L["stopped"] = {"at": label, "gpu_h": round(used_gpu(L) / 3600, 2), "disk_gb": round(disk_gb(), 2), "reason": "budget"}
                save(L)
                print("STOP before", label, L["stopped"], flush=True)
                return
            wall, rc = run_batch(label, t, seed, n, L)
            eps = completed(label)
            gs = f"{OUT}/{label}/record/guard_stop.json"
            L["batches"][label] = {"task": t, "first_seed": seed, "n": n, "wall_s": round(wall, 1), "exit": rc, "completed": len(eps), "successes": sum(e["success_signal_seen"] for e in eps),
                                   "guard_stop": json.load(open(gs)) if os.path.exists(gs) else None}
            save(L)
            print(label, L["batches"][label], "gpu h", round(used_gpu(L) / 3600, 2), "disk", round(disk_gb(), 2), flush=True)
            if L["batches"][label]["guard_stop"]:
                L["stopped"] = {"at": label, "reason": "per-episode guard", **L["batches"][label]["guard_stop"]}
                save(L)
                return
    for label, b in list(L["batches"].items()):                       # infrastructure reruns, once
        done = {e["seed"] for e in completed(label)}
        missing = [s for s in range(b["first_seed"], b["first_seed"] + b["n"]) if s not in done]
        if not missing or f"{label}_rerun" in L["reruns"]:
            continue
        first, k = missing[0], b["first_seed"] + b["n"] - missing[0]
        if used_gpu(L) + BATCH_WORST_S > BUDGET_S:
            L["stopped"] = {"at": f"{label}_rerun", "reason": "budget"}
            save(L)
            return
        wall, rc = run_batch(f"{label}_rerun", b["task"], first, k, L)
        L["reruns"][f"{label}_rerun"] = {"for": label, "seeds": list(range(first, first + k)), "wall_s": round(wall, 1), "exit": rc, "completed": len(completed(f"{label}_rerun"))}
        save(L)
    L["stopped"] = L["stopped"] or {"reason": "all declared batches done"}
    save(L)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("run", "status"):
        sys.exit(__doc__)
    main(sys.argv[1])
