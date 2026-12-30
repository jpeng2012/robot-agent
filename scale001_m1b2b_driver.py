#!/usr/bin/env python3
"""SCALE001-M1-B2b driver: repeated rollouts of the frozen development repeat subset (derived from
scale001_m1b2_driver.py, unchanged). Declared plan: docs/scale001/m1b2b/repeat_manifest.json.

  python3 scale001_m1b2b_driver.py freeze     writes the manifest (pairs, order, policy seeds) - once, before any run
  python3 scale001_m1b2b_driver.py run        executes the declared batches in order, skipping completed ones
  python3 scale001_m1b2b_driver.py status     coverage so far

Subset (fixed in docs/scale001/m1b2a/annotation_procedure.json BEFORE any M1-B2a episode, independent of outcomes):
seeds 3111, 3113, 3116, 3118 for each of the six tasks = 24 pairs. Two extra rollouts per pair = 48 episodes; the
existing M1-B2a rollout is rollout 1 and is not re-run. One evaluator process per task (8 episodes): rollout 2 of
3111, 3113, 3116, 3118, then rollout 3 of the same; tasks in the fixed TASKS order. Policy RNG seed of rollout k of
(task, seed) = int(sha256('scale001-m1b2b|policy|<task>|<seed>|r<k>')[:8], 16); the environment seed is the pair seed.

Budget: 4 GPU-h for M1-B2b including construction (smoke/validation runs). Before each batch the ledger plus a
startup-and-one-episode allowance (600 s) must stay within budget and the disk increase since M0 below 39 GB; the
runtime recorder's per-episode guard (deadline = remaining budget minus 330 s, disk floor, 4 GiB host memory) stops a
batch before an episode's reset. Infrastructure failure (process error or missing episode record) -> the missing
episodes of that batch are rerun ONCE in a fresh process after all batches, if budget remains; the original attempt
is kept. Manipulation outcomes are never re-run."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

S = "/home/user/workspace/robot_policy/external/scale001"
R = "/home/user/workspace/robot_policy/robot-agent"
OUT = f"{S}/out/m1b2b"
MANIFEST = f"{R}/docs/scale001/m1b2a/instructions_b2.json"
PLAN_FILE = f"{R}/docs/scale001/m1b2b/repeat_manifest.json"
TASKS = ("hanging_mug", "handover_block", "turn_switch", "place_empty_cup", "stack_blocks_three", "stamp_seal")
SEEDS = (3111, 3113, 3116, 3118)
BUDGET_S, BATCH_WORST_S, DISK_LIMIT_GB, DISK_BASE_FREE = 4 * 3600, 600, 39.0, 79162994688
EP_WORST_S, MEM_FLOOR_KB = 330, 4 * 1024 * 1024
LEDGER = f"{OUT}/ledger.json"


def policy_seed(task, seed, k):
    return int(hashlib.sha256(f"scale001-m1b2b|policy|{task}|{seed}|r{k}".encode()).hexdigest()[:8], 16)


def freeze():
    if os.path.exists(PLAN_FILE):
        sys.exit("manifest already frozen")
    batches = [{"batch": f"b2b_{t}", "task": t, "episodes": [{"env_seed": s, "rollout": k, "policy_seed": policy_seed(t, s, k)} for k in (2, 3) for s in SEEDS]} for t in TASKS]
    os.makedirs(os.path.dirname(PLAN_FILE), exist_ok=True)
    json.dump({"experiment": "SCALE001-M1-B2b", "status": f"FROZEN {time.strftime('%Y-%m-%d %H:%M:%S')} before the first declared repeat episode",
               "pairs": [f"{t}|{s}" for t in TASKS for s in SEEDS], "n_pairs": 24, "extra_rollouts_per_pair": 2, "declared_episodes": 48,
               "selection_rule": "repeat subset fixed in docs/scale001/m1b2a/annotation_procedure.json before any M1-B2a episode: seeds 3111, 3113, 3116, 3118 for each task; not selected by outcome, failure category, difficulty or instability",
               "rollout_1": "the existing M1-B2a rollout (docs/scale001/m1b2a), not re-run; it keeps its own process context (episode position in a 5-episode batch, torch RNG continuing from set_seed(first seed of the batch))",
               "order_rule": "one evaluator process per task in the fixed task order; within a process rollout 2 of 3111, 3113, 3116, 3118, then rollout 3 of the same",
               "policy_seed_rule": "int(sha256('scale001-m1b2b|policy|<task>|<seed>|r<k>')[:8], 16); applied with torch.manual_seed right after each reset (CPU and all CUDA generators)",
               "env_seed_rule": "the pair seed, sent at every reset by the B2b runtime recorder (replacing lerobot-eval's start_seed + episode index)",
               "instructions": {"manifest": "docs/scale001/m1b2a/instructions_b2.json (frozen M1-B2a manifest, unchanged)"},
               "policy_and_interface": "unchanged from M1-B2a (checkpoint amendment-2 config; LeRobot v0.7.0 lerobot-eval; RoboTwin 0aeea2d; OptiX; 240x320; 14-D joint I/O; chunks of 50; 1,200 steps)",
               "recorder": {"runtime": "scale001_eval_recorder_b2b.py (= B2a recorder + seed plan; M1B2_INTEGRITY=0 in declared runs)",
                            "privileged": "scale001_priv_recorder_b2b.py (= B2a recorder + contact identity fix + per-episode file index), mounted by run_m1b2b.sh"},
               "batches": batches,
               "resource_limits": {"declared_episodes_max": 48, "gpu_hours_max_incl_construction": 4, "disk_increase_since_M0_max_GB": 39, "host_mem_available_min_GiB": 4},
               "infrastructure_rerun": "missing episodes of a failed batch rerun once in a fresh process after all batches; manipulation outcomes never re-run",
               "analysis": "task-seed pair is the statistical unit; the 76/120 baseline is unchanged; repeats reported separately and never substitute baseline outcomes",
               "files_sha256": {f: hashlib.sha256(open(f"{R}/{f}", "rb").read()).hexdigest() for f in ("scale001_eval_recorder_b2b.py", "scale001_priv_recorder_b2b.py", "scale001_serve_m1b2.py", "scale001_m1b2b_driver.py", "docs/scale001/m1b2a/instructions_b2.json")}
               | {"run_m1b2b.sh": hashlib.sha256(open(f"{S}/run_m1b2b.sh", "rb").read()).hexdigest()}}, open(PLAN_FILE, "w"), indent=1)
    print("frozen", PLAN_FILE)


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
    eps = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
    return [e for e in eps if e["closed_by"] in ("terminated", "truncated")]      # an episode cut by a crash is not complete


def run_batch(label, task, plan, L):
    t0 = time.time()
    guard = {"M1B2_DEADLINE": str(t0 + BUDGET_S - used_gpu(L) - EP_WORST_S), "M1B2_DISK_FLOOR_BYTES": str(DISK_BASE_FREE - DISK_LIMIT_GB * 1e9), "M1B2_MEM_FLOOR_KB": str(MEM_FLOOR_KB),
             "M1B2_INTEGRITY": "0", "M1B2B_PLAN": json.dumps(plan)}
    p = subprocess.run([f"{S}/run_m1b2b.sh", label, task, str(plan[0]["env_seed"]), str(len(plan))], env={**os.environ, "MANIFEST": MANIFEST, **guard}, capture_output=True, text=True, timeout=4000)
    return time.time() - t0, p.returncode


def main(mode):
    if mode == "freeze":
        return freeze()
    P = json.load(open(PLAN_FILE))
    L = ledger()
    if mode == "status":
        for b in P["batches"]:
            print(b["batch"], len(completed(b["batch"])), "of", len(b["episodes"]))
        print("gpu h", round(used_gpu(L) / 3600, 2), "disk GB", round(disk_gb(), 2), "stopped", L["stopped"])
        return
    for b in P["batches"]:
        label = b["batch"]
        if label in L["batches"]:
            continue
        if used_gpu(L) + BATCH_WORST_S > BUDGET_S or disk_gb() > DISK_LIMIT_GB:
            L["stopped"] = {"at": label, "gpu_h": round(used_gpu(L) / 3600, 2), "disk_gb": round(disk_gb(), 2), "reason": "budget"}
            save(L)
            print("STOP before", label, L["stopped"], flush=True)
            return
        wall, rc = run_batch(label, b["task"], b["episodes"], L)
        eps = completed(label)
        gs = f"{OUT}/{label}/record/guard_stop.json"
        L["batches"][label] = {"task": b["task"], "n": len(b["episodes"]), "wall_s": round(wall, 1), "exit": rc, "completed": len(eps), "successes": sum(e["success_signal_seen"] for e in eps),
                               "guard_stop": json.load(open(gs)) if os.path.exists(gs) else None}
        save(L)
        print(label, L["batches"][label], "gpu h", round(used_gpu(L) / 3600, 2), "disk", round(disk_gb(), 2), flush=True)
        if L["batches"][label]["guard_stop"]:
            L["stopped"] = {"at": label, "reason": "per-episode guard", **L["batches"][label]["guard_stop"]}
            save(L)
            return
    for b in P["batches"]:                                              # infrastructure reruns, once
        label = b["batch"]
        n_done = len(completed(label))
        if n_done >= len(b["episodes"]) or f"{label}_rerun" in L["reruns"]:
            continue
        rest = b["episodes"][n_done:]
        if used_gpu(L) + BATCH_WORST_S > BUDGET_S:
            L["stopped"] = {"at": f"{label}_rerun", "reason": "budget"}
            save(L)
            return
        wall, rc = run_batch(f"{label}_rerun", b["task"], rest, L)
        L["reruns"][f"{label}_rerun"] = {"for": label, "episodes": rest, "wall_s": round(wall, 1), "exit": rc, "completed": len(completed(f"{label}_rerun"))}
        save(L)
    L["stopped"] = L["stopped"] or {"reason": "all declared batches done"}
    save(L)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("freeze", "run", "status"):
        sys.exit(__doc__)
    main(sys.argv[1])
