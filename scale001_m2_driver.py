#!/usr/bin/env python3
"""SCALE001-M2 recovery comparison driver (hanging_mug, development scenes only).

  python3 scale001_m2_driver.py freeze     writes docs/scale001/m2/m2_manifest.json and the instruction manifest (once)
  python3 scale001_m2_driver.py run        runs the declared scenes in order, skipping completed ones
  python3 scale001_m2_driver.py status

Design (frozen in the manifest before the first declared comparison episode):
  scenes   5 hanging_mug development seeds = the first five of 3100-3119 ranked by
           sha256('scale001-m2|scene|hanging_mug|<seed>') (outcome-independent)
  seeds    3 policy seeds per scene: int(sha256('scale001-m2|policy|hanging_mug|<seed>|s<j>')[:8], 16), shared by all arms
  arms     A, B, C, D (scale001_eval_recorder_m2.py); for every (scene, policy seed) the four arms run consecutively in
           ONE evaluator process (within-process re-execution is bitwise deterministic until the first intervention)
  order    scenes in rank order; inside a scene for j = 1..3: A, B, C, D
Budget 5 GPU-h for M2 including B4 tests and harness smoke (ledger). A scene starts only if the ledger plus a
worst-case scene (12 episodes x 250 s + 200 s) fits; the runtime per-episode guard stops before a reset that could
exceed the deadline. Infrastructure failure (process error or missing episode) -> that whole scene is rerun once in a
fresh process after all scenes if the budget allows; the original attempt is kept, and a scene without a complete
rerun is excluded from paired analysis. A (scene, seed) set whose arms do not share the arm-A action prefix up to
their first intervention is flagged by the analysis and excluded from paired analysis (reported). Manipulation outcomes
are never rerun."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

S = "/home/user/workspace/robot_policy/external/scale001"
R = "/home/user/workspace/robot_policy/robot-agent"
OUT = f"{S}/out/m2"
MAN = f"{R}/docs/scale001/m2/m2_manifest.json"
INSTR = f"{R}/docs/scale001/m2/instructions_m2.json"
TASK = "hanging_mug"
BUDGET_S, SCENE_WORST_S, EP_WORST_S, DISK_LIMIT_GB, DISK_BASE_FREE, MEM_FLOOR_KB = 5 * 3600, 12 * 250 + 200, 330, 39.0, 79162994688, 4 * 1024 * 1024
LEDGER = f"{OUT}/ledger.json"
CFG = {"task": TASK, "relation": "engaged", "release_index_n": 2, "settle_window": 20, "persist": 5, "max_interventions": 2,
       "corrective_instruction": "Pick up the mug and hang it on the rack."}


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def freeze():
    if os.path.exists(MAN):
        sys.exit("already frozen")
    scenes = sorted(range(3100, 3120), key=lambda s: h(f"scale001-m2|scene|{TASK}|{s}"))[:5]
    src = {**json.load(open(f"{R}/docs/scale001/m1b1/instructions_b1.json"))["pairs"], **json.load(open(f"{R}/docs/scale001/m1b2a/instructions_b2.json"))["pairs"]}
    pairs = {f"{TASK}|{s}": src[f"{TASK}|{s}"] for s in scenes}
    json.dump({"kind": "SCALE001-M2 instruction manifest: entries copied verbatim from the frozen M1-B1 / M1-B2a manifests", "pairs": pairs}, open(INSTR, "w"), indent=1)
    batches = []
    for s in scenes:
        eps = []
        for j in (1, 2, 3):
            ps = int(h(f"scale001-m2|policy|{TASK}|{s}|s{j}")[:8], 16)
            eps += [{"env_seed": s, "policy_seed": ps, "seed_index": j, "arm": a, "rollout": f"s{j}{a}"} for a in "ABCD"]
        batches.append({"batch": f"m2_{TASK}_{s}", "scene": s, "episodes": eps})
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
    json.dump({"experiment": "SCALE001-M2 recovery comparison", "status": f"FROZEN {time.strftime('%Y-%m-%d %H:%M:%S')} before the first declared comparison episode",
               "scenes": scenes, "scene_rule": "first five of 3100-3119 ranked by sha256('scale001-m2|scene|hanging_mug|<seed>'), independent of observed success",
               "policy_seed_rule": "int(sha256('scale001-m2|policy|hanging_mug|<seed>|s<j>')[:8], 16), j = 1..3, shared by A/B/C/D", "cfg": CFG, "batches": batches,
               "files_sha256": {f: sha(f"{R}/{f}") for f in ("scale001_eval_recorder_m2.py", "scale001_priv_recorder_b2b.py", "scale001_serve_m1b2.py", "scale001_m1b2_labels.py", "scale001_m2_driver.py")}
               | {"run_m2.sh": sha(f"{S}/run_m2.sh"), "instructions_m2.json": sha(INSTR)}}, open(MAN, "w"), indent=1)
    print("frozen", scenes)


def ledger():
    return json.load(open(LEDGER)) if os.path.exists(LEDGER) else {"gpu_s_construction": 0.0, "construction_note": "", "batches": {}, "reruns": {}, "stopped": None}


def save(L):
    json.dump(L, open(LEDGER, "w"), indent=1)


def used(L):
    return L["gpu_s_construction"] + sum(b["wall_s"] for b in L["batches"].values()) + sum(b["wall_s"] for b in L["reruns"].values())


def disk_gb():
    return (DISK_BASE_FREE - shutil.disk_usage("/").free) / 1e9


def completed(label):
    f = f"{OUT}/{label}/record/episodes.jsonl"
    eps = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
    return [e for e in eps if e["closed_by"] in ("terminated", "truncated")]


def run_batch(label, b, L):
    t0 = time.time()
    env = {**os.environ, "MANIFEST": INSTR, "M1B2_DEADLINE": str(t0 + BUDGET_S - used(L) - EP_WORST_S), "M1B2_DISK_FLOOR_BYTES": str(DISK_BASE_FREE - DISK_LIMIT_GB * 1e9),
           "M1B2_MEM_FLOOR_KB": str(MEM_FLOOR_KB), "M1B2_INTEGRITY": "0", "M1B2B_PLAN": json.dumps(b["episodes"]),
           "M2_CFG": json.dumps({**CFG, "priv_dir": f"{OUT}/{label}/privileged"})}
    p = subprocess.run([f"{S}/run_m2.sh", label, TASK, str(b["scene"]), str(len(b["episodes"]))], env=env, capture_output=True, text=True, timeout=7200)
    return time.time() - t0, p.returncode


def main(mode):
    if mode == "freeze":
        return freeze()
    M = json.load(open(MAN))
    L = ledger()
    if mode == "status":
        for b in M["batches"]:
            print(b["batch"], len(completed(b["batch"])), "of", len(b["episodes"]))
        print("gpu h", round(used(L) / 3600, 2), "disk", round(disk_gb(), 2), "stopped", L["stopped"])
        return
    for b in M["batches"]:
        label = b["batch"]
        if label in L["batches"]:
            continue
        if used(L) + SCENE_WORST_S > BUDGET_S or disk_gb() > DISK_LIMIT_GB:
            L["stopped"] = {"at": label, "gpu_h": round(used(L) / 3600, 2), "reason": "budget (worst-case scene does not fit)"}
            save(L)
            print("STOP before", label, flush=True)
            return
        wall, rc = run_batch(label, b, L)
        eps = completed(label)
        gs = f"{OUT}/{label}/record/guard_stop.json"
        L["batches"][label] = {"scene": b["scene"], "n": len(b["episodes"]), "wall_s": round(wall, 1), "exit": rc, "completed": len(eps), "successes": sum(e["success_signal_seen"] for e in eps),
                               "guard_stop": json.load(open(gs)) if os.path.exists(gs) else None}
        save(L)
        print(label, L["batches"][label], "gpu h", round(used(L) / 3600, 2), "disk", round(disk_gb(), 2), flush=True)
        if L["batches"][label]["guard_stop"]:
            L["stopped"] = {"at": label, "reason": "per-episode guard"}
            save(L)
            return
    for b in M["batches"]:                                   # infrastructure rerun of a whole scene, once
        label = b["batch"]
        if len(completed(label)) >= len(b["episodes"]) or f"{label}_rerun" in L["reruns"]:
            continue
        if used(L) + SCENE_WORST_S > BUDGET_S:
            L["stopped"] = {"at": f"{label}_rerun", "reason": "budget"}
            save(L)
            return
        wall, rc = run_batch(f"{label}_rerun", b, L)
        L["reruns"][f"{label}_rerun"] = {"for": label, "wall_s": round(wall, 1), "exit": rc, "completed": len(completed(f"{label}_rerun"))}
        save(L)
    L["stopped"] = L["stopped"] or {"reason": "all declared scenes done"}
    save(L)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("freeze", "run", "status"):
        sys.exit(__doc__)
    main(sys.argv[1])
