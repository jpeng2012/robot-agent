#!/usr/bin/env python3
"""SCALE001-M3-C matched evaluation driver (hanging_mug, development scenes only; adapted from scale001_m2_driver.py).

  python3 scale001_m3_driver.py run <validation|confirmation> <candidate.py>    runs the partition's scenes in order, skipping completed ones
  python3 scale001_m3_driver.py status
  python3 scale001_m3_driver.py freeze                                          hashes of the M3 code, protocol and request (end of M3-A)
  python3 scale001_m3_driver.py ledger-add <label> <wall_s> <kind>             record GPU wall time of a non-driver M3 run

Design (docs/scale001/m3/m3_protocol.json, partitions.json): per scene one evaluator process; for seed index j = 1..3
arms A, B, E consecutively (torch.manual_seed(policy seed) after each reset); B and E carry derive_if_no_trigger. GPU
ledger: every M3 GPU process appends to out/m3/gpu_wall_ledger.jsonl (wall time of the process, as in M1/M2); a scene
starts only if the ledger plus a scene worst case fits the 8 GPU-h cap, and the harness's per-episode guard stops
before a reset that could pass the deadline. Infrastructure failure -> the whole scene is rerun once in a fresh process
after all scenes if the budget allows (the original attempt is kept); manipulation outcomes are never rerun."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

S = "/home/user/workspace/robot_policy/external/scale001"
R = "/home/user/workspace/robot_policy/robot-agent"
OUT = f"{S}/out/m3"
GPU_LEDGER = f"{OUT}/gpu_wall_ledger.jsonl"
STATE = f"{OUT}/driver_state.json"
INSTR = f"{R}/docs/scale001/m3/instructions_m3.json"
PART = f"{R}/docs/scale001/m3/partitions.json"
TASK = "hanging_mug"
BUDGET_S, EP_WORST_S, DISK_LIMIT_GB, DISK_BASE_FREE, MEM_FLOOR_KB = 8 * 3600, 730, 39.0, 79162994688, 4 * 1024 * 1024
SCENE_WORST_S = 3 * (250 + 250 + 400) + 200                     # 3 seeds x (A, B, E with capability compute) + start-up
CFG = {"task": TASK, "relation": "engaged", "release_index_n": 2, "settle_window": 20, "persist": 5, "max_interventions": 2, "episode_steps": 1200}


def gpu_used_s():
    return sum(json.loads(l)["wall_s"] for l in open(GPU_LEDGER)) if os.path.exists(GPU_LEDGER) else 0.0


def ledger_add(label, wall_s, kind):
    with open(GPU_LEDGER, "a") as f:
        f.write(json.dumps({"label": label, "wall_s": float(wall_s), "kind": kind, "t": time.time()}) + "\n")


def disk_gb():
    return (DISK_BASE_FREE - shutil.disk_usage("/").free) / 1e9


def state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"batches": {}, "reruns": {}, "stopped": {}}


def save(st):
    json.dump(st, open(STATE, "w"), indent=1)


def batches(part):
    P = json.load(open(PART))
    out = []
    for s in P[part]:
        eps = []
        for j, ps in enumerate(P["policy_seeds"][str(s)], 1):
            eps += [{"env_seed": s, "policy_seed": ps, "seed_index": j, "arm": "A", "rollout": f"s{j}A"},
                    {"env_seed": s, "policy_seed": ps, "seed_index": j, "arm": "B", "rollout": f"s{j}B", "derive_if_no_trigger": True},
                    {"env_seed": s, "policy_seed": ps, "seed_index": j, "arm": "E", "rollout": f"s{j}E", "derive_if_no_trigger": True}]
        out.append({"batch": f"c_{part[:3]}_{TASK}_{s}", "scene": s, "episodes": eps})
    return out


def completed(label):
    f = f"{OUT}/{label}/record/episodes.jsonl"
    eps = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
    return [e for e in eps if e["closed_by"] in ("terminated", "truncated", "derived_from_A")]


def run_batch(label, b, candidate):
    t0 = time.time()
    o = f"{OUT}/{label}"
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "MANIFEST": INSTR, "M1B2_DEADLINE": str(t0 + BUDGET_S - gpu_used_s() - EP_WORST_S),
           "M1B2_DISK_FLOOR_BYTES": str(DISK_BASE_FREE - DISK_LIMIT_GB * 1e9), "M1B2_MEM_FLOOR_KB": str(MEM_FLOOR_KB), "M1B2_INTEGRITY": "0", "M1B2B_PLAN": json.dumps(b["episodes"]),
           "M3_CFG": json.dumps({**CFG, "priv_dir": f"{o}/privileged", "rt_dir": f"{o}/rt", "capability_source": candidate, "cap_work_dir": f"{o}/cap"})}
    p = subprocess.run([f"{S}/run_m3.sh", label, TASK, str(b["scene"]), str(len(b["episodes"]))], env=env, capture_output=True, text=True, timeout=3 * 3600)
    wall = time.time() - t0
    ledger_add(label, round(wall, 1), "evaluation")
    return wall, p.returncode


def run(part, candidate):
    candidate = os.path.abspath(candidate)
    sha = hashlib.sha256(open(candidate, "rb").read()).hexdigest()
    st = state()
    for rep in (False, True):
        for b in batches(part):
            label = b["batch"] + ("_rerun" if rep else "")
            if rep and (len(completed(b["batch"])) >= len(b["episodes"]) or label in st["reruns"]):
                continue
            if not rep and label in st["batches"]:
                continue
            if gpu_used_s() + SCENE_WORST_S > BUDGET_S or disk_gb() > DISK_LIMIT_GB:
                st["stopped"][part] = {"at": label, "gpu_h": round(gpu_used_s() / 3600, 2), "disk_gb": round(disk_gb(), 2), "reason": "budget (scene worst case does not fit)"}
                save(st)
                print("STOP before", label, flush=True)
                return
            print("start", label, "gpu h", round(gpu_used_s() / 3600, 2), flush=True)
            wall, rc = run_batch(label, b, candidate)
            eps = completed(label)
            gs = f"{OUT}/{label}/record/guard_stop.json"
            rec = {"scene": b["scene"], "n": len(b["episodes"]), "wall_s": round(wall, 1), "exit": rc, "completed": len(eps), "candidate_sha256": sha,
                   "successes": {a: sum(e["success_signal_seen"] for e in eps if e["plan"]["arm"] == a) for a in "ABE"}, "guard_stop": json.load(open(gs)) if os.path.exists(gs) else None}
            (st["reruns"] if rep else st["batches"])[label] = rec
            save(st)
            print(label, rec, "gpu h", round(gpu_used_s() / 3600, 2), "disk", round(disk_gb(), 2), flush=True)
            if rec["guard_stop"]:
                st["stopped"][part] = {"at": label, "reason": "per-episode guard"}
                save(st)
                return
    st["stopped"][part] = {"reason": "all declared scenes done"}
    save(st)


FROZEN_FILES = ["scale001_m3_runtime.py", "scale001_m3_cap_child.py", "scale001_m3_kin.py", "scale001_m3_sidecar.py", "scale001_serve_m3.py", "scale001_eval_recorder_m3.py", "scale001_m3_acq.py",
                "scale001_m3_coder.py", "scale001_m3_toolhost.py", "scale001_m3_driver.py", "scale001_m3_check.py", "scale001_priv_recorder_b2b.py", "scale001_m1b2_labels.py", "ag001_coder.py",
                "ag005_coder.py", "campaign_budget.py", "ag006_budget.py", "ag007r_lifecycle.py", "src/robot_agent/code_sandbox.py", "src/robot_agent/coding_agent.py",
                "docs/scale001/m3/m3_protocol.json", "docs/scale001/m3/partitions.json", "docs/scale001/m3/instructions_m3.json", "docs/scale001/m3/acq_cases.json", "docs/scale001/m3/budget.json",
                "docs/scale001/m3/runtime_interface.md", "docs/scale001/m3/capability_request.md"]


def freeze(out=f"{R}/docs/scale001/m3/m3_freeze.json"):
    if os.path.exists(out):
        sys.exit("already frozen")
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
    d = {"status": f"FROZEN {time.strftime('%Y-%m-%d %H:%M:%S')} at the end of M3-A, before the paid session", "files_sha256": {f: sha(f"{R}/{f}") for f in FROZEN_FILES},
         "external": {"run_m3.sh": sha(f"{S}/run_m3.sh"), "robot.urdf": sha(f"{S}/m3/robot/arx5_description_isaac.urdf"), "evidence_index.json": sha(f"{OUT}/evidence/index.json")},
         "gpu_h_at_freeze": round(gpu_used_s() / 3600, 3), "disk_gb_at_freeze": round(disk_gb(), 2)}
    json.dump(d, open(out, "w"), indent=1)
    print(json.dumps(d, indent=1))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:] or [""]
    if cmd == "run" and len(a) == 2 and a[0] in ("validation", "confirmation"):
        run(*a)
    elif cmd == "status":
        st = state()
        for k, v in {**st["batches"], **st["reruns"]}.items():
            print(k, v)
        print("gpu h", round(gpu_used_s() / 3600, 3), "disk", round(disk_gb(), 2), "stopped", st["stopped"])
    elif cmd == "freeze":
        freeze()
    elif cmd == "ledger-add" and len(a) == 3:
        ledger_add(a[0], a[1], a[2])
    else:
        sys.exit(__doc__)
