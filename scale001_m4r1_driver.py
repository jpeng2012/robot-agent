#!/usr/bin/env python3
"""SCALE001-M4-R1 readiness driver (stack_blocks_three; $0 API; one simulator at a time).

  python3 scale001_m4r1_driver.py instructions <seed,...> <out.json>   frozen RoboTwin instruction generator (static,
                                                                       no motion) in the simulator image
  python3 scale001_m4r1_driver.py smoke                                route + harness smoke on the M1-B2b reference pair
                                                                       (3118, 908225764): arms A, R, F (abstain fixture)
  python3 scale001_m4r1_driver.py baseline                             arm A on the frozen readiness cohort
  python3 scale001_m4r1_driver.py feasibility <items.json> <id,...> <label> <offsets_mm> <release_mm> <allowance_s>
                                                                       oracle-assisted feasibility probe (diagnostic)
  python3 scale001_m4r1_driver.py status
  python3 scale001_m4r1_driver.py ledger-add <label> <wall_s> <kind>   record a GPU process run outside this driver

Frozen protocol: docs/scale001/m4r1/baseline_manifest.json. GPU ledger: out/m4r1/gpu_wall_ledger.jsonl (process wall
time of EVERY M4-R1 GPU process). A process starts only if the ledger plus its declared allowance fits the M4-R1 cap
(3 GPU-h) and its sub-cap; the harness's per-episode guard stops before a reset that could pass the deadline. Stopping is
budget-only: no outcome-based early stopping. An episode not closed by the environment (terminated / truncated) is an
infrastructure failure; its scene is rerun once in a fresh process after all batches if the budget allows (the original
attempt is kept); manipulation outcomes are never rerun."""
import json
import os
import subprocess
import sys
import time

S = "/home/user/workspace/robot_policy/external/scale001"
R = "/home/user/workspace/robot_policy/robot-agent"
OUT = f"{S}/out/m4r1"
LEDGER = f"{OUT}/gpu_wall_ledger.jsonl"
STATE = f"{OUT}/driver_state.json"
MAN = f"{R}/docs/scale001/m4r1/baseline_manifest.json"
INSTR = f"{R}/docs/scale001/m4r1/instructions_m4r1.json"
SMOKE_INSTR = f"{R}/docs/scale001/m4r1/instructions_smoke.json"
ABSTAIN = f"{R}/docs/scale001/m4r1/fixtures/abstain.py"
TASK = "stack_blocks_three"
CAP_S = 3 * 3600
DISK_CEILING_GB, IMAGE_GB = 45.0, 17.1
CFG = {"task": TASK, "relation": "b2_on_b1", "release_index_n": 2, "settle_window": 50, "persist": 5, "max_interventions": 2, "episode_steps": 1200}
GPU_DOCKER = ["--runtime=runc", "--device", "/dev/nvidia0", "--device", "/dev/nvidiactl", "--device", "/dev/nvidia-uvm", "--device", "/dev/nvidia-uvm-tools",
              "--device", "/dev/nvidia-modeset", "-v", f"{S}/nvlibs:/nvlibs:ro", "-e", "LD_LIBRARY_PATH=/nvlibs",
              "-v", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json:/usr/share/glvnd/egl_vendor.d/10_nvidia.json:ro",
              "-v", "/usr/share/vulkan/icd.d/nvidia_icd.json:/usr/share/vulkan/icd.d/nvidia_icd.json:ro", "-v", "/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin:ro"]
EP_TYPICAL_S, EP_WORST_S, START_S = 130, 260, 200


def gpu_used_s():
    return sum(json.loads(l)["wall_s"] for l in open(LEDGER)) if os.path.exists(LEDGER) else 0.0


def ledger_add(label, wall_s, kind, note=None):
    os.makedirs(OUT, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"label": label, "wall_s": float(wall_s), "kind": kind, "t": time.time(), **({"note": note} if note else {})}) + "\n")


def footprint_gb():
    """Same measure as M4-R0 (scale001_m4r0_collect.footprint_gb): the SCALE001 external workspace plus the image."""
    return int(subprocess.run(["du", "-sb", S], capture_output=True, text=True).stdout.split()[0]) / 1e9 + IMAGE_GB


def _fits(allow_s, sub_cap_s=None, sub_kind=None):
    used = gpu_used_s()
    if used + allow_s > CAP_S:
        return f"M4-R1 GPU cap: ledger {used / 3600:.3f} h + allowance {allow_s / 3600:.3f} h > {CAP_S / 3600} h"
    if sub_cap_s is not None:
        sub = sum(json.loads(l)["wall_s"] for l in open(LEDGER) if json.loads(l)["kind"] == sub_kind) if os.path.exists(LEDGER) else 0.0
        if sub + allow_s > sub_cap_s:
            return f"{sub_kind} sub-cap: {sub / 3600:.3f} h + allowance {allow_s / 3600:.3f} h > {sub_cap_s / 3600:.3f} h"
    return None


def state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"batches": {}, "reruns": {}, "stopped": None}


def save(st):
    json.dump(st, open(STATE, "w"), indent=1)


def _chown(path):
    subprocess.run(["docker", "run", "--rm", "--runtime=runc", "--user", "0", "--network", "none", "--entrypoint", "chown", "-v", f"{path}:/x", "lerobot-sim-robotwin:m0-cu128",
                    "-R", f"{os.getuid()}:{os.getgid()}", "/x"], capture_output=True)


def instructions(seeds, out):
    why = _fits(40 + 25 * len(seeds))
    if why:
        sys.exit(why)
    tmp = f"{OUT}/instructions_tmp"
    os.makedirs(tmp, exist_ok=True)
    os.chmod(tmp, 0o777)
    t = time.time()
    p = subprocess.run(["docker", "run", "--rm", "--network", "none", "--shm-size", "4g", *GPU_DOCKER, "-v", f"{R}/scale001_m1b_instructions.py:/m4/gen.py:ro", "-v", f"{tmp}:/out",
                        "lerobot-sim-robotwin:m0-cu128", "python", "/m4/gen.py", "instructions", "/out/instr.json", TASK, ",".join(map(str, seeds))],
                       capture_output=True, text=True, env={k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")})
    wall = time.time() - t
    ledger_add(f"instructions_{seeds[0]}_{seeds[-1]}", round(wall, 1), "instructions")
    _chown(tmp)
    if p.returncode != 0 or not os.path.exists(f"{tmp}/instr.json"):
        sys.exit(f"generator failed rc={p.returncode}: {p.stderr[-800:]}")
    d = json.load(open(f"{tmp}/instr.json"))
    d["note"] = "SCALE001-M4-R1 readiness cohort, generated by the frozen scale001_m1b_instructions.py (static, no motion) through the GPU-route amendment"
    import hashlib
    d["sha256_of_pairs"] = hashlib.sha256(json.dumps(d["pairs"], sort_keys=True).encode()).hexdigest()
    json.dump(d, open(out, "w"), indent=1)
    print(json.dumps({k: (v.get("instruction") is not None, v.get("error")) for k, v in d["pairs"].items()}), f"wall {wall:.0f}s", flush=True)


def _run(label, plan, manifest, cfg_extra, timeout_s, kind):
    t0 = time.time()
    o = f"{OUT}/{label}"
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "MANIFEST": manifest, "M1B2_DEADLINE": str(t0 + CAP_S - gpu_used_s() - EP_WORST_S),
           "M1B2_DISK_FLOOR_BYTES": "0", "M1B2_MEM_FLOOR_KB": str(4 * 1024 * 1024), "M1B2_INTEGRITY": "0", "M1B2B_PLAN": json.dumps(plan),
           "M3_CFG": json.dumps({**CFG, "priv_dir": f"{o}/privileged", "rt_dir": f"{o}/rt", "cap_work_dir": f"{o}/cap", **cfg_extra})}
    try:
        p = subprocess.run([f"{S}/run_m4r1.sh", label, TASK, str(plan[0]["env_seed"]), str(len(plan))], env=env, capture_output=True, text=True, timeout=timeout_s)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", f"scale001-m4r1-{label}"], capture_output=True)
        rc = "timeout"
    wall = time.time() - t0
    ledger_add(label, round(wall, 1), kind)
    return wall, rc


def _episodes(label):
    f = f"{OUT}/{label}/record/episodes.jsonl"
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []


def smoke():
    why = _fits(3 * EP_WORST_S + START_S)
    if why:
        sys.exit(why)
    plan = [{"env_seed": 3118, "policy_seed": 908225764, "rollout": 1, "arm": "A"},
            {"env_seed": 3118, "policy_seed": 908225764, "rollout": 2, "arm": "R", "derive_if_no_trigger": True},
            {"env_seed": 3118, "policy_seed": 908225764, "rollout": 3, "arm": "F", "derive_if_no_trigger": True, "capability": ABSTAIN}]
    wall, rc = _run("smoke_3118", plan, SMOKE_INSTR, {"capability_source": ABSTAIN}, 3600, "smoke")
    eps = _episodes("smoke_3118")
    ref = f"{S}/out/m1b2b/b2b_stack_blocks_three/record"
    refe = [json.loads(l) for l in open(f"{ref}/episodes.jsonl")][3]
    ra = [json.loads(l).get("action") for l in open(f"{ref}/ep03_seed3118/steps.jsonl")]
    res = {"wall_s": round(wall, 1), "exit": rc, "episodes": [{k: e.get(k) for k in ("episode", "steps", "success_signal_seen", "closed_by", "first_chunk_sha256", "interventions", "trigger_candidates", "capability")}
                                                             | {"arm": e["plan"]["arm"]} for e in eps],
           "reference": {"episode": "m1b2b/b2b_stack_blocks_three ep03 (3118, 908225764)", "first_chunk_sha256": refe.get("first_chunk_sha256"), "steps": refe["steps"], "success": refe["success_signal_seen"]}}
    a = next((e for e in eps if e["plan"]["arm"] == "A"), None)
    if a is not None:
        sa = [json.loads(l).get("action") for l in open(f"{OUT}/smoke_3118/record/ep{a['episode']:02d}_seed3118/steps.jsonl")]
        n = min(len(sa), len(ra))
        first = next((i for i in range(n) if sa[i] != ra[i]), None)
        res["arm_A_vs_reference"] = {"first_chunk_identical": a.get("first_chunk_sha256") == refe.get("first_chunk_sha256"), "steps_compared": n, "first_differing_step": first,
                                     "identical_trajectory": first is None and len(sa) == len(ra)}
    json.dump(res, open(f"{R}/docs/scale001/m4r1/smoke_check.json", "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str)[:4000])


def baseline():
    M = json.load(open(MAN))
    st = state()
    seeds = M["cohort"]["seeds_in_order"]
    B = M["execution"]["scenes_per_process"]
    sub = M["resources"]["baseline_gpu_subcap_h"] * 3600
    batches = [seeds[i:i + B] for i in range(0, len(seeds), B)]
    for rep in (False, True):
        for k, bs in enumerate(batches):
            label = f"base_{k:02d}" + ("_rerun" if rep else "")
            if rep:
                done = {e["plan"]["env_seed"] for e in _episodes(f"base_{k:02d}") if e["closed_by"] in ("terminated", "truncated")}
                bs = [s for s in bs if s not in done]
                if not bs or label in st["reruns"]:
                    continue
            elif label in st["batches"]:
                continue
            why = _fits(len(bs) * EP_TYPICAL_S + START_S, sub, "baseline")
            if why or footprint_gb() > DISK_CEILING_GB - 1.0:
                st["stopped"] = {"at": label, "reason": why or "disk ceiling", "gpu_h": round(gpu_used_s() / 3600, 3)}
                save(st)
                print("STOP before", label, st["stopped"], flush=True)
                return
            plan = [{"env_seed": s, "policy_seed": M["cohort"]["policy_seed"], "rollout": 1, "arm": "A"} for s in bs]
            print("start", label, bs, "gpu h", round(gpu_used_s() / 3600, 3), flush=True)
            wall, rc = _run(label, plan, INSTR, {"capability_source": ABSTAIN}, len(bs) * EP_WORST_S + 2 * START_S, "baseline")
            eps = _episodes(label)
            gs = f"{OUT}/{label}/record/guard_stop.json"
            rec = {"seeds": bs, "wall_s": round(wall, 1), "exit": rc, "closed": {e["plan"]["env_seed"]: e["closed_by"] for e in eps},
                   "successes": sum(e["success_signal_seen"] for e in eps if e["closed_by"] in ("terminated", "truncated")), "guard_stop": json.load(open(gs)) if os.path.exists(gs) else None}
            (st["reruns"] if rep else st["batches"])[label] = rec
            save(st)
            print(label, json.dumps(rec), "gpu h", round(gpu_used_s() / 3600, 3), flush=True)
            if rec["guard_stop"]:
                st["stopped"] = {"at": label, "reason": "per-episode guard"}
                save(st)
                return
    st["stopped"] = {"reason": "all declared scenes done"}
    save(st)


def feasibility(items_json, ids, label, offsets_mm, release_mm, allow_s):
    """ORACLE-ASSISTED physical-recovery feasibility (diagnostic only) on constructed items: scale001_m4r1_scenes.py
    feasibility in one simulator container. Not a capability, not a candidate, not evidence of deployable recovery."""
    import hashlib
    why = _fits(allow_s)
    if why:
        sys.exit(why)
    sys.path.insert(0, R)
    import scale001_m3_runtime as RTM
    items = [i for i in json.load(open(items_json))["items"] if i["id"] in ids]
    o = f"{OUT}/{label}"
    if os.path.exists(o):
        sys.exit(f"{o} exists; labels are never reused")
    os.makedirs(o)
    os.chmod(o, 0o777)
    plan = {"items": [{k: i[k] for k in ("id", "kind", "item_kind", "seed", "joint_cmd", "blocks", "top", "base")} for i in items], "offsets_mm": offsets_mm, "release_mm": release_mm,
            "bounds": {k: RTM.BOUNDS[k] for k in ("lo", "hi", "max_arm_step_rad", "min_tcp_z_m", "max_chunk")}}
    json.dump(plan, open(f"{o}/plan.json", "w"))
    mounts = []
    for src, dst in (("scale001_m4r1_scenes.py", "scale001_m4r1_scenes.py"), ("scale001_m3_sidecar.py", "scale001_m3_sidecar.py"), ("scale001_m3_kin.py", "scale001_m3_kin.py"),
                     ("scale001_m4r0_scenarios.py", "scale001_m4r0_scenarios.py")):
        mounts += ["-v", f"{R}/{src}:/m4/{dst}:ro"]
    t = time.time()
    with open(f"{o}/driver.log", "w") as log:
        try:
            rc = subprocess.run(["docker", "run", "--rm", "--name", f"scale001-m4r1-{label}", "--network", "none", "--shm-size", "4g", *GPU_DOCKER, *mounts,
                                 "-v", f"{RTM.URDF}:/m4/robot.urdf:ro", "-v", f"{o}:/out", "lerobot-sim-robotwin:m0-cu128", "python", "/m4/scale001_m4r1_scenes.py", "feasibility",
                                 "/out/plan.json", "/out"], stdout=log, stderr=subprocess.STDOUT, timeout=allow_s * 1.5,
                                env={k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}).returncode
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", f"scale001-m4r1-{label}"], capture_output=True)
            rc = "timeout"
    wall = round(time.time() - t, 1)
    ledger_add(label, wall, "feasibility")
    _chown(o)
    print(json.dumps({"label": label, "exit": rc, "wall_s": wall, "plan_sha256": hashlib.sha256(open(f"{o}/plan.json", "rb").read()).hexdigest()[:16], "gpu_h": round(gpu_used_s() / 3600, 3)}))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:] or [""]
    if cmd == "instructions" and len(a) == 2:
        instructions([int(x) for x in a[0].split(",")], a[1])
    elif cmd == "smoke":
        smoke()
    elif cmd == "baseline":
        baseline()
    elif cmd == "feasibility" and len(a) == 6:
        feasibility(a[0], a[1].split(","), a[2], [int(x) for x in a[3].split(",")], [int(x) for x in a[4].split(",")], float(a[5]))
    elif cmd == "status":
        print(json.dumps({"gpu_h": round(gpu_used_s() / 3600, 3), "state": state()}, indent=1))
    elif cmd == "ledger-add" and len(a) == 3:
        ledger_add(a[0], float(a[1]), a[2])
    else:
        sys.exit(__doc__)
