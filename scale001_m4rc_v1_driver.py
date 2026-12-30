#!/usr/bin/env python3
"""SCALE001-M4-RC-V1 fresh development evaluation driver ($0 API; one simulator at a time; 12 GPU-h stage ceiling).

  python3 scale001_m4rc_v1_driver.py verify        every hash of docs/scale001/m4rc/r1/protocol_v2_freeze.json, the resource-only
                                                   amendment, budget, disk, one-simulator state
  python3 scale001_m4rc_v1_driver.py instructions  frozen generator (scale001_m1b_instructions.py, as M4-V1) for 10800-10859;
                                                   a failed seed is replaced by the next reserve seed (10860-10899) in order
  python3 scale001_m4rc_v1_driver.py run           the frozen RC-V1 processes
  python3 scale001_m4rc_v1_driver.py status

Frozen protocol: docs/scale001/m4rc/comparison_protocol_v2_final.json (sha256 ddace7c8...) + resource amendment
docs/scale001/m4rc/v1/resource_amendment_1.json (GPU ceiling 12 h; nothing else). Per scene, in ONE process and in this
order: A (recorder arm A), B (arm R), C (arm F, v3s, ownership restore_only), D (arm F, v3, ownership continuation),
E (arm F, v3, ownership restore_only; scenes 10800-10819 only). B-E use derive_if_no_trigger. Policy seed 0;
torch.manual_seed after each reset (recorder). 5 scenes per process in ascending order (12 processes). Before each
process: all frozen hashes re-verified; stop if ledger + bound > 12 h or footprint + 0.5 GB > 45 GB or free < 20.5 GB.
A scene whose group did not complete for an infrastructure reason is rerun ONCE (all its arms, fresh process) after the
declared processes; manipulation outcomes are never rerun. Launcher run_m4rc.sh (RC-R0 derived client, unchanged);
M0_FRAME_EVERY=200 (protocol controls.recording)."""
import hashlib
import json
import os
import signal
import subprocess
import sys
import time

R = "/home/user/workspace/robot_policy/robot-agent"
sys.path.insert(0, R)
import scale001_m4r1_driver as DRV  # noqa: E402
import scale001_m4_simguard as SG  # noqa: E402

S, OUT, TASK, CFG = DRV.S, DRV.OUT, DRV.TASK, DRV.CFG
LEDGER = f"{OUT}/rcv1_gpu_ledger.jsonl"
STATE = f"{OUT}/rcv1_state.json"
DRV.LEDGER, DRV.CAP_S = LEDGER, 12 * 3600
CAP_S = DRV.CAP_S
DOCS = f"{R}/docs/scale001/m4rc/v1"
INSTR = f"{DOCS}/instructions_rcv1.json"
FREEZE = f"{R}/docs/scale001/m4rc/r1/protocol_v2_freeze.json"
AMEND = f"{DOCS}/resource_amendment_1.json"
V3 = f"{R}/docs/scale001/m4a1/session/selected/restore_block_stack_v3_1efe54cf8c5d.py"
V3S = f"{R}/docs/scale001/m4rc/derived/restore_block_stack_v3s_58481ab9a5f1.py"
LAUNCHER = f"{S}/run_m4rc.sh"
SCENES, RESERVE, E_SCENES = list(range(10800, 10860)), list(range(10860, 10900)), set(range(10800, 10820))
PER_PROC, EP_WORST_S, START_S, CLIENT_TIMEOUT_S = 5, 280, 216, 5400
FIRST_BOUND_S = min(25 * EP_WORST_S + START_S, CLIENT_TIMEOUT_S + 900)
DISK_PEAK_GB = 0.5
ENV_EXTRA = {"M0_FRAME_EVERY": "200"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def verify():
    fr = json.load(open(FREEZE))
    bad = [k for k, p in fr["paths"].items() if sha(p if p.startswith("/") else f"{R}/{p}") != fr["sha256"][k]]
    am = json.load(open(AMEND)) if os.path.exists(AMEND) else None
    free = os.statvfs(OUT).f_bavail * os.statvfs(OUT).f_frsize / 1e9
    out = {"frozen_hash_mismatches": bad, "protocol_sha256": fr["sha256"]["comparison_protocol_v2_final"], "v3": sha(V3)[:12], "v3s": sha(V3S)[:12],
           "amendment_ok": bool(am and am["protocol_sha256"] == fr["sha256"]["comparison_protocol_v2_final"] and am["gpu_ceiling_h"] == 12),
           "gpu_h_used": round(DRV.gpu_used_s() / 3600, 3), "cap_h": CAP_S / 3600, "footprint_gb": round(DRV.footprint_gb(), 3), "free_gb": round(free, 1),
           "simulator_busy": SG.busy()}
    out["ok"] = not bad and out["amendment_ok"] and out["v3"] == "1efe54cf8c5d" and out["v3s"] == "58481ab9a5f1" and out["simulator_busy"] is None
    return out


def _disk_refusal():
    free = os.statvfs(OUT).f_bavail * os.statvfs(OUT).f_frsize / 1e9
    fp = DRV.footprint_gb()
    if fp + DISK_PEAK_GB > 45.0 or free - DISK_PEAK_GB < 20.0:
        return f"disk guard: footprint {fp:.2f} GB (+{DISK_PEAK_GB}) vs 45 GB, free {free:.1f} GB vs 20 GB margin"
    return None


def run_process(label, plan, timeout_s, kind):
    why = SG.busy() or _disk_refusal()
    if why:
        sys.exit(f"STOP before {label}: {why}")
    if os.path.exists(f"{OUT}/{label}"):
        sys.exit(f"STOP: {OUT}/{label} exists; labels are never reused")
    t0 = time.time()
    used = DRV.gpu_used_s()
    o = f"{OUT}/{label}"
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, **ENV_EXTRA, "MANIFEST": INSTR,
           "M1B2_DEADLINE": str(t0 + min(CAP_S - used, CLIENT_TIMEOUT_S) - EP_WORST_S),
           "M1B2_DISK_FLOOR_BYTES": str(int(20e9)), "M1B2_MEM_FLOOR_KB": str(4 * 1024 * 1024), "M1B2_INTEGRITY": "0", "M1B2B_PLAN": json.dumps(plan),
           "M3_CFG": json.dumps({**CFG, "priv_dir": f"{o}/privileged", "rt_dir": f"{o}/rt", "cap_work_dir": f"{o}/cap", "capability_source": V3})}
    rc, cleanup = None, {}
    p = subprocess.Popen([LAUNCHER, label, TASK, str(plan[0]["env_seed"]), str(len(plan))], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, start_new_session=True)
    try:
        p.communicate(timeout=timeout_s)
        rc = p.returncode
    except BaseException as e:  # noqa: BLE001
        rc = "timeout" if isinstance(e, subprocess.TimeoutExpired) else type(e).__name__
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=60)
        except Exception:  # noqa: BLE001
            os.killpg(p.pid, signal.SIGKILL)
        if not isinstance(e, Exception):
            raise
    finally:
        cleanup["container_removed"] = SG.ensure_removed(f"scale001-m4r1-{label}")
        t = time.time()
        while SG._clients() and time.time() - t < 60:
            time.sleep(1)
        cleanup["clients_left"] = SG._clients()
        wall = round(time.time() - t0, 1)
        DRV.ledger_add(label, wall, kind)
    if not cleanup["container_removed"] or cleanup["clients_left"]:
        sys.exit(f"STOP after {label}: simulator cleanup failed {cleanup}; no further process")
    return wall, rc, cleanup


def _generate(seeds, tag):
    tmp = f"{OUT}/rcv1_instructions_{tag}"
    os.makedirs(tmp, exist_ok=True)
    os.chmod(tmp, 0o777)
    t = time.time()
    try:
        p = subprocess.run(["docker", "run", "--rm", "--name", f"scale001-rcv1-instructions-{tag}", "--network", "none", "--shm-size", "4g", *DRV.GPU_DOCKER,
                            "-v", f"{R}/scale001_m1b_instructions.py:/m4/gen.py:ro", "-v", f"{tmp}:/out", "lerobot-sim-robotwin:m0-cu128", "python", "/m4/gen.py",
                            "instructions", "/out/instr.json", TASK, ",".join(map(str, seeds))], capture_output=True, text=True, timeout=3000,
                           env={k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")})
    finally:
        SG.ensure_removed(f"scale001-rcv1-instructions-{tag}")
        DRV.ledger_add(f"rcv1_instructions_{tag}", round(time.time() - t, 1), "instructions")
    DRV._chown(tmp)
    if p.returncode != 0 or not os.path.exists(f"{tmp}/instr.json"):
        sys.exit(f"generator failed rc={p.returncode}: {p.stderr[-800:]}")
    return json.load(open(f"{tmp}/instr.json")), round(time.time() - t, 1)


def instructions():
    """Declared seeds first; reserve seeds are generated only to replace failed ones, in the frozen reserve order."""
    if os.path.exists(INSTR):
        sys.exit(f"{INSTR} exists (generated once, before the first rollout)")
    v = verify()
    if not v["ok"] or SG.busy():
        sys.exit(f"STOP: {v}")
    main = f"{OUT}/rcv1_instructions_main/instr.json"
    if os.path.exists(main):  # output of an earlier identical generator call (first attempt stopped in this driver's key lookup); reused, not regenerated
        d, wall = json.load(open(main)), [r["wall_s"] for r in map(json.loads, open(LEDGER)) if r["label"] == "rcv1_instructions_main"][0]
    else:
        d, wall = _generate(SCENES, "main")
    key = lambda s: f"{TASK}|{s}"  # noqa: E731  generator keys pairs as "<task>|<seed>"
    ok = lambda dd, s: dd["pairs"].get(key(s), {}).get("instruction") is not None  # noqa: E731
    failed = [s for s in SCENES if not ok(d, s)]
    res_iter, repl, walls = iter(RESERVE), {}, [wall]
    while failed:
        cand = [next(res_iter) for _ in range(len(failed))]
        dr, w = _generate(cand, f"reserve{len(walls)}")
        walls.append(w)
        d["pairs"].update(dr["pairs"])
        good = [s for s in cand if ok(dr, s)]
        for s in list(failed):
            if good:
                repl[s] = good.pop(0)
                failed.remove(s)
    used = [repl.get(s, s) for s in SCENES]
    d["note"] = "SCALE001-M4-RC-V1 development pool, frozen generator scale001_m1b_instructions.py, generated before the first RC-V1 rollout; reserve rule: a seed whose generation failed is replaced by the next reserve seed in order"
    d["scenes_used_in_order"], d["replacements"] = used, {str(k): v for k, v in repl.items()}
    d["e_scenes"] = used[:20]
    d["sha256_of_pairs"] = hashlib.sha256(json.dumps({key(s): d["pairs"][key(s)] for s in used}, sort_keys=True).encode()).hexdigest()
    json.dump(d, open(INSTR, "w"), indent=1)
    print(json.dumps({"n_used": len(used), "replacements": repl, "sha256_of_pairs": d["sha256_of_pairs"], "walls_s": walls}))


def state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"processes": {}, "reruns": {}, "stopped": None}


def save(st):
    json.dump(st, open(STATE, "w"), indent=1)


def plan_for(scenes, e_scenes):
    plan = []
    for s in scenes:
        plan += [{"env_seed": s, "policy_seed": 0, "rollout": 1, "arm": "A"},
                 {"env_seed": s, "policy_seed": 0, "rollout": 2, "arm": "R", "derive_if_no_trigger": True},
                 {"env_seed": s, "policy_seed": 0, "rollout": 3, "arm": "F", "capability": V3S, "ownership": "restore_only", "derive_if_no_trigger": True},
                 {"env_seed": s, "policy_seed": 0, "rollout": 4, "arm": "F", "capability": V3, "ownership": "continuation", "derive_if_no_trigger": True}]
        if s in e_scenes:
            plan.append({"env_seed": s, "policy_seed": 0, "rollout": 5, "arm": "F", "capability": V3, "ownership": "restore_only", "derive_if_no_trigger": True})
    return plan


def protocol_arm(plan):
    if plan["arm"] == "A":
        return "A"
    if plan["arm"] == "R":
        return "B"
    if plan.get("capability") == V3S:
        return "C"
    return "D" if plan.get("ownership") == "continuation" else "E"


def complete(label, scenes, e_scenes):
    eps = DRV._episodes(label)
    ok = {}
    for s in scenes:
        arms = {protocol_arm(e["plan"]): e["closed_by"] for e in eps if e["plan"]["env_seed"] == s}
        need = ["B", "C", "D"] + (["E"] if s in e_scenes else [])
        ok[str(s)] = arms.get("A") in ("terminated", "truncated") and all(arms.get(a) in ("terminated", "truncated", "derived_from_A") for a in need)
    return ok


def run():
    v = verify()
    if not v["ok"]:
        sys.exit(f"STOP: verification failed {v}")
    d = json.load(open(INSTR))
    scenes, e_scenes = d["scenes_used_in_order"], set(d["e_scenes"])
    st = state()
    procs = [scenes[i:i + PER_PROC] for i in range(0, len(scenes), PER_PROC)]
    walls = [b["wall_s"] for b in list(st["processes"].values()) + list(st["reruns"].values())]
    for k, sc in enumerate(procs):
        label = f"rcv1_p{k:02d}"
        if label in st["processes"]:
            continue
        bound = max(walls) if walls else FIRST_BOUND_S
        v = verify()
        reason = None if v["ok"] else f"verification {v}"
        if reason is None and DRV.gpu_used_s() + bound > CAP_S:
            reason = "GPU ceiling bound"
        if reason:
            st["stopped"] = {"before": label, "reason": reason, "gpu_h": round(DRV.gpu_used_s() / 3600, 3), "bound_s": bound}
            save(st)
            print("STOP", st["stopped"], flush=True)
            return
        print("start", label, sc, "gpu h", round(DRV.gpu_used_s() / 3600, 3), "footprint", v["footprint_gb"], flush=True)
        wall, rc, cl = run_process(label, plan_for(sc, e_scenes), CLIENT_TIMEOUT_S + 900, "rcv1_process")
        walls.append(wall)
        gs = f"{OUT}/{label}/record/guard_stop.json"
        st["processes"][label] = {"scenes": sc, "wall_s": wall, "exit": rc, "cleanup": cl, "complete": complete(label, sc, e_scenes),
                                  "guard_stop": json.load(open(gs)) if os.path.exists(gs) else None}
        save(st)
        print(label, "wall", wall, "exit", rc, "complete", sum(st["processes"][label]["complete"].values()), "/", len(sc), "gpu h", round(DRV.gpu_used_s() / 3600, 3), flush=True)
    inc = [int(s) for b in st["processes"].values() for s, ok in b["complete"].items() if not ok]
    if inc and "rcv1_rerun" not in st["reruns"]:
        n_eps = len(plan_for(inc, e_scenes))
        bound = min(n_eps * EP_WORST_S + START_S, CLIENT_TIMEOUT_S + 900)
        if DRV.gpu_used_s() + bound > CAP_S or not verify()["ok"]:
            st["stopped"] = {"before": "rcv1_rerun", "reason": "GPU ceiling bound or verification", "incomplete": inc, "gpu_h": round(DRV.gpu_used_s() / 3600, 3)}
            save(st)
            print("STOP", st["stopped"], flush=True)
            return
        wall, rc, cl = run_process("rcv1_rerun", plan_for(inc, e_scenes), CLIENT_TIMEOUT_S + 900, "rcv1_rerun")
        st["reruns"]["rcv1_rerun"] = {"scenes": inc, "wall_s": wall, "exit": rc, "cleanup": cl, "complete": complete("rcv1_rerun", inc, e_scenes)}
    st["stopped"] = {"reason": "all declared processes done", "gpu_h": round(DRV.gpu_used_s() / 3600, 3)}
    save(st)
    print("DONE", st["stopped"], flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify":
        print(json.dumps(verify(), indent=1))
    elif cmd == "instructions":
        instructions()
    elif cmd == "run":
        run()
    elif cmd == "status":
        print(json.dumps({"gpu_h": round(DRV.gpu_used_s() / 3600, 3), "state": state()}, indent=1, default=str))
    else:
        sys.exit(__doc__)
