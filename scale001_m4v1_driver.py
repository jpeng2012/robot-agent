#!/usr/bin/env python3
"""SCALE001-M4-V1 development validation driver ($0 API; one simulator at a time; 8 GPU-h stage ceiling).

  python3 scale001_m4v1_driver.py verify          provider hash, frozen protocol / amendment hashes, budget state
  policy-venv/bin/python scale001_m4v1_driver.py hostsmoke
                                                  real-host infrastructure smoke on ACQUISITION-SIDE items only: tool-host
                                                  score of the frozen v3 on 2 acquisition items (normal path), a second
                                                  score with an induced simulator kill (failure path) during which a third
                                                  score must be refused (one simulator), real disk-guard values, sandbox
                                                  self-test
  python3 scale001_m4v1_driver.py recsmoke        recorder-path smoke (arm F, frozen v3) on acquisition-side dev trace 3111:
                                                  the recorded actions are replayed to the trigger at step 329, the provider
                                                  acts, the episode ends 20 steps after it returns control
  python3 scale001_m4v1_driver.py instructions    frozen instruction generator for the V1 pool (amendment 1, AM1.4)
  python3 scale001_m4v1_driver.py run             the frozen V1 batches (evaluation protocol + amendment 1)
  python3 scale001_m4v1_driver.py status

Frozen protocol: docs/scale001/m4r1/evaluation_protocol.json + docs/scale001/m4a1/protocol_amendment_1.json.
Arms per (scene, policy seed), in ONE process and in this order: A (pi0.5), B = recorder arm R (runtime-triggered queue
clear), C = recorder arm F (runtime-triggered frozen v3). B and C use "derive_if_no_trigger" (an arm that cannot act is
identical to A and is not re-simulated). Scenes 10350-10379 in ascending order, policy seeds 0 and 1, 5 scenes x 2 seeds
per batch. Before each batch (AM1.3): stop if the stage ledger + the largest batch wall so far (first: 10 x 3 x 233 s +
216 s) would exceed 8 GPU-h. A (scene, seed) whose triplet did not complete for an infrastructure reason (process exit,
timeout, per-episode guard) is rerun ONCE with all arms in a fresh process after the declared batches, if the budget
allows; manipulation outcomes are never rerun. Every process: one-simulator check before (fail closed), container
removal and client exit verified after, wall time booked in a finally block (scale001_m4_simguard.py)."""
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
LEDGER = f"{OUT}/v1_gpu_ledger.jsonl"
STATE = f"{OUT}/v1_state.json"
DRV.LEDGER, DRV.CAP_S = LEDGER, 8 * 3600                     # the M4-R1 helpers now book and check the V1 stage ledger
CAP_S = DRV.CAP_S
DOCS = f"{R}/docs/scale001/m4v1"
INSTR = f"{DOCS}/instructions_v1.json"
SMOKE_INSTR = f"{DOCS}/instructions_smoke_3111.json"
PROVIDER = f"{R}/docs/scale001/m4a1/session/selected/restore_block_stack_v3_1efe54cf8c5d.py"
PROVIDER_SHA = "1efe54cf8c5d28b4256fc6f75da614c1917a33fd6dca5f555316695e1ba4d214"
PROTOCOL = (f"{R}/docs/scale001/m4r1/evaluation_protocol.json", "783682dfc857e3a3adc96788eee82f2123de12440e218a7ae647c64861120a5d")
AMENDMENT = f"{R}/docs/scale001/m4a1/protocol_amendment_1.json"
SCENES, SEEDS, SCENES_PER_BATCH = list(range(10350, 10380)), [0, 1], 5
EP_WORST_S, START_S, CLIENT_TIMEOUT_S = 233, 216, 5400        # measured M4-R1 maxima; run_m4r1.sh client timeout
FIRST_BATCH_BOUND_S = 10 * 3 * EP_WORST_S + START_S            # AM1.3
DISK_PEAK_GB = 1.0


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def verify():
    out = {"provider_sha256": sha(PROVIDER), "provider_ok": sha(PROVIDER) == PROVIDER_SHA, "protocol_ok": sha(PROTOCOL[0]) == PROTOCOL[1],
           "amendment_sha256": sha(AMENDMENT), "amendment_original_sha_matches": json.load(open(AMENDMENT))["original_protocol_sha256"] == PROTOCOL[1],
           "gpu_h_used": round(DRV.gpu_used_s() / 3600, 3), "cap_h": CAP_S / 3600, "footprint_gb": round(DRV.footprint_gb(), 2),
           "free_gb": round(os.statvfs(OUT).f_bavail * os.statvfs(OUT).f_frsize / 1e9, 1), "simulator_busy": SG.busy()}
    out["ok"] = out["provider_ok"] and out["protocol_ok"] and out["amendment_original_sha_matches"] and out["simulator_busy"] is None
    return out


def _disk_refusal():
    free = os.statvfs(OUT).f_bavail * os.statvfs(OUT).f_frsize / 1e9
    fp = DRV.footprint_gb()
    if fp + DISK_PEAK_GB > 45.0 or free - DISK_PEAK_GB < 20.0:
        return f"disk guard: footprint {fp:.2f} GB (+{DISK_PEAK_GB}) vs 45 GB ceiling, free {free:.1f} GB vs 20 GB margin"
    return None


def run_process(label, plan, manifest, cfg_extra, timeout_s, kind):
    """One simulator + harness process through the frozen launcher (run_m4r1.sh). Fails closed before; verifies cleanup
    after; books the wall time whatever happens."""
    why = SG.busy() or _disk_refusal()
    if why:
        sys.exit(f"STOP before {label}: {why}")
    if os.path.exists(f"{OUT}/{label}"):
        sys.exit(f"STOP: {OUT}/{label} exists; labels are never reused")
    t0 = time.time()
    used = DRV.gpu_used_s()
    o = f"{OUT}/{label}"
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "MANIFEST": manifest,
           "M1B2_DEADLINE": str(t0 + min(CAP_S - used, CLIENT_TIMEOUT_S) - EP_WORST_S),   # no episode starts that could outlive the budget or the client timeout
           "M1B2_DISK_FLOOR_BYTES": str(int(20e9)), "M1B2_MEM_FLOOR_KB": str(4 * 1024 * 1024), "M1B2_INTEGRITY": "0", "M1B2B_PLAN": json.dumps(plan),
           "M3_CFG": json.dumps({**CFG, "priv_dir": f"{o}/privileged", "rt_dir": f"{o}/rt", "cap_work_dir": f"{o}/cap", **cfg_extra})}
    rc, cleanup = None, {}
    p = subprocess.Popen([f"{S}/run_m4r1.sh", label, TASK, str(plan[0]["env_seed"]), str(len(plan))], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, start_new_session=True)
    try:
        p.communicate(timeout=timeout_s)
        rc = p.returncode
    except BaseException as e:  # noqa: BLE001  (timeout, interrupt): stop the whole launcher process group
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


def episodes(label):
    return DRV._episodes(label)


# ------------------------------------------------------------------ smoke tests

def hostsmoke():
    """Policy environment (numpy): the tool host's scoring path, normal and induced failure, on ACQUISITION items."""
    import threading
    import scale001_m4r1_toolhost as TH
    import scale001_m4r1_scorer as SCR
    assert sha(PROVIDER) == PROVIDER_SHA
    why = SG.busy()
    if why:
        sys.exit(why)
    items = json.load(open(f"{OUT}/items/items_acq.json"))["items"]
    pick = [i for i in items if i["id"] in ("dev/3111/2fa75b/natural_disrupted", "dev/3111/7a27ef/intact")]
    sub = f"{OUT}/v1smoke_items.json"
    json.dump({"rule": "M4-V1 host smoke: 2 acquisition items (acq/n01, acq/i01)", "items": pick}, open(sub, "w"))
    TH.ITEMS = __import__("pathlib").Path(sub)
    TH.GPU_CAP_H = CAP_S / 3600
    res = {"items": [i["opaque"] for i in pick], "disk_guard_real": TH._disk_refusal(), "footprint_gb": round(DRV.footprint_gb(), 2)}
    n0 = len(open(LEDGER).readlines()) if os.path.exists(LEDGER) else 0
    r1 = TH.score(PROVIDER, "v1smoke_normal")
    d1 = SCR.OUT / "v1smoke_normal"
    res["normal"] = {"detail": r1["detail"], "result": r1["result"] and {k: r1["result"][k] for k in ("criteria", "harness_error", "outcomes")},
                     "compaction": json.load(open(d1 / "compaction.json")), "obs_left": sorted(os.listdir(d1 / "obs")), "busy_after": SG.busy()}
    seen = {}

    def killer():
        name, obs = "scale001-m4r1-scn-v1smoke_kill", SCR.OUT / "v1smoke_kill" / "obs"
        t = time.time()
        while time.time() - t < 600 and not (obs.exists() and any(f.startswith("s") for f in os.listdir(obs))):
            time.sleep(0.5)
        seen["busy_while_running"] = SG.busy()
        r = TH.score(PROVIDER, "v1smoke_refused")                     # must be refused: one simulator at a time
        seen["second_score"] = r["detail"]
        seen["second_score_started"] = (SCR.OUT / "v1smoke_refused").exists()
        seen["kill"] = subprocess.run(["docker", "kill", name], capture_output=True, text=True).returncode
    th = threading.Thread(target=killer)
    th.start()
    r2 = TH.score(PROVIDER, "v1smoke_kill")
    th.join()
    d2 = SCR.OUT / "v1smoke_kill"
    res["induced_failure"] = {**seen, "detail": r2["detail"], "harness_error": r2["result"] and r2["result"]["harness_error"],
                              "compaction": json.load(open(d2 / "compaction.json")) if (d2 / "compaction.json").exists() else None, "busy_after": SG.busy(),
                              "containers_after": SG._containers()}
    res["ledger_entries"] = [json.loads(l) for l in open(LEDGER).readlines()[n0:]]
    work = f"{OUT}/v1smoke_selftest"
    os.makedirs(work, exist_ok=True)
    st = subprocess.run([sys.executable, f"{R}/scale001_m3_runtime.py", "selftest", work], capture_output=True, text=True, timeout=600,
                        env={k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")})
    res["sandbox_selftest"] = {"exit": st.returncode, "result": json.load(open(f"{work}/selftest.json")) if os.path.exists(f"{work}/selftest.json") else st.stderr[-800:]}
    os.makedirs(DOCS, exist_ok=True)
    json.dump(res, open(f"{DOCS}/host_smoke.json", "w"), indent=1, default=str)
    print(json.dumps(res, default=str)[:3000])


def recsmoke():
    assert sha(PROVIDER) == PROVIDER_SHA
    src = f"{S}/out/m1b2b/b2b_stack_blocks_three/record/ep00_seed3111/steps.jsonl"
    plan = [{"env_seed": 3111, "policy_seed": 2591594378, "rollout": 1, "arm": "F", "capability": PROVIDER, "replay": {"steps": src, "until": 329}, "stop_after_capability": 20}]
    wall, rc, cl = run_process("v1smoke_rec", plan, SMOKE_INSTR, {"capability_source": PROVIDER}, 1800, "smoke")
    eps = episodes("v1smoke_rec")
    res = {"wall_s": wall, "exit": rc, "cleanup": cl, "episodes": [{k: e.get(k) for k in ("steps", "closed_by", "interventions", "capability", "trigger_candidates")} for e in eps]}
    json.dump(res, open(f"{DOCS}/recorder_smoke.json", "w"), indent=1, default=str)
    print(json.dumps(res, default=str)[:3000])


# ------------------------------------------------------------------ V1

def instructions():
    if os.path.exists(INSTR):
        sys.exit(f"{INSTR} exists (generated once, before the first rollout)")
    why = DRV._fits(40 + 25 * len(SCENES)) or SG.busy()
    if why:
        sys.exit(why)
    tmp = f"{OUT}/v1_instructions_tmp"
    os.makedirs(tmp, exist_ok=True)
    os.chmod(tmp, 0o777)
    t = time.time()
    try:
        p = subprocess.run(["docker", "run", "--rm", "--name", "scale001-m4v1-instructions", "--network", "none", "--shm-size", "4g", *DRV.GPU_DOCKER,
                            "-v", f"{R}/scale001_m1b_instructions.py:/m4/gen.py:ro", "-v", f"{tmp}:/out", "lerobot-sim-robotwin:m0-cu128", "python", "/m4/gen.py",
                            "instructions", "/out/instr.json", TASK, ",".join(map(str, SCENES))], capture_output=True, text=True, timeout=1800,
                           env={k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")})
    finally:
        SG.ensure_removed("scale001-m4v1-instructions")
        DRV.ledger_add("v1_instructions", round(time.time() - t, 1), "instructions")
    DRV._chown(tmp)
    if p.returncode != 0 or not os.path.exists(f"{tmp}/instr.json"):
        sys.exit(f"generator failed rc={p.returncode}: {p.stderr[-800:]}")
    d = json.load(open(f"{tmp}/instr.json"))
    d["note"] = "SCALE001-M4-V1 development pool 10350-10379, generated by the frozen scale001_m1b_instructions.py before the first V1 rollout (amendment 1, AM1.4)"
    d["sha256_of_pairs"] = hashlib.sha256(json.dumps(d["pairs"], sort_keys=True).encode()).hexdigest()
    json.dump(d, open(INSTR, "w"), indent=1)
    bad = {k: v.get("error") for k, v in d["pairs"].items() if v.get("instruction") is None}
    print(json.dumps({"n": len(d["pairs"]), "failed": bad, "sha256_of_pairs": d["sha256_of_pairs"], "wall_s": round(time.time() - t, 1)}))


def state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {"batches": {}, "reruns": {}, "stopped": None}


def save(st):
    json.dump(st, open(STATE, "w"), indent=1)


def plan_for(pairs):
    plan = []
    for s, ps in pairs:
        plan += [{"env_seed": s, "policy_seed": ps, "rollout": 1, "arm": "A"},
                 {"env_seed": s, "policy_seed": ps, "rollout": 2, "arm": "R", "derive_if_no_trigger": True},
                 {"env_seed": s, "policy_seed": ps, "rollout": 3, "arm": "F", "derive_if_no_trigger": True}]
    return plan


def triplets(label, pairs):
    """(scene, seed) -> complete? (every arm closed by the environment or derived from A)."""
    eps = episodes(label)
    ok = {}
    for s, ps in pairs:
        arms = {e["plan"]["arm"]: e["closed_by"] for e in eps if e["plan"]["env_seed"] == s and e["plan"]["policy_seed"] == ps}
        ok[f"{s}/{ps}"] = arms.get("A") in ("terminated", "truncated") and all(arms.get(a) in ("terminated", "truncated", "derived_from_A") for a in ("R", "F"))
    return ok


def run():
    v = verify()
    if not v["ok"]:
        sys.exit(f"STOP: verification failed {v}")
    if not os.path.exists(INSTR):
        sys.exit("instructions first")
    st = state()
    batches = [[(s, ps) for s in SCENES[i:i + SCENES_PER_BATCH] for ps in SEEDS] for i in range(0, len(SCENES), SCENES_PER_BATCH)]
    walls = [b["wall_s"] for b in list(st["batches"].values()) + list(st["reruns"].values())]
    todo = [(f"v1_b{k:02d}", b, False) for k, b in enumerate(batches) if f"v1_b{k:02d}" not in st["batches"]]
    for label, pairs, _ in todo:
        bound = max(walls) if walls else FIRST_BATCH_BOUND_S
        if DRV.gpu_used_s() + bound > CAP_S or sha(PROVIDER) != PROVIDER_SHA:
            st["stopped"] = {"before": label, "reason": "AM1.3 budget bound" if sha(PROVIDER) == PROVIDER_SHA else "provider hash", "gpu_h": round(DRV.gpu_used_s() / 3600, 3),
                             "bound_s": bound}
            save(st)
            print("STOP", st["stopped"], flush=True)
            return
        print("start", label, pairs, "gpu h", round(DRV.gpu_used_s() / 3600, 3), flush=True)
        wall, rc, cl = run_process(label, plan_for(pairs), INSTR, {"capability_source": PROVIDER}, CLIENT_TIMEOUT_S + 900, "v1_batch")
        walls.append(wall)
        gs = f"{OUT}/{label}/record/guard_stop.json"
        st["batches"][label] = {"pairs": pairs, "wall_s": wall, "exit": rc, "cleanup": cl, "complete": triplets(label, pairs),
                                "guard_stop": json.load(open(gs)) if os.path.exists(gs) else None}
        save(st)
        print(label, "wall", wall, "exit", rc, "complete", sum(st["batches"][label]["complete"].values()), "/", len(pairs), "gpu h", round(DRV.gpu_used_s() / 3600, 3), flush=True)
    inc = [tuple(map(int, k.split("/"))) for b in st["batches"].values() for k, ok in b["complete"].items() if not ok]
    if inc and "v1_rerun" not in st["reruns"]:
        bound = len(inc) * 3 * EP_WORST_S + START_S
        if DRV.gpu_used_s() + bound > CAP_S:
            st["stopped"] = {"before": "v1_rerun", "reason": "AM1.3 budget bound", "incomplete": inc, "gpu_h": round(DRV.gpu_used_s() / 3600, 3)}
            save(st)
            print("STOP", st["stopped"], flush=True)
            return
        wall, rc, cl = run_process("v1_rerun", plan_for(inc), INSTR, {"capability_source": PROVIDER}, CLIENT_TIMEOUT_S + 900, "v1_rerun")
        st["reruns"]["v1_rerun"] = {"pairs": inc, "wall_s": wall, "exit": rc, "cleanup": cl, "complete": triplets("v1_rerun", inc)}
    st["stopped"] = {"reason": "all declared batches done", "gpu_h": round(DRV.gpu_used_s() / 3600, 3)}
    save(st)
    print("DONE", st["stopped"], flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "verify":
        print(json.dumps(verify(), indent=1))
    elif cmd == "hostsmoke":
        hostsmoke()
    elif cmd == "recsmoke":
        recsmoke()
    elif cmd == "instructions":
        instructions()
    elif cmd == "run":
        run()
    elif cmd == "status":
        print(json.dumps({"gpu_h": round(DRV.gpu_used_s() / 3600, 3), "state": state()}, indent=1, default=str))
    else:
        sys.exit(__doc__)
