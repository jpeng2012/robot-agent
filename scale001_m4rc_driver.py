#!/usr/bin/env python3
"""SCALE001-M4-RC-R0 targeted diagnostics driver ($0 API; one simulator at a time; 2 GPU-h stage ceiling).

  python3 scale001_m4rc_driver.py plan       write docs/scale001/m4rc/diagnostic_plan.json (frozen BEFORE any rollout)
  python3 scale001_m4rc_driver.py diag       one simulator process (run_m4rc.sh = run_m4r1.sh with the derived client)
  python3 scale001_m4rc_driver.py status

Inputs are ACQUISITION-SIDE only: the M4-R1 readiness baseline traces (scenes 10700-10749, policy seed 0; the A1
natural items were built from them). Each episode replays the recorded frozen-pi0.5 actions up to a recorded runtime
trigger, then the derived integration (scale001_eval_recorder_m4rc.py) acts live. Diagnostic only: never validation;
no V1 pool, no C1 pool, no fresh pool is touched. Same guards as M4-V1: one-simulator check before (fail closed),
container removal and client exit verified after, wall time booked in a finally block."""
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
DRV.LEDGER, DRV.CAP_S = f"{OUT}/rc_gpu_ledger.jsonl", 2 * 3600
DOCS = f"{R}/docs/scale001/m4rc"
PLAN = f"{DOCS}/diagnostic_plan.json"
MANIFEST = f"{R}/docs/scale001/m4r1/instructions_m4r1.json"
PROVIDER = f"{R}/docs/scale001/m4a1/session/selected/restore_block_stack_v3_1efe54cf8c5d.py"
PROVIDER_SHA = "1efe54cf8c5d28b4256fc6f75da614c1917a33fd6dca5f555316695e1ba4d214"
FROZEN_RECORDER = (f"{R}/scale001_eval_recorder_m4.py", "e5f757fc3bb23980f2ff")
LAUNCHER = f"{S}/run_m4rc.sh"
EP_WORST_S, START_S = 260, 216
BASE = {10700: "base_00/record/ep00_seed10700", 10701: "base_00/record/ep01_seed10701", 10705: "base_00/record/ep05_seed10705",
        10720: "base_02/record/ep00_seed10720"}
# (scene, recorded runtime trigger step used as the replay end, arm, ownership mode, purpose)
CASES = [(10705, 338, "A", None, "reference: frozen pi0.5 continues from the disrupted state (no intervention)"),
         (10705, 338, "F", "restore_only", "legitimate initiation (disrupted, b2 lost at 319); restoration-only handoff; capability releases must not initiate"),
         (10705, 338, "F", "continuation", "restoration followed by explicit internal continuation; termination at task success or provider end"),
         (10720, 334, "F", "restore_only", "second restoration-only case (b2 lost at 320)"),
         (10720, 334, "F", "continuation", "second continuation case"),
         (10700, 346, "F", "continuation", "intact stack at a pi0.5-release trigger: abstention outside active recovery, no continuation after abstain"),
         (10701, 830, "F", "continuation", "disrupted late (lost 740) with 370 steps left: v3 abstained on the matching acquisition item (perception-related abstention)")]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def plan():
    if os.path.exists(PLAN):
        sys.exit(f"{PLAN} exists (frozen before the rollout)")
    entries = [{"env_seed": s, "policy_seed": 0, "rollout": 1, "arm": arm, **({"capability": PROVIDER, "ownership": mode} if arm == "F" else {}),
                "replay": {"steps": f"{OUT}/{BASE[s]}/steps.jsonl", "until": t}} for s, t, arm, mode, _ in CASES]
    doc = {"id": "SCALE001-M4-RC-R0 targeted diagnostic plan (frozen before any RC-R0 rollout)", "date": "2026-12-05",
           "inputs": "M4-R1 readiness baseline traces (acquisition side; A1 natural items rdy/10701, rdy/10705, rdy/10720 and intact rdy/10700 derive from them): IN-SAMPLE for v3, diagnostic only",
           "provider": {"path": PROVIDER, "sha256": PROVIDER_SHA, "modified": False},
           "harness": {"client": "scale001_eval_recorder_m4rc.py (derived; imports frozen scale001_eval_recorder_m4.py)", "launcher": "run_m4rc.sh (copy of run_m4r1.sh, client path only)"},
           "cases": [{"scene": s, "replay_until": t, "arm": arm, "ownership": mode, "purpose": why} for s, t, arm, mode, why in CASES],
           "plan_entries": entries,
           "engineering_checks_declared": [
               "no external initiation from a gripper opening executed by the capability (ownership.jsonl internal events vs trigger candidates)",
               "at most 2 provider invocations per episode; at most 1 internal continuation; a continuation only after a provider 'completed' end",
               "no pi0.5 action between the end of an invocation and its continuation (steps.jsonl sources contiguous)",
               "after every recovery_closed with a handoff, the next executed action is a policy action (handoff integrity)",
               "every invocation has an end reason; 0 rejected chunks expected; commanded TCP z >= 0.745 m (validator); measured TCP and base displacement reported offline",
               "episode ends by environment (terminated / truncated); simulator removed and time booked"],
           "outcome_use": "outcomes are reported per case as diagnostics; no rate, no gate, no validation claim; nothing is re-run on outcome",
           "budget": {"stage_gpu_h": 2.0, "this_process_bound_s": len(CASES) * EP_WORST_S + START_S}}
    json.dump(doc, open(PLAN, "w"), indent=1)
    print(json.dumps({"cases": doc["cases"], "budget": doc["budget"]}, indent=1))


def run_process(label, entries, timeout_s, kind):
    why = SG.busy() or DRV._fits(timeout_s)
    if why:
        sys.exit(f"STOP before {label}: {why}")
    if os.path.exists(f"{OUT}/{label}"):
        sys.exit(f"STOP: {OUT}/{label} exists; labels are never reused")
    t0 = time.time()
    used = DRV.gpu_used_s()
    o = f"{OUT}/{label}"
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC")}, "MANIFEST": MANIFEST,
           "M1B2_DEADLINE": str(t0 + min(DRV.CAP_S - used, 5400) - EP_WORST_S), "M1B2_DISK_FLOOR_BYTES": str(int(20e9)),
           "M1B2_MEM_FLOOR_KB": str(4 * 1024 * 1024), "M1B2_INTEGRITY": "0", "M1B2B_PLAN": json.dumps(entries),
           "M3_CFG": json.dumps({**CFG, "priv_dir": f"{o}/privileged", "rt_dir": f"{o}/rt", "cap_work_dir": f"{o}/cap", "capability_source": PROVIDER})}
    rc, cleanup = None, {}
    p = subprocess.Popen([LAUNCHER, label, TASK, str(entries[0]["env_seed"]), str(len(entries))], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, start_new_session=True)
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
        sys.exit(f"STOP after {label}: simulator cleanup failed {cleanup}")
    return wall, rc, cleanup


def diag():
    assert sha(PROVIDER) == PROVIDER_SHA, "provider hash"
    assert sha(FROZEN_RECORDER[0]).startswith(FROZEN_RECORDER[1]), "frozen recorder changed"
    doc = json.load(open(PLAN))
    entries = doc["plan_entries"]
    wall, rc, cl = run_process("rc_diag01", entries, doc["budget"]["this_process_bound_s"] + 900, "rc_diagnostic")
    res = {"label": "rc_diag01", "wall_s": wall, "exit": rc, "cleanup": cl, "gpu_h_stage": round(DRV.gpu_used_s() / 3600, 3)}
    json.dump(res, open(f"{DOCS}/diagnostic_run.json", "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "plan":
        plan()
    elif cmd == "diag":
        diag()
    elif cmd == "status":
        print(json.dumps({"gpu_h_stage": round(DRV.gpu_used_s() / 3600, 3), "cap_h": DRV.CAP_S / 3600, "busy": SG.busy(), "footprint_gb": round(DRV.footprint_gb(), 2)}))
    else:
        sys.exit(__doc__)
