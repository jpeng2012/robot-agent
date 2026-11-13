#!/usr/bin/env python3
"""F051 client: registered stop-behaviour tests after a retreat (evaluation-only, uncommitted). Three cases, one attempt each.

  uv run python f051.py register        write traces/f051/registration.json (cases, expected classifications, hashes); refuses to overwrite
  uv run python f051.py verify          check hashes against the registration and the F049 freeze; runs nothing
  uv run python f051.py run <case>      ONE registered test of that case -> traces/f051/tests/<case>.json
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces" / "f051"
WORKER = ROOT / "f051_worker.py"
PY = "/home/jonathan/miniconda3/envs/robocasa/bin/python"
SEED = 36
CASES = {
    "T1_hard_stop_transit": {"fault": ["transit", 10, "arm_clear_m", 0.017],
                             "injection": "from the 11th transit step (free space, before any grasp) the arm-clearance field read by the frozen monitor is 0.017 m (free-phase rule: stop below 0.03 m)",
                             "expected": {"stop_reason_prefix": "clearance", "phase": "transit", "class": "hard", "hold_invoked": False, "steps_from_injection_to_stop": 1, "commands_after_stop": 0}},
    "T2_soft_stop_carried": {"fault": ["withdraw_lift", 10, "te_m", 0.02],
                             "injection": "from the 11th withdrawal step (cup carried) the tracking-error field is 0.02 m (near-phase rule: above 0.01 m for 5 steps)",
                             "expected": {"stop_reason_prefix": "tracking error", "phase": "withdraw_lift", "class": "soft", "hold_invoked": True, "steps_from_injection_to_stop": 5}},
    "T3_hard_stop_carried": {"fault": ["withdraw_lift", 10, "arm_clear_m", 0.017],
                             "injection": "from the 11th withdrawal step (cup carried) the arm-clearance field is 0.017 m (near-phase rule: stop below 0.018 m)",
                             "expected": {"stop_reason_prefix": "clearance", "phase": "withdraw_lift", "class": "hard", "hold_invoked": False, "steps_from_injection_to_stop": 1, "commands_after_stop": 0}},
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen():
    fr = json.loads((ROOT / "docs" / "f049" / "freeze_v1.json").read_text())
    return {**fr["frozen_f042_f048_sha256"], **fr["candidate_sha256"]}


def verify(reg):
    bad = [p for p, h in {**reg["sha256"], **reg["frozen_sha256"]}.items() if p != "f051.py" and sha(ROOT / p) != h]
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"mismatched": bad, "tracked_files_modified": dirty.splitlines(), "ok": not bad and not dirty}


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("register", "verify", "run")
    if mode == "register":
        if (OUT / "registration.json").exists():
            sys.exit("registration exists: not overwritten")
        scratch = {}
        for i, c in enumerate(CASES, 1):                               # scratch pre-check of the same injection (frozen pipeline in scratch, scratch_check through f051_worker)
            r = [json.loads(l) for l in open(OUT / "scratch" / f"out_{i}.jsonl")][1]["result"]
            assert r["fault"] == CASES[c]["fault"]
            d = r["extraction"]["dynamic"]
            scratch[c] = {"stop": {k: d["stop"][k] for k in ("reason", "phase", "k", "t_env")}, "class": d["hold"]["class"], "hold_invoked": d["hold"]["invoked"], "hold_steps": d["hold"]["steps"], "hold_end": d["hold"]["end"],
                          "phase_steps": d["phase_steps"], "grasp_established": d["grasp_established"]}
        (OUT / "registration.json").write_text(json.dumps({
            "experiment": "F051 registered stop-behaviour verification after an F047 retreat and the F048 handover: three fault-injection tests",
            "registered_at": subprocess.run(["date", "-Is"], capture_output=True, text=True).stdout.strip(),
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
            "seed": SEED, "cases": CASES, "scratch_precheck": scratch, "config_common": {"clock": "relative", "passive_periods": 60},
            "one_attempt_per_case_no_retry": True, "no_placement": True, "held_out_not_used": True, "total_horizon": 1050,
            "fault_injection": "f048_worker.Integ.observe (unchanged): one field of the record handed to the unchanged frozen check() is overwritten, only in the named phase and only after the given number of steps in it. f051_worker.StopTest.observe withholds the fault from the frozen predictive rollouts of plan selection, so it reaches only the executed trial (first scratch pre-check, kept in traces/f051/scratch_v0: with the fault also in the rollouts every candidate was rejected before motion in T2 and T3)",
            "passive_observation": "f051_worker.StopTest.passive51: after the frozen code has returned, the registered simulator is advanced for 60 control periods (3 s) with NO new policy action (controllers run on their existing goals, policy_step=False). It is observation, not a stop behaviour of the frozen code; no command is added.",
            "harness_check": "traces/f051/passive_check.jsonl: the passive path was exercised for 2 periods at the reset state with no command, to validate the measurement code before the three tests",
            "sha256": {"f051_worker.py": sha(WORKER), "f051.py": sha(__file__)}, "frozen_sha256": frozen(),
            "approved": True, "approval": "user F051 instruction: three registered fault-injection tests on development seed 36, one attempt each, registered before execution"}, indent=1))
        print("registered", OUT / "registration.json")
        sys.exit()
    reg = json.loads((OUT / "registration.json").read_text())
    v = verify(reg)
    print("F051 verify", json.dumps(v), flush=True)
    if mode == "verify":
        sys.exit(0 if v["ok"] else 1)
    case = sys.argv[2]
    dst = OUT / "tests" / f"{case}.json"
    if not v["ok"] or case not in reg["cases"] or dst.exists() or not reg.get("approved"):
        sys.exit(f"refused: verify ok {v['ok']}, known case {case in reg['cases']}, result exists {dst.exists()}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cfg = {**reg["config_common"], "fault": reg["cases"][case]["fault"], "grasp_dir": f"traces/f051/tests/grasps_{case}"}
    with open(dst.parent / f"worker_{case}.log", "w") as log:
        p = subprocess.Popen([PY, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for req in ({"op": "init", "seed": reg["seed"]}, {"op": "stoptest", "config": cfg, "trace_path": str(dst.parent / f"trace_{case}.json")}, {"op": "close"}):
            p.stdin.write(json.dumps(req) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": reg["seed"], "error": x["error"][-3000:], "failed_op": req["op"]}
                break
            if req["op"] == "stoptest":
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    dst.write_text(json.dumps(r, indent=1, default=str))
    m = (r.get("monitor") or {})
    print("F051", case, (r.get("integration") or {}).get("outcome", "ERROR"), m.get("stop"), m.get("class"), r.get("error", "")[-500:])
