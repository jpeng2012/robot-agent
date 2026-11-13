#!/usr/bin/env python3
"""F048 client: registered retreat-to-extraction integration check (evaluation-only, uncommitted). One attempt, no retry, no placement.

  uv run python f048.py register     write traces/f048/registration.json ("approved": false); refuses to overwrite
  uv run python f048.py verify       check all hashes against the registration and the F047 freeze; runs nothing
  uv run python f048.py run          ONE registered attempt on the registered seed -> traces/f048/integration/seed_N.json

`run` refuses unless every hash matches, the registration carries "approved": true, and no result exists.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces" / "f048"
WORKER = ROOT / "f048_worker.py"
PY = "/home/jonathan/miniconda3/envs/robocasa/bin/python"
SEED, CLOCK = 36, "relative"
F047 = ["f047_worker.py", "f047.py", "f047_reg_worker.py", "f047_bringup.py", "f047_eval_worker.py", "f047_eval.py"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def verify(reg):
    fr = json.loads((ROOT / "docs" / "f047" / "freeze_v1.json").read_text())
    bad = [p for p, h in {**reg["sha256"], **reg["frozen_sha256"]}.items() if sha(ROOT / p) != h]
    bad += [p for p, h in {**fr["candidate_sha256"], **fr["frozen_f042_f046_sha256"]}.items() if sha(ROOT / p) != h]
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"mismatched": sorted(set(bad)), "tracked_files_modified": dirty.splitlines(), "ok": not bad and not dirty}


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("register", "verify", "run", "register_stoptests", "run_stoptest")
    if mode == "register":
        if (OUT / "registration.json").exists():
            sys.exit("registration exists: not overwritten")
        fr = json.loads((ROOT / "docs" / "f047" / "freeze_v1.json").read_text())
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "registration.json").write_text(json.dumps({
            "experiment": "F048 registered retreat-to-extraction integration check: frozen F047 retreat, then frozen F046 extraction, registered environment",
            "registered_at": subprocess.run(["date", "-Is"], capture_output=True, text=True).stdout.strip(),
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
            "seed": SEED, "config": {"clock": CLOCK, "grasp_dir": "traces/f048/integration/grasps"}, "one_attempt_no_retry": True, "no_placement": True, "held_out_not_used": True,
            "adapter": "f048_worker.SinceHandover: the frozen code sees an environment whose step counter counts from the handover (affects the frozen trial() check `int(env.timestep) == 0`, the extraction-local horizon checks and the trace timestamps); the true counter, retreat and settle included, is held to the frozen 1,050-step horizon by SinceHandover.step",
            "handover_gate": "f048_worker.Integ.begin: after the frozen preflight and the frozen begin(), before any extraction action - qpos, qvel, act, ctrl, time and mocap state must equal the planning snapshot; the base-drift reference must be the observed settled pose (within 1 micrometre); monitors must read the live state; the true counter must be unchanged since handover. Any failure aborts before motion.",
            "previous_registration": "traces/f048/registration_unapproved_v1.json (wrapper before the handover gate: traces/f048/f048_worker_unapproved_v1.py.txt)",
            "sha256": {"f048_worker.py": sha(WORKER), "f048.py": sha(__file__), **{p: sha(ROOT / p) for p in F047}}, "frozen_sha256": fr["frozen_f042_f046_sha256"],
            "scratch_reference": "traces/f047/r3_downstream/seed_36.json (retreat 93 steps, extraction 543 steps)", "pre_motion_checks": "traces/f048/scratch_check",
            "approved": False, "approval_note": "set to true only after explicit user approval of the registered attempt with this adapter"}, indent=1))
        print("registered", OUT / "registration.json")
        sys.exit()
    if mode in ("register_stoptests", "run_stoptest"):
        SREG = OUT / "stoptests_registration.json"
        fault = ["transit", 10, "te_m", 0.05]
        CASES = {"A_monitor_stop": {"clock": CLOCK, "grasp_dir": "traces/f048/stoptests/grasps_A", "fault": fault},
                 "B_horizon_in_hold": {"clock": CLOCK, "grasp_dir": "traces/f048/stoptests/grasps_B", "fault": fault, "test_total_horizon": 121}}
        if mode == "register_stoptests":
            if SREG.exists():
                sys.exit("stop-test registration exists: not overwritten")
            fr = json.loads((ROOT / "docs" / "f047" / "freeze_v1.json").read_text())
            SREG.write_text(json.dumps({
                "experiment": "F048 control-flow tests after a registered retreat: (A) injected fault -> frozen monitor stop and latched hold; (B) the same with the total horizon reached during the latched hold",
                "registered_at": subprocess.run(["date", "-Is"], capture_output=True, text=True).stdout.strip(), "seed": SEED, "cases": CASES, "one_attempt_per_case_no_retry": True, "no_placement": True,
                "fault_injection": "f048_worker.Integ.observe: from the 11th transit step the tracking-error field of the record read by the UNCHANGED frozen check() is set to 0.05 m (free-phase limit 0.03 m for 10 steps). The frozen fault facility cannot be used: it asserts scratch mode.",
                "horizon": "f048_worker.Integ.begin gives the frozen horizon setter the remaining budget (total minus retreat and settle steps), so the frozen step and latched-hold horizon exits act on the true total; SinceHandover.step remains as a backstop. Case B lowers the total to 121 (93 retreat + 20 steps to the stop + 8 hold steps) as a test parameter; the limit is only ever tightened.",
                "expected_from_scratch": "traces/f048/scratch_check_fault: stop 'tracking error > 0.03 m for 10 steps' at transit step 20, soft class, latched hold of 20 steps, stabilised",
                "sha256": {"f048_worker.py": sha(WORKER), "f048.py": sha(__file__), **{p: sha(ROOT / p) for p in F047}}, "frozen_sha256": fr["frozen_f042_f046_sha256"],
                "previous": "traces/f048/registration.json (seed-36 integration; wrapper at that time: traces/f048/f048_worker_integration_v2.py.txt)",
                "approved": True, "approval": "user F048 review decision: Task 1 (post-retreat monitor stop) and Task 2 (global horizon during latched hold), development seed, registered before execution"}, indent=1))
            print("registered", SREG)
            sys.exit()
        sreg = json.loads(SREG.read_text())
        case = sys.argv[2]
        fr = json.loads((ROOT / "docs" / "f047" / "freeze_v1.json").read_text())
        bad = [p for p, h in {**sreg["sha256"], **sreg["frozen_sha256"], **fr["candidate_sha256"]}.items() if p != "f048.py" and sha(ROOT / p) != h]
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        dst = OUT / "stoptests" / f"case_{case}.json"
        if bad or dirty or case not in sreg["cases"] or dst.exists() or not sreg.get("approved"):
            sys.exit(f"refused: mismatched {bad}, modified tracked files {bool(dirty)}, known case {case in sreg['cases']}, result exists {dst.exists()}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst.parent / f"worker_{case}.log", "w") as log:
            p = subprocess.Popen([PY, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
            r = None
            for req in ({"op": "init", "seed": sreg["seed"]}, {"op": "integrate", "config": sreg["cases"][case], "trace_path": str(dst.parent / f"trace_{case}.json")}, {"op": "close"}):
                p.stdin.write(json.dumps(req) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
                x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
                if not x["ok"]:
                    r = {"seed": sreg["seed"], "error": x["error"][-3000:], "failed_op": req["op"]}
                    break
                if req["op"] == "integrate":
                    r = x["result"]
            try:
                p.stdin.close()
                p.wait(timeout=60)
            except Exception:
                p.kill()
        dst.write_text(json.dumps(r, indent=1, default=str))
        print("F048 stop test", case, r.get("outcome", "ERROR"), r.get("env_timestep"), r.get("error", "")[-500:])
        sys.exit()
    reg = json.loads((OUT / "registration.json").read_text())
    v = verify(reg)
    print("F048 verify", json.dumps(v), flush=True)
    if mode == "verify":
        sys.exit(0 if v["ok"] else 1)
    if not v["ok"]:
        sys.exit("hashes differ from the registration or tracked files are modified: nothing run")
    if reg.get("approved") is not True:
        sys.exit("registration is not approved: nothing run")
    d = OUT / "integration"
    if (d / f"seed_{reg['seed']}.json").exists():
        sys.exit("a result exists: one attempt, nothing run")
    d.mkdir(parents=True, exist_ok=True)
    s = reg["seed"]
    with open(d / f"worker_{s}.log", "w") as log:
        p = subprocess.Popen([PY, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for req in ({"op": "init", "seed": s}, {"op": "integrate", "config": reg["config"], "trace_path": str(d / f"trace_{s}.json")}, {"op": "close"}):
            p.stdin.write(json.dumps(req) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": s, "error": x["error"][-3000:], "failed_op": req["op"]}
                break
            if req["op"] == "integrate":
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    (d / f"seed_{s}.json").write_text(json.dumps(r, indent=1, default=str))
    print("F048", s, r.get("outcome", "ERROR"), r.get("env_timestep"), r.get("error", "")[-500:])
