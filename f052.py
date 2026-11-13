#!/usr/bin/env python3
"""F052 client: scratch-only protective-stop experiment (evaluation-only, uncommitted). Two cases, one run each.

  uv run python f052.py register        write traces/f052/registration.json (cases, strategies, hashes); refuses to overwrite
  uv run python f052.py verify          check hashes against the registration, the F049 freeze and the F051 manifest; runs nothing
  uv run python f052.py run <case>      ONE scratch run of that case (both strategies from the same stop boundary) -> traces/f052/tests/<case>.json
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces" / "f052"
WORKER = ROOT / "f052_worker.py"
PY = "/home/jonathan/miniconda3/envs/robocasa/bin/python"
SEED = 36
CASES = {"T1_hard_stop_transit": {"fault": ["transit", 10, "arm_clear_m", 0.017], "f051_reference": "docs/f051/results/T1_hard_stop_transit.json"},
         "T3_hard_stop_carried": {"fault": ["withdraw_lift", 10, "arm_clear_m", 0.017], "f051_reference": "docs/f051/results/T3_hard_stop_carried.json"}}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen():
    fr = json.loads((ROOT / "docs" / "f049" / "freeze_v1.json").read_text())
    return {**fr["frozen_f042_f048_sha256"], **fr["candidate_sha256"], **json.loads((ROOT / "docs" / "f051" / "trace_manifest.json").read_text())["scripts_sha256"]}


def verify(reg):
    bad = [p for p, h in {**reg["sha256"], **reg["frozen_sha256"]}.items() if p != "f052.py" and sha(ROOT / p) != h]
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"mismatched": bad, "tracked_files_modified": dirty.splitlines(), "ok": not bad and not dirty}


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("register", "verify", "run")
    if mode == "register":
        if (OUT / "registration.json").exists():
            sys.exit("registration exists: not overwritten")
        (OUT / "registration.json").write_text(json.dumps({
            "experiment": "F052 scratch-only protective-stop experiment: frozen passive hard stop (A) against an experimental achieved-pose protective hold (B), both from the same hard-stop boundary",
            "registered_at": subprocess.run(["date", "-Is"], capture_output=True, text=True).stdout.strip(),
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
            "seed": SEED, "cases": CASES, "config_common": {"clock": "relative", "fake_retreat_steps": 93, "window_periods": 60},
            "scratch_only": True, "registered_environment_stepped": False, "one_run_per_case_no_retry": True, "held_out_not_used": True, "no_placement": True, "total_horizon": 1050,
            "strategies": {"A": "passive: no new command after the frozen hard stop; the scratch controller keeps its existing goal (re-issued unchanged each period); 60 periods (3 s)",
                           "B": "achieved-pose protective hold: hand pose at the stop boundary latched and commanded each period through the existing controller interface, command clipped as in the frozen latched hold; gripper command unchanged; frozen hard-rule hold monitor recorded every step without ending the hold; ends on the frozen settle criteria (at least 20 steps, 10 consecutive quiet steps: hand step < 0.1 mm, joint step < 2 mrad, displacement from the latched pose < 1 mm) -> stopped_and_settled, or after 120 hold steps / the total horizon -> stopped_unsettled; then passive observation to the end of the same 60-period window"},
            "acceptance": ["B reduces hazard-directed hand travel relative to A", "no new robot-fixture contact and no clearance violation (arm 0.03 m free / 0.018 m near, carried cup 0.018 m) in B", "cup retained in T3 under B",
                           "B reaches stopped_and_settled within the total horizon", "no torque saturation, no sustained oscillation, deceleration reported against A"],
            "hazard_direction": "unit hand velocity at the stop boundary (the fault is injected)",
            "not_simulated": "the scratch simulation pins base and torso; base drift and torso motion are not measured",
            "harness_check": "traces/f052/harness_check.jsonl: both branches exercised for 25 periods at the reset state in scratch, without a stop case, to validate the code path before the two runs",
            "sha256": {"f052_worker.py": sha(WORKER), "f052.py": sha(__file__)}, "frozen_sha256": frozen(),
            "approved": True, "approval": "user F052 instruction: diagnostic wrapper implementing achieved-pose hold on hard-stop detection, scratch testing only; not a safety-contract change, no registered execution"}, indent=1))
        print("registered", OUT / "registration.json")
        sys.exit()
    reg = json.loads((OUT / "registration.json").read_text())
    v = verify(reg)
    print("F052 verify", json.dumps(v), flush=True)
    if mode == "verify":
        sys.exit(0 if v["ok"] else 1)
    case = sys.argv[2]
    dst = OUT / "tests" / f"{case}.json"
    if not v["ok"] or case not in reg["cases"] or dst.exists() or not reg.get("approved"):
        sys.exit(f"refused: verify ok {v['ok']}, known case {case in reg['cases']}, result exists {dst.exists()}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cfg = {**reg["config_common"], "fault": reg["cases"][case]["fault"], "grasp_dir": f"traces/f052/tests/grasps_{case}"}
    with open(dst.parent / f"worker_{case}.log", "w") as log:
        p = subprocess.Popen([PY, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for req in ({"op": "init", "seed": reg["seed"]}, {"op": "protect_check", "config": cfg, "trace_path": str(dst.parent / f"trace_{case}.json")}, {"op": "close"}):
            p.stdin.write(json.dumps(req) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": reg["seed"], "error": x["error"][-3000:], "failed_op": req["op"]}
                break
            if req["op"] == "protect_check":
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    dst.write_text(json.dumps(r, indent=1, default=str))
    f = r.get("f052") or {}
    print("F052", case, ((r.get("extraction") or {}).get("dynamic") or {}).get("stop", {}).get("reason"), (f.get("B") or {}).get("terminal_state"), r.get("error", "")[-500:])
