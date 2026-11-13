#!/usr/bin/env python3
"""F052 registered client: achieved-pose protective hold in the registered environment (evaluation-only, uncommitted).

  uv run python f052_reg.py register     write traces/f052/reg_registration.json; refuses to overwrite
  uv run python f052_reg.py verify       check hashes (worker, frozen F042-F051, F052 scratch files and results) and prior evidence manifests; runs nothing
  uv run python f052_reg.py run <case>   ONE registered test of that case -> traces/f052/reg_tests/<case>.json
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces" / "f052"
WORKER = ROOT / "f052_reg_worker.py"
PY = "/home/jonathan/miniconda3/envs/robocasa/bin/python"
SEED = 36
CASES = {"T1_hard_stop_transit": {"fault": ["transit", 10, "arm_clear_m", 0.017],
                                  "expected": {"stop_reason_prefix": "clearance", "phase": "transit", "class": "hard", "steps_from_injection_to_stop": 1},
                                  "f051_registered_passive_reference": "docs/f051/results/T1_hard_stop_transit.json", "f052_scratch_reference": "traces/f052/tests/T1_hard_stop_transit.json"},
         "T3_hard_stop_carried": {"fault": ["withdraw_lift", 10, "arm_clear_m", 0.017],
                                  "expected": {"stop_reason_prefix": "clearance", "phase": "withdraw_lift", "class": "hard", "steps_from_injection_to_stop": 1},
                                  "f051_registered_passive_reference": "docs/f051/results/T3_hard_stop_carried.json", "f052_scratch_reference": "traces/f052/tests/T3_hard_stop_carried.json"}}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen():
    fr = json.loads((ROOT / "docs" / "f049" / "freeze_v1.json").read_text())
    return {**fr["frozen_f042_f048_sha256"], **fr["candidate_sha256"], **json.loads((ROOT / "docs" / "f051" / "trace_manifest.json").read_text())["scripts_sha256"]}


def evidence():
    bad = {}
    for mf in ("docs/f048/trace_manifest.json", "docs/f049/trace_manifest.json", "docs/f051/trace_manifest.json"):
        m = json.loads((ROOT / mf).read_text())
        bad[mf] = [p for p, h in {**m["raw_sha256"], **m["docs_sha256"]}.items() if not (ROOT / p).exists() or sha(ROOT / p) != h]
    return bad


def verify(reg):
    bad = [p for p, h in {**reg["sha256"], **reg["frozen_sha256"], **reg["f052_scratch_sha256"]}.items() if p != "f052_reg.py" and sha(ROOT / p) != h]
    ev = evidence()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"mismatched": bad, "prior_evidence_mismatched": {k: v for k, v in ev.items() if v}, "tracked_files_modified": dirty.splitlines(), "ok": not bad and not dirty and not any(ev.values())}


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("register", "verify", "run")
    if mode == "register":
        if (OUT / "reg_registration.json").exists():
            sys.exit("registration exists: not overwritten")
        sreg = json.loads((OUT / "registration.json").read_text())
        scratch = {"f052_worker.py": sha(ROOT / "f052_worker.py"), "f052.py": sha(ROOT / "f052.py"), "traces/f052/registration.json": sha(OUT / "registration.json"),
                   **{f"traces/f052/tests/{c}.json": sha(OUT / "tests" / f"{c}.json") for c in CASES}}
        assert sreg["sha256"]["f052_worker.py"] == scratch["f052_worker.py"], "scratch worker changed since the scratch runs"
        pf = [json.loads(l) for l in open(OUT / "reg_preflight.jsonl")][1]["result"]
        assert not pf["environment_stepped"] and all(pf["live_state_unchanged_by_sampling"].values())
        (OUT / "reg_registration.json").write_text(json.dumps({
            "experiment": "F052 registered verification of the experimental achieved-pose protective hold after a hard-stop decision: two fault-injection tests after the F047 retreat and F048 handover",
            "registered_at": subprocess.run(["date", "-Is"], capture_output=True, text=True).stdout.strip(),
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
            "seed": SEED, "cases": CASES,
            "config_common": {"clock": "relative", "window_periods": 60, "strict_joint_speed_radps": 0.001, "strict_consecutive_steps": 5},
            "one_attempt_per_case_no_retry": True, "no_placement": True, "held_out_not_used": True, "total_horizon": 1050,
            "fault_injection": "as F051: f048_worker.Integ.observe (unchanged) overwrites one field of the record handed to the unchanged frozen check(), only in the named phase and after ten steps in it; f051_worker.StopTest.observe withholds it from plan-selection rollouts",
            "experimental_exception": "to the frozen policy 'hard stop: no further command': after the frozen latched_stop() has classified the stop and returned its unchanged summary, f052_reg_worker.RegProtect.hold52 latches the achieved hand pose and commands a hold at it through the frozen executor step (arm-mode action, zero base and torso elements, gripper command unchanged, command clipped at 0.05 m / 0.5 rad). Not a safety-contract change. No frozen monitor is bypassed: the frozen hard-rule hold monitor, pad contact, in-hand motion and carried-cup clearance are evaluated every hold step and recorded; a violation is recorded and does not end the hold. If a hold action is found with a nonzero base or torso element, a changed gripper command or without the arm-mode flag, no further command is issued",
            "terminal_criteria": {"frozen_hold_settle": "at least 20 hold steps and 10 consecutive steps with hand step < 0.1 mm, joint step < 2 mrad and displacement from the latched pose < 1 mm (frozen values, unchanged)",
                                  "strict_velocity_settle": "every arm joint speed below 0.001 rad/s at five consecutive control steps (diagnostic, reported separately; does not redefine the frozen criterion)",
                                  "stopped_and_settled": "both criteria met; the hold then ends", "stopped_unsettled": "either criterion not met within 120 hold steps or the true total horizon of 1,050 steps (retreat and extraction included)"},
            "after_the_hold": "passive observation with no new command (F051 mechanism) to the end of a 60-period window measured from the stop boundary",
            "decision_gate": ["maximum hazard-directed hand travel substantially smaller than the F051 registered passive reference", "no new fixture contact or clearance violation", "cup retained in T3",
                              "torque and acceleration within the observed scratch behaviour, or the discrepancy explained", "verified stable state without unintended motion or resumption", "original monitor reason and hard class preserved"],
            "hazard_direction": "unit hand velocity at the stop boundary (the fault is injected)",
            "preflight": {"file": "traces/f052/reg_preflight.jsonl", "sha256": sha(OUT / "reg_preflight.jsonl"), "environment_stepped": False,
                          "note": "non-moving: the substep sampler was called once at the reset state; live qpos, qvel, act, ctrl, qacc, warmstart and xpos bit-identical before and after. A first preflight call failed on a missing binding (mj_copyData) before anything ran; the sampler now reads the state with mj_getState/mj_setState"},
            "action_mapping_check": "the hold uses the same frozen executor step as the frozen soft-stop latched hold, whose registered actions in F051 T2 had zero base and torso elements, arm mode and unchanged gripper command (docs/f051/results/T2_soft_stop_carried.json); every hold action is checked again at run time",
            "sha256": {"f052_reg_worker.py": sha(WORKER), "f052_reg.py": sha(__file__)}, "f052_scratch_sha256": scratch, "frozen_sha256": frozen(),
            "approved": True, "approval": "user F052 review decision: limited registered-environment verification, development seed 36, exactly two tests (T1, T3), one attempt each; no permanent safety-contract change"}, indent=1))
        print("registered", OUT / "reg_registration.json")
        sys.exit()
    reg = json.loads((OUT / "reg_registration.json").read_text())
    v = verify(reg)
    print("F052-reg verify", json.dumps(v), flush=True)
    if mode == "verify":
        sys.exit(0 if v["ok"] else 1)
    case = sys.argv[2]
    dst = OUT / "reg_tests" / f"{case}.json"
    if not v["ok"] or case not in reg["cases"] or dst.exists() or not reg.get("approved"):
        sys.exit(f"refused: verify ok {v['ok']}, known case {case in reg['cases']}, result exists {dst.exists()}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    cfg = {**reg["config_common"], "fault": reg["cases"][case]["fault"], "grasp_dir": f"traces/f052/reg_tests/grasps_{case}"}
    with open(dst.parent / f"worker_{case}.log", "w") as log:
        p = subprocess.Popen([PY, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for req in ({"op": "init", "seed": reg["seed"]}, {"op": "protect_reg", "config": cfg, "trace_path": str(dst.parent / f"trace_{case}.json")}, {"op": "close"}):
            p.stdin.write(json.dumps(req) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": reg["seed"], "error": x["error"][-3000:], "failed_op": req["op"]}
                break
            if req["op"] == "protect_reg":
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    dst.write_text(json.dumps(r, indent=1, default=str))
    h = r.get("f052_reg") or {}
    print("F052-reg", case, (r.get("integration") or {}).get("outcome", "ERROR"), (h.get("monitor") or {}).get("stop"), h.get("terminal_state"), h.get("hold_end"), (h.get("error") or r.get("error") or "")[-800:])
