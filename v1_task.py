#!/usr/bin/env python3
"""V1 complete-task client (evaluation-only, uncommitted): autonomous extraction -> frozen placement -> verification.

  uv run python v1_task.py register-scratch     write traces/v1_task/scratch_registration.json; refuses to overwrite
  uv run python v1_task.py scratch <seed>       ONE scratch run of that development seed (18 or 36) -> traces/v1_task/scratch/seed_<seed>.json
  uv run python v1_task.py register-reg         write traces/v1_task/reg_registration.json (needs both scratch results); refuses to overwrite
  uv run python v1_task.py run                  ONE registered attempt on seed 36 with read-only cameras -> traces/v1_task/registered/seed_36.json
  uv run python v1_task.py verify               check hashes and prior evidence; runs nothing
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "traces" / "v1_task"
WORKER = ROOT / "v1_task_worker.py"
PY = "/home/jonathan/miniconda3/envs/robocasa/bin/python"
SCRATCH_SEEDS = [18, 36]
HERO = 36
VIEWS = [{"id": "overview", "lookat": [3.75, -0.75, 0.95], "distance": 2.4, "azimuth": 50, "elevation": -25},
         {"id": "closeup", "lookat": [3.80, -0.68, 0.92], "distance": 1.05, "azimuth": 120, "elevation": -42},
         {"id": "wrist", "name_in_model": "robot0_eye_in_hand"}]
COMMON = {"placement_reserve_steps": 260, "total_horizon": 1050}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen():
    fr = json.loads((ROOT / "docs" / "f049" / "freeze_v1.json").read_text())
    out = {**fr["frozen_f042_f048_sha256"], **fr["candidate_sha256"]}
    for mf in ("f051", "f052"):
        out.update(json.loads((ROOT / "docs" / mf / "trace_manifest.json").read_text())["scripts_sha256"])
    return out


def evidence():
    bad = {}
    for mf in ("docs/f048/trace_manifest.json", "docs/f049/trace_manifest.json", "docs/f051/trace_manifest.json", "docs/f052/trace_manifest.json"):
        m = json.loads((ROOT / mf).read_text())
        bad[mf] = [p for p, h in {**m["raw_sha256"], **m["docs_sha256"]}.items() if not (ROOT / p).exists() or sha(ROOT / p) != h]
    return bad


def verify(reg):
    bad = [p for p, h in {**reg["sha256"], **reg["frozen_sha256"], **reg.get("pinned_sha256", {})}.items() if p != "v1_task.py" and sha(ROOT / p) != h]
    ev = evidence()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"mismatched": bad, "prior_evidence_mismatched": {k: v for k, v in ev.items() if v}, "tracked_files_modified": dirty.splitlines(), "ok": not bad and not dirty and not any(ev.values())}


def base(kind):
    return {"registered_at": subprocess.run(["date", "-Is"], capture_output=True, text=True).stdout.strip(),
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
            "config_common": COMMON, "no_retry": True, "held_out_not_used": True, "development_seeds_only": SCRATCH_SEEDS,
            "pipeline": "frozen F047 retreat (if blocked at reset) -> frozen F045 grasp generation -> frozen F046 selection and extraction -> frozen f042_e2_worker placement() with frozen monitors, release rule and 20-step verification. "
                        "The F049 lattice fallback is not in this chain (it engages only when the primary pass selects no plan); the F052 protective hold is not used: frozen stop handling applies",
            "adapter": "v1_task_worker.Task: after the frozen extraction returns with all of grasp, lift and extraction checkpoints passed, (1) placement shift and target counter-top geom from the frozen f043_p0_worker placement_rule applied to the measured cup "
                       "(lip + 2 cm margin, 5 mm steps, 5-30 cm), (2) carry-settle steps and cup-to-non-target geometry set as the frozen E2full.setup() sets them, (3) decline placement if fewer than 260 of the 1,050 total steps remain. No threshold, monitor or algorithm change. "
                       "In the registered candidate additionally (4) a clearance-aware lateral offset of the placement target, executed as a lateral carry leg with the frozen carry tracker and monitors (the scratch registration predates it)",
            "success_definition": "all extraction checkpoints passed; frozen placement sequence completed with no stop; released; native success on all 20 verification steps",
            "sha256": {"v1_task_worker.py": sha(WORKER), "v1_task.py": sha(__file__)}, "frozen_sha256": frozen(), "approved": True, "kind": kind}


def call(seed, op, cfg, trace_path, log_path):
    with open(log_path, "w") as log:
        p = subprocess.Popen([PY, "-I", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT, env={**os.environ, "MUJOCO_GL": "egl"})
        r = None
        for req in ({"op": "init", "seed": seed}, {"op": op, "config": cfg, "trace_path": str(trace_path)}, {"op": "close"}):
            p.stdin.write(json.dumps(req) + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            x = json.loads(line) if line else {"ok": False, "error": "worker exited"}
            if not x["ok"]:
                r = {"seed": seed, "error": x["error"][-3000:], "failed_op": req["op"]}
                break
            if req["op"] == op:
                r = x["result"]
        try:
            p.stdin.close()
            p.wait(timeout=60)
        except Exception:
            p.kill()
    return r


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("register-scratch", "scratch", "register-reg", "run", "verify", "dev")
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "dev":                                                  # one development scratch iteration: uv run python v1_task.py dev <iteration> <seed> ['<json config overrides>']
        it, seed = int(sys.argv[2]), int(sys.argv[3])
        over = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
        assert seed in SCRATCH_SEEDS
        dd = OUT / "dev" / f"iter{it}"
        dst = dd / f"seed_{seed}.json"
        fz = frozen()
        bad = [p for p, h in fz.items() if sha(ROOT / p) != h]
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        if bad or dirty or dst.exists():
            sys.exit(f"refused: frozen mismatch {bad}, tracked modified {bool(dirty)}, result exists {dst.exists()}")
        dd.mkdir(parents=True, exist_ok=True)
        (dd / f"v1_task_worker_seed_{seed}.py.txt").write_bytes(WORKER.read_bytes())
        cfg = {**COMMON, **over, "grasp_dir": f"traces/v1_task/dev/iter{it}/grasps_{seed}"}
        r = call(seed, "scratch_task", cfg, dd / f"trace_seed_{seed}.json", dd / f"worker_seed_{seed}.log")
        r["dev"] = {"iteration": it, "config": cfg, "worker_sha256": sha(WORKER), "client_sha256": sha(__file__), "frozen_verified": True}
        dst.write_text(json.dumps(r, indent=1, default=str))
        print("V1 dev", it, seed, r.get("outcome"), (r.get("steps") or {}).get("total"), r.get("stop"), r.get("error", "")[-1200:])
        sys.exit()
    if mode == "register-scratch":
        if (OUT / "scratch_registration.json").exists():
            sys.exit("registration exists: not overwritten")
        (OUT / "scratch_registration.json").write_text(json.dumps({
            "experiment": "V1 complete task, scratch verification: seed 18 (no retreat; control for the known F042 placement: shift 0.195 m onto counter_main_main_group_top_left_0, 911 steps) and seed 36 (retreat -> extraction -> placement)",
            "seeds": SCRATCH_SEEDS, "scratch_only": True, "registered_environment_stepped": False, "native_checker": "scratch uses the frozen re-implementation of the native predicate only; the environment checker cannot be evaluated in scratch",
            **base("scratch")}, indent=1))
        print("registered scratch")
        sys.exit()
    if mode == "register-reg":
        if (OUT / "reg_registration.json").exists():
            sys.exit("registration exists: not overwritten")
        GATE = "dev/iter1"                                             # the frozen candidate's scratch results (seed 36, then the seed-18 regression control)
        sc = {s: json.loads((OUT / GATE / f"seed_{s}.json").read_text()) for s in SCRATCH_SEEDS}
        assert all(sc[s].get("outcome") == "task_complete_native_success" and not sc[s]["environment_stepped"] for s in SCRATCH_SEEDS), "scratch gate not passed"
        assert all(sc[s]["dev"]["worker_sha256"] == sha(WORKER) for s in SCRATCH_SEEDS), "the worker changed since the scratch gate runs"
        cc = [json.loads(l) for l in open(OUT / "camera_check" / "final.jsonl")][1]["result"]
        assert not cc["environment_stepped"] and all(cc["live_data_unchanged"].values()) and cc["live_model_unchanged"] and cc["live_model_offscreen_size_unchanged"]
        (OUT / "reg_registration.json").write_text(json.dumps({
            "experiment": "V1 complete task, registered hero demonstration: development seed 36, one attempt, retreat -> autonomous extraction -> frozen placement -> native verification, with read-only camera recording",
            "seed": HERO, "one_attempt": True, "clock": "relative (approved F048 adapter)", "cameras": {"dir": "traces/v1_task/registered/video", "views": VIEWS, "width": 1280, "height": 720, "fps": 20},
            "camera_isolation": "after each env.step the live state is read (mj_getState) into a separate copy of the model and its own data, forwarded and rendered there; the live model, data and controller are never written; "
                                "frames are not control steps. Checked non-moving at reset: live data and model bit-identical before and after rendering (traces/v1_task/camera_check/final.jsonl). "
                                "After the run the extraction is compared step by step with the camera-free F048 integration of the same seed",
            "native_success_claim": "only if the environment's own _check_success() is true on all 20 verification steps and at the end",
            "scratch_gate": {str(s): {"outcome": sc[s].get("outcome"), "steps": sc[s].get("steps"), "skills": sc[s].get("skills"), "chosen_lateral_offset_m": sc[s]["handover"]["clearance_plan"]["chosen_dx_m"]} for s in SCRATCH_SEEDS},
            "clearance_aware_placement": {"lateral_offsets_m": [0.0, 0.02, -0.02, 0.04, -0.04, 0.06, -0.06, 0.08, -0.08, 0.10, -0.10, 0.12, -0.12], "selection": "smallest |offset| whose whole predicted placement trajectory passes",
                                          "predicted_requirements": {"carried_cup_clearance_m": 0.023, "arm_clearance_m": 0.020, "joint_margin_rad": 0.10, "joint_step_per_checker_substep_rad": 0.10, "gripper_to_cup_after_release_m": 0.002},
                                          "trajectory_checked": ["lateral carry", "forward carry", "lowering", "release (fingers open)", "clear", "withdraw"], "execution_thresholds": "frozen, unchanged (carried-cup clearance 0.018 m, arm 0.018 m, joint margin 0.05 rad, tracking, slip, pads, contact rules)"},
            "development_history": "iteration 0 (traces/v1_task/scratch, straight carry): seed 18 complete, seed 36 monitored soft stop in the carry (cup 0.0171 m from a counter-top distractor). Iteration 1 (traces/v1_task/dev/iter1, clearance-aware target): seed 36 complete with +0.12 m, seed 18 complete with 0.00 m and joint trajectory identical to iteration 0",
            "pinned_sha256": {**{f"traces/v1_task/{GATE}/seed_{s}.json": sha(OUT / GATE / f"seed_{s}.json") for s in SCRATCH_SEEDS}, **{f"traces/v1_task/scratch/seed_{s}.json": sha(OUT / "scratch" / f"seed_{s}.json") for s in SCRATCH_SEEDS},
                              "traces/v1_task/scratch_registration.json": sha(OUT / "scratch_registration.json"), "traces/v1_task/camera_check/final.jsonl": sha(OUT / "camera_check" / "final.jsonl")},
            **base("registered"), "approved": False, "approval": "awaiting user approval of the registered attempt"}, indent=1))
        print("registered reg")
        sys.exit()
    reg = json.loads((OUT / ("reg_registration.json" if mode == "run" or (mode == "verify" and (OUT / "reg_registration.json").exists()) else "scratch_registration.json")).read_text())
    v = verify(reg)
    print("V1 verify", reg["kind"], json.dumps(v), flush=True)
    if mode == "verify":
        sys.exit(0 if v["ok"] else 1)
    if mode == "scratch":
        seed = int(sys.argv[2])
        dst = OUT / "scratch" / f"seed_{seed}.json"
        if not v["ok"] or seed not in reg["seeds"] or dst.exists():
            sys.exit(f"refused: verify ok {v['ok']}, registered seed {seed in reg['seeds']}, result exists {dst.exists()}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        r = call(seed, "scratch_task", {**reg["config_common"], "grasp_dir": f"traces/v1_task/scratch/grasps_{seed}"}, dst.parent / f"trace_seed_{seed}.json", dst.parent / f"worker_seed_{seed}.log")
    else:
        dst = OUT / "registered" / f"seed_{reg['seed']}.json"
        if not v["ok"] or dst.exists() or not reg.get("approved"):
            sys.exit(f"refused: verify ok {v['ok']}, result exists {dst.exists()}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        r = call(reg["seed"], "reg_task", {**reg["config_common"], "clock": "relative", "grasp_dir": "traces/v1_task/registered/grasps", "cameras": reg["cameras"]}, dst.parent / f"trace_seed_{reg['seed']}.json", dst.parent / "worker.log")
    dst.write_text(json.dumps(r, indent=1, default=str))
    print("V1", mode, r.get("seed"), r.get("outcome"), r.get("steps", {}).get("total") if isinstance(r.get("steps"), dict) else None, r.get("stop"), r.get("error", "")[-800:])
