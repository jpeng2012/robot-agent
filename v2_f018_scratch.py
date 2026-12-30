#!/usr/bin/env python3
"""F018 scratch execution-feasibility runs (simulator environment's Python); see v2_f018_worker.py.

  python v2_f018_scratch.py dev <train_seed>     tracker gain sweep on a TRAINING scene, approach from reset only
  python v2_f018_scratch.py choose               fixes the gain from the dev runs (docs/v2_f018/gain.json); refuses to change it
  python v2_f018_scratch.py eval <val_seed>      held-out scene: planner to the F017 checkpoint, snapshot verification, 24 conditions
  python v2_f018_scratch.py summary              docs/v2_f018/execution.json
Scratch only: no learned policy is executed, nothing frozen is written, the frozen monitor limits are used unchanged."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v1_task  # noqa: E402
import v2_collect  # noqa: E402

OUT = ROOT / "traces/v2/f018/scratch"
DOCS = ROOT / "docs/v2_f018"
GAIN = DOCS / "gain.json"
GAINS = (1.0, 2.0, 4.0)
DEV_SEEDS = (1028, 1031)                    # the first two training scenes without a base retreat
PERTURB_MM = (1, 2, 5, 10)
LEARNED_KEY = "KIND__state_hist"           # the predictor used for error injection (chosen in the findings from docs/v2_f018/learnability.json before any eval run)
F017_SCENES = ROOT / "docs/v2_f017/scenes.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def conditions():
    c = []
    for seg in ("approach", "extraction"):
        for kind in ("A", "B"):
            c.append({"name": f"{seg}/{kind}/oracle", "segment": seg, "kind": kind})
            for mm in PERTURB_MM:
                c.append({"name": f"{seg}/{kind}/perturb_{mm}mm", "segment": seg, "kind": kind, "perturb_mm": mm, "rng_seed": mm})
            c.append({"name": f"{seg}/{kind}/learned_error", "segment": seg, "kind": kind, "learned": True})
    return c


def call(seed, rel, cfg):
    out = ROOT / rel
    reg = json.loads((ROOT / "docs/v1_task/registrations/reg_registration.json").read_text())
    pinned = {**v1_task.frozen(), "v1_task_worker.py": reg["sha256"]["v1_task_worker.py"]}
    bad = [p for p, h in pinned.items() if v2_collect.sha(ROOT / p) != h]
    if bad or (out / "result.json").exists():
        sys.exit(f"refused: frozen mismatch {bad}, result exists {(out / 'result.json').exists()}")
    out.mkdir(parents=True, exist_ok=True)
    v1_task.WORKER = ROOT / "v2_f018_worker.py"
    t0 = time.time()
    r = v1_task.call(seed, "scratch", {**cfg, "out_dir": rel}, out / "unused_trace.json", out / "worker.log")
    if r is None or "error" in r:
        (out / "error.json").write_text(json.dumps(r, indent=1, default=str))
        sys.exit(f"failed: {(r or {}).get('error', '')[-2000:]}")
    r["wall_s"] = round(time.time() - t0, 1)
    r["provenance"] = {"config": cfg, "sha256": {p: sha(ROOT / p) for p in ("v2_f018_scratch.py", "v2_f018_worker.py", "v2_f017_worker.py", "v2_dataset.py", "v1_task_worker.py")}}
    (out / "result.json").write_text(json.dumps(r, indent=1, default=float))
    return r


def dev(seed):
    assert seed in DEV_SEEDS
    for g in GAINS:
        cfg = {"expert_dir": f"traces/v2/f004_extract/seed_{seed}", "gain": g, "planner": False,
               "conditions": [{"name": f"approach/{k}/oracle", "segment": "approach", "kind": k} for k in ("A", "B")]}
        r = call(seed, f"traces/v2/f018/dev/seed_{seed}_gain_{g:g}", cfg)
        print(seed, g, json.dumps({k: (v["stop"], v["tracking_error_mm"]) for k, v in r["runs"].items()}))


def choose():
    rows = {}
    for g in GAINS:
        rs = [json.loads((ROOT / f"traces/v2/f018/dev/seed_{s}_gain_{g:g}/result.json").read_text())["runs"] for s in DEV_SEEDS]
        runs = [v for r in rs for v in r.values()]
        rows[g] = {"mean_tracking_error_mm": sum(v["tracking_error_mm"]["mean"] for v in runs) / len(runs), "final_error_mm": sum(v["tracking_error_mm"]["final"] for v in runs) / len(runs), "stops": sum(v["stop"] is not None for v in runs)}
    ok = [g for g in GAINS if rows[g]["stops"] == 0]
    best = min(ok, key=lambda g: (round(rows[g]["mean_tracking_error_mm"], 1), g))
    rec = {"rule": "training scenes 1028 and 1031, approach from reset, oracle A and B: no monitor stop, then the lowest mean tracking error (ties: the smaller gain)", "dev": {f"{g:g}": v for g, v in rows.items()}, "gain": best}
    if GAIN.exists():
        assert json.loads(GAIN.read_text())["gain"] == best, "gain differs from the recorded choice"
    DOCS.mkdir(parents=True, exist_ok=True)
    GAIN.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


def evaluate(seed):
    scenes = {r["seed"] for r in json.loads(F017_SCENES.read_text())["scenes"]}
    if seed not in scenes:
        sys.exit("refused: not an F017 scene")
    pdir = ROOT / f"traces/v2/f017/planner/seed_{seed}"
    if not (pdir / "planner_continuation.npz").exists():
        sys.exit("refused: no F017 planner continuation")
    gain = json.loads(GAIN.read_text())["gain"]
    cfg = {"expert_dir": f"traces/v2/f004_val_planner/seed_{seed}", "f017_planner_dir": str(pdir.relative_to(ROOT)), "gain": gain, "planner": True, "max_steps": 750,
           "predictions": "traces/v2/f018/predictions.npz", "learned_key": LEARNED_KEY, "conditions": conditions()}
    r = call(seed, f"traces/v2/f018/scratch/seed_{seed}", cfg)
    print(seed, json.dumps(r["verification"]))


def summary():
    import statistics as st
    res = {"feature": "V2-F018", "gain": json.loads(GAIN.read_text()), "scenes": {}, "by_condition": {}}
    files = sorted(OUT.glob("seed_*/result.json"))
    for f in files:
        r = json.loads(f.read_text())
        res["scenes"][str(r["seed"])] = {"verification": r["verification"], "runs": r["runs"]}
    names = [c["name"] for c in conditions()]
    for n in names:
        rs = [s["runs"][n] for s in res["scenes"].values() if n in s["runs"]]
        if not rs:
            continue
        seg = rs[0]["segment"]
        row = {"scenes": len(rs), "monitor_stops": sum(r["stop"] is not None for r in rs), "stop_reasons": sorted({r["stop"]["reason"].split(" ")[0] + " " + r["stop"]["reason"].split(" ")[1] for r in rs if r["stop"]}),
               "tracking_error_mm_mean": st.mean(r["tracking_error_mm"]["mean"] for r in rs), "tracking_error_mm_max": max(r["tracking_error_mm"]["max"] for r in rs),
               "min_arm_clear_mm": 1000 * min(r["min_arm_clear_m"] for r in rs), "stops_inside_a_chunk": sum(bool(r["stop"] and r["stop"]["inside_chunk"]) for r in rs),
               "min_monitored_margin_mm_at_endpoints": min(r["monitored_margin_mm"]["min_at_chunk_endpoints"] for r in rs), "min_monitored_margin_mm_along_path": min(r["monitored_margin_mm"]["min_along_path"] for r in rs),
               "chunks_with_interior_minimum_below_endpoint_by_1mm": sum(r["monitored_margin_mm"]["chunks_with_interior_minimum_below_endpoint_by_1mm"] for r in rs)}
        if seg == "approach":
            row.update({"reached_pre_close_pose": sum(r["reached_pre_close_pose"] for r in rs), "final_error_mm_mean": st.mean(r["tracking_error_mm"]["final"] for r in rs), "max_cup_shift_before_grasp_mm": 1000 * max(r["cup_shift_before_grasp_m"] for r in rs)})
        else:
            cc = [r["min_cup_clear_m_while_carried"] for r in rs if r["min_cup_clear_m_while_carried"] is not None]
            row.update({"extraction_success": sum(bool(r["extraction_success"]) for r in rs), "carried": sum(r["carried"] for r in rs), "min_carried_cup_clear_mm": 1000 * min(cc) if cc else None,
                        "max_slip_mm": 1000 * max(r["max_slip_m"] for r in rs), "max_slip_rad": max(r["max_slip_rad"] for r in rs), "steps_mean": st.mean(r["steps"] for r in rs), "expert_steps_mean": st.mean(r["expert_steps"] for r in rs)})
        res["by_condition"][n] = row
    res["verification_passed"] = [k for k, v in res["scenes"].items() if v["verification"].get("passed")]
    (DOCS / "execution.json").write_text(json.dumps(res, indent=1, default=float))
    for n, row in res["by_condition"].items():
        print(n, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "dev":
        dev(int(a[2]))
    elif len(a) > 1 and a[1] == "choose":
        choose()
    elif len(a) > 2 and a[1] == "eval":
        evaluate(int(a[2]))
    elif len(a) > 1 and a[1] == "summary":
        summary()
    else:
        sys.exit(__doc__)
