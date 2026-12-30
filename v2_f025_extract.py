#!/usr/bin/env python3
"""F025: deterministic vs learned-residual extraction on the 8 non-reorienting held-out F017 scenes (simulator env Python).

  python v2_f025_extract.py schedule     training-only deterministic schedule -> docs/v2_f025/schedule.json (refuses to change it)
  python v2_f025_extract.py run <seed>   one process per scene: checkpoint, scratch-validated prefix, variant A, variant B
  python v2_f025_extract.py summary      docs/v2_f025/summary.json with the predeclared decision

Variant A schedule (training demonstrations only): for the revised phases withdraw_move and stabilize (F024), the mean
expert 10-step target over all training rows whose steps-in-phase fall in each 10-step bin; a bin is used only when at
least MIN_BIN_EPISODES training episodes contribute, otherwise the target is a hold. The first withdraw_move chunk is the
F024 onset constant (part of the common prefix). Variant B: the F024 residual model C, seed 0."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SCENES = (2002, 2004, 2007, 2017, 2018, 2021, 2041, 2046)
MODEL = "traces/v2/f024/model_C_residual_mlp_seed0.npz"
DOCS = ROOT / "docs/v2_f025"
SCHEDULE = DOCS / "schedule.json"
OUT = ROOT / "traces/v2/f025"
MIN_BIN_EPISODES = 20
DECISION = {"hybrid_min_success": 7, "tie_margin_advantage_mm": 1.0}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def schedule():
    from scipy.spatial.transform import Rotation
    import v2_f020_phase as P20
    import v2_f024_residual as F24
    audit = json.loads((ROOT / "docs/v2_f023/audit.json").read_text())
    arow = {r["episode"]: r for r in audit["episodes"]["train"]}
    data, train_eps, _ = P20.load()
    rows = {4: {}, 5: {}}
    for d in train_eps:                                                # training demonstrations only
        ph, tau, _ = F24.revised_phases(data[d], arow[d])
        for k in (4, 5):
            m = ph == k
            for a, t in zip(data[d]["A"][m], tau[m]):
                rows[k].setdefault(int(t) // 10, []).append((d, a))
    def bins(k):
        out = []
        for i in range(max(rows[k]) + 1):
            r = rows[k].get(i, [])
            n_ep = len({d for d, _ in r})
            if not r:
                out.append({"bin": i, "episodes": 0, "use": False, "target": [0.0] * 6})
                continue
            A = np.array([a for _, a in r])
            tgt = np.r_[A[:, :3].mean(0), Rotation.from_rotvec(A[:, 3:]).mean().as_rotvec()]
            out.append({"bin": i, "episodes": n_ep, "rows": len(r), "use": bool(n_ep >= MIN_BIN_EPISODES), "target": tgt.tolist()})
        while out and not out[-1]["use"]:
            out.pop()
        return out
    f24 = json.loads((ROOT / "docs/v2_f024/results.json").read_text())["constants_training_only"]
    rec = {"feature": "V2-F025", "source": "108 training demonstrations only; revised phases of F024", "min_bin_episodes": MIN_BIN_EPISODES, "constants": {k: f24[k] for k in ("withdraw_move", "stabilize")},
           "withdraw_move_bins": bins(4), "stabilize_bins": bins(5)}
    if SCHEDULE.exists():
        assert json.loads(SCHEDULE.read_text()) == json.loads(json.dumps(rec)), "schedule differs from the recorded one"
        print("schedule unchanged")
        return
    DOCS.mkdir(parents=True, exist_ok=True)
    SCHEDULE.write_text(json.dumps(rec, indent=1))
    for k in ("withdraw_move_bins", "stabilize_bins"):
        print(k, [(b["bin"], b["episodes"], [round(x * 1000, 1) for x in b["target"][:3]], round(float(np.linalg.norm(b["target"][3:])), 3)) for b in rec[k]])


def run(seed):
    import v1_task
    import v2_collect
    if seed not in SCENES:
        sys.exit("refused: not one of the 8 predeclared non-reorienting scenes")
    if sha(ROOT / MODEL) != json.loads((ROOT / "docs/v2_f024/manifest.json").read_text())["models_seed0"][MODEL]:
        sys.exit("refused: residual model differs from the F024 record")
    reg = json.loads((ROOT / "docs/v1_task/registrations/reg_registration.json").read_text())
    pinned = {**v1_task.frozen(), "v1_task_worker.py": reg["sha256"]["v1_task_worker.py"]}
    bad = [p for p, h in pinned.items() if v2_collect.sha(ROOT / p) != h]
    rel = f"traces/v2/f025/seed_{seed}"
    out = ROOT / rel
    if bad or out.exists():
        sys.exit(f"refused: frozen mismatch {bad}, output exists {out.exists()}")
    out.mkdir(parents=True)
    dr = json.loads((ROOT / f"traces/v2/f023/drawer/seed_{seed}.json").read_text())
    cfg = {"expert_dir": f"traces/v2/f004_val_planner/seed_{seed}", "f017_planner_dir": f"traces/v2/f017/planner/seed_{seed}", "model": MODEL, "schedule": str(SCHEDULE.relative_to(ROOT)), "out_dir": rel,
           "gain": json.loads((ROOT / "docs/v2_f018/gain.json").read_text())["gain"], "max_steps": 750, "drawer_outward_world": dr["outward_world"]}
    v1_task.WORKER = ROOT / "v2_f025_worker.py"
    t0 = time.time()
    r = v1_task.call(seed, "extract", cfg, out / "unused_trace.json", out / "worker.log")
    if r is None or "error" in r:
        (out / "error.json").write_text(json.dumps(r, indent=1, default=str))
        sys.exit(f"failed: {(r or {}).get('error', '')[-2000:]}")
    r["wall_s"] = round(time.time() - t0, 1)
    r["provenance"] = {"config": cfg, "model_sha256": sha(ROOT / MODEL), "schedule_sha256": sha(SCHEDULE),
                       "sha256": {p: sha(ROOT / p) for p in ("v2_f025_extract.py", "v2_f025_worker.py", "v2_f022_worker.py", "v2_f024_residual.py", "v2_f018_worker.py", "v2_f017_worker.py", "v2_dataset.py", "v1_task_worker.py")}}
    (out / "result.json").write_text(json.dumps(r, indent=1, default=float))
    print(seed, json.dumps({"prefix": r["prefix"]["certified"], **{v: (r[v]["extraction_success"], r[v]["ended_by"], (r[v]["stop"] or {}).get("reason", "")[:50]) for v in ("A", "B") if v in r}}))


def decide(rows):
    """Predeclared decision. rows: per-scene dicts with prefix certified flag and variants A, B (absent when excluded)."""
    n = len(rows)
    out = {}
    for v in ("A", "B"):
        rs = [r[v] for r in rows if v in r]
        out[v] = {"success": sum(x["extraction_success"] for x in rs), "of": n, "monitor_stops": sum(x["ended_by"] == "monitor_stop" for x in rs),
                  "early_clearance_stops": sum(x["stop_within_20_steps_of_begin_withdraw"] for x in rs), "pad_loss_scenes": sum(x["pad_loss_steps"] > 0 or bool(x["stop"] and "pad" in x["stop"]["reason"]) for x in rs),
                  "median_min_margin_mm": float(np.median([x["min_margin_mm"] for x in rs])) if rs else None}
    a, b = out["A"], out["B"]
    out["hybrid_target_met"] = bool(b["success"] >= DECISION["hybrid_min_success"] and b["early_clearance_stops"] == 0 and b["pad_loss_scenes"] == 0)
    no_worse = b["monitor_stops"] <= a["monitor_stops"]
    if b["success"] > a["success"] and no_worse:
        out["residual_justified"], out["basis"] = True, "more successful extractions without more monitor stops"
    elif b["success"] == a["success"] and no_worse and a["median_min_margin_mm"] is not None and b["median_min_margin_mm"] - a["median_min_margin_mm"] >= DECISION["tie_margin_advantage_mm"]:
        out["residual_justified"], out["basis"] = True, "equal success with a larger median minimum safety margin"
    else:
        out["residual_justified"], out["basis"] = False, "no predeclared advantage over the deterministic baseline"
    out["prefix_certified"] = sum(r["prefix"]["certified"] for r in rows)
    return out


def summary():
    rows = []
    for s in SCENES:
        r = json.loads((OUT / f"seed_{s}" / "result.json").read_text())
        for v in ("A", "B"):
            if v in r:
                r[v] = {k: x for k, x in r[v].items() if k != "chunks"} | {"chunks": len(r[v]["chunks"]), "phases_of_chunks": [c["phase"] for c in r[v]["chunks"]]}
        rows.append(r)
    res = {"feature": "V2-F025", "scenes": list(SCENES), "decision_rule": DECISION, "decision": decide(rows), "references": {"frozen_planner": "8/8 on these scenes (F017)"}, "per_scene": {str(r["seed"]): r for r in rows}}
    (DOCS / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["decision"], indent=1))
    for r in rows:
        p = r["prefix"]["executed"] if "executed" in r["prefix"] else r["prefix"]
        print(r["seed"], "prefix", r["prefix"]["certified"], {k: p.get(k) for k in ("hold_drift_mm", "onset_outward_mm", "min_pads")}, "margin", p.get("min_margin_mm"))
        for v in ("A", "B"):
            if v in r:
                x = r[v]
                print("   ", v, x["ended_by"], (x["stop"] or {}).get("reason", "")[:70], (x["stop"] or {}).get("stage"), "steps", x["steps_after_prefix"], "rise %.0f" % (x["cup_rise_final_mm"] or 0), "out %.0f dir %.0f" % (x["withdrawal_from_begin_withdraw"]["outward_mm"], x["withdrawal_from_begin_withdraw"]["direction_error_deg"]),
                      "margin %.1f" % x["min_margin_mm"], "pads lost", x["pad_loss_steps"], "slip %.1f" % x["max_slip_mm"], x["final_criteria"])


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 1 and a[1] == "schedule":
        schedule()
    elif len(a) > 2 and a[1] == "run":
        run(int(a[2]))
    elif len(a) > 1 and a[1] == "summary":
        summary()
    else:
        sys.exit(__doc__)
