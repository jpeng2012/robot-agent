#!/usr/bin/env python3
"""F022: deterministic lift-off + learned-withdraw handoff on the 12 F017 checkpoints (simulator environment's Python).

  python v2_f022_handoff.py run <seed>           restore, preflight + execute the scripted lift-off, evaluate the handoff (no learned execution)
  python v2_f022_handoff.py gate                 docs/v2_f022/handoff.json: expert references, baselines, the predeclared gate
  python v2_f022_handoff.py rollout <seed>       learned withdrawal in closed loop; refused unless the gate passed
  python v2_f022_handoff.py summary              docs/v2_f022/rollouts.json
Model: the F021 variant C (onset-balanced) seed-0 checkpoint, traces/v2/f021/model_onset_balanced_seed0.npz."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

MODEL = "traces/v2/f021/model_onset_balanced_seed0.npz"
OUT = ROOT / "traces/v2/f022"
DOCS = ROOT / "docs/v2_f022"
SCENES = [r["seed"] for r in json.loads((ROOT / "docs/v2_f017/scenes.json").read_text())["scenes"]]
MOVE_MM, DIRECTION_DEG, COMPARABLE_MM = 2.0, 45.0, 5.0
GATE = {"liftoffs_certified_min": 9, "handoffs_valid_min": 9, "first_target_feasible_fraction": 0.75, "moves_in_correct_direction_fraction": 0.75,
        "not_underpredicting_fraction": 0.75, "underprediction_ratio": 0.5, "move_window_steps": 20}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def call(seed, rel, cfg):
    import v1_task
    import v2_collect
    out = ROOT / rel
    reg = json.loads((ROOT / "docs/v1_task/registrations/reg_registration.json").read_text())
    pinned = {**v1_task.frozen(), "v1_task_worker.py": reg["sha256"]["v1_task_worker.py"]}
    bad = [p for p, h in pinned.items() if v2_collect.sha(ROOT / p) != h]
    if bad or out.exists():
        sys.exit(f"refused: frozen mismatch {bad}, output exists {out.exists()}")
    out.mkdir(parents=True)
    v1_task.WORKER = ROOT / "v2_f022_worker.py"
    t0 = time.time()
    r = v1_task.call(seed, "handoff", {**cfg, "out_dir": rel}, out / "unused_trace.json", out / "worker.log")
    if r is None or "error" in r:
        (out / "error.json").write_text(json.dumps(r, indent=1, default=str))
        sys.exit(f"failed: {(r or {}).get('error', '')[-2000:]}")
    r["wall_s"] = round(time.time() - t0, 1)
    r["provenance"] = {"config": cfg, "model_sha256": sha(ROOT / MODEL), "sha256": {p: sha(ROOT / p) for p in ("v2_f022_handoff.py", "v2_f022_worker.py", "v2_f018_worker.py", "v2_f017_worker.py", "v2_f020_phase.py", "v2_dataset.py", "v1_task_worker.py")}}
    (out / "result.json").write_text(json.dumps(r, indent=1, default=float))
    return r


def config(seed, rollout):
    return {"expert_dir": f"traces/v2/f004_val_planner/seed_{seed}", "f017_planner_dir": f"traces/v2/f017/planner/seed_{seed}", "model": MODEL,
            "gain": json.loads((ROOT / "docs/v2_f018/gain.json").read_text())["gain"], "max_steps": 750, "rollout": rollout}


def run(seed):
    if seed not in SCENES:
        sys.exit("refused: not one of the 12 preregistered F017 scenes")
    r = call(seed, f"traces/v2/f022/handoff/seed_{seed}", config(seed, False))
    print(seed, json.dumps({"liftoff": {k: r["liftoff"].get(k) for k in ("certified",)} | {"reason": r["liftoff"].get("executed", r["liftoff"]).get("reason")}, "handoff_valid": (r.get("handoff") or {}).get("valid")}))


# ---------------------------------------------------------------------------------------------------------------------- expert references
def expert_reference(seed):
    """The expert's own causal withdraw event in its recording, its 10-step targets from there, when it starts to move and
    in which horizontal direction it withdraws (base frame at the event). Recordings only; never a policy input."""
    import v2_dataset as DS
    import v2_f018_geometry as G
    import v2_f020_phase as P20
    meta, S = DS.load_episode(ROOT / f"traces/v2/f004_val_planner/seed_{seed}")
    p, R, yaw = S["obs.eef_pos"].astype(float), G.mats(S["obs.eef_quat"]), S["obs.base_pose"][:, 2].astype(float)
    ph, tau, ev = P20.phases_of(S, p, len(p))
    tw = ev["withdraw"]
    end = min(ev["stabilize"], len(p) - 1)
    A = np.array([G.rel(p, R, yaw, t, 10) for t in range(tw, end - 10)])
    mv = np.linalg.norm(A[:, :3], axis=1) * 1000
    tau_move = int(np.argmax(mv >= MOVE_MM)) if (mv >= MOVE_MM).any() else None
    Rb = G.Rz(yaw[tw])
    dxy = (Rb.T @ (p[end] - p[tw]))[:2]
    return {"withdraw_event_step": int(tw), "rise_at_event_mm": float((p[tw, 2] - p[ev["begin_lift"], 2]) * 1000), "eef_at_event": p[tw].tolist(), "tau_move": tau_move,
            "target_at_tau_move": A[tau_move].tolist() if tau_move is not None else None, "target_at_event": A[0].tolist(), "targets": A.tolist(),
            "withdraw_direction_xy": (dxy / max(np.linalg.norm(dxy), 1e-9)).tolist(), "withdraw_distance_mm": float(np.linalg.norm(dxy) * 1000)}


def training_mean_targets():
    import v2_dataset as DS
    import v2_f018_geometry as G
    import v2_f020_phase as P20
    src = json.loads((ROOT / "traces/v2/lerobot/f004_extract108/meta/v2_source.json").read_text())["episodes"]
    a0, am = [], []
    for e in src:
        meta, S = DS.load_episode(ROOT / e["source"])
        p, R, yaw = S["obs.eef_pos"].astype(float), G.mats(S["obs.eef_quat"]), S["obs.base_pose"][:, 2].astype(float)
        _, _, ev = P20.phases_of(S, p, len(p))
        tw, end = ev["withdraw"], min(ev["stabilize"], len(p) - 1)
        A = np.array([G.rel(p, R, yaw, t, 10) for t in range(tw, end - 10)])
        a0.append(A[0])
        mv = np.linalg.norm(A[:, :3], axis=1) * 1000
        if (mv >= MOVE_MM).any():
            am.append(A[int(np.argmax(mv >= MOVE_MM))])
    return np.mean(a0, 0), np.mean(am, 0), len(a0)


def angle_xy(v, u):
    v = np.asarray(v[:2], float)
    if np.linalg.norm(v) < 1e-9:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(v @ np.asarray(u) / np.linalg.norm(v), -1, 1))))


def gate():
    tm0, tmm, n_tm = training_mean_targets()
    sweep_taus = None
    rows = {}
    for s in SCENES:
        f = OUT / "handoff" / f"seed_{s}" / "result.json"
        r = json.loads(f.read_text())
        ex = expert_reference(s)
        row = {"checkpoint": r["checkpoint"], "liftoff": r["liftoff"], "expert": {k: v for k, v in ex.items() if k != "targets"}}
        h = r.get("handoff")
        if h:
            sweep = {int(k): np.array(v) for k, v in h["progress_sweep_targets"].items()}
            sweep_taus = sorted(sweep)
            A0 = np.array(h["first_target"])
            comparable = float(np.linalg.norm(np.array(h["eef"]) - np.array(ex["eef_at_event"])) * 1000)
            tm = ex["tau_move"]
            window = [t for t in sweep_taus if tm is not None and t <= tm + GATE["move_window_steps"]]
            moves = [t for t in window if np.linalg.norm(sweep[t][:3]) * 1000 >= MOVE_MM and angle_xy(sweep[t], ex["withdraw_direction_xy"]) <= DIRECTION_DEG]
            t_at = next((t for t in sweep_taus if tm is not None and t >= tm), sweep_taus[-1])
            exp_mag = float(np.linalg.norm(ex["target_at_tau_move"][:3]) * 1000) if tm is not None else None
            pred_mag = float(np.linalg.norm(sweep[t_at][:3]) * 1000)
            row["handoff"] = {"valid": h["valid"], "rise_mm": h["rise_mm"], "history_translation_mm": h["history_translation_mm"], "distance_to_expert_event_state_mm": comparable, "comparable": comparable <= COMPARABLE_MM,
                              "first_target_mm": (A0[:3] * 1000).round(2).tolist(), "first_target_translation_mm": float(np.linalg.norm(A0[:3]) * 1000), "first_target_rotation_rad": float(np.linalg.norm(A0[3:])),
                              "first_target_direction_error_deg": angle_xy(A0, ex["withdraw_direction_xy"]), "expert_target_at_event_mm": (np.array(ex["target_at_event"][:3]) * 1000).round(2).tolist(),
                              "first_target_error_vs_expert_event_mm": float(np.linalg.norm(A0[:3] - np.array(ex["target_at_event"][:3])) * 1000),
                              "progress_sweep_translation_mm": {str(t): float(np.linalg.norm(sweep[t][:3]) * 1000) for t in sweep_taus},
                              "progress_sweep_direction_error_deg": {str(t): angle_xy(sweep[t], ex["withdraw_direction_xy"]) for t in sweep_taus},
                              "moves_in_correct_direction_within_window": bool(moves), "first_correct_move_tau": moves[0] if moves else None,
                              "at_expert_move_onset": {"sweep_tau": t_at, "predicted_translation_mm": pred_mag, "expert_translation_mm": exp_mag, "ratio": (pred_mag / exp_mag) if exp_mag else None,
                                                       "error_mm": float(np.linalg.norm(sweep[t_at][:3] - np.array(ex["target_at_tau_move"][:3])) * 1000) if tm is not None else None},
                              "training_mean_at_move_onset_error_mm": float(np.linalg.norm(tmm[:3] - np.array(ex["target_at_tau_move"][:3])) * 1000) if tm is not None else None,
                              "constant_motion_translation_mm": h["history_translation_mm"], "first_target_scratch_execution": h["first_target_scratch_execution"]}
        rows[str(s)] = row
    hs = [v["handoff"] for v in rows.values() if "handoff" in v]
    n_cert = sum(v["liftoff"]["certified"] for v in rows.values())
    g = {"1_liftoff_safe_and_reproducible": {"certified": n_cert, "required": GATE["liftoffs_certified_min"], "passes": n_cert >= GATE["liftoffs_certified_min"]},
         "2_handoff_conditions": {"valid": sum(h["valid"] for h in hs), "required": GATE["handoffs_valid_min"], "passes": sum(h["valid"] for h in hs) >= GATE["handoffs_valid_min"] and all(h["valid"] for h in hs)}}
    feas = float(np.mean([h["first_target_scratch_execution"]["feasible"] for h in hs])) if hs else 0.0
    move = float(np.mean([h["moves_in_correct_direction_within_window"] for h in hs])) if hs else 0.0
    g["3_first_target_feasible_and_moving"] = {"feasible_fraction": feas, "moves_in_correct_direction_fraction": move, "required": GATE["first_target_feasible_fraction"],
                                               "passes": feas >= GATE["first_target_feasible_fraction"] and move >= GATE["moves_in_correct_direction_fraction"]}
    ratios = [h["at_expert_move_onset"]["ratio"] for h in hs if h["at_expert_move_onset"]["ratio"] is not None]
    nu = float(np.mean([x >= GATE["underprediction_ratio"] for x in ratios])) if ratios else 0.0
    g["4_no_systematic_underprediction"] = {"fraction_not_underpredicting": nu, "median_ratio": float(np.median(ratios)) if ratios else None, "required": GATE["not_underpredicting_fraction"], "passes": nu >= GATE["not_underpredicting_fraction"]}
    g["passed"] = all(v["passes"] for v in g.values() if isinstance(v, dict))
    res = {"feature": "V2-F022", "model": MODEL, "model_sha256": sha(ROOT / MODEL), "gate_definition": GATE, "definitions": {"move_mm": MOVE_MM, "direction_deg": DIRECTION_DEG, "comparable_mm": COMPARABLE_MM},
           "training_mean": {"episodes": n_tm, "target_at_withdraw_event_mm": (tm0[:3] * 1000).round(2).tolist(), "target_at_move_onset_mm": (tmm[:3] * 1000).round(2).tolist()}, "gate": g, "scenes": rows}
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "handoff.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(g, indent=1))
    for k, v in rows.items():
        h = v.get("handoff") or {}
        lo = v["liftoff"].get("executed", v["liftoff"])
        print(k, "lift", v["liftoff"]["certified"], lo.get("reason", "")[:40], "rise %.1f arm %.1f track %.2f" % (lo.get("final_rise_mm", 0), lo.get("min_arm_clear_mm", 0), lo.get("max_tracking_error_mm", 0)),
              "| hand", h.get("valid"), "cmp %.1f" % h.get("distance_to_expert_event_state_mm", -1), "A0", h.get("first_target_mm"), "exp", h.get("expert_target_at_event_mm"), "tau_move", v["expert"]["tau_move"],
              "move", h.get("first_correct_move_tau"), "ratio", (h.get("at_expert_move_onset") or {}).get("ratio"), "feas", (h.get("first_target_scratch_execution") or {}).get("feasible"))


def rollout(seed):
    g = json.loads((DOCS / "handoff.json").read_text())
    if not g["gate"]["passed"]:
        sys.exit("refused: the F022 handoff gate did not pass")
    if seed not in SCENES or not g["scenes"][str(seed)]["liftoff"]["certified"]:
        sys.exit("refused: scene not certified")
    r = call(seed, f"traces/v2/f022/rollout/seed_{seed}", config(seed, True))
    print(seed, json.dumps({k: r["rollout"][k] for k in ("extraction_success", "ended_by", "stop")}))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "run":
        run(int(a[2]))
    elif len(a) > 1 and a[1] == "gate":
        gate()
    elif len(a) > 2 and a[1] == "rollout":
        rollout(int(a[2]))
    else:
        sys.exit(__doc__)
