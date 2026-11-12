#!/usr/bin/env python3
"""F042 E1b telemetry analysis (evaluation-only, uncommitted; reads the E1a trace, no simulator, no motion).

  python f042_e1b_analysis.py <out.json>      (robocasa env python, -I)

Characterises commanded vs observed hand displacement in the E1a physical run and fits the per-step response model
    d_k = a * d_{k-1} + b * u_k        (d: observed grip-site displacement in step k, u: commanded delta of step k)
on the free phases only (15 mm cap); the descent (4 mm cap) is the held-out test. Same form for rotation (transit).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "traces/f042_e1a_v1/e1a_seed_18.json"
FREE = ("lateral", "transit", "pre_grasp")


def rot(q):  # wxyz -> Rotation
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


def fit(D, U, idx):
    X = np.column_stack([D[idx - 1].ravel(), U[idx].ravel()])
    y = D[idx].ravel()
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(c[0]), float(c[1]), float(np.sqrt(np.mean((X @ c - y) ** 2)))


def main(out):
    T = json.loads(SRC.read_text())["physical"]["trace"]
    ph = np.array([t["phase"] for t in T])
    E = np.array([t["eef"] for t in T])
    U = np.array([t["action_dpos"] for t in T])
    UR = np.array([t["action_drot"] for t in T])
    D = np.vstack([np.zeros(3), np.diff(E, axis=0)])           # D[k]: displacement produced by action k (k >= 1)
    R = [rot(t["eef_quat"]) for t in T]
    W = np.vstack([np.zeros(3)] + [(R[k] * R[k - 1].inv()).as_rotvec() for k in range(1, len(T))])
    k = np.arange(len(T))
    free = np.isin(ph, FREE) & (k >= 2)
    desc = (ph == "descend") & (k >= 2)
    a, b, rms = fit(D, U, k[free])
    res = {"source": str(SRC.relative_to(ROOT)), "model": "d_k = a d_{k-1} + b u_k", "fit_phases": FREE,
           "position": {"a": a, "b": b, "rms_m": rms, "steady_state_gain": b / (1 - a), "n": int(free.sum())}}
    # held-out: descent (4 mm cap)
    pred = a * D[k[desc] - 1] + b * U[k[desc]]
    res["position"]["heldout_descend"] = {"rms_m": float(np.sqrt(np.mean((pred - D[k[desc]]) ** 2))), "n": int(desc.sum()),
                                          "fit_on_descend_only": dict(zip(("a", "b", "rms_m"), fit(D, U, k[desc])))}
    rsel = (ph == "transit") & (k >= 2)
    ar, br, rr = fit(W, UR, k[rsel])
    res["rotation"] = {"a": ar, "b": br, "rms_rad": rr, "steady_state_gain": br / (1 - ar), "n": int(rsel.sum()), "fit_phase": "transit"}
    # theory: achieved-goal delta OSC, kp/kd -> steady velocity kp*delta/kd; per 0.05 s step
    res["theory"] = {"kp": 150.0, "kd": 24.4949, "dt_s": 0.05, "steady_gain_if_offset_constant": 150.0 / 24.4949 * 0.05}
    # per-phase commanded vs observed
    per = {}
    for name in ("lateral", "transit", "pre_grasp", "descend"):
        s = ph == name
        cmd, obs = np.linalg.norm(U[s], axis=1), np.linalg.norm(D[s], axis=1)
        per[name] = {"steps": int(s.sum()), "mean_cmd_step_m": float(cmd.mean()), "max_cmd_step_m": float(cmd.max()), "mean_obs_step_m": float(obs.mean()),
                     "max_obs_step_m": float(obs.max()), "obs_over_cmd": float(obs.sum() / cmd.sum()), "path_m": float(obs.sum()),
                     "mean_speed_m_s": float(obs.mean() * 20), "share_steps_cmd_at_cap": float((cmd > 0.98 * cmd.max()).mean())}
    res["per_phase"] = per
    # descent profile in 2 cm bands of grip-site height
    s = np.where(ph == "descend")[0]
    bands = []
    z = E[s, 2]
    for hi in np.arange(1.02, 0.80, -0.02):
        m = s[(z <= hi) & (z > hi - 0.02)]
        if len(m) < 3:
            continue
        lag = np.array([T[i]["pos_err_m"] for i in m])
        bands.append({"z_from": round(float(hi), 3), "z_to": round(float(hi - 0.02), 3), "steps": int(len(m)), "cmd_dz_mm": float(-U[m, 2].mean() * 1e3),
                      "obs_dz_mm": float(-D[m, 2].mean() * 1e3), "obs_over_cmd": float(D[m, 2].mean() / U[m, 2].mean()),
                      "lateral_obs_mm_per_step": float(np.linalg.norm(D[m, :2], axis=1).mean() * 1e3), "target_lag_mm": float(lag.mean() * 1e3),
                      "te_mm": float(np.mean([T[i]["te_m"] for i in m]) * 1e3), "arm_clear_m": float(min(T[i]["arm_clear_m"] for i in m)),
                      "min_joint_margin": float(min(min(T[i]["joint_margins"]) for i in m)),
                      "max_abs_dq_per_step": float(np.max(np.abs(np.diff(np.array([T[i]["q"] for i in m]), axis=0))))})
    res["descend_bands"] = bands
    res["descend_first_steps_obs_dz_mm"] = [round(float(-D[i, 2] * 1e3), 3) for i in s[:8]]
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("position", "rotation", "theory", "per_phase")}, indent=1))
    for b_ in bands:
        print(b_)
    print(res["descend_first_steps_obs_dz_mm"])


if __name__ == "__main__":
    main(sys.argv[1])
