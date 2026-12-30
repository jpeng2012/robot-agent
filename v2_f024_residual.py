#!/usr/bin/env python3
"""F024: phase-conditioned learning vs deterministic per-phase constants for post-lift hold and withdrawal onset (offline).

  <training env python> v2_f024_residual.py run <out.json>

REVISED PHASES (representation A, causal F020 interface otherwise unchanged):
  approach / grasp_hold / lift / stabilize   F020 rules
  withdraw_hold   from lift-off end (F020 withdraw event) until begin_withdraw, or until the reposition starts
  reposition      harness-owned sideways move and rotation (reorienting episodes only); EXCLUDED from the learned objective
  withdraw_move   from begin_withdraw on
begin_withdraw, as the harness would provide it:
  non-reorienting episodes: lift-off end + 9 steps (the F023 designed hold; causal)
  reorienting episodes:     completion of the harness's own reposition
OFFLINE CONSTRUCTION (oracle, labelled as such): whether an episode repositions and where the reposition ends are read
from the expert recording (its reorient segment; the F023 sustained-outward onset; the first sustained motion after
lift-off end). Online, the harness knows both because it plans and executes the reposition itself. No planner route ID,
timer or future information is a model input.

PREDICTORS (identical held-out rows):
  A constants   withdraw_hold 0; withdraw_move the training-mean target over its first 5 steps; other phases the training
                per-phase mean
  B phase MLP   F021-C network and recipe (dense rows, lift-onset x8, matched 2,600-step budget), inputs 26-D state + 6-D
                history + 6-D phase one-hot + progress
  C residual    the same network predicting r with  dp = dp_c + r_p,  dR = exp(r_w) dR_c  (left-multiplied in the base frame,
                as representation A); output layer zero-initialised and targets scaled but not shifted, so r = 0 is the
                starting and an always-available solution
The drawer axis (F023, privileged) is used only to score outward / perpendicular motion, never as an input."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PHASES = ("approach", "grasp_hold", "lift", "withdraw_hold", "withdraw_move", "stabilize")
HOLD_STEPS = 9                        # F023 designed hold (median training delay)
ONSET_ROWS = 5                        # the first 5 withdraw_move steps form the onset set and define its constant
MOVE_MPS, MOVE_RADPS, MOVE_RUN = 0.002, 0.02, 5     # "sustained motion": 5 consecutive steps above 2 mm/s or 0.02 rad/s (F023 stillness thresholds)
CRIT = {"hold_drift_mm": 0.5, "hold_inward_fraction": 0.05, "onset_outward_ratio": 0.8, "onset_median_deg": 15.0, "onset_within30_fraction": 0.9,
        "onset_downward_fraction": 0.05, "endpoint_improvement": 0.10, "phase_regression_mm": 0.3}
F021_REF = {"approach": 7.081936920989267, "grasp_hold": 1.6370577283261447, "lift": 1.9466957176682989, "stabilize": 0.8543991734554326}       # docs/v2_f021/results.json, variant C


def revised_phases(e, audit_row):
    """Revised phase per F018 row of one episode, the progress counter, and the boundaries (see module docstring)."""
    import v2_f023_withdraw as W
    t = e["t"]
    old = e["phase"]                                           # F020: 0 approach 1 grasp_hold 2 lift 3 withdraw 4 stabilize
    p, R = e["p"], e["R"]
    le = audit_row["lift_off_end"]
    reo = audit_row["expert_activity_descriptive"]["reorients"]
    if reo:
        lin = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1) * 20.0]
        ang = np.r_[0.0, [W.rot_between(R[k - 1], R[k]) * 20.0 for k in range(1, len(p))]]
        moving = (lin > MOVE_MPS) | (ang > MOVE_RADPS)
        on = audit_row["onset"]
        rs = next((k for k in range(le, on) if moving[k:k + MOVE_RUN].all()), on)
        bw = on
    else:
        rs = bw = le + HOLD_STEPS
    ph = np.full(len(t), -1)
    for i, (tt, o) in enumerate(zip(t, old)):
        if o in (0, 1, 2):
            ph[i] = o
        elif o == 4:
            ph[i] = 5
        elif o == 3:
            ph[i] = 3 if tt < rs else (4 if tt >= bw else -2)       # -2: reposition (excluded)
    # progress: steps since entering the current revised phase (rows are consecutive steps of the episode)
    tau = np.zeros(len(t))
    prev, s0 = None, 0
    for i, tt in enumerate(t):
        if ph[i] != prev:
            prev, s0 = ph[i], tt
        tau[i] = tt - s0
    return ph, tau, {"lift_off_end": le, "reposition_start": rs if reo else None, "begin_withdraw": bw, "reorients": bool(reo)}


def compose(dp_c, rv_c, r):
    """g = g_c (+) r: translation added, rotation left-composed (base frame), as representation A."""
    dp = dp_c + r[:, :3]
    rv = (Rotation.from_rotvec(r[:, 3:]) * Rotation.from_rotvec(rv_c)).as_rotvec()
    return np.concatenate([dp, rv], 1)


def residual_of(A, dp_c, rv_c):
    return np.concatenate([A[:, :3] - dp_c, (Rotation.from_rotvec(A[:, 3:]) * Rotation.from_rotvec(rv_c).inv()).as_rotvec()], 1)


def run(out):
    import torch
    import v2_f018_geometry as G
    import v2_f019_policy as P19
    import v2_f020_phase as P20
    import v2_f021_sampling as F21
    import v2_f023_withdraw as W
    audit = json.loads((ROOT / "docs/v2_f023/audit.json").read_text())
    arow = {r["episode"]: r for split in audit["episodes"].values() for r in split}
    data, train_eps, val = P20.load()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    stride = {d: G.feature_rows(data, d)[0] for d in train_eps + val}
    N_STRIDE = int(sum(stride[d].sum() for d in train_eps))
    info = {}
    for d in train_eps + val:
        ph, tau, b = revised_phases(data[d], arow[d])
        data[d]["ph24"], data[d]["tau24"] = ph, tau
        info[d] = b
        u, _ = W.drawer(arow[d]["seed"])
        yaw = data[d]["yaw"][data[d]["t"]]
        data[d]["u_base"] = np.stack([np.cos(yaw) * u[0] + np.sin(yaw) * u[1], -np.sin(yaw) * u[0] + np.cos(yaw) * u[1]], 1)

    def x_of(d, m):
        e = data[d]
        return np.concatenate([e["X"][m], e["hist"][m], np.eye(len(PHASES))[e["ph24"][m]], np.minimum(e["tau24"][m], 300)[:, None] / P20.PROGRESS_SCALE], 1).astype(np.float32)

    def onset_mask(d):
        e = data[d]
        return (e["ph24"] == 4) & (e["tau24"] < ONSET_ROWS)

    # ---- constants (training only)
    cons = {}
    for k, name in enumerate(PHASES):
        rows = np.concatenate([data[d]["A"][(onset_mask(d) if k == 4 else data[d]["ph24"] == k)] for d in train_eps])
        if k == 3:
            cons[k] = np.zeros(6)
        else:
            dp = rows[:, :3].mean(0)
            rv = Rotation.from_rotvec(rows[:, 3:]).mean().as_rotvec()
            cons[k] = np.r_[dp, rv]
    const_of = lambda ph: np.stack([cons[int(k)] for k in ph])

    # ---- residual learnability (training rows, before any model)
    def residual_rows(eps, which):
        R_, X_, E_ = [], [], []
        for i, d in enumerate(eps):
            e = data[d]
            m = onset_mask(d) if which == "onset" else (e["ph24"] == 3)
            if not m.any():
                continue
            c = const_of(e["ph24"][m])
            R_.append(residual_of(e["A"][m], c[:, :3], c[:, 3:]))
            X_.append(x_of(d, m))
            E_ += [i] * int(m.sum())
        return np.concatenate(R_), np.concatenate(X_), np.array(E_)

    learnab = {}
    for which in ("hold", "onset"):
        Rr, Xr, Er = residual_rows(train_eps, which)
        tm, rm = np.linalg.norm(Rr[:, :3], axis=1) * 1000, np.linalg.norm(Rr[:, 3:], axis=1)
        # between-episode share of the residual variance (scene consistency vs within-episode variation)
        ep_means = np.stack([Rr[Er == i].mean(0) for i in np.unique(Er)])
        between = float(ep_means[:, :3].var(0).sum() / max(Rr[:, :3].var(0).sum(), 1e-18))
        # 5-fold episode-grouped ridge regression of the residual on the causal inputs (normalized on the training folds)
        folds = np.unique(Er) % 5
        pred = np.zeros_like(Rr)
        for f in range(5):
            tr_, te_ = np.isin(Er, np.unique(Er)[folds != f]), np.isin(Er, np.unique(Er)[folds == f])
            mu, sd = Xr[tr_].mean(0), Xr[tr_].std(0) + 1e-6
            Z = (Xr - mu) / sd
            Zt = np.c_[Z[tr_], np.ones(tr_.sum())]
            Wt = np.linalg.solve(Zt.T @ Zt + 10.0 * np.eye(Zt.shape[1]), Zt.T @ Rr[tr_])
            pred[te_] = np.c_[Z[te_], np.ones(te_.sum())] @ Wt
        r2 = 1 - ((pred - Rr) ** 2).sum(0) / ((Rr - Rr.mean(0)) ** 2).sum(0)
        learnab[which] = {"rows": int(len(Rr)), "episodes": int(len(np.unique(Er))), "translation_residual_mean_mm": (Rr[:, :3].mean(0) * 1000).tolist(), "translation_residual_sd_mm": (Rr[:, :3].std(0) * 1000).tolist(),
                          "rotation_residual_sd_rad": Rr[:, 3:].std(0).tolist(), "translation_magnitude_mm_p10_p50_p90_p99": np.percentile(tm, [10, 50, 90, 99]).tolist(),
                          "rotation_magnitude_rad_p10_p50_p90_p99": np.percentile(rm, [10, 50, 90, 99]).tolist(), "between_episode_variance_share_translation": between,
                          "ridge_r2_episode_grouped_cv_by_component": r2.tolist(), "ridge_r2_translation_mean": float(r2[:3].mean())}

    # ---- held-out evaluation rows (identical for A, B, C)
    def eval_set(eps, which):
        out_ = {}
        for d in eps:
            e = data[d]
            m = onset_mask(d) if which == "onset" else (e["ph24"] == 3)
            if m.any():
                out_[d] = m
        return out_
    hold_v, onset_v = eval_set(val, "hold"), eval_set(val, "onset")
    cat = lambda sel, f: np.concatenate([f(d, m) for d, m in sel.items()])
    Yh, Yo = cat(hold_v, lambda d, m: data[d]["A"][m]), cat(onset_v, lambda d, m: data[d]["A"][m])
    Uh, Uo = cat(hold_v, lambda d, m: data[d]["u_base"][m]), cat(onset_v, lambda d, m: data[d]["u_base"][m])
    Eo = np.concatenate([[d] * int(m.sum()) for d, m in onset_v.items()])
    Eh = np.concatenate([[d] * int(m.sum()) for d, m in hold_v.items()])

    def scores(P, Y, U, kind):
        dp, dpt = P[:, :3], Y[:, :3]
        dout = (dp[:, :2] * U).sum(1)
        tout = (dpt[:, :2] * U).sum(1)
        hor = np.linalg.norm(dp[:, :2], axis=1)
        ang = np.degrees(np.arccos(np.clip(dout / np.maximum(hor, 1e-12), -1, 1)))
        err = np.linalg.norm(dp - dpt, axis=1) * 1000
        rerr = (Rotation.from_rotvec(P[:, 3:]) * Rotation.from_rotvec(Y[:, 3:]).inv()).magnitude()
        drift = np.linalg.norm(dp, axis=1) * 1000
        s = {"rows": int(len(P)), "endpoint_translation_error_mm": float(err.mean()), "endpoint_rotation_error_rad": float(rerr.mean())}
        if kind == "hold":
            s.update({"drift_mm_mean": float(drift.mean()), "drift_mm_median": float(np.median(drift)), "inward_over_1mm_fraction": float((dout < -0.001).mean()), "drift_le_0p5mm_fraction": float((drift <= 0.5).mean()),
                      "expert_motion_mm_mean": float(np.linalg.norm(dpt, axis=1).mean() * 1000)})
        else:
            s.update({"outward_mm_mean": float(dout.mean() * 1000), "expert_outward_mm_mean": float(tout.mean() * 1000), "outward_ratio": float(dout.mean() / tout.mean()),
                      "direction_error_deg_median": float(np.median(ang)), "within_30deg_fraction": float((ang <= 30).mean()), "downward_over_1mm_fraction": float((dp[:, 2] < -0.001).mean()),
                      "perpendicular_mm_mean": float(np.linalg.norm(dp[:, :2] - dout[:, None] * U, axis=1).mean() * 1000)})
        return s

    def per_scene(P, Y, U, E):
        return {Path(d).name: scores(P[E == d], Y[E == d], U[E == d], "onset") for d in np.unique(E)}

    def fit(X, Y, P, T, seed, residual):
        """F021-C recipe; residual=True: targets are residuals, scaled not shifted, zero-initialised output layer."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        onset_d = (P == 2) & (T < F21.ONSET_STEPS)
        steps_per_epoch = int(np.ceil(N_STRIDE / G.NET["batch"]))
        xm, xs = X.mean(0), X.std(0) + 1e-6
        ym, ys = (np.zeros(Y.shape[1], np.float32) if residual else Y.mean(0)), Y.std(0) + 1e-9
        dims = [X.shape[1]] + G.NET["hidden"]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.GELU()]
        last = torch.nn.Linear(dims[-1], Y.shape[1])
        if residual:
            torch.nn.init.zeros_(last.weight)
            torch.nn.init.zeros_(last.bias)
        net = torch.nn.Sequential(*layers, last).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=G.NET["lr"], weight_decay=G.NET["weight_decay"])
        Xt, Yt = torch.tensor((X - xm) / xs, device=dev), torch.tensor((Y - ym) / ys, device=dev)
        g = torch.Generator(device="cpu").manual_seed(seed)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, G.NET["epochs"])
        pool = np.concatenate([np.arange(len(X))] + [np.nonzero(onset_d)[0]] * (F21.ONSET_RATIO - 1))
        stream = []
        for _ in range(G.NET["epochs"]):
            for _ in range(steps_per_epoch):
                while len(stream) < G.NET["batch"]:
                    stream += torch.from_numpy(pool)[torch.randperm(len(pool), generator=g)].tolist()
                idx = torch.tensor(stream[:G.NET["batch"]])
                stream = stream[G.NET["batch"]:]
                loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        lin = [m for m in net if isinstance(m, torch.nn.Linear)]
        return {"layers": len(lin), "xm": xm, "xs": xs, "ym": ym.astype(np.float64), "ys": ys, **{f"W{i}": l.weight.detach().cpu().numpy().astype(np.float64) for i, l in enumerate(lin)},
                **{f"b{i}": l.bias.detach().cpu().numpy().astype(np.float64) for i, l in enumerate(lin)}}

    # training rows: dense, reposition excluded
    Xtr, Ytr, Ptr, Ttr, Pold = [], [], [], [], []
    for d in train_eps:
        e = data[d]
        m = e["ph24"] >= 0
        Xtr.append(x_of(d, m))
        Ytr.append(e["A"][m].astype(np.float32))
        Ptr.append(e["phase"][m])                                    # F020 phase, for the F021 lift-onset oversampling window
        Ttr.append(e["tau"][m])
        Pold.append(e["ph24"][m])
    Xtr, Ytr, Ptr, Ttr, Pold = map(np.concatenate, (Xtr, Ytr, Ptr, Ttr, Pold))
    Ctr = const_of(Pold)
    Rtr = residual_of(Ytr.astype(np.float64), Ctr[:, :3], Ctr[:, 3:]).astype(np.float32)
    Xh, Xo = cat(hold_v, x_of), cat(onset_v, x_of)
    Ch, Co = const_of(cat(hold_v, lambda d, m: data[d]["ph24"][m])), const_of(cat(onset_v, lambda d, m: data[d]["ph24"][m]))
    # per-phase held-out rows (stride 4, as F018-F023), revised phases, reposition excluded
    Xv, Yv, Pv = [], [], []
    for d in val:
        e = data[d]
        m = stride[d] & (e["ph24"] >= 0)
        Xv.append(x_of(d, m))
        Yv.append(e["A"][m])
        Pv.append(e["ph24"][m])
    Xv, Yv, Pv = np.concatenate(Xv), np.concatenate(Yv), np.concatenate(Pv)
    Cv = const_of(Pv)

    def per_phase(P):
        err = np.linalg.norm(P[:, :3] - Yv[:, :3], axis=1) * 1000
        return {PHASES[k]: float(err[Pv == k].mean()) for k in range(len(PHASES)) if (Pv == k).any()} | {"all": float(err.mean())}

    res = {"feature": "V2-F024", "phases": PHASES, "boundaries": {Path(d).name: info[d] for d in train_eps + val}, "constants_training_only": {PHASES[k]: v.tolist() for k, v in cons.items()},
           "residual_learnability_training": learnab, "sets": {"hold_rows": int(len(Yh)), "hold_episodes": len(hold_v), "onset_rows": int(len(Yo)), "onset_episodes": len(onset_v)},
           "training_rows": {"dense_excluding_reposition": int(len(Xtr)), "reposition_rows_excluded": int(sum(((data[d]["ph24"] == -2)).sum() for d in train_eps))},
           "criteria": CRIT, "f021_reference_per_phase_mm": F021_REF, "predictors": {}}
    A_h, A_o = Ch, Co
    res["predictors"]["A_constants"] = {"hold": scores(A_h, Yh, Uh, "hold"), "onset": scores(A_o, Yo, Uo, "onset"), "per_phase": per_phase(Cv), "per_scene_onset": per_scene(A_o, Yo, Uo, Eo)}
    for name, residual in (("B_phase_mlp", False), ("C_residual_mlp", True)):
        seeds = []
        for s in G.SEEDS:
            M = fit(Xtr, Rtr if residual else Ytr, Ptr, Ttr, s, residual)
            if s == 0:
                MODEL = ROOT / f"traces/v2/f024/model_{name}_seed0.npz"
                MODEL.parent.mkdir(parents=True, exist_ok=True)
                np.savez(MODEL, **M)
            f = (lambda X, C: compose(C[:, :3], C[:, 3:], P19.forward(M, X))) if residual else (lambda X, C: P19.forward(M, X))
            Ph, Po, Pvv = f(Xh, Ch), f(Xo, Co), f(Xv, Cv)
            seeds.append({"seed": s, "hold": scores(Ph, Yh, Uh, "hold"), "onset": scores(Po, Yo, Uo, "onset"), "per_phase": per_phase(Pvv), "per_scene_onset": per_scene(Po, Yo, Uo, Eo)})
            if residual:
                rr = P19.forward(M, Xo)
                seeds[-1]["onset_residual_magnitude_mm_mean"] = float(np.linalg.norm(rr[:, :3], axis=1).mean() * 1000)
        mean = lambda key: {k: float(np.mean([x[key][k] for x in seeds])) for k in seeds[0][key] if isinstance(seeds[0][key][k], (int, float))}
        res["predictors"][name] = {"seeds": seeds, "mean_over_seeds": {"hold": mean("hold"), "onset": mean("onset"), "per_phase": mean("per_phase")}}
        print(name, json.dumps(res["predictors"][name]["mean_over_seeds"]), flush=True)
    # ---- criteria
    def judge(hold, onset, per_ph, base_err, seed_errs=None):
        c = {"1_hold": hold["drift_mm_mean"] <= CRIT["hold_drift_mm"] and hold["inward_over_1mm_fraction"] <= CRIT["hold_inward_fraction"],
             "2_outward": onset["outward_ratio"] >= CRIT["onset_outward_ratio"],
             "3_direction": onset["direction_error_deg_median"] <= CRIT["onset_median_deg"] and onset["within_30deg_fraction"] >= CRIT["onset_within30_fraction"],
             "4_downward": onset["downward_over_1mm_fraction"] <= CRIT["onset_downward_fraction"]}
        if seed_errs is not None:
            c["5_endpoint_10pct_better_than_A_every_seed"] = all(e_ <= (1 - CRIT["endpoint_improvement"]) * base_err for e_ in seed_errs)
            c["6_no_phase_regression"] = all(per_ph[k] - F021_REF[k] <= CRIT["phase_regression_mm"] for k in F021_REF if k in per_ph)
        return c
    a = res["predictors"]["A_constants"]
    base_err = a["onset"]["endpoint_translation_error_mm"]
    res["decision"] = {"A_constants": judge(a["hold"], a["onset"], a["per_phase"], base_err)}
    for name in ("B_phase_mlp", "C_residual_mlp"):
        r = res["predictors"][name]
        res["decision"][name] = judge(r["mean_over_seeds"]["hold"], r["mean_over_seeds"]["onset"], r["mean_over_seeds"]["per_phase"], base_err, [x["onset"]["endpoint_translation_error_mm"] for x in r["seeds"]])
    A_behaviour = all(res["decision"]["A_constants"].values())
    learned_better = any(res["decision"][n].get("5_endpoint_10pct_better_than_A_every_seed") for n in ("B_phase_mlp", "C_residual_mlp"))
    res["decision"]["recommendation"] = ("deterministic execution (constants meet the behavioural criteria; no learned model is 10% better on every seed)" if A_behaviour and not learned_better
                                         else "learned model justified" if learned_better and any(all(res["decision"][n].values()) for n in ("B_phase_mlp", "C_residual_mlp"))
                                         else "neither: see findings")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"learnability": learnab, "A": {"hold": a["hold"], "onset": a["onset"]}, "decision": res["decision"]}, indent=1, default=float))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "run":
        run(a[2])
    else:
        sys.exit(__doc__)
