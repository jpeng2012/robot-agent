#!/usr/bin/env python3
"""F023: withdrawal transition and geometry-conditioning audit (offline; no closed-loop runs).

  <simulator env python> v2_f023_withdraw.py audit <out.json>     expert transition timing, readiness rules, hold/onset sets
  <training env python>  v2_f023_withdraw.py learn <out.json>     baseline (F021-C) vs drawer-axis-conditioned predictor; hold /
                                                                  onset evaluations; axis-rotation ablations; per-phase errors
  <simulator env python> v2_f023_withdraw.py handoff <out.json>   F022 scripted handoff states vs the expert's own states
  <simulator env python> v2_f023_withdraw.py ablate <out.json>    drawer-axis spread in the base frame; in-range axis-rotation ablation

Drawer outward axis: traces/v2/f023/drawer/seed_<s>.json (v2_f023_scene_worker.py), read from the registered simulation
model at reset. PRIVILEGED oracle input. Expert phase labels are used only to describe what the expert was doing, never
as a criterion or an input.

Sustained withdrawal onset (predeclared): the first step t at or after the end of lift-off (the F020 causal withdraw
event: rise >= 20 mm and speed < 5 mm/s) at which the end-effector's outward displacement along the drawer axis grows by
at least 1 mm over the next 5 steps, 3 mm over 10 steps and 8 mm over 20 steps. Sensitivity: thresholds x0.5 and x2.
The windows look forward, so at typical speeds the onset can precede the first moving step by up to 4 steps.
Hold set A: rows in [lift-off end, onset - 10] whose expert 10-step target moves <= 1 mm and <= 0.01 rad.
Onset set B: rows onset .. onset + 4."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

DRAWER = ROOT / "traces/v2/f023/drawer"
ONSET = {"k5": 1.0, "k10": 3.0, "k20": 8.0}                     # mm of outward growth over 5 / 10 / 20 steps
HOLD_MM, HOLD_RAD = 1.0, 0.01
STILL_MPS, STILL_RADPS, STILL_STEPS = 0.002, 0.02, 5            # readiness: linear < 2 mm/s and angular < 0.02 rad/s for 5 steps
EARLY, LATE = 2, 10                                               # rule - onset < -2 steps: early; > +10 steps: late
ORIENT_TOL_RAD = 0.02
MODEL_DIR = ROOT / "traces/v2/f023"
SCENES = (2001, 2002, 2004, 2007, 2017, 2018, 2021, 2022, 2041, 2046, 2048, 2049)


def drawer(seed):
    r = json.loads((DRAWER / f"seed_{seed}.json").read_text())
    if "error" in r or "outward_world" not in r:
        raise RuntimeError(f"no drawer axis for {seed}: {r}")
    u = np.array(r["outward_world"], float)
    u[2] = 0.0
    return u / np.linalg.norm(u), r


def recording(d):
    import v2_dataset as DS
    import v2_f018_geometry as G
    import v2_f020_phase as P20
    meta, S, P = DS.load_episode(ROOT / d, privileged=True)
    p, R, yaw = S["obs.eef_pos"].astype(float), G.mats(S["obs.eef_quat"]), S["obs.base_pose"][:, 2].astype(float)
    ph, tau, ev = P20.phases_of(S, p, len(p))
    return meta, S, P, p, R, yaw, ev


def onset_of(p, u, t0, scale=1.0):
    d = p[:, :2] @ u[:2]
    n = len(p)
    for t in range(t0, n - 20):
        if d[t + 5] - d[t] >= scale * ONSET["k5"] / 1000 and d[t + 10] - d[t] >= scale * ONSET["k10"] / 1000 and d[t + 20] - d[t] >= scale * ONSET["k20"] / 1000:
            return t
    return None


def rot_between(Ra, Rb):
    from scipy.spatial.transform import Rotation
    return float((Rotation.from_matrix(Rb) * Rotation.from_matrix(Ra).inv()).magnitude())


# ---------------------------------------------------------------------------------------------------------------------- audit
def audit_episode(d, seed):
    import v2_f018_geometry as G
    meta, S, P, p, R, yaw, ev = recording(d)
    u, dr = drawer(seed)
    bl, le = ev["begin_lift"], ev["withdraw"]
    on = onset_of(p, u, le)
    lin = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1) * 20.0]
    ang = np.r_[0.0, [rot_between(R[t - 1], R[t]) * 20.0 for t in range(1, len(p))]]
    names = [meta["phases"][l] if l >= 0 else "?" for l in S["label.phase"]]
    rec = {"episode": d, "seed": seed, "drawer_axis_check_cos": dr["cos_outward_vs_cup_to_robot"], "begin_lift": bl, "lift_off_end": le, "onset": on,
           "onset_sensitivity": {"x0.5": onset_of(p, u, le, 0.5), "x2": onset_of(p, u, le, 2.0)},
           "delay_begin_lift_to_lift_off_end": le - bl, "lift_off_rise_mm": float((p[le, 2] - p[bl, 2]) * 1000)}
    if on is None:
        return rec
    dout = (p[:, :2] - p[on, :2]) @ u[:2]
    Rb = G.Rz(yaw[on])
    A = G.rel(p, R, yaw, on, 10)
    ub = (Rb.T @ u)[:2]
    rec.update({"delay_lift_off_end_to_onset": on - le, "delay_begin_lift_to_onset": on - bl,
                "onset_rise_mm": float((p[on, 2] - p[bl, 2]) * 1000), "onset_speed_mm_s": float(lin[on] * 1000), "onset_angular_speed_rad_s": float(ang[on]),
                "onset_next10": {"outward_mm": float(dout[on + 10] * 1000), "perpendicular_mm": float(np.linalg.norm((p[on + 10, :2] - p[on, :2]) - dout[on + 10] * u[:2]) * 1000),
                                 "vertical_mm": float((p[on + 10, 2] - p[on, 2]) * 1000), "rotation_rad": float(np.linalg.norm(A[3:])), "target": A.tolist(), "drawer_axis_base_xy": ub.tolist()},
                "stabilization": {"steps": on - le, "rotation_rad": rot_between(R[le], R[on]), "translation_mm": float(np.linalg.norm(p[on] - p[le]) * 1000), "max_angular_speed_rad_s": float(ang[le:on + 1].max())},
                "clearance_mm": {"arm_at_onset": float(P["priv.arm_clear_m"][on] * 1000), "cup_at_onset": float(P["priv.obj_clear_m"][on] * 1000),
                                 "arm_min_stabilization": float(P["priv.arm_clear_m"][le:on + 1].min() * 1000), "cup_min_stabilization": float(P["priv.obj_clear_m"][le:on + 1].min() * 1000),
                                 "arm_min_next20": float(P["priv.arm_clear_m"][on:on + 21].min() * 1000), "cup_min_next20": float(P["priv.obj_clear_m"][on:on + 21].min() * 1000)},
                "expert_activity_descriptive": {"label_at_onset": names[on], "labels_in_stabilization": sorted(set(names[le:on])), "reorients": "reorient" in names[le:on]}})
    # readiness rules
    still = (lin < STILL_MPS) & (ang < STILL_RADPS)
    run = np.zeros(len(p), int)
    for t in range(1, len(p)):
        run[t] = run[t - 1] + 1 if still[t] else 0
    rec["rules"] = {"still_after_lift_off": next((t for t in range(le, len(p)) if run[t] >= STILL_STEPS), None),
                    "still_and_target_orientation_reached_PRIVILEGED": next((t for t in range(le, len(p)) if run[t] >= STILL_STEPS and rot_between(R[t], R[on]) <= ORIENT_TOL_RAD), None)}
    rec["rotation_remaining_at_rule_rad"] = {k: (rot_between(R[v], R[on]) if v is not None and v < on else 0.0) for k, v in rec["rules"].items()}
    return rec


def audit(out):
    import v2_f008_oracle as F8
    src, val = F8.episodes()
    train = [(e["source"], e["seed"]) for e in src]
    held = [(f"traces/v2/f004_val_planner/seed_{s}", s) for s in SCENES]
    rows = {"train": [audit_episode(d, s) for d, s in train], "held_out": [audit_episode(d, s) for d, s in held]}
    tr = [r for r in rows["train"] if r["onset"] is not None]
    T = int(np.median([r["delay_lift_off_end_to_onset"] for r in tr]))
    for split in rows:
        for r in rows[split]:
            if r["onset"] is not None:
                r["rules"]["fixed_timer_median_train"] = r["lift_off_end"] + T
                r["rotation_remaining_at_rule_rad"]["fixed_timer_median_train"] = None
    def rule_stats(rs, key):
        e = [r["rules"][key] - r["onset"] for r in rs if r["onset"] is not None and r["rules"][key] is not None]
        e = np.array(e)
        return {"episodes": int(len(e)), "early": int((e < -EARLY).sum()), "on_time": int(((e >= -EARLY) & (e <= LATE)).sum()), "late": int((e > LATE).sum()),
                "error_steps_median": float(np.median(e)), "error_steps_p10_p90": np.percentile(e, [10, 90]).tolist()}
    def dist(rs, f):
        v = np.array([f(r) for r in rs if r["onset"] is not None], float)
        return {"n": int(len(v)), "min": float(v.min()), "p10": float(np.percentile(v, 10)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(v.max())}
    res = {"feature": "V2-F023", "criteria": {"onset_mm": ONSET, "hold": [HOLD_MM, HOLD_RAD], "still": [STILL_MPS, STILL_RADPS, STILL_STEPS], "early_late_steps": [EARLY, LATE], "orientation_tol_rad": ORIENT_TOL_RAD},
           "fixed_timer_steps_from_training": T, "summary": {}, "episodes": rows}
    for split, rs in rows.items():
        ok = [r for r in rs if r["onset"] is not None]
        reo = [r for r in ok if r["expert_activity_descriptive"]["reorients"]]
        nre = [r for r in ok if not r["expert_activity_descriptive"]["reorients"]]
        res["summary"][split] = {
            "episodes": len(rs), "onset_found": len(ok), "drawer_axis_points_toward_robot": sum(r["drawer_axis_check_cos"] > 0.7 for r in rs),
            "onset_sensitivity_max_shift_steps": int(max(max(abs((r["onset_sensitivity"][k] or r["onset"]) - r["onset"]) for k in r["onset_sensitivity"]) for r in ok)),
            "delay_begin_lift_to_lift_off_end": dist(ok, lambda r: r["delay_begin_lift_to_lift_off_end"]), "delay_lift_off_end_to_onset": dist(ok, lambda r: r["delay_lift_off_end_to_onset"]),
            "delay_lift_off_end_to_onset_reorienting": dist(reo, lambda r: r["delay_lift_off_end_to_onset"]) if reo else None, "delay_lift_off_end_to_onset_not_reorienting": dist(nre, lambda r: r["delay_lift_off_end_to_onset"]) if nre else None,
            "stabilization_rotation_rad": dist(ok, lambda r: r["stabilization"]["rotation_rad"]), "onset_rise_mm": dist(ok, lambda r: r["onset_rise_mm"]), "onset_speed_mm_s": dist(ok, lambda r: r["onset_speed_mm_s"]),
            "onset_next10_outward_mm": dist(ok, lambda r: r["onset_next10"]["outward_mm"]), "onset_next10_vertical_mm": dist(ok, lambda r: r["onset_next10"]["vertical_mm"]), "onset_next10_perpendicular_mm": dist(ok, lambda r: r["onset_next10"]["perpendicular_mm"]),
            "arm_clear_min_next20_mm": dist(ok, lambda r: r["clearance_mm"]["arm_min_next20"]), "cup_clear_at_onset_mm": dist(ok, lambda r: r["clearance_mm"]["cup_at_onset"]),
            "reorienting_episodes": len(reo), "label_at_onset": {n: sum(r["expert_activity_descriptive"]["label_at_onset"] == n for r in ok) for n in sorted({r["expert_activity_descriptive"]["label_at_onset"] for r in ok})},
            "rules": {k: rule_stats(ok, k) for k in ("fixed_timer_median_train", "still_after_lift_off", "still_and_target_orientation_reached_PRIVILEGED")},
            "rules_reorienting_only": {k: rule_stats(reo, k) for k in ("fixed_timer_median_train", "still_after_lift_off")} if reo else None,
            "rules_not_reorienting_only": {k: rule_stats(nre, k) for k in ("fixed_timer_median_train", "still_after_lift_off")} if nre else None,
            "rotation_remaining_at_early_still_rule_rad": dist([r for r in ok if r["rules"]["still_after_lift_off"] is not None and r["rules"]["still_after_lift_off"] < r["onset"] - EARLY],
                                                              lambda r: r["rotation_remaining_at_rule_rad"]["still_after_lift_off"]) if any(r["rules"]["still_after_lift_off"] is not None and r["rules"]["still_after_lift_off"] < r["onset"] - EARLY for r in ok) else None}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"timer": T, "summary": res["summary"]}, indent=1, default=float))


# ---------------------------------------------------------------------------------------------------------------------- learn
def learn(out):
    import torch
    import v2_f018_geometry as G
    import v2_f019_policy as P19
    import v2_f020_phase as P20
    import v2_f021_sampling as F21
    A = json.loads((ROOT / "docs/v2_f023/audit.json").read_text())
    data, train_eps, val = P20.load()
    onset = {r["episode"]: r for split in A["episodes"].values() for r in split}
    seed_of = {}
    for split in A["episodes"].values():
        for r in split:
            seed_of[r["episode"]] = r["seed"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    stride = {d: G.feature_rows(data, d)[0] for d in train_eps + val}

    def axis_rows(d, rotate_deg=0.0):
        u, _ = drawer(seed_of[d])
        e = data[d]
        yaw = e["yaw"][e["t"]]
        c, s = np.cos(np.radians(rotate_deg)), np.sin(np.radians(rotate_deg))
        uw = np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]])
        return np.stack([np.cos(yaw) * uw[0] + np.sin(yaw) * uw[1], -np.sin(yaw) * uw[0] + np.cos(yaw) * uw[1]], 1)      # Rz(yaw)^T u, xy

    def inputs(d, geo, rotate_deg=0.0):
        x = P20.inputs(data[d], "phase_progress")
        return np.concatenate([x, axis_rows(d, rotate_deg).astype(np.float32)], 1) if geo else x

    def rows(eps, geo, dense, rotate_deg=0.0):
        X, Y, ph, tau, ep, t = [], [], [], [], [], []
        for d in eps:
            e = data[d]
            m = np.ones(len(e["t"]), bool) if dense else stride[d]
            X.append(inputs(d, geo, rotate_deg)[m])
            Y.append(e["A"][m].astype(np.float32))
            ph.append(e["phase"][m])
            tau.append(e["tau"][m])
            ep += [d] * int(m.sum())
            t.append(e["t"][m])
        return np.concatenate(X), np.concatenate(Y), np.concatenate(ph), np.concatenate(tau), np.array(ep), np.concatenate(t)

    def fit(X, Y, P, T, seed):                                         # = v2_f021_sampling fit, mode "balanced" (variant C)
        torch.manual_seed(seed)
        np.random.seed(seed)
        onset_d = (P == 2) & (T < F21.ONSET_STEPS)
        steps_per_epoch = int(np.ceil(N_STRIDE / G.NET["batch"]))
        xm, xs = X.mean(0), X.std(0) + 1e-6
        ym, ys = Y.mean(0), Y.std(0) + 1e-9
        dims = [X.shape[1]] + G.NET["hidden"]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.GELU()]
        net = torch.nn.Sequential(*layers, torch.nn.Linear(dims[-1], Y.shape[1])).to(dev)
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
        return {"layers": len(lin), "xm": xm, "xs": xs, "ym": ym, "ys": ys, **{f"W{i}": l.weight.detach().cpu().numpy().astype(np.float64) for i, l in enumerate(lin)},
                **{f"b{i}": l.bias.detach().cpu().numpy().astype(np.float64) for i, l in enumerate(lin)}}

    N_STRIDE = int(sum(stride[d].sum() for d in train_eps))

    def eval_rows(eps, kind):
        """Indices (into each episode's F018 rows) of hold-set or onset-set rows."""
        sel = {}
        for d in eps:
            r = onset[d]
            if r["onset"] is None:
                continue
            e = data[d]
            t = e["t"]
            mv = np.linalg.norm(e["A"][:, :3], axis=1) * 1000
            rv = np.linalg.norm(e["A"][:, 3:], axis=1)
            if kind == "hold":
                m = (t >= r["lift_off_end"]) & (t <= r["onset"] - 10) & (mv <= HOLD_MM) & (rv <= HOLD_RAD)
            else:
                m = (t >= r["onset"]) & (t <= r["onset"] + 4)
            sel[d] = np.nonzero(m)[0]
        return sel

    def metrics(Pred, Y, U, kind):
        """d_out = dp . u, d_perp = |dp - d_out u| (horizontal, base frame), vertical, rotation, alignment."""
        dp, dpt = Pred[:, :3], Y[:, :3]
        dout = (dp[:, :2] * U).sum(1)
        perp = np.linalg.norm(dp[:, :2] - dout[:, None] * U, axis=1)
        tout = (dpt[:, :2] * U).sum(1)
        hor = np.linalg.norm(dp[:, :2], axis=1)
        ang = np.degrees(np.arccos(np.clip(dout / np.maximum(hor, 1e-9), -1, 1)))
        err = np.linalg.norm(dp - dpt, axis=1) * 1000
        from scipy.spatial.transform import Rotation
        rerr = (Rotation.from_rotvec(Pred[:, 3:]) * Rotation.from_rotvec(Y[:, 3:]).inv()).magnitude()
        m = {"rows": int(len(Pred)), "translation_mm_mean": float(np.linalg.norm(dp, axis=1).mean() * 1000), "translation_mm_p90": float(np.percentile(np.linalg.norm(dp, axis=1), 90) * 1000),
             "rotation_rad_mean": float(np.linalg.norm(Pred[:, 3:], axis=1).mean()), "outward_mm_mean": float(dout.mean() * 1000), "perpendicular_mm_mean": float(perp.mean() * 1000),
             "vertical_mm_mean": float(dp[:, 2].mean() * 1000), "inward_over_1mm_fraction": float((dout < -0.001).mean()), "downward_over_1mm_fraction": float((dp[:, 2] < -0.001).mean()),
             "endpoint_error_mm_mean": float(err.mean()), "rotation_error_rad_mean": float(rerr.mean())}
        if kind == "onset":
            m.update({"expert_outward_mm_mean": float(tout.mean() * 1000), "outward_ratio_to_expert_median": float(np.median(dout / np.maximum(tout, 1e-9))),
                      "alignment_deg_median": float(np.median(ang)), "aligned_within_30deg_fraction": float((ang <= 30).mean()), "outward_at_least_half_expert_fraction": float((dout >= 0.5 * tout).mean()),
                      "vertical_error_mm_mean": float(np.abs(dp[:, 2] - dpt[:, 2]).mean() * 1000)})
        else:
            m.update({"drift_over_1mm_fraction": float((np.linalg.norm(dp, axis=1) > 0.001).mean())})
        return m

    res = {"feature": "V2-F023", "recipe": "F021 variant C (onset-balanced dense rows, ONSET_RATIO 8, matched 2,600-step budget), seeds 0-2", "privileged_input": "drawer outward unit vector (registered scene geometry), base frame xy",
           "models": {}, "sets": {}, "baselines": {}}
    hold_sel, onset_sel = eval_rows(val, "hold"), eval_rows(val, "onset")
    hold_tr, onset_tr = eval_rows(train_eps, "hold"), eval_rows(train_eps, "onset")
    gather = lambda sel, f: np.concatenate([f(d)[i] for d, i in sel.items() if len(i)]) if sel else np.zeros((0,))
    Yh, Yo = gather(hold_sel, lambda d: data[d]["A"]), gather(onset_sel, lambda d: data[d]["A"])
    Uh, Uo = gather(hold_sel, lambda d: axis_rows(d)), gather(onset_sel, lambda d: axis_rows(d))
    res["sets"] = {"hold_rows_held_out": int(len(Yh)), "hold_episodes_held_out": sum(len(i) > 0 for i in hold_sel.values()), "onset_rows_held_out": int(len(Yo)), "onset_episodes_held_out": sum(len(i) > 0 for i in onset_sel.values())}
    # baselines
    tr_hold = gather(hold_tr, lambda d: data[d]["A"])
    tr_on = gather(onset_tr, lambda d: data[d]["A"])
    tr_on_u = gather(onset_tr, lambda d: axis_rows(d))
    out_mag = float(((tr_on[:, :2] * tr_on_u).sum(1)).mean())
    vert = float(tr_on[:, 2].mean())
    const_dir = lambda U: np.concatenate([U * out_mag, np.full((len(U), 1), vert), np.zeros((len(U), 3))], 1)
    for name, fh, fo in (("hold_zero", lambda: np.zeros_like(Yh), lambda: np.zeros_like(Yo)),
                         ("training_mean_of_set", lambda: np.broadcast_to(tr_hold.mean(0), Yh.shape), lambda: np.broadcast_to(tr_on.mean(0), Yo.shape)),
                         ("constant_outward_direction_PRIVILEGED_AXIS", lambda: const_dir(Uh), lambda: const_dir(Uo))):
        res["baselines"][name] = {"hold": metrics(fh(), Yh, Uh, "hold"), "onset": metrics(fo(), Yo, Uo, "onset")}
    res["baselines"]["constant_outward_direction_PRIVILEGED_AXIS"]["definition"] = {"outward_mm": out_mag * 1000, "vertical_mm": vert * 1000, "source": "training onset rows"}
    Xv_stride = {}
    for geo in (False, True):
        name = "drawer_axis" if geo else "baseline"
        Xtr, Ytr, Ptr, Ttr, _, _ = rows(train_eps, geo, True)
        models = [fit(Xtr, Ytr, Ptr, Ttr, s) for s in G.SEEDS]
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(MODEL_DIR / f"model_{name}_seed0.npz", **models[0])
        Xh = gather(hold_sel, lambda d: inputs(d, geo))
        Xo = gather(onset_sel, lambda d: inputs(d, geo))
        Xv, Yv, Pv, _, _, _ = rows(val, geo, False)
        R = {"hold": [], "onset": [], "per_phase": [], "first_lift_held_out_abs_mm": []}
        for M in models:
            R["hold"].append(metrics(P19.forward(M, Xh), Yh, Uh, "hold"))
            R["onset"].append(metrics(P19.forward(M, Xo), Yo, Uo, "onset"))
            err = G.errors("A", P19.forward(M, Xv), Yv)["endpoint_translation_mm"]
            R["per_phase"].append({P20.PHASES[k]: float(err[Pv == k].mean()) for k in range(len(P20.PHASES)) if (Pv == k).any()} | {"all": float(err.mean())})
            scen = [P20.onset_row(f"traces/v2/f004_val_planner/seed_{s}") for s in SCENES]
            fl = []
            for o, s in zip(scen, SCENES):
                x = np.concatenate([o["x"], o["hist"], P20.one_hot(np.array([2]))[0], [0.0]]).astype(np.float32)
                if geo:
                    u, _ = drawer(s)
                    _, S_ = __import__("v2_dataset").load_episode(ROOT / f"traces/v2/f004_val_planner/seed_{s}")
                    yw = float(S_["obs.base_pose"][o["t"], 2])
                    x = np.concatenate([x, [np.cos(yw) * u[0] + np.sin(yw) * u[1], -np.sin(yw) * u[0] + np.cos(yw) * u[1]]]).astype(np.float32)
                fl.append(abs(P19.forward(M, x[None])[0][2] - o["A"][2]) * 1000)
            R["first_lift_held_out_abs_mm"].append(float(np.mean(fl)))
        mean = lambda L: {k: float(np.mean([x[k] for x in L])) for k in L[0] if isinstance(L[0][k], (int, float))}
        R["mean_over_seeds"] = {"hold": mean(R["hold"]), "onset": mean(R["onset"]), "per_phase": mean(R["per_phase"]), "first_lift_held_out_abs_mm": float(np.mean(R["first_lift_held_out_abs_mm"]))}
        if geo:                                                            # supplied axis rotated, everything else fixed (seed 0)
            abl = {}
            for deg in (90.0, -90.0, 180.0):
                Xh_r = gather(hold_sel, lambda d: inputs(d, True, deg))
                Xo_r = gather(onset_sel, lambda d: inputs(d, True, deg))
                Uo_r = gather(onset_sel, lambda d: axis_rows(d, deg))
                Ph, Po = P19.forward(models[0], Xh_r), P19.forward(models[0], Xo_r)
                abl[f"{deg:+.0f}deg"] = {"onset_metrics_wrt_true_axis": metrics(Po, Yo, Uo, "onset"), "onset_outward_along_supplied_axis_mm_mean": float(((Po[:, :2] * Uo_r).sum(1)).mean() * 1000),
                                          "hold_metrics_wrt_true_axis": metrics(Ph, Yh, Uh, "hold")}
            R["axis_rotation_ablation_seed0"] = abl
        res["models"][name] = R
        print(name, json.dumps(R["mean_over_seeds"], default=float), flush=True)
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["baselines"], indent=1, default=float))


# ---------------------------------------------------------------------------------------------------------------------- handoff
def handoff(out):
    """F022 scripted handoff states vs the expert's own states in the same scene."""
    import v2_dataset as DS
    from scipy.spatial.transform import Rotation
    H = json.loads((ROOT / "docs/v2_f022/handoff.json").read_text())
    A = json.loads((ROOT / "docs/v2_f023/audit.json").read_text())
    on = {r["seed"]: r for r in A["episodes"]["held_out"]}
    res = {"feature": "V2-F023", "comparability": {"position_mm": 3.0, "orientation_rad": 0.02, "speed_mm_s": 3.0, "history_mm": 1.5, "fingers_mm": 1.0}, "scenes": {}}
    for s in SCENES:
        h = json.loads((ROOT / f"traces/v2/f022/handoff/seed_{s}/result.json").read_text())["handoff"]
        x = np.array(h["input"], float)
        meta, S, P, p, R, yaw, ev = recording(f"traces/v2/f004_val_planner/seed_{s}")
        X = DS.policy_state(S, "base")
        import v2_f018_geometry as G
        u, dr = drawer(s)
        lo = np.load(ROOT / f"traces/v2/f022/handoff/seed_{s}/liftoff.npz")
        bl = ev["begin_lift"]
        ts = np.arange(bl, min(len(p) - 1, (on[s]["onset"] or len(p) - 1) + 20))
        q_h = Rotation.from_quat(np.r_[x[18:21], x[17]])
        best = None
        rows = []
        for t in ts:
            if t < 10:
                continue
            hist = G.rel(p, R, yaw, t - 10, 10)
            dpos = float(np.linalg.norm(X[t, 14:17] - x[14:17]) * 1000)
            drot = float((Rotation.from_quat(np.r_[X[t, 18:21], X[t, 17]]) * q_h.inv()).magnitude())
            dfin = float(np.abs(X[t, 21:23] - x[21:23]).max() * 1000)
            spd = float(np.linalg.norm(p[t] - p[t - 1]) * 20 * 1000)
            dh = float(np.linalg.norm(hist[:3] - x[26:29]) * 1000)
            rows.append((t, dpos, drot, dfin, spd, dh))
        tb, dpos, drot, dfin, spd, dh = min(rows, key=lambda r_: r_[1])
        c = res["comparability"]
        comparable = dpos <= c["position_mm"] and drot <= c["orientation_rad"] and abs(spd - h["speed_mm_s"]) <= c["speed_mm_s"] and dh <= c["history_mm"] and dfin <= c["fingers_mm"]
        drawer_pos = np.array(dr["drawer_body_pos_world"])
        rel = lambda q: float((np.asarray(q)[:2] - drawer_pos[:2]) @ u[:2] * 1000)
        res["scenes"][str(s)] = {"scripted": {"rise_mm": h["rise_mm"], "speed_mm_s": h["speed_mm_s"], "history_translation_mm": h["history_translation_mm"], "arm_clear_mm": float(lo["exe_arm_clear_mm"][-1]),
                                              "cup_clear_mm": float(lo["exe_cup_clear_mm"][-1]), "eef_outward_from_drawer_body_mm": rel(h["eef"])},
                                 "expert_at_its_lift_off_end": {"step": ev["withdraw"], "rise_mm": float((p[ev["withdraw"], 2] - p[bl, 2]) * 1000), "arm_clear_mm": float(P["priv.arm_clear_m"][ev["withdraw"]] * 1000),
                                                                "cup_clear_mm": float(P["priv.obj_clear_m"][ev["withdraw"]] * 1000), "eef_outward_from_drawer_body_mm": rel(p[ev["withdraw"]]),
                                                                "position_difference_mm": float(np.linalg.norm(X[ev["withdraw"], 14:17] - x[14:17]) * 1000)},
                                 "nearest_expert_state": {"step": int(tb), "steps_after_begin_lift": int(tb - bl), "rise_mm": float((p[tb, 2] - p[bl, 2]) * 1000), "position_difference_mm": dpos, "orientation_difference_rad": drot,
                                                          "finger_difference_mm": dfin, "speed_mm_s": spd, "history_difference_mm": dh, "comparable": bool(comparable),
                                                          "arm_clear_mm": float(P["priv.arm_clear_m"][tb] * 1000), "cup_clear_mm": float(P["priv.obj_clear_m"][tb] * 1000),
                                                          "expert_label_descriptive": meta["phases"][S["label.phase"][tb]], "expert_target_mm": (G.rel(p, R, yaw, int(tb), 10)[:3] * 1000).round(2).tolist()},
                                 "cup_pose_in_hand": "not recorded in F022 (would need re-simulation); finger opening compared instead"}
        print(s, json.dumps(res["scenes"][str(s)]["nearest_expert_state"]))
    res["comparable_scenes"] = [k for k, v in res["scenes"].items() if v["nearest_expert_state"]["comparable"]]
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print("comparable:", res["comparable_scenes"])


# ---------------------------------------------------------------------------------------------------------------------- ablate
def ablate(out):
    """Spread of the drawer axis in the robot base frame over the training rows (circular), and the axis-rotation
    ablation at +-0.05 deg (the scale of the observed spread) and +-1 deg. The +-90/180 deg rotations in learning.json lie
    far outside the training range of this input and only show extrapolation."""
    import v2_f019_policy as P19
    import v2_f020_phase as P20
    A = json.loads((ROOT / "docs/v2_f023/audit.json").read_text())
    data, train_eps, val = P20.load()
    seed_of = {r["episode"]: r["seed"] for split in A["episodes"].values() for r in split}
    onset = {r["episode"]: r for split in A["episodes"].values() for r in split}

    def axis_xy(d, deg=0.0):
        u, _ = drawer(seed_of[d])
        yaw = data[d]["yaw"][data[d]["t"]]
        c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        uw = np.array([c * u[0] - s_ * u[1], s_ * u[0] + c * u[1]])
        return np.stack([np.cos(yaw) * uw[0] + np.sin(yaw) * uw[1], -np.sin(yaw) * uw[0] + np.cos(yaw) * uw[1]], 1)
    U = np.concatenate([axis_xy(d) for d in train_eps])
    mean_dir = U.mean(0) / np.linalg.norm(U.mean(0))
    dev = np.degrees(np.arctan2(U[:, 0] * mean_dir[1] - U[:, 1] * mean_dir[0], U @ mean_dir))          # signed angle of each row's axis from the mean direction
    z = np.load(MODEL_DIR / "model_drawer_axis_seed0.npz")
    M = {k: (z[k].astype(np.float64) if z[k].dtype.kind == "f" else z[k]) for k in z.files}
    spread = float(np.abs(dev).max())
    res = {"feature": "V2-F023", "drawer_axis_in_base_frame": {"mean_direction_xy": mean_dir.tolist(), "max_abs_deviation_deg_over_training_rows": spread, "sd_deg": float(dev.std()),
                                                               "input_normalization_sd": M["xs"][-2:].tolist(), "note": "circular statistics; the robot always faces the drawer, so the axis is nearly constant in the base frame"},
           "ablation_seed0": {}}
    rows = []
    for d in val:
        r = onset[d]
        if r["onset"] is None:
            continue
        e = data[d]
        idx = np.nonzero((e["t"] >= r["onset"]) & (e["t"] <= r["onset"] + 4))[0]
        rows.append((d, idx))
    for deg in (-1.0, -0.05, 0.0, 0.05, 1.0):
        P, U0, Ur = [], [], []
        for d, idx in rows:
            x = np.concatenate([P20.inputs(data[d], "phase_progress"), axis_xy(d, deg).astype(np.float32)], 1)[idx]
            P.append(P19.forward(M, x))
            U0.append(axis_xy(d)[idx])
            Ur.append(axis_xy(d, deg)[idx])
        P, U0, Ur = np.concatenate(P), np.concatenate(U0), np.concatenate(Ur)
        hd = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
        res["ablation_seed0"][f"{deg:+.2f}deg"] = {"predicted_horizontal_heading_deg_mean": float(np.degrees(np.arctan2(np.sin(np.radians(hd)).mean(), np.cos(np.radians(hd)).mean()))),
                                                    "outward_along_true_axis_mm": float((P[:, :2] * U0).sum(1).mean() * 1000), "outward_along_supplied_axis_mm": float((P[:, :2] * Ur).sum(1).mean() * 1000),
                                                    "translation_mm": float(np.linalg.norm(P[:, :3], axis=1).mean() * 1000)}
    h0 = res["ablation_seed0"]["+0.00deg"]["predicted_horizontal_heading_deg_mean"]
    for k, v in res["ablation_seed0"].items():
        v["heading_change_vs_unrotated_deg"] = float((v["predicted_horizontal_heading_deg_mean"] - h0 + 180) % 360 - 180)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] in ("audit", "learn", "handoff", "ablate"):
        {"audit": audit, "learn": learn, "handoff": handoff, "ablate": ablate}[a[1]](a[2])
    else:
        sys.exit(__doc__)
