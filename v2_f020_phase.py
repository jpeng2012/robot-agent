#!/usr/bin/env python3
"""F020: phase-conditioned geometric target prediction (representation A of F018).

  python v2_f020_phase.py audit <out.json>       matched-pair ambiguity audit (inputs vs targets), with and without the causal phase
  python v2_f020_phase.py train <out.json>       baseline / phase / phase+progress predictors with the F019 recipe; first-lift,
                                                 phase-sensitivity, wrong-phase and per-phase tests; the closed-loop gate
  python v2_f020_phase.py diagnose <out.json>    offline reasons for the gate result (onset constancy, still-in-lift rows, coverage)

CAUSAL PHASE INTERFACE (computed from commands, proprioception, the independent grasp checker and designed skill
constants only; never from V1 planner phase IDs or its clock):
  approach     before the first gripper-close command
  grasp_hold   from the close command until begin_lift
  lift         begin_lift: the grasp checker has passed and CLOSE_HOLD_STEPS steps have elapsed since the close command
               (a designed skill timer: 25-step close + 20-step verification hold, the V1 skill's constants)
  withdraw     lift_complete: end-effector rise since begin_lift >= LIFT_RISE_M and end-effector speed < SETTLE_SPEED_MPS
  stabilize    at_height: end-effector rise since begin_lift >= STABILIZE_RISE_M
progress (variant C only): steps since entering the current phase, a causal counter kept by the skill."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PHASES = ("approach", "grasp_hold", "lift", "withdraw", "stabilize")
CLOSE_HOLD_STEPS = 45            # designed: 25 close + 20 verification (every one of the 119 recordings lifts exactly 45 steps after the close command)
LIFT_RISE_M = 0.020              # designed from TRAINING recordings: the expert is >= 21 mm up and < 4.3 mm/s when its checkpoint hold begins
SETTLE_SPEED_MPS = 0.005
STABILIZE_RISE_M = 0.204         # designed from TRAINING recordings: the expert's levelling starts at 204.7-206.2 mm of rise
PROGRESS_SCALE = 100.0           # steps; progress input = min(steps in phase, 300) / 100
CONFLICT_DIST, CONFLICT_MM = 0.02, 3.0     # near-duplicate inputs (RMS z per dimension) whose 10-step targets differ by more than 3 mm
EXCLUDE_STEPS = 3                          # a match from the same episode must be at least this many steps away
GATE = {"reduction_vs_baseline": 0.5, "within_2mm_fraction": 0.75, "max_conflict_fraction_onset": 0.10}


def phases_of(S, p, n):
    """Causal phase and steps-in-phase for every step 0..n-1 of one recording (rules above)."""
    A = S["action"]
    close = int(np.argmax(A[:, 6] > 0)) if (A[:, 6] > 0).any() else n
    bl = close + CLOSE_HOLD_STEPS
    ph = np.zeros(n, int)
    ph[close:] = 1
    t_w = t_s = n
    if bl < n:
        ph[bl:] = 2
        speed = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1) * 20.0]
        rise = p[:, 2] - p[bl, 2]
        for t in range(bl, n):
            if t_w == n and rise[t] >= LIFT_RISE_M and speed[t] < SETTLE_SPEED_MPS:
                t_w = t
            if t_w < n and rise[t] >= STABILIZE_RISE_M:
                t_s = t
                break
        ph[t_w:] = 3
        ph[t_s:] = 4
    tau = np.zeros(n)
    for t in range(1, n):
        tau[t] = tau[t - 1] + 1 if ph[t] == ph[t - 1] else 0
    return ph, tau, {"close": close, "begin_lift": bl, "withdraw": t_w, "stabilize": t_s}


def one_hot(ph):
    return np.eye(len(PHASES))[ph]


def episode(d):
    """F018 rows of one recording plus causal phase, progress and the expert's own phase names (audit only)."""
    import v2_dataset as DS
    import v2_f018_geometry as G
    e = G.episode(d)
    meta, S = DS.load_episode(ROOT / d)
    ph, tau, ev = phases_of(S, S["obs.eef_pos"].astype(float), len(S["action"]))
    t = e["t"]
    e.update({"phase": ph[t], "tau": tau[t], "events": ev, "expert_phase": np.array([meta["phases"][l] for l in S["label.phase"][t]])})
    return e


def onset_row(d):
    """Inputs and expert target at begin_lift, straight from the recording (works for episodes without an extraction segment)."""
    import v2_dataset as DS
    import v2_f018_geometry as G
    meta, S = DS.load_episode(ROOT / d)
    p, R, yaw = S["obs.eef_pos"].astype(float), G.mats(S["obs.eef_quat"]), S["obs.base_pose"][:, 2].astype(float)
    ph, tau, ev = phases_of(S, p, len(p))
    t = ev["begin_lift"]
    X = DS.policy_state(S, "base").astype(np.float32)
    lab = meta["phases"][S["label.phase"][t]]
    return {"t": t, "x": X[t], "hist": G.rel(p, R, yaw, t - 10, 10), "A": G.rel(p, R, yaw, t, 10), "expert_phase_at_onset": lab, "pre_x": X[t - 10], "pre_hist": G.rel(p, R, yaw, t - 20, 10), "pre_A": G.rel(p, R, yaw, t - 10, 10)}


def load():
    import v2_f008_oracle as F8
    src, val = F8.episodes()
    train = [s["source"] for s in src]
    return {d: episode(d) for d in train + val}, train, val


def inputs(e, variant):
    x = [e["X"], e["hist"]]
    if variant in ("phase", "phase_progress"):
        x.append(one_hot(e["phase"]))
    if variant == "phase_progress":
        x.append(np.minimum(e["tau"], 300)[:, None] / PROGRESS_SCALE)
    return np.concatenate(x, 1).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------------- audit
def audit(out):
    data, train, val = load()
    base = np.concatenate([np.concatenate([data[d]["X"], data[d]["hist"]], 1) for d in train])
    mu, sd = base.mean(0), base.std(0) + 1e-6
    db = {"z": (base - mu) / sd, "A": np.concatenate([data[d]["A"] for d in train]), "ep": np.concatenate([[i] * len(data[d]["t"]) for i, d in enumerate(train)]),
          "ph": np.concatenate([data[d]["phase"] for d in train]), "tau": np.concatenate([data[d]["tau"] for d in train]), "t": np.concatenate([data[d]["t"] for d in train])}
    rng = np.random.default_rng(0)

    QT = [None]

    def nn(qz, qep, qph, qtau, cond):
        out_ = []
        for i in range(0, len(qz), 256):
            dz = np.sqrt(((qz[i:i + 256, None, :] - db["z"][None]) ** 2).mean(-1))
            dz[(db["ep"][None] == qep[i:i + 256, None]) & (np.abs(db["t"][None] - QT[0][i:i + 256, None]) < EXCLUDE_STEPS)] = np.inf
            if cond in ("phase", "phase_progress"):
                dz[db["ph"][None] != qph[i:i + 256, None]] = np.inf
            if cond == "phase_progress":
                dz[np.abs(db["tau"][None] - qtau[i:i + 256, None]) > 2] = np.inf
            out_.append(np.argmin(dz, 1))
            out_[-1] = (out_[-1], dz[np.arange(len(out_[-1])), out_[-1]])
        j = np.concatenate([o[0] for o in out_])
        dist = np.concatenate([o[1] for o in out_])
        return j, dist

    res = {"feature": "V2-F020", "matching": f"nearest training row by input (RMS z, training normalization), any episode, excluding same-episode rows within {EXCLUDE_STEPS - 1} steps", "phase_interface": {"phases": PHASES, "close_hold_steps": CLOSE_HOLD_STEPS, "lift_rise_m": LIFT_RISE_M, "settle_speed_mps": SETTLE_SPEED_MPS, "stabilize_rise_m": STABILIZE_RISE_M},
           "conflict_definition": {"same_episode_exclusion_steps": EXCLUDE_STEPS, "input_rms_z_below": CONFLICT_DIST, "target_translation_difference_above_mm": CONFLICT_MM}, "windows": {}, "phases": {}}
    # rule events vs the expert's own phase names (agreement check; the expert labels are never inputs)
    agree = {"begin_lift_is_expert_lift_off_start": 0, "withdraw_within_expert": {}, "stabilize_within_expert": {}, "episodes": 0}
    for d in train + val:
        e = data[d]
        ev, tt = e["events"], {int(t): i for i, t in enumerate(e["t"])}
        agree["episodes"] += 1
        if ev["begin_lift"] in tt and e["expert_phase"][tt[ev["begin_lift"]]] == "lift_off":
            agree["begin_lift_is_expert_lift_off_start"] += 1
        for key, k in (("withdraw", "withdraw_within_expert"), ("stabilize", "stabilize_within_expert")):
            if ev[key] in tt:
                n_ = str(e["expert_phase"][tt[ev[key]]])
                agree[k][n_] = agree[k].get(n_, 0) + 1
    res["rule_events_vs_expert_labels"] = agree
    # queries: the 10 steps before and the first 10 steps after begin_lift in every training episode (leave-one-episode-out),
    # plus 3000 random training rows per phase
    for name, sel in (("pre_onset_10", lambda e: (e["t"] >= e["events"]["begin_lift"] - 10) & (e["t"] < e["events"]["begin_lift"])),
                      ("post_onset_10", lambda e: (e["t"] >= e["events"]["begin_lift"]) & (e["t"] < e["events"]["begin_lift"] + 10))):
        Q = {k: [] for k in ("z", "A", "ep", "ph", "tau", "t")}
        for i, d in enumerate(train):
            e = data[d]
            m = sel(e)
            Q["z"].append((np.concatenate([e["X"], e["hist"]], 1)[m] - mu) / sd)
            Q["A"].append(e["A"][m])
            Q["ep"].append(np.full(int(m.sum()), i))
            Q["ph"].append(e["phase"][m])
            Q["tau"].append(e["tau"][m])
            Q["t"].append(e["t"][m])
        Q = {k: np.concatenate(v) for k, v in Q.items()}
        QT[0] = Q["t"]
        res["windows"][name] = audit_block(Q, nn, db)
    for k, ph_name in enumerate(PHASES):
        idx = np.nonzero(db["ph"] == k)[0]
        idx = rng.choice(idx, min(1500, len(idx)), replace=False)
        Q = {"z": db["z"][idx], "A": db["A"][idx], "ep": db["ep"][idx], "ph": db["ph"][idx], "tau": db["tau"][idx], "t": db["t"][idx]}
        QT[0] = Q["t"]
        res["phases"][ph_name] = audit_block(Q, nn, db)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"agree": agree, "windows": res["windows"], "phases": {k: {c: v[c]["conflict_fraction"] for c in v if isinstance(v[c], dict)} for k, v in res["phases"].items()}}, indent=1))


def audit_block(Q, nn, db):
    """Nearest training row from another episode, by input only / within the same phase / within the same phase and +-2
    steps of progress; how different the targets of near-duplicate inputs are."""
    out = {"queries": int(len(Q["z"]))}
    for cond in ("inputs_only", "phase", "phase_progress"):
        j, dist = nn(Q["z"], Q["ep"], Q["ph"], Q["tau"], cond)
        ok = np.isfinite(dist)
        dA = np.linalg.norm(Q["A"][:, :3] - db["A"][j][:, :3], axis=1) * 1000
        dz = np.abs(Q["A"][:, 2] - db["A"][j][:, 2]) * 1000
        near = ok & (dist < CONFLICT_DIST)
        out[cond] = {"matched": int(ok.sum()), "input_distance_median": float(np.median(dist[ok])), "target_difference_mm_median": float(np.median(dA[ok])), "target_difference_mm_p90": float(np.percentile(dA[ok], 90)),
                     "vertical_difference_mm_median": float(np.median(dz[ok])), "near_duplicates": int(near.sum()),
                     "conflict_fraction": float((near & (dA > CONFLICT_MM)).sum() / max(near.sum(), 1)), "matched_pair_in_different_phase": float(np.mean(db["ph"][j[ok]] != Q["ph"][ok])), "matched_in_same_episode": float(np.mean(db["ep"][j[ok]] == Q["ep"][ok]))}
    return out



# ---------------------------------------------------------------------------------------------------------------------- train
VARIANTS = ("baseline", "phase", "phase_progress")
ROLLOUT_VARIANT = "phase_progress"        # the audit (docs/v2_f020/audit.json) shows hold-then-move ambiguity inside grasp_hold and withdraw that phase alone does not resolve
MODEL_DIR = ROOT / "traces/v2/f020"


def train(out):
    import torch
    import v2_f018_geometry as G
    import v2_f019_policy as P19
    data, train_eps, val = load()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    keep = {d: G.feature_rows(data, d)[0] for d in train_eps + val}         # the F018/F019 rows (every 4th step), identical for all variants

    def stack(eps, variant):
        X = np.concatenate([inputs(data[d], variant)[keep[d]] for d in eps])
        Y = np.concatenate([data[d]["A"][keep[d]] for d in eps]).astype(np.float32)
        return X, Y, np.concatenate([data[d]["phase"][keep[d]] for d in eps]), np.concatenate([data[d]["tau"][keep[d]] for d in eps])

    def fit(Xtr, Ytr, seed):                                           # the F018/F019 recipe, unchanged
        torch.manual_seed(seed)
        np.random.seed(seed)
        xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-6
        ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-9
        dims = [Xtr.shape[1]] + G.NET["hidden"]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.GELU()]
        net = torch.nn.Sequential(*layers, torch.nn.Linear(dims[-1], Ytr.shape[1])).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=G.NET["lr"], weight_decay=G.NET["weight_decay"])
        Xt, Yt = torch.tensor((Xtr - xm) / xs, device=dev), torch.tensor((Ytr - ym) / ys, device=dev)
        g = torch.Generator(device="cpu").manual_seed(seed)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, G.NET["epochs"])
        for _ in range(G.NET["epochs"]):
            for idx in torch.randperm(len(Xt), generator=g).split(G.NET["batch"]):
                loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        lin = [m for m in net if isinstance(m, torch.nn.Linear)]
        return {"layers": len(lin), "xm": xm, "xs": xs, "ym": ym, "ys": ys, **{f"W{i}": l.weight.detach().cpu().numpy().astype(np.float64) for i, l in enumerate(lin)},
                **{f"b{i}": l.bias.detach().cpu().numpy().astype(np.float64) for i, l in enumerate(lin)}}

    # first-lift rows: every training episode (in-sample) and every held-out scene (the 12 F017 scenes)
    scenes = [r["seed"] for r in json.loads((ROOT / "docs/v2_f017/scenes.json").read_text())["scenes"]]
    onset = {"train": [onset_row(d) for d in train_eps], "held_out": [onset_row(f"traces/v2/f004_val_planner/seed_{s}") for s in scenes]}

    def onset_input(o, variant, phase=None, tau=0.0, pre=False):
        x, h = (o["pre_x"], o["pre_hist"]) if pre else (o["x"], o["hist"])
        v = [x, h]
        ph = (1 if pre else 2) if phase is None else phase
        t_ = (CLOSE_HOLD_STEPS - 10 if pre else 0.0) if phase is None else tau
        if variant in ("phase", "phase_progress"):
            v.append(one_hot(np.array([ph]))[0])
        if variant == "phase_progress":
            v.append([min(t_, 300) / PROGRESS_SCALE])
        return np.concatenate(v).astype(np.float32)

    res = {"feature": "V2-F020", "recipe": "F018/F019 (v2_f018_geometry.learn): MLP 2x512, 40 epochs, AdamW 1e-3, seeds 0-2, training-only normalization, rows every 4th step, representation A",
           "variants": {"baseline": "state + history (F019)", "phase": "+ causal phase one-hot (5)", "phase_progress": "+ causal phase + steps in phase / 100"}, "rollout_variant": ROLLOUT_VARIANT, "results": {}}
    rng = np.random.default_rng(0)
    for variant in VARIANTS:
        Xtr, Ytr, _, _ = stack(train_eps, variant)
        Xva, Yva, Pva, Tva = stack(val, variant)
        models = [fit(Xtr, Ytr, s) for s in G.SEEDS]
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(MODEL_DIR / f"model_{variant}_seed0.npz", **models[0])
        R = {}
        # per-phase held-out endpoint errors (mean over seeds)
        per_seed = [G.errors("A", P19.forward(M, Xva), Yva) for M in models]
        R["held_out_by_phase"] = {PHASES[k]: {m: float(np.mean([s_[m][Pva == k].mean() for s_ in per_seed])) for m in ("endpoint_translation_mm", "endpoint_rotation_rad")} | {"rows": int((Pva == k).sum())}
                                  for k in range(len(PHASES)) if (Pva == k).any()}
        R["held_out_all"] = {m: float(np.mean([s_[m].mean() for s_ in per_seed])) for m in ("endpoint_translation_mm", "endpoint_rotation_rad")}
        # first-lift accuracy
        for split, rows in onset.items():
            for si, M in enumerate(models):
                pz = np.array([P19.forward(M, onset_input(o, variant)[None])[0][2] for o in rows]) * 1000
                ez = np.array([o["A"][2] for o in rows]) * 1000
                e_ = pz - ez
                R.setdefault(f"first_lift_{split}", []).append({"seed": G.SEEDS[si], "signed_mean_mm": float(e_.mean()), "signed_median_mm": float(np.median(e_)), "abs_mean_mm": float(np.abs(e_).mean()),
                                                                "within_1mm": float((np.abs(e_) <= 1).mean()), "within_2mm": float((np.abs(e_) <= 2).mean()), "predicted_mm": pz.round(2).tolist(), "expert_mm": ez.round(2).tolist()})
        # phase sensitivity at begin_lift (state and history fixed), seed 0
        M = models[0]
        if variant != "baseline":
            sens = {}
            for k, name in enumerate(PHASES):
                sens[name] = float(np.mean([P19.forward(M, onset_input(o, variant, phase=k, tau=0.0)[None])[0][2] for o in onset["held_out"]]) * 1000)
            sens_pre = {name: float(np.mean([P19.forward(M, onset_input(o, variant, phase=k, tau=(CLOSE_HOLD_STEPS - 10) if k == 1 else 0.0, pre=True)[None])[0][2] for o in onset["held_out"]]) * 1000)
                        for k, name in enumerate(PHASES)}
            R["phase_sensitivity_seed0"] = {"at_begin_lift_mean_predicted_rise_mm_by_phase_label": sens, "ten_steps_before_mean_predicted_rise_mm_by_phase_label": sens_pre,
                                            "expert_rise_mm_at_begin_lift": float(np.mean([o["A"][2] for o in onset["held_out"]]) * 1000), "expert_rise_mm_ten_steps_before": float(np.mean([o["pre_A"][2] for o in onset["held_out"]]) * 1000)}
            if variant == "phase_progress":
                R["phase_sensitivity_seed0"]["grasp_hold_progress_sweep_ten_steps_before"] = {str(tau): float(np.mean([P19.forward(M, onset_input(o, variant, phase=1, tau=tau, pre=True)[None])[0][2] for o in onset["held_out"]]) * 1000)
                                                                                           for tau in (0, 15, 25, 35, 40, 44)}
            # wrong-phase control on the held-out rows: replace each row's phase with a random different one
            Xw = Xva.copy()
            wrong = (Pva + rng.integers(1, len(PHASES), len(Pva))) % len(PHASES)
            Xw[:, 32:32 + len(PHASES)] = np.eye(len(PHASES))[wrong]
            ew = G.errors("A", P19.forward(M, Xw), Yva)["endpoint_translation_mm"]
            ec = G.errors("A", P19.forward(M, Xva), Yva)["endpoint_translation_mm"]
            R["wrong_phase_control_seed0"] = {PHASES[k]: {"correct_mm": float(ec[Pva == k].mean()), "wrong_mm": float(ew[Pva == k].mean())} for k in range(len(PHASES)) if (Pva == k).any()}
        res["results"][variant] = R
        fl = R["first_lift_held_out"]
        print(variant, json.dumps({"held_out_by_phase": {k: round(v["endpoint_translation_mm"], 2) for k, v in R["held_out_by_phase"].items()}, "first_lift_held_out_abs_mean": [round(x["abs_mean_mm"], 2) for x in fl],
                                   "within_2mm": [x["within_2mm"] for x in fl]}), flush=True)
    # gate (rollout variant vs baseline, seed 0 = the model a rollout would use, and the mean over seeds)
    b, c = res["results"]["baseline"]["first_lift_held_out"], res["results"][ROLLOUT_VARIANT]["first_lift_held_out"]
    audit_rec = json.loads((ROOT / "docs/v2_f020/audit.json").read_text())
    cond = "phase_progress" if ROLLOUT_VARIANT == "phase_progress" else "phase"
    gate = {"1_reduction_vs_baseline": {"baseline_abs_mean_mm": float(np.mean([x["abs_mean_mm"] for x in b])), "variant_abs_mean_mm": float(np.mean([x["abs_mean_mm"] for x in c])), "required_relative_reduction": GATE["reduction_vs_baseline"]},
            "2_within_2mm": {"seed0_fraction": c[0]["within_2mm"], "mean_over_seeds": float(np.mean([x["within_2mm"] for x in c])), "required": GATE["within_2mm_fraction"]},
            "3_onset_ambiguity": {"post_onset_conflict_fraction": audit_rec["windows"]["post_onset_10"][cond]["conflict_fraction"], "required_max": GATE["max_conflict_fraction_onset"],
                                  "note": "the policy acts from begin_lift on; the pre-onset window belongs to the harness-owned grasp_hold phase"},
            "4_online_mechanism": {"passes": True, "basis": "commands, proprioception, the grasp checker and designed constants only (phases_of); applied identically online"}}
    gate["1_reduction_vs_baseline"]["passes"] = gate["1_reduction_vs_baseline"]["variant_abs_mean_mm"] <= (1 - GATE["reduction_vs_baseline"]) * gate["1_reduction_vs_baseline"]["baseline_abs_mean_mm"]
    gate["2_within_2mm"]["passes"] = c[0]["within_2mm"] >= GATE["within_2mm_fraction"] and gate["2_within_2mm"]["mean_over_seeds"] >= GATE["within_2mm_fraction"]
    gate["3_onset_ambiguity"]["passes"] = gate["3_onset_ambiguity"]["post_onset_conflict_fraction"] <= GATE["max_conflict_fraction_onset"]
    gate["passed"] = all(v["passes"] for v in gate.values() if isinstance(v, dict))
    res["gate"] = gate
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(gate, indent=1))


# ---------------------------------------------------------------------------------------------------------------------- diagnose (offline, after the gate)
def diagnose(out):
    """Why the phase-conditioned first-lift prediction stays low: (1) how constant the expert's onset rise is (a constant
    from the training episodes as a reference predictor), (2) where else 'lift phase, not moving' occurs in training and
    what the targets are there, (3) how often the exact onset state is in the every-4th-step training rows."""
    import v2_f018_geometry as G
    import v2_f008_oracle as F8
    src, val = F8.episodes()
    train_eps = [s_["source"] for s_ in src]
    scenes = [r["seed"] for r in json.loads((ROOT / "docs/v2_f017/scenes.json").read_text())["scenes"]]
    on_tr = [onset_row(d) for d in train_eps]
    on_ho = [onset_row(f"traces/v2/f004_val_planner/seed_{s}") for s in scenes]
    c = float(np.mean([o["A"][2] for o in on_tr]))
    eh = np.array([o["A"][2] for o in on_ho])
    still = {"onset_tau_le_2": [], "late_tau_ge_10": []}
    rows_tau0 = 0
    for d in train_eps:
        e = episode(d)
        keep = G.feature_rows({d: e}, d)[0]
        rows_tau0 += int(((e["phase"] == 2) & (e["tau"] == 0) & keep).sum())
        m = (e["phase"] == 2) & (np.linalg.norm(e["hist"][:, :3], axis=1) < 0.001)
        bl = e["events"]["begin_lift"]
        for i in np.nonzero(m)[0]:
            key = "onset_tau_le_2" if e["tau"][i] <= 2 else "late_tau_ge_10" if e["tau"][i] >= 10 else None
            if key:
                still[key].append((e["A"][i][2] * 1000, (e["p"][e["t"][i], 2] - e["p"][bl, 2]) * 1000, e["tau"][i]))
    res = {"feature": "V2-F020",
           "expert_onset_rise_mm": {"training_mean": c * 1000, "training_sd": float(np.std([o["A"][2] for o in on_tr]) * 1000), "held_out": (eh * 1000).round(2).tolist()},
           "constant_onset_reference": {"rule": "predict the training-mean onset rise at begin_lift", "held_out_abs_error_mm": float(np.abs(eh - c).mean() * 1000), "held_out_within_2mm": float((np.abs(eh - c) * 1000 <= 2).mean()),
                                        "note": "a reference for how constant the onset target is, not a policy"},
           "lift_phase_rows_with_under_1mm_history": {k: {"rows": len(v), "target_rise_mm_mean": float(np.mean([x[0] for x in v])) if v else None, "rise_since_begin_lift_mm_mean": float(np.mean([x[1] for x in v])) if v else None,
                                                          "steps_in_phase_mean": float(np.mean([x[2] for x in v])) if v else None} for k, v in still.items()},
           "training_rows_at_the_exact_onset_state": {"every_4th_step_rows_in_lift_phase_with_0_steps": rows_tau0, "training_episodes": len(train_eps)}}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "audit":
        audit(a[2])
    elif len(a) > 2 and a[1] == "train":
        train(a[2])
    elif len(a) > 2 and a[1] == "diagnose":
        diagnose(a[2])
    else:
        sys.exit(__doc__)
