#!/usr/bin/env python3
"""F021: lift-onset sampling and fitting diagnosis for the F020 phase + progress predictor (representation A).

  <training env python> v2_f021_sampling.py train <out.json>
  <simulator env python> v2_f021_sampling.py analyze <out.json>   post-gate analysis (recordings and results only)

Variants (identical inputs, network, loss, normalization, seeds, learning-rate schedule and OPTIMIZER-STEP BUDGET):
  A  F020 reference: stride-4 rows, F020's own loop (40 epochs over the stride-4 rows)
  B  dense: every timestep of the same 108 demonstrations; the same number of optimizer steps, batch 256, drawn from
     successive random permutations of the dense rows; the schedule steps once per F020 epoch-equivalent
  C  onset-balanced: B's rows and budget, with every row of the onset window drawn ONSET_RATIO times as often
Onset window and ratio fixed before any evaluation: the first ONSET_STEPS steps of the causal `lift` phase, ratio 8.
Gate (predeclared): in-sample first-lift abs error <= 2 mm; >= 75% of the 12 held-out scenes within 2 mm (seed 0 and the
mean over seeds); held-out withdraw endpoint error no more than 0.3 mm above A; causal inputs unchanged (F020 interface).
If B and C both pass, B (no reweighting) would be the rollout model."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

VARIANT_INPUTS = "phase_progress"
ONSET_STEPS, ONSET_RATIO = 5, 8
GATE = {"in_sample_abs_max_mm": 2.0, "held_out_within_2mm_fraction": 0.75, "withdraw_degradation_max_mm": 0.3}
ROLLOUT_PREFERENCE = ("dense", "onset_balanced")
MODEL_DIR = ROOT / "traces/v2/f021"


def train(out):
    import torch
    import v2_f018_geometry as G
    import v2_f019_policy as P19
    import v2_f020_phase as P20
    data, train_eps, val = P20.load()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    stride = {d: G.feature_rows(data, d)[0] for d in train_eps + val}          # the F018-F020 rows (every 4th step)

    def rows(eps, dense):
        X, Y, ph, tau, ep, t = [], [], [], [], [], []
        for d in eps:
            e = data[d]
            m = np.ones(len(e["t"]), bool) if dense else stride[d]
            X.append(P20.inputs(e, VARIANT_INPUTS)[m])
            Y.append(e["A"][m].astype(np.float32))
            ph.append(e["phase"][m])
            tau.append(e["tau"][m])
            ep += [d] * int(m.sum())
            t.append(e["t"][m])
        return np.concatenate(X), np.concatenate(Y), np.concatenate(ph), np.concatenate(tau), np.array(ep), np.concatenate(t)

    Xs, Ys, Ps, Ts, _, _ = rows(train_eps, False)
    Xd, Yd, Pd, Td, _, _ = rows(train_eps, True)
    onset_d = (Pd == 2) & (Td < ONSET_STEPS)
    onset_s = (Ps == 2) & (Ts < ONSET_STEPS)
    steps_per_epoch = int(np.ceil(len(Xs) / G.NET["batch"]))
    budget = steps_per_epoch * G.NET["epochs"]

    def fit(X, Y, seed, mode):
        torch.manual_seed(seed)
        np.random.seed(seed)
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
        draws = np.zeros(len(X), np.int64)
        last_losses, n_steps = [], 0
        if mode == "stride":                                           # F020's loop, unchanged
            for ep_ in range(G.NET["epochs"]):
                for idx in torch.randperm(len(Xt), generator=g).split(G.NET["batch"]):
                    loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    draws[idx.numpy()] += 1
                    n_steps += 1
                    if ep_ == G.NET["epochs"] - 1:
                        last_losses.append(float(loss.detach()))
                sched.step()
        else:
            pool = np.arange(len(X)) if mode == "dense" else np.concatenate([np.arange(len(X))] + [np.nonzero(onset_d)[0]] * (ONSET_RATIO - 1))
            stream = []
            for ep_ in range(G.NET["epochs"]):
                for _ in range(steps_per_epoch):
                    while len(stream) < G.NET["batch"]:
                        stream += torch.from_numpy(pool)[torch.randperm(len(pool), generator=g)].tolist()
                    idx = torch.tensor(stream[:G.NET["batch"]])
                    stream = stream[G.NET["batch"]:]
                    loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    np.add.at(draws, idx.numpy(), 1)
                    n_steps += 1
                    if ep_ == G.NET["epochs"] - 1:
                        last_losses.append(float(loss.detach()))
                sched.step()
        net.eval()
        with torch.no_grad():
            full = ((net(Xt) - Yt) ** 2).mean(1).cpu().numpy()          # per-row normalized training loss after training
        lin = [m for m in net if isinstance(m, torch.nn.Linear)]
        M = {"layers": len(lin), "xm": xm, "xs": xs, "ym": ym, "ys": ys, **{f"W{i}": l.weight.detach().cpu().numpy().astype(np.float64) for i, l in enumerate(lin)},
             **{f"b{i}": l.bias.detach().cpu().numpy().astype(np.float64) for i, l in enumerate(lin)}}
        return M, {"optimizer_steps": n_steps, "samples_presented": int(draws.sum()), "distinct_rows": int(len(X)), "mean_presentations_per_row": float(draws.mean()),
                   "last_epoch_batch_loss_mean": float(np.mean(last_losses)), "final_training_loss_all_rows": float(full.mean())}, draws, full

    scenes = [r["seed"] for r in json.loads((ROOT / "docs/v2_f017/scenes.json").read_text())["scenes"]]
    onset = {"train": [P20.onset_row(d) for d in train_eps], "held_out": [P20.onset_row(f"traces/v2/f004_val_planner/seed_{s}") for s in scenes]}
    names = {"train": [Path(d).name for d in train_eps], "held_out": [f"seed_{s}" for s in scenes]}

    def onset_x(o):
        return np.concatenate([o["x"], o["hist"], P20.one_hot(np.array([2]))[0], [0.0]]).astype(np.float32)

    c_mean = float(np.mean([o["A"][2] for o in onset["train"]]))
    Xv, Yv, Pv, Tv, _, _ = rows(val, False)                            # held-out evaluation rows of F018-F020 (stride 4)
    res = {"feature": "V2-F021", "inputs": "F020 phase + progress (26-D state, 6-D history, 5-D causal phase, steps in phase / 100)", "onset_window": {"phase": "lift", "first_steps": ONSET_STEPS, "oversampling_ratio": ONSET_RATIO},
           "budget": {"optimizer_steps": budget, "batch": G.NET["batch"], "schedule": "cosine over 40 epoch-equivalents of the stride-4 rows (F020)"},
           "training_rows": {"stride4": int(len(Xs)), "dense": int(len(Xd)), "onset_window_stride4": int(onset_s.sum()), "onset_window_dense": int(onset_d.sum()),
                             "exact_onset_rows_stride4": int(((Ps == 2) & (Ts == 0)).sum()), "exact_onset_rows_dense": int(((Pd == 2) & (Td == 0)).sum())},
           "training_mean_onset_baseline": {"rise_mm": c_mean * 1000}, "gate_definition": GATE, "rollout_preference": ROLLOUT_PREFERENCE, "results": {}}
    for split in ("train", "held_out"):
        ez = np.array([o["A"][2] for o in onset[split]]) * 1000
        e_ = c_mean * 1000 - ez
        res["training_mean_onset_baseline"][split] = {"abs_mean_mm": float(np.abs(e_).mean()), "within_1mm": float((np.abs(e_) <= 1).mean()), "within_2mm": float((np.abs(e_) <= 2).mean())}
    for variant, (X, Y, mode, onset_mask) in {"reference_stride4": (Xs, Ys, "stride", onset_s), "dense": (Xd, Yd, "dense", onset_d), "onset_balanced": (Xd, Yd, "balanced", onset_d)}.items():
        R = {"seeds": []}
        models = []
        for s in G.SEEDS:
            M, info, draws, full = fit(X, Y, s, mode)
            models.append(M)
            info.update({"onset_window_presentations": int(draws[onset_mask].sum()), "onset_window_presentation_fraction": float(draws[onset_mask].sum() / draws.sum()),
                         "onset_window_training_loss": float(full[onset_mask].mean()), "other_rows_training_loss": float(full[~onset_mask].mean())})
            fl = {}
            for split in ("train", "held_out"):
                pz = np.array([P19.forward(M, onset_x(o)[None])[0][2] for o in onset[split]]) * 1000
                ez = np.array([o["A"][2] for o in onset[split]]) * 1000
                e_ = pz - ez
                fl[split] = {"abs_mean_mm": float(np.abs(e_).mean()), "signed_mean_mm": float(e_.mean()), "signed_median_mm": float(np.median(e_)), "within_1mm": float((np.abs(e_) <= 1).mean()),
                             "within_2mm": float((np.abs(e_) <= 2).mean()), "per_episode": {n: {"predicted_mm": round(float(a), 2), "expert_mm": round(float(b), 2)} for n, a, b in zip(names[split], pz, ez)}}
            err = G.errors("A", P19.forward(M, Xv), Yv)
            ph = {P20.PHASES[k]: {"endpoint_translation_mm": float(err["endpoint_translation_mm"][Pv == k].mean()), "endpoint_rotation_rad": float(err["endpoint_rotation_rad"][Pv == k].mean()), "rows": int((Pv == k).sum())}
                  for k in range(len(P20.PHASES)) if (Pv == k).any()}
            R["seeds"].append({"seed": s, "training": info, "first_lift": fl, "held_out_by_phase": ph,
                               "held_out_all": {"endpoint_translation_mm": float(err["endpoint_translation_mm"].mean()), "endpoint_rotation_rad": float(err["endpoint_rotation_rad"].mean())}})
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(MODEL_DIR / f"model_{variant}_seed0.npz", **models[0])
        mean = lambda f: float(np.mean([f(x) for x in R["seeds"]]))
        R["mean_over_seeds"] = {"first_lift_train_abs_mm": mean(lambda x: x["first_lift"]["train"]["abs_mean_mm"]), "first_lift_held_out_abs_mm": mean(lambda x: x["first_lift"]["held_out"]["abs_mean_mm"]),
                                "first_lift_train_signed_mm": mean(lambda x: x["first_lift"]["train"]["signed_mean_mm"]), "first_lift_held_out_signed_mm": mean(lambda x: x["first_lift"]["held_out"]["signed_mean_mm"]),
                                "held_out_within_1mm": mean(lambda x: x["first_lift"]["held_out"]["within_1mm"]), "held_out_within_2mm": mean(lambda x: x["first_lift"]["held_out"]["within_2mm"]),
                                "held_out_all_mm": mean(lambda x: x["held_out_all"]["endpoint_translation_mm"]),
                                "held_out_by_phase_mm": {k: mean(lambda x, k=k: x["held_out_by_phase"][k]["endpoint_translation_mm"]) for k in R["seeds"][0]["held_out_by_phase"]}}
        res["results"][variant] = R
        print(variant, json.dumps(R["mean_over_seeds"]), json.dumps({k: R["seeds"][0]["training"][k] for k in ("optimizer_steps", "samples_presented", "onset_window_presentation_fraction", "final_training_loss_all_rows", "onset_window_training_loss")}), flush=True)
    ref_w = res["results"]["reference_stride4"]["mean_over_seeds"]["held_out_by_phase_mm"]["withdraw"]
    gates = {}
    for v in ("dense", "onset_balanced"):
        m, s0 = res["results"][v]["mean_over_seeds"], res["results"][v]["seeds"][0]
        g = {"1_in_sample_abs_mm": {"seed0": s0["first_lift"]["train"]["abs_mean_mm"], "mean": m["first_lift_train_abs_mm"], "passes": s0["first_lift"]["train"]["abs_mean_mm"] <= GATE["in_sample_abs_max_mm"] and m["first_lift_train_abs_mm"] <= GATE["in_sample_abs_max_mm"]},
             "2_held_out_within_2mm": {"seed0": s0["first_lift"]["held_out"]["within_2mm"], "mean": m["held_out_within_2mm"], "passes": s0["first_lift"]["held_out"]["within_2mm"] >= GATE["held_out_within_2mm_fraction"] and m["held_out_within_2mm"] >= GATE["held_out_within_2mm_fraction"]},
             "3_withdraw": {"variant_mm": m["held_out_by_phase_mm"]["withdraw"], "reference_mm": ref_w, "passes": m["held_out_by_phase_mm"]["withdraw"] - ref_w <= GATE["withdraw_degradation_max_mm"]},
             "4_causal_inputs": {"passes": True, "basis": "the F020 phase interface and progress counter, unchanged"}}
        g["passed"] = all(x["passes"] for x in g.values() if isinstance(x, dict))
        gates[v] = g
    res["gate"] = gates
    res["rollout_variant"] = next((v for v in ROLLOUT_PREFERENCE if gates[v]["passed"]), None)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"baseline": res["training_mean_onset_baseline"], "gate": gates, "rollout_variant": res["rollout_variant"]}, indent=1))


def analyze(out):
    """Post-gate analysis: training-mean vs learned onset, residual bias, fit of the training onsets (seen vs not seen in
    the stride-4 rows), and whether a short deterministic lift-off is consistent with the expert's lift-off geometry and
    clearance (recordings only; no simulation)."""
    import v2_dataset as DS
    import v2_f018_geometry as G
    import v2_f020_phase as P20
    import v2_f008_oracle as F8
    R = json.loads((ROOT / "docs/v2_f021/results.json").read_text())
    src, val = F8.episodes()
    train_eps = [s_["source"] for s_ in src]
    seen = {}
    for d in train_eps:                                                # is the exact onset row one of the stride-4 training rows?
        e = P20.episode(d)
        keep = G.feature_rows({d: e}, d)[0]
        seen[Path(d).name] = bool(((e["phase"] == 2) & (e["tau"] == 0) & keep).any())
    fit = {}
    for v, r in R["results"].items():
        pe = r["seeds"][0]["first_lift"]["train"]["per_episode"]
        err = {k: abs(x["predicted_mm"] - x["expert_mm"]) for k, x in pe.items()}
        fit[v] = {"onset_row_in_stride4_rows": {"episodes": sum(seen[k] for k in err), "abs_mean_mm": float(np.mean([e_ for k, e_ in err.items() if seen[k]]))},
                  "onset_row_not_in_stride4_rows": {"episodes": sum(not seen[k] for k in err), "abs_mean_mm": float(np.mean([e_ for k, e_ in err.items() if not seen[k]]))},
                  "signed_mean_mm_seed0_train": r["seeds"][0]["first_lift"]["train"]["signed_mean_mm"], "signed_mean_mm_seed0_held_out": r["seeds"][0]["first_lift"]["held_out"]["signed_mean_mm"]}
    # the expert's lift-off segment (begin_lift until the causal withdraw event) in all 119 recordings
    geo = []
    for d in train_eps + val:
        meta, S, PR = DS.load_episode(ROOT / d, privileged=True)
        p = S["obs.eef_pos"].astype(float)
        ph, tau, ev = P20.phases_of(S, p, len(p))
        a, b = ev["begin_lift"], ev["withdraw"]
        seg = slice(a, b + 1)
        geo.append({"episode": Path(d).name, "steps": b - a, "rise_mm": (p[b, 2] - p[a, 2]) * 1000, "horizontal_mm": float(np.linalg.norm(p[b, :2] - p[a, :2]) * 1000),
                    "max_horizontal_mm": float(np.max(np.linalg.norm(p[seg, :2] - p[a, :2], axis=1)) * 1000),
                    "min_arm_clear_mm": float(PR["priv.arm_clear_m"][seg].min() * 1000), "cup_clear_mm_at_lift_off_end": float(PR["priv.obj_clear_m"][b] * 1000),
                    "rise_at_expert_withdraw_start_mm": float((p[int(np.argmax(S["label.phase"] == meta["phases"].index("withdraw_lift"))), 2] - p[a, 2]) * 1000)})
    arr = lambda k: np.array([g[k] for g in geo if g[k] is not None])
    res = {"feature": "V2-F021", "learned_vs_training_mean": {v: {"held_out_abs_mm_mean_over_seeds": r["mean_over_seeds"]["first_lift_held_out_abs_mm"], "held_out_within_2mm_mean": r["mean_over_seeds"]["held_out_within_2mm"]} for v, r in R["results"].items()}
           | {"training_mean_constant": R["training_mean_onset_baseline"]["held_out"]}, "fit_of_training_onsets_seed0": fit,
           "expert_lift_off_segment": {"episodes": len(geo), "steps": np.percentile(arr("steps"), [0, 50, 100]).tolist(), "rise_mm": np.percentile(arr("rise_mm"), [0, 50, 100]).tolist(),
                                       "horizontal_mm_at_end": np.percentile(arr("horizontal_mm"), [0, 50, 100]).tolist(), "max_horizontal_mm": np.percentile(arr("max_horizontal_mm"), [0, 50, 100]).tolist(),
                                       "min_arm_clearance_mm": np.percentile(arr("min_arm_clear_mm"), [0, 5, 50]).tolist(), "cup_clearance_mm_at_lift_off_end": np.percentile(arr("cup_clear_mm_at_lift_off_end"), [0, 5, 50]).tolist(),
                                       "rise_at_expert_withdraw_start_mm": np.percentile(arr("rise_at_expert_withdraw_start_mm"), [0, 50, 100]).tolist(), "per_episode": geo}}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "expert_lift_off_segment"}, indent=1))
    print(json.dumps({k: v for k, v in res["expert_lift_off_segment"].items() if k != "per_episode"}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "train":
        train(a[2])
    elif len(a) > 2 and a[1] == "analyze":
        analyze(a[2])
    else:
        sys.exit(__doc__)
