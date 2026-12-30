#!/usr/bin/env python3
"""F019: closed-loop evaluation of the F018 geometric-target predictor (representation A) from the 12 F017 checkpoints.

  <training env python>  v2_f019_policy.py train <out.json>     retrain the F018 A / state+history predictor with the identical
                                                                 recipe (seeds 0, 1, 2), check the reproduced held-out metrics
                                                                 against docs/v2_f018/learnability.json, export seed 0
  <simulator env python> v2_f019_policy.py run <seed>           one closed-loop rollout from that scene's F017 checkpoint
  <simulator env python> v2_f019_policy.py smoke <seed>         pipeline check with a zero-motion stub target for 20 steps (not an evaluation)
  <simulator env python> v2_f019_policy.py summary              docs/v2_f019/summary.json
  <simulator env python> v2_f019_policy.py diagnose <out.json>  offline: input check, open- vs closed-loop error, lift-onset ambiguity

The predictor is an MLP on the 26-D base-frame robot state and the realized end-effector motion over the previous 10
steps. It sees no images and no language: it is NOT a vision-language-action model. Its output, the relative
end-effector pose 10 steps ahead, goes through the F018 gain-4 tracker (straight-line / slerp interpolation from the
pose at the chunk start), the unchanged action scaling and caps, the frozen OSC controller and the frozen monitor."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

MODEL = ROOT / "traces/v2/f019/model_A_state_hist_seed0.npz"
TRAIN_INPUTS = ROOT / "traces/v2/f019/train_inputs_normalized.npy"
OUT = ROOT / "traces/v2/f019/rollouts"
DOCS = ROOT / "docs/v2_f019"
F018_LEARN = ROOT / "docs/v2_f018/learnability.json"
REPRO_TOL = 0.05                     # relative tolerance on the reproduced mean held-out errors (GPU reductions are not bit-deterministic)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------- model
def gelu(x):
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def forward(M, X):
    """NumPy forward pass of the exported MLP (Linear-GELU-Linear-GELU-Linear, exact-erf GELU as torch.nn.GELU)."""
    h = (np.asarray(X, np.float64) - M["xm"]) / M["xs"]
    n = int(M["layers"])
    for i in range(n):
        h = h @ M[f"W{i}"].T + M[f"b{i}"]
        if i < n - 1:
            h = gelu(h)
    return h * M["ys"] + M["ym"]


def load_model():
    z = np.load(MODEL)
    return {k: (z[k].astype(np.float64) if z[k].dtype.kind == "f" else z[k]) for k in z.files}


def train(out):
    import torch
    import v2_f018_geometry as G
    data, train_eps, val = G.load()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def stack(eps):                                                    # = v2_f018_geometry.learn stack(eps, "state_hist", "A")
        Xs, Ys, Gs = [], [], []
        for d in eps:
            e = data[d]
            keep, _ = G.feature_rows(data, d)
            Xs.append(np.concatenate([e["X"][keep], e["hist"][keep]], 1))
            Ys.append(e["A"][keep])
            Gs.append(e["group"][keep])
        return np.concatenate(Xs).astype(np.float32), np.concatenate(Ys).astype(np.float32), np.concatenate(Gs)

    def fit(Xtr, Ytr, seed):                                           # = v2_f018_geometry.learn fit, returning the network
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
        return net, (xm, xs, ym, ys), (lambda X: net(torch.tensor((X - xm) / xs, device=dev)).detach().cpu().numpy() * ys + ym)

    Xtr, Ytr, _ = stack(train_eps)
    Xva, Yva, Gva = stack(val)
    per_seed, nets = [], {}
    for s in G.SEEDS:
        net, norm, pred = fit(Xtr, Ytr, s)
        per_seed.append(G.errors("A", pred(Xva), Yva))
        nets[s] = (net, norm, pred)
    rep = G.summarize(per_seed, Gva)
    ref = json.loads(F018_LEARN.read_text())["results"]["A/state_hist"]
    comp = {}
    for k in ("endpoint_translation_mm", "endpoint_rotation_rad"):
        for g in G.GROUPS + ("all",):
            a, b = rep["metrics"][k][g]["mean"], ref["metrics"][k][g]["mean"]
            comp[f"{k}/{g}"] = {"reproduced": a, "f018": b, "relative_difference": (a - b) / b}
    ok = all(abs(v["relative_difference"]) <= REPRO_TOL for v in comp.values())
    # export seed 0 and check the NumPy forward pass against torch
    net, (xm, xs, ym, ys), pred = nets[0]
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    np.savez(MODEL, layers=len(lin), xm=xm, xs=xs, ym=ym, ys=ys, **{f"W{i}": l.weight.detach().cpu().numpy() for i, l in enumerate(lin)}, **{f"b{i}": l.bias.detach().cpu().numpy() for i, l in enumerate(lin)})
    np.save(TRAIN_INPUTS, ((Xtr - xm) / xs).astype(np.float32))
    M = load_model()
    diff = float(np.abs(forward(M, Xva) - pred(Xva)).max())
    seed0 = G.summarize([per_seed[0]], Gva)["metrics"]
    res = {"feature": "V2-F019", "recipe": "v2_f018_geometry.learn, A / state_hist (identical data, split, normalization, network, seeds)", "rows": {"train": int(len(Xtr)), "held_out": int(len(Xva))},
           "reproduced_vs_f018_mean_over_seeds": comp, "reproduced_within_tolerance": ok, "tolerance_relative": REPRO_TOL,
           "seed0_held_out": {k: {g: v[g]["mean"] for g in v} for k, v in seed0.items()}, "exported": {"model": str(MODEL.relative_to(ROOT)), "sha256": sha(MODEL), "numpy_vs_torch_max_abs_difference": diff}}
    DOCS.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"ok": ok, "numpy_vs_torch": diff, "all": comp["endpoint_translation_mm/all"], "extraction": comp["endpoint_translation_mm/extraction"]}, indent=1))


# ---------------------------------------------------------------------------------------------------------------------- rollouts
def run(seed, smoke=False):
    import v1_task
    import v2_collect
    scenes = {r["seed"]: r for r in json.loads((ROOT / "docs/v2_f017/scenes.json").read_text())["scenes"]}
    if seed not in scenes:
        sys.exit("refused: not one of the 12 preregistered F017 scenes")
    rec = json.loads((DOCS / "training.json").read_text())
    if not rec["reproduced_within_tolerance"] or sha(MODEL) != rec["exported"]["sha256"] or rec["exported"]["numpy_vs_torch_max_abs_difference"] > 1e-4:
        sys.exit("refused: the retrained predictor is not verified")
    pdir = ROOT / f"traces/v2/f017/planner/seed_{seed}"
    reg = json.loads((ROOT / "docs/v1_task/registrations/reg_registration.json").read_text())
    pinned = {**v1_task.frozen(), "v1_task_worker.py": reg["sha256"]["v1_task_worker.py"]}
    bad = [p for p, h in pinned.items() if v2_collect.sha(ROOT / p) != h]
    rel = f"traces/v2/f019/{'smoke' if smoke else 'rollouts'}/seed_{seed}"
    out = ROOT / rel
    if bad or out.exists():
        sys.exit(f"refused: frozen mismatch {bad}, rollout exists {out.exists()}")
    out.mkdir(parents=True)
    gain = json.loads((ROOT / "docs/v2_f018/gain.json").read_text())["gain"]
    cfg = {"expert_dir": f"traces/v2/f004_val_planner/seed_{seed}", "f017_planner_dir": str(pdir.relative_to(ROOT)), "out_dir": rel, "model": str(MODEL.relative_to(ROOT)), "gain": gain, "max_steps": 750, "smoke": smoke}
    v1_task.WORKER = ROOT / "v2_f019_worker.py"
    t0 = time.time()
    r = v1_task.call(seed, "rollout", cfg, out / "unused_trace.json", out / "worker.log")
    if r is None or "error" in r:
        (out / "error.json").write_text(json.dumps(r, indent=1, default=str))
        sys.exit(f"failed: {(r or {}).get('error', '')[-2000:]}")
    r["wall_s"] = round(time.time() - t0, 1)
    r["provenance"] = {"config": cfg, "model_sha256": sha(MODEL), "sha256": {p: sha(ROOT / p) for p in ("v2_f019_policy.py", "v2_f019_worker.py", "v2_f018_worker.py", "v2_f017_worker.py", "v2_dataset.py", "v1_task_worker.py")}}
    (out / "summary.json").write_text(json.dumps(r, indent=1, default=float))
    print(json.dumps({k: r[k] for k in ("seed", "extraction_success", "ended_by", "stop", "steps_from_checkpoint")}, default=str))


def summary():
    rows = {}
    train_x = np.load(TRAIN_INPUTS)
    M = load_model()
    sub = train_x[np.random.default_rng(0).choice(len(train_x), min(len(train_x), 20000), replace=False)]
    for f in sorted(OUT.glob("seed_*/summary.json")):
        s = json.loads(f.read_text())
        z = np.load(f.parent / "chunks.npz")
        xin = (z["inputs"] - M["xm"]) / M["xs"]
        nn = np.sqrt(((xin[:, None, :] - sub[None]) ** 2).sum(-1)).min(1) / np.sqrt(xin.shape[1])          # RMS per-dimension distance to the nearest training input
        s["input_novelty_rms_z_to_nearest_training_row"] = {"per_chunk": nn.tolist(), "first_chunk": float(nn[0]), "max": float(nn.max()), "median": float(np.median(nn))}
        dvg, err = np.array(s["chunk_diagnostics"]["path_divergence_mm"]), np.array(s["chunk_diagnostics"]["prediction_minus_nearest_expert_target_mm"])
        if len(dvg) >= 4:
            from scipy.stats import spearmanr
            s["error_vs_divergence_spearman"] = float(spearmanr(dvg, err).correlation)
        rows[str(s["seed"])] = s
    ref_open = {"held_out_open_loop_extraction_endpoint_mm": json.loads((DOCS / "training.json").read_text())["seed0_held_out"]["endpoint_translation_mm"]["extraction"]}
    nn_val = None
    res = {"feature": "V2-F019", "model": "state + 10-step history MLP (no images, no language): not a VLA", "scenes": len(rows),
           "extraction_success": sum(r["extraction_success"] for r in rows.values()), "success_scenes": [k for k, r in rows.items() if r["extraction_success"]],
           "ended_by": {e: sum(r["ended_by"] == e for r in rows.values()) for e in sorted({r["ended_by"] for r in rows.values()})},
           "clearance_stop_within_62_steps": [k for k, r in rows.items() if r["stop"] and "clearance" in r["stop"]["reason"] and r["stop"]["step"] - r["checkpoint"]["step"] <= 62],
           "gripper_open_commands": sum(r["gripper_open_commands_after_checkpoint"] for r in rows.values()),
           "references": {"f017_direct_action_smolvla": "3/12", "frozen_planner": "11/12", "f018_expert_target_tracker": "11/12"}, "open_loop_reference": ref_open, "per_scene": rows}
    res["secondary_no_early_clearance_stop"] = f"{len(rows) - len(res['clearance_stop_within_62_steps'])}/{len(rows)}"
    (DOCS / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("extraction_success", "success_scenes", "ended_by", "clearance_stop_within_62_steps", "gripper_open_commands", "secondary_no_early_clearance_stop")}, indent=1))
    for k, r in rows.items():
        print(k, r["ended_by"], (r["stop"] or {}).get("reason", "")[:60], r["steps_from_checkpoint"], "rise %.3f" % r["cup_rise_max_m"], "margin %.1f" % r["min_monitored_margin_mm"],
              "div %.1f" % max(r["chunk_diagnostics"]["path_divergence_mm"]), "err %.1f" % float(np.median(r["chunk_diagnostics"]["prediction_minus_nearest_expert_target_mm"])),
              "nov %.2f/%.2f" % (r["input_novelty_rms_z_to_nearest_training_row"]["first_chunk"], r["input_novelty_rms_z_to_nearest_training_row"]["max"]), "rho", r.get("error_vs_divergence_spearman"))


# ---------------------------------------------------------------------------------------------------------------------- diagnose
def diagnose(out):
    """Offline, from recordings and the saved rollout chunks (no simulation):
    (1) input pipeline: the closed-loop first input/prediction vs the recorded expert input at the checkpoint;
    (2) open-loop error along each scene's expert continuation vs closed-loop error by elapsed chunk;
    (3) lift-onset ambiguity in the TRAINING data: inputs and targets just before vs at the expert's lift_off, and the
        predictor's in-sample output there."""
    import v2_dataset as DS
    import v2_f018_geometry as G
    M = load_model()
    scenes = [r["seed"] for r in json.loads((ROOT / "docs/v2_f017/scenes.json").read_text())["scenes"]]
    res = {"feature": "V2-F019", "scenes": {}, "by_elapsed_chunk": {}}
    ol_by, cl_by = {}, {}
    for s in scenes:
        d = f"traces/v2/f004_val_planner/seed_{s}"
        if s == 2048:                                                  # the planner never completed extraction here: no exported segment to compare against
            r = json.loads((OUT / f"seed_{s}" / "summary.json").read_text())
            res["scenes"][str(s)] = {"open_loop": None, "closed_loop_error_mm_by_chunk": r["chunk_diagnostics"]["prediction_minus_nearest_expert_target_mm"]}
            continue
        e = G.episode(d)
        meta, S = DS.load_episode(ROOT / d)
        tg = int(np.argmax(S["label.phase"] == meta["phases"].index("lift_off")))
        tix = {int(t): i for i, t in enumerate(e["t"])}
        z = np.load(OUT / f"seed_{s}" / "chunks.npz")
        r = json.loads((OUT / f"seed_{s}" / "summary.json").read_text())
        i0 = tix[tg]
        x_rec = np.concatenate([e["X"][i0], e["hist"][i0]])
        p_rec = forward(M, x_rec[None])[0]
        ol = []
        for k in range(0, 60):
            t = tg + 10 * k
            if t not in tix:
                break
            i = tix[t]
            pr = forward(M, np.concatenate([e["X"][i], e["hist"][i]])[None])[0]
            ol.append(float(np.linalg.norm(pr[:3] - e["A"][i][:3]) * 1000))
        cl = r["chunk_diagnostics"]["prediction_minus_nearest_expert_target_mm"]
        for k, v in enumerate(ol):
            ol_by.setdefault(k, []).append(v)
        for k, v in enumerate(cl):
            cl_by.setdefault(k, []).append(v)
        res["scenes"][str(s)] = {"checkpoint_step": tg, "first_input_max_abs_difference_closed_loop_vs_recorded": float(np.abs(z["inputs"][0] - x_rec).max()),
                                 "first_prediction_closed_loop_mm": (z["pred"][0][:3] * 1000).tolist(), "first_prediction_from_recorded_input_mm": (p_rec[:3] * 1000).tolist(),
                                 "expert_target_at_checkpoint_mm": (e["A"][i0][:3] * 1000).tolist(), "open_loop_error_mm_by_chunk": ol, "closed_loop_error_mm_by_chunk": cl,
                                 "closed_loop_divergence_mm_by_chunk": r["chunk_diagnostics"]["path_divergence_mm"]}
    for k in sorted(set(ol_by) | set(cl_by)):
        res["by_elapsed_chunk"][k] = {"open_loop_mean_mm": float(np.mean(ol_by[k])) if k in ol_by else None, "closed_loop_mean_mm": float(np.mean(cl_by[k])) if k in cl_by else None,
                                      "closed_loop_scenes": len(cl_by.get(k, []))}
    # (3) lift-onset ambiguity in the training data
    src = json.loads((ROOT / "traces/v2/lerobot/f004_extract108/meta/v2_source.json").read_text())["episodes"]
    rows = {"verify_last": [], "lift_onset": []}
    for ep in src:
        e = G.episode(ep["source"])
        meta, S = DS.load_episode(ROOT / ep["source"])
        if "lift_off" not in meta["phases"]:
            continue
        tl = int(np.argmax(S["label.phase"] == meta["phases"].index("lift_off")))
        tix = {int(t): i for i, t in enumerate(e["t"])}
        for key, t in (("verify_last", tl - 10), ("lift_onset", tl)):
            if t in tix:
                i = tix[t]
                x = np.concatenate([e["X"][i], e["hist"][i]])
                pr = forward(M, x[None])[0]
                rows[key].append({"hist_mm": float(np.linalg.norm(e["hist"][i][:3]) * 1000), "target_z_mm": float(e["A"][i][2] * 1000), "pred_z_mm": float(pr[2] * 1000), "x": x})
    xs = {k: np.array([r_["x"] for r_ in v]) for k, v in rows.items()}
    sep = float(np.linalg.norm(((xs["lift_onset"] - M["xm"]) / M["xs"]).mean(0) - ((xs["verify_last"] - M["xm"]) / M["xs"]).mean(0)) / np.sqrt(xs["lift_onset"].shape[1]))
    res["training_lift_onset"] = {k: {"episodes": len(v), "history_translation_mm_mean": float(np.mean([r_["hist_mm"] for r_ in v])), "target_z_mm_mean": float(np.mean([r_["target_z_mm"] for r_ in v])),
                                      "in_sample_predicted_z_mm_mean": float(np.mean([r_["pred_z_mm"] for r_ in v]))} for k, v in rows.items()}
    res["training_lift_onset"]["input_mean_separation_rms_z"] = sep
    res["training_lift_onset"]["note"] = "verify_last = 10 steps before lift_off (gripper closed, holding still); lift_onset = the first lift_off step (the F017/F019 checkpoint state)"
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"by_elapsed_chunk": {k: v for k, v in list(res["by_elapsed_chunk"].items())[:10]}, "training_lift_onset": res["training_lift_onset"],
                      "input_check": {k: v.get("first_input_max_abs_difference_closed_loop_vs_recorded") for k, v in res["scenes"].items()}}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "train":
        train(a[2])
    elif len(a) > 2 and a[1] == "run":
        run(int(a[2]))
    elif len(a) > 2 and a[1] == "smoke":                # software check with a zero-motion stub target (20 steps), outside the evaluation
        run(int(a[2]), smoke=True)
    elif len(a) > 1 and a[1] == "summary":
        summary()
    elif len(a) > 2 and a[1] == "diagnose":
        diagnose(a[2])
    else:
        sys.exit(__doc__)
