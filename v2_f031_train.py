#!/usr/bin/env python3
"""F031 training side (training environment's Python: LeRobot 0.6.2). The model, the goal pathway, the float32
correction, the loader and the inference server are F028's (v2_f028_goal), unchanged.

  python v2_f031_train.py export <arm> <train|val>         demonstrations -> LeRobot dataset (train: F028 replay + the arm's new episodes)
  python v2_f031_train.py stats <arm>                      put F028's normalization statistics into the arm's training set
  python v2_f031_train.py train <arm> <s1000|s2000>        fine-tune from the F028 checkpoint with the frozen recipe
  python v2_f031_train.py valloss <model> <out.json>       flow-matching loss of a final checkpoint on the held-out demonstration sets
  python v2_f031_train.py report                           docs/v2_f031/training.json (hashes, integrity, update statistics, runtime)

Both arms use the same code path, recipe, seed and sample order; the datasets have the same episodes and frames in
the same order and differ only in the image streams of the new episodes."""
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f016_fp32 as F16  # noqa: E402
import v2_f028_goal as G  # noqa: E402
import v2_f028_skill as K  # noqa: E402
import v2_f028_stage1 as S1  # noqa: E402
import v2_f031_stage2 as P  # noqa: E402

LR = P.TRACES / "lerobot"
F028_ROOT, F028_REPO = S1.TRACES / "lerobot" / "train300", "v2/f028_train300"
NORMALIZED = ("observation.state", "action", G.GOAL_KEY)
VAL_SETS = {"f028_heldout_goal": (S1.TRACES / "lerobot" / "heldout30", "v2/f028_heldout30"), "f031_val_hidden": (LR / "control_val", "v2/f031_control_val"), "f031_val_visible": (LR / "treatment_val", "v2/f031_treatment_val")}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def export(arm, kind):
    """Same exporter loop as F028's (frame t = observation before action t). The episode order is F028's stored
    training seeds followed by the new accepted seeds, identical in the two arms."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    assert arm in P.ARMS and kind in ("train", "val", "pilot")
    root, stage = LR / f"{arm}_{kind}", P.TRACES / "stage" / f"{arm}_{kind}"
    assert not root.exists(), "output exists: not overwritten"
    stage.mkdir(parents=True, exist_ok=True)
    src = []
    if kind == "train":
        src += [(s, S1.TRACES / "demos" / f"seed_{s}.npz", S1.TRACES / "demos" / f"seed_{s}.json", "f028") for s in json.loads((S1.DOCS / "eval_sets.json").read_text())["training_seeds"]]
    src += [(s, P.TRACES / "demos" / arm / f"seed_{s}.npz", P.TRACES / "demos" / f"seed_{s}.json", "f031") for s in P.stored(kind)]
    ds = LeRobotDataset.create(repo_id=f"v2/f031_{arm}_{kind}", fps=K.FPS, features=G.features(), root=root, robot_type="PandaOmron", use_videos=True)
    eps = []
    for seed, npz, js, origin in src:
        for f in (npz, js):                                             # one directory per dataset, so that F028's verify can read it
            link = stage / f"seed_{seed}{f.suffix}"
            if not link.exists():
                os.symlink(f, link)
        meta = json.loads(js.read_text())
        assert meta["stored"] and K.split_of(seed) == "train"
        z = np.load(npz)
        for t in range(len(z["action"])):
            fr = {key: z[f"image.{cam}"][t] for cam, key in K.CAMERAS.items()}
            fr.update({"observation.state": z["state"][t], G.GOAL_KEY: z["goal"][t], "action": z["action"][t], "sim_time": np.array([z["sim_time"][t]], np.float32), "task": meta["instruction"]})
            ds.add_frame(fr)
        ds.save_episode()
        eps.append({"episode_index": len(eps), "seed": seed, "steps": int(len(z["action"])), "skill": meta["skill"], "object": meta["object"], "scene": meta["scene"], "origin": origin})
    ds.finalize()
    (root / "meta" / "f028_source.json").write_text(json.dumps({"camera_keys": K.CAMERAS, "goal_names": K.GOAL_NAMES, "action_layout": K.ACTION_LAYOUT, "demo_dir": str(stage), "split": "train", "episodes": eps,
                                                               "not_exported": ["phase labels", "object pose", "outcome"]}, indent=1))
    print(json.dumps({"dataset": str(root), "episodes": len(eps), "frames": sum(e["steps"] for e in eps), "f028_replay_episodes": sum(e["origin"] == "f028" for e in eps)}))


def stats(arm, kind="train"):
    """Normalization: F028's training statistics for the state, the action and the goal (the fine-tuned network keeps
    the input and output scaling it was trained with; identical in both arms). The dataset's own statistics are kept
    beside them for the record."""
    root = LR / f"{arm}_{kind}"
    f, own = root / "meta" / "stats.json", root / "meta" / "stats_own.json"
    assert not own.exists(), "already replaced"
    st, ref = json.loads(f.read_text()), json.loads((F028_ROOT / "meta" / "stats.json").read_text())
    own.write_text(json.dumps(st))
    shift = {k: {"mean_shift_in_f028_std_max": float(np.max(np.abs(np.asarray(st[k]["mean"]) - np.asarray(ref[k]["mean"])) / np.maximum(np.asarray(ref[k]["std"]), 1e-6))),
                 "std_ratio_min_max": [float(np.min(np.asarray(st[k]["std"]) / np.maximum(np.asarray(ref[k]["std"]), 1e-6))), float(np.max(np.asarray(st[k]["std"]) / np.maximum(np.asarray(ref[k]["std"]), 1e-6)))]} for k in NORMALIZED}
    for k in NORMALIZED:
        st[k] = ref[k]
    f.write_text(json.dumps(st))
    (root / "meta" / "f031_stats.json").write_text(json.dumps({"normalization_source": str(F028_ROOT.relative_to(ROOT)), "keys": list(NORMALIZED), "own_statistics_vs_f028": shift}, indent=1))
    print(json.dumps(shift, indent=1))


def train(arm, start, kind="train", steps=None):
    """lerobot-train with F028's goal pathway and float32 correction, initialised bit-exactly from the F028 checkpoint.
    kind="pilot" with a few steps is the smoke test of this code path on the pilot demonstrations."""
    import lerobot.scripts.lerobot_train as LT
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from safetensors import safe_open
    from safetensors.torch import load_model
    assert arm in P.ARMS and start in P.START
    ckpt, T = ROOT / P.START[start], dict(P.TRAINING)
    if steps:
        T.update({"steps": steps, "save_freq": steps})
    out_dir = ROOT / "traces/v2/train" / (f"f031_{arm}_{start}" if kind == "train" else f"f031_smoke_{arm}_{start}")
    original = LT.make_optimizer_and_scheduler

    def patched(cfg, policy):
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        st = LeRobotDatasetMetadata(cfg.dataset.repo_id, root=cfg.dataset.root).stats[G.GOAL_KEY]
        new = G.install_goal_pathway(policy, "expert", st)
        report = F16.cast_trainable_to_fp32(policy)
        missing, unexpected = load_model(policy, str(ckpt / "model.safetensors"), strict=False)
        assert not unexpected and not [k for k in missing if "goal_pathway" in k], (missing, unexpected)
        sd, n = {**dict(policy.named_parameters()), **dict(policy.named_buffers())}, 0
        with safe_open(str(ckpt / "model.safetensors"), "pt") as f:
            for k in f.keys():
                if k in sd:
                    t = f.get_tensor(k)
                    assert sd[k].dtype == t.dtype and bool((sd[k].detach().cpu() == t).all()), k
                    n += 1
        opt, sched = original(cfg, policy)
        in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
        report.update({"mode": "expert", "initialized_from": str(ckpt.relative_to(ROOT)), "init_model_sha256": sha(ckpt / "model.safetensors"), "tensors_loaded_bit_exact": n, "missing_keys": list(missing),
                       "goal_pathway_parameters": new, "goal_pathway_in_optimizer": all(id(p) in in_opt for nme, p in policy.named_parameters() if "goal_pathway" in nme),
                       "trainable_not_in_optimizer": [nme for nme, p in policy.named_parameters() if p.requires_grad and id(p) not in in_opt],
                       "optimizer_state": "new AdamW state", "goal_normalization_in_weights": {"mean": policy.model.goal_pathway.mean.tolist(), "std": policy.model.goal_pathway.std.tolist()},
                       "goal_normalization_matches_dataset_statistics": bool(np.allclose(policy.model.goal_pathway.mean.cpu().numpy(), np.asarray(st["mean"]), atol=1e-6))})
        (out / "f028_goal.json").write_text(json.dumps({"mode": "expert"}))       # read by F028's loader
        (out / "f031_init.json").write_text(json.dumps(report, indent=1))
        F16.install_update_probe(opt, policy, out / "f031_update_probe.jsonl")
        first = {"done": False}

        def grad_hook(o, args, kwargs):
            if not first["done"]:
                first["done"] = True
                (out / "f031_first_step_gradients.json").write_text(json.dumps(G.gradient_report(policy), indent=1))
        opt.register_step_pre_hook(grad_hook)
        print("F031:", json.dumps({"arm": arm, "start": start, "loaded": n, "cast": report["cast_tensors"]}), flush=True)
        return opt, sched

    LT.make_optimizer_and_scheduler = patched
    (ROOT / "traces/v2/train").mkdir(parents=True, exist_ok=True)
    sys.argv = ["lerobot-train", "--policy.path=lerobot/smolvla_base", "--policy.push_to_hub=false", f"--dataset.repo_id=v2/f031_{arm}_{kind}", f"--dataset.root={LR / f'{arm}_{kind}'}",
                f"--steps={T['steps']}", f"--batch_size={T['batch_size']}", f"--save_freq={T['save_freq']}", f"--log_freq={min(100, T['steps'] // 2)}", "--num_workers=6", f"--seed={int(start[1:])}",
                f"--policy.optimizer_lr={T['optimizer_lr']}", f"--policy.scheduler_warmup_steps={T['scheduler_warmup_steps']}", f"--policy.scheduler_decay_steps={T['scheduler_decay_steps']}", f"--output_dir={out_dir}"]
    t0 = time.time()
    LT.main()
    (out_dir / "f031_runtime.json").write_text(json.dumps({"wall_s": time.time() - t0, "steps": T["steps"]}))


def valloss(model, out, stride=4, batch=16):
    """Mean flow-matching loss of a final checkpoint on held-out demonstrations, with the same noise and time samples
    for every model (the scenes are in no training set)."""
    import torch
    from torch.utils.data import DataLoader, Subset
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    policy, pre, _ = G.load(ROOT / P.MODELS[model] if model in P.MODELS else ROOT / P.START[model])
    res = {"model": model}
    for name, (root, repo) in VAL_SETS.items():
        ds = LeRobotDataset(repo, root=root, delta_timestamps={"action": [i / K.FPS for i in range(K.CHUNK)]})
        dl = DataLoader(Subset(ds, list(range(0, len(ds), stride))), batch_size=batch, shuffle=False, num_workers=4)
        g = torch.Generator(device="cuda").manual_seed(31)
        tot, n = 0.0, 0
        with torch.no_grad():
            for raw in dl:
                b = pre(dict(raw))
                B = b["action"].shape[0]
                noise = torch.randn((B, K.CHUNK, policy.config.max_action_dim), generator=g, device="cuda")
                tm = torch.rand(B, generator=g, device="cuda") * 0.999 + 0.001
                loss, _ = policy.forward(b, noise=noise, time=tm)
                tot, n = tot + float(loss) * B, n + B
        res[name] = {"loss": tot / n, "frames": n}
        print(model, name, res[name], flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))


def report():
    """Checkpoint hashes, initialisation and precision integrity, update statistics, training loss and runtime."""
    from safetensors.torch import load_file
    out = {"feature": "V2-F031", "recipe": P.TRAINING, "start_checkpoints": {s: {"path": p, "model_sha256": sha(ROOT / p / "model.safetensors")} for s, p in P.START.items()}, "models": {}}
    for m, p in P.MODELS.items():
        run = (ROOT / p).parents[2]
        if not (ROOT / p / "model.safetensors").exists():
            continue
        init, grads = json.loads((run / "f031_init.json").read_text()), json.loads((run / "f031_first_step_gradients.json").read_text())
        probe = [json.loads(l) for l in (run / "f031_update_probe.jsonl").read_text().splitlines()]
        ratios = [g["realised_over_intended"] for r in probe for g in r["groups"].values()]
        start = m.split("_")[1]
        norm = {f: all(bool((a[k] == b[k]).all()) for k in a) for f in ("policy_preprocessor_step_5_normalizer_processor.safetensors", "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
                for a, b in [(load_file(str(ROOT / p / f)), load_file(str(ROOT / P.START[start] / f)))]}
        log = run.parent / (run.name + ".log")
        losses = []
        if log.exists():
            import re
            losses = [(100 * (i + 1), float(b), float(c)) for i, (b, c) in enumerate(re.findall(r"step:\S+ .*? loss:(\S+) grdn:(\S+)", log.read_text()))]      # logged every 100 steps: mean loss and gradient norm
        out["models"][m] = {"checkpoint": p, "model_sha256": sha(ROOT / p / "model.safetensors"), "initialized_from": init["initialized_from"], "init_model_sha256": init["init_model_sha256"], "tensors_loaded_bit_exact": init["tensors_loaded_bit_exact"],
                            "missing_keys": init["missing_keys"], "trainable_not_in_optimizer": init["trainable_not_in_optimizer"], "goal_pathway_in_optimizer": init["goal_pathway_in_optimizer"],
                            "trainable_dtypes": grads["trainable_dtypes"], "trainable_tensors": grads["trainable_tensors"], "tensors_without_gradient": grads["tensors_without_gradient"], "nonfinite_gradient_tensors": grads["nonfinite_gradient_tensors"],
                            "update_probe_rows": len(probe), "update_probe_first": probe[0] if probe else None, "update_probe_last": probe[-1] if probe else None, "realised_over_intended_min_max": [min(ratios), max(ratios)], "optimizer_state_dtypes": sorted({k.split(":")[2] for r in probe for k in r["groups"]}),
                            "normalizer_identical_to_f028": norm, "runtime": json.loads((run / "f031_runtime.json").read_text()) if (run / "f031_runtime.json").exists() else None,
                            "training_loss_logged": {"first": losses[:1], "last": losses[-1:], "mean_first_5": float(np.mean([l[1] for l in losses[:5]])) if losses else None, "mean_last_10": float(np.mean([l[1] for l in losses[-10:]])) if losses else None,
                                                     "gradient_norm_mean_last_10": float(np.mean([l[2] for l in losses[-10:]])) if losses else None, "points": len(losses), "curve_every_500": [l for l in losses if l[0] % 500 == 0]}}
    (P.DOCS / "training.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({m: {k: v[k] for k in ("model_sha256", "tensors_loaded_bit_exact", "trainable_dtypes", "realised_over_intended_min_max", "normalizer_identical_to_f028", "runtime", "training_loss_logged")} for m, v in out["models"].items()}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "export":
        export(a[2], a[3])
    elif a[1] == "stats":
        stats(a[2], *a[3:])
    elif a[1] == "train":
        train(a[2], a[3])
    elif a[1] == "smoke":
        train(a[2], a[3], "pilot", 20)
    elif a[1] == "valloss":
        valloss(a[2], a[3])
    elif a[1] == "report":
        report()
    else:
        sys.exit(__doc__)
