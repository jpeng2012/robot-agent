#!/usr/bin/env python3
"""F032 training side (training environment's Python: LeRobot). The model, the goal pathway, the float32 correction,
the loader and the inference server are F028's (v2_f028_goal), unchanged; the recipe is F031's.

  python v2_f032_train.py export <arm> <shard> <nshards> [pilot]   the arm's new demonstrations -> LeRobot dataset shard
  python v2_f032_train.py merge <arm> [pilot]                      replay (F031's treatment training set) + shards -> the arm's training set; F028 normalization
  python v2_f032_train.py train <arm> <s1000|s2000>                fine-tune from the F031 visual-diversity checkpoint
  python v2_f032_train.py smoke <arm> <s1000|s2000>                30 steps on the pilot set (code-path check)
  python v2_f032_train.py valloss <model> <out.json>               flow-matching loss on F028's and F031's held-out demonstrations
  python v2_f032_train.py report                                   docs/v2_f032/training.json
  python v2_f032_train.py baseprobe                                exploratory, offline: dependence of the command on the base-displacement state inputs

Both arms: same initialisation, recipe, steps, seed and replay episodes; they differ in the new episodes only
(treatment: drawer demonstrations; control: familiar tabletop/Stack demonstrations, the same number)."""
import hashlib
import json
import os
import re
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
import v2_f031_stage2 as P31  # noqa: E402
import v2_f032_stage3 as P  # noqa: E402

LR = P.TRACES / "lerobot"
F028_ROOT = S1.TRACES / "lerobot" / "train300"
NORMALIZED = ("observation.state", "action", G.GOAL_KEY)
REPLAY = {"train": (P31.TRACES / "lerobot" / "treatment_train", "v2/f031_treatment_train"), "pilot": (P31.TRACES / "lerobot" / "treatment_pilot", "v2/f031_treatment_pilot")}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sources(arm, kind):
    """(demonstration id, npz, json) of the arm's new episodes, in exporter order."""
    if arm == "treatment":
        d = P.TRACES / ("pilot_demos" if kind == "pilot" else "demos")
        return [(i, d / f"seed_{i}.npz", d / f"seed_{i}.json") for i in P.demos("pilot" if kind == "pilot" else "drawer")]
    n = len(P.demos("pilot" if kind == "pilot" else "drawer"))
    d = P.TRACES / "control" / "demos"
    return [(s, d / "treatment" / f"seed_{s}.npz", d / f"seed_{s}.json") for s in P.control_demos(n)]


def export(arm, shard, nshards, kind="train"):
    """F028's exporter loop (frame t = observation before action t) on one shard of the arm's new episodes."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    assert arm in P.ARMS
    name = f"{kind}_new_{arm}_{shard}"
    root, stage = LR / name, P.TRACES / "stage" / name
    assert not root.exists(), "output exists: not overwritten"
    stage.mkdir(parents=True, exist_ok=True)
    src = sources(arm, kind)
    src = src[shard * len(src) // nshards:(shard + 1) * len(src) // nshards]
    ds = LeRobotDataset.create(repo_id=f"v2/f032_{name}", fps=K.FPS, features=G.features(), root=root, robot_type="PandaOmron", use_videos=True)
    eps = []
    for did, npz, js in src:
        for f in (npz, js):
            link = stage / f"seed_{did}{f.suffix}"
            if not link.exists():
                os.symlink(f, link)
        meta = json.loads(js.read_text())
        assert meta["stored"] and K.split_of(did) == "train"
        z = np.load(npz)
        for t in range(len(z["action"])):
            fr = {key: z[f"image.{cam}"][t] for cam, key in K.CAMERAS.items()}
            fr.update({"observation.state": z["state"][t], G.GOAL_KEY: z["goal"][t], "action": z["action"][t], "sim_time": np.array([z["sim_time"][t]], np.float32), "task": meta["instruction"]})
            ds.add_frame(fr)
        ds.save_episode()
        eps.append({"episode_index": len(eps), "seed": did, "steps": int(len(z["action"])), "skill": meta["skill"], "object": meta["object"], "scene": meta["scene"], "origin": "f032_" + arm})
    ds.finalize()
    (root / "meta" / "f028_source.json").write_text(json.dumps({"camera_keys": K.CAMERAS, "goal_names": K.GOAL_NAMES, "action_layout": K.ACTION_LAYOUT, "demo_dir": str(stage), "split": "train", "episodes": eps,
                                                               "not_exported": ["phase labels", "object pose", "outcome"]}, indent=1))
    print(json.dumps({"dataset": str(root), "episodes": len(eps), "frames": sum(e["steps"] for e in eps)}))


def merge(arm, kind="train"):
    """Replay + the arm's shards -> one training set (LeRobot's aggregate: files are concatenated, nothing is re-encoded
    by this code). Checked against the sources; then F028's normalization statistics replace the merged ones."""
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    shards = sorted(LR.glob(f"{kind}_new_{arm}_*"), key=lambda p: int(p.name.split("_")[-1]))
    parts = [REPLAY[kind]] + [(p, f"v2/f032_{p.name}") for p in shards]
    root, repo = LR / f"{arm}_{kind}", f"v2/f032_{arm}_{kind}"
    assert shards and not root.exists(), "no shards, or the output exists"
    aggregate_datasets(repo_ids=[r for _, r in parts], roots=[p for p, _ in parts], aggr_repo_id=repo, aggr_root=root)
    out = LeRobotDataset(repo, root=root)
    hf = out.hf_dataset.with_format("numpy")
    cat = {k: [] for k in NORMALIZED}
    n_eps, episodes, own = 0, [], {}
    rng, img = np.random.default_rng(32), {"compared": 0, "max_abs_diff": 0.0}
    for p, r in parts:
        ds = LeRobotDataset(r, root=p)
        h = ds.hf_dataset.with_format("numpy")
        for k in NORMALIZED:
            cat[k].append(np.asarray(h[k]))
        side = json.loads((p / "meta" / "f028_source.json").read_text())
        episodes += [{**e, "episode_index": n_eps + e["episode_index"], "part": p.name} for e in side["episodes"]]
        for i in rng.choice(len(ds), size=min(6, len(ds)), replace=False):      # decoded frames: source against the merged set
            a, b = ds[int(i)], out[len(cat["action"][0]) * 0 + sum(len(x) for x in cat["action"][:-1]) + int(i)]
            for key in K.CAMERAS.values():
                img["compared"] += 1
                img["max_abs_diff"] = max(img["max_abs_diff"], float((a[key] - b[key]).abs().max()))
        if p != REPLAY[kind][0]:
            own[p.name] = json.loads((p / "meta" / "stats.json").read_text())
        n_eps += ds.num_episodes
    checks = {k: bool(np.array_equal(np.asarray(hf[k]), np.concatenate(cat[k]))) for k in NORMALIZED}
    checks.update({"episodes": out.num_episodes == n_eps == len(episodes), "frames": len(out) == sum(len(x) for x in cat["action"]), "decoded_frames_identical": img["max_abs_diff"] == 0.0})
    ep_idx = np.asarray(hf["episode_index"]).reshape(-1)
    checks["episode_lengths"] = bool(all(int((ep_idx == e["episode_index"]).sum()) == e["steps"] for e in episodes))
    st, ref = json.loads((root / "meta" / "stats.json").read_text()), json.loads((F028_ROOT / "meta" / "stats.json").read_text())
    (root / "meta" / "stats_merged.json").write_text(json.dumps(st))
    shift = {}
    for name, s in own.items():                                         # the new episodes' own statistics in units of F028's standard deviation
        shift[name] = {k: {"mean_shift_in_f028_std_max": float(np.max(np.abs(np.asarray(s[k]["mean"]) - np.asarray(ref[k]["mean"])) / np.maximum(np.asarray(ref[k]["std"]), 1e-6))),
                           "per_dimension_mean_shift_in_f028_std": (np.abs(np.asarray(s[k]["mean"]) - np.asarray(ref[k]["mean"])) / np.maximum(np.asarray(ref[k]["std"]), 1e-6)).round(3).tolist()} for k in NORMALIZED}
    for k in NORMALIZED:
        st[k] = ref[k]
    (root / "meta" / "stats.json").write_text(json.dumps(st))
    rec = {"dataset": str(root.relative_to(ROOT)), "parts": [str(p.relative_to(ROOT)) for p, _ in parts], "episodes": n_eps, "frames": len(out), "new_episodes": n_eps - len(json.loads((REPLAY[kind][0] / "meta" / "f028_source.json").read_text())["episodes"]),
           "checks": checks, "decoded_frames": img, "normalization_source": str(F028_ROOT.relative_to(ROOT)), "normalized_keys": list(NORMALIZED), "new_episode_statistics_vs_f028": shift, "ok": all(checks.values())}
    (root / "meta" / "f032_merge.json").write_text(json.dumps(rec, indent=1))
    (root / "meta" / "f032_episodes.json").write_text(json.dumps(episodes))
    print(json.dumps({k: v for k, v in rec.items() if k != "new_episode_statistics_vs_f028"}, indent=1), rec["ok"])
    assert rec["ok"], checks


def train(arm, start, kind="train", steps=None):
    """lerobot-train with F028's goal pathway and float32 correction, initialised bit-exactly from the F031 checkpoint."""
    import lerobot.scripts.lerobot_train as LT
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from safetensors import safe_open
    from safetensors.torch import load_model
    assert arm in P.ARMS and start in P.START
    ckpt, T = ROOT / P.START[start], dict(P.TRAINING)
    if steps:
        T.update({"steps": steps, "save_freq": steps})
    out_dir = ROOT / "traces/v2/train" / (f"f032_{arm}_{start}" if kind == "train" else f"f032_smoke_{arm}_{start}")
    original = LT.make_optimizer_and_scheduler

    def patched(cfg, policy):
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        st = LeRobotDatasetMetadata(cfg.dataset.repo_id, root=cfg.dataset.root).stats[G.GOAL_KEY]
        new = G.install_goal_pathway(policy, "expert", st)
        report = F16.cast_trainable_to_fp32(policy)
        missing, unexpected = load_model(policy, str(ckpt / "model.safetensors"), strict=False)
        assert not unexpected and not missing, (missing, unexpected)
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
                       "trainable_not_in_optimizer": [nme for nme, p in policy.named_parameters() if p.requires_grad and id(p) not in in_opt], "optimizer_state": "new AdamW state",
                       "goal_normalization_matches_dataset_statistics": bool(np.allclose(policy.model.goal_pathway.mean.cpu().numpy(), np.asarray(st["mean"]), atol=1e-6))})
        (out / "f028_goal.json").write_text(json.dumps({"mode": "expert"}))       # read by F028's loader
        (out / "f032_init.json").write_text(json.dumps(report, indent=1))
        F16.install_update_probe(opt, policy, out / "f032_update_probe.jsonl")
        first = {"done": False}

        def grad_hook(o, args, kwargs):
            if not first["done"]:
                first["done"] = True
                (out / "f032_first_step_gradients.json").write_text(json.dumps(G.gradient_report(policy), indent=1))
        opt.register_step_pre_hook(grad_hook)
        print("F032:", json.dumps({"arm": arm, "start": start, "loaded": n, "cast": report["cast_tensors"]}), flush=True)
        return opt, sched

    LT.make_optimizer_and_scheduler = patched
    sys.argv = ["lerobot-train", "--policy.path=lerobot/smolvla_base", "--policy.push_to_hub=false", f"--dataset.repo_id=v2/f032_{arm}_{kind}", f"--dataset.root={LR / f'{arm}_{kind}'}",
                f"--steps={T['steps']}", f"--batch_size={T['batch_size']}", f"--save_freq={T['save_freq']}", f"--log_freq={min(100, T['steps'] // 2)}", "--num_workers=6", f"--seed={int(start[1:])}",
                f"--policy.optimizer_lr={T['optimizer_lr']}", f"--policy.scheduler_warmup_steps={T['scheduler_warmup_steps']}", f"--policy.scheduler_decay_steps={T['scheduler_decay_steps']}", f"--output_dir={out_dir}"]
    t0 = time.time()
    LT.main()
    (out_dir / "f032_runtime.json").write_text(json.dumps({"wall_s": time.time() - t0, "steps": T["steps"]}))


def valloss(model, out):
    """F031's validation-loss routine and held-out sets, unchanged, on an F032 checkpoint."""
    import v2_f031_train as T31
    T31.P.MODELS = {**P31.MODELS, **P.MODELS}
    T31.valloss(model, out)


def report():
    """Checkpoint hashes, initialisation and precision integrity, update statistics, training loss and runtime."""
    from safetensors.torch import load_file
    out = {"feature": "V2-F032", "recipe": P.TRAINING, "start_checkpoints": {s: {"path": p, "model_sha256": sha(ROOT / p / "model.safetensors")} for s, p in P.START.items()}, "datasets": {}, "models": {}}
    for arm in P.ARMS:
        f = LR / f"{arm}_train" / "meta" / "f032_merge.json"
        if f.exists():
            out["datasets"][arm] = json.loads(f.read_text())
    for m, p in P.MODELS.items():
        run = (ROOT / p).parents[2]
        if not (ROOT / p / "model.safetensors").exists():
            continue
        init, grads = json.loads((run / "f032_init.json").read_text()), json.loads((run / "f032_first_step_gradients.json").read_text())
        probe = [json.loads(l) for l in (run / "f032_update_probe.jsonl").read_text().splitlines()]
        ratios = [g["realised_over_intended"] for r in probe for g in r["groups"].values()]
        start = m.split("_")[1]
        norm = {}
        for f in ("policy_preprocessor_step_5_normalizer_processor.safetensors", "policy_postprocessor_step_0_unnormalizer_processor.safetensors"):
            a, b = load_file(str(ROOT / p / f)), load_file(str(ROOT / P.START[start] / f))
            norm[f] = all(bool((a[k] == b[k]).all()) for k in a if k.rsplit(".", 1)[0] in NORMALIZED)
        log = run.parent / (run.name + ".log")
        losses = [(100 * (i + 1), float(b), float(c)) for i, (b, c) in enumerate(re.findall(r"step:\S+ .*? loss:(\S+) grdn:(\S+)", log.read_text()))] if log.exists() else []
        out["models"][m] = {"checkpoint": p, "model_sha256": sha(ROOT / p / "model.safetensors"), "initialized_from": init["initialized_from"], "init_model_sha256": init["init_model_sha256"], "tensors_loaded_bit_exact": init["tensors_loaded_bit_exact"],
                            "missing_keys": init["missing_keys"], "trainable_not_in_optimizer": init["trainable_not_in_optimizer"], "goal_pathway_in_optimizer": init["goal_pathway_in_optimizer"],
                            "trainable_dtypes": grads["trainable_dtypes"], "trainable_tensors": grads["trainable_tensors"], "tensors_without_gradient": grads["tensors_without_gradient"], "nonfinite_gradient_tensors": grads["nonfinite_gradient_tensors"],
                            "update_probe_rows": len(probe), "realised_over_intended_min_max": [min(ratios), max(ratios)], "optimizer_state_dtypes": sorted({k.split(":")[2] for r in probe for k in r["groups"]}),
                            "fraction_unchanged_last": {k: v["fraction_unchanged"] for k, v in probe[-1]["groups"].items()} if probe else None,
                            "state_action_goal_normalizer_identical_to_start": norm, "runtime": json.loads((run / "f032_runtime.json").read_text()) if (run / "f032_runtime.json").exists() else None,
                            "training_loss_logged": {"mean_first_5": float(np.mean([l[1] for l in losses[:5]])) if losses else None, "mean_last_10": float(np.mean([l[1] for l in losses[-10:]])) if losses else None,
                                                     "gradient_norm_mean_last_10": float(np.mean([l[2] for l in losses[-10:]])) if losses else None, "points": len(losses), "curve_every_500": [l for l in losses if l[0] % 500 == 0]}}
    (P.DOCS / "training.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({m: {k: v[k] for k in ("model_sha256", "tensors_loaded_bit_exact", "trainable_dtypes", "realised_over_intended_min_max", "state_action_goal_normalizer_identical_to_start", "runtime")} for m, v in out["models"].items()}, indent=1))


def base_probe(n_episodes=20):
    """Exploratory and offline (recorded drawer training frames, no simulator; run after the evaluations, not a gate).
    The three base-displacement state inputs (23:26) are exactly 0 in every F028 frame, so their F028 standard deviation
    is 0 and the normalizer divides them by its epsilon (1e-8). In the drawer the mobile base drifts by up to 0.65 mrad,
    which reaches the model as values of 1e2..1e4. How much does each model's command change when they are set to 0, or
    have their sign flipped, with images, goal, the other state inputs and the sampling noise held fixed?"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = LR / "train_new_treatment_0"
    ds = LeRobotDataset("v2/f032_train_new_treatment_0", root=root)
    eps = json.loads((root / "meta" / "f028_source.json").read_text())["episodes"]
    starts = np.cumsum([0] + [e["steps"] for e in eps])
    idx = [int(starts[e["episode_index"]] + t) for e in eps[::3][:n_episodes] for t in (2, e["steps"] // 3, 2 * e["steps"] // 3)]
    out = {"frames": len(idx), "dataset": str(root.relative_to(ROOT)) + " (drawer training frames)", "models": {}}
    for name, ck in P.CKPT.items():
        policy, pre, post = G.load(str(ROOT / ck))
        rows = []
        for j, i in enumerate(idx):
            obs = {k: v for k, v in ds[i].items() if k.startswith("observation.") or k == "task"}

            def run(scale):
                o, s = dict(obs), obs["observation.state"].clone()
                s[23:] = scale * s[23:]
                o["observation.state"] = s
                c = G.predict_chunk(policy, pre, post, o, seed=j)
                return c[:K.EXEC_CHUNK, :3].clip(-1, 1).mean(0), float(np.mean(c[:K.EXEC_CHUNK, 6] > 0))
            (a0, g0), (a1, g1), (a2, g2) = run(1.0), run(0.0), run(-1.0)
            rows.append({"cmd_norm": float(np.linalg.norm(a0)), "zeroed_change": float(np.linalg.norm(a1 - a0)), "flipped_change": float(np.linalg.norm(a2 - a0)),
                         "zeroed_cos": float(a1 @ a0 / (np.linalg.norm(a1) * np.linalg.norm(a0) + 1e-12)), "grip_zeroed": abs(g1 - g0) > 0.5, "grip_flipped": abs(g2 - g0) > 0.5,
                         "base_abs_max": float(obs["observation.state"][23:].abs().max())})
        q = lambda k, ps=(50, 90): [round(float(np.percentile([r[k] for r in rows], p)), 4) for p in ps]  # noqa: E731
        out["models"][name] = {"translation_command_norm_p50_p90": q("cmd_norm"), "change_when_base_dims_zeroed_p50_p90": q("zeroed_change"), "change_when_base_dims_sign_flipped_p50_p90": q("flipped_change"),
                               "cosine_with_original_when_zeroed_p50_p10": q("zeroed_cos", (50, 10)), "gripper_command_changed_zeroed": int(sum(r["grip_zeroed"] for r in rows)),
                               "gripper_command_changed_flipped": int(sum(r["grip_flipped"] for r in rows))}
        print(name, json.dumps(out["models"][name]), flush=True)
        del policy
    out["base_dims_abs_max_p50_p100"] = q("base_abs_max", (50, 100))
    (P.TRACES / "diag" / "base_dims_probe.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "export":
        export(a[2], int(a[3]), int(a[4]), "pilot" if len(a) > 5 else "train")
    elif a[1] == "merge":
        merge(a[2], "pilot" if len(a) > 3 else "train")
    elif a[1] == "train":
        train(a[2], a[3])
    elif a[1] == "smoke":
        train(a[2], a[3], "pilot", 30)
    elif a[1] == "valloss":
        valloss(a[2], a[3])
    elif a[1] == "report":
        report()
    elif a[1] == "baseprobe":
        base_probe()
    else:
        sys.exit(__doc__)
