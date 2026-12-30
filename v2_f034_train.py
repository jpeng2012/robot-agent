#!/usr/bin/env python3
"""F034 training side (training environment's Python: LeRobot). F032's treatment recipe with the corrected state
normalization (state-norm-floor-v2). The model, goal pathway, float32 correction and loader are F028's; the training
function is F032's with three differences: the dataset is read through a view whose state statistics carry the floor,
the output directory is F034's, and the normalized state that reaches the model is recorded (read-only).

  python v2_f034_train.py view                    traces/v2/f034/lerobot/treatment_train: F032's files (symlinks) + corrected statistics
  python v2_f034_train.py datacheck               docs/v2_f034/data_check.json: raw states preserved, synchronization, corrected inputs finite and well scaled
  python v2_f034_train.py train <s1000|s2000> [smoke]
  python v2_f034_train.py report                  docs/v2_f034/training.json
  python v2_f034_train.py serve <checkpoint>      corrected-contract policy server with a checkpoint/normalizer compatibility check

Nothing under traces/v2/f032, traces/v2/train/f03[12]_* or any earlier dataset is written."""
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
import v2_f033_norm as N  # noqa: E402
import v2_f034_retrain as P  # noqa: E402

SRC = ROOT / "traces/v2/f032/lerobot/treatment_train"
VIEW, REPO = P.TRACES / "lerobot" / "treatment_train", "v2/f034_treatment_train"
MARKER = "f034_normalization.json"
NORMALIZER = "policy_preprocessor_step_5_normalizer_processor.safetensors"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def f028_stats():
    return json.loads(N.F028_STATS.read_text())


def view():
    """F032's treatment training set, unchanged, with the corrected contract in its statistics: data and videos are
    symbolic links to F032's files, the metadata is copied, and only the state standard deviation is floored."""
    import shutil
    assert not VIEW.exists(), "the view exists: not overwritten"
    VIEW.mkdir(parents=True)
    for d in ("data", "videos"):
        os.symlink(SRC / d, VIEW / d)
    shutil.copytree(SRC / "meta", VIEW / "meta")
    st, ref = json.loads((SRC / "meta" / "stats.json").read_text()), f028_stats()
    assert all(st[k] == ref[k] for k in ("observation.state", "action", "observation.goal")), "F032's training statistics are not F028's"
    new = json.loads(json.dumps(st))
    new[N.STATE_KEY]["std"] = N.corrected_std(np.asarray(st[N.STATE_KEY]["std"], np.float64)).tolist()
    (VIEW / "meta" / "stats.json").write_text(json.dumps(new))
    changed = [k for k in st if st[k] != new[k]]
    rec = {"source": str(SRC.relative_to(ROOT)), "normalization": N.CORRECTED, "linked": ["data", "videos"], "statistics_changed": changed, "state_std_changed_dimensions": [i for i, (a, b) in enumerate(zip(st[N.STATE_KEY]["std"], new[N.STATE_KEY]["std"])) if a != b],
           "state_std_before": [st[N.STATE_KEY]["std"][i] for i in range(23, 26)], "state_std_after": [new[N.STATE_KEY]["std"][i] for i in range(23, 26)],
           "source_stats_sha256": sha(SRC / "meta" / "stats.json"), "f028_stats_sha256": sha(N.F028_STATS), "info_identical": (SRC / "meta" / "info.json").read_bytes() == (VIEW / "meta" / "info.json").read_bytes()}
    assert changed == [N.STATE_KEY] and rec["state_std_changed_dimensions"] == [23, 24, 25] and rec["info_identical"], rec
    (VIEW / "meta" / "f034_view.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


def datacheck():
    """The training data as F034 uses it: the stored (raw, un-normalized) states, goals and actions of every drawer
    demonstration equal the simulator recordings; frame counts and episode order match F032's manifest; corrected
    normalized inputs are finite, in range and well scaled; statistics come from F028's training set only."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import v2_f032_stage3 as P32
    ds = LeRobotDataset(REPO, root=VIEW)
    hf = ds.hf_dataset.with_format("numpy")
    X = {k: np.asarray(hf[k]) for k in ("observation.state", "observation.goal", "action")}
    ep_idx = np.asarray(hf["episode_index"]).reshape(-1)
    eps = json.loads((VIEW / "meta" / "f032_episodes.json").read_text())
    man = json.loads((P32.DOCS / "manifests.json").read_text())
    drawer = [e for e in eps if e.get("origin") == "f032_treatment"]
    starts = np.concatenate([[0], np.cumsum([e["steps"] for e in eps])])
    raw_ok, stored, n_frames, worst = True, 0, 0, 0.0
    for e in drawer:
        z = np.load(P32.TRACES / "demos" / f"seed_{e['seed']}.npz")
        meta = json.loads((P32.TRACES / "demos" / f"seed_{e['seed']}.json").read_text())
        a, b = int(starts[e["episode_index"]]), int(starts[e["episode_index"] + 1])
        same = all(np.array_equal(X[k][a:b], z[r].astype(np.float32)) for k, r in (("observation.state", "state"), ("observation.goal", "goal"), ("action", "action")))
        raw_ok &= bool(same and (ep_idx[a:b] == e["episode_index"]).all() and len(z["action"]) == e["steps"])
        stored += bool(meta["stored"])
        n_frames += b - a
        worst = max(worst, float(np.abs(z["state"][:, 23:26]).max()))
    st = json.loads((VIEW / "meta" / "stats.json").read_text())[N.STATE_KEY]
    mean, std = np.asarray(st["mean"], np.float32), np.asarray(st["std"], np.float32)
    f28 = f028_stats()[N.STATE_KEY]
    zc = N.normalize(X["observation.state"], mean, np.asarray(f28["std"], np.float32), N.CORRECTED)      # validates range and finiteness of every frame
    zv = (X["observation.state"] - mean) / (std + N.EPS)                                                    # what the view's statistics give LeRobot's normalizer
    zl = N.normalize(X["observation.state"], mean, np.asarray(f28["std"], np.float32), N.LEGACY)
    d0, d1 = int(starts[drawer[0]["episode_index"]]), int(starts[drawer[-1]["episode_index"] + 1])
    rec = {"dataset": str(VIEW.relative_to(ROOT)), "normalization": N.CORRECTED, "episodes": len(eps), "frames": int(len(ep_idx)), "drawer_episodes": len(drawer), "drawer_frames": n_frames, "replay_episodes": len(eps) - len(drawer),
           "matches_f032_manifest": bool(len(drawer) == man["training_drawer"]["accepted"] and n_frames == man["training_drawer"]["frames"] and len(eps) - len(drawer) == man["replay"]["episodes"]
                                         and [e["seed"] for e in drawer] == man["training_drawer"]["accepted_ids"]),
           "raw_state_goal_action_equal_simulator_recordings": raw_ok, "expert_demonstrations_all_accepted": stored == len(drawer), "episode_order_and_lengths": bool(all(int((ep_idx == e["episode_index"]).sum()) == e["steps"] for e in eps)),
           "f032_merge_checks_ok": json.loads((SRC / "meta" / "f032_merge.json").read_text())["ok"], "max_abs_raw_base_displacement_drawer": worst,
           "view_statistics_equal_corrected_contract": bool(np.array_equal(zv, zc)), "normalized_state_finite": bool(np.isfinite(zc).all()),
           "max_abs_normalized_per_feature_corrected": np.abs(zc).max(0).round(4).tolist(), "max_abs_normalized_base_corrected": np.abs(zc[:, 23:26]).max(0).tolist(), "max_abs_normalized_base_legacy": np.abs(zl[:, 23:26]).max(0).tolist(),
           "features_0_to_22_identical_to_legacy": bool(np.array_equal(zc[:, :23], zl[:, :23])), "replay_frames_identical_to_legacy": bool(np.array_equal(np.delete(zc, np.s_[d0:d1], 0), np.delete(zl, np.s_[d0:d1], 0))),
           "statistics_source": "F028 training set (traces/v2/f028/lerobot/train300) + contract floors; no evaluation scene contributes", "goal_and_action_statistics_identical_to_f028": all(json.loads((VIEW / "meta" / "stats.json").read_text())[k] == f028_stats()[k] for k in ("action", "observation.goal"))}
    rec["ok"] = bool(all(v for k, v in rec.items() if isinstance(v, bool)) and max(rec["max_abs_normalized_base_corrected"]) < 1.0)
    P.DOCS.mkdir(parents=True, exist_ok=True)
    (P.DOCS / "data_check.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    assert rec["ok"]


def train(start, smoke=False):
    """v2_f032_train.train for the treatment arm (same initialisation, recipe, seed, sampling and probes), reading the
    corrected-statistics view. The optimizer is a new AdamW state, as in F032."""
    import lerobot.scripts.lerobot_train as LT
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from safetensors import safe_open
    from safetensors.torch import load_model
    import v2_f016_fp32 as F16
    import v2_f028_goal as G
    assert start in P.START
    ckpt, T = ROOT / P.START[start], dict(P.TRAINING)
    if smoke:
        T.update({"steps": 30, "save_freq": 30})
    out_dir = ROOT / "traces/v2/train" / (f"f034_smoke_treatment_{start}" if smoke else f"f034_treatment_{start}")
    assert not out_dir.exists(), "the output directory exists: not overwritten"
    original = LT.make_optimizer_and_scheduler
    seen = {"calls": 0, "max_abs": np.zeros(N.STATE_DIM), "finite": True}

    def patched(cfg, policy):
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stats = LeRobotDatasetMetadata(cfg.dataset.repo_id, root=cfg.dataset.root).stats
        assert np.array_equal(np.asarray(stats[N.STATE_KEY]["std"], np.float32), N.corrected_std(np.asarray(f028_stats()[N.STATE_KEY]["std"], np.float32))), "the training statistics are not the corrected contract"
        st = stats[G.GOAL_KEY]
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
                       "optimizer": {"class": type(opt).__name__, "lr": [g["lr"] for g in opt.param_groups], "betas": [list(g["betas"]) for g in opt.param_groups], "weight_decay": [g["weight_decay"] for g in opt.param_groups],
                                     "scheduler": type(sched).__name__ if sched is not None else None},
                       "goal_normalization_matches_dataset_statistics": bool(np.allclose(policy.model.goal_pathway.mean.cpu().numpy(), np.asarray(st["mean"]), atol=1e-6))})
        (out / "f028_goal.json").write_text(json.dumps({"mode": "expert"}))       # read by F028's loader
        (out / MARKER).write_text(json.dumps({"normalization": N.CORRECTED, "state_std_floor": N.floors().tolist(), "statistics": "F028 training set"}))
        (out / "f032_init.json").write_text(json.dumps(report, indent=1))
        F16.install_update_probe(opt, policy, out / "f032_update_probe.jsonl")
        first = {"done": False}

        def grad_hook(o, args, kwargs):
            if not first["done"]:
                first["done"] = True
                (out / "f032_first_step_gradients.json").write_text(json.dumps(G.gradient_report(policy), indent=1))
        opt.register_step_pre_hook(grad_hook)
        forward = policy.forward

        def watched(batch, *a, **k):                                    # read-only: the normalized state exactly as the model receives it
            z = batch[N.STATE_KEY].detach()
            seen["calls"] += 1
            seen["finite"] &= bool(torch.isfinite(z).all())
            seen["max_abs"] = np.maximum(seen["max_abs"], z.abs().reshape(-1, N.STATE_DIM).max(0).values.float().cpu().numpy())
            return forward(batch, *a, **k)
        policy.forward = watched
        print("F034:", json.dumps({"start": start, "loaded": n, "cast": report["cast_tensors"]}), flush=True)
        return opt, sched

    LT.make_optimizer_and_scheduler = patched
    sys.argv = ["lerobot-train", "--policy.path=lerobot/smolvla_base", "--policy.push_to_hub=false", f"--dataset.repo_id={REPO}", f"--dataset.root={VIEW}",
                f"--steps={T['steps']}", f"--batch_size={T['batch_size']}", f"--save_freq={T['save_freq']}", f"--log_freq={min(100, T['steps'] // 2)}", "--num_workers=6", f"--seed={int(start[1:])}",
                f"--policy.optimizer_lr={T['optimizer_lr']}", f"--policy.scheduler_warmup_steps={T['scheduler_warmup_steps']}", f"--policy.scheduler_decay_steps={T['scheduler_decay_steps']}", f"--output_dir={out_dir}"]
    t0 = time.time()
    LT.main()
    (out_dir / "f034_training_inputs.json").write_text(json.dumps({"forward_calls": seen["calls"], "normalized_state_finite": seen["finite"], "max_abs_normalized_state_per_feature": seen["max_abs"].round(4).tolist(),
                                                                   "max_abs_normalized_base": seen["max_abs"][23:26].tolist()}, indent=1))
    (out_dir / "f032_runtime.json").write_text(json.dumps({"wall_s": time.time() - t0, "steps": T["steps"]}))


def declared(ckpt):
    """(training contract declared for a checkpoint, contract its stored state statistics correspond to)."""
    from safetensors.torch import load_file
    ckpt = Path(ckpt)
    f = ckpt.parents[2] / MARKER
    said = json.loads(f.read_text())["normalization"] if f.exists() else N.LEGACY
    t = load_file(str(ckpt / NORMALIZER))
    std = next(v for k, v in t.items() if k.startswith(N.STATE_KEY) and k.endswith("std")).numpy().astype(np.float32)
    ref = np.asarray(f028_stats()[N.STATE_KEY]["std"], np.float32)
    stored = N.LEGACY if np.array_equal(std, ref) else N.CORRECTED if np.array_equal(std, N.corrected_std(ref)) else "unknown"
    return said, stored


def serve(ckpt):
    """v2_f033_norm.serve (corrected contract, every request validated and verified) after a compatibility check: the
    checkpoint's stored state statistics must be those of its declared training contract. Non-finite actions raise."""
    import v2_f028_goal as G
    said, stored = declared(ckpt)
    if said != stored:
        raise RuntimeError(f"incompatible checkpoint/normalizer: declared {said}, stored statistics are {stored}: {ckpt}")
    predict0 = G.predict_chunk

    def predict(policy, pre, post, obs, seed=0):
        c = predict0(policy, pre, post, obs, seed=seed)
        if not np.isfinite(c).all():
            raise RuntimeError("non-finite action output")
        return c
    G.predict_chunk = predict
    N.serve(ckpt)


def report():
    from safetensors.torch import load_file
    out = {"feature": "V2-F034", "recipe": P.TRAINING, "normalization": N.CORRECTED, "data_check": json.loads((P.DOCS / "data_check.json").read_text()), "view": json.loads((VIEW / "meta" / "f034_view.json").read_text()), "models": {}}
    f32 = json.loads((ROOT / "docs/v2_f032/training.json").read_text())
    for name, p in list(P.MODELS.items()) + [(f"smoke_{s}", f"traces/v2/train/f034_smoke_treatment_{s}/checkpoints/last/pretrained_model") for s in P.SEEDS]:
        if not (ROOT / p / "model.safetensors").exists():
            continue
        run, start = (ROOT / p).parents[2], name.split("_")[1]
        init, grads = json.loads((run / "f032_init.json").read_text()), json.loads((run / "f032_first_step_gradients.json").read_text())
        probe = [json.loads(l) for l in (run / "f032_update_probe.jsonl").read_text().splitlines()]
        ratios = [g["realised_over_intended"] for r in probe for g in r["groups"].values()]
        a, b = load_file(str(ROOT / p / NORMALIZER)), load_file(str(ROOT / P.START[start] / NORMALIZER))
        same = {k: bool((a[k] == b[k]).all()) for k in a}
        std = next(v for k, v in a.items() if k.startswith(N.STATE_KEY) and k.endswith("std")).numpy()
        post = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
        pa, pb = load_file(str(ROOT / p / post)), load_file(str(ROOT / P.START[start] / post))
        t32 = ROOT / P.CKPT[f"treatment_{start}"]                         # F032's legacy-trained treatment: same dataset statistics except the floored state std
        vs32 = sorted({k for fn in (NORMALIZER, post) for k, v in load_file(str(ROOT / p / fn)).items() if not bool((v == load_file(str(t32 / fn))[k]).all())})
        log = run.parent / (run.name + ".log")
        losses = [(100 * (i + 1), float(x), float(y)) for i, (x, y) in enumerate(re.findall(r"step:\S+ .*? loss:(\S+) grdn:(\S+)", log.read_text()))] if log.exists() else []
        ref = f32["models"].get(f"treatment_{start}", {})
        out["models"][name] = {"checkpoint": p, "model_sha256": sha(ROOT / p / "model.safetensors"), "normalization_declared_and_stored": list(declared(ROOT / p)), "initialized_from": init["initialized_from"], "init_model_sha256": init["init_model_sha256"],
                               "tensors_loaded_bit_exact": init["tensors_loaded_bit_exact"], "missing_keys": init["missing_keys"], "trainable_not_in_optimizer": init["trainable_not_in_optimizer"], "goal_pathway_in_optimizer": init["goal_pathway_in_optimizer"],
                               "optimizer": init.get("optimizer"), "optimizer_state": init["optimizer_state"], "trainable_dtypes": grads["trainable_dtypes"], "trainable_tensors": grads["trainable_tensors"], "tensors_without_gradient": grads["tensors_without_gradient"],
                               "nonfinite_gradient_tensors": grads["nonfinite_gradient_tensors"], "update_probe_rows": len(probe), "realised_over_intended_min_max": [min(ratios), max(ratios)],
                               "saved_normalizer": {"state_std_equals_corrected_contract": bool(np.array_equal(std.astype(np.float32), N.corrected_std(np.asarray(f028_stats()[N.STATE_KEY]["std"], np.float32)))), "state_std_base": std[23:26].tolist(),
                                                    "tensors_differing_from_start_checkpoint": sorted(k for k, v in same.items() if not v), "action_unnormalizer_identical_to_start": all(bool((pa[k] == pb[k]).all()) for k in pa if k.startswith("action")),
                                                    "tensors_differing_from_f032_treatment": vs32},
                               "normalized_state_in_training": json.loads((run / "f034_training_inputs.json").read_text()), "runtime": json.loads((run / "f032_runtime.json").read_text()),
                               "matches_f032_treatment_run": {"tensors_loaded_bit_exact": init["tensors_loaded_bit_exact"] == ref.get("tensors_loaded_bit_exact"), "init_model_sha256": init["init_model_sha256"] == ref.get("init_model_sha256"),
                                                              "trainable_tensors": grads["trainable_tensors"] == ref.get("trainable_tensors"), "trainable_dtypes": grads["trainable_dtypes"] == ref.get("trainable_dtypes"), "update_probe_rows": len(probe) == ref.get("update_probe_rows")},
                               "training_loss_logged": {"mean_first_5": float(np.mean([l[1] for l in losses[:5]])) if losses else None, "mean_last_10": float(np.mean([l[1] for l in losses[-10:]])) if losses else None, "points": len(losses),
                                                        "curve_every_500": [l for l in losses if l[0] % 500 == 0], "f032_legacy_treatment_first_5_last_10": [ref.get("training_loss_logged", {}).get(k) for k in ("mean_first_5", "mean_last_10")]}}
    (P.DOCS / "training.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({m: {k: v[k] for k in ("model_sha256", "normalization_declared_and_stored", "tensors_loaded_bit_exact", "realised_over_intended_min_max", "saved_normalizer", "normalized_state_in_training", "matches_f032_treatment_run", "runtime")} for m, v in out["models"].items()}, indent=1))


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "view":
        view()
    elif cmd == "datacheck":
        datacheck()
    elif cmd == "train":
        train(a[0], smoke=len(a) > 1 and a[1] == "smoke")
    elif cmd == "serve":
        serve(a[0])
    elif cmd == "report":
        report()
    else:
        sys.exit(__doc__)
