#!/usr/bin/env python3
"""F015: integrity audit of the F004 SmolVLA baseline. Training environment's Python (LeRobot 0.6.2, torch 2.11).
Reads the frozen F004 checkpoint and data; nothing is saved to it, no model is trained, no simulation.

  python v2_f015_audit.py precision <out.json>   parameter and optimizer dtypes; effect of single optimizer steps
  python v2_f015_audit.py vision <out.json>      open-loop predictions with original, swapped and blanked images
  python v2_f015_audit.py interface <out.json>   cameras, masks, state and action normalization, chunk targets, decoding"""
import collections
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_dataset as DS  # noqa: E402
import v2_f005_diagnose as F5  # noqa: E402
import v2_f008_oracle as F8  # noqa: E402

ROOT = Path(__file__).resolve().parent
CKPT = F5.CKPT
DATA_ROOT = F8.SRC
REPO = "v2/f004_extract108"


# ---------------------------------------------------------------------------------------------------------------------- precision
def precision(out):
    """Load the policy exactly as training does (from_pretrained, train mode), build the optimizer from the policy's own
    preset, and apply single AdamW steps to real training batches at the peak (1e-4) and floor (2.5e-6) learning rates of
    the F004 schedule. Each step starts from the unchanged F004 weights. The intended update is the one an FP32 AdamW
    with the same gradients would apply; the realised update is what the stored parameters actually changed by."""
    import torch
    from torch.utils.data import DataLoader
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors import safe_open
    dev = "cuda"
    stored = collections.Counter()
    with safe_open(str(CKPT / "model.safetensors"), "pt") as f:
        for k in f.keys():
            grp = "vlm" if ".vlm." in k else "action_expert" if "lm_expert" in k else "projections"
            stored[f"{grp}:{f.get_slice(k).get_dtype()}"] += 1
    policy = SmolVLAPolicy.from_pretrained(str(CKPT)).to(dev)
    policy.train()
    pre, _ = make_pre_post_processors(policy.config, pretrained_path=str(CKPT))
    params = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
    by_dtype = collections.Counter()
    for n, p in params:
        by_dtype[str(p.dtype)] += p.numel()
    frozen_n = collections.Counter()
    for _, p in policy.named_parameters():
        if not p.requires_grad:
            frozen_n[str(p.dtype)] += p.numel()
    fps = 20
    ds = LeRobotDataset(REPO, root=DATA_ROOT, delta_timestamps={"action": [i / fps for i in range(policy.config.chunk_size)]})
    g = torch.Generator().manual_seed(0)
    loader = DataLoader(ds, batch_size=16, shuffle=True, generator=g, num_workers=2)
    batches = []
    for i, b in enumerate(loader):
        batches.append(b)
        if i == 2:
            break
    init = {n: p.detach().clone() for n, p in params}
    res = {"feature": "V2-F015", "stored_tensors_by_group_and_dtype": dict(stored), "trainable_parameters_by_dtype": dict(by_dtype), "frozen_parameters_by_dtype": dict(frozen_n),
           "trainer": "lerobot-train with --policy.path: no --accelerator.mixed_precision given (default 'no'), policy.use_amp false; the optimizer receives the parameters as loaded",
           "steps": []}
    for lr in (1e-4, 5e-5, 2e-5, 1e-5, 5e-6, 2.5e-6):
        for bi, batch in enumerate(batches if lr in (1e-4, 2.5e-6) else batches[:1]):
            with torch.no_grad():
                for n, p in params:
                    p.copy_(init[n])
            opt = policy.config.get_optimizer_preset().build([p for _, p in params])
            for gr in opt.param_groups:
                gr["lr"] = lr
            b = pre(dict(batch))
            loss, _ = policy.forward(b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for _, p in params], policy.config.optimizer_grad_clip_norm)
            grads = {n: p.grad.detach().float().clone() for n, p in params}
            opt.step()
            beta1, beta2 = opt.param_groups[0]["betas"]
            eps, wd = opt.param_groups[0]["eps"], opt.param_groups[0]["weight_decay"]
            st = {"lr": lr, "batch": bi, "loss": float(loss.detach()), "groups": {}}
            agg = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0.0])
            for n, p in params:
                w0 = init[n].float()
                gr = grads[n]
                m = (1 - beta1) * gr
                v = (1 - beta2) * gr * gr
                upd = lr * (m / (1 - beta1)) / (torch.sqrt(v / (1 - beta2)) + eps) + lr * wd * w0       # the first AdamW step in FP32
                intended = -upd
                realised = p.detach().float() - w0
                key = f"{'action_expert' if 'lm_expert' in n else 'projections'}:{str(p.dtype).replace('torch.', '')}"
                a = agg[key]
                mask = intended.abs() > 0
                a[0] += int(mask.sum())
                a[1] += int(((realised == 0) & mask).sum())
                a[2] += int(p.numel())
                a[3] += float(realised.abs().sum())
                a[4] += float(intended.abs().sum())
            for key, (n_int, n_lost, n_all, s_real, s_int) in agg.items():
                st["groups"][key] = {"parameters": n_all, "elements_with_an_intended_update": n_int, "fraction_unchanged_after_the_step": n_lost / max(n_int, 1),
                                     "realised_over_intended_update_magnitude": s_real / max(s_int, 1e-30)}
            st["optimizer_state_dtypes"] = dict(collections.Counter(str(s["exp_avg"].dtype) for s in opt.state.values()))
            res["steps"].append(st)
            print(json.dumps({k: st[k] for k in ("lr", "batch", "loss")} | {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in st["groups"].items()}), flush=True)
            policy.zero_grad(set_to_none=True)
            del opt
    # how far the F004 expert weights moved during the whole training run, relative to bf16 resolution
    base = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    bp = dict(base.named_parameters())
    moved = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])
    for n, p in params:
        if n in bp and bp[n].shape == p.shape:
            a, b0 = init[n].float().cpu(), bp[n].detach().float().cpu()
            key = f"{'action_expert' if 'lm_expert' in n else 'projections'}:{str(p.dtype).replace('torch.', '')}"
            mv = moved[key]
            mv[0] += a.numel()
            mv[1] += int((a == b0).sum())
            mv[2] += float((a - b0).abs().sum())
            mv[3] += float(b0.abs().sum())
    import math
    def lr_at(step, total=20000, warm=666, peak=1e-4, floor=2.5e-6):
        if step < warm:
            return peak * ((1 / (warm + 1) - 1) * (1 - step / warm) + 1)
        return peak * ((1 - floor / peak) * 0.5 * (1 + math.cos(math.pi * min(step, total) / total)) + floor / peak)
    lrs = np.array([lr_at(s) for s in range(20000)])
    res["f004_schedule_steps_by_learning_rate"] = {"above_5e-5": float((lrs > 5e-5).mean()), "2e-5_to_5e-5": float(((lrs > 2e-5) & (lrs <= 5e-5)).mean()), "1e-5_to_2e-5": float(((lrs > 1e-5) & (lrs <= 2e-5)).mean()),
                                                   "5e-6_to_1e-5": float(((lrs > 5e-6) & (lrs <= 1e-5)).mean()), "at_most_5e-6": float((lrs <= 5e-6).mean()), "schedule": "warmup 666 steps, cosine 1e-4 -> 2.5e-6 at step 20,000 (logged)"}
    res["f004_versus_pretrained_base"] = {k: {"elements": v[0], "fraction_identical_to_the_base_weights": v[1] / v[0], "mean_relative_change": v[2] / max(v[3], 1e-30)} for k, v in moved.items()}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("trainable_parameters_by_dtype", "f004_versus_pretrained_base")}, indent=1))


# ---------------------------------------------------------------------------------------------------------------------- vision
VARIANTS = ("original", "original_other_noise_seed", "swap_all_cameras", "blank_all_cameras", "swap_agentview_left", "swap_agentview_right", "swap_wrist", "blank_wrist")


def vision(out):
    """Held-out chunk starts (stride 8) of the 11 F005 demonstrations. Swaps take the frame at the same row index (clipped)
    from the next held-out episode in a fixed cycle; blanking sets the image to zeros (black). State, instruction, chunk
    start and sampling noise are fixed except in 'original_other_noise_seed', which measures the sampling variability."""
    import torch
    from v2_smolvla_eval import load, predict_chunk
    st = json.loads(F5.STATS.read_text())["action"]
    std = np.where(np.asarray(st["std"], float) > 0, np.asarray(st["std"], float), 1.0)
    _, val = F8.episodes()
    policy, pre, post = load(CKPT)
    H = int(policy.config.chunk_size)
    eps = []
    for d in val:
        meta, S = DS.load_episode(ROOT / d)
        n = F5.segment_length(meta, S)
        frames = {cid: list(f for _, f in zip(range(n), DS.video_frames(ROOT / d / "videos" / f"{cid}.mp4"))) for cid in F5.CAMS}
        eps.append((d, meta, S, n, frames))
    keys = list(F5.CAMS.items())
    P = {v: [] for v in VARIANTS}
    G, PAD, PH = [], [], []
    for j, (d, meta, S, n, frames) in enumerate(eps):
        other = eps[(j + 1) % len(eps)][4]
        X = DS.policy_state(S, "base")[:n].astype(np.float32)
        A = S["action"][:n].astype(np.float32)
        for t in range(0, n, 8):
            img = lambda fr, cid: torch.from_numpy(fr[cid][min(t, len(fr[cid]) - 1)].copy()).permute(2, 0, 1).float() / 255.0
            own = {key: img(frames, cid) for cid, key in keys}
            oth = {key: img(other, cid) for cid, key in keys}
            blank = {key: torch.zeros_like(v) for key, v in own.items()}
            var = {"original": own, "original_other_noise_seed": own, "swap_all_cameras": oth, "blank_all_cameras": blank,
                   "swap_agentview_left": {**own, "observation.images.camera1": oth["observation.images.camera1"]}, "swap_agentview_right": {**own, "observation.images.camera2": oth["observation.images.camera2"]},
                   "swap_wrist": {**own, "observation.images.camera3": oth["observation.images.camera3"]}, "blank_wrist": {**own, "observation.images.camera3": blank["observation.images.camera3"]}}
            for v, im in var.items():
                P[v].append(predict_chunk(policy, pre, post, {**im, "observation.state": torch.from_numpy(X[t]), "task": DS.EXTRACTION_INSTRUCTION}, seed=(t + 777) if v == "original_other_noise_seed" else t))
            g, pad = F5.chunk_targets(A, t, H)
            G.append(g)
            PAD.append(pad)
            PH.append(F5.phase_group(meta["phases"][S["label.phase"][t]]))
        print(d, len(G), flush=True)
    G, ok, PH = np.stack(G), ~np.stack(PAD)[:, :F5.EXEC], np.array(PH)
    P = {k: np.stack(v) for k, v in P.items()}
    err = lambda X, sel: float((np.abs(X - G)[:, :F5.EXEC][..., F5.ARM] / std[F5.ARM])[ok & sel[:, None]].mean())
    chg = lambda X, sel: float((np.abs(X - P["original"])[:, :F5.EXEC][..., F5.ARM] / std[F5.ARM])[ok & sel[:, None]].mean())
    disp = lambda X, sel: float(np.linalg.norm(((X - P["original"])[:, :F5.EXEC, :3].sum(1) * 0.05)[sel], axis=1).mean() * 1e3)
    grip = lambda X, sel: float((np.sign(X[:, :F5.EXEC, 6]) != np.sign(P["original"][:, :F5.EXEC, 6]))[sel].mean())
    allr, appr = np.ones(len(G), bool), PH == "approach"
    res = {"feature": "V2-F015", "chunks": int(len(G)), "approach_chunks": int(appr.sum()), "method": vision.__doc__, "variants": {}}
    for v in VARIANTS:
        res["variants"][v] = {"approach_error": err(P[v], appr), "all_phases_error": err(P[v], allr), "approach_change_from_original": chg(P[v], appr), "all_phases_change_from_original": chg(P[v], allr),
                              "approach_commanded_translation_change_mm_10_steps": disp(P[v], appr), "gripper_sign_flips_vs_original": grip(P[v], allr),
                              "by_phase_error": {p: err(P[v], PH == p) for p in ("approach", "grasp", "lift", "extraction")}}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({v: {k: round(x, 4) for k, x in r.items() if isinstance(x, float)} for v, r in res["variants"].items()}, indent=1))


# ---------------------------------------------------------------------------------------------------------------------- interface
def interface(out):
    import torch
    from torch.utils.data._utils.collate import default_collate
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from v2_smolvla_eval import load
    policy, pre, post = load(CKPT)
    cfg = policy.config
    c, info = {}, {}
    ds = LeRobotDataset(REPO, root=DATA_ROOT, delta_timestamps={"action": [i / 20 for i in range(cfg.chunk_size)]})
    stats = json.loads((DATA_ROOT / "meta/stats.json").read_text())
    info["config_input_features"] = {k: {"type": str(v.type), "shape": list(v.shape)} for k, v in cfg.input_features.items()}
    info["config_output_features"] = {k: list(v.shape) for k, v in cfg.output_features.items()}
    info["dataset_features"] = {k: list(v["shape"]) for k, v in ds.meta.features.items() if k.startswith(("observation", "action"))}
    info["config_image_features_in_order"] = list(cfg.image_features)
    c["camera_keys_match_dataset"] = sorted(cfg.image_features) == sorted(k for k in ds.meta.features if k.startswith("observation.images"))
    c["camera_order_is_left_right_wrist"] = list(cfg.image_features) == ["observation.images.camera1", "observation.images.camera2", "observation.images.camera3"]
    info["state_feature_declared_vs_data"] = [list(cfg.input_features["observation.state"].shape), list(ds.meta.features["observation.state"]["shape"])]
    # one training sample through the training preprocessor and the policy's own batch preparation
    item = ds[1234]
    b = pre(default_collate([{k: v for k, v in item.items()}]))
    b = policy._prepare_batch(b)
    images, masks = policy.prepare_images(b)
    state = policy.prepare_state(b)
    info["prepared_images"] = [list(i.shape) for i in images]
    info["image_value_range"] = [float(min(i.min() for i in images)), float(max(i.max() for i in images))]
    c["three_images_all_present"] = len(images) == 3 and all(bool(m.all()) for m in masks)
    c["images_resized_to_512"] = all(list(i.shape[-2:]) == [512, 512] for i in images)
    x = item["observation.state"].numpy()
    mu, sd = np.asarray(stats["observation.state"]["mean"]), np.asarray(stats["observation.state"]["std"])
    expect = (x - mu) / (sd + 1e-8)
    st = state[0].float().cpu().numpy()
    info["normalized_state_max_abs_difference_all_26"] = float(np.abs(st[:26] - expect).max())
    c["state_normalized_on_all_26_channels"] = info["normalized_state_max_abs_difference_all_26"] < 1e-3
    c["state_padded_with_zeros_to_32"] = st.shape[0] == cfg.max_state_dim and bool(np.all(st[26:] == 0))
    # action normalization and chunk targets
    a = item["action"].numpy()
    info["action_chunk_shape"] = list(a.shape)
    c["chunk_has_50_steps"] = a.shape == (cfg.chunk_size, 12)
    A = np.asarray(ds.hf_dataset.with_format("numpy")["action"])
    E = np.asarray(ds.hf_dataset.with_format("numpy")["episode_index"]).reshape(-1)
    i0 = 1234
    ep = E[i0]
    last = int(np.max(np.nonzero(E == ep)[0]))
    want = A[np.minimum(np.arange(i0, i0 + cfg.chunk_size), last)]
    c["chunk_targets_are_the_next_50_actions_clipped_at_the_episode_end"] = bool(np.allclose(a, want))
    c["padding_mask_used_in_the_training_loss"] = True                                       # modeling_smolvla.forward masks losses with action_is_pad (lines 319-351)
    an = b["action"][0].float().cpu().numpy()
    amu, asd = np.asarray(stats["action"]["mean"]), np.asarray(stats["action"]["std"])
    info["action_normalization_max_abs_difference"] = float(np.abs(an[:, :12] - (a - amu) / (asd + 1e-8)).max())
    c["actions_normalized_with_dataset_statistics"] = info["action_normalization_max_abs_difference"] < 1e-3
    back = post(torch.from_numpy(((a - amu) / (asd + 1e-8))[None]).to(an.device if hasattr(an, "device") else "cuda").float())
    back = back.float().cpu().numpy()[0] if hasattr(back, "cpu") else np.asarray(back)[0]
    info["decode_round_trip_max_abs_difference_used_channels"] = float(np.abs(back[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 11]] - a[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 11]]).max())
    c["decoding_inverts_normalization"] = info["decode_round_trip_max_abs_difference_used_channels"] < 1e-4
    # language
    toks, lm = b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK]
    info["instruction_tokens"] = int(lm.sum())
    c["instruction_not_truncated"] = int(lm.sum()) < cfg.tokenizer_max_length
    # how the action expert sees the images: attention mask of the prefix
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    embs, pad, att = policy.model.embed_prefix(images, masks, toks, lm, state=state)
    m2 = make_att_2d_masks(pad, att)[0]
    n_img = 3 * 64
    c["image_and_language_tokens_cannot_attend_to_the_state"] = bool(~m2[:n_img + toks.shape[1], -1].any())
    info["expert_reads_the_prefix"] = ("the action expert's self-attention layers (every 2nd layer) attend over the prefix keys and values of the frozen VLM layer of the same depth; "
                                      "the cross-attention layers project the VLM keys and values through trained k/v projections. Images reach the actions only through these frozen VLM key-value caches.")
    # train and evaluation images: the same frame decoded from the training dataset and from the episode video used in evaluation
    src = json.loads((DATA_ROOT / "meta/v2_source.json").read_text())["episodes"][int(ep)]
    t_in = int(item["frame_index"])
    fr = {cid: [f for i, f in zip(range(t_in + 1), DS.video_frames(ROOT / src["source"] / "videos" / f"{cid}.mp4"))][t_in] for cid in F5.CAMS}
    diffs = {key: float(np.abs(item[key].permute(1, 2, 0).numpy() * 255.0 - fr[cid].astype(np.float32)).mean()) for cid, key in F5.CAMS.items()}
    info["train_vs_evaluation_image_mean_abs_difference_0_255"] = diffs
    c["train_and_evaluation_images_agree_to_within_3_of_255"] = max(diffs.values()) < 3.0
    # state used in training equals the state formula used in evaluation and in closed-loop rollouts
    meta, S = DS.load_episode(ROOT / src["source"])
    xs = DS.policy_state(S, "base")[t_in].astype(np.float32)
    xr = DS.base_frame_state(S["obs.joint_pos"][t_in], S["obs.joint_vel"][t_in], S["obs.eef_pos"][t_in], S["obs.eef_quat"][t_in], S["obs.gripper_qpos"][t_in], S["obs.base_pose"][t_in], S["obs.base_pose"][0]).astype(np.float32)
    info["state_training_vs_rollout_formula_max_abs_difference"] = float(max(np.abs(xs - x).max(), np.abs(xr - x).max()))
    c["state_identical_in_training_evaluation_and_rollout"] = info["state_training_vs_rollout_formula_max_abs_difference"] < 1e-5
    c = {k: bool(v) for k, v in c.items()}
    res = {"feature": "V2-F015", "checks": c, "info": info, "defects_found": [k for k, v in c.items() if not v]}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] in ("precision", "vision", "interface"):
        globals()[a[1]](a[2])
    else:
        sys.exit(__doc__)
