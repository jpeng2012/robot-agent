#!/usr/bin/env python3
"""Open-loop evaluation of a fine-tuned SmolVLA checkpoint on an exported V2 dataset (training environment's Python).
  python v2_smolvla_eval.py <checkpoint/pretrained_model> <dataset_root> <repo_id> <out.json> [stride=4]
For every stride-th step the policy predicts an action chunk from the recorded observation; the prediction (after the
checkpoint's own unnormalization) is compared with the recorded actions, with simple baselines, and at shifted lags.
This measures fit to the training episode only; it says nothing about closed-loop behaviour or generalization."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_dataset as DS  # noqa: E402

CONT, DISC, UNUSED, ARM = DS.ACTION_CONTINUOUS, DS.ACTION_DISCRETE, DS.ACTION_UNUSED, [0, 1, 2, 3, 4, 5]


def load(ckpt, device="cuda"):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    policy = SmolVLAPolicy.from_pretrained(str(ckpt)).to(device)
    policy.eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(ckpt))
    return policy, pre, post


def predict_chunk(policy, pre, post, obs, seed=0):
    """obs: one un-batched sample (images CHW float in [0,1], observation.state, task). Returns (chunk, 12) in environment units."""
    batch = default_collate([obs])
    batch = pre(batch)
    policy.reset()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        chunk = policy.predict_action_chunk(batch)
        chunk = post(chunk)
    return chunk[0].float().cpu().numpy()


def main():
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ckpt, root, repo, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    stride = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    policy, pre, post = load(ckpt)
    H = policy.config.chunk_size
    ds0 = LeRobotDataset(repo, root=root)
    fps = ds0.meta.fps
    ds = LeRobotDataset(repo, root=root, delta_timestamps={"action": [i / fps for i in range(H)]})
    A = np.asarray(ds0.hf_dataset.with_format("numpy")["action"], np.float32)
    EI = np.asarray(ds0.hf_dataset.with_format("numpy")["episode_index"]).reshape(-1)
    assert (EI == 0).all(), "single-episode evaluation"
    T, std = len(A), A.std(0)
    idx = list(range(0, T, stride))
    P, G, PAD, dt = [], [], [], []
    for n, t in enumerate(idx):
        it = ds[t]
        obs = {k: v for k, v in it.items() if k.startswith("observation.") or k == "task"}
        t0 = time.perf_counter()
        P.append(predict_chunk(policy, pre, post, obs, seed=1000 + n))
        dt.append(time.perf_counter() - t0)
        G.append(it["action"].numpy())
        PAD.append(it["action_is_pad"].numpy())
    P, G, PAD = np.stack(P), np.stack(G), np.stack(PAD)
    ok = ~PAD                                                           # (N, H) positions inside the episode
    mae = lambda X: {"arm_translation_norm_units": float(np.abs(X - G)[..., :3][ok].mean()), "arm_rotation_norm_units": float(np.abs(X - G)[..., 3:6][ok].mean()),
                     "arm_translation_mm_per_step": float(np.abs(X - G)[..., :3][ok].mean() * 50.0), "arm_rotation_mrad_per_step": float(np.abs(X - G)[..., 3:6][ok].mean() * 500.0),
                     "arm_relative_to_std": float((np.abs(X - G)[..., ARM][ok] / std[ARM]).mean()),
                     "gripper_sign_accuracy": float((np.sign(X[..., 6]) == np.sign(G[..., 6]))[ok].mean()), "mode_sign_accuracy": float((np.sign(X[..., 11]) == np.sign(G[..., 11]))[ok].mean())}
    prev = np.stack([np.repeat(A[max(t - 1, 0)][None], H, 0) for t in idx])         # hold the previously executed action for the whole chunk
    meanb = np.broadcast_to(A.mean(0), P.shape)
    res = {"checkpoint": str(ckpt), "dataset": repo, "frames": T, "samples": len(idx), "chunk_size": int(H), "sampling_steps": int(policy.config.num_steps),
           "policy": mae(P), "baseline_hold_previous_action": mae(prev), "baseline_mean_action": mae(meanb), "baseline_zero_action": mae(np.zeros_like(P))}
    # per chunk offset
    e = np.abs(P - G)[..., ARM].mean(-1)
    res["arm_mae_norm_by_chunk_offset"] = {str(k): float(e[:, k][ok[:, k]].mean()) for k in (0, 1, 5, 10, 20, 30, 40, 49)}
    # chunk alignment: prediction against the recording shifted by L steps (0 must be best)
    lag = {}
    for L in range(-5, 6):
        num, den = 0.0, 0
        for n, t in enumerate(idx):
            j = t + L + np.arange(H)
            m = (j >= 0) & (j < T)
            num += float(np.abs(P[n][m][:, ARM] - A[j[m]][:, ARM]).sum())
            den += int(m.sum()) * len(ARM)
        lag[str(L)] = num / den
    res["arm_mae_norm_by_lag"] = lag
    res["chunk_alignment_best_lag"] = int(min(lag, key=lag.get))
    # gripper around its switches, and the raw (pre-adapter) discrete and unused channels
    sw = [t for t in range(1, T) if A[t, 6] != A[t - 1, 6]]
    near = np.array([[any(abs(t + k - s) <= 10 for s in sw) for k in range(H)] for t in idx]) & ok
    res["gripper"] = {"switch_steps": sw, "sign_accuracy_within_10_steps_of_a_switch": float((np.sign(P[..., 6]) == np.sign(G[..., 6]))[near].mean()) if near.any() else None,
                      "first_step_sign_accuracy": float((np.sign(P[:, 0, 6]) == np.sign(G[:, 0, 6])).mean()), "raw_abs_min": float(np.abs(P[..., 6][ok]).min()), "raw_abs_median": float(np.median(np.abs(P[..., 6][ok])))}
    res["mode"] = {"recorded_values": sorted(set(A[:, 11].tolist())), "raw_min": float(P[..., 11][ok].min()), "raw_max": float(P[..., 11][ok].max()), "note": "the episode contains arm control only, so mode accuracy is trivial here"}
    res["unused_channels_raw_abs_max"] = float(np.abs(P[..., UNUSED][ok]).max())
    res["base_channels_raw_abs_max"] = float(np.abs(P[..., 7:9][ok]).max())
    # the inference adapter on first-step predictions
    viol = [DS.action_violations(DS.project_action(p)[0]) for p in P[:, 0]]
    res["adapter"] = {"projected_first_actions_valid": all(not v for v in viol), "raw_first_actions_already_valid_fraction": float(np.mean([not DS.action_violations(p) for p in P[:, 0]])),
                      "min_binary_margin": float(min(DS.project_action(p)[1]["binary_margin"] for p in P[:, 0]))}
    res["inference_s_per_chunk"] = {"mean": float(np.mean(dt[1:])), "max": float(np.max(dt[1:]))}
    res["gpu_peak_memory_gb_inference"] = float(torch.cuda.max_memory_allocated() / 1e9)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
