#!/usr/bin/env python3
"""F028 goal-conditioned SmolVLA: dataset export, the goal pathway, training with the F016 float32 correction, integrity
checks, the inference server and open-loop interventions (training environment's Python: LeRobot 0.6.2).

  python v2_f028_goal.py export <root> <repo_id> <demo_dir> <first_seed> <n> [split]   episodes (npz) -> LeRobot dataset
  python v2_f028_goal.py verify <root> <repo_id> <demo_dir> <out.json>           round trip, alignment, goal synchronization
  python v2_f028_goal.py train <mode> <lerobot-train arguments>                  mode: expert | state | none
  python v2_f028_goal.py check <mode> <root> <repo_id> <out.json>                precision, gradients, one AdamW step
  python v2_f028_goal.py serve <checkpoint/pretrained_model>                     inference server for the simulator harness
  python v2_f028_goal.py intervene <checkpoint> <root> <repo_id> <out.json>      open-loop goal and image interventions

HOW THE GOAL ENTERS THE MODEL (mode)
  expert  dedicated pathway: a small MLP embeds the subgoal vector and the embedding is added to every action token at
          the input of the action expert (after SmolVLA's action-time MLP). The frozen VLM never sees the goal; the
          pretrained weights are unchanged and the new output layer starts near zero, so training starts from the
          pretrained behaviour. The only new parameters are the MLP's.
  state   the F008/F009 route, kept as a control: the six relative end-effector goal channels are appended to the
          26-D state (filling SmolVLA's 32-D state projection) and reach the expert only through the frozen VLM.
  none    no goal input.
The goal vector is normalized with statistics of the training dataset only; they are stored with the weights."""
import base64
import collections
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f016_fp32 as F16  # noqa: E402
import v2_f028_skill as K  # noqa: E402

GOAL_KEY = "observation.goal"
NEAR_POS_M, NEAR_ROT_RAD = 0.02, 0.2                                    # scale of the saturating near-goal features
MODES = ("expert", "state", "none")


# ---------------------------------------------------------------------------------------------------------------- export
def features():
    h, w = K.IMAGE_HW
    f = {k: {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channel"]} for k in K.CAMERAS.values()}
    f["observation.state"] = {"dtype": "float32", "shape": (26,), "names": K.DS.BASE_STATE_NAMES}
    f[GOAL_KEY] = {"dtype": "float32", "shape": (K.GOAL_DIM,), "names": K.GOAL_NAMES}
    f["action"] = {"dtype": "float32", "shape": (12,), "names": K.ACTION_LAYOUT}
    f["sim_time"] = {"dtype": "float32", "shape": (1,), "names": ["seconds"]}
    return f


def export(root, repo_id, demo_dir, first, n, split="train"):
    """Successful, valid demonstrations of one split only (training data: "train"; "heldout_goal" recordings are exported
    separately and used for evaluation only). Frame t is the observation before action t. Not exported: phase
    labels, object pose, outcomes (kept in a sidecar that no training code reads)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root, demo_dir = Path(root), Path(demo_dir)
    assert not root.exists(), "output exists: not overwritten"
    ds = LeRobotDataset.create(repo_id=repo_id, fps=K.FPS, features=features(), root=root, robot_type="PandaOmron", use_videos=True)
    src = []
    for seed in range(first, first + n):
        meta = json.loads((demo_dir / f"seed_{seed}.json").read_text())
        assert meta["split"] == split and K.split_of(seed) == split
        if not meta.get("stored"):
            continue
        z = np.load(demo_dir / f"seed_{seed}.npz")
        for t in range(len(z["action"])):
            fr = {key: z[f"image.{cam}"][t] for cam, key in K.CAMERAS.items()}
            fr.update({"observation.state": z["state"][t], GOAL_KEY: z["goal"][t], "action": z["action"][t], "sim_time": np.array([z["sim_time"][t]], np.float32), "task": meta["instruction"]})
            ds.add_frame(fr)
        ds.save_episode()
        src.append({"episode_index": len(src), "seed": seed, "steps": int(len(z["action"])), "skill": meta["skill"], "object": meta["object"], "scene": meta["scene"]})
    ds.finalize()
    (root / "meta" / "f028_source.json").write_text(json.dumps({"camera_keys": K.CAMERAS, "goal_names": K.GOAL_NAMES, "action_layout": K.ACTION_LAYOUT, "demo_dir": str(demo_dir), "split": split, "episodes": src,
                                                               "not_exported": ["phase labels", "object pose", "outcome"]}, indent=1))
    print(json.dumps({"episodes": len(src), "frames": sum(e["steps"] for e in src)}))


def verify(root, repo_id, demo_dir, out):
    """Round trip through the installed LeRobot reader, plus the F028 synchronization checks."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root, demo_dir = Path(root), Path(demo_dir)
    side = json.loads((root / "meta" / "f028_source.json").read_text())
    ds = LeRobotDataset(repo_id, root=root)
    dsc = LeRobotDataset(repo_id, root=root, delta_timestamps={"action": [i / K.FPS for i in range(K.CHUNK)]})
    hf = ds.hf_dataset.with_format("numpy")
    A, X, G, EI = np.asarray(hf["action"]), np.asarray(hf["observation.state"]), np.asarray(hf[GOAL_KEY]), np.asarray(hf["episode_index"]).reshape(-1)
    c, start, img_best, img_n, sync_p, sync_r = collections.OrderedDict(), 0, [], 0, [], []
    ok_a = ok_x = ok_g = ok_pad = ok_b = True
    for e in side["episodes"]:
        z = np.load(demo_dir / f"seed_{e['seed']}.npz")
        n, sl = e["steps"], slice(start, start + e["steps"])
        ok_a &= bool(np.array_equal(A[sl], z["action"]))
        ok_x &= bool(np.array_equal(X[sl], z["state"]))
        ok_g &= bool(np.array_equal(G[sl], z["goal"]))
        ok_b &= bool((EI[sl] == e["episode_index"]).all())
        for t in sorted({0, n // 2, max(n - K.CHUNK, 0), n - 1}):       # chunk: clipped at the episode end, padding flagged
            it = dsc[start + t]
            idx = np.minimum(t + np.arange(K.CHUNK), n - 1)
            ok_pad &= bool(np.array_equal(it["action"].numpy(), z["action"][idx]) and np.array_equal(it["action_is_pad"].numpy(), t + np.arange(K.CHUNK) > n - 1))
        # goal synchronization: goal[t] is relative to the end effector of state[t], so (eef position of row t + relative
        # goal position of row t) is the fixed subgoal in every row; a one-row shift breaks this while the arm moves
        tgt = z["state"][:, 14:17] + z["goal"][:, 1:4]
        sync_p.append(float(np.abs(tgt - tgt[0]).max()))
        if n > 12:
            shifted = z["state"][1:, 14:17] + z["goal"][:-1, 1:4]
            sync_r.append(float(np.abs(shifted - shifted[0]).max()))
        for cam, key in list(K.CAMERAS.items())[:1] if e["episode_index"] % 8 else K.CAMERAS.items():
            for t in range(3, n - 2, 29):
                if min(float(np.abs(z[f"image.{cam}"][t + L].astype(np.float32) - z[f"image.{cam}"][t]).mean()) for L in (-1, 1)) < 0.5:
                    continue
                im = ds[start + t][key].permute(1, 2, 0).numpy() * 255.0
                d = {L: float(np.abs(im - z[f"image.{cam}"][t + L].astype(np.float32)).mean()) for L in (-1, 0, 1)}
                img_best.append(d[0] <= min(d.values()) + 0.1)
                img_n += 1
        start += n
    st = ds.meta.stats
    mean, std = np.asarray(st["action"]["mean"], float), np.asarray(st["action"]["std"], float)
    zn = (A - mean) / (std + 1e-8)
    back = zn * (std + 1e-8) + mean
    c.update({"actions_exact": ok_a, "states_exact": ok_x, "goals_exact": ok_g, "episode_boundaries": ok_b, "action_chunk_padding": ok_pad, "total_frames": len(ds) == start,
              "goal_synchronized_with_state": max(sync_p) < 1e-5, "one_row_shift_would_be_detected": min(sync_r) > 1e-3,
              "image_frame_alignment": bool(all(img_best) and img_n > 20), "stats_match_training_data": bool(np.allclose(mean, A.mean(0), atol=1e-4) and np.allclose(np.asarray(st[GOAL_KEY]["mean"]), G.mean(0), atol=1e-4)),
              "action_normalization_round_trip": bool(np.abs(back - A).max() < 1e-5), "gripper_and_mode_recoverable_by_sign": bool(np.array_equal(np.where(back[:, [6, 11]] >= 0, 1.0, -1.0), A[:, [6, 11]])),
              "all_seeds_in_the_declared_split": all(K.split_of(e["seed"]) == side.get("split", "train") for e in side["episodes"]),
              "policy_observation_keys": sorted(k for k in ds.meta.features if k.startswith("observation")) == sorted(["observation.state", GOAL_KEY, *K.CAMERAS.values()])})
    c = {k: bool(v) for k, v in c.items()}
    res = {"ok": all(c.values()), "checks": c, "info": {"episodes": len(side["episodes"]), "frames": int(len(ds)), "image_frames_checked": img_n, "goal_sync_max_m": max(sync_p), "goal_sync_if_shifted_min_m": min(sync_r),
                                                         "steps_per_episode_p0_p50_p100": np.percentile([e["steps"] for e in side["episodes"]], [0, 50, 100]).tolist(),
                                                         "action_mean": mean.round(4).tolist(), "action_std": std.round(4).tolist(), "goal_std": np.asarray(st[GOAL_KEY]["std"]).round(4).tolist()}}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["checks"], indent=1), res["ok"])


# ---------------------------------------------------------------------------------------------------------------- pathway
def goal_features(goal, mean, std):
    """Network input from a raw subgoal vector: train-statistics z-scores, plus saturating near-goal features that keep
    millimetre-scale errors resolvable (tanh of the relative position / 2 cm and of the relative rotation / 0.2 rad)."""
    import torch
    z = (goal - mean) / std
    return torch.cat([z, torch.tanh(goal[..., 1:4] / NEAR_POS_M), torch.tanh(goal[..., 4:7] / NEAR_ROT_RAD)], dim=-1)


def install_goal_pathway(policy, mode, stats=None):
    """Adds the goal input to a SmolVLAPolicy in place. No library code is edited: the policy's forward and
    predict_action_chunk hand the batch's goal to the flow model, whose suffix embedding (expert) or state preparation
    (state) is wrapped. Returns the list of new parameter names."""
    import torch
    from torch import nn
    assert mode in MODES
    model = policy.model
    policy.f028_mode = mode
    if mode == "none":
        return []
    W = model.vlm_with_expert.expert_hidden_size

    class GoalPathway(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.zeros(K.GOAL_DIM))
            self.register_buffer("std", torch.ones(K.GOAL_DIM))
            if mode == "expert":
                self.inp, self.out = nn.Linear(K.GOAL_DIM + 6, W), nn.Linear(W, W)
                with torch.no_grad():                                   # near-zero start: pretrained behaviour at step 0, gradients everywhere
                    self.out.weight.mul_(0.01)
                    self.out.bias.zero_()

        def embed(self, goal):
            return self.out(nn.functional.silu(self.inp(goal_features(goal.float(), self.mean, self.std))))

    gp = GoalPathway()
    if stats is not None:
        gp.mean.copy_(torch.as_tensor(np.asarray(stats["mean"]), dtype=torch.float32))
        gp.std.copy_(torch.as_tensor(np.maximum(np.asarray(stats["std"]), 1e-6), dtype=torch.float32))
    model.goal_pathway = gp.to(next(model.action_in_proj.parameters()).device)
    model._f028_goal = None

    def with_goal(fn):
        def wrapped(batch, *a, **kw):
            g = batch[GOAL_KEY]
            model._f028_goal = g[:, -1] if g.ndim > 2 else g           # the loader may add an observation-time axis (current step last)
            try:
                return fn(batch, *a, **kw)
            finally:
                model._f028_goal = None
        return wrapped
    policy.forward = with_goal(policy.forward)
    policy.predict_action_chunk = with_goal(policy.predict_action_chunk)

    if mode == "expert":
        embed_suffix = model.embed_suffix

        def embed_suffix_with_goal(noisy_actions, timestep):
            embs, pad, att = embed_suffix(noisy_actions, timestep)
            g = model.goal_pathway.embed(model._f028_goal)             # (B, W)
            return embs + g[:, None, :].to(embs.dtype), pad, att
        model.embed_suffix = embed_suffix_with_goal
    else:
        prepare_state = policy.prepare_state

        def prepare_state_with_goal(batch):
            s = prepare_state(batch).clone()
            g = model._f028_goal.float()
            s[:, 26:32] = ((g - model.goal_pathway.mean) / model.goal_pathway.std)[:, 1:7].to(s.dtype)
            return s
        policy.prepare_state = prepare_state_with_goal
    return [n for n, _ in policy.named_parameters() if "goal_pathway" in n]


def gradient_report(policy):
    import torch
    tr = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
    return {"trainable_tensors": len(tr), "tensors_without_gradient": [n for n, p in tr if p.grad is None], "tensors_with_all_zero_gradient": [n for n, p in tr if p.grad is not None and not bool(p.grad.any())],
            "nonfinite_gradient_tensors": [n for n, p in tr if p.grad is not None and not bool(torch.isfinite(p.grad).all())],
            "trainable_dtypes": dict(collections.Counter(str(p.dtype) for _, p in tr)), "frozen_dtypes": dict(collections.Counter(str(p.dtype) for _, p in policy.named_parameters() if not p.requires_grad)),
            "goal_pathway_tensors": [n for n, _ in tr if "goal_pathway" in n],
            "trainable_elements": int(sum(p.numel() for _, p in tr)), "goal_pathway_elements": int(sum(p.numel() for n, p in tr if "goal_pathway" in n))}


# ---------------------------------------------------------------------------------------------------------------- train
def train(mode, argv):
    """lerobot-train with (a) the goal pathway installed, (b) trainable bf16 parameters cast to float32 before the
    optimizer is built (F016), (c) the F016 realised-versus-intended AdamW update probe, (d) a gradient report on the
    first optimizer step."""
    import lerobot.scripts.lerobot_train as LT
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    original = LT.make_optimizer_and_scheduler

    def patched(cfg, policy):
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stats = LeRobotDatasetMetadata(cfg.dataset.repo_id, root=cfg.dataset.root).stats[GOAL_KEY]
        new = install_goal_pathway(policy, mode, stats)
        report = F16.cast_trainable_to_fp32(policy)
        opt, sched = original(cfg, policy)
        in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
        report.update({"mode": mode, "goal_pathway_parameters": new, "goal_pathway_in_optimizer": all(id(p) in in_opt for n, p in policy.named_parameters() if "goal_pathway" in n),
                       "trainable_not_in_optimizer": [n for n, p in policy.named_parameters() if p.requires_grad and id(p) not in in_opt],
                       "goal_normalization": {"source": "training dataset statistics", "mean": np.asarray(stats["mean"]).tolist(), "std": np.asarray(stats["std"]).tolist()}})
        (out / "f028_goal.json").write_text(json.dumps({"mode": mode}))
        (out / "f028_cast.json").write_text(json.dumps(report, indent=1))
        F16.install_update_probe(opt, policy, out / "f028_update_probe.jsonl")
        first = {"done": False}

        def grad_hook(o, args, kwargs):
            if not first["done"]:
                first["done"] = True
                (out / "f028_first_step_gradients.json").write_text(json.dumps(gradient_report(policy), indent=1))
        opt.register_step_pre_hook(grad_hook)
        print("F028:", json.dumps({"mode": mode, "new": new, "cast": report["cast_tensors"]}), flush=True)
        return opt, sched

    LT.make_optimizer_and_scheduler = patched
    sys.argv = ["lerobot-train"] + argv
    LT.main()


# ---------------------------------------------------------------------------------------------------------------- load
def load(ckpt, device="cuda"):
    """Rebuild the trained policy: same architecture, goal pathway installed, float32 expert, weights loaded bit-exactly."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors import safe_open
    from safetensors.torch import load_model
    ckpt = Path(ckpt)
    mode = json.loads((ckpt.parents[2] / "f028_goal.json").read_text())["mode"]
    policy = SmolVLAPolicy(PreTrainedConfig.from_pretrained(str(ckpt)))
    install_goal_pathway(policy, mode)
    F16.cast_trainable_to_fp32(policy)
    missing, unexpected = load_model(policy, str(ckpt / "model.safetensors"), strict=False)
    assert not unexpected and not [k for k in missing if "goal_pathway" in k], (missing, unexpected)
    policy.to(device).eval()
    sd = {**dict(policy.named_parameters()), **dict(policy.named_buffers())}
    with safe_open(str(ckpt / "model.safetensors"), "pt") as f:
        for k in f.keys():
            if k in sd:
                t = f.get_tensor(k)
                assert sd[k].dtype == t.dtype and bool((sd[k].detach().cpu() == t).all()), k
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(ckpt))
    return policy, pre, post


def predict_chunk(policy, pre, post, obs, seed=0):
    """obs: one un-batched sample (images CHW float in [0, 1], observation.state, observation.goal, task). -> (CHUNK, 12)."""
    import torch
    from torch.utils.data._utils.collate import default_collate
    batch = pre(default_collate([obs]))
    policy.reset()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        chunk = post(policy.predict_action_chunk(batch))
    return chunk[0].float().cpu().numpy()


def serve(ckpt):
    import torch
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    policy, pre, post = load(ckpt)
    proto.write(json.dumps({"ok": True, "ready": True, "mode": policy.f028_mode, "chunk_size": int(policy.config.chunk_size)}) + "\n")
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "close":
                proto.write(json.dumps({"ok": True}) + "\n")
                break
            h, w = req["shape"]
            obs = {k: torch.from_numpy(np.frombuffer(base64.b64decode(v), np.uint8).reshape(h, w, 3).copy()).permute(2, 0, 1).float() / 255.0 for k, v in req["images"].items()}
            obs["observation.state"] = torch.tensor(req["state"], dtype=torch.float32)
            obs[GOAL_KEY] = torch.tensor(req["goal"], dtype=torch.float32)
            obs["task"] = req["task"]
            t0 = time.perf_counter()
            chunk = predict_chunk(policy, pre, post, obs, seed=int(req.get("seed", 0)))
            proto.write(json.dumps({"ok": True, "chunk": chunk.tolist(), "inference_s": time.perf_counter() - t0}) + "\n")
        except Exception:
            proto.write(json.dumps({"ok": False, "error": traceback.format_exc()}) + "\n")


# ---------------------------------------------------------------------------------------------------------------- check
def check(mode, root, repo_id, out):
    """Before training: dtypes, gradients on every trainable tensor, one AdamW step at representative learning rates
    (realised versus intended update), and that the batch's goal reaches the model."""
    import torch
    from torch.utils.data import DataLoader
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    dev = "cuda"
    ds = LeRobotDataset(repo_id, root=root, delta_timestamps={"action": [i / K.FPS for i in range(K.CHUNK)]})
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base").to(dev)
    pre, _ = make_pre_post_processors(policy.config, pretrained_path="lerobot/smolvla_base", preprocessor_overrides={"device_processor": {"device": dev}, "normalizer_processor": {
        "stats": ds.meta.stats, "features": {**policy.config.input_features, **policy.config.output_features}, "norm_map": policy.config.normalization_mapping}})
    new = install_goal_pathway(policy, mode, ds.meta.stats[GOAL_KEY])
    res = {"feature": "V2-F028", "mode": mode, "cast": F16.cast_trainable_to_fp32(policy), "goal_pathway_parameters": new}
    raw = next(iter(DataLoader(ds, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(0))))
    batch = pre(dict(raw))
    res["goal_key_reaches_the_model"] = GOAL_KEY in batch and tuple(batch[GOAL_KEY].shape) == (8, K.GOAL_DIM)
    res["goal_left_raw_by_the_library_processor"] = bool(torch.equal(batch[GOAL_KEY].cpu(), raw[GOAL_KEY]))   # normalized once, inside the pathway
    policy.train()
    params = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
    init = {n: p.detach().clone() for n, p in params}
    steps = []
    for lr in (1e-4, 2e-5, 2.5e-6):
        with torch.no_grad():
            for n, p in params:
                p.copy_(init[n])
        opt = policy.config.get_optimizer_preset().build([p for _, p in params])
        for g in opt.param_groups:
            g["lr"] = lr
        policy.zero_grad(set_to_none=True)
        loss, _ = policy.forward(dict(batch))
        loss.backward()
        if lr == 1e-4:
            res["gradients"] = gradient_report(policy)
            res["loss_at_init"] = float(loss.detach())
        torch.nn.utils.clip_grad_norm_([p for _, p in params], policy.config.optimizer_grad_clip_norm)
        opt.step()
        agg = collections.defaultdict(lambda: [0, 0, 0.0, 0.0, 0])
        for n, p in params:
            w0 = init[n].float()
            intended, _ = F16.adamw_intended(p, w0, opt.state[p], opt.param_groups[0])
            realised = p.detach().float() - w0
            a = agg[("goal_pathway" if "goal_pathway" in n else F16.group_of(n)) + ":" + str(p.dtype).replace("torch.", "")]
            m = p.grad != 0                                             # elements fed only by always-zero inputs (padding) have no gradient
            a[0] += int(m.sum())
            a[1] += int(((realised == 0) & m).sum())
            a[2] += float(realised.abs().sum())
            a[3] += float(intended.abs().sum())
            a[4] += int((~m).sum())
        steps.append({"lr": lr, "optimizer_state_dtypes": dict(collections.Counter(str(s["exp_avg"].dtype) for s in opt.state.values())),
                      "groups": {k: {"fraction_unchanged": v[1] / max(v[0], 1), "realised_over_intended": v[2] / max(v[3], 1e-30), "elements_with_zero_gradient": v[4]} for k, v in agg.items()}})
        del opt
    res["single_step_updates"] = steps
    # the goal must change the prediction path: same batch, noise and time, different goal -> different loss
    if mode != "none":
        policy.eval()
        g = torch.Generator(device=dev).manual_seed(0)
        noise = torch.randn((8, K.CHUNK, policy.config.max_action_dim), generator=g, device=dev)
        tm = torch.rand(8, generator=g, device=dev) * 0.999 + 0.001
        with torch.no_grad():
            l0, _ = policy.forward(dict(batch), noise=noise.clone(), time=tm.clone())
            b2 = dict(batch)
            b2[GOAL_KEY] = batch[GOAL_KEY].clone()
            b2[GOAL_KEY][:, 1:4] += 0.10
            l1, _ = policy.forward(b2, noise=noise.clone(), time=tm.clone())
        res["loss_changes_when_only_the_goal_changes"] = {"loss": float(l0), "loss_goal_shifted_10cm": float(l1), "differs": bool(l0 != l1)}
    g = res["gradients"]
    res["ok"] = bool(not g["tensors_without_gradient"] and not g["tensors_with_all_zero_gradient"] and not g["nonfinite_gradient_tensors"] and set(g["trainable_dtypes"]) == {"torch.float32"}
                     and all(v["fraction_unchanged"] < 0.01 and 0.99 < v["realised_over_intended"] < 1.01 for s in steps for v in s["groups"].values())
                     and (mode == "none" or res["loss_changes_when_only_the_goal_changes"]["differs"]))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("mode", "ok", "goal_pathway_parameters", "single_step_updates")}, indent=1))
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in g.items()}))


# ---------------------------------------------------------------------------------------------------------------- intervene
def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def intervene(ckpt, root, repo_id, out, per_episode=3, max_episodes=30):
    """Open-loop controlled interventions on recorded observations of scenes that were NOT trained on. Everything except
    the intervened input is held fixed (images, state, instruction, sampling noise seed).
      goal translation  +-5 cm along x, y and +5 cm z      -> the commanded displacement must change along that direction
      goal rotation     +-45 degrees about the vertical      -> the commanded rotation must change about that axis
      images            zeroed, or taken from another scene  -> how much of the command depends on the images
    The response is the change of the mean arm command over the EXEC_CHUNK executed steps; the scripted expert's change
    for the same intervention is the reference ("appropriate" = same direction as the expert)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    policy, pre, post = load(ckpt)
    ds = LeRobotDataset(repo_id, root=root)
    side = json.loads((Path(root) / "meta" / "f028_source.json").read_text())
    starts = np.cumsum([0] + [e["steps"] for e in side["episodes"]])
    rows = []
    for e in side["episodes"][:max_episodes]:
        n = e["steps"]
        for j, t in enumerate(sorted({2, n // 4, n // 2})[:per_episode]):
            it = ds[int(starts[e["episode_index"]] + t)]
            obs = {k: v for k, v in it.items() if k.startswith("observation.") or k == "task"}
            g0, st = obs[GOAL_KEY].numpy().astype(float), obs["observation.state"].numpy().astype(float)
            R_eef = quat_to_mat(st[17:21])
            R_goal = K.rotvec_to_mat(g0[4:7]) @ R_eef
            seed = 1000 * e["seed"] % 100000 + j

            def run(o):
                c = predict_chunk(policy, pre, post, o, seed=seed)
                return c[:K.EXEC_CHUNK, :6].clip(-1, 1).mean(0), float(np.mean(c[:K.EXEC_CHUNK, 6] > 0))

            def ref(g, Rg):
                return K.expert_action(g, Rg[:, 2], st[21:23], st[7:14])[0][:6]
            base, grip0 = run(obs)
            rec = {"seed": e["seed"], "t": int(t), "goal_distance_m": float(np.linalg.norm(g0[1:4])), "base_command": base.tolist(), "expert_command": ref(g0, R_goal).tolist(), "translation": [], "rotation": [], "images": {}}
            for d in ([0.05, 0, 0], [-0.05, 0, 0], [0, 0.05, 0], [0, -0.05, 0], [0, 0, 0.05]):
                g = g0.copy()
                g[1:4] += d
                o = dict(obs)
                o[GOAL_KEY] = it[GOAL_KEY].new_tensor(g)
                dp, de = run(o)[0] - base, ref(g, R_goal) - ref(g0, R_goal)
                u = np.asarray(d) / 0.05
                rec["translation"].append({"delta": d, "policy_change_along": float(dp[:3] @ u), "policy_change_norm": float(np.linalg.norm(dp[:3])), "expert_change_along": float(de[:3] @ u),
                                           "cosine_with_expert_change": float(dp[:3] @ de[:3] / (np.linalg.norm(dp[:3]) * np.linalg.norm(de[:3]) + 1e-12))})
            for th in (np.pi / 4, -np.pi / 4):
                Rg = K.rz(th) @ R_goal
                g = g0.copy()
                g[4:7] = K.mat_to_rotvec(Rg @ R_eef.T)
                o = dict(obs)
                o[GOAL_KEY] = it[GOAL_KEY].new_tensor(g)
                dp, de = run(o)[0] - base, ref(g, Rg) - ref(g0, R_goal)
                rec["rotation"].append({"yaw_rad": float(th), "policy_change_about_z": float(dp[5]), "expert_change_about_z": float(de[5]), "policy_translation_change_norm": float(np.linalg.norm(dp[:3])),
                                        "cosine_with_expert_change": float(dp[3:6] @ de[3:6] / (np.linalg.norm(dp[3:6]) * np.linalg.norm(de[3:6]) + 1e-12))})
            other = ds[int(starts[(e["episode_index"] + 7) % len(side["episodes"])] + 5)]
            for tag in ("blank", "swap"):
                o = dict(obs)
                for k in K.CAMERAS.values():
                    o[k] = it[k] * 0 if tag == "blank" else other[k]
                dp = run(o)[0] - base
                rec["images"][tag] = {"translation_change_norm": float(np.linalg.norm(dp[:3])), "rotation_change_norm": float(np.linalg.norm(dp[3:6]))}
            rec["same_inputs_other_noise_seed_change_norm"] = float(np.linalg.norm(predict_chunk(policy, pre, post, obs, seed=seed + 7919)[:K.EXEC_CHUNK, :3].clip(-1, 1).mean(0) - base[:3]))
            rows.append(rec)
            print(e["seed"], t, np.round(base[:3], 2), [round(x["policy_change_along"], 2) for x in rec["translation"]], [round(x["policy_change_about_z"], 2) for x in rec["rotation"]], flush=True)
    tr, ro = [x for r in rows for x in r["translation"]], [x for r in rows for x in r["rotation"]]
    far = [x for r in rows if r["goal_distance_m"] > 0.10 for x in r["translation"]]
    summ = {"samples": len(rows), "translation": {"n": len(tr), "correct_sign_fraction": float(np.mean([x["policy_change_along"] * x["expert_change_along"] > 0 for x in tr if abs(x["expert_change_along"]) > 1e-6])),
                                                   "median_cosine_with_expert": float(np.median([x["cosine_with_expert_change"] for x in tr])),
                                                   "median_policy_change_along": float(np.median([abs(x["policy_change_along"]) for x in tr])), "median_expert_change_along": float(np.median([abs(x["expert_change_along"]) for x in tr])),
                                                   "far_from_goal_median_ratio_policy_over_expert": float(np.median([x["policy_change_along"] / x["expert_change_along"] for x in far if abs(x["expert_change_along"]) > 0.05])) if far else None},
            "rotation": {"n": len(ro), "correct_sign_fraction": float(np.mean([x["policy_change_about_z"] * x["expert_change_about_z"] > 0 for x in ro if abs(x["expert_change_about_z"]) > 1e-6])),
                         "median_cosine_with_expert": float(np.median([x["cosine_with_expert_change"] for x in ro])),
                         "median_policy_change_about_z": float(np.median([abs(x["policy_change_about_z"]) for x in ro])), "median_expert_change_about_z": float(np.median([abs(x["expert_change_about_z"]) for x in ro]))},
            "images": {t: {"median_translation_change": float(np.median([r["images"][t]["translation_change_norm"] for r in rows])), "median_rotation_change": float(np.median([r["images"][t]["rotation_change_norm"] for r in rows]))} for t in ("blank", "swap")},
            "noise_seed_only_median_translation_change": float(np.median([r["same_inputs_other_noise_seed_change_norm"] for r in rows])),
            "units": "arm action units (1 = 0.05 m or 0.5 rad per step), mean over the executed chunk"}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"checkpoint": str(ckpt), "dataset": repo_id, "summary": summ, "rows": rows}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 6 and a[1] == "export":
        export(a[2], a[3], a[4], int(a[5]), int(a[6]), a[7] if len(a) > 7 else "train")
    elif len(a) > 5 and a[1] == "verify":
        verify(a[2], a[3], a[4], a[5])
    elif len(a) > 3 and a[1] == "train":
        assert a[2] in MODES
        train(a[2], a[3:])
    elif len(a) > 5 and a[1] == "check":
        check(a[2], a[3], a[4], a[5])
    elif len(a) > 2 and a[1] == "serve":
        serve(a[2])
    elif len(a) > 5 and a[1] == "intervene":
        intervene(a[2], a[3], a[4], a[5])
    else:
        sys.exit(__doc__)
