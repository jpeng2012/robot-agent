#!/usr/bin/env python3
"""F035 training side (training environment's Python: LeRobot). The model, goal pathway, float32 correction and loader
are F028's; the training function is F034's with the merged two-skill dataset and the goal-normalization floor.

  python v2_f035_train.py export <train|offline> <shard> <nshards>   Skill B demonstrations -> LeRobot shards
  python v2_f035_train.py merge                    F034's training set (replay) + Skill B shards, statistics = F028's + both floors
  python v2_f035_train.py datacheck                docs/v2_f035/data_check.json
  python v2_f035_train.py contract                 docs/v2_f035/contract_check.json: the goal floor leaves Skill A inputs and actions unchanged
  python v2_f035_train.py train <s1000|s2000> [smoke]
  python v2_f035_train.py report                   docs/v2_f035/training.json
  python v2_f035_train.py diag <model>             traces/v2/f035/diag/<model>.json: offline destination and skill interventions
  python v2_f035_train.py serve <checkpoint>       policy server: state-norm-floor-v2 and goal-norm-floor-v1, compatibility checked

No file of an earlier feature is written."""
import atexit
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
import v2_f028_skill as K  # noqa: E402
import v2_f033_norm as N  # noqa: E402
import v2_f035_multiskill as P  # noqa: E402
import v2_f035_skill as K35  # noqa: E402

LR = P.TRACES / "lerobot"
MERGED, REPO = LR / "multiskill_train", "v2/f035_multiskill_train"
REPLAY, REPLAY_REPO = ROOT / P.REPLAY, "v2/f034_treatment_train"
OFFLINE, OFFLINE_REPO = LR / "offline_0", "v2/f035_offline_0"
STATE_MARKER, GOAL_MARKER = "f034_normalization.json", "f035_goal_normalization.json"
GOAL_STD_KEY = "model.goal_pathway.std"
NORMALIZED = ("observation.state", "action", "observation.goal")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def f028_stats():
    return json.loads(N.F028_STATS.read_text())


def goal_stds():
    """(legacy, floored) goal standard deviation as float32, from F028's training statistics."""
    std = np.asarray(f028_stats()["observation.goal"]["std"], np.float32)
    return np.maximum(std, np.float32(1e-6)), K35.goal_std(std)


# ---------------------------------------------------------------------------------------------------------------- data
def export(kind, shard, nshards):
    """F028's exporter loop (frame t = observation before action t) on one shard of the Skill B demonstrations."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import v2_f028_goal as G
    man = json.loads((P.DOCS / "manifests.json").read_text())
    ids = man["training"]["ids"] if kind == "train" else man["offline_heldout"]["ids"]
    ids = ids[shard * len(ids) // nshards:(shard + 1) * len(ids) // nshards]
    root, demo = LR / f"{kind}_{shard}", P.TRACES / "demos"
    assert not root.exists(), "output exists: not overwritten"
    ds = LeRobotDataset.create(repo_id=f"v2/f035_{kind}_{shard}", fps=K.FPS, features=G.features(), root=root, robot_type="PandaOmron", use_videos=True)
    eps = []
    for seed in ids:
        meta = json.loads((demo / f"seed_{seed}.json").read_text())
        assert meta["stored"] and K35.split_of(seed) == ("train" if kind == "train" else "offline_heldout")
        z = np.load(demo / f"seed_{seed}.npz")
        for t in range(len(z["action"])):
            fr = {key: z[f"image.{cam}"][t] for cam, key in K.CAMERAS.items()}
            fr.update({"observation.state": z["state"][t], G.GOAL_KEY: z["goal"][t], "action": z["action"][t], "sim_time": np.array([z["sim_time"][t]], np.float32), "task": meta["instruction"]})
            ds.add_frame(fr)
        ds.save_episode()
        eps.append({"episode_index": len(eps), "seed": seed, "steps": int(len(z["action"])), "skill": meta["skill"], "object": meta["object"], "origin": "f035_skill_b"})
    ds.finalize()
    (root / "meta" / "f035_source.json").write_text(json.dumps({"camera_keys": K.CAMERAS, "goal_names": K.GOAL_NAMES, "episodes": eps, "not_exported": ["phase labels", "object pose", "grasp flag", "outcome"]}, indent=1))
    print(json.dumps({"dataset": str(root), "episodes": len(eps), "frames": sum(e["steps"] for e in eps)}))


def merge():
    """Replay (F034's training set, read through F034's view) + the Skill B shards -> one training set, by LeRobot's
    aggregate. Checked against the sources. Statistics of state, action and goal are the replay set's (F028's, state
    floor applied); the goal standard deviation is then floored (goal-norm-floor-v1). Nothing else is changed."""
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    shards = sorted(LR.glob("train_*"), key=lambda p: int(p.name.split("_")[-1]))
    parts = [(REPLAY, REPLAY_REPO)] + [(p, f"v2/f035_{p.name}") for p in shards]
    assert shards and not MERGED.exists(), "no shards, or the output exists"
    aggregate_datasets(repo_ids=[r for _, r in parts], roots=[p for p, _ in parts], aggr_repo_id=REPO, aggr_root=MERGED)
    out = LeRobotDataset(REPO, root=MERGED)
    hf = out.hf_dataset.with_format("numpy")
    cat, episodes, n_eps, n_fr = {k: [] for k in NORMALIZED}, [], 0, 0
    rng, img = np.random.default_rng(35), {"compared": 0, "max_abs_diff": 0.0}
    for p, r in parts:
        ds = LeRobotDataset(r, root=p)
        h = ds.hf_dataset.with_format("numpy")
        for k in NORMALIZED:
            cat[k].append(np.asarray(h[k]))
        side = json.loads((p / "meta" / "f032_episodes.json").read_text()) if p == REPLAY else json.loads((p / "meta" / "f035_source.json").read_text())["episodes"]
        episodes += [{"episode_index": n_eps + e["episode_index"], "seed": e["seed"], "steps": e["steps"], "skill": e.get("skill"), "origin": e.get("origin"), "part": p.name} for e in side]
        for i in rng.choice(len(ds), size=min(6, len(ds)), replace=False):
            a, b = ds[int(i)], out[n_fr + int(i)]
            for key in K.CAMERAS.values():
                img["compared"] += 1
                img["max_abs_diff"] = max(img["max_abs_diff"], float((a[key] - b[key]).abs().max()))
            assert a["task"] == b["task"]
        n_eps += ds.num_episodes
        n_fr += len(ds)
    checks = {k: bool(np.array_equal(np.asarray(hf[k]), np.concatenate(cat[k]))) for k in NORMALIZED}
    ep_idx = np.asarray(hf["episode_index"]).reshape(-1)
    checks.update({"episodes": out.num_episodes == n_eps == len(episodes), "frames": len(out) == n_fr, "decoded_frames_identical": img["max_abs_diff"] == 0.0,
                   "episode_lengths": bool(all(int((ep_idx == e["episode_index"]).sum()) == e["steps"] for e in episodes))})
    st, ref = json.loads((MERGED / "meta" / "stats.json").read_text()), json.loads((REPLAY / "meta" / "stats.json").read_text())
    (MERGED / "meta" / "stats_merged.json").write_text(json.dumps(st))
    for k in NORMALIZED:
        st[k] = json.loads(json.dumps(ref[k]))
    st["observation.goal"]["std"] = K35.goal_std(ref["observation.goal"]["std"]).astype(np.float64).tolist()
    (MERGED / "meta" / "stats.json").write_text(json.dumps(st))
    new = [e for e in episodes if e["origin"] == "f035_skill_b"]
    rec = {"dataset": str(MERGED.relative_to(ROOT)), "parts": [str(p.relative_to(ROOT)) for p, _ in parts], "episodes": n_eps, "frames": n_fr, "skill_b_episodes": len(new), "skill_b_frames": sum(e["steps"] for e in new),
           "replay_episodes": n_eps - len(new), "replay_frames": n_fr - sum(e["steps"] for e in new), "skill_b_frame_fraction": sum(e["steps"] for e in new) / n_fr, "training_steps": P.steps_for(n_fr), "checks": checks,
           "decoded_frames": img, "statistics": "state, action, goal: F034's training statistics (F028's + state floor); goal standard deviation floored (goal-norm-floor-v1)",
           "state_normalization": P.STATE_NORM, "goal_normalization": P.GOAL_NORM, "ok": all(checks.values())}
    (MERGED / "meta" / "f035_merge.json").write_text(json.dumps(rec, indent=1))
    (MERGED / "meta" / "f035_episodes.json").write_text(json.dumps(episodes))
    print(json.dumps(rec, indent=1))
    assert rec["ok"], checks


def _goal_z(g, std):
    return (np.asarray(g, np.float32) - np.asarray(f028_stats()["observation.goal"]["mean"], np.float32)) / std


def datacheck():
    """The merged set as the model receives it: Skill B rows equal the simulator recordings; replay rows equal F034's
    set; Skill A goal inputs are identical under the legacy and floored goal contracts; Skill B goal and state inputs
    are finite and of ordinary size; no evaluation seed is in the training data."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(REPO, root=MERGED)
    hf = ds.hf_dataset.with_format("numpy")
    X = {k: np.asarray(hf[k]) for k in NORMALIZED}
    eps, man = json.loads((MERGED / "meta" / "f035_episodes.json").read_text()), json.loads((P.DOCS / "manifests.json").read_text())
    starts = np.concatenate([[0], np.cumsum([e["steps"] for e in eps])])
    new = [e for e in eps if e["origin"] == "f035_skill_b"]
    b0 = int(starts[new[0]["episode_index"]])
    raw_ok = True
    for e in new:
        z = np.load(P.TRACES / "demos" / f"seed_{e['seed']}.npz")
        a, b = int(starts[e["episode_index"]]), int(starts[e["episode_index"] + 1])
        raw_ok &= all(np.array_equal(X[k][a:b], z[r].astype(np.float32)) for k, r in (("observation.state", "state"), ("observation.goal", "goal"), ("action", "action")))
    rp = LeRobotDataset(REPLAY_REPO, root=REPLAY).hf_dataset.with_format("numpy")
    replay_ok = all(np.array_equal(X[k][:b0], np.asarray(rp[k])) for k in NORMALIZED)
    st = json.loads((MERGED / "meta" / "stats.json").read_text())
    legacy, floored = goal_stds()
    GA, GB = X["observation.goal"][:b0], X["observation.goal"][b0:]
    zs = N.normalize(X["observation.state"], np.asarray(st[N.STATE_KEY]["mean"], np.float32), np.asarray(f028_stats()[N.STATE_KEY]["std"], np.float32), N.CORRECTED)
    for g in GB[:: max(1, len(GB) // 2000)]:
        K35.validate_goal(g)
    eval_seeds = {e["seed"] for s in ("B1_heldout_scene", "B2_heldout_destination", "B3_responsiveness") for e in man[s]["episodes"]}
    rec = {"dataset": str(MERGED.relative_to(ROOT)), "episodes": len(eps), "frames": int(len(X["action"])), "skill_b_episodes": len(new), "skill_b_frames": int(len(GB)), "replay_frames": b0,
           "skill_b_rows_equal_simulator_recordings": bool(raw_ok), "replay_rows_equal_f034_training_set": bool(replay_ok), "training_ids_match_manifest": [e["seed"] for e in new] == man["training"]["ids"],
           "statistics_state_equal_corrected_contract": bool(np.array_equal(np.asarray(st[N.STATE_KEY]["std"], np.float32), N.corrected_std(np.asarray(f028_stats()[N.STATE_KEY]["std"], np.float32)))),
           "statistics_goal_equal_floored_contract": bool(np.array_equal(np.asarray(st["observation.goal"]["std"], np.float32), floored) and st["observation.goal"]["mean"] == f028_stats()["observation.goal"]["mean"]),
           "statistics_action_equal_f028": st["action"] == f028_stats()["action"],
           "skill_a_goal_inputs_identical_under_both_goal_contracts": bool(np.array_equal(_goal_z(GA, legacy), _goal_z(GA, floored))),
           "skill_a_rows_use_only_ee_and_reach_onehot": bool((GA[:, 7:16] == 0).all() and (GA[:, 16] == 1).all() and (GA[:, 17:] == 0).all()),
           "skill_b_rows_use_place_onehot_object_and_region": bool((GB[:, [0, 7, 11, 18]] == 1).all() and (GB[:, 16] == 0).all()),
           "max_abs_goal_input_skill_b_floored": np.abs(_goal_z(GB, floored)).max(0).round(3).tolist(), "max_abs_goal_input_skill_b_legacy": float(np.abs(_goal_z(GB, legacy)).max()),
           "max_abs_goal_input_skill_a": np.abs(_goal_z(GA, floored)).max(0).round(3).tolist(), "normalized_state_finite": bool(np.isfinite(zs).all()),
           "max_abs_normalized_state_skill_b": float(np.abs(zs[b0:]).max()), "max_abs_normalized_state_replay": float(np.abs(zs[:b0]).max()),
           "action_arm_abs_max_skill_b": float(np.abs(X["action"][b0:, :6]).max()), "action_base_torso_zero_skill_b": bool((X["action"][b0:, 7:11] == 0).all() and (X["action"][b0:, 11] == -1).all()),
           "no_evaluation_seed_in_training": not (eval_seeds & {e["seed"] for e in new}), "skill_b_destinations_outside_heldout_zone": man["training"]["destinations_outside_heldout_zone"]}
    rec["ok"] = bool(all(v for v in rec.values() if isinstance(v, bool)) and max(rec["max_abs_goal_input_skill_b_floored"]) < 30)
    (P.DOCS / "data_check.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    assert rec["ok"]


# ---------------------------------------------------------------------------------------------------------------- contracts
def goal_declared(ckpt):
    """(goal contract declared for a checkpoint, contract its stored goal standard deviation corresponds to)."""
    from safetensors import safe_open
    ckpt = Path(ckpt)
    f = ckpt.parents[2] / GOAL_MARKER
    said = json.loads(f.read_text())["goal_normalization"] if f.exists() else K35.GOAL_LEGACY
    with safe_open(str(ckpt / "model.safetensors"), "pt") as t:
        std = t.get_tensor(GOAL_STD_KEY).numpy().astype(np.float32)
    legacy, floored = goal_stds()
    return said, K35.GOAL_LEGACY if np.array_equal(std, legacy) else K35.GOAL_FLOORED if np.array_equal(std, floored) else "unknown"


def install_goal_contract(policy):
    """goal-norm-floor-v1 in memory (a no-op for checkpoints that store it). Nothing on disk changes."""
    import torch
    gp = policy.model.goal_pathway
    want = torch.as_tensor(goal_stds()[1]).to(gp.std)
    with torch.no_grad():
        gp.std.copy_(want)
    assert bool(torch.equal(gp.std, want)) and bool(torch.equal(gp.mean.cpu(), torch.as_tensor(np.asarray(f028_stats()["observation.goal"]["mean"], np.float32))))


def load(ckpt, goal_contract=K35.GOAL_FLOORED):
    """F028's loader + the state contract (v2_f033_norm.install; a no-op for checkpoints that store it) + the goal contract."""
    import v2_f028_goal as G
    import v2_f034_train as T34
    for said, stored in (T34.declared(ckpt), goal_declared(ckpt)):
        if said != stored:
            raise RuntimeError(f"incompatible checkpoint/normalizer: declared {said}, stored statistics are {stored}: {ckpt}")
    policy, pre, post = G.load(ckpt)
    N.install(pre)
    if goal_contract == K35.GOAL_FLOORED:
        install_goal_contract(policy)
    return policy, pre, post


def serve(ckpt):
    """F034's server (state contract checked, every request validated, non-finite actions raise) with the goal contract:
    declared and stored goal statistics must agree, the floor is installed after loading, every goal vector is validated."""
    import v2_f028_goal as G
    import v2_f034_train as T34
    said, stored = goal_declared(ckpt)
    if said != stored:
        raise RuntimeError(f"incompatible checkpoint/goal normalizer: declared {said}, stored statistics are {stored}: {ckpt}")
    load0, predict0 = G.load, G.predict_chunk
    stat = {"goal_contract": K35.GOAL_FLOORED, "checkpoint_goal_statistics": stored, "requests_by_skill": {}, "rejected_goals": 0, "max_abs_goal_input": 0.0}
    out = os.environ.get("F033_NORM_STATS")
    legacy, floored = goal_stds()

    def flush():
        if out:
            Path(out + ".goal.json").write_text(json.dumps(stat, indent=1))

    def load_(c, device="cuda"):
        policy, pre, post = load0(c, device)
        install_goal_contract(policy)
        return policy, pre, post

    def predict(policy, pre, post, obs, seed=0):
        g = obs[G.GOAL_KEY].detach().cpu().numpy()
        try:
            K35.validate_goal(g)
        except ValueError:
            stat["rejected_goals"] += 1
            flush()
            raise
        s = K.SKILLS[int(np.argmax(g[16:]))]
        stat["requests_by_skill"][s] = stat["requests_by_skill"].get(s, 0) + 1
        stat["max_abs_goal_input"] = float(max(stat["max_abs_goal_input"], np.abs(_goal_z(g, floored)).max()))
        return predict0(policy, pre, post, obs, seed=seed)

    G.load, G.predict_chunk = load_, predict
    atexit.register(flush)
    T34.serve(ckpt)


def contract():
    """The goal floor on the frozen F034 checkpoint: for Skill A observations (tabletop and drawer frames of the replay
    set) the action chunk is bit-identical with the legacy and the floored goal standard deviation; for a Skill B
    observation the legacy contract gives the network inputs of order 1e5-1e6."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import v2_f028_goal as G
    rp, legacy = LeRobotDataset(REPLAY_REPO, root=REPLAY), goal_stds()[0]
    idx = [int(i) for i in np.linspace(0, len(rp) - 1, 60)]
    b = LeRobotDataset(REPO, root=MERGED)[len(rp) + 40]
    rec = {}
    for name, ck in P.BASE.items():
        policy, pre, post = load(ROOT / ck)
        gp, same, diff = policy.model.goal_pathway, 0, 0.0
        for i in idx:
            obs = {k: v for k, v in rp[i].items() if k.startswith("observation.") or k == "task"}
            c1 = G.predict_chunk(policy, pre, post, obs, seed=i)
            with torch.no_grad():
                gp.std.copy_(torch.as_tensor(legacy).to(gp.std))
            c0 = G.predict_chunk(policy, pre, post, obs, seed=i)
            install_goal_contract(policy)
            same += int(np.array_equal(c0, c1))
            diff = max(diff, float(np.abs(c0 - c1).max()))
        gb = b["observation.goal"].numpy()
        rec[name] = {"skill_a_frames": len(idx), "action_chunks_bit_identical": same, "max_abs_action_difference": diff, "goal_contracts": list(goal_declared(ROOT / ck)), "state_contracts": list(__import__("v2_f034_train").declared(ROOT / ck)),
                     "skill_b_frame_max_abs_goal_input": {"legacy": float(np.abs(_goal_z(gb, legacy)).max()), "floored": float(np.abs(_goal_z(gb, goal_stds()[1])).max())}}
        del policy
        torch.cuda.empty_cache()
    rec["ok"] = all(v["action_chunks_bit_identical"] == v["skill_a_frames"] for v in rec.values())
    (P.DOCS / "contract_check.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    assert rec["ok"]


# ---------------------------------------------------------------------------------------------------------------- train
def train(start, smoke=False):
    """v2_f034_train.train with the merged two-skill set. The frozen F034 checkpoint is loaded bit-exactly; then the
    goal pathway's stored standard deviation is set to the floored contract (the one intended difference from the
    initial checkpoint). New AdamW state, as in F032 and F034."""
    import lerobot.scripts.lerobot_train as LT
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from safetensors import safe_open
    from safetensors.torch import load_model
    import v2_f016_fp32 as F16
    import v2_f028_goal as G
    ckpt, T = ROOT / P.BASE[f"base_{start}"], dict(P.TRAINING)
    frames = json.loads((MERGED / "meta" / "f035_merge.json").read_text())["frames"]
    steps = 30 if smoke else P.steps_for(frames)
    out_dir = ROOT / "traces/v2/train" / (f"f035_smoke_multiskill_{start}" if smoke else f"f035_multiskill_{start}")
    assert not out_dir.exists(), "the output directory exists: not overwritten"
    original = LT.make_optimizer_and_scheduler
    legacy, floored = goal_stds()
    seen = {"calls": 0, "max_abs_state": np.zeros(N.STATE_DIM), "max_abs_goal": np.zeros(K.GOAL_DIM), "finite": True, "frames_by_skill": {}}

    def patched(cfg, policy):
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stats = LeRobotDatasetMetadata(cfg.dataset.repo_id, root=cfg.dataset.root).stats
        assert np.array_equal(np.asarray(stats[N.STATE_KEY]["std"], np.float32), N.corrected_std(np.asarray(f028_stats()[N.STATE_KEY]["std"], np.float32))), "the training statistics are not the corrected state contract"
        st = stats[G.GOAL_KEY]
        assert np.array_equal(np.asarray(st["std"], np.float32), floored), "the training statistics are not the floored goal contract"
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
        install_goal_contract(policy)                                   # the loaded checkpoint stores the legacy goal standard deviation
        opt, sched = original(cfg, policy)
        in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
        report.update({"mode": "expert", "initialized_from": str(ckpt.relative_to(ROOT)), "init_model_sha256": sha(ckpt / "model.safetensors"), "tensors_loaded_bit_exact": n, "missing_keys": list(missing),
                       "changed_after_loading": [GOAL_STD_KEY], "goal_pathway_parameters": new, "goal_pathway_in_optimizer": all(id(p) in in_opt for nme, p in policy.named_parameters() if "goal_pathway" in nme),
                       "trainable_not_in_optimizer": [nme for nme, p in policy.named_parameters() if p.requires_grad and id(p) not in in_opt], "optimizer_state": "new AdamW state",
                       "optimizer": {"class": type(opt).__name__, "lr": [g["lr"] for g in opt.param_groups], "betas": [list(g["betas"]) for g in opt.param_groups], "weight_decay": [g["weight_decay"] for g in opt.param_groups],
                                     "scheduler": type(sched).__name__ if sched is not None else None}, "steps": steps})
        (out / "f028_goal.json").write_text(json.dumps({"mode": "expert"}))       # read by F028's loader
        (out / STATE_MARKER).write_text(json.dumps({"normalization": N.CORRECTED, "state_std_floor": N.floors().tolist(), "statistics": "F028 training set"}))
        (out / GOAL_MARKER).write_text(json.dumps({"goal_normalization": K35.GOAL_FLOORED, "goal_std_floor": K35.GOAL_STD_FLOOR.tolist(), "statistics": "F028 training set"}))
        (out / "f035_init.json").write_text(json.dumps(report, indent=1))
        F16.install_update_probe(opt, policy, out / "f035_update_probe.jsonl")
        first = {"done": False}

        def grad_hook(o, args, kwargs):
            if not first["done"]:
                first["done"] = True
                (out / "f035_first_step_gradients.json").write_text(json.dumps(G.gradient_report(policy), indent=1))
        opt.register_step_pre_hook(grad_hook)
        forward = policy.forward
        gmean, gstd = policy.model.goal_pathway.mean, policy.model.goal_pathway.std

        def watched(batch, *a, **k):                                    # read-only: the inputs exactly as the model receives them
            z, g = batch[N.STATE_KEY].detach(), batch[G.GOAL_KEY].detach().reshape(-1, K.GOAL_DIM).float()
            zg = (g - gmean) / gstd
            seen["calls"] += 1
            seen["finite"] &= bool(torch.isfinite(z).all() and torch.isfinite(zg).all())
            seen["max_abs_state"] = np.maximum(seen["max_abs_state"], z.abs().reshape(-1, N.STATE_DIM).max(0).values.float().cpu().numpy())
            seen["max_abs_goal"] = np.maximum(seen["max_abs_goal"], zg.abs().max(0).values.cpu().numpy())
            for i in g[:, 16:].argmax(1).tolist():
                seen["frames_by_skill"][K.SKILLS[i]] = seen["frames_by_skill"].get(K.SKILLS[i], 0) + 1
            return forward(batch, *a, **k)
        policy.forward = watched
        print("F035:", json.dumps({"start": start, "loaded": n, "cast": report["cast_tensors"], "steps": steps}), flush=True)
        return opt, sched

    LT.make_optimizer_and_scheduler = patched
    sys.argv = ["lerobot-train", "--policy.path=lerobot/smolvla_base", "--policy.push_to_hub=false", f"--dataset.repo_id={REPO}", f"--dataset.root={MERGED}",
                f"--steps={steps}", f"--batch_size={T['batch_size']}", f"--save_freq={steps}", f"--log_freq={min(100, steps // 2)}", "--num_workers=6", f"--seed={int(start[1:])}",
                f"--policy.optimizer_lr={T['optimizer_lr']}", f"--policy.scheduler_warmup_steps={T['scheduler_warmup_steps']}", f"--policy.scheduler_decay_steps={steps}", f"--output_dir={out_dir}"]
    t0 = time.time()
    LT.main()
    (out_dir / "f035_training_inputs.json").write_text(json.dumps({"forward_calls": seen["calls"], "inputs_finite": seen["finite"], "max_abs_normalized_state_per_feature": seen["max_abs_state"].round(4).tolist(),
                                                                   "max_abs_goal_input_per_component": seen["max_abs_goal"].round(4).tolist(), "frames_by_skill": seen["frames_by_skill"]}, indent=1))
    (out_dir / "f035_runtime.json").write_text(json.dumps({"wall_s": time.time() - t0, "steps": steps}))


def report():
    from safetensors.torch import load_file
    import v2_f034_train as T34
    out = {"feature": "V2-F035", "recipe": P.TRAINING, "merge": json.loads((MERGED / "meta" / "f035_merge.json").read_text()), "models": {}}
    for name, p in list(P.MODELS.items()) + [(f"smoke_{s}", f"traces/v2/train/f035_smoke_multiskill_{s}/checkpoints/last/pretrained_model") for s in P.SEEDS]:
        if not (ROOT / p / "model.safetensors").exists():
            continue
        run, start = (ROOT / p).parents[2], name.split("_")[1]
        base = ROOT / P.BASE[f"base_{start}"]
        init, grads = json.loads((run / "f035_init.json").read_text()), json.loads((run / "f035_first_step_gradients.json").read_text())
        probe = [json.loads(l) for l in (run / "f035_update_probe.jsonl").read_text().splitlines()]
        ratios = [g["realised_over_intended"] for r in probe for g in r["groups"].values()]
        diff = sorted({k for fn in (T34.NORMALIZER, "policy_postprocessor_step_0_unnormalizer_processor.safetensors") for k, v in load_file(str(ROOT / p / fn)).items() if not bool((v == load_file(str(base / fn))[k]).all())})
        a, b = load_file(str(ROOT / p / "model.safetensors")), load_file(str(base / "model.safetensors"))
        log = run.parent / (run.name + ".log")
        losses = [(100 * (i + 1), float(x)) for i, x in enumerate(re.findall(r"step:\S+ .*? loss:(\S+) grdn:", log.read_text()))] if log.exists() else []
        out["models"][name] = {"checkpoint": p, "model_sha256": sha(ROOT / p / "model.safetensors"), "state_contract_declared_and_stored": list(T34.declared(ROOT / p)), "goal_contract_declared_and_stored": list(goal_declared(ROOT / p)),
                               "initialized_from": init["initialized_from"], "init_model_sha256": init["init_model_sha256"], "tensors_loaded_bit_exact": init["tensors_loaded_bit_exact"], "missing_keys": init["missing_keys"],
                               "trainable_not_in_optimizer": init["trainable_not_in_optimizer"], "goal_pathway_in_optimizer": init["goal_pathway_in_optimizer"], "optimizer": init["optimizer"], "optimizer_state": init["optimizer_state"],
                               "trainable_dtypes": grads["trainable_dtypes"], "trainable_tensors": grads["trainable_tensors"], "tensors_without_gradient": grads["tensors_without_gradient"], "nonfinite_gradient_tensors": grads["nonfinite_gradient_tensors"],
                               "realised_over_intended_min_max": [min(ratios), max(ratios)], "normalizer_tensors_differing_from_base": [k for k in diff if k.split(".")[0] in ("observation", "action") and "images" not in k],
                               "tensors_changed_from_base": int(sum(not bool((a[k] == b[k]).all()) for k in a)), "tensors_total": len(a), "goal_first_layer_new_columns_changed": bool((a["model.goal_pathway.inp.weight"][:, 7:24] != b["model.goal_pathway.inp.weight"][:, 7:24]).any()),
                               "training_inputs": json.loads((run / "f035_training_inputs.json").read_text()), "runtime": json.loads((run / "f035_runtime.json").read_text()),
                               "training_loss_logged": {"mean_first_5": float(np.mean([l[1] for l in losses[:5]])) if losses else None, "mean_last_10": float(np.mean([l[1] for l in losses[-10:]])) if losses else None, "points": len(losses)}}
    (P.DOCS / "training.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("state_contract_declared_and_stored", "goal_contract_declared_and_stored", "tensors_loaded_bit_exact", "realised_over_intended_min_max", "runtime", "training_loss_logged")} for k, v in out["models"].items()}, indent=1))


# ---------------------------------------------------------------------------------------------------------------- diag
def diag(model, per_episode=3, shift_m=0.04):
    """Open-loop interventions on held-out frames, same sampling noise within a comparison.
      destination  Skill B frames early in the transport: the destination (release pose and region) shifted by +-shift_m
                   along x and y -> the predicted hand displacement over the executed chunk should move the same way
      skill        Skill B frames with the one-hot set to reach_to_grasp, and Skill A frames (F028 held-out set) with the
                   one-hot set to place -> size of the change in the predicted chunk"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import v2_f028_goal as G
    policy, pre, post = load(ROOT / P.CKPT[model])

    def disp(c):
        return c[:K.EXEC_CHUNK, :3].clip(-1, 1).sum(0) * K.ARM_SCALE[0]

    def frames(ds, side, ts):
        starts = np.concatenate([[0], np.cumsum([e["steps"] for e in side])])
        return [int(starts[i] + t) for i in range(len(side)) for t in ts if t < side[i]["steps"]]

    b = LeRobotDataset(OFFLINE_REPO, root=OFFLINE)
    a_root = ROOT / "traces/v2/f028/lerobot/heldout30"
    a = LeRobotDataset("v2/f028_heldout30", root=a_root)
    dest, flip_b, flip_a = [], [], []
    for i in frames(b, json.loads((OFFLINE / "meta" / "f035_source.json").read_text())["episodes"], [4, 12, 20][:per_episode]):
        obs = {k: v for k, v in b[i].items() if k.startswith("observation.") or k == "task"}
        c0 = G.predict_chunk(policy, pre, post, obs, seed=i)
        for ax in (0, 1):
            for sg in (1.0, -1.0):
                o = dict(obs)
                g = obs[G.GOAL_KEY].clone()
                g[1 + ax] += sg * shift_m
                g[12 + ax] += sg * shift_m
                o[G.GOAL_KEY] = g
                d = disp(G.predict_chunk(policy, pre, post, o, seed=i)) - disp(c0)
                dest.append({"axis": ax, "sign": sg, "response_m": float(sg * d[ax]), "off_axis_m": float(abs(d[1 - ax]))})
        o = dict(obs)
        g = obs[G.GOAL_KEY].clone()
        g[16:] = 0
        g[16] = 1
        o[G.GOAL_KEY] = g
        c1 = G.predict_chunk(policy, pre, post, o, seed=i)
        flip_b.append({"hand_displacement_change_m": float(np.linalg.norm(disp(c1) - disp(c0))), "gripper_sign_changes": int((np.sign(c1[:K.EXEC_CHUNK, 6]) != np.sign(c0[:K.EXEC_CHUNK, 6])).sum())})
    for i in frames(a, json.loads((a_root / "meta" / "f028_source.json").read_text())["episodes"], [4, 20, 40][:per_episode]):
        obs = {k: v for k, v in a[i].items() if k.startswith("observation.") or k == "task"}
        c0 = G.predict_chunk(policy, pre, post, obs, seed=i)
        o = dict(obs)
        g = obs[G.GOAL_KEY].clone()
        g[16:] = 0
        g[18] = 1
        o[G.GOAL_KEY] = g
        c1 = G.predict_chunk(policy, pre, post, o, seed=i)
        flip_a.append({"hand_displacement_change_m": float(np.linalg.norm(disp(c1) - disp(c0))), "gripper_sign_changes": int((np.sign(c1[:K.EXEC_CHUNK, 6]) != np.sign(c0[:K.EXEC_CHUNK, 6])).sum())})

    def flip(rows):
        return {"frames": len(rows), "median_hand_displacement_change_m": float(np.median([r["hand_displacement_change_m"] for r in rows])), "frames_with_any_gripper_sign_change": int(sum(r["gripper_sign_changes"] > 0 for r in rows))}
    res = {"model": model, "destination_shift_m": shift_m, "destination": {"comparisons": len(dest), "correct_sign_fraction": float(np.mean([r["response_m"] > 0 for r in dest])), "median_response_m": float(np.median([r["response_m"] for r in dest])),
                                                                           "median_off_axis_m": float(np.median([r["off_axis_m"] for r in dest]))},
           "skill_flip_on_skill_b_frames": flip(flip_b), "skill_flip_on_skill_a_frames": flip(flip_a)}
    (P.TRACES / "diag").mkdir(parents=True, exist_ok=True)
    (P.TRACES / "diag" / f"{model}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "export":
        export(a[0], int(a[1]), int(a[2]))
    elif cmd == "merge":
        merge()
    elif cmd == "datacheck":
        datacheck()
    elif cmd == "contract":
        contract()
    elif cmd == "train":
        train(a[0], smoke="smoke" in a[1:])
    elif cmd == "report":
        report()
    elif cmd == "diag":
        diag(a[0])
    elif cmd == "serve":
        serve(a[0])
    else:
        sys.exit(__doc__)
