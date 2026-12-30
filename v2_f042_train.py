#!/usr/bin/env python3
"""V2-F042 training side (training environment's Python): the push skill (Skill C) as its own checkpoint, fine-tuned from
the frozen joint_s1000 on push demonstrations only. Skills A and B are not retrained: joint_s1000 is only read.

  python v2_f042_train.py export <shard> <nshards>     push demonstrations -> LeRobot shards (F035's exporter loop)
  python v2_f042_train.py merge                        shards -> one training set; normalization statistics are F035's merged set's
  python v2_f042_train.py train [smoke]                fine-tuning (model, goal pathway, contracts: F035's / F038's)

The checkpoint is served by F035's server (v2_f035_train.py serve), unchanged."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_f028_skill as K  # noqa: E402
import v2_f033_norm as N  # noqa: E402
import v2_f035_skill as K35  # noqa: E402
import v2_f035_train as T35  # noqa: E402
import v2_f042_bench as P  # noqa: E402

TRACES = ROOT / "traces/v2/f042"
LR, DEMOS = TRACES / "lerobot_v2", TRACES / "demos_v2"                   # goal encoding v2 (v1: lerobot/, demos/, f042_push_s1000 - kept, not used)
MERGED, REPO = LR / "push_train", "v2/f042_push2_train"
INIT = ROOT / "traces/v2/train/f038_joint_s1000/checkpoints/last/pretrained_model"
OUT = ROOT / "traces/v2/train/f042_push2_s1000"
TRAINING = {"steps": 4000, "batch_size": 16, "optimizer_lr": 5e-5, "scheduler_warmup_steps": 200, "seed": 1000, "initialization": "frozen joint_s1000, weights loaded bit-exactly; new AdamW state",
            "data": "push demonstrations only (no replay): the checkpoint is used for Skill C alone", "checkpoint_used": "final"}


def stored():
    """Every stored (successful, valid) push demonstration, in a fixed order: (object, seed)."""
    out = []
    for d in sorted(DEMOS.iterdir()):
        for f in sorted(d.glob("seed_*.json")):
            m = json.loads(f.read_text())
            if m["stored"]:
                out.append((d.name, m["seed"]))
    return out


def export(shard, nshards):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import v2_f028_goal as G
    ids = stored()
    ids = ids[shard * len(ids) // nshards:(shard + 1) * len(ids) // nshards]
    root = LR / f"train_{shard}"
    assert not root.exists(), "output exists: not overwritten"
    ds = LeRobotDataset.create(repo_id=f"v2/f042_v2_train_{shard}", fps=K.FPS, features=G.features(), root=root, robot_type="PandaOmron", use_videos=True)
    eps = []
    for obj, seed in ids:
        meta = json.loads((DEMOS / obj / f"seed_{seed}.json").read_text())
        z = np.load(DEMOS / obj / f"seed_{seed}.npz")
        for t in range(len(z["action"])):
            fr = {key: z[f"image.{cam}"][t] for cam, key in K.CAMERAS.items()}
            fr.update({"observation.state": z["state"][t], G.GOAL_KEY: z["goal"][t], "action": z["action"][t], "sim_time": np.array([z["sim_time"][t]], np.float32), "task": meta["instruction"]})
            ds.add_frame(fr)
        ds.save_episode()
        eps.append({"episode_index": len(eps), "seed": seed, "object": obj, "steps": int(len(z["action"])), "skill": meta["skill"], "push": meta["push"]})
    ds.finalize()
    (root / "meta" / "f042_source.json").write_text(json.dumps({"episodes": eps}, indent=1))
    print(json.dumps({"dataset": str(root), "episodes": len(eps), "frames": sum(e["steps"] for e in eps)}))


def merge():
    """The shards as one training set. Statistics of state, action and goal are replaced by those of F035's merged set
    (F028's, state floor and goal floor applied), so the normalizers of the starting checkpoint stay valid."""
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    shards = sorted(LR.glob("train_*"), key=lambda p: int(p.name.split("_")[-1]))
    assert shards and not MERGED.exists(), "no shards, or the output exists"
    aggregate_datasets(repo_ids=[f"v2/f042_v2_{p.name}" for p in shards], roots=shards, aggr_repo_id=REPO, aggr_root=MERGED)
    out = LeRobotDataset(REPO, root=MERGED)
    eps = [e for p in shards for e in json.loads((p / "meta" / "f042_source.json").read_text())["episodes"]]
    st, ref = json.loads((MERGED / "meta" / "stats.json").read_text()), json.loads((T35.MERGED / "meta" / "stats.json").read_text())
    (MERGED / "meta" / "stats_own.json").write_text(json.dumps(st))
    for k in T35.NORMALIZED:
        st[k] = json.loads(json.dumps(ref[k]))
    (MERGED / "meta" / "stats.json").write_text(json.dumps(st))
    g = np.asarray(out.hf_dataset.with_format("numpy")["observation.goal"])
    rec = {"dataset": str(MERGED.relative_to(ROOT)), "episodes": out.num_episodes, "frames": len(out), "by_object": {o: sum(e["object"] == o for e in eps) for o in sorted({e["object"] for e in eps})},
           "checks": {"episodes": out.num_episodes == len(eps), "frames": len(out) == sum(e["steps"] for e in eps), "one_hot": bool((g[:, 16 + K.SKILLS.index(P.PUSH_ONEHOT)] == 1).all()), "flags": bool((g[:, [0, 7, 11]] == 1).all())},
           "statistics": "state, action, goal: F035's merged set (F028's + state floor + goal floor)", "training": TRAINING}
    rec["ok"] = all(rec["checks"].values())
    (MERGED / "meta" / "f042_merge.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    assert rec["ok"]


def train(smoke=False):
    """v2_f035_train.train's procedure with the push set and joint_s1000 as the starting checkpoint."""
    import lerobot.scripts.lerobot_train as LT
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from safetensors import safe_open
    from safetensors.torch import load_model
    import v2_f016_fp32 as F16
    import v2_f028_goal as G
    T = TRAINING
    steps = 30 if smoke else T["steps"]
    out_dir = Path(str(OUT) + ("_smoke" if smoke else ""))
    assert not out_dir.exists(), "the output directory exists: not overwritten"
    original = LT.make_optimizer_and_scheduler
    _, floored = T35.goal_stds()

    def patched(cfg, policy):
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stats = LeRobotDatasetMetadata(cfg.dataset.repo_id, root=cfg.dataset.root).stats
        assert np.array_equal(np.asarray(stats[N.STATE_KEY]["std"], np.float32), N.corrected_std(np.asarray(T35.f028_stats()[N.STATE_KEY]["std"], np.float32))), "the training statistics are not the corrected state contract"
        assert np.array_equal(np.asarray(stats[G.GOAL_KEY]["std"], np.float32), floored), "the training statistics are not the floored goal contract"
        new = G.install_goal_pathway(policy, "expert", stats[G.GOAL_KEY])
        report = F16.cast_trainable_to_fp32(policy)
        missing, unexpected = load_model(policy, str(INIT / "model.safetensors"), strict=False)
        assert not unexpected and not missing, (missing, unexpected)
        sd, n = {**dict(policy.named_parameters()), **dict(policy.named_buffers())}, 0
        with safe_open(str(INIT / "model.safetensors"), "pt") as f:
            for k in f.keys():
                if k in sd:
                    t = f.get_tensor(k)
                    assert sd[k].dtype == t.dtype and bool((sd[k].detach().cpu() == t).all()), k
                    n += 1
        assert np.array_equal(policy.model.goal_pathway.std.detach().cpu().numpy().astype(np.float32), floored), "joint_s1000 is expected to store the floored goal contract"
        opt, sched = original(cfg, policy)
        report.update({"mode": "expert", "initialized_from": str(INIT.relative_to(ROOT)), "init_model_sha256": T35.sha(INIT / "model.safetensors"), "tensors_loaded_bit_exact": n, "goal_pathway_parameters": new, "optimizer_state": "new AdamW state",
                       "steps": steps, "training": T})
        (out / "f028_goal.json").write_text(json.dumps({"mode": "expert"}))
        (out / T35.STATE_MARKER).write_text(json.dumps({"normalization": N.CORRECTED, "state_std_floor": N.floors().tolist(), "statistics": "F028 training set"}))
        (out / T35.GOAL_MARKER).write_text(json.dumps({"goal_normalization": K35.GOAL_FLOORED, "goal_std_floor": K35.GOAL_STD_FLOOR.tolist(), "statistics": "F028 training set"}))
        (out / "f042_init.json").write_text(json.dumps(report, indent=1))
        print("F042:", json.dumps({"loaded": n, "steps": steps}), flush=True)
        return opt, sched

    LT.make_optimizer_and_scheduler = patched
    sys.argv = ["lerobot-train", "--policy.path=lerobot/smolvla_base", "--policy.push_to_hub=false", f"--dataset.repo_id={REPO}", f"--dataset.root={MERGED}",
                f"--steps={steps}", f"--batch_size={T['batch_size']}", f"--save_freq={steps}", f"--log_freq={min(100, steps // 2)}", "--num_workers=6", f"--seed={T['seed']}",
                f"--policy.optimizer_lr={T['optimizer_lr']}", f"--policy.scheduler_warmup_steps={T['scheduler_warmup_steps']}", f"--policy.scheduler_decay_steps={steps}", f"--output_dir={out_dir}"]
    t0 = time.time()
    LT.main()
    (out_dir / "f042_runtime.json").write_text(json.dumps({"wall_s": time.time() - t0, "steps": steps}))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "export":
        export(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "merge":
        merge()
    elif cmd == "train":
        train(smoke="smoke" in sys.argv[2:])
    else:
        sys.exit(__doc__)
