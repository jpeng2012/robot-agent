#!/usr/bin/env python3
"""V2-F066 training side (training environment's Python). Model, goal pathway, float32 correction, normalization
contracts, optimizer and loss are F035's / F038's / F042's, unchanged. Nothing of an earlier feature is written.

  python v2_f066_train.py export <B|C>        the arm's selected takeover segments -> a LeRobot shard (F035's exporter loop)
  python v2_f066_train.py merge               F035's merged training set + both shards -> one set; each arm trains on a list of its episodes
  python v2_f066_train.py train <B|C> [smoke] fine-tuning from the frozen joint_s1000 (F042's procedure)
  python v2_f066_train.py offline <name=checkpoint> [...]   action error on development segments (policy-reached and expert-reached states)
  python v2_f066_train.py report              docs/v2_f066/training.json

CHUNK LABELS. A segment is stored as one episode: row t is the observation before the scripted expert's action t, the
expert acting in closed loop from the switch state. The training target of a frame is therefore the expert's own next
actions from that frame's state, in order; where the segment ends before CHUNK actions, LeRobot marks the remainder as
padding and SmolVLA's loss ignores it (action_is_pad). No single action is repeated to fill a chunk."""
import json
import re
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
import v2_f066_study as S  # noqa: E402

LR = S.TRACES / "lerobot"
MERGED, REPO = LR / "train", "v2/f066_train"
PREFIX = {"B": "expert", "C": "policy"}
INIT = ROOT / S.INIT
DEV = {"policy_states": S.TRACES / "pilot" / "takeover" / "policy", "expert_states": S.TRACES / "pilot" / "takeover" / "expert"}


def export(arm):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import v2_f028_goal as G
    src, root = S.TRACES / "collect" / PREFIX[arm], LR / f"segments_{arm}"
    assert not root.exists(), "output exists: not overwritten"
    ds = LeRobotDataset.create(repo_id=f"v2/f066_segments_{arm}", fps=K.FPS, features=G.features(), root=root, robot_type="PandaOmron", use_videos=True)
    eps = []
    for obj, seed in json.loads((S.DOCS / "selection.json").read_text())["scenes"]:
        meta, z = json.loads((src / f"{obj}_{seed}.json").read_text()), np.load(src / f"{obj}_{seed}.npz")
        assert meta["prefix"] == PREFIX[arm] and meta["switch_reached"] and bool((np.diff(z["t"]) == 1).all()) and int(z["t"][0]) == meta["switch"]["step"]
        for t in range(len(z["action"])):
            fr = {key: z[f"image.{cam}"][t] for cam, key in K.CAMERAS.items()}
            fr.update({"observation.state": z["state"][t], G.GOAL_KEY: z["goal"][t], "action": z["action"][t], "sim_time": np.array([z["sim_time"][t]], np.float32), "task": meta["instruction"]})
            ds.add_frame(fr)
        ds.save_episode()
        eps.append({"episode_index": len(eps), "seed": seed, "object": obj, "steps": int(len(z["action"])), "skill": meta["skill_onehot"], "switch_step": meta["switch"]["step"], "origin": f"f066_{PREFIX[arm]}_state"})
    ds.finalize()
    (root / "meta" / "f066_source.json").write_text(json.dumps({"episodes": eps}, indent=1))
    print(json.dumps({"dataset": str(root), "episodes": len(eps), "frames": sum(e["steps"] for e in eps)}))


def merge():
    """F035's merged set, then the B shard, then the C shard, by LeRobot's aggregate. Statistics of state, action and
    goal are F035's merged set's, so the normalizers of the starting checkpoint stay valid. Each arm's episode list:
    every third episode of F035's set (the same for both arms) and all of the arm's own segments."""
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    parts = [(T35.MERGED, T35.REPO), (LR / "segments_B", "v2/f066_segments_B"), (LR / "segments_C", "v2/f066_segments_C")]
    assert not MERGED.exists(), "the output exists"
    aggregate_datasets(repo_ids=[r for _, r in parts], roots=[p for p, _ in parts], aggr_repo_id=REPO, aggr_root=MERGED)
    out = LeRobotDataset(REPO, root=MERGED)
    hf = out.hf_dataset.with_format("numpy")
    n0 = LeRobotDataset(T35.REPO, root=T35.MERGED).num_episodes
    side = {a: json.loads((LR / f"segments_{a}" / "meta" / "f066_source.json").read_text())["episodes"] for a in "BC"}
    first = {"B": n0, "C": n0 + len(side["B"])}
    cat = {k: np.concatenate([np.asarray(LeRobotDataset(r, root=p).hf_dataset.with_format("numpy")[k]) for p, r in parts]) for k in T35.NORMALIZED}
    ep = np.asarray(hf["episode_index"]).reshape(-1)
    replay = [i for i in range(n0) if i % 3 == 0]
    lists = {a: replay + list(range(first[a], first[a] + len(side[a]))) for a in "BC"}
    frames = {a: {"replay": int(np.isin(ep, replay).sum()), "new": int(np.isin(ep, lists[a][len(replay):]).sum())} for a in "BC"}
    st, ref = json.loads((MERGED / "meta" / "stats.json").read_text()), json.loads((T35.MERGED / "meta" / "stats.json").read_text())
    (MERGED / "meta" / "stats_own.json").write_text(json.dumps(st))
    for k in T35.NORMALIZED:
        st[k] = json.loads(json.dumps(ref[k]))
    (MERGED / "meta" / "stats.json").write_text(json.dumps(st))
    g = np.asarray(hf["observation.goal"])
    new = ep >= n0
    checks = {"rows_equal_sources": all(bool(np.array_equal(np.asarray(hf[k]), cat[k])) for k in T35.NORMALIZED), "episodes": out.num_episodes == n0 + len(side["B"]) + len(side["C"]),
              "segment_lengths": all(int((ep == first[a] + e["episode_index"]).sum()) == e["steps"] for a in "BC" for e in side[a]),
              "new_goal_vectors_valid": all(K35.validate_goal(x) is not None for x in g[new][:: max(1, int(new.sum()) // 2000)]), "new_actions_in_range": bool(np.abs(np.asarray(hf["action"])[new]).max() <= 1.0)}
    rec = {"dataset": str(MERGED.relative_to(ROOT)), "episodes": out.num_episodes, "frames": len(out), "f035_episodes": n0, "episode_lists": lists, "frames_by_arm": frames,
           "new_frame_fraction": {a: frames[a]["new"] / (frames[a]["new"] + frames[a]["replay"]) for a in "BC"}, "checks": checks,
           "statistics": "state, action, goal: F035's merged set (F028's + state floor + goal floor)", "training": S.TRAINING, "ok": all(checks.values())}
    (MERGED / "meta" / "f066_merge.json").write_text(json.dumps(rec))
    print(json.dumps({k: v for k, v in rec.items() if k != "episode_lists"}, indent=1))
    assert rec["ok"], checks


def train(arm, smoke=False):
    """v2_f042_train.train's procedure (frozen joint_s1000 loaded bit-exactly, new AdamW state, F035's contracts) on the
    arm's episode list, with the predetermined checkpoints saved."""
    import lerobot.scripts.lerobot_train as LT
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from safetensors import safe_open
    from safetensors.torch import load_model
    import v2_f016_fp32 as F16
    import v2_f028_goal as G
    T = S.TRAINING
    steps = 30 if smoke else T["steps"]
    out_dir = Path(str(ROOT / S.RUN[arm]) + ("_smoke" if smoke else ""))
    assert not out_dir.exists(), "the output directory exists: not overwritten"
    episodes = json.loads((MERGED / "meta" / "f066_merge.json").read_text())["episode_lists"][arm]
    original = LT.make_optimizer_and_scheduler
    _, floored = T35.goal_stds()
    seen = {"calls": 0, "finite": True, "frames_by_skill": {}, "max_abs_action": 0.0, "padded_fraction_sum": 0.0}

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
        report.update({"arm": arm, "mode": "expert", "initialized_from": str(INIT.relative_to(ROOT)), "init_model_sha256": T35.sha(INIT / "model.safetensors"), "tensors_loaded_bit_exact": n, "goal_pathway_parameters": new,
                       "optimizer_state": "new AdamW state", "optimizer": {"class": type(opt).__name__, "lr": [g["lr"] for g in opt.param_groups], "weight_decay": [g["weight_decay"] for g in opt.param_groups],
                                                                           "scheduler": type(sched).__name__ if sched is not None else None},
                       "steps": steps, "episodes": len(episodes), "training": T})
        (out / "f028_goal.json").write_text(json.dumps({"mode": "expert"}))
        (out / T35.STATE_MARKER).write_text(json.dumps({"normalization": N.CORRECTED, "state_std_floor": N.floors().tolist(), "statistics": "F028 training set"}))
        (out / T35.GOAL_MARKER).write_text(json.dumps({"goal_normalization": K35.GOAL_FLOORED, "goal_std_floor": K35.GOAL_STD_FLOOR.tolist(), "statistics": "F028 training set"}))
        (out / "f066_init.json").write_text(json.dumps(report, indent=1))
        F16.install_update_probe(opt, policy, out / "f066_update_probe.jsonl")
        first = {"done": False}

        def grad_hook(o, args, kwargs):
            if not first["done"]:
                first["done"] = True
                (out / "f066_first_step_gradients.json").write_text(json.dumps(G.gradient_report(policy), indent=1))
        opt.register_step_pre_hook(grad_hook)
        forward = policy.forward

        def watched(batch, *a, **k):                                    # read-only: the inputs exactly as the model receives them
            g = batch[G.GOAL_KEY].detach().reshape(-1, K.GOAL_DIM).float()
            seen["calls"] += 1
            seen["finite"] &= bool(torch.isfinite(batch[N.STATE_KEY]).all() and torch.isfinite(g).all() and torch.isfinite(batch["action"]).all())
            seen["max_abs_action"] = max(seen["max_abs_action"], float(batch["action"].detach().abs().max()))
            if batch.get("action_is_pad") is not None:
                seen["padded_fraction_sum"] += float(batch["action_is_pad"].float().mean())
            for i in g[:, 16:].argmax(1).tolist():
                seen["frames_by_skill"][K.SKILLS[i]] = seen["frames_by_skill"].get(K.SKILLS[i], 0) + 1
            return forward(batch, *a, **k)
        policy.forward = watched
        print("F066:", json.dumps({"arm": arm, "loaded": n, "steps": steps, "episodes": len(episodes)}), flush=True)
        return opt, sched

    LT.make_optimizer_and_scheduler = patched
    sys.argv = ["lerobot-train", "--policy.path=lerobot/smolvla_base", "--policy.push_to_hub=false", f"--dataset.repo_id={REPO}", f"--dataset.root={MERGED}", "--dataset.episodes=[" + ",".join(map(str, episodes)) + "]",
                f"--steps={steps}", f"--batch_size={T['batch_size']}", f"--save_freq={steps if smoke else T['save_freq']}", f"--log_freq={min(100, steps // 2)}", "--num_workers=6", f"--seed={T['seed']}",
                f"--policy.optimizer_lr={T['optimizer_lr']}", f"--policy.scheduler_warmup_steps={T['scheduler_warmup_steps']}", f"--policy.scheduler_decay_steps={steps}", f"--output_dir={out_dir}"]
    t0 = time.time()
    LT.main()
    (out_dir / "f066_training_inputs.json").write_text(json.dumps({"forward_calls": seen["calls"], "inputs_finite": seen["finite"], "frames_by_skill": seen["frames_by_skill"], "max_abs_normalized_action": seen["max_abs_action"],
                                                                   "mean_padded_fraction_of_chunk": seen["padded_fraction_sum"] / max(1, seen["calls"])}, indent=1))
    (out_dir / "f066_runtime.json").write_text(json.dumps({"wall_s": time.time() - t0, "steps": steps}))


def offline(named):
    """Open-loop action error at the switch state of development segments (never training data): the model's chunk for
    the first observation against the scripted expert's own next actions from that state. Mean absolute error of the
    arm command (action units) over the labelled steps, and agreement of the gripper command's sign."""
    import torch
    import v2_f028_goal as G
    out = S.TRACES / "offline"
    out.mkdir(parents=True, exist_ok=True)
    segs = {k: [(json.loads(f.read_text()), f.with_suffix(".npz")) for f in sorted(d.glob("*_66????.json")) if f.with_suffix(".npz").exists()] for k, d in DEV.items()}
    for name, ck in named:
        policy, pre, post = T35.load(ROOT / ck)
        rec = {"checkpoint": ck}
        for k, rows in segs.items():
            e_arm, e_grip, e10, per_skill = [], [], [], {}
            for meta, fz in rows:
                z = np.load(fz)
                obs = {key: torch.from_numpy(z[f"image.{cam}"][0].copy()).permute(2, 0, 1).float() / 255.0 for cam, key in K.CAMERAS.items()}
                obs.update({"observation.state": torch.tensor(z["state"][0], dtype=torch.float32), G.GOAL_KEY: torch.tensor(z["goal"][0], dtype=torch.float32), "task": meta["instruction"]})
                c = G.predict_chunk(policy, pre, post, obs, seed=meta["seed"])
                n = min(len(z["action"]), K.CHUNK)
                a = np.abs(c[:n, :6].clip(-1, 1) - z["action"][:n, :6])
                e_arm.append(float(a.mean()))
                e10.append(float(a[:K.EXEC_CHUNK].mean()))
                e_grip.append(float((np.sign(c[:n, 6]) == np.sign(z["action"][:n, 6])).mean()))
                per_skill.setdefault(meta["skill_onehot"], []).append(e10[-1])
            rec[k] = {"segments": len(rows), "arm_abs_error_labelled_steps": float(np.mean(e_arm)), "arm_abs_error_executed_steps": float(np.mean(e10)), "gripper_sign_agreement": float(np.mean(e_grip)),
                      "executed_steps_by_skill": {s: float(np.mean(v)) for s, v in per_skill.items()}}
        (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
        print(name, json.dumps({k: v for k, v in rec.items() if k != "checkpoint"}), flush=True)
        del policy
        torch.cuda.empty_cache()


def report():
    out = {"feature": "V2-F066", "training": S.TRAINING, "merge": {k: v for k, v in json.loads((MERGED / "meta" / "f066_merge.json").read_text()).items() if k != "episode_lists"}, "arms": {}}
    for arm, run in S.RUN.items():
        run = ROOT / run
        if not (run / "f066_runtime.json").exists():
            continue
        log = run.parent / (run.name + ".log")
        txt = log.read_text() if log.exists() else ""
        loss, grdn = [float(x) for x in re.findall(r" loss:(\S+) grdn:", txt)], [float(x) for x in re.findall(r" grdn:(\S+) ", txt)]
        probe = [json.loads(l) for l in (run / "f066_update_probe.jsonl").read_text().splitlines()]
        ratios = [g["realised_over_intended"] for r in probe for g in r["groups"].values()]
        grads = json.loads((run / "f066_first_step_gradients.json").read_text())
        rt = json.loads((run / "f066_runtime.json").read_text())
        out["arms"][arm] = {"run": S.RUN[arm], "init": {k: v for k, v in json.loads((run / "f066_init.json").read_text()).items() if k in ("initialized_from", "init_model_sha256", "tensors_loaded_bit_exact", "optimizer", "optimizer_state", "steps", "episodes")},
                            "inputs": json.loads((run / "f066_training_inputs.json").read_text()), "runtime": rt, "steps_per_s": rt["steps"] / rt["wall_s"],
                            "loss_logged_every_100_steps": loss, "gradient_norm_logged_every_100_steps": grdn, "gradient_norm_max": max(grdn) if grdn else None,
                            "nonfinite_gradient_tensors": grads["nonfinite_gradient_tensors"], "tensors_without_gradient": grads["tensors_without_gradient"], "realised_over_intended_min_max": [min(ratios), max(ratios)] if ratios else None,
                            "checkpoints": {d.name: T35.sha(d / "pretrained_model" / "model.safetensors") for d in sorted((run / "checkpoints").iterdir()) if d.name != "last"},
                            "offline": {f.stem: json.loads(f.read_text()) for f in sorted((S.TRACES / "offline").glob(f"{arm}_*.json"))}}
    f = S.TRACES / "offline" / "A.json"
    if f.exists():
        out["frozen_baseline_offline"] = json.loads(f.read_text())
    (S.DOCS / "training.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({a: {k: v[k] for k in ("runtime", "steps_per_s", "gradient_norm_max", "realised_over_intended_min_max", "checkpoints")} for a, v in out["arms"].items()}, indent=1))


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "export":
        export(a[0])
    elif cmd == "merge":
        merge()
    elif cmd == "train":
        train(a[0], "smoke" in a[1:])
    elif cmd == "offline":
        offline([x.split("=", 1) for x in a])
    elif cmd == "report":
        report()
    else:
        sys.exit(__doc__)
