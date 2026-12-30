#!/usr/bin/env python3
"""F038 training side (training environment's Python). Part A: the joint multi-task baseline - one SmolVLA trained from
the pretrained checkpoint on F035's merged two-skill set in a single run. Part B: the grasp selector (a small MLP).

  python v2_f038_train.py train <s1000|s2000> [smoke]     joint training (model, goal pathway, float32 correction: F028's; contracts: F035's)
  python v2_f038_train.py report                          docs/v2_f038/training.json
  python v2_f038_train.py selector                        docs/v2_f038/selector.json (weights, training record)

No file of an earlier feature is written; the frozen F035 checkpoints are only read (never by the joint run)."""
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
import v2_f038_study as P  # noqa: E402


def train(start, smoke=False):
    """F028's from-pretrained training (v2_f028_goal.train) on F035's merged set with F035's normalization contracts."""
    import lerobot.scripts.lerobot_train as LT
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    import v2_f016_fp32 as F16
    import v2_f028_goal as G
    T = P.JOINT
    steps = 30 if smoke else T["steps"]
    out_dir = ROOT / "traces/v2/train" / (f"f038_smoke_joint_{start}" if smoke else f"f038_joint_{start}")
    assert not out_dir.exists(), "the output directory exists: not overwritten"
    original = LT.make_optimizer_and_scheduler
    _, floored = T35.goal_stds()
    seen = {"calls": 0, "finite": True, "frames_by_skill": {}}

    def patched(cfg, policy):
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stats = LeRobotDatasetMetadata(cfg.dataset.repo_id, root=cfg.dataset.root).stats
        assert np.array_equal(np.asarray(stats[N.STATE_KEY]["std"], np.float32), N.corrected_std(np.asarray(T35.f028_stats()[N.STATE_KEY]["std"], np.float32))), "the training statistics are not the corrected state contract"
        assert np.array_equal(np.asarray(stats[G.GOAL_KEY]["std"], np.float32), floored), "the training statistics are not the floored goal contract"
        new = G.install_goal_pathway(policy, "expert", stats[G.GOAL_KEY])
        assert np.array_equal(policy.model.goal_pathway.std.detach().cpu().numpy().astype(np.float32), floored)
        report = F16.cast_trainable_to_fp32(policy)
        opt, sched = original(cfg, policy)
        in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
        report.update({"mode": "expert", "initialized_from": "lerobot/smolvla_base (pretrained; no project checkpoint loaded)", "goal_pathway_parameters": new,
                       "goal_pathway_in_optimizer": all(id(p) in in_opt for nme, p in policy.named_parameters() if "goal_pathway" in nme),
                       "trainable_not_in_optimizer": [nme for nme, p in policy.named_parameters() if p.requires_grad and id(p) not in in_opt],
                       "optimizer": {"class": type(opt).__name__, "lr": [g["lr"] for g in opt.param_groups], "betas": [list(g["betas"]) for g in opt.param_groups], "weight_decay": [g["weight_decay"] for g in opt.param_groups],
                                     "scheduler": type(sched).__name__ if sched is not None else None}, "steps": steps})
        (out / "f028_goal.json").write_text(json.dumps({"mode": "expert"}))       # read by F028's loader
        (out / T35.STATE_MARKER).write_text(json.dumps({"normalization": N.CORRECTED, "state_std_floor": N.floors().tolist(), "statistics": "F028 training set"}))
        (out / T35.GOAL_MARKER).write_text(json.dumps({"goal_normalization": K35.GOAL_FLOORED, "goal_std_floor": K35.GOAL_STD_FLOOR.tolist(), "statistics": "F028 training set"}))
        (out / "f038_init.json").write_text(json.dumps(report, indent=1))
        F16.install_update_probe(opt, policy, out / "f038_update_probe.jsonl")
        first = {"done": False}

        def grad_hook(o, args, kwargs):
            if not first["done"]:
                first["done"] = True
                (out / "f038_first_step_gradients.json").write_text(json.dumps(G.gradient_report(policy), indent=1))
        opt.register_step_pre_hook(grad_hook)
        forward = policy.forward

        def watched(batch, *a, **k):                                    # read-only: which skill each training frame belongs to
            g = batch[G.GOAL_KEY].detach().reshape(-1, K.GOAL_DIM).float()
            seen["calls"] += 1
            seen["finite"] &= bool(torch.isfinite(batch[N.STATE_KEY]).all() and torch.isfinite(g).all())
            for i in g[:, 16:].argmax(1).tolist():
                seen["frames_by_skill"][K.SKILLS[i]] = seen["frames_by_skill"].get(K.SKILLS[i], 0) + 1
            return forward(batch, *a, **k)
        policy.forward = watched
        print("F038:", json.dumps({"start": start, "new": new, "cast": report["cast_tensors"], "steps": steps}), flush=True)
        return opt, sched

    LT.make_optimizer_and_scheduler = patched
    sys.argv = ["lerobot-train", "--policy.path=lerobot/smolvla_base", "--policy.push_to_hub=false", f"--dataset.repo_id={T35.REPO}", f"--dataset.root={T35.MERGED}",
                f"--steps={steps}", f"--batch_size={T['batch_size']}", f"--save_freq={steps if smoke else T['save_freq']}", f"--log_freq={min(100, steps // 2)}", "--num_workers=6", f"--seed={int(start[1:])}",
                f"--policy.optimizer_lr={T['optimizer_lr']}", f"--policy.scheduler_warmup_steps={T['scheduler_warmup_steps']}", f"--policy.scheduler_decay_steps={steps}", f"--output_dir={out_dir}"]
    t0 = time.time()
    LT.main()
    (out_dir / "f038_training_inputs.json").write_text(json.dumps({"forward_calls": seen["calls"], "inputs_finite": seen["finite"], "frames_by_skill": seen["frames_by_skill"]}, indent=1))
    (out_dir / "f038_runtime.json").write_text(json.dumps({"wall_s": time.time() - t0, "steps": steps}))


def report():
    import v2_f034_train as T34
    out = {"feature": "V2-F038", "joint_recipe": P.JOINT, "staged_lineage": P.STAGED_LINEAGE, "models": {}}
    for name, p in list(P.JOINT_MODELS.items()) + [(f"smoke_{s}", f"traces/v2/train/f038_smoke_joint_{s}/checkpoints/last/pretrained_model") for s in P.SEEDS]:
        if not (ROOT / p / "model.safetensors").exists():
            continue
        run = (ROOT / p).parents[2]
        init, grads = json.loads((run / "f038_init.json").read_text()), json.loads((run / "f038_first_step_gradients.json").read_text())
        probe = [json.loads(l) for l in (run / "f038_update_probe.jsonl").read_text().splitlines()]
        ratios = [g["realised_over_intended"] for r in probe for g in r["groups"].values()]
        log = run.parent / (run.name + ".log")
        losses = [float(x) for x in re.findall(r"step:\S+ .*? loss:(\S+) grdn:", log.read_text())] if log.exists() else []
        out["models"][name] = {"checkpoint": p, "model_sha256": T35.sha(ROOT / p / "model.safetensors"), "state_contract_declared_and_stored": list(T34.declared(ROOT / p)), "goal_contract_declared_and_stored": list(T35.goal_declared(ROOT / p)),
                               "initialized_from": init["initialized_from"], "trainable_not_in_optimizer": init["trainable_not_in_optimizer"], "goal_pathway_in_optimizer": init["goal_pathway_in_optimizer"], "optimizer": init["optimizer"],
                               "trainable_dtypes": grads["trainable_dtypes"], "trainable_tensors": grads["trainable_tensors"], "tensors_without_gradient": grads["tensors_without_gradient"], "nonfinite_gradient_tensors": grads["nonfinite_gradient_tensors"],
                               "realised_over_intended_min_max": [min(ratios), max(ratios)] if ratios else None, "training_inputs": json.loads((run / "f038_training_inputs.json").read_text()) if (run / "f038_training_inputs.json").exists() else None,
                               "runtime": json.loads((run / "f038_runtime.json").read_text()) if (run / "f038_runtime.json").exists() else None,
                               "saved_checkpoints": sorted(d.name for d in (run / "checkpoints").iterdir() if d.name != "last"),
                               "training_loss_logged": {"points": len(losses), "at_steps": {str(100 * (i + 1)): losses[i] for i in (0, 9, 29, 59, 79, 159, 239, 319) if i < len(losses)}}}
    (P.DOCS / "training.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("state_contract_declared_and_stored", "goal_contract_declared_and_stored", "realised_over_intended_min_max", "runtime", "training_loss_logged", "saved_checkpoints")} for k, v in out["models"].items()}, indent=1))


# ---------------------------------------------------------------------------------------------------------------- selector
def selector_data(model):
    """Candidates of the selector tasks with features and every label kind. One row per (task, face)."""
    tasks = json.loads((P.TRACES / "tasks" / "selector.json").read_text())
    reset = {r["seed"]: r["reset"] for r in P._jsonl("survey/pool_*.jsonl") if r["valid"]}
    pol = {r["id"]: r for r in P._jsonl(f"labels/policy_{model}_*.jsonl")}
    scr = {r["id"]: r for r in P._jsonl("labels/scripted_selector_*.jsonl")}
    rows = []
    for t in tasks:
        for face in t["faces"]:
            f, pf, sf = str(face), pol[t["id"]]["faces"][str(face)], scr[t["id"]]["faces"][str(face)]
            a_ok = bool(pf.get("skill_a", {}).get("stable_grasp"))
            rows.append({"id": t["id"], "seed": t["seed"], "face": face, "default": face == t["default_face"], "split": t["split"], "hard": t["hard"], "x": P.feature_vector(reset[t["seed"]], face, t["destination"]).tolist(),
                         "grasp_yaw": reset[t["seed"]]["grasp"][f]["yaw"], "dest_yaw": t["destination"]["yaw"],
                         "label_scripted_grasp": bool(sf.get("skill_a", {}).get("stable_grasp")), "label_learned_grasp": a_ok,
                         "label_geometric_margin_rad": t["plans"][f]["min_joint_margin_rad"], "label_geometric_feasible": P._feas(t["plans"][f]), "label_scripted_placement": bool(sf.get("skill_b", {}).get("success")),
                         "scripted_failure": None if sf.get("skill_b", {}).get("success") else (sf.get("skill_b", {}).get("reason") or ("Skill A: " + str(sf.get("skill_a", {}).get("stop")))),
                         "label_end_to_end": bool(a_ok and pf["b"]["success"]), "learned_failure": None if (a_ok and pf["b"]["success"]) else (pf["b"]["reason"] if a_ok else "Skill A: " + str(pf["skill_a"]["stop"] or "no stable grasp"))})
    return rows


def _auc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if not y.any() or y.all():
        return None
    order = np.argsort(s)
    rank = np.empty(len(s))
    rank[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                             # midranks for ties
        m = s == v
        rank[m] = rank[m].mean()
    return float((rank[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def candidate_metrics(s, y, ids):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    acc = s >= P.ACCEPT
    pairs = {}
    for i, k in enumerate(ids):
        pairs.setdefault(k, []).append(i)
    one = [v for v in pairs.values() if len(v) == 2 and y[v[0]] != y[v[1]]]
    return {"candidates": len(y), "successes": int(y.sum()), "auc": _auc(s, y), "accuracy": float((acc == y).mean()), "false_acceptance": int((acc & ~y).sum()), "false_rejection": int((~acc & y).sum()),
            "failures": int((~y).sum()), "ranking_tasks_with_one_successful_candidate": len(one), "ranking_correct": int(sum(s[v[0]] > s[v[1]] if y[v[0]] else s[v[1]] > s[v[0]] for v in one))}


def fit(X, y, Xv, yv, ablate, seed):
    import torch
    torch.manual_seed(seed)
    X, Xv = torch.tensor(X, dtype=torch.float32), torch.tensor(Xv, dtype=torch.float32)
    if ablate:
        X[:, P.GOAL_FEATURES], Xv[:, P.GOAL_FEATURES] = 0.0, 0.0
    y, yv = torch.tensor(y, dtype=torch.float32), torch.tensor(yv, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    w = torch.where(y > 0.5, 0.5 / y.sum().clamp(min=1), 0.5 / (1 - y).sum().clamp(min=1))                 # equal total weight per class
    wv = torch.where(yv > 0.5, 0.5 / yv.sum().clamp(min=1), 0.5 / (1 - yv).sum().clamp(min=1))
    best, state, since, curve = float("inf"), None, 0, []
    for epoch in range(400):
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(net(X)[:, 0], y, reduction="none") * w).sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            v = float((torch.nn.functional.binary_cross_entropy_with_logits(net(Xv)[:, 0], yv, reduction="none") * wv).sum())
        curve.append([float(loss), v])
        if v < best - 1e-6:
            best, state, since = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            since += 1
            if since >= 40:
                break
    net.load_state_dict(state)
    layers = [m for m in net if isinstance(m, torch.nn.Linear)]
    return [[l.weight.detach().numpy().tolist(), l.bias.detach().numpy().tolist()] for l in layers], {"epochs_run": len(curve), "best_validation_loss": best, "final_train_loss": curve[-1][0]}


def selector():
    """One selector per execution checkpoint (and its goal-ablated control and single-threshold references), trained on
    that checkpoint's end-to-end outcomes on the selector tasks. Validation scenes choose the stopping epoch only."""
    out = {"feature": "V2-F038", "spec": P.SELECTOR, "features": P.FEATURES, "accept": P.ACCEPT, "models": {}}
    for s in P.SEEDS:
        model = f"f035_{s}"
        rows = selector_data(model)
        tr, va = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "validation"]
        X, y = np.array([r["x"] for r in tr]), np.array([r["label_end_to_end"] for r in tr], float)
        Xv, yv = np.array([r["x"] for r in va]), np.array([r["label_end_to_end"] for r in va], float)
        mean, std = X.mean(0), np.maximum(X.std(0), 1e-6)
        res = {}
        for name, ablate in (("learned", False), ("goal_ablated", True)):
            members, logs = zip(*[fit((X - mean) / std, y, (Xv - mean) / std, yv, ablate, 380 + i) for i in range(5)])
            sel = {"mean": mean.tolist(), "std": std.tolist(), "goal_ablated": ablate, "members": list(members)}
            res[name] = {"selector": sel, "fit": list(logs), "train": candidate_metrics(P.score(sel, X), y, [r["id"] for r in tr]), "validation": candidate_metrics(P.score(sel, Xv), yv, [r["id"] for r in va])}
        pos = [r for r in tr if r["label_end_to_end"]]
        for name, key in (("single_threshold", lambda r: r["grasp_yaw"] + r["dest_yaw"]), ("single_threshold_goal_blind", lambda r: r["grasp_yaw"])):
            c = float(np.arctan2(np.mean([np.sin(key(r)) for r in pos]), np.mean([np.cos(key(r)) for r in pos])))
            st = P.stump_fit(P.wrap([key(r) - c for r in tr]), y)
            st["centre"] = c
            pv = P.stump_score(st, [key(r) for r in va])
            res[name] = {"stump": st, "validation": candidate_metrics(pv, yv, [r["id"] for r in va])}
        lab = lambda rs: {"candidates": len(rs), "scripted_grasp": sum(r["label_scripted_grasp"] for r in rs), "learned_grasp": sum(r["label_learned_grasp"] for r in rs), "geometric_feasible": sum(r["label_geometric_feasible"] for r in rs),   # noqa: E731
                          "scripted_placement": sum(r["label_scripted_placement"] for r in rs), "end_to_end": sum(r["label_end_to_end"] for r in rs),
                          "geometric_feasible_but_end_to_end_failure": sum(r["label_geometric_feasible"] and not r["label_end_to_end"] for r in rs), "geometric_infeasible_but_end_to_end_success": sum(not r["label_geometric_feasible"] and r["label_end_to_end"] for r in rs),
                          "scripted_success_but_end_to_end_failure": sum(r["label_scripted_placement"] and not r["label_end_to_end"] for r in rs), "scripted_failure_but_end_to_end_success": sum(not r["label_scripted_placement"] and r["label_end_to_end"] for r in rs),
                          "learned_failure_reasons": P.C._stops([r["learned_failure"] for r in rs]), "scripted_failure_reasons": P.C._stops([r["scripted_failure"] for r in rs])}
        res["dataset"] = {"train": lab(tr), "validation": lab(va), "tasks": len({r["id"] for r in rows}), "scenes": len({r["seed"] for r in rows})}
        out["models"][s] = res
    f = P.DOCS / "selector.json"
    assert not f.exists(), "the selector is frozen"
    f.write_text(json.dumps(out) + "\n")
    print(json.dumps({s: {"dataset": {k: {a: v[a] for a in ("candidates", "end_to_end", "geometric_feasible", "scripted_placement")} for k, v in r["dataset"].items() if isinstance(v, dict)},
                          **{n: r[n]["validation"] for n in ("learned", "goal_ablated", "single_threshold", "single_threshold_goal_blind")}} for s, r in out["models"].items()}, indent=1))


if __name__ == "__main__":
    cmd, a = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "train":
        train(a[0], "smoke" in a[1:])
    elif cmd == "report":
        report()
    elif cmd == "selector":
        selector()
    else:
        sys.exit(__doc__)
