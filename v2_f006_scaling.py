#!/usr/bin/env python3
"""F006: data-scaling diagnosis of the SmolVLA extraction policy. Nested subsets of the frozen F004 dataset, open-loop
evaluation of one checkpoint per dataset size, and the summary against the F005 criterion. No simulation.

  <simulator env python> v2_f006_scaling.py subsets <out.json>                 nested 27 / 54 / 108 subsets (deterministic)
  <training env python>  v2_f006_scaling.py eval <size> <checkpoint> <out.json> open-loop metrics for one checkpoint
  <simulator env python> v2_f006_scaling.py summary <out.json>                  the three sizes side by side and the decision

Evaluation sets (same samples for every checkpoint):
  held_out_val   the planner's 11 extraction demonstrations on validation scenes (as F005)
  in_sample_27   11 training segments contained in every subset: in-sample for all three checkpoints
  outside_54     11 training segments outside the 54 subset: unseen by the 27 and 54 checkpoints, seen by the 108 one"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_dataset as DS  # noqa: E402
import v2_f005_diagnose as F5  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "traces/v2/lerobot/f004_extract108"
SUBSETS = ROOT / "docs/v2_f006/subsets.json"
SEED = 6
NEAR = 5                                                                # steps: a chunk start this close to a phase change or gripper switch is "near a transition"


def allocate(counts, total):
    """Largest-remainder allocation of `total` items over strata in proportion to `counts`."""
    n = sum(counts.values())
    raw = {k: total * v / n for k, v in counts.items()}
    out = {k: int(np.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[: total - sum(out.values())]:
        out[k] += 1
    return out


def nested_subsets(strata, sizes=(27, 54), seed=SEED):
    """strata: {name: [episode indices]}. Each stratum is shuffled once; every subset takes a prefix, so the subsets are
    nested and keep the proportions of the strata."""
    rng = np.random.default_rng(seed)
    order = {k: [int(v[i]) for i in rng.permutation(len(v))] for k, v in sorted(strata.items())}
    out, cap = {}, {k: len(v) for k, v in order.items()}
    for size in sorted(sizes, reverse=True):                            # the larger subset first; the smaller is allocated inside it
        cap = allocate(cap, size)
        out[size] = sorted(e for k, v in order.items() for e in v[: cap[k]])
    return out, order


def subsets(out):
    src = json.loads((DATA / "meta/v2_source.json").read_text())["episodes"]
    strata, info = {}, {}
    for e in src:
        _, S = DS.load_episode(ROOT / e["source"])
        loc = "A" if S["obs.base_pose"][0, 0] < 2.0 else "B"
        ret = bool((S["action"][: e["steps_exported"], 11] > 0).any())
        k = f"location {loc}, " + ("base retreat" if ret else "no retreat")
        strata.setdefault(k, []).append(e["episode_index"])
        info[e["episode_index"]] = {"seed": e["seed"], "stratum": k, "frames": e["steps_exported"]}
    sub, order = nested_subsets(strata)
    sub[108] = sorted(info)
    assert set(sub[27]) <= set(sub[54]) <= set(sub[108])
    rng = np.random.default_rng(SEED + 1)
    outside = sorted(set(sub[108]) - set(sub[54]))
    ev = {"in_sample_27": sorted(int(x) for x in rng.choice(sub[27], 11, replace=False)), "outside_54": sorted(int(x) for x in rng.choice(outside, 11, replace=False))}
    res = {"feature": "V2-F006", "dataset": "traces/v2/lerobot/f004_extract108 (frozen F004 export; subsets are episode filters, nothing is re-exported)", "shuffle_seed": SEED,
           "method": "stratified by drawer location and base retreat; each stratum shuffled once with the seed; each subset is a prefix of every stratum (largest-remainder allocation), so 27 is inside 54 inside 108",
           "strata_sizes": {k: len(v) for k, v in strata.items()},
           "subsets": {str(n): {"episodes": sub[n], "frames": int(sum(info[e]["frames"] for e in sub[n])), "by_stratum": {k: sum(info[e]["stratum"] == k for e in sub[n]) for k in sorted(strata)},
                                "seeds": [info[e]["seed"] for e in sub[n]]} for n in (27, 54, 108)},
           "evaluation_episodes": {k: {"episodes": v, "seeds": [info[e]["seed"] for e in v], "by_stratum": {s: sum(info[e]["stratum"] == s for e in v) for s in sorted(strata)}} for k, v in ev.items()}}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("strata_sizes",)} | {n: {"frames": v["frames"], "by_stratum": v["by_stratum"]} for n, v in res["subsets"].items()} | {k: v["by_stratum"] for k, v in res["evaluation_episodes"].items()}, indent=1))


def near_transition(meta, steps, n, ts):
    """True for chunk starts within NEAR steps of a phase change or a gripper switch of the expert."""
    lab, g = steps["label.phase"][:n], steps["action"][:n, 6]
    ch = np.nonzero((np.diff(lab) != 0) | (np.diff(g) != 0))[0] + 1
    return np.array([bool(len(ch) and np.abs(ch - t).min() <= NEAR) for t in ts])


def evaluate(size, ckpt, out):
    import torch
    from v2_smolvla_eval import load, predict_chunk
    st = json.loads(F5.STATS.read_text())["action"]
    std, mean = np.asarray(st["std"], float), np.asarray(st["mean"], float)
    std = np.where(std > 0, std, 1.0)
    sub = json.loads(SUBSETS.read_text())
    src = {e["episode_index"]: e for e in json.loads((DATA / "meta/v2_source.json").read_text())["episodes"]}
    val = [f"traces/v2/f004_val_planner/seed_{s}" for s in range(2000, 2050)
           if (ROOT / f"traces/v2/f004_val_planner/seed_{s}/episode.json").exists() and json.loads((ROOT / f"traces/v2/f004_val_planner/seed_{s}/episode.json").read_text())["outcome"].get("extraction_complete")]
    sets = {"held_out_val": val, "in_sample_27": [src[e]["source"] for e in sub["evaluation_episodes"]["in_sample_27"]["episodes"]], "outside_54": [src[e]["source"] for e in sub["evaluation_episodes"]["outside_54"]["episodes"]]}
    policy, pre, post = load(ckpt)
    H, stride = int(policy.config.chunk_size), 8
    res = {"feature": "V2-F006", "training_demonstrations": int(size), "checkpoint": str(ckpt), "stride": stride, "chunk_size": H, "sets": {}}
    for name, dirs in sets.items():
        P, G, PAD, PH, PREV, NT, EP = [], [], [], [], [], [], []
        for d in dirs:
            ep = ROOT / d
            meta, S = DS.load_episode(ep)
            n = F5.segment_length(meta, S)
            A, X = S["action"][:n].astype(np.float32), DS.policy_state(S, "base")[:n].astype(np.float32)
            ts = list(range(0, n, stride))
            frames = {key: {i: f for i, f in zip(range(n), DS.video_frames(ep / "videos" / f"{cid}.mp4")) if i in set(ts)} for cid, key in F5.CAMS.items()}
            nt = near_transition(meta, S, n, ts)
            for j, t in enumerate(ts):
                obs = {key: torch.from_numpy(frames[key][t].copy()).permute(2, 0, 1).float() / 255.0 for key in F5.CAMS.values()}
                obs["observation.state"], obs["task"] = torch.from_numpy(X[t]), DS.EXTRACTION_INSTRUCTION
                P.append(predict_chunk(policy, pre, post, obs, seed=t))
                g, pad = F5.chunk_targets(A, t, H)
                G.append(g)
                PAD.append(pad)
                PH.append(F5.phase_group(meta["phases"][S["label.phase"][t]]))
                PREV.append(np.repeat(A[max(t - 1, 0)][None], H, 0))
                NT.append(bool(nt[j]))
                EP.append(meta["seed"])
        P, G, PAD, PREV, NT = np.stack(P), np.stack(G), np.stack(PAD), np.stack(PREV), np.array(NT)
        m = F5.openloop_metrics(P, G, PAD, std, PH, np.broadcast_to(mean, P.shape), PREV)
        m["near_transitions"] = transition_split(P, G, PAD, PREV, std, NT)
        m.update({"episodes": len(dirs), "seeds": sorted(set(EP)), "per_episode_arm_error_over_std_executed": {str(s): float((np.abs(P - G)[np.array(EP) == s][:, :F5.EXEC][..., F5.ARM] / std[F5.ARM]).mean()) for s in sorted(set(EP))}})
        res["sets"][name] = m
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {"all": v["policy"]["executed_positions_0_9"]["arm_error_over_std"], "approach": v["by_phase_executed_positions"]["approach"]["arm_error_over_std"]} for k, v in res["sets"].items()}))


def transition_split(P, G, PAD, PREV, std, near):
    """Arm error on the executed positions, split by whether the chunk starts near an expert phase change or gripper switch."""
    ok = ~PAD[:, :F5.EXEC]
    e = lambda X, sel: float((np.abs(X - G)[:, :F5.EXEC][..., F5.ARM] / std[F5.ARM])[ok & sel[:, None]].mean()) if sel.any() else None
    return {"window_steps": NEAR, "chunks_near": int(near.sum()), "chunks_elsewhere": int((~near).sum()),
            "policy_arm_error_over_std": {"near": e(P, near), "elsewhere": e(P, ~near)}, "hold_previous_arm_error_over_std": {"near": e(PREV, near), "elsewhere": e(PREV, ~near)}}


def decision(e27, e54, e108):
    """The F005 criterion on the primary metric (held-out approach error over the action standard deviation)."""
    drop = (e54 - e108) / e54
    if drop >= 0.20 and e27 > e54:
        verdict = "additional data is justified"
    elif abs(drop) <= 0.10:
        verdict = "approximately flat: prioritise the observation or action representation over more similar demonstrations"
    else:
        verdict = "intermediate or non-monotonic: no conclusion forced"
    return {"primary_metric": "held-out approach arm error over the training action standard deviation, executed chunk positions", "error_27": e27, "error_54": e54, "error_108": e108,
            "relative_decrease_54_to_108": drop, "relative_decrease_27_to_54": (e27 - e54) / e27, "monotonic": bool(e27 > e54 > e108), "verdict": verdict,
            "criterion": "decrease of at least 20% from 54 to 108 with 27 worse still -> data justified; within 10% -> flat; otherwise ambiguous"}


def summary(out):
    R = {n: json.loads((ROOT / f"docs/v2_f006/open_loop_{n}.json").read_text()) for n in (27, 54, 108)}
    pick = lambda n, s, f: f(R[n]["sets"][s])
    row = lambda f: {s: {str(n): pick(n, s, f) for n in (27, 54, 108)} for s in ("held_out_val", "outside_54", "in_sample_27")}
    ex = lambda m: m["policy"]["executed_positions_0_9"]["arm_error_over_std"]
    ph = lambda g: (lambda m: m["by_phase_executed_positions"].get(g, {}).get("arm_error_over_std"))
    tab = {"arm_error_over_std_executed": row(ex), "arm_error_over_std_all_positions": row(lambda m: m["policy"]["all_positions"]["arm_error_over_std"]),
           "by_phase": {g: row(ph(g)) for g in ("retreat", "approach", "grasp", "lift", "extraction")},
           "displacement_error_mm_over_10_steps": row(lambda m: m["commanded_displacement_error"]["over_10_steps"]["translation_error_mm"]["mean"]),
           "rotation_error_mrad_over_10_steps": row(lambda m: m["commanded_displacement_error"]["over_10_steps"]["rotation_error_mrad"]["mean"]),
           "gripper_sign_accuracy_near_switch": row(lambda m: m["gripper"]["sign_accuracy_within_10_steps_of_an_expert_switch"]), "gripper_switch_abs_timing_error_steps": row(lambda m: m["gripper"]["predicted_switch_minus_expert_steps"]["abs_mean"]),
           "gripper_switch_within_3_steps": row(lambda m: [m["gripper"]["predicted_switch_minus_expert_steps"]["within_3_steps"], m["gripper"]["chunks_with_an_expert_switch"]]),
           "gripper_switch_missed": row(lambda m: m["gripper"]["switch_missed_or_wrong_start"]),
           "mode_false_base_rate_executed": row(lambda m: m["mode"]["false_base_activation_rate_executed_positions"]), "mode_missed_base_rate": row(lambda m: m["mode"]["missed_base_rate_on_base_steps"]),
           "hold_previous_arm_error_over_std_executed": row(lambda m: m["baseline_hold_previous_action"]["executed_positions_0_9"]["arm_error_over_std"]),
           "mean_action_arm_error_over_std_executed": row(lambda m: m["baseline_mean_action"]["executed_positions_0_9"]["arm_error_over_std"]),
           "near_transitions_policy": row(lambda m: m["near_transitions"]["policy_arm_error_over_std"]), "near_transitions_hold_previous": row(lambda m: m["near_transitions"]["hold_previous_arm_error_over_std"]),
           "approach_hold_previous": row(lambda m: m["by_phase_executed_positions"]["approach"]["hold_previous_arm_error_over_std"])}
    a = tab["by_phase"]["approach"]["held_out_val"]
    res = {"feature": "V2-F006", "decision": decision(a["27"], a["54"], a["108"]),
           "secondary_check_outside_54": {"approach_error_27": tab["by_phase"]["approach"]["outside_54"]["27"], "approach_error_54": tab["by_phase"]["approach"]["outside_54"]["54"],
                                           "approach_error_108_in_sample": tab["by_phase"]["approach"]["outside_54"]["108"], "note": "training-seed segments unseen by the 27 and 54 checkpoints; in-sample for 108"},
           "tables": tab, "samples": {s: R[108]["sets"][s]["samples"] for s in R[108]["sets"]}}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["decision"], indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "subsets":
        subsets(a[2])
    elif len(a) > 4 and a[1] == "eval":
        evaluate(a[2], a[3], a[4])
    elif len(a) > 2 and a[1] == "summary":
        summary(a[2])
    else:
        sys.exit(__doc__)
