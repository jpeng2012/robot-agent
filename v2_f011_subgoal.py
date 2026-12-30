#!/usr/bin/env python3
"""F011: frozen SmolVLA visual-language features for subgoal (route-waypoint) prediction, and the waypoint -> action
cascade through the F010 B predictor. Training environment's Python (torch 2.11, LeRobot). No SmolVLA training, no
simulation. The waypoint is privileged planner state and is used only as a training label.

  python v2_f011_subgoal.py features <out_dir>      cache frozen features for every 4th row of all 119 episodes
  python v2_f011_subgoal.py run <out.json>          waypoint heads (state only; vision + state), cascades, oracle, sensitivity

Feature tensor: the F004 checkpoint's prefix is built exactly as for action prediction (3 cameras resized and padded to
512 x 512, SigLIP encoder and connector, instruction tokens, state token) and run through the 16 frozen SmolVLM text
layers (`vlm_with_expert.forward`, prefix only, as in the prefill of action sampling). From the final hidden states (dim 960) four vectors are
kept: the mean over each camera's image tokens and the mean over the instruction tokens, concatenated in the order
camera1 (agentview_left), camera2 (agentview_right), camera3 (eye_in_hand), instruction: 3,840 values per row. The
state token is not pooled, and the prefix attention mask stops image and language tokens from attending to it."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_dataset as DS  # noqa: E402
import v2_f005_diagnose as F5  # noqa: E402
import v2_f006_scaling as F6  # noqa: E402
import v2_f008_oracle as F8  # noqa: E402
import v2_f010_probe as F10  # noqa: E402

ROOT = Path(__file__).resolve().parent
CKPT = F5.CKPT
FEAT_DIR = ROOT / "traces/v2/f011/features"
EVERY = 4                                                                # feature rows: 0, 4, 8, ... (contains every evaluation chunk start, stride 8)
FEAT_DIM = 4 * 960
HEAD = {"hidden": [512, 512], "epochs": 40, "batch": 256, "lr": 1e-3, "weight_decay": 1e-4, "internal_val_episodes": 10}
SEEDS = F10.SEEDS
NOISE_MM = (0, 5, 10, 20, 40, 80)
VS_MAX, NONE_MIN = 0.246, 0.317


def episodes():
    src, val = F8.episodes()
    return [e["source"] for e in src], val


def episode_key(d):
    return Path(d).parent.name + "__" + Path(d).name


# ---------------------------------------------------------------------------------------------------------------------- features
def extractor():
    import torch
    from torch.utils.data._utils.collate import default_collate
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from v2_smolvla_eval import load
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    policy, pre, _ = load(CKPT)
    model = policy.model

    @torch.no_grad()
    def feats(obs_list):
        batch = policy._prepare_batch(pre(default_collate(obs_list)))
        images, img_masks = policy.prepare_images(batch)
        state = policy.prepare_state(batch)
        lang, lmask = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        embs, pad, att = model.embed_prefix(images, img_masks, lang, lmask, state=state)
        out, _ = model.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, att), position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None,
                                               inputs_embeds=[embs, None], use_cache=True)
        h = out[0].float()
        n_img = model.vlm_with_expert.embed_image(images[0][:1]).shape[1]
        assert not model.add_image_special_tokens and len(images) == 3
        parts = [h[:, i * n_img:(i + 1) * n_img].mean(1) for i in range(3)]
        L = lang.shape[1]
        lm = lmask.float()[..., None]
        parts.append((h[:, 3 * n_img:3 * n_img + L] * lm).sum(1) / lm.sum(1))
        assert h.shape[1] == 3 * n_img + L + 1
        return torch.cat(parts, dim=1).cpu().numpy(), {"image_tokens_per_camera": int(n_img), "language_tokens": int(L), "hidden_dim": int(h.shape[-1]), "prefix_length": int(h.shape[1])}
    return feats


def frame_obs(ep, n, rows, X):
    import torch
    frames = {key: {i: f for i, f in zip(range(n), DS.video_frames(ep / "videos" / f"{cid}.mp4")) if i in set(rows)} for cid, key in F5.CAMS.items()}
    return [{**{key: torch.from_numpy(frames[key][t].copy()).permute(2, 0, 1).float() / 255.0 for key in F5.CAMS.values()},
             "observation.state": torch.from_numpy(X[t]), "task": DS.EXTRACTION_INSTRUCTION} for t in rows]


def features(out_dir):
    import torch
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    feats = extractor()
    train, val = episodes()
    meta_out = {}
    # leakage check: image and language features do not depend on the state token
    ep = ROOT / val[0]
    meta, S = DS.load_episode(ep)
    n = F5.segment_length(meta, S)
    X = DS.policy_state(S, "base")[:n].astype(np.float32)
    o = frame_obs(ep, n, [0, 40], X)
    a, info = feats(o)
    o2 = [{**x, "observation.state": torch.zeros_like(x["observation.state"]) + 3.0} for x in o]
    b, _ = feats(o2)
    meta_out["state_independence_max_abs_difference"] = float(np.abs(a - b).max())
    meta_out["tensor"] = {**info, "pooled": ["camera1 image-token mean", "camera2 image-token mean", "camera3 image-token mean", "instruction-token mean"], "dim": int(a.shape[1])}
    for d in train + val:
        ep = ROOT / d
        f = out / f"{episode_key(d)}.npz"
        if f.exists():
            continue
        meta, S = DS.load_episode(ep)
        n = F5.segment_length(meta, S)
        X = DS.policy_state(S, "base")[:n].astype(np.float32)
        rows = list(range(0, n, EVERY))
        F = []
        for i in range(0, len(rows), 24):
            F.append(feats(frame_obs(ep, n, rows[i:i + 24], X))[0])
        np.savez_compressed(f, rows=np.array(rows), features=np.concatenate(F).astype(np.float16), timestamp=S["timestamp"][rows])
    meta_out.update({"checkpoint": str(CKPT.relative_to(ROOT)), "every": EVERY, "episodes": len(train) + len(val), "dtype": "float16",
                     "frames_source": "per-episode videos (encoded once), as in the F005-F010 evaluations", "instruction": DS.EXTRACTION_INSTRUCTION})
    (out / "features_meta.json").write_text(json.dumps(meta_out, indent=1))
    print(json.dumps(meta_out, indent=1))


# ---------------------------------------------------------------------------------------------------------------------- data
def load_all():
    """Per episode: meta, steps, n, 32-D B-probe input (true waypoint), the 6-D true waypoint, keep mask, feature rows."""
    train, val = episodes()
    data = {}
    for d in train + val:
        meta, S, n, rows = F10.episode_rows(ROOT / d)
        X, keep = F10.features(meta, S, n, rows, "B_waypoint")
        z = np.load(FEAT_DIR / f"{episode_key(d)}.npz")
        frow = {int(r): i for i, r in enumerate(z["rows"])}
        assert np.allclose(z["timestamp"], S["timestamp"][z["rows"]])
        data[d] = {"meta": meta, "S": S, "n": n, "X": X, "keep": keep, "wp": X[:, 26:32], "feat": z["features"].astype(np.float32), "frow": frow,
                   "loc": "A" if S["obs.base_pose"][0, 0] < 2.0 else "B"}
    return data, train, val


def head_rows(data, eps, vision):
    Xs, Y = [], []
    for d in eps:
        D = data[d]
        for t, i in D["frow"].items():
            if D["keep"][t]:
                Xs.append(np.concatenate([D["X"][t, :26], D["feat"][i]]) if vision else D["X"][t, :26])
                Y.append(D["wp"][t])
    return np.array(Xs, np.float32), np.array(Y, np.float32)


def train_head(data, train_eps, vision, seed, dev):
    import torch
    rng = np.random.default_rng(100 + seed)                              # the same internal split as the F010 B predictor of this seed
    eps = list(train_eps)
    rng.shuffle(eps)
    iv, tr = eps[:HEAD["internal_val_episodes"]], eps[HEAD["internal_val_episodes"]:]
    Xt, Yt = head_rows(data, tr, vision)
    Xv, Yv = head_rows(data, iv, vision)
    mu, sd = Xt.mean(0), Xt.std(0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    ym, ys = Yt.mean(0), Yt.std(0)
    torch.manual_seed(seed)
    layers, w = [], Xt.shape[1]
    for h in HEAD["hidden"]:
        layers += [torch.nn.Linear(w, h), torch.nn.GELU()]
        w = h
    net = torch.nn.Sequential(*layers, torch.nn.Linear(w, 6)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=HEAD["lr"], weight_decay=HEAD["weight_decay"])
    T = lambda a: torch.tensor(a, device=dev)
    Xt_, Yt_, Xv_, Yv_ = T((Xt - mu) / sd), T((Yt - ym) / ys), T((Xv - mu) / sd), T((Yv - ym) / ys)
    best, state, curve = 1e9, None, []
    g = torch.Generator().manual_seed(seed)
    for _ in range(HEAD["epochs"]):
        net.train()
        perm = torch.randperm(len(Xt_), generator=g)
        for i in range(0, len(perm), HEAD["batch"]):
            b = perm[i:i + HEAD["batch"]].to(dev)
            opt.zero_grad()
            l = ((net(Xt_[b]) - Yt_[b]) ** 2).mean()
            l.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(Xv_) - Yv_) ** 2).mean())
        curve.append(v)
        if v < best:
            best, state = v, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()

    def predict(X):
        with torch.no_grad():
            return net(T((np.asarray(X, np.float32) - mu) / sd)).cpu().numpy() * ys + ym
    return predict, {"best_epoch": int(np.argmin(curve)) + 1, "internal_val_loss_curve": curve, "train_rows": int(len(Xt)), "input_dim": int(Xt.shape[1]), "state_dict": state, "norm": (mu, sd, ym, ys)}


def rot_angle(a, b):
    """Angle (rad) between two rotations given as rotation vectors (rows)."""
    import v2_f009_intent as F9
    out = []
    for x, y in zip(a, b):
        qa, qb = (F9.mat_quat(F9.quat_mat(rv_quat(v))) for v in (x, y))
        out.append(2 * np.arccos(min(1.0, abs(float(qa @ qb)))))
    return np.array(out)


def rv_quat(v):
    v = np.asarray(v, float)
    a = np.linalg.norm(v)
    return np.array([1.0, 0, 0, 0]) if a < 1e-12 else np.concatenate([[np.cos(a / 2)], np.sin(a / 2) * v / a])


def cascade(data, eps, b_predict, wp_fn, std, mean):
    """F010 evaluation protocol with channels 26-31 of the B input replaced by wp_fn(D, t) (None: the true waypoint)."""
    X, G, PAD, PH, SUB, PREV, NT, EP, LOC, WPE = [], [], [], [], [], [], [], [], [], []
    for d in eps:
        D = data[d]
        meta, S, n = D["meta"], D["S"], D["n"]
        A = S["action"][:n].astype(np.float32)
        ts = [t for t in range(0, n, F10.STRIDE) if D["keep"][t]]
        nt = F6.near_transition(meta, S, n, ts)
        for j, t in enumerate(ts):
            x = D["X"][t].copy()
            if wp_fn is not None:
                x[26:32] = wp_fn(D, t)
            X.append(x)
            g, pad = F5.chunk_targets(A, t, F10.H)
            G.append(g)
            PAD.append(pad)
            PH.append(F5.phase_group(meta["phases"][S["label.phase"][t]]))
            SUB.append(meta["phases"][S["label.phase"][t]])
            PREV.append(np.repeat(A[max(t - 1, 0)][None], F10.H, 0))
            NT.append(bool(nt[j]))
            EP.append(meta["seed"])
            LOC.append(D["loc"])
            WPE.append(x[26:32] - D["wp"][t])
    P = b_predict(np.array(X))
    G, PAD, PREV, NT = np.stack(G), np.stack(PAD), np.stack(PREV), np.array(NT)
    m = F5.openloop_metrics(P, G, PAD, std, PH, np.broadcast_to(mean, P.shape), PREV)
    m["near_transitions"] = F6.transition_split(P, G, PAD, PREV, std, NT)
    ok = ~PAD[:, :F5.EXEC]
    e = (np.abs(P - G)[:, :F5.EXEC][..., F5.ARM] / std[F5.ARM])
    chunk_err = np.array([e[i][ok[i]].mean() for i in range(len(e))])
    PH, SUB, LOC, WPE = np.array(PH), np.array(SUB), np.array(LOC), np.array(WPE)
    appr = PH == "approach"
    m["approach_by_drawer_location"] = {L: {"chunks": int((appr & (LOC == L)).sum()), "arm_error_over_std": float(chunk_err[appr & (LOC == L)].mean())} for L in sorted(set(LOC[appr]))}
    sub = {"transit": ("transit",), "pre_grasp": ("pre_grasp",), "descend": ("descend", "descend_fast")}
    m["approach_by_subphase"] = {k: {"chunks": int(np.isin(SUB, v).sum()), "arm_error_over_std": float(chunk_err[np.isin(SUB, v)].mean())} for k, v in sub.items() if np.isin(SUB, v).any()}
    m["_chunk"] = {"err": chunk_err, "approach": appr, "wp_err_mm": np.linalg.norm(WPE[:, :3], axis=1) * 1e3}
    return m


def run(out):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = json.loads(F5.STATS.read_text())["action"]
    std, mean = np.asarray(st["std"], float), np.asarray(st["mean"], float)
    std1 = np.where(std > 0, std, 1.0)
    data, train, val = load_all()
    sub = json.loads(F6.SUBSETS.read_text())
    src = {e["episode_index"]: e["source"] for e in json.loads((F8.SRC / "meta/v2_source.json").read_text())["episodes"]}
    in_sample = [src[i] for i in sub["evaluation_episodes"]["in_sample_27"]["episodes"]]
    sets = {"held_out_val": val, "in_sample_27": in_sample}
    f10 = json.loads((ROOT / "docs/v2_f010/probe.json").read_text())["variants"]["B_waypoint"]["runs"]
    # the F010 B predictor, rebuilt with the frozen F010 code, data, seed and internal split
    bdata, btrain, _ = F10.build("B_waypoint")
    assert sorted(btrain) == sorted(train)
    res = {"feature": "V2-F011", "head": HEAD, "seeds": list(SEEDS), "device": dev, "features": json.loads((FEAT_DIR / "features_meta.json").read_text()), "seeds_detail": [], "summary": {}}
    rows = {k: [] for k in ("oracle", "state_only", "vision_state")}
    wp_err = {k: {"held_out_val": [], "in_sample_27": []} for k in ("state_only", "vision_state")}
    sens = []
    for s in SEEDS:
        b_predict, b_info = F10.train("B_waypoint", s, bdata, btrain, mean.astype(np.float32), std1.astype(np.float32), dev)
        seed_res = {"seed": s, "b_best_epoch": b_info["best_epoch"], "f010_recorded_best_epoch": f10[s]["best_epoch"]}
        oracle = {k: cascade(data, eps, b_predict, None, std1, mean) for k, eps in sets.items()}
        seed_res["oracle_reproduces_f010"] = {"held_out_approach": oracle["held_out_val"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"],
                                              "f010_recorded": f10[s]["sets"]["held_out_val"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"]}
        rows["oracle"].append(oracle)
        for name, vision in (("state_only", False), ("vision_state", True)):
            h_predict, h_info = train_head(data, train, vision, s, dev)
            def wp_fn(D, t, vision=vision, h_predict=h_predict):
                x = np.concatenate([D["X"][t, :26], D["feat"][D["frow"][t]]]) if vision else D["X"][t, :26]
                return h_predict(x[None])[0]
            res_sets = {k: cascade(data, eps, b_predict, wp_fn, std1, mean) for k, eps in sets.items()}
            rows[name].append(res_sets)
            for k, eps in sets.items():
                Xh, Yh = head_rows(data, eps, vision)
                P = h_predict(Xh)
                ph = np.array([F5.phase_group(data[d]["meta"]["phases"][data[d]["S"]["label.phase"][t]]) for d in eps for t, i in data[d]["frow"].items() if data[d]["keep"][t]])
                tr_err, ang = np.linalg.norm(P[:, :3] - Yh[:, :3], axis=1) * 1e3, rot_angle(P[:, 3:], Yh[:, 3:])
                wp_err[name][k].append({"all": {"translation_mm_median": float(np.median(tr_err)), "translation_mm_mean": float(tr_err.mean()), "rotation_rad_median": float(np.median(ang))},
                                        "approach": {"translation_mm_median": float(np.median(tr_err[ph == "approach"])), "translation_mm_mean": float(tr_err[ph == "approach"].mean()), "rotation_rad_median": float(np.median(ang[ph == "approach"]))},
                                        "rows": int(len(Yh)), "true_waypoint_distance_mm_median_approach": float(np.median(np.linalg.norm(Yh[ph == "approach", :3], axis=1)) * 1e3)})
            seed_res[name] = {"head_best_epoch": h_info["best_epoch"], "head_train_rows": h_info["train_rows"], "head_input_dim": h_info["input_dim"]}
            torch.save({"state_dict": h_info["state_dict"], "norm": [np.asarray(v) for v in h_info["norm"]]}, ROOT / f"traces/v2/f011/head_{name}_seed{s}.pt")
        # sensitivity of the frozen B predictor to waypoint error: isotropic translation noise on the true waypoint
        rng = np.random.default_rng(1000 + s)
        curve = {}
        for mm in NOISE_MM:
            def noisy(D, t, mm=mm):
                v = rng.normal(size=3)
                w = D["wp"][t].copy()
                w[:3] += (mm / 1e3) * v / np.linalg.norm(v)
                return w
            m = cascade(data, val, b_predict, noisy if mm else None, std1, mean)
            curve[str(mm)] = m["by_phase_executed_positions"]["approach"]["arm_error_over_std"]
        sens.append(curve)
        res["seeds_detail"].append(seed_res)
        print(json.dumps({k: v for k, v in seed_res.items()}), flush=True)
    ap = lambda m: m["by_phase_executed_positions"]["approach"]["arm_error_over_std"]
    agg = lambda xs: {"mean": float(np.mean(xs)), "min": float(np.min(xs)), "max": float(np.max(xs))}
    for name in rows:
        R = rows[name]
        res["summary"][name] = {
            "held_out_approach": agg([ap(r["held_out_val"]) for r in R]), "in_sample_approach": agg([ap(r["in_sample_27"]) for r in R]),
            "gap": agg([ap(r["held_out_val"]) - ap(r["in_sample_27"]) for r in R]),
            "held_out_all_phases": agg([r["held_out_val"]["policy"]["executed_positions_0_9"]["arm_error_over_std"] for r in R]),
            "held_out_by_phase": {p: agg([r["held_out_val"]["by_phase_executed_positions"][p]["arm_error_over_std"] for r in R]) for p in ("approach", "grasp", "lift", "extraction")},
            "held_out_displacement_mm_10_steps": agg([r["held_out_val"]["commanded_displacement_error"]["over_10_steps"]["translation_error_mm"]["mean"] for r in R]),
            "held_out_approach_by_drawer_location": {L: agg([r["held_out_val"]["approach_by_drawer_location"][L]["arm_error_over_std"] for r in R]) for L in R[0]["held_out_val"]["approach_by_drawer_location"]},
            "held_out_approach_chunks_by_drawer_location": {L: v["chunks"] for L, v in R[0]["held_out_val"]["approach_by_drawer_location"].items()},
            "held_out_approach_by_subphase": {p: agg([r["held_out_val"]["approach_by_subphase"][p]["arm_error_over_std"] for r in R]) for p in R[0]["held_out_val"]["approach_by_subphase"]},
            "held_out_near_transitions": agg([r["held_out_val"]["near_transitions"]["policy_arm_error_over_std"]["near"] for r in R]),
            "held_out_elsewhere": agg([r["held_out_val"]["near_transitions"]["policy_arm_error_over_std"]["elsewhere"] for r in R]),
            "hold_previous_held_out_approach": R[0]["held_out_val"]["by_phase_executed_positions"]["approach"]["hold_previous_arm_error_over_std"]}
        if name in wp_err:
            res["summary"][name]["waypoint_error"] = {k: {"approach_translation_mm_median": agg([w["approach"]["translation_mm_median"] for w in v]), "approach_rotation_rad_median": agg([w["approach"]["rotation_rad_median"] for w in v]),
                                                          "all_translation_mm_median": agg([w["all"]["translation_mm_median"] for w in v]), "true_waypoint_distance_mm_median_approach": v[0]["true_waypoint_distance_mm_median_approach"]}
                                                      for k, v in wp_err[name].items()}
            # chunk-level relation between waypoint error and action error (held-out approach, all seeds pooled)
            e = np.concatenate([r["held_out_val"]["_chunk"]["err"][r["held_out_val"]["_chunk"]["approach"]] for r in rows[name]])
            w = np.concatenate([r["held_out_val"]["_chunk"]["wp_err_mm"][r["held_out_val"]["_chunk"]["approach"]] for r in rows[name]])
            res["summary"][name]["action_error_vs_waypoint_error"] = {"spearman": float(spearman(w, e)), "chunks": int(len(e)),
                                                                     "action_error_by_waypoint_error_quartile": [float(e[(w >= lo) & (w <= hi)].mean()) for lo, hi in zip(np.quantile(w, [0, .25, .5, .75]), np.quantile(w, [.25, .5, .75, 1]))],
                                                                     "waypoint_error_quartile_edges_mm": [float(x) for x in np.quantile(w, [0, .25, .5, .75, 1])]}
    res["summary"]["vision_minus_state_held_out_approach"] = agg([ap(a["held_out_val"]) - ap(b["held_out_val"]) for a, b in zip(rows["vision_state"], rows["state_only"])])
    res["summary"]["oracle_sensitivity_to_waypoint_translation_noise"] = {mm: agg([c[mm] for c in sens]) for mm in sens[0]}
    res["decision"] = decide(res["summary"]["vision_state"]["held_out_approach"]["mean"], res["summary"]["state_only"]["held_out_approach"]["mean"])
    for name in rows:
        for r in rows[name]:
            for k in r:
                r[k].pop("_chunk", None)
    res["per_seed_metrics"] = rows
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"summary": {k: (v if not isinstance(v, dict) or "held_out_approach" not in v else {kk: v[kk] for kk in ("held_out_approach", "in_sample_approach", "gap")}) for k, v in res["summary"].items()}, "decision": res["decision"]}, indent=1, default=float))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def decide(vision, state, clear=0.10):
    """Predeclared F011 rule on the held-out approach error of the cascades (mean of seeds). 'Clearly improves' is taken
    as at least 10% lower than the state-only cascade; 'little improvement' as less than 10%."""
    rel = (state - vision) / state
    if vision <= VS_MAX and rel >= clear:
        label = "vision-supported subgoal learning"
    elif vision >= NONE_MIN and rel < clear:
        label = "poor frozen-feature representation"
    else:
        label = "intermediate or mixed"
    return {"vision_state_held_out_approach": vision, "state_only_held_out_approach": state, "relative_improvement_from_vision": rel, "classification": label,
            "thresholds": {"vision_supported_max": VS_MAX, "poor_min": NONE_MIN, "clear_improvement_min": clear}}


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "features":
        features(a[2])
    elif len(a) > 2 and a[1] == "run":
        run(a[2])
    else:
        sys.exit(__doc__)
