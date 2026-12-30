#!/usr/bin/env python3
"""F012: spatial (attention-pooling) readout of the frozen SmolVLA image tokens for route-waypoint prediction, and the
waypoint -> action cascade through the frozen F010 B predictor. Training environment's Python. No SmolVLA training,
no simulation. The waypoint is privileged planner state used only as a training label.

  python v2_f012_spatial.py tokens <out_dir>     cache the 3 x 64 final-layer image tokens for every 8th row of all 119 episodes
  python v2_f012_spatial.py run <out.json>       attention head, matched state-only head, cascades, attention diagnostics

Token tensor: the F011 prefix pass of the frozen F004 checkpoint (same images, instruction, state token, same 16 frozen
text layers, final RMSNorm). Kept: hidden states of the 192 image tokens (camera1 = agentview_left tokens 0-63,
camera2 = agentview_right 64-127, camera3 = eye_in_hand 128-191; within a camera the connector's 8 x 8 grid order),
960 values each, float16. F011's features are the per-camera means of exactly these tokens.

Subsampling: rows 0, 8, 16, ... of every episode. They contain every evaluation chunk start (stride 8 from 0), and for
training they are a uniform 1-in-8 temporal sample (half of F011's rows). Phases are sampled in proportion to their
duration, as in F011; consecutive rows are 0.4 s apart, so short events (the gripper close) get 3 rows."""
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
import v2_f011_subgoal as F11  # noqa: E402

ROOT = Path(__file__).resolve().parent
TOK_DIR = ROOT / "traces/v2/f012/tokens"
EVERY = 8
N_TOK, D_TOK = 192, 960
HEAD = {"d": 128, "heads": 4, "hidden": 256, "epochs": 40, "batch": 128, "lr": 3e-4, "weight_decay": 1e-2, "dropout": 0.1, "internal_val_episodes": 10}
SEEDS = F10.SEEDS
REF = {"oracle": 0.227, "state_only_cascade_f011": 0.369, "mean_pooled_vision_cascade_f011": 0.401, "smolvla_f004": 0.352, "hold_previous": 0.184}
decide = F11.decide


# ---------------------------------------------------------------------------------------------------------------------- tokens
def token_extractor():
    import torch
    from torch.utils.data._utils.collate import default_collate
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from v2_smolvla_eval import load
    policy, pre, _ = load(F11.CKPT)
    model = policy.model

    @torch.no_grad()
    def tokens(obs_list):
        batch = policy._prepare_batch(pre(default_collate(obs_list)))
        images, img_masks = policy.prepare_images(batch)
        state = policy.prepare_state(batch)
        lang, lmask = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        embs, pad, att = model.embed_prefix(images, img_masks, lang, lmask, state=state)
        out, _ = model.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, att), position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None,
                                               inputs_embeds=[embs, None], use_cache=True)
        h = out[0]
        assert h.shape[1] == N_TOK + lang.shape[1] + 1 and not model.add_image_special_tokens
        return h[:, :N_TOK].float().cpu().numpy().astype(np.float16)
    return tokens


def tokens(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = token_extractor()
    train, val = F11.episodes()
    check = []
    for d in train + val:
        f = out / f"{F11.episode_key(d)}.npy"
        if f.exists():
            continue
        ep = ROOT / d
        meta, S = DS.load_episode(ep)
        n = F5.segment_length(meta, S)
        X = DS.policy_state(S, "base")[:n].astype(np.float32)
        rows = list(range(0, n, EVERY))
        T = [tok(F11.frame_obs(ep, n, rows[i:i + 24], X)) for i in range(0, len(rows), 24)]
        T = np.concatenate(T)
        np.save(f, T)
        np.save(out / f"{F11.episode_key(d)}.rows.npy", np.array(rows))
        # consistency with F011: per-camera token means against the cached F011 features of the same rows
        z = np.load(F11.FEAT_DIR / f"{F11.episode_key(d)}.npz")
        fr = {int(r): i for i, r in enumerate(z["rows"])}
        pooled = T.astype(np.float32).reshape(len(rows), 3, 64, D_TOK).mean(2).reshape(len(rows), -1)
        check.append(float(np.abs(pooled - z["features"][[fr[r] for r in rows], :3 * D_TOK].astype(np.float32)).max()))
    meta_out = {"checkpoint": str(F11.CKPT.relative_to(ROOT)), "every": EVERY, "tokens": N_TOK, "dim": D_TOK, "dtype": "float16", "order": "camera1 0-63, camera2 64-127, camera3 128-191; 8 x 8 grid within a camera",
                "f011_consistency_max_abs_difference_of_camera_means": max(check) if check else None, "episodes": len(train) + len(val)}
    (out / "tokens_meta.json").write_text(json.dumps(meta_out, indent=1))
    print(json.dumps(meta_out, indent=1))


# ---------------------------------------------------------------------------------------------------------------------- head
def make_head(torch, n_state=26):
    H = HEAD

    class AttnHead(torch.nn.Module):
        """Tokens (192 x 960) -> linear projection + camera and grid-position embeddings; one state-conditioned query
        per attention head attends over all 192 tokens; the pooled vector and the state embedding go through an MLP."""
        def __init__(self):
            super().__init__()
            d = H["d"]
            self.proj = torch.nn.Linear(D_TOK, d)
            self.cam = torch.nn.Parameter(torch.zeros(3, 1, d))
            self.pos = torch.nn.Parameter(torch.zeros(1, 64, d))
            torch.nn.init.normal_(self.cam, std=0.02)
            torch.nn.init.normal_(self.pos, std=0.02)
            self.state = torch.nn.Sequential(torch.nn.Linear(n_state, d), torch.nn.GELU(), torch.nn.Linear(d, d))
            self.attn = torch.nn.MultiheadAttention(d, H["heads"], dropout=H["dropout"], batch_first=True)
            self.out = torch.nn.Sequential(torch.nn.Linear(2 * d, H["hidden"]), torch.nn.GELU(), torch.nn.Dropout(H["dropout"]), torch.nn.Linear(H["hidden"], 6))

        def forward(self, tok, state, return_attention=False):
            B = tok.shape[0]
            k = self.proj(tok) + (self.cam + self.pos).reshape(1, N_TOK, -1)
            s = self.state(state)
            pooled, w = self.attn(s[:, None], k, k, need_weights=True, average_attn_weights=True)
            y = self.out(torch.cat([pooled[:, 0], s], dim=1))
            return (y, w[:, 0]) if return_attention else y
    return AttnHead()


def load_tokens(train, val):
    out = {}
    for d in train + val:
        out[d] = {"tok": np.load(TOK_DIR / f"{F11.episode_key(d)}.npy", mmap_mode="r"), "rows": np.load(TOK_DIR / f"{F11.episode_key(d)}.rows.npy")}
    return out


def rows_of(data, toks, eps):
    """(episode, row index in the token file, step) for every kept row."""
    out = []
    for d in eps:
        for i, t in enumerate(toks[d]["rows"]):
            if data[d]["keep"][t]:
                out.append((d, i, int(t)))
    return out


def train_attn(data, toks, train_eps, seed, dev, tok_mu, tok_sd):
    import torch
    rng = np.random.default_rng(100 + seed)                              # the F010 / F011 internal split of this seed
    eps = list(train_eps)
    rng.shuffle(eps)
    iv, tr = eps[:HEAD["internal_val_episodes"]], eps[HEAD["internal_val_episodes"]:]
    R_tr, R_iv = rows_of(data, toks, tr), rows_of(data, toks, iv)
    def stack(R):
        T = np.stack([toks[d]["tok"][i] for d, i, t in R]).astype(np.float32)
        S = np.stack([data[d]["X"][t, :26] for d, i, t in R]).astype(np.float32)
        Y = np.stack([data[d]["wp"][t] for d, i, t in R]).astype(np.float32)
        return T, S, Y
    Ttr, Str, Ytr = stack(R_tr)
    Tiv, Siv, Yiv = stack(R_iv)
    s_mu, s_sd = Str.mean(0), Str.std(0)
    s_sd = np.where(s_sd > 1e-6, s_sd, 1.0)
    y_mu, y_sd = Ytr.mean(0), Ytr.std(0)
    torch.manual_seed(seed)
    net = make_head(torch).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=HEAD["lr"], weight_decay=HEAD["weight_decay"])
    tmu, tsd = torch.tensor(tok_mu, device=dev), torch.tensor(tok_sd, device=dev)
    T = lambda a: torch.tensor(a, device=dev)
    Ttr_, Str_, Ytr_ = T(Ttr).half(), T((Str - s_mu) / s_sd), T((Ytr - y_mu) / y_sd)
    Tiv_, Siv_, Yiv_ = T(Tiv).half(), T((Siv - s_mu) / s_sd), T((Yiv - y_mu) / y_sd)
    nt = lambda x: (x.float() - tmu) / tsd
    best, state, curve = 1e9, None, []
    g = torch.Generator().manual_seed(seed)
    for _ in range(HEAD["epochs"]):
        net.train()
        perm = torch.randperm(len(Ttr_), generator=g)
        for i in range(0, len(perm), HEAD["batch"]):
            b = perm[i:i + HEAD["batch"]].to(dev)
            opt.zero_grad()
            l = ((net(nt(Ttr_[b]), Str_[b]) - Ytr_[b]) ** 2).mean()
            l.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = sum(((net(nt(Tiv_[i:i + 512]), Siv_[i:i + 512]) - Yiv_[i:i + 512]) ** 2).mean().item() * len(Tiv_[i:i + 512]) for i in range(0, len(Tiv_), 512)) / len(Tiv_)
        curve.append(v)
        if v < best:
            best, state = v, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()

    def predict(tok, st, return_attention=False):
        with torch.no_grad():
            y, w = net(nt(T(np.asarray(tok, np.float32)).half()), T((np.asarray(st, np.float32) - s_mu) / s_sd), return_attention=True)
        y = y.cpu().numpy() * y_sd + y_mu
        return (y, w.cpu().numpy()) if return_attention else y
    del Ttr_, Tiv_
    return predict, {"best_epoch": int(np.argmin(curve)) + 1, "internal_val_loss_curve": curve, "train_rows": int(len(Ttr)), "internal_val_rows": int(len(Tiv)),
                     "parameters": int(sum(p.numel() for p in net.parameters())), "state_dict": state}


def token_stats(toks, data, train_eps):
    """Per-dimension mean and standard deviation of the image tokens over training rows only."""
    s, s2, n = np.zeros(D_TOK), np.zeros(D_TOK), 0
    for d in train_eps:
        T = np.asarray(toks[d]["tok"], np.float32).reshape(-1, D_TOK)
        s += T.sum(0)
        s2 += (T ** 2).sum(0)
        n += len(T)
    mu = s / n
    return mu.astype(np.float32), np.sqrt(np.maximum(s2 / n - mu ** 2, 1e-8)).astype(np.float32)


def run(out):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st = json.loads(F5.STATS.read_text())["action"]
    std, mean = np.asarray(st["std"], float), np.asarray(st["mean"], float)
    std1 = np.where(std > 0, std, 1.0)
    data, train, val = F11.load_all()
    toks = load_tokens(train, val)
    sub = json.loads(F6.SUBSETS.read_text())
    src = {e["episode_index"]: e["source"] for e in json.loads((F8.SRC / "meta/v2_source.json").read_text())["episodes"]}
    in_sample = [src[i] for i in sub["evaluation_episodes"]["in_sample_27"]["episodes"]]
    sets = {"held_out_val": val, "in_sample_27": in_sample}
    tok_mu, tok_sd = token_stats(toks, data, train)
    bdata, btrain, _ = F10.build("B_waypoint")
    f10 = json.loads((ROOT / "docs/v2_f010/probe.json").read_text())["variants"]["B_waypoint"]["runs"]
    res = {"feature": "V2-F012", "head": HEAD, "seeds": list(SEEDS), "device": dev, "tokens": json.loads((TOK_DIR / "tokens_meta.json").read_text()), "references": REF, "seeds_detail": []}
    rows = {k: [] for k in ("oracle", "state_only_every8", "attention_tokens_state")}
    wp_err = {k: {s: [] for s in sets} for k in ("state_only_every8", "attention_tokens_state")}
    att_cam, att_grid = [], []
    for s in SEEDS:
        b_predict, b_info = F10.train("B_waypoint", s, bdata, btrain, mean.astype(np.float32), std1.astype(np.float32), dev)
        sd = {"seed": s}
        oracle = {k: F11.cascade(data, eps, b_predict, None, std1, mean) for k, eps in sets.items()}
        sd["b_reproduces_f010"] = {"held_out_approach": oracle["held_out_val"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"],
                                   "f010_recorded": f10[s]["sets"]["held_out_val"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"]}
        rows["oracle"].append(oracle)
        # matched state-only head: the F011 head on exactly the rows the attention head sees (every 8th)
        data8 = {d: {**D, "frow": {int(t): i for i, t in enumerate(toks[d]["rows"])}, "feat": np.zeros((len(toks[d]["rows"]), 1), np.float32)} for d, D in data.items()}
        h_pred, h_info = F11.train_head(data8, train, False, s, dev)
        so = {k: F11.cascade(data, eps, b_predict, lambda D, t: h_pred(D["X"][t, :26][None])[0], std1, mean) for k, eps in sets.items()}
        rows["state_only_every8"].append(so)
        sd["state_only_every8"] = {"best_epoch": h_info["best_epoch"], "train_rows": h_info["train_rows"]}
        # attention head
        a_pred, a_info = train_attn(data, toks, train, s, dev, tok_mu, tok_sd)
        lut = {}
        for d in train + val:
            R = rows_of(data, toks, [d])
            if R:
                y, w = a_pred(np.stack([toks[d]["tok"][i] for _, i, _ in R]), np.stack([data[d]["X"][t, :26] for _, _, t in R]), return_attention=True)
                for (_, _, t), yy, ww in zip(R, y, w):
                    lut[(d, t)] = (yy, ww)
        at = {k: cascade_lut(data, eps, b_predict, lut, std1, mean) for k, eps in sets.items()}
        rows["attention_tokens_state"].append(at)
        sd["attention_tokens_state"] = {k: a_info[k] for k in ("best_epoch", "train_rows", "internal_val_rows", "parameters")}
        torch.save({"state_dict": a_info["state_dict"], "tok_mu": tok_mu, "tok_sd": tok_sd}, ROOT / f"traces/v2/f012/attention_head_seed{s}.pt")
        # waypoint errors
        for k, eps in sets.items():
            for name, pred in (("state_only_every8", lambda d, t: h_pred(data[d]["X"][t, :26][None])[0]), ("attention_tokens_state", lambda d, t: lut[(d, t)][0])):
                R = rows_of(data, toks, eps)
                P = np.stack([pred(d, t) for d, _, t in R])
                Y = np.stack([data[d]["wp"][t] for d, _, t in R])
                ph = np.array([F5.phase_group(data[d]["meta"]["phases"][data[d]["S"]["label.phase"][t]]) for d, _, t in R])
                tr_e, an = np.linalg.norm(P[:, :3] - Y[:, :3], axis=1) * 1e3, F11.rot_angle(P[:, 3:], Y[:, 3:])
                a = ph == "approach"
                wp_err[name][k].append({"approach_translation_mm_median": float(np.median(tr_e[a])), "approach_translation_mm_mean": float(tr_e[a].mean()), "approach_translation_mm_p90": float(np.percentile(tr_e[a], 90)),
                                        "approach_within_20mm_fraction": float((tr_e[a] <= 20).mean()), "approach_rotation_rad_median": float(np.median(an[a])), "all_translation_mm_median": float(np.median(tr_e)), "rows": int(len(R))})
        # attention diagnostics on held-out approach rows
        for d in val:
            for _, i, t in rows_of(data, toks, [d]):
                if F5.phase_group(data[d]["meta"]["phases"][data[d]["S"]["label.phase"][t]]) == "approach":
                    w = lut[(d, t)][1]
                    att_cam.append(w.reshape(3, 64).sum(1))
                    att_grid.append(w.reshape(3, 64))
        res["seeds_detail"].append(sd)
        print(json.dumps(sd, default=float), flush=True)
    ap = lambda m: m["by_phase_executed_positions"]["approach"]["arm_error_over_std"]
    agg = lambda xs: {"mean": float(np.mean(xs)), "min": float(np.min(xs)), "max": float(np.max(xs))}
    summ = {}
    for name, R in rows.items():
        summ[name] = {"held_out_approach": agg([ap(r["held_out_val"]) for r in R]), "in_sample_approach": agg([ap(r["in_sample_27"]) for r in R]),
                      "gap": agg([ap(r["held_out_val"]) - ap(r["in_sample_27"]) for r in R]),
                      "held_out_all_phases": agg([r["held_out_val"]["policy"]["executed_positions_0_9"]["arm_error_over_std"] for r in R]),
                      "held_out_by_phase": {p: agg([r["held_out_val"]["by_phase_executed_positions"][p]["arm_error_over_std"] for r in R]) for p in ("approach", "grasp", "lift", "extraction")},
                      "held_out_displacement_mm_10_steps": agg([r["held_out_val"]["commanded_displacement_error"]["over_10_steps"]["translation_error_mm"]["mean"] for r in R]),
                      "held_out_approach_by_drawer_location": {L: agg([r["held_out_val"]["approach_by_drawer_location"][L]["arm_error_over_std"] for r in R]) for L in R[0]["held_out_val"]["approach_by_drawer_location"]},
                      "held_out_approach_by_subphase": {p: agg([r["held_out_val"]["approach_by_subphase"][p]["arm_error_over_std"] for r in R]) for p in R[0]["held_out_val"]["approach_by_subphase"]}}
        if name in wp_err:
            summ[name]["waypoint_error"] = {k: {m: agg([x[m] for x in v]) for m in ("approach_translation_mm_median", "approach_translation_mm_mean", "approach_translation_mm_p90", "approach_within_20mm_fraction", "approach_rotation_rad_median", "all_translation_mm_median")} for k, v in wp_err[name].items()}
    summ["tokens_minus_state_held_out_approach"] = agg([ap(a["held_out_val"]) - ap(b["held_out_val"]) for a, b in zip(rows["attention_tokens_state"], rows["state_only_every8"])])
    C, Gd = np.array(att_cam), np.array(att_grid)
    ent = -(Gd.reshape(len(Gd), -1) * np.log(Gd.reshape(len(Gd), -1) + 1e-12)).sum(1)
    summ["attention_held_out_approach"] = {"rows": int(len(C)), "mass_by_camera": dict(zip(["agentview_left", "agentview_right", "eye_in_hand"], C.mean(0).tolist())),
                                           "entropy_nats_median": float(np.median(ent)), "uniform_entropy_nats": float(np.log(N_TOK)),
                                           "top10_token_mass_median": float(np.median(np.sort(Gd.reshape(len(Gd), -1), axis=1)[:, -10:].sum(1))),
                                           "mean_grid_by_camera_8x8": {c: Gd.mean(0)[j].reshape(8, 8).round(5).tolist() for j, c in enumerate(["agentview_left", "agentview_right", "eye_in_hand"])},
                                           "note": "averaged over attention heads and seeds; a diagnostic of where the readout looks, not evidence of causal grounding"}
    res["summary"] = summ
    res["decision"] = decide(summ["attention_tokens_state"]["held_out_approach"]["mean"], REF["state_only_cascade_f011"])
    res["decision_against_matched_state_only"] = decide(summ["attention_tokens_state"]["held_out_approach"]["mean"], summ["state_only_every8"]["held_out_approach"]["mean"])
    for R in rows.values():
        for r in R:
            for k in r:
                r[k].pop("_chunk", None)
    res["per_seed_metrics"] = rows
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"summary": {k: {kk: v[kk] for kk in ("held_out_approach", "in_sample_approach", "gap")} for k, v in summ.items() if isinstance(v, dict) and "held_out_approach" in v},
                      "tokens_minus_state": summ["tokens_minus_state_held_out_approach"], "decision": res["decision"], "decision_matched": res["decision_against_matched_state_only"]}, indent=1, default=float))


def cascade_lut(data, eps, b_predict, lut, std, mean):
    """F011 cascade with the waypoint looked up from precomputed attention-head predictions."""
    return F11.cascade({d: {**data[d], "_key": d} for d in eps}, eps, b_predict, lambda D, t: lut[(D["_key"], t)][0], std, mean)


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "tokens":
        tokens(a[2])
    elif len(a) > 2 and a[1] == "run":
        run(a[2])
    else:
        sys.exit(__doc__)
