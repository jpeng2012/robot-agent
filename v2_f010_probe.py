#!/usr/bin/env python3
"""F010: structured-input information-sufficiency probe. A small MLP, without images, predicts the expert's action chunk
from the 26-D robot state plus 6 channels of privileged planner geometry. Training environment's Python (numpy, torch).
PRIVILEGED-INFORMATION DIAGNOSTIC; no SmolVLA, no simulation.

  <simulator env python> v2_f010_probe.py check <out.json>    waypoint reconstruction, timing and the command-to-action identity
  <training env python>  v2_f010_probe.py run   <out.json>    train and evaluate every variant and seed

Variants (identical network, training and evaluation; only channels 26-31 differ):
  A  grasp     the planner's selected grasp pose relative to the current hand (F009 channels)
  B  waypoint  the endpoint of the planner's current route segment relative to the hand: the hand-pose waypoint the
               executor is heading for at step t (the route waypoint in the free approach, the segment target elsewhere)
  L  command   leakage control: the executor's per-step commanded target relative to the hand. The recorded action is
               a fixed function of it (translation 0.8 x (command - hand), length-capped; rotation 0.5 x axis-angle,
               clipped), so it carries the answer for the first chunk position. It is not evidence of sufficiency.
  0  none      the 26-D state alone (no planner geometry)

Rows of the base retreat (before planning; arm idle) are excluded from training and evaluation for every variant."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_dataset as DS  # noqa: E402
import v2_f005_diagnose as F5  # noqa: E402
import v2_f006_scaling as F6  # noqa: E402
import v2_f008_oracle as F8  # noqa: E402
import v2_f009_intent as F9  # noqa: E402

ROOT = Path(__file__).resolve().parent
H, STRIDE = 50, 8
VARIANTS = ("A_grasp", "B_waypoint", "L_command", "0_state_only")
SEEDS = (0, 1, 2)
NET = {"hidden": [512, 512], "epochs": 40, "batch": 512, "lr": 1e-3, "weight_decay": 1e-4, "internal_val_episodes": 10}
A_MAX, NONE_MIN, REF_SMOLVLA, REF_HOLD = 0.246, 0.317, 0.352, 0.184


def episode_rows(ep_dir):
    """Per-row planner geometry for one recorded episode (only rows of the frozen planner's arm motion; retreat rows are None).
    Returns (meta, steps, n, rows) with rows[t] = {"grasp": (p, R), "waypoint": (p, R), "command": (p, R), "seg_fit_m": d} or None."""
    ep = Path(ep_dir)
    meta, S = DS.load_episode(ep)
    n = F5.segment_length(meta, S)
    tr = json.loads((ep / "v1_trace.json").read_text())
    xt, R0 = tr["extraction_trace"], len((tr.get("retreat_trace") or {}).get("trace") or [])
    gp, gR, _ = F9.selected_grasp(ep)
    col = json.loads((ep / "collection.json").read_text())
    ch = col["v1_result"]["integration"]["phases"]["planning"]["chosen_grasp"]
    seed = col["v1_result"]["seed"]
    cand = next(c for c in json.loads((ep / "grasps" / f"seed_{seed}.json").read_text())["grasps"] if all(c.get(k) == ch.get(k) for k in F9.ID_FIELDS))
    route = [(np.array(p, float), np.array(R, float)) for p, R in cand["waypoints"]] + [(np.array(cand["pre"], float), gR)]      # the free route ends at the pre-grasp pose
    names = [r["phase"] for r in xt]
    # segment target of every contiguous phase run: the command at its last row (holds and straight tracks converge on it);
    # the two descent speeds are one segment
    run_end = {}
    k = 0
    while k < len(xt):
        j = k
        same = (lambda a, b: a == b or {a, b} <= {"descend_fast", "descend"})
        while j + 1 < len(xt) and same(names[j + 1], names[k]):
            j += 1
        for i in range(k, j + 1):
            run_end[i] = (np.array(xt[j]["cmd_pos"], float), F9.quat_mat(xt[j]["cmd_quat"]))
        k = j + 1
    start = S["obs.eef_pos"][R0]                                         # the hand before the first arm action
    rows = [None] * n
    for t in range(R0, n):
        r = xt[t - R0]                                                  # record k holds the command for action R0 + k
        cmd = (np.array(r["cmd_pos"], float), F9.quat_mat(r["cmd_quat"]))
        fit = 0.0
        if r["phase"] == "transit" and route:
            pts = [start] + [p for p, _ in route]                       # the route polyline from the approach start (the look-ahead command can already be on the last leg)
            dist = []
            for a, b in zip(pts[:-1], pts[1:]):
                ab = b - a
                u = float(np.clip((cmd[0] - a) @ ab / max(ab @ ab, 1e-12), 0, 1))
                dist.append(float(np.linalg.norm(cmd[0] - a - u * ab)))
            s = int(np.argmin(dist))
            way, fit = route[s], dist[s]
        else:
            way = run_end[t - R0]
        rows[t] = {"grasp": (gp, gR), "waypoint": way, "command": cmd, "seg_fit_m": fit}
    return meta, S, n, rows


def features(meta, S, n, rows, variant):
    X0 = DS.policy_state(S, "base")[:n]
    keep = np.array([r is not None for r in rows])
    if variant == "0_state_only":
        return np.concatenate([X0, np.zeros((n, 6))], axis=1), keep
    key = {"A_grasp": "grasp", "B_waypoint": "waypoint", "L_command": "command"}[variant]
    extra = np.zeros((n, 6))
    for t in np.nonzero(keep)[0]:
        p, R = rows[t][key]
        extra[t] = F9.relative_target(S["obs.eef_pos"][t], S["obs.eef_quat"][t], p, R)
    return np.concatenate([X0, extra], axis=1), keep


def check(out):
    """Timing and reconstruction checks on every training and held-out episode."""
    src, val = F8.episodes()
    fit, idn, idn_rot, n_route, n_rows, ret, by_phase = [], [], [], [], 0, 0, {}
    for d in [e["source"] for e in src] + val:
        meta, S, n, rows = episode_rows(ROOT / d)
        tr = json.loads((ROOT / d / "v1_trace.json").read_text())["extraction_trace"]
        R0 = len((json.loads((ROOT / d / "v1_trace.json").read_text()).get("retreat_trace") or {}).get("trace") or [])
        ret += R0
        for t in range(R0 + 1, n):
            r, prev = tr[t - R0], tr[t - R0 - 1]
            n_rows += 1
            if r["phase"] == "transit":
                fit.append(rows[t]["seg_fit_m"])
            dv = 0.8 * (np.array(r["cmd_pos"]) - np.array(prev["eef"]))
            a = np.array(r["action_dpos"])
            if np.linalg.norm(dv) <= 0.0049:                            # below every translation cap
                idn.append(float(np.abs(a - dv).max()))
                by_phase.setdefault(r["phase"], []).append(float(np.abs(a - dv).max()))
            else:                                                       # capped: same direction
                idn_rot.append(float(1 - (a @ dv) / (np.linalg.norm(a) * np.linalg.norm(dv) + 1e-12)))
    res = {"feature": "V2-F010", "episodes": len(src) + len(val), "rows_checked": n_rows, "retreat_rows_excluded": ret,
           "timing": "trace record k holds the command used for action R0 + k, computed from the observation of row R0 + k (R0 = retreat steps)",
           "command_to_action_identity": {"uncapped_rows": len(idn), "max_abs_difference_m": max(idn), "capped_rows": len(idn_rot), "max_direction_mismatch_1_minus_cos": max(idn_rot),
                                          "max_abs_difference_m_by_phase": {k: max(v) for k, v in sorted(by_phase.items())},
                                          "relation": "action translation (world) = 0.8 x (command - hand before the action), capped in length; recorded with 5-decimal rounding"},
           "route_waypoint_reconstruction": {"transit_rows": len(fit), "command_to_chosen_segment_distance_m": {"median": float(np.median(fit)), "p99": float(np.percentile(fit, 99)), "max": float(np.max(fit))},
                                             "method": "the per-step command lies on the route polyline (approach start -> recorded route waypoints -> pre-grasp pose); the waypoint is the end of the segment that contains it"}}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def build(variant):
    """Arrays for one variant: training rows (all rows), and stride-8 evaluation chunks for the three evaluation sets."""
    src, val = F8.episodes()
    sub = json.loads(F6.SUBSETS.read_text())
    by = {e["episode_index"]: e["source"] for e in src}
    data = {}
    for e in src:
        meta, S, n, rows = episode_rows(ROOT / e["source"])
        X, keep = features(meta, S, n, rows, variant)
        data[e["source"]] = (meta, S, n, X, keep)
    for d in val:
        meta, S, n, rows = episode_rows(ROOT / d)
        X, keep = features(meta, S, n, rows, variant)
        data[d] = (meta, S, n, X, keep)
    sets = {"held_out_val": val, "in_sample_27": [by[i] for i in sub["evaluation_episodes"]["in_sample_27"]["episodes"]], "outside_54": [by[i] for i in sub["evaluation_episodes"]["outside_54"]["episodes"]]}
    return data, [e["source"] for e in src], sets


def chunks(data, eps, every=1):
    X, Y, M = [], [], []
    for d in eps:
        meta, S, n, x, keep = data[d]
        A = S["action"][:n]
        for t in range(0, n, every):
            if keep[t]:
                g, pad = F5.chunk_targets(A, t, H)
                X.append(x[t])
                Y.append(g)
                M.append(~pad)
    return np.array(X, np.float32), np.array(Y, np.float32), np.array(M)


def train(variant, seed, data, train_eps, a_mean, a_std, dev):
    import torch
    rng = np.random.default_rng(100 + seed)
    eps = list(train_eps)
    rng.shuffle(eps)
    iv, tr = eps[:NET["internal_val_episodes"]], eps[NET["internal_val_episodes"]:]
    Xt, Yt, Mt = chunks(data, tr)
    Xv, Yv, Mv = chunks(data, iv)
    x_mu, x_sd = Xt.mean(0), Xt.std(0)
    x_sd = np.where(x_sd > 1e-8, x_sd, 1.0)                              # training-only input statistics
    nz = lambda X: (X - x_mu) / x_sd
    ny = lambda Y: (Y - a_mean) / a_std
    torch.manual_seed(seed)
    layers, w = [], 32
    for h in NET["hidden"]:
        layers += [torch.nn.Linear(w, h), torch.nn.GELU()]
        w = h
    net = torch.nn.Sequential(*layers, torch.nn.Linear(w, H * 12)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=NET["lr"], weight_decay=NET["weight_decay"])
    T = lambda a: torch.tensor(a, device=dev)
    Xt_, Yt_, Mt_ = T(nz(Xt)), T(ny(Yt)), T(Mt.astype(np.float32))
    Xv_, Yv_, Mv_ = T(nz(Xv)), T(ny(Yv)), T(Mv.astype(np.float32))
    loss_w = torch.ones(12, device=dev)
    loss_w[DS.ACTION_UNUSED] = 0.0
    def loss(X, Y, M):
        P = net(X).view(-1, H, 12)
        return (((P - Y) ** 2) * loss_w * M[..., None]).sum() / (M.sum() * loss_w.sum())
    best, best_state, curve = 1e9, None, []
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(NET["epochs"]):
        net.train()
        perm = torch.randperm(len(Xt_), generator=g)
        for i in range(0, len(perm), NET["batch"]):
            b = perm[i:i + NET["batch"]].to(dev)
            opt.zero_grad()
            l = loss(Xt_[b], Yt_[b], Mt_[b])
            l.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(loss(Xv_, Yv_, Mv_))
        curve.append(v)
        if v < best:
            best, best_state = v, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    def predict(X):
        with torch.no_grad():
            P = net(T(nz(np.asarray(X, np.float32)))).view(-1, H, 12).cpu().numpy()
        return P * a_std + a_mean
    return predict, {"internal_val_loss_curve": curve, "best_epoch": int(np.argmin(curve)) + 1, "train_rows": int(len(Xt)), "internal_val_rows": int(len(Xv)), "internal_val_episodes": len(iv)}


def evaluate_set(predict, data, eps, std, mean):
    X, G, PAD, PH, PREV, NT, EP = [], [], [], [], [], [], []
    for d in eps:
        meta, S, n, x, keep = data[d]
        A = S["action"][:n].astype(np.float32)
        ts = [t for t in range(0, n, STRIDE) if keep[t]]
        nt = F6.near_transition(meta, S, n, ts)
        for j, t in enumerate(ts):
            g, pad = F5.chunk_targets(A, t, H)
            X.append(x[t])
            G.append(g)
            PAD.append(pad)
            PH.append(F5.phase_group(meta["phases"][S["label.phase"][t]]))
            PREV.append(np.repeat(A[max(t - 1, 0)][None], H, 0))
            NT.append(bool(nt[j]))
            EP.append(meta["seed"])
    P = predict(np.array(X))
    G, PAD, PREV, NT = np.stack(G), np.stack(PAD), np.stack(PREV), np.array(NT)
    m = F5.openloop_metrics(P, G, PAD, std, PH, np.broadcast_to(mean, P.shape), PREV)
    m["near_transitions"] = F6.transition_split(P, G, PAD, PREV, std, NT)
    m["samples_by_phase"] = {p: PH.count(p) for p in sorted(set(PH))}
    return m


def run(out):
    import torch
    dev = "cpu"
    if torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda").add_(1)                       # the simulator environment's torch has no kernels for this GPU
            dev = "cuda"
        except Exception:
            dev = "cpu"
    st = json.loads(F5.STATS.read_text())["action"]
    std, mean = np.asarray(st["std"], float), np.asarray(st["mean"], float)
    std1 = np.where(std > 0, std, 1.0)
    a_mean, a_std = mean.astype(np.float32), std1.astype(np.float32)
    res = {"feature": "V2-F010", "warning": "privileged-information diagnostic", "network": NET, "chunk": H, "device": dev, "seeds": list(SEEDS), "variants": {}}
    for v in VARIANTS:
        data, train_eps, sets = build(v)
        runs = []
        for s in SEEDS:
            predict, info = train(v, s, data, train_eps, a_mean, a_std, dev)
            runs.append({"seed": s, **info, "sets": {k: evaluate_set(predict, data, eps, std1, mean) for k, eps in sets.items()}})
        agg = lambda f: {"mean": float(np.mean([f(r) for r in runs])), "min": float(np.min([f(r) for r in runs])), "max": float(np.max([f(r) for r in runs]))}
        ap = lambda s: (lambda r: r["sets"][s]["by_phase_executed_positions"]["approach"]["arm_error_over_std"])
        res["variants"][v] = {"runs": runs, "held_out_approach": agg(ap("held_out_val")), "in_sample_approach": agg(ap("in_sample_27")),
                              "gap": agg(lambda r: ap("held_out_val")(r) - ap("in_sample_27")(r))}
        print(v, json.dumps({k: res["variants"][v][k] for k in ("held_out_approach", "in_sample_approach", "gap")}), flush=True)
    res["decision"] = decide(res["variants"]["A_grasp"]["held_out_approach"]["mean"], res["variants"]["B_waypoint"]["held_out_approach"]["mean"])
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["decision"], indent=1))


def decide(a, b):
    """The predeclared F010 rule on held-out approach error (mean over seeds)."""
    if a <= A_MAX:
        label = "A sufficient: final grasp information is sufficient for a simple predictor"
    elif b <= A_MAX:
        label = "B sufficient, A not: intermediate waypoint intent is important"
    elif a > NONE_MIN and b > NONE_MIN:
        label = "neither sufficient: investigate the delta-action representation and controller behaviour"
    else:
        label = "intermediate or ambiguous"
    return {"A_grasp_held_out_approach": a, "B_waypoint_held_out_approach": b, "classification": label, "thresholds": {"sufficient_max": A_MAX, "insufficient_min": NONE_MIN},
            "references": {"smolvla_f004": REF_SMOLVLA, "hold_previous_action": REF_HOLD}}


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "check":
        check(a[2])
    elif len(a) > 2 and a[1] == "run":
        run(a[2])
    else:
        sys.exit(__doc__)
