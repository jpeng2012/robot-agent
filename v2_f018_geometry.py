#!/usr/bin/env python3
"""F018: geometric action representations for a goal-conditioned VLA, offline part.

  <simulator env python> v2_f018_geometry.py analyze <out.json>   smoothness, conditioning, coordination, chord deviation
  <training env python>  v2_f018_geometry.py learn <out.json>     lightweight predictors (state, state+history, frozen vision+state)
                                                                  and constant-motion / zero baselines; held-out errors in mm and rad
  <training env python>  v2_f018_geometry.py learn-goal <out.json> privileged diagnostic: state+history+goal pose (planner grasp / expert end pose)

Targets come from REALIZED end-effector poses of the expert recordings (obs.eef_pos / obs.eef_quat), never from planner
waypoints or commanded controller targets. Frame convention (the controller's own): positions and rotations are
expressed in the robot base frame at the current step t (yaw of obs.base_pose[t]); a relative rotation is the
left-multiplied (spatial) increment R_{t+k} R_t^T, as a rotation vector. With R_b = Rz(yaw_t):
    dp_k = R_b^T (p_{t+k} - p_t),   dR_k = R_b^T R_{t+k} R_t^T R_b,   k = 1..H (H = 10)
  A  short-horizon relative target  [dp_10, rotvec(dR_10)]                   6 numbers
  B  short-horizon trajectory       [dp_k, rotvec(dR_k)] for k = 1..10       60 numbers
  raw  the existing target: the next 10 recorded 12-D actions, arm channels (normalized commands, +-1 = 0.05 m / 0.5 rad)
Rows: every step of the planner's arm motion (retreat rows excluded) whose horizon stays inside the exported segment."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import v2_dataset as DS  # noqa: E402
import v2_f005_diagnose as F5  # noqa: E402
import v2_f008_oracle as F8  # noqa: E402

H = 10
GROUPS = ("approach", "grasp", "lift", "extraction")
FEAT_DIR = ROOT / "traces/v2/f011/features"                            # frozen SmolVLA VLM features (F011), every 4th row
PRED = ROOT / "traces/v2/f018/predictions.npz"
SEEDS = (0, 1, 2)
NET = {"hidden": [512, 512], "epochs": 40, "batch": 256, "lr": 1e-3, "weight_decay": 1e-4}
MOVE_MM = 5.0                                                           # "moving" threshold for the coordination statistic


def Rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    z, o = np.zeros_like(yaw), np.ones_like(yaw)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def mats(q_wxyz):
    q = np.asarray(q_wxyz, float)
    return Rotation.from_quat(np.concatenate([q[..., 1:], q[..., :1]], -1)).as_matrix()


def rel(p, R, yaw, t, k):
    """Relative pose of step t+k with respect to step t, in the base frame at t."""
    Rb = Rz(yaw[t])
    dp = Rb.T @ (p[t + k] - p[t])
    dR = Rb.T @ R[t + k] @ R[t].T @ Rb
    return np.concatenate([dp, Rotation.from_matrix(dR).as_rotvec()])


def episode(ep_dir):
    """Per-row targets of one episode: A (6), B (10x6), raw (10x6), history (6, the last 10 realized steps), phase group,
    26-D base-frame state, commanded 10-step displacement (6)."""
    ep = ROOT / ep_dir
    meta, S = DS.load_episode(ep)
    n = F5.segment_length(meta, S)
    p, R, yaw = S["obs.eef_pos"][:n].astype(float), mats(S["obs.eef_quat"][:n]), S["obs.base_pose"][:n, 2].astype(float)
    A = S["action"][:n].astype(float)
    X = DS.policy_state(S, "base")[:n].astype(np.float32)
    grp = [F5.phase_group(meta["phases"][l]) if l >= 0 else "other" for l in S["label.phase"][:n]]
    rows = [t for t in range(n - H) if grp[t] in GROUPS and not any(np.abs(A[t:t + H, 7:11]).max(1) > 0)]       # no base/torso motion inside the window
    out = {"t": np.array(rows), "group": np.array([grp[t] for t in rows]), "X": X[rows], "n": n, "meta": meta}
    out["B"] = np.array([[rel(p, R, yaw, t, k) for k in range(1, H + 1)] for t in rows])
    out["A"] = out["B"][:, -1]
    out["hist"] = np.array([rel(p, R, yaw, max(t - H, 0), t - max(t - H, 0)) for t in rows])                          # realized motion over the previous <=10 steps
    out["hist_steps"] = np.array([t - max(t - H, 0) for t in rows])
    out["raw"] = A[np.array(rows)[:, None] + np.arange(H)][..., :6]
    out["cmd10"] = out["raw"].sum(1) * np.r_[[0.05] * 3, [0.5] * 3]          # commanded displacement over the 10 steps (base frame; commands are per-step deltas)
    out["p"], out["R"], out["yaw"] = p, R, yaw
    return out


def load():
    src, val = F8.episodes()
    train = [e["source"] for e in src]
    return {d: episode(d) for d in train + val}, train, val


# ---------------------------------------------------------------------------------------------------------------------- analyze
def roughness(Y, t, eps_of):
    """Mean change of the target between consecutive steps of the same episode, relative to its spread (lower = smoother);
    and the fraction of variance a centered 5-step moving average removes (high-frequency content)."""
    Y = Y.reshape(len(Y), -1)
    d, hf, sd = [], [], Y.std(0).mean() + 1e-12
    for e in np.unique(eps_of):
        m = eps_of == e
        y, tt = Y[m], t[m]
        cons = np.diff(tt) == 1
        d.append(np.linalg.norm(np.diff(y, axis=0)[cons], axis=1))
        if len(y) >= 5:
            k = np.ones(5) / 5
            sm = np.stack([np.convolve(y[:, j], k, mode="same") for j in range(y.shape[1])], 1)[2:-2]
            hf.append(((y[2:-2] - sm) ** 2).sum(1))
    d, hf = np.concatenate(d), np.concatenate(hf)
    return {"consecutive_change_over_spread": float(d.mean() / (np.linalg.norm(Y - Y.mean(0), axis=1).mean() + 1e-12)), "high_frequency_variance_fraction": float(hf.mean() / ((Y - Y.mean(0)) ** 2).sum(1).mean())}


def analyze(out):
    data, train, val = load()
    allr = {k: np.concatenate([data[d][k] for d in train + val]) for k in ("A", "B", "raw", "cmd10", "group", "t")}
    epid = np.concatenate([[i] * len(data[d]["t"]) for i, d in enumerate(train + val)])
    res = {"feature": "V2-F018", "episodes": {"train": len(train), "held_out": len(val)}, "rows": int(len(epid)), "horizon_steps": H, "frame": "base frame at t, left-multiplied rotation increments (controller convention)",
           "by_group": {}}
    for g in GROUPS + ("all",):
        m = np.ones(len(epid), bool) if g == "all" else allr["group"] == g
        A, B, raw, cmd = allr["A"][m], allr["B"][m], allr["raw"][m], allr["cmd10"][m]
        tr, rv = np.linalg.norm(A[:, :3], axis=1) * 1000, np.linalg.norm(A[:, 3:], axis=1)
        # chord deviation: how far the realized path within the window leaves the straight line between its endpoints
        chord = np.linalg.norm(B[:, :, :3] - (np.arange(1, H + 1) / H)[None, :, None] * B[:, -1:, :3], axis=2).max(1) * 1000
        rchord = []
        for b in B:
            r_end = Rotation.from_rotvec(b[-1, 3:])
            dev = [ (Rotation.from_rotvec(b[k, 3:]) * (r_end ** ((k + 1) / H)).inv()).magnitude() for k in range(H)]
            rchord.append(max(dev))
        dz, dxy = np.abs(A[:, 2]) * 1000, np.linalg.norm(A[:, :2], axis=1) * 1000
        ratio = np.linalg.norm(A[:, :3], axis=1) / np.maximum(np.linalg.norm(cmd[:, :3], axis=1), 1e-9)
        res["by_group"][g] = {
            "rows": int(m.sum()),
            "A_translation_mm": {"mean": float(tr.mean()), "p95": float(np.percentile(tr, 95)), "max": float(tr.max())},
            "A_rotation_rad": {"mean": float(rv.mean()), "p95": float(np.percentile(rv, 95)), "max": float(rv.max())},
            "rotation_vector_well_conditioned": bool(rv.max() < 0.5 * np.pi),
            "smoothness": {"raw_per_step_command": roughness(raw[:, 0], allr["t"][m], epid[m]), "raw_10_commands": roughness(raw, allr["t"][m], epid[m]),
                           "commanded_10_step_displacement": roughness(cmd, allr["t"][m], epid[m]), "A_realized_10_step": roughness(A, allr["t"][m], epid[m]), "B_realized_trajectory": roughness(B, allr["t"][m], epid[m])},
            "realized_over_commanded_10_step_translation": {"median": float(np.median(ratio)), "p10": float(np.percentile(ratio, 10)), "p90": float(np.percentile(ratio, 90))},
            "chord_deviation_of_endpoint_interpolation": {"translation_mm_mean": float(chord.mean()), "translation_mm_p95": float(np.percentile(chord, 95)), "translation_mm_max": float(chord.max()),
                                                          "rotation_rad_mean": float(np.mean(rchord)), "rotation_rad_max": float(np.max(rchord))},
            "simultaneous_lift_and_horizontal_motion_fraction": float(((dz >= MOVE_MM) & (dxy >= MOVE_MM)).mean()),
            "vertical_only_fraction": float(((dz >= MOVE_MM) & (dxy < MOVE_MM)).mean()), "horizontal_only_fraction": float(((dz < MOVE_MM) & (dxy >= MOVE_MM)).mean())}
    # numerical stability of the orientation encoding: quaternion sign flips in the recordings, and the rotation-vector round trip
    flips, worst = 0, 0.0
    for d in train + val:
        q = data[d]["R"]
        qq = Rotation.from_matrix(q).as_quat()
        flips += int((np.sum(qq[1:] * qq[:-1], 1) < 0).sum())
        for b in data[d]["B"][::17]:
            for v in b[:, 3:]:
                worst = max(worst, float(np.abs(Rotation.from_matrix(Rotation.from_rotvec(v).as_matrix()).as_rotvec() - v).max()))
    res["orientation"] = {"raw_quaternion_sign_flips_between_consecutive_steps": flips, "rotation_vector_round_trip_max_abs_error": worst,
                          "note": "relative rotation vectors are unique and smooth while the angle stays below pi; absolute quaternions need sign handling"}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({g: {k: res["by_group"][g][k] for k in ("A_translation_mm", "chord_deviation_of_endpoint_interpolation", "simultaneous_lift_and_horizontal_motion_fraction")} for g in res["by_group"]}, indent=1))


# ---------------------------------------------------------------------------------------------------------------------- learn
def feature_rows(data, d, every=4):
    z = np.load(FEAT_DIR / f"{Path(d).parent.name}__{Path(d).name}.npz")
    frow = {int(r): i for i, r in enumerate(z["rows"])}
    e = data[d]
    keep = np.array([int(t) in frow for t in e["t"]])
    return keep, z["features"].astype(np.float32)[[frow[int(t)] for t in e["t"][keep]]]


def errors(kind, Yp, Y):
    """Physical errors: translation (mm) and rotation (rad), at the endpoint and, for B, over the trajectory."""
    if kind == "raw":
        dp = (Yp.reshape(-1, H, 6).sum(1) - Y.reshape(-1, H, 6).sum(1)) * np.r_[[0.05] * 3, [0.5] * 3]
        return {"commanded_10_step_translation_mm": np.linalg.norm(dp[:, :3], axis=1) * 1000, "commanded_10_step_rotation_rad": np.linalg.norm(dp[:, 3:], axis=1)}
    P, T = Yp.reshape(-1, H, 6) if kind == "B" else Yp.reshape(-1, 1, 6), Y.reshape(-1, H, 6) if kind == "B" else Y.reshape(-1, 1, 6)
    te = np.linalg.norm(P[..., :3] - T[..., :3], axis=-1) * 1000
    re = (Rotation.from_rotvec(P[..., 3:].reshape(-1, 3)) * Rotation.from_rotvec(T[..., 3:].reshape(-1, 3)).inv()).magnitude().reshape(te.shape)
    out = {"endpoint_translation_mm": te[:, -1], "endpoint_rotation_rad": re[:, -1]}
    if kind == "B":
        out.update({"trajectory_mean_translation_mm": te.mean(1), "trajectory_max_translation_mm": te.max(1), "trajectory_mean_rotation_rad": re.mean(1)})
    return out


def goal_rows(d, e):
    """DIAGNOSTIC ONLY (privileged): goal pose relative to the end effector, base frame at t. Before and during the grasp the
    frozen planner's selected grasp (F009); after it, the expert's realized pose at the end of the extraction segment."""
    import v2_f009_intent as F9
    gp, gR = F9.selected_grasp(ROOT / d)[:2]
    p, Rm, yaw, n = e["p"], e["R"], e["yaw"], e["n"]
    out = []
    for t, g in zip(e["t"], e["group"]):
        tp, tR = (np.asarray(gp, float), np.asarray(gR, float)) if g in ("approach", "grasp") else (p[n - 1], Rm[n - 1])
        Rb = Rz(yaw[t])
        out.append(np.concatenate([Rb.T @ (tp - p[t]), Rotation.from_matrix(Rb.T @ tR @ Rm[t].T @ Rb).as_rotvec(), [float(g in ("approach", "grasp"))]]))
    return np.array(out)


def learn(out, input_sets=("state", "state_hist", "vision_state"), kinds=("A", "B", "raw"), baselines=True, save_predictions=True):
    import torch
    data, train, val = load()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def stack(eps, inputs, kind):
        Xs, Ys, G, T, E = [], [], [], [], []
        for d in eps:
            e = data[d]
            keep, F = feature_rows(data, d)
            x = [e["X"][keep]]
            if "hist" in inputs:
                x.append(e["hist"][keep])
            if "vision" in inputs:
                x.append(F)
            if "goal" in inputs:
                x.append(goal_rows(d, e)[keep])
            Xs.append(np.concatenate(x, 1))
            y = {"A": e["A"], "B": e["B"].reshape(len(e["t"]), -1), "raw": e["raw"].reshape(len(e["t"]), -1)}[kind]
            Ys.append(y[keep])
            G.append(e["group"][keep])
            T.append(e["t"][keep])
            E += [d] * int(keep.sum())
        return np.concatenate(Xs).astype(np.float32), np.concatenate(Ys).astype(np.float32), np.concatenate(G), np.concatenate(T), np.array(E)

    def fit(Xtr, Ytr, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-6                     # training-only normalization
        ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-9
        dims = [Xtr.shape[1]] + NET["hidden"]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.GELU()]
        net = torch.nn.Sequential(*layers, torch.nn.Linear(dims[-1], Ytr.shape[1])).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=NET["lr"], weight_decay=NET["weight_decay"])
        Xt, Yt = torch.tensor((Xtr - xm) / xs, device=dev), torch.tensor((Ytr - ym) / ys, device=dev)
        g = torch.Generator(device="cpu").manual_seed(seed)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, NET["epochs"])
        for _ in range(NET["epochs"]):
            for idx in torch.randperm(len(Xt), generator=g).split(NET["batch"]):
                loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        return lambda X: net(torch.tensor((X - xm) / xs, device=dev)).detach().cpu().numpy() * ys + ym

    res = {"feature": "V2-F018", "rows_every": 4, "net": NET, "seeds": SEEDS, "inputs": {"state_hist_goal": "PRIVILEGED DIAGNOSTIC: state + history + goal pose relative to the end effector (frozen planner grasp before lift, expert extraction-end pose after) + goal-type flag", "state": "26-D base-frame state (F004 policy state)", "state_hist": "state + realized end-effector motion over the previous 10 steps (proprioceptive)",
           "vision_state": "state + frozen SmolVLA VLM features (F011: 3 camera image-token means + instruction-token mean, 3840-D)"}, "results": {}}
    preds = {}
    for kind in kinds:
        for inputs in input_sets:
            Xtr, Ytr, _, _, _ = stack(train, inputs, kind)
            Xva, Yva, Gva, Tva, Eva = stack(val, inputs, kind)
            per_seed, P_all = [], []
            for s in SEEDS:
                P = fit(Xtr, Ytr, s)(Xva)
                P_all.append(P)
                per_seed.append(errors(kind, P, Yva))
            r2 = 1 - ((np.mean(P_all, 0) - Yva) ** 2).sum(0) / ((Yva - Ytr.mean(0)) ** 2).sum(0)
            res["results"][f"{kind}/{inputs}"] = summarize(per_seed, Gva) | {"r2_mean_over_dims_seed_mean_prediction": float(np.mean(r2))}
            preds[f"{kind}/{inputs}"] = np.mean(P_all, 0)
            print(kind, inputs, json.dumps({k: v["all"]["mean"] for k, v in res["results"][f"{kind}/{inputs}"]["metrics"].items()}), flush=True)
        if not baselines:
            continue
        # baselines on the same held-out rows
        _, Yva, Gva, Tva, Eva = stack(val, "state", kind)
        _, Ytr, _, _, _ = stack(train, "state", kind)
        Xh = np.concatenate([data[d]["hist"][feature_rows(data, d)[0]] for d in val])
        hs = np.concatenate([data[d]["hist_steps"][feature_rows(data, d)[0]] for d in val])
        if kind != "raw":
            const = np.zeros_like(Yva)
            for i, (h, ns) in enumerate(zip(Xh, hs)):
                if ns == 0:
                    continue
                rv = Rotation.from_rotvec(h[3:])
                ks = range(1, H + 1) if kind == "B" else [H]
                const[i] = np.concatenate([np.concatenate([h[:3] * k / ns, (rv ** (k / ns)).as_rotvec()]) for k in ks])
            base = {"zero_motion": np.zeros_like(Yva), "constant_motion": const, "training_mean": np.broadcast_to(Ytr.mean(0), Yva.shape)}
        else:
            prev_cmd = []
            for d in val:
                keep = feature_rows(data, d)[0]
                e = data[d]
                ep = ROOT / d
                _, S = DS.load_episode(ep)
                A = S["action"][:e["n"]].astype(float)
                prev_cmd.append(np.repeat(A[np.maximum(e["t"][keep] - 1, 0)][:, None, :6], H, 1).reshape(int(keep.sum()), -1))
            base = {"zero_motion": np.zeros_like(Yva), "hold_previous_command": np.concatenate(prev_cmd), "training_mean": np.broadcast_to(Ytr.mean(0), Yva.shape)}
        for name, P in base.items():
            res["results"][f"{kind}/{name}"] = summarize([errors(kind, P, Yva)], Gva)
            print(kind, name, json.dumps({k: v["all"]["mean"] for k, v in res["results"][f"{kind}/{name}"]["metrics"].items()}), flush=True)
    # held-out predictions with their row identities, for the scratch error-injection condition
    _, YA, GA, TA, EA = stack(val, "state", "A")
    PRED.parent.mkdir(parents=True, exist_ok=True)
    if save_predictions:
        np.savez(PRED, episode=EA, t=TA, group=GA, A_true=YA, B_true=stack(val, "state", "B")[1], **{k.replace("/", "__"): v for k, v in preds.items()})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))


def summarize(per_seed, G):
    """Mean over seeds of per-row error statistics, overall and by phase group."""
    out = {"metrics": {}}
    for k in per_seed[0]:
        out["metrics"][k] = {}
        for g in GROUPS + ("all",):
            m = np.ones(len(G), bool) if g == "all" else G == g
            if not m.any():
                continue
            v = np.array([s[k][m] for s in per_seed])
            out["metrics"][k][g] = {"mean": float(v.mean()), "median": float(np.median(v, 1).mean()), "p90": float(np.percentile(v, 90, axis=1).mean()), "seed_sd_of_mean": float(v.mean(1).std()), "rows": int(m.sum())}
    return out


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "analyze":
        analyze(a[2])
    elif len(a) > 2 and a[1] == "learn":
        learn(a[2])
    elif len(a) > 2 and a[1] == "learn-goal":           # privileged diagnostic: is the approach target learnable given the goal?
        learn(a[2], input_sets=("state_hist_goal",), kinds=("A", "B", "raw"), baselines=False, save_predictions=False)
    else:
        sys.exit(__doc__)
