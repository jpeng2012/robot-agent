#!/usr/bin/env python3
"""F008: oracle target-pose diagnostic for the SmolVLA extraction policy. The measuring cup's ground-truth pose in the
robot base frame is appended to the 26-D state. PRIVILEGED-INFORMATION DIAGNOSTIC, NOT A DEPLOYABLE POLICY.

  <simulator env python> v2_f008_oracle.py check   <out.json>              cup poses present and synchronized in every demonstration
  <training env python>  v2_f008_oracle.py dataset <new_root>              F004 dataset with the 32-D oracle state (videos linked, not re-encoded)
  <training env python>  v2_f008_oracle.py eval <checkpoint> <out.json>    open-loop metrics on the F005-F007 evaluation sets
  <training env python>  v2_f008_oracle.py sensitivity <checkpoint> <out.json>   does the model respond to the cup-pose channels?
  <simulator env python> v2_f008_oracle.py summary <out.json>              against the frozen 26-D references and the decision criteria

State (32-D): the 26 base-frame channels of F004 in their order, then
  cup_x_base, cup_y_base   cup body origin relative to the robot base, rotated into the current base frame (m)
  cup_z                    cup body origin height in the world frame (m), as for the end-effector
  cup_rx, cup_ry, cup_rz   cup orientation in the current base frame as a rotation vector (axis * angle, angle in [0, pi], rad)
The pose is the simulator's value in the observation of step t (read before action t). Quaternions are (w, x, y, z).
A rotation vector is used instead of a quaternion so that the state has exactly 32 channels, the width of the
pretrained SmolVLA state projection: nothing in the model changes. It is discontinuous at a half turn."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_dataset as DS  # noqa: E402
import v2_f005_diagnose as F5  # noqa: E402

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "traces/v2/lerobot/f004_extract108"
ORACLE_NAMES = ["cup_x_base", "cup_y_base", "cup_z", "cup_rx_base", "cup_ry_base", "cup_rz_base"]
STATE_NAMES = DS.BASE_STATE_NAMES + ORACLE_NAMES
REF = {"held_out_approach": 0.352, "in_sample_approach": 0.181, "held_out_arm": 0.187, "displacement_mm": 17.5, "gripper_timing_steps": 5.2}
STRONG_MAX, BAND = 0.246, 0.10


def rotvec(q):
    """Rotation vector of unit quaternions (w, x, y, z); the angle is in [0, pi]."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = q * np.where(q[..., :1] < 0, -1.0, 1.0)
    s = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    ang = 2.0 * np.arctan2(s, q[..., :1])
    return np.where(s > 1e-9, q[..., 1:] / np.maximum(s, 1e-12) * ang, 2.0 * q[..., 1:])


def cup_pose_base(obj_pos, obj_quat, base_pose):
    """Cup pose in the current robot base frame from world-frame arrays of the same step. Works on one step or on arrays."""
    obj_pos, obj_quat, base_pose = (np.asarray(v, float) for v in (obj_pos, obj_quat, base_pose))
    yaw = base_pose[..., 2]
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = obj_pos[..., 0] - base_pose[..., 0], obj_pos[..., 1] - base_pose[..., 1]
    p = np.stack([c * dx + s * dy, -s * dx + c * dy, obj_pos[..., 2]], axis=-1)
    qz = np.stack([np.cos(-yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(-yaw / 2)], axis=-1)
    return np.concatenate([p, rotvec(DS._quat_mul(qz, obj_quat))], axis=-1)


def oracle_state(steps, priv):
    """(T, 32): the F004 base-frame state, then the cup pose of the same row. Row t uses row t only (plus the episode's
    first base pose, as the F004 state does)."""
    return np.concatenate([DS.policy_state(steps, "base"), cup_pose_base(priv["priv.obj_pos"], priv["priv.obj_quat"], steps["obs.base_pose"])], axis=-1)


def episodes():
    src = json.loads((SRC / "meta/v2_source.json").read_text())["episodes"]
    val = [f"traces/v2/f004_val_planner/seed_{s}" for s in range(2000, 2050)
           if (ROOT / f"traces/v2/f004_val_planner/seed_{s}/episode.json").exists() and json.loads((ROOT / f"traces/v2/f004_val_planner/seed_{s}/episode.json").read_text())["outcome"].get("extraction_complete")]
    return src, val


def check(out):
    """Every exported training row and every held-out row has a valid cup pose, and the pose in row t is the cup state
    after step t-1 of the frozen planner's own trace (the observation of step t), not a later one."""
    src, val = episodes()
    res = {"feature": "V2-F008", "training_episodes": len(src), "held_out_episodes": len(val), "rows": 0, "rows_with_valid_cup_pose": 0, "max_abs_diff_to_planner_trace_m": 0.0, "max_abs_diff_if_shifted_one_step_later_m": 0.0, "episodes_checked_against_trace": 0}
    for d, n_exp in [(e["source"], e["steps_exported"]) for e in src] + [(v, None) for v in val]:
        ep = ROOT / d
        meta, S, P = DS.load_episode(ep, privileged=True)
        n = n_exp or F5.segment_length(meta, S)
        res["rows"] += n
        res["rows_with_valid_cup_pose"] += int((P["priv.valid"][:n] & np.isfinite(P["priv.obj_pos"][:n]).all(1) & np.isfinite(P["priv.obj_quat"][:n]).all(1)).sum())
        tr = json.loads((ep / "v1_trace.json").read_text())
        xt, R = tr["extraction_trace"], len((tr.get("retreat_trace") or {}).get("trace") or [])
        cup = np.array([r["cup_pos"] for r in xt])                     # record k: state after extraction step k = observation of step R + k + 1
        t = np.arange(R + 1, min(n, R + len(xt)))
        res["max_abs_diff_to_planner_trace_m"] = max(res["max_abs_diff_to_planner_trace_m"], float(np.abs(P["priv.obj_pos"][t] - cup[t - R - 1]).max()))
        res["max_abs_diff_if_shifted_one_step_later_m"] = max(res["max_abs_diff_if_shifted_one_step_later_m"], float(np.abs(P["priv.obj_pos"][t[:-1]] - cup[t[:-1] - R]).max()))
        res["episodes_checked_against_trace"] += 1
    res["all_rows_valid"] = res["rows"] == res["rows_with_valid_cup_pose"]
    res["synchronized_with_the_observation"] = res["max_abs_diff_to_planner_trace_m"] < 1e-4 < res["max_abs_diff_if_shifted_one_step_later_m"]
    res["note"] = "the planner trace rounds to 5 decimals; a one-step-later pose differs by the cup's motion while it is carried"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def stats_of(x):
    q = lambda p: np.quantile(x, p, axis=0).tolist()
    return {"min": x.min(0).tolist(), "max": x.max(0).tolist(), "mean": x.mean(0).tolist(), "std": x.std(0).tolist(), "count": [int(len(x))], "q01": q(0.01), "q10": q(0.10), "q50": q(0.50), "q90": q(0.90), "q99": q(0.99)}


def dataset(new_root):
    """A copy of the F004 dataset with the 32-D oracle state. Frames, actions, episode boundaries and videos are the
    F004 ones (videos are symbolic links); only observation.state, its metadata and its statistics change. Statistics
    of the six new channels come from the 108 training demonstrations only; the first 26 keep the F004 values."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    new = Path(new_root).resolve()
    assert not new.exists(), "output exists: not overwritten"
    src, _ = episodes()
    (new / "meta/episodes/chunk-000").mkdir(parents=True)
    (new / "data/chunk-000").mkdir(parents=True)
    os.symlink(SRC / "videos", new / "videos")
    shutil.copy(SRC / "meta/tasks.parquet", new / "meta/tasks.parquet")
    tab = pq.read_table(SRC / "data/chunk-000/file-000.parquet")
    old = np.stack(tab.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float32)
    ei = tab.column("episode_index").to_numpy()
    X, per_ep = np.zeros((len(old), 32), np.float32), []
    for e in src:
        _, S, P = DS.load_episode(ROOT / e["source"], privileged=True)
        n, rows = e["steps_exported"], np.nonzero(ei == e["episode_index"])[0]
        assert len(rows) == n and P["priv.valid"][:n].all()
        x = oracle_state(S, P)[:n].astype(np.float32)
        assert np.array_equal(x[:, :26], old[rows]), f"episode {e['episode_index']}: the first 26 channels differ from the F004 export"
        X[rows] = x
        per_ep.append(stats_of(x))
    col = pa.FixedSizeListArray.from_arrays(pa.array(X.reshape(-1), type=pa.float32()), 32)
    pq.write_table(tab.set_column(tab.schema.get_field_index("observation.state"), "observation.state", col), new / "data/chunk-000/file-000.parquet")
    info = json.loads((SRC / "meta/info.json").read_text())
    info["features"]["observation.state"] = {"dtype": "float32", "shape": [32], "names": STATE_NAMES}
    (new / "meta/info.json").write_text(json.dumps(info, indent=4))
    st = json.loads((SRC / "meta/stats.json").read_text())
    add = stats_of(X[:, 26:])
    for k in st["observation.state"]:
        if k != "count":
            st["observation.state"][k] = list(st["observation.state"][k]) + add[k]
    (new / "meta/stats.json").write_text(json.dumps(st, indent=4))
    ept = pq.read_table(SRC / "meta/episodes/chunk-000/file-000.parquet")
    for k in ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99"):
        name = f"stats/observation.state/{k}"
        ept = ept.set_column(ept.schema.get_field_index(name), name, pa.array([p[k] for p in per_ep], type=ept.schema.field(name).type))
    pq.write_table(ept, new / "meta/episodes/chunk-000/file-000.parquet")
    side = json.loads((SRC / "meta/v2_source.json").read_text())
    side.update({"state_frame": "base + oracle cup pose", "state_names_exported": STATE_NAMES, "privileged_channels": ORACLE_NAMES, "derived_from": "traces/v2/lerobot/f004_extract108 (videos linked; frames, actions and boundaries identical)",
                 "warning": "privileged-information diagnostic: the cup pose is simulator ground truth; not a deployable policy input"})
    (new / "meta/v2_source.json").write_text(json.dumps(side, indent=1))
    print(json.dumps({"frames": int(len(X)), "state_dim": 32, "oracle_mean": add["mean"], "oracle_std": add["std"], "first_26_identical_to_f004": True}, indent=1))


def evaluate(ckpt, out):
    """The F006 evaluation with the 32-D oracle state: same episodes, chunk starts, seeds and metrics."""
    import torch
    from v2_smolvla_eval import load, predict_chunk
    import v2_f006_scaling as F6
    st = json.loads(F5.STATS.read_text())["action"]
    std, mean = np.asarray(st["std"], float), np.asarray(st["mean"], float)
    std = np.where(std > 0, std, 1.0)
    sub = json.loads(F6.SUBSETS.read_text())
    src, val = episodes()
    by = {e["episode_index"]: e for e in src}
    sets = {"held_out_val": val, "in_sample_27": [by[e]["source"] for e in sub["evaluation_episodes"]["in_sample_27"]["episodes"]], "outside_54": [by[e]["source"] for e in sub["evaluation_episodes"]["outside_54"]["episodes"]]}
    policy, pre, post = load(ckpt)
    H, stride = int(policy.config.chunk_size), 8
    res = {"feature": "V2-F008", "state": "32-D oracle state", "checkpoint": str(ckpt), "stride": stride, "chunk_size": H, "sets": {}}
    for name, dirs in sets.items():
        P, G, PAD, PH, PREV, NT, EP = [], [], [], [], [], [], []
        for d in dirs:
            ep = ROOT / d
            meta, S, PR = DS.load_episode(ep, privileged=True)
            n = F5.segment_length(meta, S)
            A, X = S["action"][:n].astype(np.float32), oracle_state(S, PR)[:n].astype(np.float32)
            ts = list(range(0, n, stride))
            frames = {key: {i: f for i, f in zip(range(n), DS.video_frames(ep / "videos" / f"{cid}.mp4")) if i in set(ts)} for cid, key in F5.CAMS.items()}
            nt = F6.near_transition(meta, S, n, ts)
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
        m["near_transitions"] = F6.transition_split(P, G, PAD, PREV, std, NT)
        m.update({"episodes": len(dirs), "seeds": sorted(set(EP)), "per_episode_arm_error_over_std_executed": {str(s): float((np.abs(P - G)[np.array(EP) == s][:, :F5.EXEC][..., F5.ARM] / std[F5.ARM]).mean()) for s in sorted(set(EP))}})
        res["sets"][name] = m
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {"all": v["policy"]["executed_positions_0_9"]["arm_error_over_std"], "approach": v["by_phase_executed_positions"]["approach"]["arm_error_over_std"]} for k, v in res["sets"].items()}))


def sensitivity(ckpt, out):
    """Does the trained model respond to the oracle channels? Held-out approach chunks are predicted three times with
    the same images, robot state and sampling noise: with the true cup pose, with the cup displaced 10 cm sideways in
    the base frame, and with the training-mean pose (no scene information). Reports how far the predicted arm actions
    move and what happens to the error."""
    import torch
    from v2_smolvla_eval import load, predict_chunk
    st = json.loads(F5.STATS.read_text())["action"]
    std = np.where(np.asarray(st["std"], float) > 0, np.asarray(st["std"], float), 1.0)
    mean_pose = np.asarray(json.loads((ROOT / "traces/v2/lerobot/f008_oracle108/meta/stats.json").read_text())["observation.state"]["mean"][26:], np.float32)
    _, val = episodes()
    policy, pre, post = load(ckpt)
    H, P = int(policy.config.chunk_size), {"true": [], "shifted_y_plus_0.10_m": [], "training_mean_pose": []}
    G, PAD = [], []
    for d in val:
        ep = ROOT / d
        meta, S, PR = DS.load_episode(ep, privileged=True)
        n = F5.segment_length(meta, S)
        A, X = S["action"][:n].astype(np.float32), oracle_state(S, PR)[:n].astype(np.float32)
        ts = [t for t in range(0, n, 8) if F5.phase_group(meta["phases"][S["label.phase"][t]]) == "approach"][::2]
        frames = {key: {i: f for i, f in zip(range(n), DS.video_frames(ep / "videos" / f"{cid}.mp4")) if i in set(ts)} for cid, key in F5.CAMS.items()}
        for t in ts:
            img = {key: torch.from_numpy(frames[key][t].copy()).permute(2, 0, 1).float() / 255.0 for key in F5.CAMS.values()}
            variants = {"true": X[t].copy(), "shifted_y_plus_0.10_m": X[t].copy(), "training_mean_pose": X[t].copy()}
            variants["shifted_y_plus_0.10_m"][27] += 0.10
            variants["training_mean_pose"][26:] = mean_pose
            for k, x in variants.items():
                P[k].append(predict_chunk(policy, pre, post, {**img, "observation.state": torch.from_numpy(x), "task": DS.EXTRACTION_INSTRUCTION}, seed=t))
            g, pad = F5.chunk_targets(A, t, H)
            G.append(g)
            PAD.append(pad)
    G, ok = np.stack(G), ~np.stack(PAD)[:, :F5.EXEC]
    P = {k: np.stack(v) for k, v in P.items()}
    err = lambda X: float((np.abs(X - G)[:, :F5.EXEC][..., F5.ARM] / std[F5.ARM])[ok].mean())
    move = lambda X: float((np.abs(X - P["true"])[:, :F5.EXEC][..., F5.ARM] / std[F5.ARM])[ok].mean())
    dy = ((P["shifted_y_plus_0.10_m"] - P["true"])[:, :F5.EXEC, 1].sum(axis=1) * 0.05)      # change in commanded base-frame y translation over ten steps (m)
    res = {"feature": "V2-F008", "chunks": int(len(G)), "set": "held-out approach chunks (every second sampled chunk)", "approach_error_over_std": {k: err(v) for k, v in P.items()},
           "prediction_change_from_true_pose_over_std": {k: move(v) for k, v in P.items() if k != "true"},
           "shift_response": {"commanded_y_change_mm_over_10_steps_mean": float(dy.mean() * 1e3), "fraction_of_chunks_moving_toward_the_shifted_cup": float((dy > 0).mean()), "applied_shift_mm": 100.0},
           "note": "same images, robot state and sampling seed in every variant; only the six cup-pose channels differ"}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def decide(held_out):
    change = (held_out - REF["held_out_approach"]) / REF["held_out_approach"]
    label = "strong target-geometry effect" if held_out <= STRONG_MAX else "little effect" if abs(change) <= BAND else "intermediate"
    return {"held_out_approach_error": held_out, "reference": REF["held_out_approach"], "relative_change": change, "classification": label, "thresholds": {"strong_max": STRONG_MAX, "little_effect_band": BAND}}


def summary(out):
    import v2_f007_control as F7
    runs = {"26-D state, 20,000 steps (frozen F004)": ROOT / "docs/v2_f006/open_loop_108.json", "32-D oracle state, 20,000 steps (F008)": ROOT / "docs/v2_f008/open_loop_oracle.json"}
    tab = {}
    for name, p in runs.items():
        R = json.loads(p.read_text())["sets"]
        tab[name] = {s: F7.row(R[s]) for s in ("held_out_val", "in_sample_27", "outside_54")}
        a = {"held_out": R["held_out_val"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"], "in_sample": R["in_sample_27"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"]}
        tab[name]["approach"] = {**a, "gap": a["held_out"] - a["in_sample"]}
        tab[name]["per_scene_held_out"] = R["held_out_val"]["per_episode_arm_error_over_std_executed"]
    o, b = tab["32-D oracle state, 20,000 steps (F008)"], tab["26-D state, 20,000 steps (frozen F004)"]
    res = {"feature": "V2-F008", "warning": "privileged-information diagnostic, not a deployable policy", "decision": decide(o["approach"]["held_out"]),
           "in_sample_change": (o["approach"]["in_sample"] - b["approach"]["in_sample"]) / b["approach"]["in_sample"], "gap_change": o["approach"]["gap"] - b["approach"]["gap"],
           "held_out_scenes_improved": sum(o["per_scene_held_out"][k] < b["per_scene_held_out"][k] for k in b["per_scene_held_out"]), "held_out_scenes": len(b["per_scene_held_out"]), "runs": tab}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("decision", "in_sample_change", "gap_change", "held_out_scenes_improved")} | {"approach": {k: v["approach"] for k, v in tab.items()}}, indent=1))


if __name__ == "__main__":
    a = sys.argv
    if len(a) > 2 and a[1] == "check":
        check(a[2])
    elif len(a) > 2 and a[1] == "dataset":
        dataset(a[2])
    elif len(a) > 3 and a[1] == "eval":
        evaluate(a[2], a[3])
    elif len(a) > 3 and a[1] == "sensitivity":
        sensitivity(a[2], a[3])
    elif len(a) > 2 and a[1] == "summary":
        summary(a[2])
    else:
        sys.exit(__doc__)
