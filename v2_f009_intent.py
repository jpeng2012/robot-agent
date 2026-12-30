#!/usr/bin/env python3
"""F009: oracle grasp-intent diagnostic for the SmolVLA extraction policy. The planner's selected grasp pose, expressed
relative to the current end-effector pose, replaces F008's six cup-pose channels.
PRIVILEGED-INFORMATION DIAGNOSTIC, NOT A DEPLOYABLE POLICY.

  <simulator env python> v2_f009_intent.py check   <out.json>              target provenance and consistency for every demonstration
  <training env python>  v2_f009_intent.py dataset <new_root>              F004 dataset with the 32-D grasp-intent state (videos linked)
  <training env python>  v2_f009_intent.py eval <checkpoint> <out.json>    open-loop metrics on the F005-F008 evaluation sets
  <training env python>  v2_f009_intent.py sensitivity <checkpoint> <out.json>
  <simulator env python> v2_f009_intent.py summary <out.json>

Target provenance: the frozen grasp generator writes every candidate grasp (grip-site position `grasp_site` and
orientation matrix `Rg`, world frame) to grasps/seed_<seed>.json during planning, before the first extraction action.
The planner's choice is recorded in the run result (integration.phases.planning.chosen_grasp). The target is the one
candidate whose identifying fields equal the chosen grasp. It is the planner's decision, not the realised hand pose.

State (32-D): the 26 F004 base-frame channels in order, then the grasp target in the current end-effector frame:
  grasp_dx_eef, grasp_dy_eef, grasp_dz_eef   R_eef^T (p_grasp - p_eef)  (m)
  grasp_rx_eef, grasp_ry_eef, grasp_rz_eef   rotation vector of R_eef^T R_grasp  (rad, angle in [0, pi])
p and R are the grip site's world position and orientation; the end-effector pose is the observation of step t.
The target is fixed in the world frame for the whole episode, so the relative channels change only with the hand."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_dataset as DS  # noqa: E402
import v2_f005_diagnose as F5  # noqa: E402
import v2_f008_oracle as F8  # noqa: E402

ROOT = Path(__file__).resolve().parent
SRC = F8.SRC
INTENT_NAMES = ["grasp_dx_eef", "grasp_dy_eef", "grasp_dz_eef", "grasp_rx_eef", "grasp_ry_eef", "grasp_rz_eef"]
STATE_NAMES = DS.BASE_STATE_NAMES + INTENT_NAMES
ID_FIELDS = ("cand", "axis", "depth_m", "tilt_deg", "azimuth_deg", "roll", "kind")
REF, STRONG_MAX, BAND = F8.REF, F8.STRONG_MAX, F8.BAND
decide = F8.decide


def quat_mat(q):
    """Rotation matrices of unit quaternions (w, x, y, z)."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def mat_quat(R):
    """Unit quaternion (w, x, y, z) of one rotation matrix."""
    q = F5.mat_quat(np.asarray(R, float))
    return q / np.linalg.norm(q)


def relative_target(eef_pos, eef_quat, grasp_pos, grasp_R):
    """Grasp pose in the current end-effector frame: translation and rotation vector. Works on one step or arrays."""
    Re = quat_mat(eef_quat)
    Ret = np.swapaxes(Re, -1, -2)
    dp = np.einsum("...ij,...j->...i", Ret, np.asarray(grasp_pos, float) - np.asarray(eef_pos, float))
    Rr = Ret @ np.asarray(grasp_R, float)
    qr = np.array([mat_quat(r) for r in Rr.reshape(-1, 3, 3)]).reshape(Rr.shape[:-2] + (4,))
    return np.concatenate([dp, F8.rotvec(qr)], axis=-1)


def selected_grasp(ep_dir):
    """The planner's selected grasp of one recorded episode, with its provenance. Raises if it is not unique."""
    ep = Path(ep_dir)
    col = json.loads((ep / "collection.json").read_text())
    pl = col["v1_result"]["integration"]["phases"]["planning"]
    ch = pl["chosen_grasp"]
    seed = col["v1_result"]["seed"]
    cands = json.loads((ep / "grasps" / f"seed_{seed}.json").read_text())["grasps"]
    hit = [i for i, c in enumerate(cands) if all(c.get(k) == ch.get(k) for k in ID_FIELDS)]
    if len(hit) != 1:
        raise ValueError(f"{ep}: {len(hit)} candidates match the chosen grasp")
    c = cands[hit[0]]
    return np.array(c["grasp_site"], float), np.array(c["Rg"], float), {"candidate_index": hit[0], "candidates": len(cands), "plan_grasp_index_gi": (pl.get("chosen_plan") or {}).get("gi"),
                                                                         "chosen": {k: ch.get(k) for k in ID_FIELDS}}


def intent_state(steps, grasp_pos, grasp_R):
    """(T, 32): the F004 base-frame state, then the fixed world grasp target relative to the hand of the same row."""
    T = len(steps["action"])
    return np.concatenate([DS.policy_state(steps, "base"), relative_target(steps["obs.eef_pos"], steps["obs.eef_quat"], np.broadcast_to(grasp_pos, (T, 3)), np.broadcast_to(grasp_R, (T, 3, 3)))], axis=-1)


def check(out):
    """Provenance and consistency: the target is the unique candidate matching the recorded choice; the planner then
    commands exactly that pose when it closes the gripper; the realised hand at the close differs by the tracking error."""
    src, val = F8.episodes()
    rows, cmd_pos, cmd_rot, real_pos, real_rot, gi_eq, retreat_rows = [], [], [], [], [], [], 0
    for d, n_exp in [(e["source"], e["steps_exported"]) for e in src] + [(v, None) for v in val]:
        ep = ROOT / d
        meta, S = DS.load_episode(ep)
        n = n_exp or F5.segment_length(meta, S)
        gp, gR, prov = selected_grasp(ep)
        tr = json.loads((ep / "v1_trace.json").read_text())["extraction_trace"]
        k = next(i for i, r in enumerate(tr) if r["phase"] == "close")
        cmd_pos.append(float(np.linalg.norm(np.array(tr[k]["cmd_pos"]) - gp)))
        cmd_rot.append(float(np.linalg.norm(F8.rotvec(mat_quat(quat_mat(tr[k]["cmd_quat"]).T @ gR)))))
        t_close = int(np.argmax(S["action"][:, 6] > 0))
        real_pos.append(float(np.linalg.norm(S["obs.eef_pos"][t_close + 1] - gp)))
        real_rot.append(float(np.linalg.norm(relative_target(S["obs.eef_pos"][t_close + 1], S["obs.eef_quat"][t_close + 1], gp, gR)[3:])))
        gi_eq.append(prov["plan_grasp_index_gi"] == prov["candidate_index"])
        retreat_rows += int((S["action"][:n, 11] > 0).sum())
        rows.append(n)
    res = {"feature": "V2-F009", "episodes": len(rows), "training_episodes": len(src), "held_out_episodes": len(val), "rows": int(sum(rows)), "unique_match_in_every_episode": True,
           "planner_index_gi_equals_matched_candidate": int(sum(gi_eq)),
           "commanded_close_pose_vs_target": {"position_max_m": max(cmd_pos), "rotation_max_rad": max(cmd_rot)},
           "realised_hand_after_close_vs_target": {"position_median_m": float(np.median(real_pos)), "position_max_m": max(real_pos), "rotation_median_rad": float(np.median(real_rot))},
           "rows_before_the_choice_base_retreat": retreat_rows,
           "note": "the commanded pose is rounded to 5 decimals in the trace; the realised hand differs from the target by the controller's tracking error. "
                   "During a base retreat the choice has not been made yet; those rows carry the target chosen at the handover (privileged)."}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def dataset(new_root):
    """The F004 dataset with the 32-D grasp-intent state; statistics of the six new channels from training rows only."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    new = Path(new_root).resolve()
    assert not new.exists(), "output exists: not overwritten"
    src, _ = F8.episodes()
    (new / "meta/episodes/chunk-000").mkdir(parents=True)
    (new / "data/chunk-000").mkdir(parents=True)
    os.symlink(SRC / "videos", new / "videos")
    shutil.copy(SRC / "meta/tasks.parquet", new / "meta/tasks.parquet")
    tab = pq.read_table(SRC / "data/chunk-000/file-000.parquet")
    old = np.stack(tab.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float32)
    ei = tab.column("episode_index").to_numpy()
    X, per_ep = np.zeros((len(old), 32), np.float32), []
    for e in src:
        _, S = DS.load_episode(ROOT / e["source"])
        n, rows = e["steps_exported"], np.nonzero(ei == e["episode_index"])[0]
        gp, gR, _ = selected_grasp(ROOT / e["source"])
        x = intent_state({k: v[:n] for k, v in S.items()}, gp, gR).astype(np.float32)
        assert len(rows) == n and np.array_equal(x[:, :26], old[rows]), f"episode {e['episode_index']}: the first 26 channels differ from the F004 export"
        X[rows] = x
        per_ep.append(F8.stats_of(x))
    col = pa.FixedSizeListArray.from_arrays(pa.array(X.reshape(-1), type=pa.float32()), 32)
    pq.write_table(tab.set_column(tab.schema.get_field_index("observation.state"), "observation.state", col), new / "data/chunk-000/file-000.parquet")
    info = json.loads((SRC / "meta/info.json").read_text())
    info["features"]["observation.state"] = {"dtype": "float32", "shape": [32], "names": STATE_NAMES}
    (new / "meta/info.json").write_text(json.dumps(info, indent=4))
    st = json.loads((SRC / "meta/stats.json").read_text())
    add = F8.stats_of(X[:, 26:])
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
    side.update({"state_frame": "base + oracle grasp target in the end-effector frame", "state_names_exported": STATE_NAMES, "privileged_channels": INTENT_NAMES,
                 "derived_from": "traces/v2/lerobot/f004_extract108 (videos linked; frames, actions and boundaries identical)",
                 "warning": "privileged-information diagnostic: the grasp target is the planner's choice; not a deployable policy input"})
    (new / "meta/v2_source.json").write_text(json.dumps(side, indent=1))
    print(json.dumps({"frames": int(len(X)), "state_dim": 32, "intent_mean": add["mean"], "intent_std": add["std"], "first_26_identical_to_f004": True}, indent=1))


def predict_sets(ckpt, variants=None, approach_only=False):
    """Teacher-forced predictions on the F005-F008 sets with the 32-D intent state. `variants` maps a name to a function
    (grasp_pos, grasp_R, base_pose) -> (grasp_pos, grasp_R) used to alter the target with everything else fixed."""
    import torch
    from v2_smolvla_eval import load, predict_chunk
    import v2_f006_scaling as F6
    sub = json.loads(F6.SUBSETS.read_text())
    src, val = F8.episodes()
    by = {e["episode_index"]: e for e in src}
    sets = {"held_out_val": val} if approach_only else {"held_out_val": val, "in_sample_27": [by[e]["source"] for e in sub["evaluation_episodes"]["in_sample_27"]["episodes"]],
                                                          "outside_54": [by[e]["source"] for e in sub["evaluation_episodes"]["outside_54"]["episodes"]]}
    variants = variants or {"true": lambda p, R, b: (p, R)}
    policy, pre, post = load(ckpt)
    H = int(policy.config.chunk_size)
    out = {}
    for name, dirs in sets.items():
        D = {"P": {k: [] for k in variants}, "G": [], "PAD": [], "PH": [], "PREV": [], "NT": [], "EP": [], "BASE": []}
        for d in dirs:
            ep = ROOT / d
            meta, S = DS.load_episode(ep)
            n = F5.segment_length(meta, S)
            Sn = {k: v[:n] for k, v in S.items()}
            gp, gR, _ = selected_grasp(ep)
            A = S["action"][:n].astype(np.float32)
            ts = list(range(0, n, 8))
            ph = [F5.phase_group(meta["phases"][S["label.phase"][t]]) for t in ts]
            if approach_only:
                ts = [t for t, p in zip(ts, ph) if p == "approach"][::2]
                ph = ["approach"] * len(ts)
            frames = {key: {i: f for i, f in zip(range(n), DS.video_frames(ep / "videos" / f"{cid}.mp4")) if i in set(ts)} for cid, key in F5.CAMS.items()}
            nt = F6.near_transition(meta, S, n, ts)
            X = {k: intent_state(Sn, *f(gp, gR, S["obs.base_pose"][0])).astype(np.float32) for k, f in variants.items()}
            for j, t in enumerate(ts):
                img = {key: torch.from_numpy(frames[key][t].copy()).permute(2, 0, 1).float() / 255.0 for key in F5.CAMS.values()}
                for k in variants:
                    D["P"][k].append(predict_chunk(policy, pre, post, {**img, "observation.state": torch.from_numpy(X[k][t]), "task": DS.EXTRACTION_INSTRUCTION}, seed=t))
                g, pad = F5.chunk_targets(A, t, H)
                D["G"].append(g)
                D["PAD"].append(pad)
                D["PH"].append(ph[j])
                D["PREV"].append(np.repeat(A[max(t - 1, 0)][None], H, 0))
                D["NT"].append(bool(nt[j]))
                D["EP"].append(meta["seed"])
                D["BASE"].append(S["obs.base_pose"][t])
        out[name] = D
    return out, H


def evaluate(ckpt, out):
    import v2_f006_scaling as F6
    st = json.loads(F5.STATS.read_text())["action"]
    std, mean = np.asarray(st["std"], float), np.asarray(st["mean"], float)
    std = np.where(std > 0, std, 1.0)
    sets, H = predict_sets(ckpt)
    res = {"feature": "V2-F009", "state": "32-D grasp-intent state", "checkpoint": str(ckpt), "stride": 8, "chunk_size": H, "sets": {}}
    for name, D in sets.items():
        P, G, PAD, PREV, NT, EP = np.stack(D["P"]["true"]), np.stack(D["G"]), np.stack(D["PAD"]), np.stack(D["PREV"]), np.array(D["NT"]), np.array(D["EP"])
        m = F5.openloop_metrics(P, G, PAD, std, D["PH"], np.broadcast_to(mean, P.shape), PREV)
        m["near_transitions"] = F6.transition_split(P, G, PAD, PREV, std, NT)
        m.update({"episodes": len(set(EP.tolist())), "seeds": sorted(set(EP.tolist())), "per_episode_arm_error_over_std_executed": {str(s): float((np.abs(P - G)[EP == s][:, :F5.EXEC][..., F5.ARM] / std[F5.ARM]).mean()) for s in sorted(set(EP.tolist()))}})
        res["sets"][name] = m
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {"all": v["policy"]["executed_positions_0_9"]["arm_error_over_std"], "approach": v["by_phase_executed_positions"]["approach"]["arm_error_over_std"]} for k, v in res["sets"].items()}))


SHIFT_M = 0.05


def sensitivity(ckpt, out):
    """Held-out approach chunks predicted with the true target, with the target moved 5 cm sideways (base-frame y) or
    5 cm forward (base-frame x) in the world, and with the six channels set to their training mean. Same images, robot
    state and sampling seed in every variant."""
    st = json.loads(F5.STATS.read_text())["action"]
    std = np.where(np.asarray(st["std"], float) > 0, np.asarray(st["std"], float), 1.0)
    mean6 = np.asarray(json.loads((ROOT / "traces/v2/lerobot/f009_intent108/meta/stats.json").read_text())["observation.state"]["mean"][26:], float)
    lateral = lambda p, R, b: (p + SHIFT_M * np.array([-np.sin(b[2]), np.cos(b[2]), 0.0]), R)
    forward = lambda p, R, b: (p + SHIFT_M * np.array([np.cos(b[2]), np.sin(b[2]), 0.0]), R)
    variants = {"true": lambda p, R, b: (p, R), "shifted_base_y_plus_5cm": lateral, "shifted_base_x_plus_5cm": forward}
    sets, H = predict_sets(ckpt, variants, approach_only=True)
    D = sets["held_out_val"]
    # the training-mean variant is applied to the state directly: rerun the true variant's inputs with channels 26-31 replaced
    P = {k: np.stack(v) for k, v in D["P"].items()}
    G, ok = np.stack(D["G"]), ~np.stack(D["PAD"])[:, :F5.EXEC]
    err = lambda X: float((np.abs(X - G)[:, :F5.EXEC][..., F5.ARM] / std[F5.ARM])[ok].mean())
    move = lambda X: float((np.abs(X - P["true"])[:, :F5.EXEC][..., F5.ARM] / std[F5.ARM])[ok].mean())
    resp = {}
    for k, axis in (("shifted_base_y_plus_5cm", 1), ("shifted_base_x_plus_5cm", 0)):
        d = (P[k] - P["true"])[:, :F5.EXEC, axis].sum(axis=1) * 0.05                       # commanded base-frame translation change over ten steps (m)
        resp[k] = {"commanded_change_along_the_shift_mm_mean": float(d.mean() * 1e3), "fraction_of_chunks_moving_toward_the_shifted_target": float((d > 0).mean())}
    res = {"feature": "V2-F009", "chunks": int(len(G)), "set": "held-out approach chunks (every second sampled chunk)", "applied_shift_mm": SHIFT_M * 1e3,
           "approach_error_over_std": {k: err(v) for k, v in P.items()}, "prediction_change_from_true_target_over_std": {k: move(v) for k, v in P.items() if k != "true"}, "shift_response": resp,
           "training_mean_channels": mean_variant(ckpt, mean6, std),
           "expert_commanded_translation_mm_over_10_steps_mean": float(np.linalg.norm(G[:, :F5.EXEC, :3].sum(axis=1) * 0.05, axis=1).mean() * 1e3),
           "note": "same images, robot state and sampling seed in every variant; only the six grasp-target channels differ. The images still show the cup in its true place."}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def mean_variant(ckpt, mean6, std):
    """Approach error with the six target channels replaced by their training mean (no scene-specific target)."""
    import torch
    from v2_smolvla_eval import load, predict_chunk
    _, val = F8.episodes()
    policy, pre, post = load(ckpt)
    H = int(policy.config.chunk_size)
    Pt, Pm, G, PAD = [], [], [], []
    for d in val:
        ep = ROOT / d
        meta, S = DS.load_episode(ep)
        n = F5.segment_length(meta, S)
        gp, gR, _ = selected_grasp(ep)
        X = intent_state({k: v[:n] for k, v in S.items()}, gp, gR).astype(np.float32)
        ts = [t for t in range(0, n, 8) if F5.phase_group(meta["phases"][S["label.phase"][t]]) == "approach"][::2]
        frames = {key: {i: f for i, f in zip(range(n), DS.video_frames(ep / "videos" / f"{cid}.mp4")) if i in set(ts)} for cid, key in F5.CAMS.items()}
        for t in ts:
            img = {key: torch.from_numpy(frames[key][t].copy()).permute(2, 0, 1).float() / 255.0 for key in F5.CAMS.values()}
            xm = X[t].copy()
            xm[26:] = mean6
            Pt.append(predict_chunk(policy, pre, post, {**img, "observation.state": torch.from_numpy(X[t]), "task": DS.EXTRACTION_INSTRUCTION}, seed=t))
            Pm.append(predict_chunk(policy, pre, post, {**img, "observation.state": torch.from_numpy(xm), "task": DS.EXTRACTION_INSTRUCTION}, seed=t))
            g, pad = F5.chunk_targets(S["action"][:n].astype(np.float32), t, H)
            G.append(g)
            PAD.append(pad)
    Pt, Pm, G, ok = np.stack(Pt), np.stack(Pm), np.stack(G), ~np.stack(PAD)[:, :F5.EXEC]
    e = lambda X: float((np.abs(X - G)[:, :F5.EXEC][..., F5.ARM] / std[F5.ARM])[ok].mean())
    return {"approach_error_true": e(Pt), "approach_error_training_mean": e(Pm), "prediction_change_over_std": float((np.abs(Pm - Pt)[:, :F5.EXEC][..., F5.ARM] / std[F5.ARM])[ok].mean())}


def summary(out):
    import v2_f007_control as F7
    runs = {"26-D state (frozen F004)": ROOT / "docs/v2_f006/open_loop_108.json", "32-D oracle cup pose (F008)": ROOT / "docs/v2_f008/open_loop_oracle.json", "32-D oracle grasp target (F009)": ROOT / "docs/v2_f009/open_loop_intent.json"}
    tab = {}
    for name, p in runs.items():
        R = json.loads(p.read_text())["sets"]
        tab[name] = {s: F7.row(R[s]) for s in ("held_out_val", "in_sample_27", "outside_54")}
        a = {"held_out": R["held_out_val"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"], "in_sample": R["in_sample_27"]["by_phase_executed_positions"]["approach"]["arm_error_over_std"]}
        tab[name]["approach"] = {**a, "gap": a["held_out"] - a["in_sample"]}
        tab[name]["per_scene_held_out"] = R["held_out_val"]["per_episode_arm_error_over_std_executed"]
    o, b = tab["32-D oracle grasp target (F009)"], tab["26-D state (frozen F004)"]
    res = {"feature": "V2-F009", "warning": "privileged-information diagnostic, not a deployable policy", "decision": decide(o["approach"]["held_out"]),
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
