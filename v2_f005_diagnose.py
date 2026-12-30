#!/usr/bin/env python3
"""F005: diagnosis of the F004 SmolVLA extraction policy. Reads the frozen F004 checkpoint, dataset statistics, expert
episodes and recorded rollouts; runs no simulation, no training and no rollout.

  <training env python>  v2_f005_diagnose.py openloop  <out.json>     policy predictions on recorded expert observations
  <simulator env python> v2_f005_diagnose.py rollouts  <out.json>     the 50 recorded validation rollouts against the planner
  <simulator env python> v2_f005_diagnose.py baseline  <out.json>     held-out predictions against a scene-agnostic baseline

Open-loop sets: "held_out" = the frozen planner's extraction demonstrations on validation scenes 2000-2049 (never used for
gradient updates); "in_sample" = training segments, labelled as such."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_dataset as DS  # noqa: E402

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "traces/v2/train/f004_extract/checkpoints/020000/pretrained_model"
STATS = ROOT / "traces/v2/lerobot/f004_extract108/meta/stats.json"
CAMS = {"robot0_agentview_left": "observation.images.camera1", "robot0_agentview_right": "observation.images.camera2", "robot0_eye_in_hand": "observation.images.camera3"}
END_PHASE = "cp_extraction"
ARM, EXEC = [0, 1, 2, 3, 4, 5], 10                                      # arm channels; chunk positions actually executed in the rollouts
PHASE_GROUPS = {"retreat": ("retreat_",), "approach": ("transit", "pre_grasp", "descend_fast", "descend", "lateral"), "grasp": ("close", "verify"),
                "lift": ("lift_off", "lift_off_settle", "cp_lift"), "extraction": ("reorient", "cp_yaw", "slide", "cp_slide", "withdraw_lift", "lift", "lift_fast", "level", "cp_extraction")}


def phase_group(name):
    if name.startswith("retreat_"):
        return "retreat"
    for g, names in PHASE_GROUPS.items():
        if name in names:
            return g
    return "other"


def segment_length(meta, steps):
    return int(np.max(np.nonzero(steps["label.phase"] == meta["phases"].index(END_PHASE))[0])) + 1


def chunk_targets(A, t, H):
    """Expert actions for the chunk starting at t, clipped at the segment end, with the padding mask."""
    idx = t + np.arange(H)
    return A[np.minimum(idx, len(A) - 1)], idx > len(A) - 1


def openloop_metrics(P, G, PAD, std, phases, mean_action, prev_action):
    """P, G: (N, H, 12) predicted and expert chunks in environment units; PAD: (N, H); phases: N phase groups of the chunk start."""
    ok = ~PAD
    H = P.shape[1]

    def cont(X, sel=None, pos=slice(None)):
        m = ok[:, pos] if sel is None else ok[:, pos] & sel[:, None]
        e = np.abs(X[:, pos] - G[:, pos])
        return {"arm_error_over_std": float((e[..., ARM] / std[ARM])[m].mean()) if m.any() else None,
                "arm_translation_mm_per_step": float(e[..., :3][m].mean() * 50.0) if m.any() else None, "arm_rotation_mrad_per_step": float(e[..., 3:6][m].mean() * 500.0) if m.any() else None}

    def displacement(X, n):
        m = ok[:, :n].all(axis=1)
        dp = (X[:, :n, :3] - G[:, :n, :3]).sum(axis=1) * 0.05           # commanded translation accumulated over n steps (m)
        dr = (X[:, :n, 3:6] - G[:, :n, 3:6]).sum(axis=1) * 0.5          # commanded rotation, small-angle sum (rad)
        ex = np.linalg.norm(G[:, :n, :3].sum(axis=1) * 0.05, axis=1)
        return {"chunks": int(m.sum()), "translation_error_mm": {"mean": float(np.linalg.norm(dp[m], axis=1).mean() * 1e3), "p90": float(np.percentile(np.linalg.norm(dp[m], axis=1), 90) * 1e3)},
                "rotation_error_mrad": {"mean": float(np.linalg.norm(dr[m], axis=1).mean() * 1e3), "p90": float(np.percentile(np.linalg.norm(dr[m], axis=1), 90) * 1e3)},
                "expert_commanded_translation_mm_mean": float(ex[m].mean() * 1e3)}

    out = {"samples": int(len(P)), "policy": {"all_positions": cont(P), "executed_positions_0_9": cont(P, pos=slice(0, EXEC))},
           "baseline_hold_previous_action": {"all_positions": cont(prev_action), "executed_positions_0_9": cont(prev_action, pos=slice(0, EXEC))},
           "baseline_mean_action": {"all_positions": cont(mean_action), "executed_positions_0_9": cont(mean_action, pos=slice(0, EXEC))},
           "commanded_displacement_error": {"over_10_steps": displacement(P, 10), "over_50_steps": displacement(P, H), "hold_previous_over_10_steps": displacement(prev_action, 10),
                                            "note": "sum of commanded arm deltas; the realised end-effector motion is not reconstructed (it needs the controller and simulator)"},
           "by_phase_executed_positions": {g: {**cont(P, sel=np.array(phases) == g, pos=slice(0, EXEC)), "hold_previous_arm_error_over_std": cont(prev_action, sel=np.array(phases) == g, pos=slice(0, EXEC))["arm_error_over_std"],
                                               "samples": int((np.array(phases) == g).sum())} for g in list(PHASE_GROUPS) if (np.array(phases) == g).any()},
           "arm_error_over_std_by_chunk_position": {str(k): float((np.abs(P[:, k] - G[:, k])[:, ARM] / std[ARM])[ok[:, k]].mean()) for k in (0, 1, 2, 5, 9, 10, 20, 30, 40, 49) if ok[:, k].any()}}
    # gripper: sign accuracy, accuracy near expert switches, and the timing of the predicted switch inside a chunk
    gs, ps = np.sign(G[..., 6]), np.where(P[..., 6] >= 0, 1.0, -1.0)
    sw = [(n, int(np.argmax(gs[n] != gs[n, 0]))) for n in range(len(G)) if (gs[n][ok[n]] != gs[n, 0]).any()]          # chunks containing an expert switch, with its offset
    near = np.zeros_like(ok)
    for n, k in sw:
        near[n, max(0, k - 10):k + 11] = True
    timing, missed = [], 0
    for n, k in sw:
        d = np.nonzero(ps[n] != ps[n, 0])[0]
        if ps[n, 0] != gs[n, 0] or len(d) == 0:
            missed += 1
        else:
            timing.append(int(d[0]) - k)
    nosw = [n for n in range(len(G)) if n not in {a for a, _ in sw}]
    false_sw = sum(bool((ps[n][ok[n]] != gs[n, 0]).any()) for n in nosw)
    out["gripper"] = {"sign_accuracy": float((ps == gs)[ok].mean()), "sign_accuracy_executed_positions": float((ps == gs)[:, :EXEC][ok[:, :EXEC]].mean()),
                      "sign_accuracy_within_10_steps_of_an_expert_switch": float((ps == gs)[near & ok].mean()) if (near & ok).any() else None,
                      "chunks_with_an_expert_switch": len(sw), "switch_missed_or_wrong_start": missed, "predicted_switch_minus_expert_steps": {"median": float(np.median(timing)) if timing else None, "abs_mean": float(np.mean(np.abs(timing))) if timing else None,
                                                                                                                                 "within_3_steps": int(sum(abs(x) <= 3 for x in timing)), "count": len(timing)},
                      "chunks_without_expert_switch": len(nosw), "of_those_with_a_predicted_sign_error": int(false_sw), "raw_abs_below_0.3_fraction": float((np.abs(P[..., 6][ok]) < 0.3).mean())}
    # mode: -1 arm, +1 base
    gm, pm = np.sign(G[..., 11]), np.where(P[..., 11] >= 0, 1.0, -1.0)
    arm_t, base_t = (gm < 0) & ok, (gm > 0) & ok
    ex = slice(0, EXEC)
    out["mode"] = {"accuracy": float((pm == gm)[ok].mean()), "expert_base_steps_fraction": float(base_t.sum() / ok.sum()),
                   "false_base_activation_rate_on_arm_steps": float((pm > 0)[arm_t].mean()) if arm_t.any() else None, "false_base_activation_rate_executed_positions": float((pm > 0)[:, ex][arm_t[:, ex]].mean()) if arm_t[:, ex].any() else None,
                   "missed_base_rate_on_base_steps": float((pm < 0)[base_t].mean()) if base_t.any() else None,
                   "chunks_with_a_false_base_step_in_executed_positions": int(((pm > 0)[:, ex] & arm_t[:, ex]).any(axis=1).sum()), "raw_mode_abs_below_0.3_fraction": float((np.abs(P[..., 11][ok]) < 0.3).mean()),
                   "raw_base_xy_abs_mean_on_arm_steps": float(np.abs(P[..., 7:9])[arm_t].mean()) if arm_t.any() else None}
    return out


# ---------------------------------------------------------------------------------------------------------------------- open loop
def openloop(out):
    import torch
    from v2_smolvla_eval import load, predict_chunk
    st = json.loads(STATS.read_text())["action"]
    std, mean = np.asarray(st["std"], float), np.asarray(st["mean"], float)
    std = np.where(std > 0, std, 1.0)
    src = json.loads((ROOT / "traces/v2/lerobot/f004_extract108/meta/v2_source.json").read_text())["episodes"]
    train_dirs = [e["source"] for e in src][::10][:11]                  # every tenth training segment: in-sample
    val_dirs = [f"traces/v2/f004_val_planner/seed_{s}" for s in range(2000, 2050)
                if (ROOT / f"traces/v2/f004_val_planner/seed_{s}/episode.json").exists() and json.loads((ROOT / f"traces/v2/f004_val_planner/seed_{s}/episode.json").read_text())["outcome"].get("extraction_complete")]
    policy, pre, post = load(CKPT)
    H, stride = int(policy.config.chunk_size), 8
    res, raw = {"checkpoint": str(CKPT.relative_to(ROOT)), "stride": stride, "chunk_size": H, "training_action_std": std.tolist(), "sets": {}}, {}
    for name, dirs in (("held_out", val_dirs), ("in_sample", train_dirs)):
        P, G, PAD, PH, PREV, EP, TT = [], [], [], [], [], [], []
        for d in dirs:
            ep = ROOT / d
            meta, S = DS.load_episode(ep)
            n = segment_length(meta, S)
            A, X = S["action"][:n].astype(np.float32), DS.policy_state(S, "base")[:n].astype(np.float32)
            ts = list(range(0, n, stride))
            frames = {}
            for cid, key in CAMS.items():
                want = set(ts)
                frames[key] = {i: f for i, f in zip(range(n), DS.video_frames(ep / "videos" / f"{cid}.mp4")) if i in want}
            for t in ts:
                obs = {key: torch.from_numpy(frames[key][t].copy()).permute(2, 0, 1).float() / 255.0 for key in CAMS.values()}
                obs["observation.state"], obs["task"] = torch.from_numpy(X[t]), DS.EXTRACTION_INSTRUCTION
                P.append(predict_chunk(policy, pre, post, obs, seed=t))
                g, pad = chunk_targets(A, t, H)
                G.append(g)
                PAD.append(pad)
                PH.append(phase_group(meta["phases"][S["label.phase"][t]]))
                PREV.append(np.repeat(A[max(t - 1, 0)][None], H, 0))
                EP.append(meta["seed"])
                TT.append(t)
        P, G, PAD, PREV = np.stack(P), np.stack(G), np.stack(PAD), np.stack(PREV)
        m = openloop_metrics(P, G, PAD, std, PH, np.broadcast_to(mean, P.shape), PREV)
        m.update({"episodes": len(dirs), "seeds": sorted(set(EP)), "what": "frozen-planner extraction demonstrations on validation scenes; never used for gradient updates" if name == "held_out" else "training segments: in-sample, no generalization claim",
                  "per_episode_arm_error_over_std_executed": {str(s): float((np.abs(P - G)[np.array(EP) == s][:, :EXEC][..., ARM] / std[ARM]).mean()) for s in sorted(set(EP))}})
        res["sets"][name] = m
        raw[name] = {"P": P, "G": G, "PAD": PAD, "seed": np.array(EP), "t": np.array(TT), "phase": np.array(PH)}
    (ROOT / "traces/v2/f005").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROOT / "traces/v2/f005/openloop_predictions.npz", **{f"{k}.{a}": v for k, d in raw.items() for a, v in d.items()})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------------------------------- rollouts
def quat_angle(q1, q2):
    d = abs(float(np.dot(np.asarray(q1, float) / np.linalg.norm(q1), np.asarray(q2, float) / np.linalg.norm(q2))))
    return float(2 * np.arccos(min(1.0, d)))


def mat_quat(R):
    R = np.asarray(R, float)
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(max(1e-12, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
    q = np.zeros(4)
    q[0], q[1 + i], q[1 + j], q[1 + k] = (R[k, j] - R[j, k]) / s, s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    return q


def expert_reference():
    """From the 108 training segments: the hand-to-cup distance when the expert starts closing, and at the end of its
    free approach. Their 95th percentiles define the 'grasp region' and the 'pre-grasp region' used for the rollouts."""
    src = json.loads((ROOT / "traces/v2/lerobot/f004_extract108/meta/v2_source.json").read_text())["episodes"]
    close, pre, tclose = [], [], []
    for e in src:
        meta, S, P = DS.load_episode(ROOT / e["source"], privileged=True)
        g = S["action"][:, 6]
        tc = int(np.argmax(g > 0))
        names = [meta["phases"][i] for i in S["label.phase"]]
        tp = max((i for i, nme in enumerate(names[:tc]) if nme in ("transit", "pre_grasp")), default=tc)
        d = np.linalg.norm(S["obs.eef_pos"] - P["priv.obj_pos"], axis=1)
        close.append(d[tc])
        pre.append(d[tp])
        tclose.append(tc - int((S["action"][:, 11] > 0).sum()))
    return {"segments": len(src), "hand_to_cup_m_at_close": {"median": float(np.median(close)), "p95": float(np.percentile(close, 95)), "max": float(np.max(close))},
            "hand_to_cup_m_at_end_of_free_approach": {"median": float(np.median(pre)), "p95": float(np.percentile(pre, 95)), "max": float(np.max(pre))},
            "close_step_after_any_retreat": {"median": float(np.median(tclose)), "min": int(np.min(tclose)), "max": int(np.max(tclose))}}


def mechanism(row, ref):
    """Evidence-based label for one rollout (not a root cause): which mechanisms the recorded measurements support."""
    if row["start_state_stop"]:
        return "admission: starts inside the 18 mm limit"
    if row["extraction_success"]:
        return "success"
    tags = []
    if row["ended_by"] == "monitor_stop" and "base drift" in row["stop_reason"]:
        tags.append("C mode: base drift from base commands")
    if row["ended_by"] == "monitor_stop" and "clearance" in row["stop_reason"]:
        near = row["min_hand_to_cup_m"] is not None and row["min_hand_to_cup_m"] <= ref["hand_to_cup_m_at_end_of_free_approach"]["p95"]
        dev = row.get("deviation_from_expert_at_stop_m")
        if dev is not None and dev <= 0.01:
            tags.append("D margin: within 1 cm of the expert path at the clearance stop")
        elif dev is not None:
            tags.append("B drift: more than 1 cm off the expert path at the clearance stop")
        else:
            tags.append("clearance stop " + ("inside the pre-grasp region" if near else "before the pre-grasp region") + " (no expert path on this scene)")
    elif row["ended_by"] == "monitor_stop" and not tags:
        tags.append("other monitor stop: " + row["stop_reason"].split(" ")[0] + " " + row["stop_reason"].split(" ")[1])
    if row["ended_by"] == "step_limit":
        tags.append("no grasp by the step limit: " + ("reached the pre-grasp region" if row["reached_pregrasp_region"] else "never reached the pre-grasp region"))
    return "; ".join(tags)


def rollouts(out):
    ref = expert_reference()
    ev = json.loads((ROOT / "docs/v2_f004/evaluation_val.json").read_text())["scenes"]
    rows = []
    for x in ev:
        s = x["seed"]
        rd, pd_ = ROOT / f"traces/v2/rollouts/f004_val/seed_{s}", ROOT / f"traces/v2/f004_val_planner/seed_{s}"
        ro = json.loads((rd / "rollout.json").read_text())
        tr = json.loads((rd / "monitor_trace.json").read_text())["trace"]
        pl = x["planner"]
        kind = "planner extracted" if pl["extraction_complete"] else "planner attempted, not extracted" if pl["attempted"] else "planner declined"
        row = {"seed": s, "planner_scene_class": kind, "planner_outcome": pl["outcome"], "planner_failure_stage": pl["failure_stage"], "planner_retreat_preflight": pl["retreat_preflight"], "extraction_success": bool(ro["extraction_success"]),
               "ended_by": ro["ended_by"], "steps": ro["steps"], "stop_reason": (ro["stop"] or {}).get("reason", ""), "first_failure_step": (ro["stop"] or {}).get("step"), "start_state_stop": ro["steps"] == 0 and ro["stop"] is not None}
        if not tr:
            row.update({"min_hand_to_cup_m": None, "reached_pregrasp_region": None, "mechanism": None})
            row["mechanism"] = mechanism(row, ref)
            rows.append(row)
            continue
        S = dict(np.load(rd / "steps.npz"))
        A = S["action"]
        eef, cup = np.array([r["eef"] for r in tr]), np.array([r["cup_pos"] for r in tr])
        d = np.linalg.norm(eef - cup, axis=1)
        clr = np.array([r["arm_clear_m"] for r in tr])
        mode = A[:, 11] > 0
        closes = np.nonzero(A[:, 6] > 0)[0]
        first_close = int(closes[0]) if len(closes) else None
        pair = tr[int(np.argmin(clr))]["arm_pair"]
        row.update({"min_arm_clear_m": float(clr.min()), "min_arm_clear_step": int(np.argmin(clr)) + 1, "min_arm_clear_pair": pair, "arm_link_at_min_clearance": pair[0].replace("_collision", "").replace("robot0_", "").replace("gripper0_right_", "gripper "),
                    "obstacle_at_min_clearance": "counter" if pair[1].startswith("counter") else "drawer cabinet" if pair[1].startswith("stack") else "distractor" if pair[1].startswith("distr") else pair[1].split("_main")[0],
                    "steps_below_0.022_m": int((clr < 0.022).sum()), "clearance_at_steps": {str(k): float(clr[k - 1]) for k in (1, 25, 50, 100, 150, 200, 300) if k <= len(clr)},
                    "min_hand_to_cup_m": float(d.min()), "hand_to_cup_m_at_end": float(d[-1]), "hand_to_cup_m_at_start": float(d[0]),
                    "reached_pregrasp_region": bool(d.min() <= ref["hand_to_cup_m_at_end_of_free_approach"]["p95"]), "reached_grasp_region": bool(d.min() <= ref["hand_to_cup_m_at_close"]["p95"]),
                    "first_close_step": first_close, "hand_to_cup_m_at_first_close": float(d[first_close]) if first_close is not None and first_close < len(d) else None,
                    "closed_outside_grasp_region": bool(first_close is not None and first_close < len(d) and d[first_close] > ref["hand_to_cup_m_at_close"]["p95"]),
                    "gripper_switches": int((np.diff(A[:, 6]) != 0).sum()), "base_mode_steps": int(mode.sum()), "base_mode_first_step": int(np.argmax(mode)) + 1 if mode.any() else None,
                    "base_mode_episodes_of_consecutive_steps": int(((np.diff(mode.astype(int)) == 1).sum()) + int(mode[0])), "base_command_abs_max": float(np.abs(A[mode, 7:9]).max()) if mode.any() else 0.0,
                    "max_base_drift_m": float(max(r["base_drift_m"] for r in tr)), "base_mode_needed_by_planner": pl["retreat_preflight"] in ("ready",),
                    "max_cup_shift_m": float(max(r["cup_shift_m"] for r in tr)), "pads_touched_steps": int(sum(len(r["pads"]) > 0 for r in tr)), "gripper_cup_contact_steps": int(sum(bool(r["robot_cup_contacts"]) for r in tr))})
        # intended grasp: the planner's executed grasp where it attempted; otherwise the nearest frozen grasp candidate
        ptr = pd_ / "v1_trace.json"
        xt = (json.loads(ptr.read_text()).get("extraction_trace") or []) if ptr.exists() else []
        cl = [r for r in xt if r["phase"] == "close"]
        gfile = pd_ / "grasps" / f"seed_{s}.json"
        if cl:
            gp, gq, src = np.array(cl[0]["eef"]), np.array(cl[0]["eef_quat"]), "planner's executed grasp"
            dist = np.linalg.norm(eef - gp, axis=1)
            k = int(np.argmin(dist))
            row["intended_grasp"] = {"source": src, "min_hand_distance_m": float(dist[k]), "orientation_error_rad_at_closest": quat_angle(tr[k]["eef_quat"], gq), "hand_distance_at_end_m": float(dist[-1]),
                                     "orientation_error_rad_at_end": quat_angle(tr[-1]["eef_quat"], gq)}
        elif gfile.exists() and json.loads(gfile.read_text()).get("grasps"):
            cands = [(np.array(c["grasp_site"]), mat_quat(c["Rg"])) for c in json.loads(gfile.read_text())["grasps"] if "grasp_site" in c and "Rg" in c]
            best = min(((float(np.linalg.norm(eef - gp, axis=1).min()), gp, gq) for gp, gq in cands), key=lambda v: v[0]) if cands else None
            if best:
                dist = np.linalg.norm(eef - best[1], axis=1)
                k = int(np.argmin(dist))
                row["intended_grasp"] = {"source": "nearest frozen grasp candidate (the planner executed none)", "candidates": len(cands), "min_hand_distance_m": float(dist[k]), "orientation_error_rad_at_closest": quat_angle(tr[k]["eef_quat"], best[2]),
                                         "hand_distance_at_end_m": float(dist[-1]), "orientation_error_rad_at_end": quat_angle(tr[-1]["eef_quat"], best[2])}
        row.setdefault("intended_grasp", {"source": "unavailable: the frozen generator produced no grasp candidate for this scene"})
        # same scene, same reset: the policy against the expert path, where the planner moved the arm without a retreat first
        if xt and pl["retreat_preflight"] == "not_needed":
            pe, pq_, pa = np.array([r["eef"] for r in xt]), np.array([r["q"] for r in xt]), np.array([r["arm_clear_m"] for r in xt])
            n = min(len(pe), len(eef))
            dev = np.linalg.norm(eef[:n] - pe[:n], axis=1)
            path = np.array([float(np.min(np.linalg.norm(pe - e, axis=1))) for e in eef])       # distance to the nearest point of the expert path (time-free)
            row["against_expert_same_scene"] = {"steps_compared": n, "hand_deviation_same_step_m": {str(k): float(dev[k - 1]) for k in (10, 25, 50, 100, 150, 200) if k <= n}, "hand_deviation_same_step_at_end_m": float(dev[n - 1]),
                                                "distance_to_expert_path_at_end_m": float(path[-1]), "distance_to_expert_path_max_m": float(path.max()),
                                                "expert_min_arm_clear_m": float(pa.min()), "expert_arm_clear_at_policy_stop_step_m": float(pa[min(len(pa), len(clr)) - 1]), "expert_close_step": next((i + 1 for i, r in enumerate(xt) if r["grip"] > 0), None),
                                                "joint_deviation_same_step_at_end_rad": float(np.abs(np.array([r["q"] for r in tr])[:n] - pq_[:n]).max(axis=1)[n - 1])}
            row["deviation_from_expert_at_stop_m"] = float(path[-1])
        row["mechanism"] = mechanism(row, ref)
        rows.append(row)
    moved = [r for r in rows if r.get("min_arm_clear_m") is not None]
    fail = [r for r in moved if not r["extraction_success"]]
    cnt = lambda sel, key: {k: sum(1 for r in sel if key(r) == k) for k in sorted({key(r) for r in sel}, key=str)}
    clear = [r for r in fail if "clearance" in r["stop_reason"]]
    cmp_ = [r for r in moved if "against_expert_same_scene" in r]
    summary = {"feature": "V2-F005", "scenes": len(rows), "expert_reference_from_training_segments": ref,
               "by_planner_scene_class": {c: {"scenes": sum(r["planner_scene_class"] == c for r in rows), "policy_success": sum(r["planner_scene_class"] == c and r["extraction_success"] for r in rows),
                                              "policy_outcomes": cnt([r for r in rows if r["planner_scene_class"] == c], lambda r: "success" if r["extraction_success"] else r["ended_by"] + (": " + r["stop_reason"].split(" 0.")[0].split(" [")[0][:28] if r["stop_reason"] else ""))}
                                          for c in ("planner extracted", "planner attempted, not extracted", "planner declined")},
               "start_state_stops": [{"seed": r["seed"], "reason": r["stop_reason"], "planner_retreat_preflight": r["planner_retreat_preflight"], "planner_outcome": r["planner_outcome"]} for r in rows if r["start_state_stop"]],
               "first_failure_step": {"median": float(np.median([r["first_failure_step"] for r in fail if r["first_failure_step"]])), "quartiles": [float(np.percentile([r["first_failure_step"] for r in fail if r["first_failure_step"]], q)) for q in (25, 75)]},
               "progress": {"rollouts_with_motion": len(moved), "reached_pregrasp_region": sum(r["reached_pregrasp_region"] for r in moved), "reached_grasp_region": sum(r["reached_grasp_region"] for r in moved),
                            "closed_the_gripper_at_all": sum(r["first_close_step"] is not None for r in moved), "closed_outside_the_grasp_region": sum(r["closed_outside_grasp_region"] for r in moved),
                            "touched_the_cup_with_a_pad": sum(r["pads_touched_steps"] > 0 for r in moved), "min_hand_to_cup_m_median": float(np.median([r["min_hand_to_cup_m"] for r in moved])),
                            "hand_to_cup_m_at_start_median": float(np.median([r["hand_to_cup_m_at_start"] for r in moved]))},
               "clearance_stops": {"count": len(clear), "arm_link": cnt(clear, lambda r: r["arm_link_at_min_clearance"]), "obstacle": cnt(clear, lambda r: r["obstacle_at_min_clearance"]),
                                   "depth_below_limit_mm": {"median": float(np.median([(0.018 - r["min_arm_clear_m"]) * 1e3 for r in clear])), "max": float(np.max([(0.018 - r["min_arm_clear_m"]) * 1e3 for r in clear]))},
                                   "inside_pregrasp_region_at_stop": sum(r["reached_pregrasp_region"] for r in clear), "inside_grasp_region_at_stop": sum(r["reached_grasp_region"] for r in clear),
                                   "hand_to_cup_m_at_stop_median": float(np.median([r["hand_to_cup_m_at_end"] for r in clear]))},
               "mode": {"rollouts_with_any_base_mode_step": sum(r["base_mode_steps"] > 0 for r in moved), "of_those_where_the_planner_needed_a_retreat": sum(r["base_mode_steps"] > 0 and r["base_mode_needed_by_planner"] for r in moved),
                        "rollouts_where_planner_needed_a_retreat": sum(r["base_mode_needed_by_planner"] for r in moved), "base_mode_steps_per_rollout": sorted(r["base_mode_steps"] for r in moved if r["base_mode_steps"] > 0),
                        "max_base_drift_m_median_where_used": float(np.median([r["max_base_drift_m"] for r in moved if r["base_mode_steps"] > 0])), "rollouts_ended_by_base_drift": sum("base drift" in r["stop_reason"] for r in moved),
                        "base_drift_above_1mm": sum(r["max_base_drift_m"] > 0.001 for r in moved)},
               "against_expert_same_scene": {"scenes": len(cmp_), "hand_deviation_same_step_m_median": {str(k): float(np.median([r["against_expert_same_scene"]["hand_deviation_same_step_m"][str(k)] for r in cmp_ if str(k) in r["against_expert_same_scene"]["hand_deviation_same_step_m"]]))
                                                                                                    for k in (10, 25, 50, 100, 150)},
                                             "distance_to_expert_path_at_end_m": sorted(round(r["against_expert_same_scene"]["distance_to_expert_path_at_end_m"], 4) for r in cmp_),
                                             "expert_min_arm_clear_m": sorted(round(r["against_expert_same_scene"]["expert_min_arm_clear_m"], 4) for r in cmp_)},
               "intended_grasp_availability": cnt(moved, lambda r: r["intended_grasp"]["source"].split(":")[0].split(" (")[0]),
               "min_distance_to_intended_grasp_m_median": float(np.median([r["intended_grasp"]["min_hand_distance_m"] for r in moved if "min_hand_distance_m" in r["intended_grasp"]])),
               "mechanism_labels": cnt(rows, lambda r: r["mechanism"]),
               "unavailable": ["realised end-effector motion for open-loop predictions (needs the simulator)", "what would have happened after a monitor stop", "an intended grasp for scenes where the frozen generator found no candidate",
                               "an expert path for scenes the planner declined or where it retreated first (different start of arm motion)"]}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"summary": summary, "rollouts": rows}, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


def scene_agnostic_baseline(out):
    """Does the policy use scene-specific information in the approach? Baseline: the mean training action at the same
    step index, for the same drawer location, from training segments without a base retreat. It knows the time and the
    side of the kitchen but nothing about where this scene's cup is. Evaluated on the saved held-out predictions."""
    src = json.loads((ROOT / "traces/v2/lerobot/f004_extract108/meta/v2_source.json").read_text())["episodes"]
    std = np.asarray(json.loads(STATS.read_text())["action"]["std"], float)
    std = np.where(std > 0, std, 1.0)
    by_loc = {"A": [], "B": []}
    for e in src:
        meta, S = DS.load_episode(ROOT / e["source"])
        n = e["steps_exported"]
        if (S["action"][:n, 11] > 0).any():
            continue
        by_loc["A" if S["obs.base_pose"][0, 0] < 2.0 else "B"].append(S["action"][:n])
    L = 900
    mean = {}
    for k, eps in by_loc.items():
        M = np.zeros((L, 12))
        for t in range(L):
            rows = [a[min(t, len(a) - 1)] for a in eps]
            M[t] = np.mean(rows, axis=0)
        mean[k] = M
    Z = np.load(ROOT / "traces/v2/f005/openloop_predictions.npz")
    P, G, PAD, seeds, ts, ph = (Z[f"held_out.{k}"] for k in ("P", "G", "PAD", "seed", "t", "phase"))
    H = P.shape[1]
    loc = {}
    for s in sorted(set(seeds.tolist())):
        _, S = DS.load_episode(ROOT / f"traces/v2/f004_val_planner/seed_{s}")
        loc[s] = "A" if S["obs.base_pose"][0, 0] < 2.0 else "B"
    B = np.stack([mean[loc[int(s)]][np.minimum(int(t) + np.arange(H), L - 1)] for s, t in zip(seeds, ts)])
    ok = ~PAD
    err = lambda X, sel: float((np.abs(X - G)[:, :EXEC][..., ARM] / std[ARM])[(ok[:, :EXEC] & sel[:, None])].mean())
    disp = lambda X, sel: float(np.linalg.norm(((X - G)[:, :EXEC, :3].sum(axis=1) * 0.05)[sel & ok[:, :EXEC].all(axis=1)], axis=1).mean() * 1e3)
    res = {"baseline": "mean training action at the same step index and drawer location (segments without a base retreat)", "training_segments_used": {k: len(v) for k, v in by_loc.items()}, "held_out_scene_locations": loc, "by_phase": {}}
    for g in ("approach", "grasp", "lift", "extraction", "all"):
        sel = np.ones(len(P), bool) if g == "all" else ph == g
        if sel.any():
            res["by_phase"][g] = {"samples": int(sel.sum()), "policy_arm_error_over_std": err(P, sel), "scene_agnostic_arm_error_over_std": err(B, sel),
                                  "policy_displacement_error_mm_over_10_steps": disp(P, sel), "scene_agnostic_displacement_error_mm_over_10_steps": disp(B, sel)}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "baseline":
        scene_agnostic_baseline(sys.argv[2])
        sys.exit()
    if len(sys.argv) > 2 and sys.argv[1] == "openloop":
        openloop(sys.argv[2])
    elif len(sys.argv) > 2 and sys.argv[1] == "rollouts":
        rollouts(sys.argv[2])
    else:
        sys.exit(__doc__)
